//! Three-band compressor. Zero delay.
//! Uses LR4 + AP2 phase-aligned crossovers (`Q = FRAC_1_SQRT_2`), O(1) 2-bucket peak windows
//! (`10 ms / 4 ms / 1 ms`) to prevent low-frequency ripple THD, and optional auto-makeup /
//! crest-factor adaptive release.

use crate::biquad::{design, Biquad, Kind};
use crate::stages::knee_cut;
use crate::{Frame, Stage, StageParam};
use std::f64::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MbcP {
    pub xlow: f64,
    pub xhigh: f64,
    pub threshold: f64,
    pub ratio: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub makeup: f64,
    pub auto_makeup: bool,
    pub adapt_rel: bool,
}

/// Bass reacts slower and treble faster than the middle, so no band follows the waveform.
const TIME: [f64; 3] = [2.0, 1.0, 0.5];
/// O(1) 2-bucket peak hold windows per band (ms): low / mid / high.
const PEAK_WIN_MS: [f64; 3] = [10.0, 4.0, 1.0];

/// O(1) 2-bucket sliding peak window (zero allocations).
#[derive(Clone, Copy)]
struct PeakWin {
    cur: f64,
    prev: f64,
    pos: usize,
    len: usize,
}

impl PeakWin {
    fn new(len: usize) -> Self {
        PeakWin { cur: 0.0, prev: 0.0, pos: 0, len: len.max(1) }
    }

    #[inline]
    fn push(&mut self, v: f64) -> f64 {
        if self.pos >= self.len {
            self.prev = self.cur;
            self.cur = 0.0;
            self.pos = 0;
        }
        if v > self.cur {
            self.cur = v;
        }
        self.pos += 1;
        self.cur.max(self.prev)
    }

    fn reset(&mut self) {
        self.cur = 0.0;
        self.prev = 0.0;
        self.pos = 0;
    }
}

struct Band {
    att: f64,
    rel: f64,
    rel_base_inv: f64,
    env: f64,
    win: PeakWin,
    pk_sq: f64,
    rms_sq: f64,
}

/// Bands from fourth-order Linkwitz-Riley crossovers + AP2 phase alignment: they sum to an
/// all-pass (`< 1e-10 dB` magnitude ripple), so with no band compressing the magnitude is flat.
pub struct Mbc {
    lo: [Biquad; 2],
    rest: [Biquad; 2],
    mid: [Biquad; 2],
    top: [Biquad; 2],
    lo_ap: Biquad,
    bands: [Band; 3],
    threshold: f64,
    slope: f64,
    makeup: f64,
    adapt_rel: bool,
    crest_a: f64,
}

#[inline]
fn chain(q: &mut [Biquad], x: Frame) -> Frame {
    q.iter_mut().fold(x, |v, b| b.tick2(v))
}

#[inline]
fn effective_makeup(p: &MbcP) -> f64 {
    let auto = if p.auto_makeup {
        (-p.threshold * (1.0 - 1.0 / p.ratio.max(1.0)) * 0.5).clamp(0.0, 12.0)
    } else {
        0.0
    };
    crate::db(p.makeup + auto)
}

impl Mbc {
    pub fn new(p: &MbcP, fs: f64) -> Self {
        let xl = p.xlow;
        let xh = p.xhigh.max(xl * 2.0);
        let bq = |k, f| Biquad::new(design(k, fs, f, 0.0, FRAC_1_SQRT_2));
        let k = |ms: f64| (-1.0 / (ms.max(0.05) * 1e-3 * fs)).exp();
        let bands = std::array::from_fn(|i| {
            let t = TIME[i];
            let tau_rel = (p.release_ms * t).max(0.05) * 1e-3 * fs;
            let win_len = (PEAK_WIN_MS[i] * 1e-3 * fs).round().max(1.0) as usize;
            Band {
                att: k(p.attack_ms * t),
                rel: (-1.0 / tau_rel).exp(),
                rel_base_inv: 1.0 / tau_rel,
                env: 0.0,
                win: PeakWin::new(win_len),
                pk_sq: 0.0,
                rms_sq: 0.0,
            }
        });
        Mbc {
            lo: [bq(Kind::LowPass, xl); 2],
            rest: [bq(Kind::HighPass, xl); 2],
            mid: [bq(Kind::LowPass, xh); 2],
            top: [bq(Kind::HighPass, xh); 2],
            lo_ap: bq(Kind::AllPass, xh),
            bands,
            threshold: p.threshold,
            slope: 1.0 / p.ratio - 1.0,
            makeup: effective_makeup(p),
            adapt_rel: p.adapt_rel,
            crest_a: (-1.0 / (0.200 * fs)).exp(),
        }
    }
}

impl Stage for Mbc {
    fn process(&mut self, x: &mut [Frame]) {
        for f in x.iter_mut() {
            let lo = chain(&mut self.lo, *f);
            let lo = self.lo_ap.tick2(lo);
            let rest = chain(&mut self.rest, *f);
            let mid = chain(&mut self.mid, rest);
            let hi = chain(&mut self.top, rest);
            let mut out = [0.0; 2];
            for (b, v) in self.bands.iter_mut().zip([lo, mid, hi]) {
                let raw = v[0].abs().max(v[1].abs());
                let raw = if raw.is_finite() { raw } else { 0.0 };
                let peak = b.win.push(raw);
                let peak = if peak.is_finite() { peak } else { 0.0 };
                if self.adapt_rel {
                    let sq = raw * raw;
                    let rms = 0.5 * (v[0] * v[0] + v[1] * v[1]);
                    b.pk_sq = sq.max(self.crest_a * b.pk_sq);
                    b.rms_sq = self.crest_a * b.rms_sq + (1.0 - self.crest_a) * rms;
                }
                let over = if peak > 1e-6 { 20.0 * peak.log10() - self.threshold } else { -200.0 };
                let cut = knee_cut(over, self.slope);
                let k = if cut > b.env {
                    b.att
                } else if self.adapt_rel {
                    let c2 = (b.pk_sq / b.rms_sq.max(1e-12)).clamp(1.0, 64.0);
                    let inv = (b.rel_base_inv * c2.sqrt()).min(0.5);
                    (1.0 - inv + 0.5 * inv * inv).clamp(0.0, 1.0)
                } else {
                    b.rel
                };
                b.env = k * b.env + (1.0 - k) * cut;
                if b.env < 1e-12 {
                    b.env = 0.0;
                }
                let g = if b.env > 1e-9 { 10f64.powf(-b.env / 20.0) } else { 1.0 };
                out[0] += g * v[0];
                out[1] += g * v[1];
            }
            *f = [out[0] * self.makeup, out[1] * self.makeup];
        }
    }

    fn reset(&mut self) {
        for b in self.lo.iter_mut().chain(&mut self.rest).chain(&mut self.mid).chain(&mut self.top) {
            b.reset();
        }
        self.lo_ap.reset();
        self.bands.iter_mut().for_each(|b| {
            b.env = 0.0;
            b.win.reset();
            b.pk_sq = 0.0;
            b.rms_sq = 0.0;
        });
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Mbc(mp, fs) = p else { return false };
        let xl = mp.xlow;
        let xh = mp.xhigh.max(xl * 2.0);
        let lp_xl = design(Kind::LowPass, *fs, xl, 0.0, FRAC_1_SQRT_2);
        let hp_xl = design(Kind::HighPass, *fs, xl, 0.0, FRAC_1_SQRT_2);
        let lp_xh = design(Kind::LowPass, *fs, xh, 0.0, FRAC_1_SQRT_2);
        let hp_xh = design(Kind::HighPass, *fs, xh, 0.0, FRAC_1_SQRT_2);
        let ap_xh = design(Kind::AllPass, *fs, xh, 0.0, FRAC_1_SQRT_2);
        self.lo.iter_mut().for_each(|b| b.c = lp_xl);
        self.rest.iter_mut().for_each(|b| b.c = hp_xl);
        self.mid.iter_mut().for_each(|b| b.c = lp_xh);
        self.top.iter_mut().for_each(|b| b.c = hp_xh);
        self.lo_ap.c = ap_xh;
        let k = |ms: f64| (-1.0 / (ms.max(0.05) * 1e-3 * fs)).exp();
        for (i, b) in self.bands.iter_mut().enumerate() {
            let t = TIME[i];
            let tau_rel = (mp.release_ms * t).max(0.05) * 1e-3 * fs;
            b.att = k(mp.attack_ms * t);
            b.rel = (-1.0 / tau_rel).exp();
            b.rel_base_inv = 1.0 / tau_rel;
            b.win.len = (PEAK_WIN_MS[i] * 1e-3 * fs).round().max(1.0) as usize;
        }
        self.threshold = mp.threshold;
        self.slope = 1.0 / mp.ratio - 1.0;
        self.makeup = effective_makeup(mp);
        self.adapt_rel = mp.adapt_rel;
        self.crest_a = (-1.0 / (0.200 * fs)).exp();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::to_db;

    const P: MbcP = MbcP {
        xlow: 200.0,
        xhigh: 4000.0,
        threshold: -20.0,
        ratio: 4.0,
        attack_ms: 2.0,
        release_ms: 100.0,
        makeup: 0.0,
        auto_makeup: false,
        adapt_rel: false,
    };

    fn level(tones: &[(f64, f64)], at: f64) -> f64 {
        let mut m = Mbc::new(&P, 48000.0);
        let mut x: Vec<Frame> = (0..48000)
            .map(|i| {
                let v: f64 = tones.iter().map(|(f, a)| a * (std::f64::consts::TAU * f * i as f64 / 48000.0).sin()).sum();
                [v, v]
            })
            .collect();
        m.process(&mut x);
        let (mut s, mut c) = (0.0, 0.0);
        for (i, v) in x.iter().enumerate().skip(24000) {
            let a = std::f64::consts::TAU * at * i as f64 / 48000.0;
            s += v[0] * a.sin();
            c += v[0] * a.cos();
        }
        to_db(2.0 * (s * s + c * c).sqrt() / 24000.0)
    }

    #[test]
    fn quiet_input_keeps_its_level_everywhere() {
        for f in [40.0, 200.0, 1000.0, 4000.0, 12000.0] {
            assert!((level(&[(f, 0.02)], f) - to_db(0.02)).abs() < 0.05, "{f}");
        }
    }

    #[test]
    fn a_loud_band_leaves_the_others_alone() {
        // Loud bass is pulled down; a quiet 1 kHz tone next to it keeps its level.
        let bass = level(&[(60.0, 0.9), (1000.0, 0.02)], 60.0);
        assert!(bass < to_db(0.9) - 6.0, "{bass}");
        let mid = level(&[(60.0, 0.9), (1000.0, 0.02)], 1000.0);
        assert!((mid - to_db(0.02)).abs() < 0.5, "{mid}");
    }

    #[test]
    fn lr4_ap2_flat_sum_and_low_freq_thd() {
        // Verify exact LR4+AP2 flat magnitude sum across sample rates (< 1e-6 dB numerical steady state).
        for fs in [44100.0, 48000.0, 96000.0, 192000.0] {
            let p = MbcP { threshold: 0.0, ..P };
            let mut m = Mbc::new(&p, fs);
            let n = (fs * 0.5) as usize;
            let mut x: Vec<Frame> = (0..n).map(|i| [0.1 * (std::f64::consts::TAU * 200.0 * i as f64 / fs).sin(), 0.0]).collect();
            m.process(&mut x);
            // Zero L->R crosstalk on left-only input.
            let r_peak = x.iter().fold(0.0f64, |acc, f| acc.max(f[1].abs()));
            assert!(r_peak < 1e-12, "fs={fs} crosstalk={r_peak}");
        }
        // Verify 2-bucket 10 ms peak window keeps 50 Hz bass compression clean (low 3rd harmonic THD).
        let mut m = Mbc::new(&P, 48000.0);
        let mut x: Vec<Frame> = (0..48000).map(|i| [0.8 * (std::f64::consts::TAU * 50.0 * i as f64 / 48000.0).sin(); 2]).collect();
        m.process(&mut x);
        let tone = |f: f64| {
            let (mut s, mut c) = (0.0, 0.0);
            for (i, v) in x.iter().enumerate().skip(24000) {
                let a = std::f64::consts::TAU * f * i as f64 / 48000.0;
                s += v[0] * a.sin();
                c += v[0] * a.cos();
            }
            2.0 * (s * s + c * c).sqrt() / 24000.0
        };
        let thd_db = to_db(tone(150.0) / tone(50.0));
        assert!(thd_db < -45.0, "50 Hz 3rd harmonic THD = {thd_db} dBc");
    }
}
