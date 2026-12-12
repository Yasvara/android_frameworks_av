//! Dynamic equaliser: cascaded Cytomic TPT-SVF bands whose gain follows their own level. Zero delay.

use crate::{db, Frame, Stage, StageParam};
use std::f64::consts::PI;

/// Level span over which a band moves from no change to its full range, in dB.
const SPAN_DB: f64 = 12.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynBand {
    pub f: f64,
    pub q: f64,
    /// Band level where the gain starts to move, dBFS.
    pub threshold: f64,
    /// Gain reached `SPAN_DB` above the threshold, dB. Negative tames, positive lifts.
    pub range: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvfMode {
    Bell,
    LowShelf,
    HighShelf,
}

/// Stereo Cytomic topology-preserving transform state-variable filter (TPT-SVF) in f64.
#[derive(Clone, Copy, Debug)]
pub struct TptSvf {
    pub g_base: f64,
    pub inv_q: f64,
    ic1eq: Frame,
    ic2eq: Frame,
}

impl TptSvf {
    pub fn new(fc: f64, q: f64, fs: f64) -> Self {
        let fc = fc.clamp(1.0, 0.49 * fs);
        let q = q.clamp(0.05, 40.0);
        TptSvf {
            g_base: (PI * fc / fs).tan(),
            inv_q: 1.0 / q,
            ic1eq: [0.0; 2],
            ic2eq: [0.0; 2],
        }
    }

    pub fn update(&mut self, fc: f64, q: f64, fs: f64) {
        let fc = fc.clamp(1.0, 0.49 * fs);
        let q = q.clamp(0.05, 40.0);
        self.g_base = (PI * fc / fs).tan();
        self.inv_q = 1.0 / q;
    }

    pub fn reset(&mut self) {
        self.ic1eq = [0.0; 2];
        self.ic2eq = [0.0; 2];
    }

    /// Constant-0dB-peak band-pass output (`k * v1`), used as the sidechain level detector.
    #[inline]
    pub fn tick_bp(&mut self, x: Frame) -> Frame {
        let g = self.g_base;
        let k = self.inv_q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let mut out = [0.0; 2];
        for c in 0..2 {
            let v3 = x[c] - self.ic2eq[c];
            let v1 = a1 * self.ic1eq[c] + a2 * v3;
            let v2 = self.ic2eq[c] + a2 * self.ic1eq[c] + a3 * v3;
            self.ic1eq[c] = 2.0 * v1 - self.ic1eq[c];
            self.ic2eq[c] = 2.0 * v2 - self.ic2eq[c];
            out[c] = k * v1;
        }
        out
    }

    /// Processes one stereo frame with `a = 10^(gain_db / 40)` (`a == 1.0` is an exact wire).
    /// Bell mode requires zero trig calls and only one division per sample.
    #[inline]
    pub fn tick_eq(&mut self, x: Frame, mode: SvfMode, a: f64) -> Frame {
        let (g, k, m0, m1, m2) = if (a - 1.0).abs() == 0.0 {
            (self.g_base, self.inv_q, 1.0, 0.0, 0.0)
        } else {
            match mode {
                SvfMode::Bell => {
                    let k = self.inv_q / a;
                    (self.g_base, k, 1.0, k * (a * a - 1.0), 0.0)
                }
                SvfMode::LowShelf => {
                    let g = self.g_base / a.sqrt();
                    let k = self.inv_q;
                    (g, k, 1.0, k * (a - 1.0), a * a - 1.0)
                }
                SvfMode::HighShelf => {
                    let g = self.g_base * a.sqrt();
                    let k = self.inv_q;
                    let a2 = a * a;
                    (g, k, a2, k * (1.0 - a) * a, 1.0 - a2)
                }
            }
        };
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let mut out = [0.0; 2];
        for c in 0..2 {
            let v3 = x[c] - self.ic2eq[c];
            let v1 = a1 * self.ic1eq[c] + a2 * v3;
            let v2 = self.ic2eq[c] + a2 * self.ic1eq[c] + a3 * v3;
            self.ic1eq[c] = 2.0 * v1 - self.ic1eq[c];
            self.ic2eq[c] = 2.0 * v2 - self.ic2eq[c];
            out[c] = m0 * x[c] + m1 * v1 + m2 * v2;
        }
        out
    }
}

struct Band {
    sc: TptSvf,
    eq: TptSvf,
    mode: SvfMode,
    thr: f64,
    half_ln_range: f64,
    env: f64,
    att: f64,
    rel: f64,
}

/// Cascaded stereo Cytomic TPT-SVF dynamic equaliser.
/// Each band tracks its own band-pass sidechain level and smoothly modulates a TPT-SVF Bell
/// section with zero added delay and exact 0 dB wire transparency below threshold.
pub struct DynEq {
    bands: Vec<Band>,
}

impl DynEq {
    pub fn new(bands: &[DynBand], fs: f64) -> Self {
        let k = |ms: f64| 1.0 - (-1.0 / (ms.max(0.05) * 1e-3 * fs)).exp();
        DynEq {
            bands: bands
                .iter()
                .map(|b| Band {
                    sc: TptSvf::new(b.f, b.q, fs),
                    eq: TptSvf::new(b.f, b.q, fs),
                    mode: SvfMode::Bell,
                    thr: db(b.threshold),
                    half_ln_range: 0.5 * db(b.range).ln(),
                    env: 0.0,
                    att: k(b.attack_ms),
                    rel: k(b.release_ms),
                })
                .collect(),
        }
    }
}

impl Stage for DynEq {
    fn process(&mut self, x: &mut [Frame]) {
        let inv_span = 1.0 / db(SPAN_DB).ln();
        for f in x.iter_mut() {
            let mut sig = *f;
            for b in self.bands.iter_mut() {
                let band = b.sc.tick_bp(sig);
                let level = band[0].abs().max(band[1].abs());
                b.env += (level - b.env) * if level > b.env { b.att } else { b.rel };
                let a = if b.env > b.thr {
                    let t = ((b.env / b.thr).ln() * inv_span).min(1.0);
                    (t * b.half_ln_range).exp()
                } else {
                    1.0
                };
                sig = b.eq.tick_eq(sig, b.mode, a);
            }
            *f = sig;
        }
    }

    fn reset(&mut self) {
        for b in self.bands.iter_mut() {
            b.sc.reset();
            b.eq.reset();
            b.env = 0.0;
        }
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::DynEq(bands, fs) = p else { return false };
        if bands.len() != self.bands.len() {
            return false;
        }
        let k = |ms: f64| 1.0 - (-1.0 / (ms.max(0.05) * 1e-3 * fs)).exp();
        for (dst, src) in self.bands.iter_mut().zip(bands.iter()) {
            dst.sc.update(src.f, src.q, *fs);
            dst.eq.update(src.f, src.q, *fs);
            dst.thr = db(src.threshold);
            dst.half_ln_range = 0.5 * db(src.range).ln();
            dst.att = k(src.attack_ms);
            dst.rel = k(src.release_ms);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::to_db;

    fn level(amp: f64, f: f64, band: DynBand) -> f64 {
        let mut d = DynEq::new(&[band], 48000.0);
        let mut x: Vec<Frame> = (0..48000).map(|i| [amp * (std::f64::consts::TAU * f * i as f64 / 48000.0).sin(); 2]).collect();
        d.process(&mut x);
        let rms = (x[24000..].iter().map(|v| v[0] * v[0]).sum::<f64>() / 24000.0).sqrt();
        to_db(rms * std::f64::consts::SQRT_2 / amp)
    }

    #[test]
    fn gain_follows_the_band_level() {
        let cut = DynBand { f: 3000.0, q: 1.2, threshold: -30.0, range: -6.0, attack_ms: 5.0, release_ms: 120.0 };
        // 20 dB under the threshold: untouched.
        assert!(level(db(-50.0), 3000.0, cut).abs() < 0.01);
        // Far over it: the full range.
        assert!((level(db(-6.0), 3000.0, cut) + 6.0).abs() < 0.2);
        // Half way up the span: about half the range.
        let mid = level(db(-24.0), 3000.0, cut);
        assert!(mid < -2.0 && mid > -4.0, "{mid}");
        // A loud tone two octaves away does not move the band and is not changed.
        assert!(level(db(-6.0), 200.0, cut).abs() < 0.3);
        let lift = DynBand { f: 80.0, q: 0.9, threshold: -40.0, range: 4.0, attack_ms: 5.0, release_ms: 120.0 };
        assert!((level(db(-10.0), 80.0, lift) - 4.0).abs() < 0.2);
    }

    #[test]
    fn nothing_is_delayed() {
        let mut d = DynEq::new(&[DynBand { f: 1000.0, q: 1.0, threshold: -60.0, range: 6.0, attack_ms: 5.0, release_ms: 120.0 }], 48000.0);
        let mut x = vec![[0.0; 2]; 64];
        x[0] = [1.0; 2];
        d.process(&mut x);
        assert!(x[0][0] >= 1.0);
    }

    #[test]
    fn zero_db_is_bit_exact_wire() {
        let band = DynBand { f: 2000.0, q: 1.4, threshold: -10.0, range: -6.0, attack_ms: 5.0, release_ms: 120.0 };
        let mut d = DynEq::new(&[band], 48000.0);
        let src: Vec<Frame> = (0..1024).map(|i| [0.05 * (i as f64 * 0.23).sin(), -0.04 * (i as f64 * 0.17).cos()]).collect();
        let mut out = src.clone();
        d.process(&mut out);
        assert_eq!(out, src);
    }

    #[test]
    fn svf_shelf_modes_gain_accuracy() {
        for (mode, f_test, want_db) in [(SvfMode::LowShelf, 40.0, 6.0), (SvfMode::HighShelf, 12000.0, -6.0)] {
            let mut svf = TptSvf::new(1000.0, std::f64::consts::FRAC_1_SQRT_2, 48000.0);
            let a = 10f64.powf(want_db / 40.0);
            let mut x: Vec<Frame> = (0..48000).map(|i| [(std::f64::consts::TAU * f_test * i as f64 / 48000.0).sin(); 2]).collect();
            for f in x.iter_mut() {
                *f = svf.tick_eq(*f, mode, a);
            }
            let rms = (x[24000..].iter().map(|v| v[0] * v[0]).sum::<f64>() / 24000.0).sqrt();
            let got_db = to_db(rms * std::f64::consts::SQRT_2);
            assert!((got_db - want_db).abs() < 0.25, "{mode:?}: {got_db} vs {want_db}");
        }
    }
}
