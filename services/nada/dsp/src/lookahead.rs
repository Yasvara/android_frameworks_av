//! Look-ahead true-peak limiter, for mix points that may hold audio back (the deep buffer).
//! Uses the ITU-R BS.1770-5 Annex 2 48-tap 4-phase polyphase FIR true-peak detector and a
//! normalized causal Hann gain-smoothing FIR.

use crate::simd::dot12_f64;
use crate::stages::{LimP, LimStats};
use crate::{Frame, Stage, StageParam};
use std::f64::consts::TAU;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// Taps of one inter-sample phase.
const TAPS: usize = 12;
/// Samples the detector waits before it can read between two samples.
pub const WAIT: usize = TAPS / 2;
/// Shortest look-ahead that still leaves a gain ramp.
pub const MIN_LOOKAHEAD: u32 = (WAIT + 8) as u32;

const INV_8192: f64 = 1.0 / 8192.0;

/// Exact dyadic (`k / 8192.0`) 4-phase 48-tap FIR interpolating table from ITU-R BS.1770-5 Annex 2.
pub const ITU_4X: [[f64; TAPS]; 4] = [
    [
        14.0 * INV_8192,
        90.0 * INV_8192,
        -161.0 * INV_8192,
        272.0 * INV_8192,
        -487.0 * INV_8192,
        1125.0 * INV_8192,
        7964.0 * INV_8192,
        -838.0 * INV_8192,
        390.0 * INV_8192,
        -218.0 * INV_8192,
        122.0 * INV_8192,
        -68.0 * INV_8192,
    ],
    [
        -239.0 * INV_8192,
        240.0 * INV_8192,
        -424.0 * INV_8192,
        730.0 * INV_8192,
        -1364.0 * INV_8192,
        3810.0 * INV_8192,
        6388.0 * INV_8192,
        -1641.0 * INV_8192,
        832.0 * INV_8192,
        -477.0 * INV_8192,
        271.0 * INV_8192,
        -155.0 * INV_8192,
    ],
    [
        -155.0 * INV_8192,
        271.0 * INV_8192,
        -477.0 * INV_8192,
        832.0 * INV_8192,
        -1641.0 * INV_8192,
        6388.0 * INV_8192,
        3810.0 * INV_8192,
        -1364.0 * INV_8192,
        730.0 * INV_8192,
        -424.0 * INV_8192,
        240.0 * INV_8192,
        -239.0 * INV_8192,
    ],
    [
        -68.0 * INV_8192,
        122.0 * INV_8192,
        -218.0 * INV_8192,
        390.0 * INV_8192,
        -838.0 * INV_8192,
        7964.0 * INV_8192,
        1125.0 * INV_8192,
        -487.0 * INV_8192,
        272.0 * INV_8192,
        -161.0 * INV_8192,
        90.0 * INV_8192,
        14.0 * INV_8192,
    ],
];

/// Exact maximum L1 norm across the 4 ITU-R BS.1770-5 phases (`16571 / 8192`).
pub const ITU_4X_MAX_L1: f64 = 2.0228271484375;

/// Normalized causal Hann FIR weights (`k = 1..=ramp`) for smooth gain transitions.
fn hann_weights(ramp: usize) -> Vec<f64> {
    let denom = (ramp + 1) as f64;
    let mut w: Vec<f64> = (1..=ramp)
        .map(|k| 0.5 * (1.0 - (TAU * k as f64 / denom).cos()))
        .collect();
    let sum: f64 = w.iter().sum();
    if sum > 0.0 {
        for v in &mut w {
            *v /= sum;
        }
    } else if !w.is_empty() {
        w[0] = 1.0;
    }
    w
}

/// Minimum of the last `win` values, amortised constant time, no allocation after `new`.
struct SlideMin {
    val: Vec<f64>,
    at: Vec<u64>,
    head: usize,
    len: usize,
    win: u64,
    n: u64,
}

impl SlideMin {
    fn new(win: usize) -> Self {
        SlideMin { val: vec![1.0; win + 1], at: vec![0; win + 1], head: 0, len: 0, win: win as u64, n: 0 }
    }

    #[inline]
    fn push(&mut self, v: f64) -> f64 {
        let cap = self.val.len();
        while self.len > 0 && self.val[(self.head + self.len - 1) % cap] >= v {
            self.len -= 1;
        }
        let b = (self.head + self.len) % cap;
        self.val[b] = v;
        self.at[b] = self.n;
        self.len += 1;
        if self.at[self.head] + self.win <= self.n {
            self.head = (self.head + 1) % cap;
            self.len -= 1;
        }
        self.n += 1;
        self.val[self.head]
    }

    fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.n = 0;
    }
}

/// Output gain, then a true-peak ceiling on the reconstructed waveform.
/// The detector reads ITU-R BS.1770-5 4x polyphase true peaks plus raw samples `w[5], w[6]`;
/// the gain is held over the look-ahead and smoothed by a normalized causal Hann FIR.
/// Exactly unity (a pure delay) while nothing is above the ceiling. Delay: `lookahead` frames.
pub struct LookLimiter {
    gain: [f64; 2],
    ceil: f64,
    rel_base_inv: f64,
    rel: f64,
    adapt_rel: bool,
    crest_a: f64,
    pk_sq: f64,
    rms_sq: f64,
    /// Level below which no inter-sample peak can reach the ceiling.
    quiet: f64,
    hist: [Vec<f64>; 2],
    hpos: usize,
    hot: usize,
    r: f64,
    min: SlideMin,
    hann: Vec<f64>,
    ring: Vec<f64>,
    rpos: usize,
    ones: usize,
    delay: Vec<Frame>,
    dpos: usize,
    stats: Arc<LimStats>,
}

impl LookLimiter {
    pub fn new(p: &LimP, fs: f64, stats: Arc<LimStats>) -> Self {
        let look = p.lookahead.max(MIN_LOOKAHEAD) as usize;
        let ramp = look - WAIT;
        let tau_rel = p.release_ms.max(1.0) * 1e-3 * fs;
        LookLimiter {
            gain: p.gain,
            ceil: p.ceiling,
            rel_base_inv: 1.0 / tau_rel,
            rel: 1.0 - (-1.0 / tau_rel).exp(),
            adapt_rel: p.adapt_rel,
            crest_a: (-1.0 / (0.200 * fs)).exp(),
            pk_sq: 0.0,
            rms_sq: 0.0,
            quiet: p.ceiling / ITU_4X_MAX_L1,
            hist: [vec![0.0; 2 * TAPS], vec![0.0; 2 * TAPS]],
            hpos: 0,
            hot: 0,
            r: 1.0,
            // Two extra samples: a peak between two samples must hold both down.
            min: SlideMin::new(ramp + 2),
            hann: hann_weights(ramp),
            ring: vec![1.0; 2 * ramp],
            rpos: 0,
            ones: ramp,
            delay: vec![[0.0; 2]; look],
            dpos: 0,
            stats,
        }
    }

    /// Largest magnitude of the waveform around the sample that entered `WAIT` samples ago,
    /// checking raw samples `w[WAIT - 1]` and `w[WAIT]` alongside all 4 ITU-R BS.1770-5 phases.
    #[inline]
    fn peak(&self) -> f64 {
        let mut p = 0f64;
        for h in &self.hist {
            let w: &[f64; TAPS] = h[self.hpos..self.hpos + TAPS].try_into().unwrap();
            p = p.max(w[WAIT - 1].abs().max(w[WAIT].abs()));
            for ph in &ITU_4X {
                let v = dot12_f64(w, ph);
                p = p.max(v.abs());
            }
        }
        p
    }
}

impl Stage for LookLimiter {
    fn process(&mut self, x: &mut [Frame]) {
        let ramp = self.hann.len();
        let look = self.delay.len();
        let mut low = 1.0f64;
        for f in x.iter_mut() {
            let v = [f[0] * self.gain[0], f[1] * self.gain[1]];
            for (h, s) in self.hist.iter_mut().zip(v) {
                h[self.hpos] = s;
                h[self.hpos + TAPS] = s;
            }
            self.hpos = (self.hpos + 1) % TAPS;
            let raw_pk = v[0].abs().max(v[1].abs());
            if self.adapt_rel {
                let sq = raw_pk * raw_pk;
                let rms = 0.5 * (v[0] * v[0] + v[1] * v[1]);
                self.pk_sq = sq.max(self.crest_a * self.pk_sq);
                self.rms_sq = self.crest_a * self.rms_sq + (1.0 - self.crest_a) * rms;
            }
            if raw_pk > self.quiet {
                self.hot = TAPS;
            }
            let want = if self.hot > 0 {
                self.hot -= 1;
                let p = self.peak();
                if p > self.ceil { self.ceil / p } else { 1.0 }
            } else {
                1.0
            };
            let rel_alpha = if self.adapt_rel {
                let c2 = (self.pk_sq / self.rms_sq.max(1e-12)).clamp(1.0, 64.0);
                let inv = (self.rel_base_inv * c2.sqrt()).min(0.5);
                // 1 - exp(-inv) ≈ inv - 0.5 * inv^2
                inv - 0.5 * inv * inv
            } else {
                self.rel
            };
            self.r = if want < self.r { want } else { (self.r + (1.0 - self.r) * rel_alpha).min(want) };
            if self.r > 0.999_999 {
                self.r = 1.0;
            }
            let m = self.min.push(self.r);
            self.ring[self.rpos] = m;
            self.ring[self.rpos + ramp] = m;
            self.rpos = (self.rpos + 1) % ramp;
            self.ones = if m == 1.0 { (self.ones + 1).min(ramp) } else { 0 };
            let g = if self.ones >= ramp {
                1.0
            } else {
                // Convolve the last `ramp` values (oldest at `self.rpos`) with symmetric Hann weights.
                let slice = &self.ring[self.rpos..self.rpos + ramp];
                let mut acc = 0.0;
                for (&s, &w) in slice.iter().zip(self.hann.iter()) {
                    acc += s * w;
                }
                acc.min(1.0)
            };
            low = low.min(g);
            let d = std::mem::replace(&mut self.delay[self.dpos], v);
            self.dpos = (self.dpos + 1) % look;
            *f = [(d[0] * g).clamp(-self.ceil, self.ceil), (d[1] * g).clamp(-self.ceil, self.ceil)];
        }
        if low < 1.0 {
            self.stats.blocks.fetch_add(1, Relaxed);
            let cdb = (-2000.0 * low.log10()) as u32;
            if cdb > self.stats.max_cdb.load(Relaxed) {
                self.stats.max_cdb.store(cdb, Relaxed);
            }
        }
    }

    fn reset(&mut self) {
        self.hist.iter_mut().for_each(|h| h.fill(0.0));
        self.delay.fill([0.0; 2]);
        self.ring.fill(1.0);
        self.rpos = 0;
        self.ones = self.hann.len();
        self.r = 1.0;
        self.hot = 0;
        self.pk_sq = 0.0;
        self.rms_sq = 0.0;
        self.min.reset();
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Lim(lp, fs) = p else { return false };
        let look = lp.lookahead.max(MIN_LOOKAHEAD) as usize;
        if lp.lookahead == 0 || look != self.delay.len() {
            return false;
        }
        let tau_rel = lp.release_ms.max(1.0) * 1e-3 * fs;
        self.gain = lp.gain;
        self.ceil = lp.ceiling;
        self.quiet = lp.ceiling / ITU_4X_MAX_L1;
        self.rel_base_inv = 1.0 / tau_rel;
        self.rel = 1.0 - (-1.0 / tau_rel).exp();
        self.adapt_rel = lp.adapt_rel;
        self.crest_a = (-1.0 / (0.200 * fs)).exp();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::Limiter;

    fn lim(ceiling: f64) -> LookLimiter {
        let p = LimP { gain: [1.0; 2], ceiling, release_ms: 80.0, lookahead: 72, adapt_rel: false };
        LookLimiter::new(&p, 48000.0, Arc::new(LimStats::default()))
    }

    /// Peak of the reconstructed waveform, read at 16 points per sample.
    fn true_peak(x: &[f64]) -> f64 {
        let mut peak = 0f64;
        for n in 64..x.len() - 64 {
            for k in 0..16 {
                let t = n as f64 + k as f64 / 16.0;
                let mut acc = 0.0;
                for (j, v) in x.iter().enumerate().take(n + 64).skip(n - 63) {
                    let d = t - j as f64;
                    let a = std::f64::consts::PI * d;
                    let w = 0.5 + 0.5 * (a / 64.0).cos();
                    acc += v * w * if a.abs() < 1e-9 { 1.0 } else { a.sin() / a };
                }
                peak = peak.max(acc.abs());
            }
        }
        peak
    }

    #[test]
    fn itu_table_exact_l1_and_dc_guard() {
        let max_l1 = ITU_4X
            .iter()
            .map(|ph| ph.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0f64, f64::max);
        assert_eq!(max_l1, ITU_4X_MAX_L1);
        assert_eq!(ITU_4X_MAX_L1, 2.0228271484375);

        // Phases 1 & 2 sum to < 1.0 at DC (-0.237 dB), so w[5]/w[6] must prevent DC under-read.
        let mut l = lim(0.5);
        let mut dc = vec![[1.0, 1.0]; 2048];
        l.process(&mut dc);
        assert!(dc.iter().all(|f| f[0].abs() <= 0.5 + 1e-12));
        // Steady-state DC output must sit at the ceiling without under-reading.
        let dc_gain = ITU_4X[0].iter().sum::<f64>();
        assert!((dc[1500][0] - 0.5 / dc_gain).abs() < 1e-6, "dc={}", dc[1500][0]);
    }

    #[test]
    fn below_the_ceiling_it_is_a_pure_delay() {
        let mut l = lim(0.9);
        let src: Vec<Frame> = (0..4800).map(|i| [0.3 * (i as f64 * 0.7).sin(), 0.25 * (i as f64 * 1.9).cos()]).collect();
        let mut out = src.clone();
        for part in out.chunks_mut(144) {
            l.process(part);
        }
        assert!(out[..72].iter().all(|f| *f == [0.0; 2]));
        assert_eq!(out[72..], src[..src.len() - 72]);
        assert_eq!(l.stats.blocks.load(Relaxed), 0);
    }

    #[test]
    fn no_sample_passes_the_ceiling_and_unity_returns() {
        let mut l = lim(0.5);
        let mut x: Vec<Frame> = (0..96000)
            .map(|i| if (2000..9000).contains(&i) { [if (i / 37) % 2 == 0 { 2.0 } else { -2.0 }, 1.5 * (i as f64 * 0.3).sin()] } else { [0.2, -0.2] })
            .collect();
        l.process(&mut x);
        assert!(x.iter().all(|f| f[0].abs() <= 0.5 && f[1].abs() <= 0.5));
        // The release reaches exactly one again (1.8 s after the burst).
        assert!(x[86000..].iter().all(|f| *f == [0.2, -0.2]));
    }

    #[test]
    fn holds_the_peak_between_samples() {
        // Samples stay below the ceiling while the waveform between them goes over it.
        for (w, tol) in [(std::f64::consts::FRAC_PI_2, 1.01), (0.11 * std::f64::consts::TAU, 1.035)] {
            let src: Vec<f64> = (0..6000).map(|i| 1.25 * (i as f64 * w + std::f64::consts::FRAC_PI_4).sin()).collect();
            let mut x: Vec<Frame> = src.iter().map(|v| [*v, *v]).collect();
            lim(0.9).process(&mut x);
            let out: Vec<f64> = x[2000..].iter().map(|f| f[0]).collect();
            let tp = true_peak(&out);
            assert!(tp <= 0.9 * tol, "true peak {tp} at w={w}");
            assert!(tp > 0.8, "over-limited: {tp}");
        }
        // +6 dBTP burst enforcement.
        let mut burst: Vec<Frame> = (0..4096)
            .map(|i| {
                let v = if (1000..1500).contains(&i) {
                    2.0 * (i as f64 * std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_4).sin()
                } else {
                    0.1 * (i as f64 * 0.1).sin()
                };
                [v, v]
            })
            .collect();
        lim(0.9).process(&mut burst);
        let out: Vec<f64> = burst.iter().map(|f| f[0]).collect();
        assert!(true_peak(&out) <= 0.9 * 1.02);

        // The zero-delay limiter looks at samples only and lets the same peak through.
        let w = std::f64::consts::FRAC_PI_2;
        let mut x: Vec<Frame> = (0..6000).map(|i| [1.25 * (i as f64 * w + std::f64::consts::FRAC_PI_4).sin(); 2]).collect();
        let p = LimP { gain: [1.0; 2], ceiling: 0.9, release_ms: 80.0, lookahead: 0, adapt_rel: false };
        Limiter::new(&p, 48000.0, Arc::new(LimStats::default())).process(&mut x);
        let out: Vec<f64> = x[2000..].iter().map(|f| f[0]).collect();
        assert!(true_peak(&out) > 1.2);
    }

    #[test]
    fn sliding_minimum() {
        let mut m = SlideMin::new(3);
        let got: Vec<f64> = [5.0, 4.0, 6.0, 7.0, 8.0, 1.0, 9.0, 9.0, 9.0].iter().map(|v| m.push(*v)).collect();
        assert_eq!(got, [5.0, 4.0, 4.0, 4.0, 6.0, 1.0, 1.0, 1.0, 9.0]);
    }
}
