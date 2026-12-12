//! Loudness levelling to a target in LUFS (Themis pure-DSP gated zero-latency leveller, Yu 2026).
//! Uses K-weighted multi-timescale power smoothers (`5 / 30 / 60 / 120 ms`), dB-domain program
//! loudness tracking, absolute/relative gating, onset hold, and silence rest relaxation.

use crate::biquad::{Biquad, Coef};
use crate::{Frame, Stage, StageParam};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoudP {
    pub target: f64,
    /// Largest correction either way, dB.
    pub max_db: f64,
    /// Time constant of a gain rise, s; a fall is four times faster.
    pub tau_s: f64,
}

const ABS_GATE: f64 = -70.0;
const REL_GATE: f64 = -10.0;

// Themis (Yu 2026) constants.
const ABS_GATE_LUFS: f64 = -48.0;
const REL_OFFSET_LU: f64 = 18.0;
const FAST_JUMP_LU: f64 = 6.0;
const ONSET_HOLD_S: f64 = 0.080;
const REST_DELAY_S: f64 = 3.0;
const REST_TAU_S: f64 = 3.0;

#[inline]
fn power_to_lufs(p: f64) -> f64 {
    -0.691 + 10.0 * p.max(1e-30).log10()
}

/// The two K-weighting sections of BS.1770 for any sample rate. At 48 kHz they give the
/// coefficients printed in the standard.
pub fn k_weighting(fs: f64) -> [Coef; 2] {
    let (f0, g, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Coef {
        b0: (vh + vb * k / q + k * k) / a0,
        b1: 2.0 * (k * k - vh) / a0,
        b2: (vh - vb * k / q + k * k) / a0,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / q + k * k) / a0,
    };
    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let a0 = 1.0 + k / q + k * k;
    let hp = Coef { b0: 1.0, b1: -2.0, b2: 1.0, a1: 2.0 * (k * k - 1.0) / a0, a2: (1.0 - k / q + k * k) / a0 };
    [shelf, hp]
}

/// Gated loudness of mean-square block powers, LUFS; `None` when every block is gated out.
pub fn gated(blocks: &[f64]) -> Option<f64> {
    let abs: Vec<f64> = blocks.iter().copied().filter(|&b| power_to_lufs(b) > ABS_GATE).collect();
    if abs.is_empty() {
        return None;
    }
    let rel = power_to_lufs(abs.iter().sum::<f64>() / abs.len() as f64) + REL_GATE;
    let (sum, n) = abs.iter().filter(|&&b| power_to_lufs(b) > rel).fold((0.0, 0usize), |(s, n), b| (s + b, n + 1));
    (n > 0).then(|| power_to_lufs(sum / n as f64))
}

pub struct Loud {
    k: [Biquad; 2],
    fs: f64,
    dt: f64,
    target: f64,
    max_db: f64,
    // K-weighted linear power smoother alphas: 5 ms, 30 ms, 60 ms, 120 ms.
    a5: f64,
    a30: f64,
    a60: f64,
    a120: f64,
    p5: f64,
    p30: f64,
    p60: f64,
    p120: f64,
    // Program loudness tracked strictly in dB domain.
    prog_lufs: f64,
    prog_init: bool,
    prog_slow: f64,
    prog_fast: f64,
    // Gain smoothing alphas per sample.
    up: f64,
    down: f64,
    rest_alpha: f64,
    // Gate / pause state.
    onset_s: f64,
    pause_s: f64,
    pause_offset_s: f64,
    gain_db: f64,
    g: f64,
}

impl Loud {
    pub fn new(p: &LoudP, fs: f64) -> Self {
        let alpha = |tau_s: f64| 1.0 - (-1.0 / (tau_s.max(1e-4) * fs)).exp();
        let [a, b] = k_weighting(fs);
        Loud {
            k: [Biquad::new(a), Biquad::new(b)],
            fs,
            dt: 1.0 / fs,
            target: p.target,
            max_db: p.max_db,
            a5: alpha(0.005),
            a30: alpha(0.030),
            a60: alpha(0.060),
            a120: alpha(0.120),
            p5: 0.0,
            p30: 0.0,
            p60: 0.0,
            p120: 0.0,
            prog_lufs: p.target,
            prog_init: false,
            prog_slow: alpha(p.tau_s.max(0.5)),
            prog_fast: alpha(0.15),
            up: alpha(p.tau_s.max(0.1)),
            down: alpha((p.tau_s / 4.0).max(0.05)),
            rest_alpha: alpha(REST_TAU_S),
            onset_s: 0.0,
            pause_s: 0.0,
            pause_offset_s: 0.0,
            gain_db: 0.0,
            g: 1.0,
        }
    }
}

impl Stage for Loud {
    fn process(&mut self, x: &mut [Frame]) {
        for f in x.iter_mut() {
            let w = {
                let t = self.k[0].tick2(*f);
                self.k[1].tick2(t)
            };
            let inst_p = w[0] * w[0] + w[1] * w[1];
            self.p5 += (inst_p - self.p5) * self.a5;
            self.p30 += (inst_p - self.p30) * self.a30;
            self.p60 += (inst_p - self.p60) * self.a60;
            self.p120 += (inst_p - self.p120) * self.a120;

            let l5 = power_to_lufs(self.p5);
            let l30 = power_to_lufs(self.p30);
            let l60 = power_to_lufs(self.p60);
            let l120 = power_to_lufs(self.p120);

            let rel_gate = if self.prog_init {
                self.prog_lufs - REL_OFFSET_LU
            } else {
                ABS_GATE_LUFS
            };
            let gate_level = l30.max(l5);
            let active = gate_level > ABS_GATE_LUFS && gate_level > rel_gate;

            if active {
                if self.pause_s > 0.0 {
                    // Pause-offset subtraction: subtract accumulated pause time on re-entry.
                    self.pause_offset_s += self.pause_s;
                    self.pause_s = 0.0;
                }
                self.onset_s += self.dt;
                if self.onset_s >= ONSET_HOLD_S {
                    if !self.prog_init {
                        self.prog_lufs = l120.max(l60);
                        self.prog_init = true;
                    } else {
                        let jump = (l60 - self.prog_lufs).abs() > FAST_JUMP_LU;
                        let a = if jump { self.prog_fast } else { self.prog_slow };
                        let meas = if jump { l60 } else { l120 };
                        self.prog_lufs += (meas - self.prog_lufs) * a;
                    }
                    let want = (self.target - self.prog_lufs).clamp(-self.max_db, self.max_db);
                    let k = if want > self.gain_db { self.up } else { self.down };
                    self.gain_db += (want - self.gain_db) * k;
                }
            } else {
                self.onset_s = 0.0;
                self.pause_s += self.dt;
                // Hold during short pauses (<= REST_DELAY_S); after REST_DELAY_S relax positive
                // boost back toward 0.0 dB so noise is never pumped and loud resumption never blasts.
                if self.pause_s > REST_DELAY_S && self.gain_db > 0.0 {
                    self.gain_db += (0.0 - self.gain_db) * self.rest_alpha;
                    if self.gain_db < 1e-6 {
                        self.gain_db = 0.0;
                    }
                }
            }

            self.g = crate::db(self.gain_db);
            *f = [f[0] * self.g, f[1] * self.g];
        }
    }

    fn reset(&mut self) {
        self.k.iter_mut().for_each(Biquad::reset);
        self.p5 = 0.0;
        self.p30 = 0.0;
        self.p60 = 0.0;
        self.p120 = 0.0;
        self.prog_lufs = self.target;
        self.prog_init = false;
        self.onset_s = 0.0;
        self.pause_s = 0.0;
        self.pause_offset_s = 0.0;
        self.gain_db = 0.0;
        self.g = 1.0;
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Loud(lp, fs) = p else { return false };
        if (*fs - self.fs).abs() > 1.0 {
            return false;
        }
        let alpha = |tau_s: f64| 1.0 - (-1.0 / (tau_s.max(1e-4) * self.fs)).exp();
        self.target = lp.target;
        self.max_db = lp.max_db;
        self.prog_slow = alpha(lp.tau_s.max(0.5));
        self.up = alpha(lp.tau_s.max(0.1));
        self.down = alpha((lp.tau_s / 4.0).max(0.05));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lufs(x: &[Frame], fs: f64) -> f64 {
        let [a, b] = k_weighting(fs);
        let (mut a, mut b) = (Biquad::new(a), Biquad::new(b));
        let block = (fs * 0.4) as usize;
        let mut ms = Vec::new();
        for c in x.chunks_exact(block) {
            ms.push(c.iter().map(|f| b.tick2(a.tick2(*f))).map(|w| w[0] * w[0] + w[1] * w[1]).sum::<f64>() / block as f64);
        }
        gated(&ms).unwrap()
    }

    fn sine(amp: f64, secs: f64) -> Vec<Frame> {
        (0..(48000.0 * secs) as usize).map(|i| [amp * (std::f64::consts::TAU * 1000.0 * i as f64 / 48000.0).sin(); 2]).collect()
    }

    #[test]
    fn k_weighting_matches_the_standard_at_48k() {
        let [s, h] = k_weighting(48000.0);
        for (got, want) in [
            (s.b0, 1.53512485958697),
            (s.b1, -2.69169618940638),
            (s.b2, 1.19839281085285),
            (s.a1, -1.69065929318241),
            (s.a2, 0.73248077421585),
            (h.a1, -1.99004745483398),
            (h.a2, 0.99007225036621),
        ] {
            assert!((got - want).abs() < 1e-8, "{got} {want}");
        }
        // A full-scale 1 kHz sine on both channels reads close to 0 LUFS.
        assert!((lufs(&sine(1.0, 2.0), 48000.0) - 0.0).abs() < 0.8);
    }

    #[test]
    fn levels_to_the_target_within_its_range() {
        let p = LoudP { target: -16.0, max_db: 12.0, tau_s: 1.0 };
        let mut l = Loud::new(&p, 48000.0);
        let mut x = sine(0.05, 20.0);
        let before = lufs(&x[..96000], 48000.0);
        for part in x.chunks_mut(480) {
            l.process(part);
        }
        let after = lufs(&x[x.len() - 96000..], 48000.0);
        assert!((after + 16.0).abs() < 0.3, "{before} -> {after}");
        // Far too quiet: stops at the range.
        let mut l = Loud::new(&LoudP { max_db: 6.0, ..p }, 48000.0);
        let mut x = sine(0.005, 20.0);
        let before = lufs(&x[..96000], 48000.0);
        l.process(&mut x);
        let after = lufs(&x[x.len() - 96000..], 48000.0);
        assert!((after - before - 6.0).abs() < 0.2, "{before} -> {after}");
    }

    #[test]
    fn silence_holds_the_gain() {
        let p = LoudP { target: -16.0, max_db: 12.0, tau_s: 1.0 };
        let mut l = Loud::new(&p, 48000.0);
        let mut x = sine(0.05, 10.0);
        l.process(&mut x);
        let held = l.gain_db;
        assert!(held > 5.0, "{held}");
        // Short pause (< REST_DELAY_S = 3.0 s): holds gain without pumping or dropping.
        let mut short_pause = vec![[0.0; 2]; 48000 * 2];
        l.process(&mut short_pause);
        assert!((l.gain_db - held).abs() < 0.3, "{held} -> {}", l.gain_db);
        // Long pause (> 3.0 s): relaxes positive boost smoothly toward 0.0 dB (never pumps up).
        let mut long_pause = vec![[0.0; 2]; 48000 * 5];
        l.process(&mut long_pause);
        assert!(l.gain_db < held && l.gain_db >= 0.0, "expected relaxation: {held} -> {}", l.gain_db);
    }

    #[test]
    fn noise_floor_has_zero_pump() {
        // 5 seconds of -55 dBFS silence/noise floor must produce exactly 0.00 dB gain pump.
        let p = LoudP { target: -14.0, max_db: 12.0, tau_s: 1.0 };
        let mut l = Loud::new(&p, 48000.0);
        let amp = crate::db(-55.0);
        let mut floor = sine(amp, 5.0);
        l.process(&mut floor);
        assert_eq!(l.gain_db, 0.0, "noise-floor pump: {} dB", l.gain_db);
    }
}
