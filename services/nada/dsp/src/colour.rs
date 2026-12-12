//! Exciter and tube: the stages that make new harmonics.
//! Uses a 0-latency cascaded polyphase half-band IIR oversampler (auto 4x/2x/1x by sample rate),
//! Chebyshev degree-3 Warmth mode, ADAA1 + droop-compensated Drive mode with Thiran dry alignment,
//! and a smooth tanh-bounded exciter.

use crate::biquad::{design, Biquad, Kind};
use crate::{Frame, Stage, StageParam};
use std::f64::consts::{FRAC_1_SQRT_2, LN_2, TAU};

/// Zero added frame latency (IIR half-band polyphase oversampler).
pub const LATENCY: usize = 0;

const BIAS: f64 = 0.25;
const ADAA_EPS: f64 = 1e-5;
const DROOP_C: f64 = -0.13452;
const THIRAN_A1: f64 = 0.4;
const THIRAN_A2: f64 = -1.0 / 35.0;

/// Stage-1 steep Jacobi elliptic half-band allpass coefficients (1x <-> 2x).
const S1_A0: [f64; 4] = [
    3.80590513626091337e-2,
    2.85516809582858577e-1,
    5.89937976805150366e-1,
    8.37829978576491996e-1,
];
const S1_A1: [f64; 4] = [
    1.41739219886510948e-1,
    4.41572773445398192e-1,
    7.21787863804349894e-1,
    9.45517473250823248e-1,
];

/// Stage-2 relaxed Jacobi elliptic half-band allpass coefficients (2x <-> 4x, or 1x <-> 2x at 96k).
const S2_A0: [f64; 2] = [4.30386547294710139e-2, 3.96173753824142771e-1];
const S2_A1: [f64; 2] = [1.72647046470620874e-1, 7.47584791631026091e-1];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColourP {
    /// Exciter amount 0..1; 0 is off.
    pub exc: f64,
    pub exc_fc: f64,
    /// Tube drive 0..1; `None` is off.
    pub tube: Option<f64>,
    /// Tube mode: 0 = Warmth (Chebyshev degree-3), 1 = Drive (ADAA1 asym_tanh + droop comp).
    pub tube_mode: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OsMode {
    X1,
    X2,
    X4,
}

impl OsMode {
    fn for_rate(fs: f64) -> Self {
        if fs <= 50_000.0 {
            OsMode::X4
        } else if fs <= 100_000.0 {
            OsMode::X2
        } else {
            OsMode::X1
        }
    }

    fn factor(self) -> f64 {
        match self {
            OsMode::X1 => 1.0,
            OsMode::X2 => 2.0,
            OsMode::X4 => 4.0,
        }
    }
}

/// Stereo cascade of `N` first-order allpass sections `H(z) = (a + z^-1) / (1 + a z^-1)`.
#[derive(Clone, Copy)]
struct ApBank<const N: usize> {
    a: [f64; N],
    s: [[f64; N]; 2],
}

impl<const N: usize> ApBank<N> {
    fn new(a: [f64; N]) -> Self {
        ApBank { a, s: [[0.0; N]; 2] }
    }

    #[inline]
    fn tick(&mut self, mut x: Frame) -> Frame {
        for c in 0..2 {
            let mut v = x[c];
            for i in 0..N {
                let a = self.a[i];
                let w = v - a * self.s[c][i];
                v = a * w + self.s[c][i];
                self.s[c][i] = w;
            }
            x[c] = v;
        }
        x
    }

    fn reset(&mut self) {
        self.s = [[0.0; N]; 2];
    }
}

/// Stereo 2nd-order Thiran allpass (`D = 1.5`) matching ADAA1 (0.5) + 3-tap droop FIR (1.0).
#[derive(Clone, Copy, Default)]
struct Thiran2 {
    x1: Frame,
    x2: Frame,
    y1: Frame,
    y2: Frame,
}

impl Thiran2 {
    #[inline]
    fn tick(&mut self, x: Frame) -> Frame {
        let mut y = [0.0; 2];
        for c in 0..2 {
            y[c] = THIRAN_A2 * x[c] + THIRAN_A1 * self.x1[c] + self.x2[c]
                - THIRAN_A1 * self.y1[c]
                - THIRAN_A2 * self.y2[c];
            self.x2[c] = self.x1[c];
            self.x1[c] = x[c];
            self.y2[c] = self.y1[c];
            self.y1[c] = y[c];
        }
        y
    }

    fn reset(&mut self) {
        *self = Thiran2::default();
    }
}

/// Overflow-free `ln(cosh(u)) = |u| + ln(1 + exp(-2|u|)) - ln(2)`.
#[inline]
fn lncosh(u: f64) -> f64 {
    let a = u.abs();
    a + (-2.0 * a).exp().ln_1p() - LN_2
}

/// Stereo 3-tap symmetric droop compensation FIR `[c, 1 - 2c, c]`.
#[derive(Clone, Copy, Default)]
struct DroopFir {
    x1: Frame,
    x2: Frame,
}

impl DroopFir {
    #[inline]
    fn tick(&mut self, x: Frame) -> Frame {
        let mid = 1.0 - 2.0 * DROOP_C;
        let y = [
            DROOP_C * x[0] + mid * self.x1[0] + DROOP_C * self.x2[0],
            DROOP_C * x[1] + mid * self.x1[1] + DROOP_C * self.x2[1],
        ];
        self.x2 = self.x1;
        self.x1 = x;
        y
    }

    fn reset(&mut self) {
        *self = DroopFir::default();
    }
}

/// 0-latency cascaded half-band IIR exciter & tube saturator.
/// Always passes the full wet signal through `down(wet_os)` to preserve IIR phase coherence.
pub struct Colour {
    os: OsMode,
    fs: f64,
    up1_0: ApBank<4>,
    up1_1: ApBank<4>,
    up2_0: ApBank<2>,
    up2_1: ApBank<2>,
    dn2_0: ApBank<2>,
    dn2_1: ApBank<2>,
    dn1_0: ApBank<4>,
    dn1_1: ApBank<4>,
    exc: f64,
    pre: Biquad,
    post: Biquad,
    tube_drive: Option<f64>,
    tube_mode: u8,
    tube_k: f64,
    tube_tb: f64,
    tube_norm: f64,
    adaa_x1: Frame,
    adaa_f1: Frame,
    droop: DroopFir,
    dry_thiran: Thiran2,
    dc_tube: Frame,
    dc_exc: Frame,
    dc_a: f64,
}

impl Colour {
    pub fn new(p: &ColourP, fs: f64) -> Self {
        let os = OsMode::for_rate(fs);
        let hi = fs * os.factor();
        let fc = p.exc_fc.min(0.45 * fs);
        let (tube_k, tube_tb, tube_norm) = tube_consts(p.tube.unwrap_or(0.0));
        Colour {
            os,
            fs,
            up1_0: ApBank::new(S1_A0),
            up1_1: ApBank::new(S1_A1),
            up2_0: ApBank::new(S2_A0),
            up2_1: ApBank::new(S2_A1),
            dn2_0: ApBank::new(S2_A0),
            dn2_1: ApBank::new(S2_A1),
            dn1_0: ApBank::new(S1_A0),
            dn1_1: ApBank::new(S1_A1),
            exc: p.exc,
            pre: Biquad::new(design(Kind::HighPass, hi, fc, 0.0, FRAC_1_SQRT_2)),
            post: Biquad::new(design(Kind::HighPass, hi, fc, 0.0, FRAC_1_SQRT_2)),
            tube_drive: p.tube,
            tube_mode: p.tube_mode,
            tube_k,
            tube_tb,
            tube_norm,
            adaa_x1: [0.0; 2],
            adaa_f1: [asym_antideriv(0.0, tube_k, tube_tb, tube_norm); 2],
            droop: DroopFir::default(),
            dry_thiran: Thiran2::default(),
            dc_tube: [0.0; 2],
            dc_exc: [0.0; 2],
            dc_a: 1.0 - (-TAU * 12.0 / hi).exp(),
        }
    }

    /// Processes one oversampled frame and returns the full wet signal (never delta-only).
    #[inline]
    fn shape_full(&mut self, u: Frame) -> Frame {
        let mut exc_wet = [0.0; 2];
        if self.exc > 0.0 {
            let hb = self.pre.tick2(u);
            let s = hb.map(|v| {
                // Smooth tanh-bounded waveshaper instead of hard clamp.
                let w = 1.5 * ((4.0 / 1.5) * v).tanh();
                0.25 * w * w - w * w * w / 3.0
            });
            let e = self.post.tick2(s);
            for c in 0..2 {
                let raw = self.exc * e[c];
                self.dc_exc[c] += self.dc_a * (raw - self.dc_exc[c]);
                exc_wet[c] = raw - self.dc_exc[c];
            }
        }

        match self.tube_drive {
            None => [u[0] + exc_wet[0], u[1] + exc_wet[1]],
            Some(drive) if self.tube_mode == 0 => {
                // Warmth mode: Chebyshev degree-3 polynomial (x + k2*x^2 - k3*x^3), no ADAA.
                let k2 = 0.18 * drive;
                let k3 = 0.40 * drive;
                let mut out = [0.0; 2];
                for c in 0..2 {
                    let x = u[c].clamp(-2.0, 2.0);
                    let x2 = x * x;
                    let wet = x + k2 * x2 - k3 * x2 * x;
                    self.dc_tube[c] += self.dc_a * (wet - self.dc_tube[c]);
                    out[c] = (wet - self.dc_tube[c]) + exc_wet[c];
                }
                out
            }
            Some(_drive) => {
                // Drive mode: ADAA1 asym_tanh + 3-tap droop compensation + Thiran dry/exc alignment.
                let (k, tb, norm) = (self.tube_k, self.tube_tb, self.tube_norm);
                let mut sat = [0.0; 2];
                for c in 0..2 {
                    let x = u[c];
                    let fx = asym_antideriv(x, k, tb, norm);
                    let dx = x - self.adaa_x1[c];
                    sat[c] = if dx.abs() < ADAA_EPS {
                        asym_tanh(0.5 * (x + self.adaa_x1[c]), k, tb, norm)
                    } else {
                        (fx - self.adaa_f1[c]) / dx
                    };
                    self.adaa_x1[c] = x;
                    self.adaa_f1[c] = fx;
                }
                let comp = self.droop.tick(sat);
                let exc_aligned = if self.exc > 0.0 { self.dry_thiran.tick(exc_wet) } else { [0.0; 2] };
                let mut out = [0.0; 2];
                for c in 0..2 {
                    self.dc_tube[c] += self.dc_a * (comp[c] - self.dc_tube[c]);
                    out[c] = (comp[c] - self.dc_tube[c]) + exc_aligned[c];
                }
                out
            }
        }
    }
}

#[inline]
fn tube_consts(drive: f64) -> (f64, f64, f64) {
    let k = 0.5 + 3.0 * drive;
    let tb = (k * BIAS).tanh();
    (k, tb, 1.0 / (k * (1.0 - tb * tb)))
}

#[inline]
fn asym_tanh(x: f64, k: f64, tb: f64, norm: f64) -> f64 {
    ((k * (x + BIAS)).tanh() - tb) * norm
}

#[inline]
fn asym_antideriv(x: f64, k: f64, tb: f64, norm: f64) -> f64 {
    ((1.0 / k) * lncosh(k * (x + BIAS)) - tb * x) * norm
}

impl Stage for Colour {
    fn process(&mut self, x: &mut [Frame]) {
        match self.os {
            OsMode::X1 => {
                for f in x.iter_mut() {
                    *f = self.shape_full(*f);
                }
            }
            OsMode::X2 => {
                for f in x.iter_mut() {
                    let s0 = self.up2_0.tick(*f);
                    let s1 = self.up2_1.tick(*f);
                    let w0 = self.shape_full(s0);
                    let w1 = self.shape_full(s1);
                    let d0 = self.dn2_0.tick(w1);
                    let d1 = self.dn2_1.tick(w0);
                    *f = [0.5 * (d0[0] + d1[0]), 0.5 * (d0[1] + d1[1])];
                }
            }
            OsMode::X4 => {
                for f in x.iter_mut() {
                    let e1 = self.up1_0.tick(*f);
                    let o1 = self.up1_1.tick(*f);
                    let s0 = self.up2_0.tick(e1);
                    let s1 = self.up2_1.tick(e1);
                    let s2 = self.up2_0.tick(o1);
                    let s3 = self.up2_1.tick(o1);

                    let w0 = self.shape_full(s0);
                    let w1 = self.shape_full(s1);
                    let w2 = self.shape_full(s2);
                    let w3 = self.shape_full(s3);

                    let a0 = self.dn2_0.tick(w1);
                    let a1 = self.dn2_1.tick(w0);
                    let r0 = [0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1])];

                    let b0 = self.dn2_0.tick(w3);
                    let b1 = self.dn2_1.tick(w2);
                    let r1 = [0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1])];

                    let c0 = self.dn1_0.tick(r1);
                    let c1 = self.dn1_1.tick(r0);
                    *f = [0.5 * (c0[0] + c1[0]), 0.5 * (c0[1] + c1[1])];
                }
            }
        }
    }

    fn reset(&mut self) {
        self.up1_0.reset();
        self.up1_1.reset();
        self.up2_0.reset();
        self.up2_1.reset();
        self.dn2_0.reset();
        self.dn2_1.reset();
        self.dn1_0.reset();
        self.dn1_1.reset();
        self.pre.reset();
        self.post.reset();
        self.adaa_x1 = [0.0; 2];
        self.adaa_f1 = [asym_antideriv(0.0, self.tube_k, self.tube_tb, self.tube_norm); 2];
        self.droop.reset();
        self.dry_thiran.reset();
        self.dc_tube = [0.0; 2];
        self.dc_exc = [0.0; 2];
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Colour(cp, fs) = p else { return false };
        if (*fs - self.fs).abs() > 1.0 {
            return false;
        }
        let hi = self.fs * self.os.factor();
        let fc = cp.exc_fc.min(0.45 * self.fs);
        self.exc = cp.exc;
        self.pre.c = design(Kind::HighPass, hi, fc, 0.0, FRAC_1_SQRT_2);
        self.post.c = design(Kind::HighPass, hi, fc, 0.0, FRAC_1_SQRT_2);
        self.tube_drive = cp.tube;
        let mode_changed = self.tube_mode != cp.tube_mode;
        self.tube_mode = cp.tube_mode;
        let (k, tb, norm) = tube_consts(cp.tube.unwrap_or(0.0));
        self.tube_k = k;
        self.tube_tb = tb;
        self.tube_norm = norm;
        if mode_changed {
            self.adaa_f1 = [
                asym_antideriv(self.adaa_x1[0], k, tb, norm),
                asym_antideriv(self.adaa_x1[1], k, tb, norm),
            ];
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::to_db;

    /// Level of the component at `f` in dB re full scale, by quadrature correlation.
    fn tone(x: &[f64], f: f64, fs: f64) -> f64 {
        let (mut s, mut c) = (0.0, 0.0);
        for (i, v) in x.iter().enumerate() {
            let a = TAU * f * i as f64 / fs;
            s += v * a.sin();
            c += v * a.cos();
        }
        to_db(2.0 * (s * s + c * c).sqrt() / x.len() as f64)
    }

    fn run_at(p: ColourP, f: f64, amp: f64, fs: f64) -> Vec<f64> {
        let mut c = Colour::new(&p, fs);
        let skip = (fs * 0.2) as usize;
        let take = (fs * 0.1) as usize;
        let mut x: Vec<Frame> = (0..skip + take).map(|i| [amp * (TAU * f * i as f64 / fs).sin(); 2]).collect();
        for part in x.chunks_mut(1920) {
            c.process(part);
        }
        x[skip..].iter().map(|v| v[0]).collect()
    }

    #[test]
    fn dry_path_is_an_exact_delay() {
        // 0-latency IIR oversampler has flat passband at 4x (48k), 2x (96k), and 1x (192k).
        assert_eq!(LATENCY, 0);
        for fs in [44100.0, 48000.0, 96000.0, 192000.0] {
            let p = ColourP { exc: 0.0, exc_fc: 4000.0, tube: None, tube_mode: 0 };
            for f in [200.0, 1000.0, 10000.0, 18000.0] {
                let out = run_at(p, f, 0.5, fs);
                let gain = tone(&out, f, fs) - to_db(0.5);
                assert!(gain.abs() < 0.02, "fs={fs} f={f}: gain={gain} dB");
            }
        }
    }

    #[test]
    fn tube_harmonics_do_not_fold_back() {
        // 15 kHz, driven hard in both Warmth (0) and Drive (1) modes.
        // Its 3rd harmonic (45 kHz) would fold back to 3 kHz at 48 kHz without oversampling.
        for mode in [0u8, 1u8] {
            let p = ColourP { exc: 0.0, exc_fc: 4000.0, tube: Some(0.6), tube_mode: mode };
            let out = run_at(p, 15000.0, 0.5, 48000.0);
            let fund = tone(&out, 15000.0, 48000.0);
            assert!(tone(&out, 3000.0, 48000.0) - fund < -75.0, "mode={mode} alias {} dBc", tone(&out, 3000.0, 48000.0) - fund);
        }
    }

    #[test]
    fn tube_adds_even_and_odd_harmonics() {
        for mode in [0u8, 1u8] {
            let out = run_at(ColourP { exc: 0.0, exc_fc: 4000.0, tube: Some(0.5), tube_mode: mode }, 1000.0, 0.5, 48000.0);
            let fund = tone(&out, 1000.0, 48000.0);
            assert!(tone(&out, 2000.0, 48000.0) - fund > -40.0, "mode={mode} h2");
            assert!(tone(&out, 3000.0, 48000.0) - fund > -40.0, "mode={mode} h3");
            assert!((fund - to_db(0.5)).abs() < 2.0, "mode={mode} fund={fund}");
        }
    }

    #[test]
    fn exciter_works_on_the_top_band_only() {
        let p = ColourP { exc: 1.0, exc_fc: 4000.0, tube: None, tube_mode: 0 };
        let hi = run_at(p, 6000.0, 0.1, 48000.0);
        assert!(tone(&hi, 12000.0, 48000.0) - tone(&hi, 6000.0, 48000.0) > -40.0);
        assert!((tone(&hi, 6000.0, 48000.0) - to_db(0.1)).abs() < 0.5);
        // A bass tone is far below the corner: nothing is added.
        let lo = run_at(p, 100.0, 0.5, 48000.0);
        assert!(tone(&lo, 200.0, 48000.0) - tone(&lo, 100.0, 48000.0) < -90.0);
        assert!((tone(&lo, 100.0, 48000.0) - to_db(0.5)).abs() < 0.02);
    }

    #[test]
    fn dc_blocker_removes_rectified_offset() {
        for mode in [0u8, 1u8] {
            let p = ColourP { exc: 0.5, exc_fc: 3000.0, tube: Some(0.8), tube_mode: mode };
            let out = run_at(p, 1000.0, 0.6, 48000.0);
            let mean = out.iter().sum::<f64>() / out.len() as f64;
            assert!(mean.abs() < 1e-3, "mode={mode} dc={mean}");
        }
    }
}
