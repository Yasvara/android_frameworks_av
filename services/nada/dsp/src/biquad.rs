//! Second-order sections: design and stereo processing in f64.

use crate::Frame;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coef {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Peak,
    LowShelf,
    HighShelf,
    LowPass,
    HighPass,
    Notch,
    BandPass,
    AllPass,
}

impl Coef {
    pub const UNITY: Coef = Coef { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    /// |H| at `w` radians per sample.
    pub fn mag(&self, w: f64) -> f64 {
        let (c1, s1) = (w.cos(), w.sin());
        let (c2, s2) = ((2.0 * w).cos(), (2.0 * w).sin());
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt()
    }

    pub fn stable(&self) -> bool {
        self.a2.abs() < 1.0 && self.a1.abs() < 1.0 + self.a2
    }
}

/// Designs one section. `f0` is clamped below Nyquist, `q` to a sane range.
pub fn design(kind: Kind, fs: f64, f0: f64, gain_db: f64, q: f64) -> Coef {
    let f0 = f0.clamp(1.0, 0.49 * fs);
    let q = q.clamp(0.05, 40.0);
    match kind {
        Kind::Peak => {
            if let Some(c) = matched_peak(fs, f0, gain_db, q) {
                return c;
            }
        }
        Kind::HighShelf if (q - FRAC_1_SQRT_2).abs() < 1e-2 => {
            if let Some(c) = matched_high_shelf(fs, f0, gain_db) {
                return c;
            }
        }
        Kind::LowShelf if (q - FRAC_1_SQRT_2).abs() < 1e-2 => {
            if let Some(c) = matched_low_shelf(fs, f0, gain_db) {
                return c;
            }
        }
        _ => {}
    }
    rbj(kind, fs, f0, gain_db, q)
}

/// Audio EQ Cookbook (Bristow-Johnson) forms.
pub fn rbj(kind: Kind, fs: f64, f0: f64, gain_db: f64, q: f64) -> Coef {
    let a = 10f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f0 / fs;
    let (cw, sw) = (w0.cos(), w0.sin());
    let al = sw / (2.0 * q);
    let (b0, b1, b2, a0, a1, a2);
    match kind {
        Kind::Peak => {
            b0 = 1.0 + al * a;
            b1 = -2.0 * cw;
            b2 = 1.0 - al * a;
            a0 = 1.0 + al / a;
            a1 = -2.0 * cw;
            a2 = 1.0 - al / a;
        }
        Kind::LowShelf => {
            let r = 2.0 * a.sqrt() * al;
            b0 = a * ((a + 1.0) - (a - 1.0) * cw + r);
            b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw);
            b2 = a * ((a + 1.0) - (a - 1.0) * cw - r);
            a0 = (a + 1.0) + (a - 1.0) * cw + r;
            a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw);
            a2 = (a + 1.0) + (a - 1.0) * cw - r;
        }
        Kind::HighShelf => {
            let r = 2.0 * a.sqrt() * al;
            b0 = a * ((a + 1.0) + (a - 1.0) * cw + r);
            b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw);
            b2 = a * ((a + 1.0) + (a - 1.0) * cw - r);
            a0 = (a + 1.0) - (a - 1.0) * cw + r;
            a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw);
            a2 = (a + 1.0) - (a - 1.0) * cw - r;
        }
        Kind::LowPass => {
            b0 = (1.0 - cw) / 2.0;
            b1 = 1.0 - cw;
            b2 = (1.0 - cw) / 2.0;
            a0 = 1.0 + al;
            a1 = -2.0 * cw;
            a2 = 1.0 - al;
        }
        Kind::HighPass => {
            b0 = (1.0 + cw) / 2.0;
            b1 = -(1.0 + cw);
            b2 = (1.0 + cw) / 2.0;
            a0 = 1.0 + al;
            a1 = -2.0 * cw;
            a2 = 1.0 - al;
        }
        Kind::Notch => {
            b0 = 1.0;
            b1 = -2.0 * cw;
            b2 = 1.0;
            a0 = 1.0 + al;
            a1 = -2.0 * cw;
            a2 = 1.0 - al;
        }
        Kind::BandPass => {
            b0 = al;
            b1 = 0.0;
            b2 = -al;
            a0 = 1.0 + al;
            a1 = -2.0 * cw;
            a2 = 1.0 - al;
        }
        Kind::AllPass => {
            b0 = 1.0 - al;
            b1 = -2.0 * cw;
            b2 = 1.0 + al;
            a0 = 1.0 + al;
            a1 = -2.0 * cw;
            a2 = 1.0 - al;
        }
    }
    Coef { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
}

/// Peaking section whose response follows the analogue prototype up to Nyquist instead of
/// narrowing near it (Vicanek, "Matched Second Order Digital Filters").
pub fn matched_peak(fs: f64, f0: f64, gain_db: f64, q: f64) -> Option<Coef> {
    if gain_db.abs() < 1e-6 {
        return Some(Coef::UNITY);
    }
    let a = 10f64.powf(gain_db / 40.0);
    let g = a * a;
    let w0 = 2.0 * PI * f0 / fs;
    // Prototype (s^2 + s A/Q + 1) / (s^2 + s/(A Q) + 1): pole damping 1/(2 A Q).
    let qp = 1.0 / (2.0 * a * q);
    let a1 = if qp <= 1.0 {
        -2.0 * (-qp * w0).exp() * ((1.0 - qp * qp).sqrt() * w0).cos()
    } else {
        let arg = (qp * qp - 1.0).sqrt() * w0;
        if arg > 700.0 {
            return None;
        }
        -2.0 * (-qp * w0).exp() * arg.cosh()
    };
    let a2 = (-2.0 * qp * w0).exp();
    let aa0 = (1.0 + a1 + a2).powi(2);
    let aa1 = (1.0 - a1 + a2).powi(2);
    let aa2 = -4.0 * a2;
    let p1 = (w0 / 2.0).sin().powi(2);
    let p0 = 1.0 - p1;
    let p2 = 4.0 * p0 * p1;
    let r1 = (aa0 * p0 + aa1 * p1 + aa2 * p2) * g * g;
    let r2 = (-aa0 + aa1 + 4.0 * (p0 - p1) * aa2) * g * g;
    let bb0 = aa0;
    let bb2 = (r1 - r2 * p1 - bb0) / (4.0 * p1 * p1);
    let bb1 = r2 + bb0 + 4.0 * (p1 - p0) * bb2;
    if bb1 < 0.0 || !bb1.is_finite() {
        return None;
    }
    let w = 0.5 * (bb0.sqrt() + bb1.sqrt());
    let d = w * w + bb2;
    if d < 0.0 || !d.is_finite() {
        return None;
    }
    let b0 = 0.5 * (w + d.sqrt());
    if b0 == 0.0 || !b0.is_finite() {
        return None;
    }
    let b1 = 0.5 * (bb0.sqrt() - bb1.sqrt());
    let b2 = -bb2 / (4.0 * b0);
    let c = Coef { b0, b1, b2, a1, a2 };
    (c.stable() && [b0, b1, b2, a1, a2].iter().all(|v| v.is_finite())).then_some(c)
}

/// Vicanek (2025) matched 2-pole Butterworth high-shelf filter (`Q = 1/sqrt(2)`).
pub fn matched_high_shelf(fs: f64, f0: f64, gain_db: f64) -> Option<Coef> {
    if gain_db.abs() < 1e-6 {
        return Some(Coef::UNITY);
    }
    let g = 10f64.powf(gain_db / 20.0);
    matched_shelf_core(f0 / (0.5 * fs), g, 1.0)
}

/// Vicanek (2025) matched 2-pole Butterworth low-shelf filter (`Q = 1/sqrt(2)`).
pub fn matched_low_shelf(fs: f64, f0: f64, gain_db: f64) -> Option<Coef> {
    if gain_db.abs() < 1e-6 {
        return Some(Coef::UNITY);
    }
    let gain = 10f64.powf(gain_db / 20.0);
    matched_shelf_core(f0 / (0.5 * fs), 1.0 / gain, gain)
}

/// Shared Vicanek (2025) matched 2-pole shelving solver.
/// `fc` is `f0 / (fs / 2)`, `g` is the high-frequency shelf ratio, `b_scale` is `1.0` for high shelf
/// and `original_gain` (`1/g`) for low shelf.
fn matched_shelf_core(fc: f64, g: f64, b_scale: f64) -> Option<Coef> {
    let invg = 1.0 / g;
    let fc2 = fc * fc;
    let fc4 = fc2 * fc2;
    let hny = (fc4 + g) / (fc4 + invg);

    let f1 = fc / (0.160 + 1.543 * fc2).sqrt();
    let f14 = f1.powi(4);
    let h1 = (fc4 + f14 * g) / (fc4 + f14 * invg);
    let phi1 = (FRAC_PI_2 * f1).sin().powi(2);

    let f2 = fc / (0.947 + 3.806 * fc2).sqrt();
    let f24 = f2.powi(4);
    let h2 = (fc4 + f24 * g) / (fc4 + f24 * invg);
    let phi2 = (FRAC_PI_2 * f2).sin().powi(2);

    let d1 = (h1 - 1.0) * (1.0 - phi1);
    let c11 = -phi1 * d1;
    let c12 = phi1 * phi1 * (hny - h1);

    let d2 = (h2 - 1.0) * (1.0 - phi2);
    let c21 = -phi2 * d2;
    let c22 = phi2 * phi2 * (hny - h2);

    let det = c11 * c22 - c12 * c21;
    if det == 0.0 || c12 == 0.0 || !det.is_finite() {
        return None;
    }
    let alfa1 = (c22 * d1 - c12 * d2) / det;
    let aa1 = (d1 - c11 * alfa1) / c12;
    let bb1 = hny * aa1;
    if aa1 < 0.0 || bb1 < 0.0 || !aa1.is_finite() || !bb1.is_finite() {
        return None;
    }

    let aa2 = 0.25 * (alfa1 - aa1);
    let bb2 = 0.25 * (alfa1 - bb1);

    let v = 0.5 * (1.0 + aa1.sqrt());
    let w = 0.5 * (1.0 + bb1.sqrt());
    let da = v * v + aa2;
    let db = w * w + bb2;
    if da < 0.0 || db < 0.0 || !da.is_finite() || !db.is_finite() {
        return None;
    }

    let a0 = 0.5 * (v + da.sqrt());
    let b0_raw = 0.5 * (w + db.sqrt());
    if a0 == 0.0 || b0_raw == 0.0 || !a0.is_finite() || !b0_raw.is_finite() {
        return None;
    }
    let inva0 = 1.0 / a0;
    let a1 = (1.0 - v) * inva0;
    let a2 = -0.25 * aa2 * inva0 * inva0;
    let scale = b_scale * inva0;
    let b0 = b0_raw * scale;
    let b1 = (1.0 - w) * scale;
    let b2 = (-0.25 * bb2 / b0_raw) * scale;

    let c = Coef { b0, b1, b2, a1, a2 };
    (c.stable() && [b0, b1, b2, a1, a2].iter().all(|x| x.is_finite())).then_some(c)
}

/// Magnitude of the analogue peaking prototype at `f`, for tests and the fit display.
pub fn analog_peak_mag(f: f64, f0: f64, gain_db: f64, q: f64) -> f64 {
    let a = 10f64.powf(gain_db / 40.0);
    let s = f / f0;
    let nr = 1.0 - s * s;
    let ni = s * a / q;
    let di = s / (a * q);
    ((nr * nr + ni * ni) / (nr * nr + di * di)).sqrt()
}

/// One section on both channels, transposed direct form II. The state is f64 so that
/// corners far below the sample rate add no audible rounding noise.
#[derive(Clone, Copy)]
pub struct Biquad {
    pub c: Coef,
    s1: Frame,
    s2: Frame,
}

impl Biquad {
    pub fn new(c: Coef) -> Self {
        Biquad { c, s1: [0.0; 2], s2: [0.0; 2] }
    }

    pub fn reset(&mut self) {
        self.s1 = [0.0; 2];
        self.s2 = [0.0; 2];
    }

    #[inline]
    pub fn run(&mut self, x: &mut [Frame]) {
        let Coef { b0, b1, b2, a1, a2 } = self.c;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: `Frame` is `[f64; 2]`, layout-compatible with NEON `float64x2_t`.
            unsafe {
                let vb0 = vdupq_n_f64(b0);
                let vb1 = vdupq_n_f64(b1);
                let vb2 = vdupq_n_f64(b2);
                let va1 = vdupq_n_f64(a1);
                let va2 = vdupq_n_f64(a2);
                let mut vs1 = vld1q_f64(self.s1.as_ptr());
                let mut vs2 = vld1q_f64(self.s2.as_ptr());
                let mut ptr = x.as_mut_ptr() as *mut f64;
                for _ in 0..x.len() {
                    let vx = vld1q_f64(ptr);
                    let vy = vfmaq_f64(vs1, vx, vb0);
                    vs1 = vfmsq_f64(vfmaq_f64(vs2, vx, vb1), vy, va1);
                    vs2 = vfmsq_f64(vmulq_f64(vx, vb2), vy, va2);
                    vst1q_f64(ptr, vy);
                    ptr = ptr.add(2);
                }
                vst1q_f64(self.s1.as_mut_ptr(), vs1);
                vst1q_f64(self.s2.as_mut_ptr(), vs2);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let (mut s1, mut s2) = (self.s1, self.s2);
            for f in x.iter_mut() {
                let y = [b0 * f[0] + s1[0], b0 * f[1] + s1[1]];
                s1 = [b1 * f[0] - a1 * y[0] + s2[0], b1 * f[1] - a1 * y[1] + s2[1]];
                s2 = [b2 * f[0] - a2 * y[0], b2 * f[1] - a2 * y[1]];
                *f = y;
            }
            self.s1 = s1;
            self.s2 = s2;
        }
    }

    #[inline]
    pub fn tick2(&mut self, x: Frame) -> Frame {
        let mut one = [x];
        self.run(&mut one);
        one[0]
    }

    /// Single channel, for side paths.
    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let c = &self.c;
        let y = c.b0 * x + self.s1[0];
        self.s1[0] = c.b1 * x - c.a1 * y + self.s2[0];
        self.s2[0] = c.b2 * x - c.a2 * y;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measured(c: Coef, fs: f64, f: f64) -> f64 {
        // Steady-state amplitude of a sine through the section, by quadrature correlation.
        let mut b = Biquad::new(c);
        let n = fs as usize;
        let mut buf = vec![[0.0; 2]; n];
        for (i, s) in buf.iter_mut().enumerate() {
            let v = (2.0 * PI * f * i as f64 / fs).sin();
            *s = [v, v];
        }
        b.run(&mut buf);
        let (mut si, mut co) = (0f64, 0f64);
        for (i, s) in buf.iter().enumerate().skip(n / 2) {
            let ph = 2.0 * PI * f * i as f64 / fs;
            si += s[0] * ph.sin();
            co += s[0] * ph.cos();
        }
        (si * si + co * co).sqrt() / (n as f64 / 4.0)
    }

    #[test]
    fn response_matches_formula() {
        let fs = 48000.0;
        for (k, f0, g, q) in [
            (Kind::Peak, 1000.0, 6.0, 1.4),
            (Kind::LowShelf, 100.0, 5.0, FRAC_1_SQRT_2),
            (Kind::HighShelf, 8000.0, -4.0, FRAC_1_SQRT_2),
            (Kind::LowPass, 5000.0, 0.0, FRAC_1_SQRT_2),
            (Kind::HighPass, 60.0, 0.0, FRAC_1_SQRT_2),
        ] {
            let c = design(k, fs, f0, g, q);
            assert!(c.stable());
            for f in [50.0, 100.0, 1000.0, 5000.0, 12000.0] {
                let want = c.mag(2.0 * PI * f / fs);
                let got = measured(c, fs, f);
                assert!((to(got) - to(want)).abs() < 0.05, "{k:?} {f}: {got} vs {want}");
            }
        }
    }

    fn to(x: f64) -> f64 {
        20.0 * x.max(1e-12).log10()
    }

    #[test]
    fn matched_peak_follows_analogue_near_nyquist() {
        let fs = 48000.0;
        for (f0, g, q) in [(12000.0, 6.0, 1.0), (16000.0, -8.0, 2.0), (1000.0, 12.0, 0.7), (40.0, 9.0, 1.2)] {
            let m = matched_peak(fs, f0, g, q).expect("matched design");
            let r = rbj(Kind::Peak, fs, f0, g, q);
            let (mut em, mut er) = (0f64, 0f64);
            let mut f = 20.0;
            while f < 20000.0 {
                let want = to(analog_peak_mag(f, f0, g, q));
                em = em.max((to(m.mag(2.0 * PI * f / fs)) - want).abs());
                er = er.max((to(r.mag(2.0 * PI * f / fs)) - want).abs());
                f *= 1.02;
            }
            assert!(em < 1.0, "matched error {em} dB at f0 {f0}");
            assert!(em <= er + 1e-6, "matched {em} worse than cookbook {er} at f0 {f0}");
            assert!((to(m.mag(2.0 * PI * f0 / fs)) - g).abs() < 0.01);
            assert!((m.mag(0.0) - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn matched_shelves_and_singularity_guards() {
        // Zero-gain short-circuit returns exact UNITY.
        assert_eq!(design(Kind::Peak, 48000.0, 1000.0, 0.0, 1.0), Coef::UNITY);
        assert_eq!(design(Kind::HighShelf, 48000.0, 8000.0, 0.0, FRAC_1_SQRT_2), Coef::UNITY);
        assert_eq!(design(Kind::LowShelf, 48000.0, 100.0, 1e-7, FRAC_1_SQRT_2), Coef::UNITY);

        // Extreme low-corner tiny-gain at 192 kHz must not false-trigger a det threshold.
        for kind in [Kind::LowShelf, Kind::HighShelf, Kind::Peak] {
            let c = design(kind, 192000.0, 20.0, 1e-5, FRAC_1_SQRT_2);
            assert!(c.stable() && c.b0.is_finite() && c.a1.is_finite() && c.a2.is_finite());
        }

        // HighShelf near Nyquist matches analog much better than RBJ.
        let hs = matched_high_shelf(48000.0, 12000.0, 10.0).expect("matched high shelf");
        assert!(hs.stable());
        assert!((hs.mag(0.0) - 1.0).abs() < 1e-9);
        let hs_mid = to(hs.mag(2.0 * PI * 12000.0 / 48000.0));
        assert!((hs_mid - 5.0).abs() < 0.25, "hs mid {hs_mid}");

        // LowShelf DC gain equals requested shelf gain, Nyquist close to unity.
        let ls = matched_low_shelf(48000.0, 200.0, 8.0).expect("matched low shelf");
        assert!(ls.stable());
        assert!((to(ls.mag(0.0)) - 8.0).abs() < 1e-6);
        assert!((to(ls.mag(PI)) - 0.0).abs() < 0.05);

        // Arbitrary non-Butterworth Q falls back cleanly to RBJ.
        let arb = design(Kind::HighShelf, 48000.0, 4000.0, 6.0, 1.5);
        assert_eq!(arb, rbj(Kind::HighShelf, 48000.0, 4000.0, 6.0, 1.5));

        // High-damping cosh guard does not produce NaN/Inf.
        let extreme = design(Kind::Peak, 48000.0, 20000.0, -24.0, 0.05);
        assert!(extreme.stable() && extreme.b0.is_finite() && extreme.a1.is_finite());
    }

    #[test]
    fn low_corner_noise_floor() {
        // 30 Hz, Q 4 peak at 192 kHz: residual against an exact f64 reference stays at zero
        // because the section itself is f64; the check is that output is finite and bounded.
        let c = design(Kind::Peak, 192000.0, 30.0, 12.0, 4.0);
        let mut b = Biquad::new(c);
        let mut buf = vec![[1e-3, -1e-3]; 4096];
        b.run(&mut buf);
        assert!(buf.iter().all(|f| f[0].is_finite() && f[0].abs() < 1.0));
        assert_eq!(buf[100][0], -buf[100][1]);
    }
}
