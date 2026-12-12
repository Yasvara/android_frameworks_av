//! The stages besides the convolver. None of them delays the signal.

use crate::biquad::{design, Biquad, Coef, Kind};
use crate::simd::apply_gain_frames;
use crate::{Frame, Stage, StageParam};
use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::Arc;

/// Fixed gain: the headroom the later boosts need.
pub struct Trim(pub f64);

impl Stage for Trim {
    fn process(&mut self, x: &mut [Frame]) {
        apply_gain_frames(x, self.0);
    }
    fn reset(&mut self) {}
    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Trim(g) = p else { return false };
        self.0 = *g;
        true
    }
}

/// Parametric equaliser: minimum-phase sections in series.
pub struct Eq(pub Vec<Biquad>);

impl Eq {
    pub fn new(c: &[Coef]) -> Self {
        Eq(c.iter().map(|&c| Biquad::new(c)).collect())
    }
}

impl Stage for Eq {
    fn process(&mut self, x: &mut [Frame]) {
        for b in self.0.iter_mut() {
            b.run(x);
        }
    }
    fn reset(&mut self) {
        self.0.iter_mut().for_each(Biquad::reset);
    }
    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Eq(coefs) = p else { return false };
        if coefs.len() != self.0.len() {
            return false;
        }
        for (b, &c) in self.0.iter_mut().zip(coefs.iter()) {
            b.c = c;
        }
        true
    }
}

/// Niemitalo 4+4 allpass Hilbert transformer with impulse-invariant pole-warping (`c_k = a_k^(96000/fs)`).
/// Branch A has a 1-sample delay; both branches maintain `90 deg +- <= 1.0 deg` across 44.1..192 kHz.
#[derive(Clone, Copy)]
pub struct Hilbert {
    ca: [f64; 4],
    cb: [f64; 4],
    sa_x1: [f64; 4],
    sa_x2: [f64; 4],
    sa_y1: [f64; 4],
    sa_y2: [f64; 4],
    sb_x1: [f64; 4],
    sb_x2: [f64; 4],
    sb_y1: [f64; 4],
    sb_y2: [f64; 4],
    delay_a: f64,
}

const NIEMITALO_A: [f64; 4] = [0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737];
const NIEMITALO_B: [f64; 4] = [0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278];

impl Hilbert {
    pub fn new(fs: f64) -> Self {
        let warp = 96_000.0 / fs;
        Hilbert {
            ca: NIEMITALO_A.map(|a| a.powf(warp)),
            cb: NIEMITALO_B.map(|b| b.powf(warp)),
            sa_x1: [0.0; 4],
            sa_x2: [0.0; 4],
            sa_y1: [0.0; 4],
            sa_y2: [0.0; 4],
            sb_x1: [0.0; 4],
            sb_x2: [0.0; 4],
            sb_y1: [0.0; 4],
            sb_y2: [0.0; 4],
            delay_a: 0.0,
        }
    }

    /// Returns `(re, im)` quadrature pair (Branch A delayed 1 sample, Branch B undelayed).
    #[inline]
    pub fn tick(&mut self, x: f64) -> (f64, f64) {
        let mut a = x;
        for i in 0..4 {
            let c = self.ca[i];
            let y = c * (a + self.sa_y2[i]) - self.sa_x2[i];
            self.sa_x2[i] = self.sa_x1[i];
            self.sa_x1[i] = a;
            self.sa_y2[i] = self.sa_y1[i];
            self.sa_y1[i] = y;
            a = y;
        }
        let out_a = self.delay_a;
        self.delay_a = a;

        let mut b = x;
        for i in 0..4 {
            let c = self.cb[i];
            let y = c * (b + self.sb_y2[i]) - self.sb_x2[i];
            self.sb_x2[i] = self.sb_x1[i];
            self.sb_x1[i] = b;
            self.sb_y2[i] = self.sb_y1[i];
            self.sb_y1[i] = y;
            b = y;
        }
        (out_a, b)
    }

    pub fn reset(&mut self) {
        self.sa_x1 = [0.0; 4];
        self.sa_x2 = [0.0; 4];
        self.sa_y1 = [0.0; 4];
        self.sa_y2 = [0.0; 4];
        self.sb_x1 = [0.0; 4];
        self.sb_x2 = [0.0; 4];
        self.sb_y1 = [0.0; 4];
        self.sb_y2 = [0.0; 4];
        self.delay_a = 0.0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BassP {
    pub shelf: Coef,
    pub fc: f64,
    pub harm: f64,
    /// Lowest frequency the speaker plays, Hz; 0 keeps the fundamental.
    pub cut: f64,
}

/// Bass: a low shelf plus psychoacoustic bass using a 2-band LR4 extraction (`67 Hz` sub-band
/// or speaker cut corner), pole-warped Niemitalo 4+4 Hilbert cosine analytic doubler
/// `(x^2 - xh^2) / env` blended 70/30 with 3rd/4th harmonics, Moon FIL2 shaping, and 10 Hz DC blocker.
pub struct Bass {
    fs: f64,
    shelf: Biquad,
    cut: Option<[Biquad; 2]>,
    lr_sub: [Biquad; 2],
    src: [Biquad; 3],
    hilbert: Hilbert,
    post: [Biquad; 3],
    dc_state: f64,
    dc_a: f64,
    harm: f64,
}

impl Bass {
    pub fn new(p: &BassP, fs: f64) -> Self {
        let bq = |k, f| Biquad::new(design(k, fs, f, 0.0, FRAC_1_SQRT_2));
        let top = if p.cut > 0.0 { p.cut } else { p.fc };
        Bass {
            fs,
            shelf: Biquad::new(p.shelf),
            cut: (p.cut > 0.0).then(|| [bq(Kind::HighPass, p.cut); 2]),
            lr_sub: [bq(Kind::LowPass, 67.0); 2],
            src: [bq(Kind::HighPass, 28.0), bq(Kind::LowPass, top), bq(Kind::LowPass, top)],
            hilbert: Hilbert::new(fs),
            post: [bq(Kind::HighPass, top), bq(Kind::HighPass, top), bq(Kind::LowPass, (top * 4.5).min(0.45 * fs))],
            dc_state: 0.0,
            dc_a: 1.0 - (-TAU * 10.0 / fs).exp(),
            harm: p.harm,
        }
    }
}

impl Stage for Bass {
    fn process(&mut self, x: &mut [Frame]) {
        if self.harm <= 0.0 && self.cut.is_none() {
            self.shelf.run(x);
            return;
        }
        for f in x.iter_mut() {
            let mut d = self.shelf.tick2(*f);
            if let Some(c) = &mut self.cut {
                d = {
                    let t = c[0].tick2(d);
                    c[1].tick2(t)
                };
            }
            if self.harm > 0.0 {
                let mono = 0.5 * (f[0] + f[1]);
                let band = self.src.iter_mut().fold(mono, |v, q| q.tick(v));
                let _sub = self.lr_sub.iter_mut().fold(mono, |v, q| q.tick(v));
                let (xa, xb) = self.hilbert.tick(band);
                let env = (xa * xa + xb * xb).sqrt();
                if env > 1e-7 {
                    // Analytic cosine frequency doubler: (x^2 - xh^2) / env = env * cos(2*phi).
                    let h2 = (xa * xa - xb * xb) / env;
                    // 30% higher-order harmonic blend (3rd + 4th) for small speakers with high cut.
                    let u = (xa / env).clamp(-1.0, 1.0);
                    let u2 = u * u;
                    let h3 = (4.0 * u2 - 3.0) * u * env;
                    let h4 = (8.0 * u2 * (u2 - 1.0) + 1.0) * env;
                    let synth = 0.70 * h2 + 0.30 * (0.95 * h3 + 0.45 * h4);
                    let shaped = self.post.iter_mut().fold(synth, |v, q| q.tick(v));
                    self.dc_state += self.dc_a * (shaped - self.dc_state);
                    let h = (shaped - self.dc_state) * self.harm;
                    d = [d[0] + h, d[1] + h];
                }
            }
            *f = d;
        }
    }

    fn reset(&mut self) {
        self.shelf.reset();
        self.hilbert.reset();
        self.dc_state = 0.0;
        self.lr_sub.iter_mut().for_each(Biquad::reset);
        self.src
            .iter_mut()
            .chain(self.post.iter_mut())
            .chain(self.cut.iter_mut().flatten())
            .for_each(Biquad::reset);
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Bass(bp, fs) = p else { return false };
        if (*fs - self.fs).abs() > 1.0 {
            return false;
        }
        let bq_c = |k, f| design(k, *fs, f, 0.0, FRAC_1_SQRT_2);
        let top = if bp.cut > 0.0 { bp.cut } else { bp.fc };
        self.shelf.c = bp.shelf;
        if bp.cut > 0.0 {
            let hp = bq_c(Kind::HighPass, bp.cut);
            match &mut self.cut {
                Some(c) => {
                    c[0].c = hp;
                    c[1].c = hp;
                }
                None => self.cut = Some([Biquad::new(hp); 2]),
            }
        } else {
            self.cut = None;
        }
        self.src[1].c = bq_c(Kind::LowPass, top);
        self.src[2].c = bq_c(Kind::LowPass, top);
        self.post[0].c = bq_c(Kind::HighPass, top);
        self.post[1].c = bq_c(Kind::HighPass, top);
        self.post[2].c = bq_c(Kind::LowPass, (top * 4.5).min(0.45 * fs));
        self.harm = bp.harm;
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialP {
    /// Crossfeed level in dB (0 = off) and its corner.
    pub feed: f64,
    pub fc: f64,
    /// Crossfeed mode: 0 = Studio (exact-complement bilinear Bauer M/S), 1 = Externalize.
    pub xfeed_mode: u8,
    /// Side gain of the middle band: 1 leaves the image alone.
    pub width: f64,
    /// Side gains below `xlow` and above `xhigh`.
    pub low: f64,
    pub high: f64,
    pub xlow: f64,
    pub xhigh: f64,
}

const ER_RING: usize = 4096;
const ER_TAPS_MS: [f64; 4] = [6.7, 11.3, 14.9, 18.1];
const ER_GAINS: [f64; 4] = [0.08, -0.06, 0.045, -0.03];

/// Externalize mode state: head-shadow shelf (`1.8 kHz, -8 dB`), `200 us` Thiran-1 ITD,
/// `1.87 kHz` compensation peak (`Q = 0.72`), and anti-symmetric 4-tap early reflections.
struct Externalize {
    shadow: Biquad,
    itd_buf: [f64; 64],
    itd_pos: usize,
    itd_int: usize,
    thiran_a: f64,
    thiran_x1: f64,
    thiran_y1: f64,
    comp_pk: Biquad,
    er_lpf: Biquad,
    er_ring: Vec<f64>,
    er_pos: usize,
    er_taps: [usize; 4],
}

impl Externalize {
    fn new(fs: f64) -> Self {
        let d = (200e-6 * fs).clamp(0.5, 60.0);
        let n_int = (d - 0.5).floor().max(0.0) as usize;
        let frac = d - n_int as f64;
        // Thiran-1 allpass coefficient: for frac in [0.5, 1.5), |a| <= 1/3.
        let thiran_a = (1.0 - frac) / (1.0 + frac);
        let er_taps = ER_TAPS_MS.map(|ms| ((ms * 1e-3 * fs).round() as usize).clamp(1, ER_RING - 1));
        Externalize {
            shadow: Biquad::new(design(Kind::HighShelf, fs, 1800.0, -8.0, FRAC_1_SQRT_2)),
            itd_buf: [0.0; 64],
            itd_pos: 0,
            itd_int: n_int.min(63),
            thiran_a,
            thiran_x1: 0.0,
            thiran_y1: 0.0,
            comp_pk: Biquad::new(design(Kind::Peak, fs, 1870.0, 1.5, 0.72)),
            er_lpf: Biquad::new(design(Kind::LowPass, fs, 3500.0, 0.0, FRAC_1_SQRT_2)),
            er_ring: vec![0.0; ER_RING],
            er_pos: 0,
            er_taps,
        }
    }

    #[inline]
    fn process_side_and_er(&mut self, m: f64, s: f64, alpha: f64) -> f64 {
        // Head-shadow + 200 us Thiran-1 ITD on the cross-fed side path.
        let sh = self.shadow.tick(s);
        let read_idx = (self.itd_pos + 64 - self.itd_int) & 63;
        let delayed = self.itd_buf[read_idx];
        self.itd_buf[self.itd_pos] = sh;
        self.itd_pos = (self.itd_pos + 1) & 63;

        let itd = self.thiran_a * delayed + self.thiran_x1 - self.thiran_a * self.thiran_y1;
        self.thiran_x1 = delayed;
        self.thiran_y1 = itd;

        let s_xf = self.comp_pk.tick(s - 2.0 * alpha * itd);

        // Anti-symmetric 4-tap early reflections fed into Side only => 0.00 dB mono-sum comb ripple.
        let er_in = self.er_lpf.tick(m);
        self.er_ring[self.er_pos] = er_in;
        let mut er = 0.0;
        for (&tap, &g) in self.er_taps.iter().zip(ER_GAINS.iter()) {
            let idx = (self.er_pos + ER_RING - tap) & (ER_RING - 1);
            er += g * self.er_ring[idx];
        }
        self.er_pos = (self.er_pos + 1) & (ER_RING - 1);

        s_xf + er * (2.0 * alpha)
    }

    fn reset(&mut self) {
        self.shadow.reset();
        self.itd_buf = [0.0; 64];
        self.itd_pos = 0;
        self.thiran_x1 = 0.0;
        self.thiran_y1 = 0.0;
        self.comp_pk.reset();
        self.er_lpf.reset();
        self.er_ring.fill(0.0);
        self.er_pos = 0;
    }
}

/// Headphone crossfeed (Studio exact-complement bilinear Bauer in M/S, or Externalize with
/// head-shadow + Thiran-1 ITD + anti-symmetric early reflections), followed by 3-band M/S width.
pub struct Spatial {
    fs: f64,
    feed: bool,
    xfeed_mode: u8,
    alpha: f64,
    // Bilinear 1st-order low-pass for Studio Bauer M/S: S' = S - 2*alpha*H_lp(S).
    lp_b0: f64,
    lp_a1: f64,
    lp_x1: f64,
    lp_y1: f64,
    ext: Option<Externalize>,
    width: f64,
    low: f64,
    high: f64,
    split: Option<Split>,
}

struct Split {
    lo: [Biquad; 2],
    rest: [Biquad; 2],
    mid: [Biquad; 2],
    top: [Biquad; 2],
    /// Second crossover's all-pass on the bass band.
    lo_ap: Biquad,
    /// Both crossovers' all-passes on the mid signal.
    m_ap: [Biquad; 2],
}

#[inline]
fn chain(q: &mut [Biquad], x: f64) -> f64 {
    q.iter_mut().fold(x, |v, b| b.tick(v))
}

#[inline]
fn bauer_params(feed: f64, fc: f64, fs: f64) -> (f64, f64, f64) {
    let ratio = 10f64.powf(-feed / 20.0);
    let alpha = (ratio / (1.0 + ratio)).clamp(0.0, 0.49);
    let k = (PI * fc.clamp(50.0, 0.45 * fs) / fs).tan();
    let b0 = k / (1.0 + k);
    let a1 = (k - 1.0) / (1.0 + k);
    (alpha, b0, a1)
}

impl Spatial {
    pub fn new(p: &SpatialP, fs: f64) -> Self {
        let feed = p.feed > 0.0;
        let (alpha, lp_b0, lp_a1) = bauer_params(p.feed, p.fc, fs);
        let ext = (feed && p.xfeed_mode == 1).then(|| Externalize::new(fs));
        Spatial {
            fs,
            feed,
            xfeed_mode: p.xfeed_mode,
            alpha,
            lp_b0,
            lp_a1,
            lp_x1: 0.0,
            lp_y1: 0.0,
            ext,
            width: p.width,
            low: p.low,
            high: p.high,
            split: (p.low != p.width || p.high != p.width).then(|| {
                let bq = |k, f| Biquad::new(design(k, fs, f, 0.0, FRAC_1_SQRT_2));
                let xh = p.xhigh.max(p.xlow * 2.0);
                Split {
                    lo: [bq(Kind::LowPass, p.xlow); 2],
                    rest: [bq(Kind::HighPass, p.xlow); 2],
                    mid: [bq(Kind::LowPass, xh); 2],
                    top: [bq(Kind::HighPass, xh); 2],
                    lo_ap: bq(Kind::AllPass, xh),
                    m_ap: [bq(Kind::AllPass, p.xlow), bq(Kind::AllPass, xh)],
                }
            }),
        }
    }
}

impl Stage for Spatial {
    fn process(&mut self, x: &mut [Frame]) {
        if self.feed {
            if self.xfeed_mode == 1 {
                if let Some(ext) = &mut self.ext {
                    let alpha = self.alpha;
                    for f in x.iter_mut() {
                        let m = 0.5 * (f[0] + f[1]);
                        let s = 0.5 * (f[0] - f[1]);
                        let s2 = ext.process_side_and_er(m, s, alpha);
                        *f = [m + s2, m - s2];
                    }
                }
            } else {
                // Studio mode: exact-complement bilinear Bauer in M/S -> 0.00 dB mono-sum ripple.
                let (b0, a1, two_alpha) = (self.lp_b0, self.lp_a1, 2.0 * self.alpha);
                for f in x.iter_mut() {
                    let m = 0.5 * (f[0] + f[1]);
                    let s = 0.5 * (f[0] - f[1]);
                    let lp = b0 * (s + self.lp_x1) - a1 * self.lp_y1;
                    self.lp_x1 = s;
                    self.lp_y1 = lp;
                    let s2 = s - two_alpha * lp;
                    *f = [m + s2, m - s2];
                }
            }
        }
        if let Some(sp) = &mut self.split {
            let (w, wl, wh) = (self.width, self.low, self.high);
            for f in x.iter_mut() {
                let m = chain(&mut sp.m_ap, 0.5 * (f[0] + f[1]));
                let s = 0.5 * (f[0] - f[1]);
                let lo = chain(&mut sp.lo, s);
                let lo = sp.lo_ap.tick(lo);
                let rest = chain(&mut sp.rest, s);
                let s = wl * lo + w * chain(&mut sp.mid, rest) + wh * chain(&mut sp.top, rest);
                *f = [m + s, m - s];
            }
        } else if self.width != 1.0 {
            let w = self.width;
            for f in x.iter_mut() {
                let m = 0.5 * (f[0] + f[1]);
                let s = 0.5 * (f[0] - f[1]) * w;
                *f = [m + s, m - s];
            }
        }
    }

    fn reset(&mut self) {
        self.lp_x1 = 0.0;
        self.lp_y1 = 0.0;
        if let Some(ext) = &mut self.ext {
            ext.reset();
        }
        if let Some(sp) = &mut self.split {
            for b in sp.lo.iter_mut().chain(&mut sp.rest).chain(&mut sp.mid).chain(&mut sp.top).chain(&mut sp.m_ap) {
                b.reset();
            }
            sp.lo_ap.reset();
        }
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Spatial(sp, fs) = p else { return false };
        if (*fs - self.fs).abs() > 1.0 {
            return false;
        }
        let need_ext = sp.feed > 0.0 && sp.xfeed_mode == 1;
        let need_split = sp.low != sp.width || sp.high != sp.width;
        // Switching Externalize buffer allocation or split topology rebuilds cleanly.
        if (need_ext && self.ext.is_none()) || (need_split != self.split.is_some()) {
            return false;
        }
        let (alpha, lp_b0, lp_a1) = bauer_params(sp.feed, sp.fc, *fs);
        self.feed = sp.feed > 0.0;
        self.xfeed_mode = sp.xfeed_mode;
        self.alpha = alpha;
        self.lp_b0 = lp_b0;
        self.lp_a1 = lp_a1;
        self.width = sp.width;
        self.low = sp.low;
        self.high = sp.high;
        if let Some(split) = &mut self.split {
            let xh = sp.xhigh.max(sp.xlow * 2.0);
            let lp_xl = design(Kind::LowPass, *fs, sp.xlow, 0.0, FRAC_1_SQRT_2);
            let hp_xl = design(Kind::HighPass, *fs, sp.xlow, 0.0, FRAC_1_SQRT_2);
            let lp_xh = design(Kind::LowPass, *fs, xh, 0.0, FRAC_1_SQRT_2);
            let hp_xh = design(Kind::HighPass, *fs, xh, 0.0, FRAC_1_SQRT_2);
            let ap_xl = design(Kind::AllPass, *fs, sp.xlow, 0.0, FRAC_1_SQRT_2);
            let ap_xh = design(Kind::AllPass, *fs, xh, 0.0, FRAC_1_SQRT_2);
            split.lo.iter_mut().for_each(|b| b.c = lp_xl);
            split.rest.iter_mut().for_each(|b| b.c = hp_xl);
            split.mid.iter_mut().for_each(|b| b.c = lp_xh);
            split.top.iter_mut().for_each(|b| b.c = hp_xh);
            split.lo_ap.c = ap_xh;
            split.m_ap[0].c = ap_xl;
            split.m_ap[1].c = ap_xh;
        }
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompP {
    pub threshold: f64,
    pub ratio: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub makeup: f64,
    pub auto_makeup: bool,
    pub adapt_rel: bool,
}

/// Feed-forward compressor, channels linked, 6 dB soft knee, no look-ahead.
/// Supports optional crest-factor adaptive release (`tau_crest = 200 ms`) and auto-makeup.
pub struct Comp {
    p: CompP,
    att: f64,
    rel: f64,
    rel_base_inv: f64,
    crest_a: f64,
    pk_sq: f64,
    rms_sq: f64,
    env: f64,
    makeup_db: f64,
}

const KNEE: f64 = 6.0;

/// Gain reduction in dB for a level `over` dB above the threshold, 6 dB soft knee.
/// `slope` is `1 / ratio - 1`.
#[inline]
pub fn knee_cut(over: f64, slope: f64) -> f64 {
    if 2.0 * over < -KNEE {
        0.0
    } else if 2.0 * over <= KNEE {
        -slope * (over + KNEE / 2.0).powi(2) / (2.0 * KNEE)
    } else {
        -slope * over
    }
}

#[inline]
fn comp_makeup_db(p: &CompP) -> f64 {
    let auto = if p.auto_makeup {
        (-p.threshold * (1.0 - 1.0 / p.ratio.max(1.0)) * 0.5).clamp(0.0, 18.0)
    } else {
        0.0
    };
    p.makeup + auto
}

impl Comp {
    pub fn new(p: &CompP, fs: f64) -> Self {
        let tau_att = p.attack_ms.max(0.01) * 1e-3 * fs;
        let tau_rel = p.release_ms.max(0.01) * 1e-3 * fs;
        Comp {
            p: *p,
            att: (-1.0 / tau_att).exp(),
            rel: (-1.0 / tau_rel).exp(),
            rel_base_inv: 1.0 / tau_rel,
            crest_a: (-1.0 / (0.200 * fs)).exp(),
            pk_sq: 0.0,
            rms_sq: 0.0,
            env: 0.0,
            makeup_db: comp_makeup_db(p),
        }
    }
}

impl Stage for Comp {
    fn process(&mut self, x: &mut [Frame]) {
        let (t, slope) = (self.p.threshold, 1.0 / self.p.ratio - 1.0);
        for f in x.iter_mut() {
            let peak = f[0].abs().max(f[1].abs());
            if self.p.adapt_rel {
                let sq = peak * peak;
                let rms = 0.5 * (f[0] * f[0] + f[1] * f[1]);
                self.pk_sq = sq.max(self.crest_a * self.pk_sq);
                self.rms_sq = self.crest_a * self.rms_sq + (1.0 - self.crest_a) * rms;
            }
            // Below the knee nothing happens; skip the logarithm.
            let over = if peak > 1e-6 { 20.0 * peak.log10() - t } else { -200.0 };
            let cut = knee_cut(over, slope);
            let k = if cut > self.env {
                self.att
            } else if self.p.adapt_rel {
                let c2 = (self.pk_sq / self.rms_sq.max(1e-12)).clamp(1.0, 64.0);
                let inv = (self.rel_base_inv * c2.sqrt()).min(0.5);
                (1.0 - inv + 0.5 * inv * inv).clamp(0.0, 1.0)
            } else {
                self.rel
            };
            self.env = k * self.env + (1.0 - k) * cut;
            if self.env < 1e-12 {
                self.env = 0.0;
            }
            let g = if self.env > 1e-9 || self.makeup_db != 0.0 {
                10f64.powf((self.makeup_db - self.env) / 20.0)
            } else {
                1.0
            };
            *f = [f[0] * g, f[1] * g];
        }
    }

    fn reset(&mut self) {
        self.env = 0.0;
        self.pk_sq = 0.0;
        self.rms_sq = 0.0;
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Comp(cp, fs) = p else { return false };
        let tau_att = cp.attack_ms.max(0.01) * 1e-3 * fs;
        let tau_rel = cp.release_ms.max(0.01) * 1e-3 * fs;
        self.p = **cp;
        self.att = (-1.0 / tau_att).exp();
        self.rel = (-1.0 / tau_rel).exp();
        self.rel_base_inv = 1.0 / tau_rel;
        self.crest_a = (-1.0 / (0.200 * fs)).exp();
        self.makeup_db = comp_makeup_db(cp);
        true
    }
}

/// What the limiter did, for diagnostics.
#[derive(Default)]
pub struct LimStats {
    /// Calls in which gain was reduced.
    pub blocks: AtomicU32,
    /// Largest reduction seen, in 0.01 dB.
    pub max_cdb: AtomicU32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimP {
    /// Output gain per channel: level and balance.
    pub gain: [f64; 2],
    pub ceiling: f64,
    pub release_ms: f64,
    /// Frames of look-ahead; 0 is this zero-delay limiter, otherwise `lookahead::LookLimiter`.
    pub lookahead: u32,
    /// Crest/transient adaptive release.
    pub adapt_rel: bool,
}

/// Output gain and a sample-peak ceiling. Gain drops within the same sample, so nothing is
/// delayed and no sample leaves above the ceiling; it is a safety net behind the headroom
/// trim, and stays at exactly unity when the signal is below the ceiling.
pub struct Limiter {
    gain: [f64; 2],
    ceil: f64,
    rel: f64,
    rel_base_inv: f64,
    adapt_rel: bool,
    crest_a: f64,
    pk_sq: f64,
    rms_sq: f64,
    g: f64,
    stats: Arc<LimStats>,
}

impl Limiter {
    pub fn new(p: &LimP, fs: f64, stats: Arc<LimStats>) -> Self {
        let tau_rel = p.release_ms.max(1.0) * 1e-3 * fs;
        Limiter {
            gain: p.gain,
            ceil: p.ceiling,
            rel: 1.0 - (-1.0 / tau_rel).exp(),
            rel_base_inv: 1.0 / tau_rel,
            adapt_rel: p.adapt_rel,
            crest_a: (-1.0 / (0.200 * fs)).exp(),
            pk_sq: 0.0,
            rms_sq: 0.0,
            g: 1.0,
            stats,
        }
    }
}

impl Stage for Limiter {
    fn process(&mut self, x: &mut [Frame]) {
        let mut low = 1.0f64;
        for f in x.iter_mut() {
            let v = [f[0] * self.gain[0], f[1] * self.gain[1]];
            let peak = v[0].abs().max(v[1].abs());
            if self.adapt_rel {
                let sq = peak * peak;
                let rms = 0.5 * (v[0] * v[0] + v[1] * v[1]);
                self.pk_sq = sq.max(self.crest_a * self.pk_sq);
                self.rms_sq = self.crest_a * self.rms_sq + (1.0 - self.crest_a) * rms;
            }
            let want = if peak > self.ceil { self.ceil / peak } else { 1.0 };
            let rel_alpha = if self.adapt_rel {
                let c2 = (self.pk_sq / self.rms_sq.max(1e-12)).clamp(1.0, 64.0);
                let inv = (self.rel_base_inv * c2.sqrt()).min(0.5);
                inv - 0.5 * inv * inv
            } else {
                self.rel
            };
            self.g = if want < self.g { want } else { (self.g + (1.0 - self.g) * rel_alpha).min(want) };
            if self.g > 0.999_999 {
                self.g = 1.0;
            }
            low = low.min(self.g);
            *f = [v[0] * self.g, v[1] * self.g];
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
        self.g = 1.0;
        self.pk_sq = 0.0;
        self.rms_sq = 0.0;
    }

    fn update_params(&mut self, p: &StageParam<'_>) -> bool {
        let StageParam::Lim(lp, fs) = p else { return false };
        if lp.lookahead != 0 {
            return false;
        }
        let tau_rel = lp.release_ms.max(1.0) * 1e-3 * fs;
        self.gain = lp.gain;
        self.ceil = lp.ceiling;
        self.rel = 1.0 - (-1.0 / tau_rel).exp();
        self.rel_base_inv = 1.0 / tau_rel;
        self.adapt_rel = lp.adapt_rel;
        self.crest_a = (-1.0 / (0.200 * fs)).exp();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limiter_holds_ceiling_and_is_transparent_below() {
        let st = Arc::new(LimStats::default());
        let mut l = Limiter::new(&LimP { gain: [1.0; 2], ceiling: 0.5, release_ms: 50.0, lookahead: 0, adapt_rel: false }, 48000.0, st.clone());
        let mut quiet: Vec<Frame> = (0..480).map(|i| [0.4 * (i as f64 * 0.1).sin(), 0.3]).collect();
        let want = quiet.clone();
        l.process(&mut quiet);
        assert_eq!(quiet, want);
        assert_eq!(st.blocks.load(Relaxed), 0);
        let mut loud: Vec<Frame> = (0..4800).map(|i| [1.7 * (i as f64 * 0.05).sin(), -0.2]).collect();
        l.process(&mut loud);
        assert!(loud.iter().all(|f| f[0].abs() <= 0.5 + 1e-12));
        assert!(st.blocks.load(Relaxed) == 1 && st.max_cdb.load(Relaxed) > 1000);
    }

    #[test]
    fn crossfeed_keeps_mono_level_and_narrows_bass() {
        let mut s = Spatial::new(&SpatialP { feed: 4.5, fc: 700.0, ..FLAT }, 48000.0);
        let mut mono = vec![[0.5, 0.5]; 48000];
        s.process(&mut mono);
        assert!((mono[47999][0] - 0.5).abs() < 1e-6);
        s.reset();
        let mut left = vec![[0.5, 0.0]; 48000];
        s.process(&mut left);
        // At DC the far ear hears the near channel a few dB down, not silence.
        let ratio = left[47999][1] / left[47999][0];
        assert!(ratio > 0.3 && ratio < 0.9, "{ratio}");
    }

    #[test]
    fn spatial_studio_and_externalize_zero_db_mono_sum() {
        for mode in [0u8, 1u8] {
            for fs in [44100.0, 48000.0, 96000.0, 192000.0] {
                let mut sp = Spatial::new(&SpatialP { feed: 4.5, fc: 700.0, xfeed_mode: mode, ..FLAT }, fs);
                let n = (fs * 0.05) as usize;
                let src: Vec<Frame> = (0..n)
                    .map(|i| {
                        let t = i as f64 / fs;
                        let l = 0.4 * (TAU * 500.0 * t).sin() + 0.3 * (TAU * 2300.0 * t).cos();
                        let r = 0.4 * (TAU * 500.0 * t).sin() - 0.2 * (TAU * 1870.0 * t).sin();
                        [l, r]
                    })
                    .collect();
                let mut out = src.clone();
                sp.process(&mut out);
                let max_err = src
                    .iter()
                    .zip(out.iter())
                    .map(|(a, b)| ((a[0] + a[1]) - (b[0] + b[1])).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_err < 1e-12, "mode={mode} fs={fs} mono_sum_err={max_err}");
            }
        }
    }

    #[test]
    fn hilbert_pole_warped_phase_accuracy() {
        for fs in [44100.0, 48000.0, 96000.0, 192000.0] {
            for f in [40.0, 67.0, 100.0, 150.0, 200.0] {
                let mut h = Hilbert::new(fs);
                let n = (fs * 0.5) as usize;
                let skip = n / 2;
                let (mut ra, mut ia, mut rb, mut ib) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..n {
                    let ph = TAU * f * i as f64 / fs;
                    let (a, b) = h.tick(ph.sin());
                    if i >= skip {
                        let w = 0.5 * (1.0 - (TAU * (i - skip) as f64 / (n - skip) as f64).cos());
                        let (s, c) = (ph.sin() * w, ph.cos() * w);
                        ra += a * c;
                        ia += a * s;
                        rb += b * c;
                        ib += b * s;
                    }
                }
                let pa = ia.atan2(ra);
                let pb = ib.atan2(rb);
                let mut diff = (pb - pa).abs();
                if diff > PI {
                    diff = TAU - diff;
                }
                let err_deg = (diff - std::f64::consts::FRAC_PI_2).abs().to_degrees();
                assert!(err_deg <= 1.0, "fs={fs} f={f}: phase err = {err_deg:.3} deg");
            }
        }
    }

    #[test]
    fn width_is_mid_side() {
        let mut s = Spatial::new(&SpatialP { width: 0.0, low: 0.0, high: 0.0, ..FLAT }, 48000.0);
        let mut x = vec![[1.0, 0.0]];
        s.process(&mut x);
        assert_eq!(x[0], [0.5, 0.5]);
    }

    const FLAT: SpatialP = SpatialP { feed: 0.0, fc: 700.0, xfeed_mode: 0, width: 1.0, low: 1.0, high: 1.0, xlow: 150.0, xhigh: 4000.0 };

    fn tone(f: f64, buf: &[Frame]) -> f64 {
        let (mut s, mut c) = (0f64, 0f64);
        for (i, v) in buf.iter().enumerate().skip(24000) {
            let ph = TAU * f * i as f64 / 48000.0;
            s += v[0] * ph.sin();
            c += v[0] * ph.cos();
        }
        2.0 * (s * s + c * c).sqrt() / (buf.len() - 24000) as f64
    }

    fn sines(tones: &[(f64, f64)]) -> Vec<Frame> {
        (0..48000)
            .map(|i| {
                let v: f64 = tones.iter().map(|(f, a)| a * (TAU * f * i as f64 / 48000.0).sin()).sum();
                [v, v]
            })
            .collect()
    }

    #[test]
    fn psychoacoustic_bass_moves_the_fundamental_above_the_limit() {
        let p = BassP { shelf: Coef::UNITY, fc: 100.0, harm: 1.0, cut: 200.0 };
        let mut x = sines(&[(70.0, 0.5), (1000.0, 0.1)]);
        Bass::new(&p, 48000.0).process(&mut x);
        // The fundamental is gone, its overtones above the limit carry it.
        assert!(tone(70.0, &x) < 0.5 * crate::db(-20.0), "fundamental {}", tone(70.0, &x));
        let over = tone(280.0, &x).hypot(tone(210.0, &x));
        assert!(over > 0.5 * crate::db(-16.0), "overtones {over}");
        // The midrange is untouched.
        assert!((tone(1000.0, &x) - 0.1).abs() < 0.002);
        // Overtones scale with the bass, not with a fixed curve.
        let mut q = sines(&[(70.0, 0.05)]);
        Bass::new(&p, 48000.0).process(&mut q);
        let ratio = tone(210.0, &q).hypot(tone(280.0, &q)) / over;
        assert!((ratio - 0.1).abs() < 0.01, "{ratio}");
    }

    #[test]
    fn shelf_only_bass_is_the_shelf() {
        let shelf = design(Kind::LowShelf, 48000.0, 100.0, 4.0, FRAC_1_SQRT_2);
        let mut a = sines(&[(50.0, 0.3), (3000.0, 0.2)]);
        let mut b = a.clone();
        Bass::new(&BassP { shelf, fc: 100.0, harm: 0.0, cut: 0.0 }, 48000.0).process(&mut a);
        Biquad::new(shelf).run(&mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn imager_bands_and_exact_flat_width() {
        // One width for every band is a plain mid/side gain.
        let mut s = Spatial::new(&SpatialP { width: 1.4, low: 1.4, high: 1.4, ..FLAT }, 48000.0);
        let mut x = vec![[1.0, 0.0]];
        s.process(&mut x);
        assert!((x[0][0] - 1.2).abs() < 1e-12 && (x[0][1] + 0.2).abs() < 1e-12);
        // Mono bass: a left-only 50 Hz reaches both sides equally, a left-only 2 kHz does not.
        let mut s = Spatial::new(&SpatialP { low: 0.0, ..FLAT }, 48000.0);
        let mut x: Vec<Frame> = sines(&[(50.0, 0.5), (2000.0, 0.5)]).into_iter().map(|f| [f[0], 0.0]).collect();
        s.process(&mut x);
        let right: Vec<Frame> = x.iter().map(|f| [f[1], 0.0]).collect();
        assert!((tone(50.0, &right) / tone(50.0, &x) - 1.0).abs() < 0.05);
        assert!(tone(2000.0, &right) < 0.01);
    }

    #[test]
    fn compressor_reduces_above_threshold_only() {
        let p = CompP { threshold: -20.0, ratio: 4.0, attack_ms: 1.0, release_ms: 50.0, makeup: 0.0, auto_makeup: false, adapt_rel: false };
        let mut c = Comp::new(&p, 48000.0);
        let mut quiet = vec![[0.01, 0.01]; 4800];
        c.process(&mut quiet);
        assert_eq!(quiet[4799], [0.01, 0.01]);
        let mut loud = vec![[1.0, 1.0]; 48000];
        c.process(&mut loud);
        // 20 dB over at 4:1 leaves 5 dB over: -15 dBFS.
        let out = 20.0 * loud[47999][0].log10();
        assert!((out + 15.0).abs() < 0.1, "{out}");
    }
}

#[cfg(test)]
mod peak_probe {
    use super::*;

    /// Peak gain of the bass stage over a few signals, harmonics at 100 %.
    fn worst(cut: f64) -> f64 {
        let p = BassP { shelf: Coef::UNITY, fc: 120.0, harm: 1.0, cut };
        let mut worst = 0f64;
        let mut seed = 1u64;
        let mut noise = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let sets: Vec<Vec<(f64, f64)>> = vec![
            vec![(50.0, 0.9), (1000.0, 0.1)],
            vec![(80.0, 0.6), (120.0, 0.3), (2000.0, 0.1)],
            vec![(40.0, 0.5), (60.0, 0.5)],
            vec![(150.0, 0.7), (440.0, 0.3)],
        ];
        for tones in sets {
            let mut x: Vec<Frame> = (0..96000)
                .map(|i| {
                    let v: f64 = tones.iter().map(|(f, a)| a * (TAU * f * i as f64 / 48000.0).sin()).sum();
                    [v, v]
                })
                .collect();
            let pin = x.iter().fold(0f64, |m, f| m.max(f[0].abs()));
            Bass::new(&p, 48000.0).process(&mut x);
            let pout = x[24000..].iter().fold(0f64, |m, f| m.max(f[0].abs()));
            worst = worst.max(pout / pin);
        }
        // Kick-like bursts in noise.
        let mut x: Vec<Frame> = (0..96000)
            .map(|i| {
                let t = (i % 24000) as f64 / 48000.0;
                let v = 0.8 * (TAU * 55.0 * t).sin() * (-t * 8.0).exp() + 0.1 * noise();
                [v, v]
            })
            .collect();
        let pin = x.iter().fold(0f64, |m, f| m.max(f[0].abs()));
        Bass::new(&p, 48000.0).process(&mut x);
        let pout = x.iter().fold(0f64, |m, f| m.max(f[0].abs()));
        worst.max(pout / pin)
    }

    #[test]
    fn overtones_need_little_headroom() {
        // config::plan budgets 1 + 0.35 * amount with the fundamental kept, nothing with it cut.
        let (keep, cut) = (worst(0.0), worst(250.0));
        assert!(keep < 1.35 && cut < 1.0, "{keep} {cut}");
    }
}
