//! The audioserver side. Mixer threads hand each armed track's audio over as native-rate mono
//! (one add per channel, a ring push, a futex wake); one worker thread runs the v2 detector on it
//! and, when the game has a catalog, the onset classifier that keeps voice, music and UI quiet.
//! When the game's own sound calls come in ([`crate::sounds`]), they settle a hit first: what
//! the game started just before the onset decides it, and the tagger only what they leave open.
//! Events leave through the C++ sender's queue.

use crate::catalog::Catalog;
use crate::front::{Front, Pcm};
use crate::mel::{Frame, Mel};
use crate::model::{embed, CTX_MAX};
use crate::music::Matcher;
use crate::onset::{Onset, OnsetCfg};
use crate::ring::Ring;
use crate::sounds::{Class, EventTable, Evidence, Sounds};
use crate::tagger::{self, shm::Session};
use crate::tap2::{Kind, Play, Sink, Tap2, Verdict};
use std::cell::UnsafeCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::thread::Thread;
use std::time::Duration;

/// Kind codes of the C++ `Event`.
pub const LEVELS: i32 = 3;
const RING: usize = 1 << 16; // ~1.3 s at 48 kHz
const BATCH: usize = 256;
/// A v2 hit waits for the classifier's verdict on onsets this close to its own.
const NEAR_MS: u64 = 10;
/// ...and is decided this long after its onset at the latest (the classifier decides 15 ms after
/// an onset, on a 5 ms grid).
const VERDICT_MS: u64 = 20;
/// A hit the tagger hasn't answered this long after its onset plays by the catalog or the rules.
const TAGGER_TIMEOUT_MS: u64 = 60;
/// A tagger result this recent tells whether a burst is on.
const TAGGER_FRESH_MS: u64 = 120;
/// The catalog's thresholds while known music plays.
const MUSIC_ENTER: f32 = 0.75;
const MUSIC_STAY: f32 = 0.5;

/// ANDROID_PRIORITY_URGENT_AUDIO, as the mixer threads: at nice 0 a game's own threads hold the
/// levels back and the motor's envelope stutters.
const WORKER_NICE: i32 = -19;

extern "C" {
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
}

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

/// CLOCK_MONOTONIC, the clock of the game's own calls.
fn mono_ns() -> u64 {
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: a valid out pointer; CLOCK_MONOTONIC is 1.
    unsafe { clock_gettime(1, &mut ts) };
    ts.sec as u64 * 1_000_000_000 + ts.nsec as u64
}

/// uid, kind, intensity, sharpness, track, count, levels.
pub type PostFn = extern "C" fn(i32, i32, f32, f32, usize, i32, *const f32);

pub struct Tap {
    ring: Ring,
    uid: AtomicI32,
    sens: AtomicU32,
    rate: AtomicU32,
    /// Bumped when the rate changes: the worker starts the track over.
    epoch: AtomicU32,
    /// Frames the ring took so far, and when the last of them came (CLOCK_MONOTONIC ns): where a
    /// popped sample sits on the clock of the game's own calls.
    fed: AtomicU64,
    fed_ns: AtomicU64,
    /// Frames the worker took out of the ring.
    taken: AtomicU64,
    scratch: UnsafeCell<[f32; BATCH]>,
}

// SAFETY: `scratch` is touched only by the track's one consuming (mixer) thread, in `feed`.
unsafe impl Sync for Tap {}

struct Shared {
    taps: Mutex<Vec<Arc<Tap>>>,
    catalogs: Mutex<HashMap<i32, Arc<Catalog>>>,
    catalog_gen: AtomicU32,
    worker: OnceLock<Thread>,
    post: AtomicPtr<()>,
    fired: AtomicU64,
    quieted: AtomicU64,
    music: AtomicU64,
    music_status: Mutex<String>,
    tagger: Mutex<Option<Arc<Session>>>,
    tagger_gen: AtomicU32,
    /// Hits settled by the tagger: kick, swish, stream, quiet, rules, music; and timed out.
    verdicts: [AtomicU64; 7],
    /// The armed game's own sound calls, and its uid.
    sounds: Mutex<Option<(i32, Arc<Mutex<Sounds>>)>>,
    sounds_gen: AtomicU32,
    /// The game's own hits: played at their sound's onset, played where their sound should be,
    /// onsets kept quiet, onsets left to the rules.
    game: [AtomicU64; 4],
    /// Each armed game's event table file, as last read.
    events: Mutex<HashMap<i32, Events>>,
    /// debug.hentak.trace: log each hit the game's calls settle.
    trace: std::sync::atomic::AtomicBool,
}

struct Events {
    path: std::path::PathBuf,
    /// Size and mtime when read.
    stamp: Option<(u64, std::time::SystemTime)>,
    table: Option<Arc<EventTable>>,
}

static SHARED: LazyLock<Shared> = LazyLock::new(|| Shared {
    taps: Mutex::new(Vec::new()),
    catalogs: Mutex::new(HashMap::new()),
    catalog_gen: AtomicU32::new(0),
    worker: OnceLock::new(),
    post: AtomicPtr::new(std::ptr::null_mut()),
    fired: AtomicU64::new(0),
    quieted: AtomicU64::new(0),
    music: AtomicU64::new(0),
    music_status: Mutex::new(String::new()),
    tagger: Mutex::new(None),
    tagger_gen: AtomicU32::new(0),
    verdicts: Default::default(),
    sounds: Mutex::new(None),
    sounds_gen: AtomicU32::new(0),
    game: Default::default(),
    events: Mutex::new(HashMap::new()),
    trace: std::sync::atomic::AtomicBool::new(false),
});

/// Whether a debug property is set to 1, through bionic.
fn debug_flag(name: &std::ffi::CStr) -> bool {
    #[cfg(target_os = "android")]
    {
        extern "C" {
            fn __system_property_get(name: *const std::ffi::c_char, value: *mut std::ffi::c_char) -> i32;
        }
        let mut v = [0 as std::ffi::c_char; 92];
        // SAFETY: PROP_VALUE_MAX is 92 bytes, NUL included.
        return unsafe { __system_property_get(name.as_ptr(), v.as_mut_ptr()) } == 1 && v[0] == b'1' as std::ffi::c_char;
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = name;
        false
    }
}

fn log(msg: &str) {
    #[cfg(target_os = "android")]
    {
        extern "C" {
            fn __android_log_write(prio: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
        }
        let text = std::ffi::CString::new(msg).unwrap_or_default();
        // SAFETY: both strings are NUL-terminated and outlive the call. 4 = ANDROID_LOG_INFO.
        unsafe { __android_log_write(4, c"Hentak".as_ptr(), text.as_ptr()) };
    }
    #[cfg(not(target_os = "android"))]
    let _ = msg;
}

pub fn init(post: PostFn) {
    SHARED.post.store(post as *mut (), Ordering::Release);
}

fn post(uid: i32, kind: i32, intensity: f32, sharpness: f32, track: usize, levels: &[f32]) {
    let p = SHARED.post.load(Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: only `init` stores here, and only a `PostFn`.
        let f: PostFn = unsafe { std::mem::transmute::<*mut (), PostFn>(p) };
        f(uid, kind, intensity, sharpness, track, levels.len() as i32, levels.as_ptr());
    }
}

impl Tap {
    pub fn new() -> Arc<Tap> {
        let t = Arc::new(Tap {
            ring: Ring::new(RING),
            uid: AtomicI32::new(0),
            sens: AtomicU32::new(0),
            rate: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            fed: AtomicU64::new(0),
            fed_ns: AtomicU64::new(0),
            taken: AtomicU64::new(0),
            scratch: UnsafeCell::new([0.0; BATCH]),
        });
        SHARED.taps.lock().unwrap().push(t.clone());
        SHARED.worker.get_or_init(|| {
            std::thread::Builder::new().name("hentak".into()).spawn(worker).expect("hentak worker").thread().clone()
        });
        t
    }

    pub fn release(self: &Arc<Self>) {
        SHARED.taps.lock().unwrap().retain(|t| !Arc::ptr_eq(t, self));
    }

    /// Mixer thread: no locks, no allocation.
    pub fn feed(&self, uid: i32, sens: f32, pcm: Pcm<'_>, channels: usize, rate: u32) {
        if channels == 0 || rate < 8000 {
            return;
        }
        self.uid.store(uid, Ordering::Relaxed);
        self.sens.store(sens.to_bits(), Ordering::Relaxed);
        if self.rate.swap(rate, Ordering::Relaxed) != rate {
            self.epoch.fetch_add(1, Ordering::Release);
        }
        // SAFETY: see the Sync impl.
        let scratch = unsafe { &mut *self.scratch.get() };
        let scale = 1.0 / channels as f32;
        let mut took = 0;
        match pcm {
            Pcm::I16(s) => {
                for chunk in s.chunks(BATCH * channels) {
                    let n = chunk.len() / channels;
                    for (o, f) in scratch.iter_mut().zip(chunk.chunks_exact(channels)) {
                        *o = f.iter().map(|&v| v as i32).sum::<i32>() as f32 * (scale / 32768.0);
                    }
                    took += self.ring.push(&scratch[..n]);
                }
            }
            Pcm::F32(s) => {
                for chunk in s.chunks(BATCH * channels) {
                    let n = chunk.len() / channels;
                    for (o, f) in scratch.iter_mut().zip(chunk.chunks_exact(channels)) {
                        *o = f.iter().sum::<f32>() * scale;
                    }
                    took += self.ring.push(&scratch[..n]);
                }
            }
        }
        self.fed_ns.store(mono_ns(), Ordering::Relaxed);
        self.fed.fetch_add(took as u64, Ordering::Release);
        if let Some(w) = SHARED.worker.get() {
            w.unpark();
        }
    }
}

/// The tagger session (the vibrator HAL's `ITagger`), or None when it goes away.
pub fn set_tagger(session: Option<Session>) {
    *SHARED.tagger.lock().unwrap() = session.map(Arc::new);
    SHARED.tagger_gen.fetch_add(1, Ordering::Release);
}

/// The armed game's sound calls (framefx/sounds), or None when it has none.
pub fn set_sounds(uid: i32, sounds: Option<Sounds>) {
    let table = SHARED.events.lock().unwrap().get(&uid).and_then(|e| e.table.clone());
    *SHARED.sounds.lock().unwrap() = sounds.map(|mut s| {
        s.set_table(table);
        s.set_attached(mono_ns());
        (uid, Arc::new(Mutex::new(s)))
    });
    SHARED.sounds_gen.fetch_add(1, Ordering::Release);
}

/// Where a game's event table is (hentak_scan's, beside its catalog), or None to forget it.
pub fn set_events(uid: i32, path: Option<std::path::PathBuf>) {
    {
        let mut m = SHARED.events.lock().unwrap();
        match path {
            Some(path) => {
                m.insert(uid, Events { path, stamp: None, table: None });
            }
            None => {
                m.remove(&uid);
            }
        }
    }
    refresh_events();
}

/// Reads event tables that changed on disk (a scan that finished while its game plays) and hands
/// them to the game's sound calls.
fn refresh_events() {
    let mut changed: Vec<(i32, Option<Arc<EventTable>>)> = Vec::new();
    for (&uid, e) in SHARED.events.lock().unwrap().iter_mut() {
        let stamp = std::fs::metadata(&e.path).ok().and_then(|m| Some((m.len(), m.modified().ok()?)));
        if stamp == e.stamp {
            continue;
        }
        e.stamp = stamp;
        e.table = stamp.and_then(|_| std::fs::read(&e.path).ok()).and_then(|b| crate::sounds::decode_table(&b)).map(|t| Arc::new(t.1));
        changed.push((uid, e.table.clone()));
    }
    let current = SHARED.sounds.lock().unwrap().clone();
    if let Some((uid, s)) = current {
        if let Some((_, table)) = changed.into_iter().find(|c| c.0 == uid) {
            s.lock().unwrap().set_table(table);
        }
    }
}

pub fn set_catalog(uid: i32, catalog: Option<Catalog>) {
    let mut m = SHARED.catalogs.lock().unwrap();
    match catalog {
        Some(c) => m.insert(uid, Arc::new(c)),
        None => m.remove(&uid),
    };
    SHARED.catalog_gen.fetch_add(1, Ordering::Release);
}

pub fn dump() -> String {
    let m = SHARED.catalogs.lock().unwrap();
    let mut uids: Vec<_> = m
        .iter()
        .map(|(u, c)| format!("{u}:{:?}{}", c.sounds, c.music.as_ref().map(|i| format!("+{} tracks", i.tracks())).unwrap_or_default()))
        .collect();
    uids.sort();
    let v: Vec<u64> = SHARED.verdicts.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let g: Vec<u64> = SHARED.game.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let game = match &*SHARED.sounds.lock().unwrap() {
        Some((uid, s)) => {
            let s = s.lock().unwrap();
            format!("{uid} posts={} named={} table={} learnt={}", s.read, s.named, s.table_len(), s.learnt_len())
        }
        None => "off".into(),
    };
    format!(
        "v3 catalogs [{}] fired={} quieted={} music={} playing: {} | tagger {} kick={} swish={} stream={} quiet={} rules={} music={} late={} | game {} onset={} placed={} quiet={} open={}",
        uids.join(" "),
        SHARED.fired.load(Ordering::Relaxed),
        SHARED.quieted.load(Ordering::Relaxed),
        SHARED.music.load(Ordering::Relaxed),
        SHARED.music_status.lock().unwrap(),
        if SHARED.tagger.lock().unwrap().is_some() { "on" } else { "off" },
        v[0], v[1], v[2], v[3], v[4], v[5], v[6],
        game, g[0], g[1], g[2], g[3]
    )
}

struct Out {
    uid: i32,
    track: usize,
}

impl Sink for Out {
    fn event(&mut self, kind: Kind, intensity: f32, sharpness: f32) {
        post(self.uid, kind as i32, intensity, sharpness, 0, &[]);
    }
    fn levels(&mut self, levels: &[f32]) {
        post(self.uid, LEVELS, 0.0, 0.0, self.track, levels);
    }
}

/// The onset classifier of a catalogued game, on the decimated signal.
struct Classifier {
    catalog: Arc<Catalog>,
    /// The detector's clock (ms) when this started, so verdicts and hits share one timeline.
    start_ms: u64,
    front: Front,
    ring: Ring,
    mel: Mel,
    onset: Onset,
    hist: [Frame; 16],
    t: u64,
    pending: VecDeque<u64>,
    /// (onset ms, quiet probability) of recent onsets.
    verdicts: VecDeque<(u64, f32)>,
    hold_until: u64,
    buf: Vec<f32>,
    matcher: Option<Matcher>,
}

impl Classifier {
    fn new(catalog: Arc<Catalog>, rate: u32, start_ms: u64) -> Self {
        Self {
            matcher: catalog.music.as_ref().map(|_| Matcher::new(Front::out_rate(rate), start_ms)),
            catalog,
            start_ms,
            front: Front::new(rate),
            ring: Ring::new(8192),
            mel: Mel::new(Front::out_rate(rate)),
            onset: Onset::new(OnsetCfg::default()),
            hist: [Frame::default(); 16],
            t: 0,
            pending: VecDeque::new(),
            verdicts: VecDeque::new(),
            hold_until: 0,
            buf: vec![0.0; 8192],
        }
    }

    fn push(&mut self, x: &[f32]) {
        self.front.feed(Pcm::F32(x), 1, &self.ring);
        let n = self.ring.pop(&mut self.buf);
        if let (Some(m), Some(index)) = (self.matcher.as_mut(), self.catalog.music.as_ref()) {
            m.push(index, &self.buf[..n]);
        }
        let ctx = self.catalog.cfg.ctx.min(CTX_MAX);
        let start_ms = self.start_ms;
        let Self { mel, onset, hist, t, pending, verdicts, hold_until, catalog, buf, matcher, .. } = self;
        // A beat of the known music is no line of dialogue: it neither holds nor quiets.
        let music = |ms: u64| matches!((&*matcher, &catalog.music), (Some(m), Some(index)) if m.explains(index, ms));
        let (enter, stay) = thresholds(catalog, matcher);
        mel.push(&buf[..n], |f| {
            hist[(*t % 16) as usize] = *f;
            if onset.step(f).is_some() {
                pending.push_back(*t);
            }
            while let Some(&t0) = pending.front() {
                if *t < t0 + ctx as u64 - 1 {
                    break;
                }
                pending.pop_front();
                let mut patch = [Frame::default(); CTX_MAX];
                for (k, p) in patch.iter_mut().take(ctx).enumerate() {
                    *p = hist[((t0 + k as u64) % 16) as usize];
                }
                let before = if t0 >= 2 { hist[((t0 - 2) % 16) as usize] } else { Frame::default() };
                let p = catalog.prob(&embed(&patch[..ctx], &before, &catalog.cfg));
                let ms = start_ms + t0 * crate::mel::FRAME_MS as u64;
                let p = if music(ms) { 0.0 } else { p };
                if p > enter || (p > stay && *hold_until > ms) {
                    *hold_until = ms + catalog.hold_ms as u64;
                }
                verdicts.push_back((ms, p));
            }
            *t += 1;
        });
        let now = self.decided_until();
        while self.verdicts.front().is_some_and(|v| v.0 + 200 < now) {
            self.verdicts.pop_front();
        }
    }

    fn decided_until(&self) -> u64 {
        self.start_ms + self.t * crate::mel::FRAME_MS as u64
    }

    /// Whether a hit with this onset stays quiet.
    fn quiet(&self, onset_ms: u64) -> bool {
        let near = self.verdicts.iter().filter(|v| v.0.abs_diff(onset_ms) <= NEAR_MS).map(|v| v.1).fold(None, |a: Option<f32>, p| Some(a.map_or(p, |a| a.max(p))));
        let (enter, stay) = thresholds(&self.catalog, &self.matcher);
        near.is_some_and(|p| p > enter) || (self.hold_until > onset_ms && near.is_none_or(|p| p > stay))
    }

    /// Whether the matcher knows a track playing now.
    fn locked(&self) -> bool {
        self.matcher.as_ref().is_some_and(|m| !m.locks().is_empty())
    }

    /// Whether the game's music, playing now, makes an onset this loud there.
    fn music(&self, onset_ms: u64) -> bool {
        match (&self.matcher, &self.catalog.music) {
            (Some(m), Some(index)) => m.explains(index, onset_ms),
            _ => false,
        }
    }

    fn music_status(&self) -> String {
        let (Some(m), Some(index)) = (&self.matcher, &self.catalog.music) else { return String::new() };
        let now = m.frames() as i64;
        m.locks()
            .iter()
            .map(|l| format!("{} @ {:.1} s {:+.0} dB", index.name(l.track), (now + l.offset) as f32 * crate::music::FRAME_MS as f32 / 1000.0, l.gain))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Enter and stay thresholds: music under an onset pulls its embedding toward the quiet side.
fn thresholds(catalog: &Catalog, matcher: &Option<Matcher>) -> (f32, f32) {
    if matcher.as_ref().is_some_and(|m| !m.locks().is_empty()) {
        (MUSIC_ENTER, MUSIC_STAY)
    } else {
        (catalog.enter, catalog.stay)
    }
}

/// One track's detection, off the mixer thread: v2 alone, or v2 hits held for the catalog's
/// verdict.
pub struct Detector {
    rate: u32,
    tap: Tap2,
    classifier: Option<Classifier>,
    /// The tagger session this track feeds (48 kHz only), and the onset it was last asked about.
    tagger: Option<Arc<Session>>,
    asked: Option<u64>,
    /// The game's own sound calls, and where the end of the audio handed to `process` sits on
    /// their clock (CLOCK_MONOTONIC ns).
    sounds: Option<Arc<Mutex<Sounds>>>,
    anchor_ns: u64,
    /// Whether this track plays the game's hits: the loudest of the game's tracks.
    pub primary: bool,
    /// The game's vibrating posts waiting for their sound: post time (CLOCK_MONOTONIC ns), class.
    waiting: VecDeque<(u64, Class)>,
    /// From a post to its sound's onset in this track, learnt from the onsets that met their post.
    latency_ns: u64,
    /// The loudest game hit lately, dBFS: the top of their range.
    game_ref_db: f32,
    /// The loudest onset lately, dB, for learning ids.
    learn_ref_db: f32,
    /// Mean square of the audio, slowly: which of a game's tracks is its mix.
    loudness: f32,
    /// When set, every decided hit: onset ms and verdict (0 fired, 1 quiet, 2 music).
    pub trace: Option<Vec<(u64, usize)>>,
}

/// A post's sound reaches the track at least this late, and an onset this late is still its own.
const GAME_LAG_MIN_NS: u64 = 15_000_000;
const GAME_LAG_MAX_NS: u64 = 320_000_000;
/// The latency until learnt, and its bounds.
const GAME_LATENCY_NS: u64 = 120_000_000;
const GAME_LATENCY_RANGE: (u64, u64) = (40_000_000, 250_000_000);
/// An onset is put down to the ids posted within this of the latency before it.
const GAME_LEARN_EARLY_NS: u64 = 70_000_000;
const GAME_LEARN_LATE_NS: u64 = 90_000_000;
/// A post plays where its sound should be once its onset is this overdue.
const GAME_SLACK_NS: u64 = 40_000_000;
/// Posts this old when taken are a backlog, never played.
const GAME_STALE_NS: u64 = 300_000_000;
/// Posts this close together are one hit.
const GAME_MERGE_NS: u64 = 60_000_000;
/// A hit's level: its body's peak over this window against the loudest lately, which falls by
/// GAME_REF_DECAY per second; GAME_RANGE_DB under it is the floor.
const GAME_PEAK_MS: usize = 40;
const GAME_RANGE_DB: f32 = 30.0;
const GAME_REF_DECAY_DB: f32 = 1.5;
/// Intensity = (floor + (1 - floor) · level^curve) · the class's weight: a quiet sound stays soft,
/// a loud one goes to the top.
const GAME_FLOOR: f32 = 0.12;
const GAME_CURVE: f32 = 1.5;

/// How a class the game named plays, its weight against the others and its sharpness when the
/// audio gives none.
fn game_play(class: Class) -> (Play, f32, f32) {
    match class {
        Class::Explosion => (Play::Blast, 1.0, 0.3),
        Class::Gun => (Play::Kick, 1.0, 0.9),
        Class::Impact => (Play::Kick, 0.95, 0.7),
        Class::Skill => (Play::Kick, 0.9, 0.55),
        Class::Fire => (Play::Stream, 0.7, 0.2),
        _ => (Play::Swish, 0.6, 0.3),
    }
}

impl Detector {
    pub fn new(rate: u32) -> Self {
        Self {
            rate,
            tap: Tap2::new(),
            classifier: None,
            tagger: None,
            asked: None,
            sounds: None,
            anchor_ns: 0,
            primary: true,
            waiting: VecDeque::new(),
            latency_ns: GAME_LATENCY_NS,
            game_ref_db: -60.0,
            learn_ref_db: -60.0,
            loudness: 0.0,
            trace: None,
        }
    }

    /// The game's own sound calls, which settle hits before anything else.
    pub fn set_sounds(&mut self, sounds: Option<Arc<Mutex<Sounds>>>) {
        self.sounds = sounds;
    }

    /// Where the last sample of the next `process` call sits on CLOCK_MONOTONIC.
    pub fn set_anchor(&mut self, ns: u64) {
        self.anchor_ns = ns;
    }

    /// Whether the game is posting its sound calls now.
    fn game_live(&self) -> bool {
        self.anchor_ns != 0 && self.sounds.as_ref().is_some_and(|s| s.lock().unwrap().live(self.anchor_ns))
    }

    /// With the game's calls. Each vibrating event it posts plays once: at the first onset its
    /// sound makes in this track or, when the mix hides that, where its sound should be by now.
    /// Other onsets stay quiet, but for those beside an event known only by its id, which the
    /// catalog and the rules decide. Only the game's loudest track plays its events.
    fn process_game(&mut self, x: &[f32], sens: f32, out: &mut impl Sink) -> [u64; 3] {
        let mut n = [0u64; 3];
        let Some(sounds) = self.sounds.clone() else { return n };
        let rate = self.rate.max(1) as u64;
        let end_ms = self.tap.now_ms() + x.len() as u64 * 1000 / rate;
        let anchor = self.anchor_ns;
        let at = |ms: u64| anchor.saturating_sub(end_ms.saturating_sub(ms) * 1_000_000);
        self.game_ref_db -= GAME_REF_DECAY_DB * x.len() as f32 / rate as f32;
        self.learn_ref_db -= GAME_REF_DECAY_DB * x.len() as f32 / rate as f32;
        if self.primary {
            let fresh = sounds.lock().unwrap().take_vibrating(anchor.saturating_sub(GAME_STALE_NS));
            for (t, c) in fresh {
                match self.waiting.back_mut() {
                    Some(last) if t < last.0 + GAME_MERGE_NS => {
                        if c.rank() > last.1.rank() {
                            last.1 = c;
                        }
                    }
                    _ => self.waiting.push_back((t, c)),
                }
            }
        } else {
            self.waiting.clear();
        }
        self.tap.defer = true;
        // The game says what plays: a low band that stays up (its BGM's bass) is no rumble.
        self.tap.bed = true;
        for chunk in x.chunks((self.rate / 200).max(1) as usize) {
            self.tap.feed(sens, chunk, self.rate, out);
            if let Some(cls) = self.classifier.as_mut() {
                cls.push(chunk);
            }
            if let Some(p) = self.tap.pending() {
                let onset = at(p.onset_ms);
                if self.primary {
                    let db = self.tap.body_peak_db(GAME_PEAK_MS);
                    self.learn_ref_db = self.learn_ref_db.max(db);
                    let lag = self.latency_ns.saturating_sub(GAME_LEARN_EARLY_NS).max(GAME_LAG_MIN_NS)
                        ..=(self.latency_ns + GAME_LEARN_LATE_NS).min(GAME_LAG_MAX_NS);
                    sounds.lock().unwrap().learn(onset, lag, db - self.learn_ref_db);
                }
                if let Some(i) = self.waiting.iter().position(|h| onset >= h.0 + GAME_LAG_MIN_NS && onset <= h.0 + GAME_LAG_MAX_NS) {
                    let (t, class) = self.waiting.remove(i).unwrap();
                    let lag = onset - t;
                    self.latency_ns = ((self.latency_ns * 4 + lag) / 5).clamp(GAME_LATENCY_RANGE.0, GAME_LATENCY_RANGE.1);
                    self.play_game(class, Some(p.sharpness()), lag, p.onset_ms, &mut n, out);
                    SHARED.game[0].fetch_add(1, Ordering::Relaxed);
                } else if sounds.lock().unwrap().evidence(onset) == Evidence::Unknown {
                    let quiet = match self.classifier.as_ref() {
                        Some(cls) if cls.decided_until() >= p.onset_ms + VERDICT_MS => {
                            if cls.quiet(p.onset_ms) {
                                1
                            } else if cls.music(p.onset_ms) {
                                2
                            } else {
                                0
                            }
                        }
                        Some(_) => continue,
                        None => 0,
                    };
                    SHARED.game[3].fetch_add(1, Ordering::Relaxed);
                    self.settle(p.onset_ms, quiet, Verdict::Rules, 1.0, &mut n, out);
                } else {
                    SHARED.game[2].fetch_add(1, Ordering::Relaxed);
                    self.settle(p.onset_ms, 1, Verdict::Quiet, 1.0, &mut n, out);
                }
            }
            let now = at(self.tap.now_ms());
            while self.waiting.front().is_some_and(|h| h.0 + self.latency_ns + GAME_SLACK_NS <= now) {
                let (t, class) = self.waiting.pop_front().unwrap();
                let now_ms = self.tap.now_ms();
                self.play_game(class, None, now - t, now_ms, &mut n, out);
                SHARED.game[1].fetch_add(1, Ordering::Relaxed);
            }
        }
        n
    }

    /// Plays a hit the game named, as loud as its sound against the game's loudest lately.
    #[allow(clippy::too_many_arguments)]
    fn play_game(&mut self, class: Class, sharpness: Option<f32>, lag_ns: u64, at_ms: u64, n: &mut [u64; 3], out: &mut impl Sink) {
        let (play, weight, sharp) = game_play(class);
        let db = self.tap.body_peak_db(GAME_PEAK_MS);
        self.game_ref_db = self.game_ref_db.max(db);
        let level = (1.0 - (self.game_ref_db - db) / GAME_RANGE_DB).clamp(0.0, 1.0);
        let intensity = (GAME_FLOOR + (1.0 - GAME_FLOOR) * level.powf(GAME_CURVE)) * weight;
        self.tap.play(play, intensity, sharpness.unwrap_or(sharp), out);
        n[0] += 1;
        if let Some(t) = self.trace.as_mut() {
            t.push((at_ms, 0));
        }
        if SHARED.trace.load(Ordering::Relaxed) {
            let how = if sharpness.is_some() { "onset" } else { "placed" };
            log(&format!("game {class:?} {how} +{} ms, {db:.1} dB: {intensity:.2}", lag_ns / 1_000_000));
        }
    }

    /// Mean square of the audio over about the last second.
    pub fn loudness(&self) -> f32 {
        self.loudness
    }

    /// Settles the waiting hit: quiet (1, 2) or as `verdict`.
    fn settle(&mut self, onset_ms: u64, quiet: usize, verdict: Verdict, gain: f32, n: &mut [u64; 3], out: &mut impl Sink) {
        n[quiet] += 1;
        if let Some(t) = self.trace.as_mut() {
            t.push((onset_ms, quiet));
        }
        if quiet > 0 {
            self.tap.resolve(false, out);
        } else {
            self.tap.resolve_as(verdict, gain, out);
        }
    }

    /// Feeds this track's audio to the tagger and lets its verdicts settle hits; only at the
    /// session's 48 kHz.
    pub fn set_tagger(&mut self, session: Option<Arc<Session>>) {
        self.tagger = session.filter(|_| self.rate == tagger::shm::RATE);
        self.asked = None;
    }

    pub fn set_catalog(&mut self, catalog: Option<Arc<Catalog>>) {
        let start = self.tap.now_ms();
        self.classifier = catalog.map(|c| Classifier::new(c, self.rate, start));
    }

    /// Music locks ended: no pairs, track over, music gone.
    pub fn music_drops(&self) -> [u32; 3] {
        self.classifier.as_ref().and_then(|c| c.matcher.as_ref()).map_or([0; 3], |m| m.drops)
    }

    /// The music tracks playing, where and how loud; empty when none or no catalog.
    pub fn music_status(&self) -> String {
        self.classifier.as_ref().map(|c| c.music_status()).unwrap_or_default()
    }

    /// Native-rate mono. Returns hits fired, kept quiet as voice or UI, and kept quiet as music.
    pub fn process(&mut self, x: &[f32], sens: f32, out: &mut impl Sink) -> [u64; 3] {
        let ms2 = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
        self.loudness += (ms2 - self.loudness) * (x.len() as f32 / self.rate.max(1) as f32).min(1.0);
        if self.game_live() {
            return self.process_game(x, sens, out);
        }
        if self.tagger.is_some() {
            return self.process_tagged(x, sens, out);
        }
        let mut n = [0u64; 3];
        if self.classifier.is_none() {
            self.tap.defer = false;
            self.tap.bed = false;
            self.tap.resolve(true, out);
            self.tap.feed(sens, x, self.rate, out);
            return n;
        }
        self.tap.defer = true;
        for chunk in x.chunks((self.rate / 200).max(1) as usize) {
            match self.classifier.as_mut() {
                Some(cls) => {
                    self.tap.bed = cls.music(self.tap.now_ms().saturating_sub(VERDICT_MS));
                    self.tap.feed(sens, chunk, self.rate, out);
                    cls.push(chunk);
                }
                None => {
                    self.tap.bed = false;
                    self.tap.feed(sens, chunk, self.rate, out);
                }
            }
            let Some(p) = self.tap.pending() else { continue };
            let quiet = match self.classifier.as_ref() {
                Some(cls) if cls.decided_until() >= p.onset_ms + VERDICT_MS => {
                    if cls.quiet(p.onset_ms) {
                        1
                    } else if cls.music(p.onset_ms) {
                        2
                    } else {
                        0
                    }
                }
                Some(_) => continue,
                None => 0,
            };
            self.settle(p.onset_ms, quiet, Verdict::Rules, 1.0, &mut n, out);
        }
        n
    }

    /// With the tagger: hits wait for its verdict on the window ending 20 ms after their onset
    /// (asked for once that audio is in), except during a burst, which kicks at once. A hit it
    /// hasn't answered by TAGGER_TIMEOUT_MS plays by the catalog's verdict, or the rules.
    fn process_tagged(&mut self, x: &[f32], sens: f32, out: &mut impl Sink) -> [u64; 3] {
        let session = self.tagger.clone().unwrap();
        let per_ms = (self.rate / 1000) as u64;
        let mut n = [0u64; 3];
        for chunk in x.chunks((self.rate / 200).max(1) as usize) {
            session.write(chunk);
            let latest = session.result();
            let end = session.written();
            let fresh = latest.filter(|v| v.end + TAGGER_FRESH_MS * per_ms >= end);
            let burst = fresh.is_some_and(|v| tagger::burst(&v));
            self.tap.defer = !burst;
            let heard = fresh.is_some_and(|v| tagger::bed(&v));
            if let Some(cls) = self.classifier.as_mut() {
                self.tap.bed = heard || cls.music(self.tap.now_ms().saturating_sub(VERDICT_MS));
                self.tap.feed(sens, chunk, self.rate, out);
                cls.push(chunk);
            } else {
                self.tap.bed = heard;
                self.tap.feed(sens, chunk, self.rate, out);
            }
            let Some(p) = self.tap.pending() else { continue };
            let now = self.tap.now_ms();
            let want = end - now.saturating_sub(p.onset_ms + VERDICT_MS).min(end / per_ms) * per_ms;
            if self.asked != Some(p.onset_ms) && now >= p.onset_ms + VERDICT_MS {
                session.request(want);
                self.asked = Some(p.onset_ms);
            }
            let answer = latest.filter(|v| v.end >= want && self.asked == Some(p.onset_ms));
            let (verdict, gain) = match answer {
                Some(v) => tagger::verdict(&v),
                None if now >= p.onset_ms + TAGGER_TIMEOUT_MS => {
                    SHARED.verdicts[6].fetch_add(1, Ordering::Relaxed);
                    (Verdict::Rules, 1.0)
                }
                None => continue,
            };
            if answer.is_some() {
                let k = [Verdict::Hit, Verdict::Swing, Verdict::Stream, Verdict::Quiet, Verdict::Rules, Verdict::Music].iter().position(|v| *v == verdict).unwrap();
                SHARED.verdicts[k].fetch_add(1, Ordering::Relaxed);
            }
            let decided = self.classifier.as_ref().filter(|c| c.decided_until() >= p.onset_ms + VERDICT_MS);
            let rules = |c: &Classifier| if c.quiet(p.onset_ms) { 1 } else if c.music(p.onset_ms) { 2 } else { 0 };
            let quiet = match verdict {
                Verdict::Rules => decided.map_or(0, rules),
                // Music nobody knows: every onset in it is the music's own.
                Verdict::Music => decided.filter(|c| c.locked()).map_or(2, rules),
                Verdict::Quiet => 1,
                _ => 0,
            };
            self.settle(p.onset_ms, quiet, verdict, gain, &mut n, out);
        }
        n
    }
}

struct Track {
    epoch: u32,
    catalog_gen: u32,
    tagger_gen: u32,
    sounds_gen: u32,
    det: Detector,
}

fn worker() {
    // SAFETY: a libc call on plain integers; PRIO_PROCESS (0) with who 0 is this thread on Linux.
    unsafe { setpriority(0, 0, WORKER_NICE) };
    let mut tracks: HashMap<usize, Track> = HashMap::new();
    let mut buf = vec![0f32; 4096];
    // The one track feeding the tagger: the first 48 kHz track with audio, until it goes away.
    let mut source: Option<usize> = None;
    let mut pass = 0u32;
    loop {
        std::thread::park_timeout(Duration::from_millis(20));
        pass = pass.wrapping_add(1);
        if pass % 100 == 0 {
            refresh_events();
            SHARED.trace.store(debug_flag(c"debug.hentak.trace"), Ordering::Relaxed);
        }
        let taps: Vec<Arc<Tap>> = SHARED.taps.lock().unwrap().clone();
        tracks.retain(|id, _| taps.iter().any(|t| Arc::as_ptr(t) as usize == *id));
        if source.is_some_and(|s| !tracks.contains_key(&s)) {
            source = None;
        }
        let gen = SHARED.catalog_gen.load(Ordering::Acquire);
        let tgen = SHARED.tagger_gen.load(Ordering::Acquire);
        let sgen = SHARED.sounds_gen.load(Ordering::Acquire);
        let sounds = SHARED.sounds.lock().unwrap().clone();
        if let Some((_, s)) = &sounds {
            s.lock().unwrap().poll();
        }
        // Each game's loudest track plays its own hits.
        let mut loudest: HashMap<i32, (usize, f32)> = HashMap::new();
        for tap in &taps {
            let id = Arc::as_ptr(tap) as usize;
            if let Some(tr) = tracks.get(&id) {
                let l = tr.det.loudness();
                let e = loudest.entry(tap.uid.load(Ordering::Relaxed)).or_insert((id, l));
                if l > e.1 {
                    *e = (id, l);
                }
            }
        }
        for tap in &taps {
            let id = Arc::as_ptr(tap) as usize;
            let epoch = tap.epoch.load(Ordering::Acquire);
            let rate = tap.rate.load(Ordering::Relaxed);
            let uid = tap.uid.load(Ordering::Relaxed);
            let sens = f32::from_bits(tap.sens.load(Ordering::Relaxed));
            let tr = tracks.entry(id).or_insert_with(|| Track {
                epoch: epoch.wrapping_sub(1),
                catalog_gen: gen,
                tagger_gen: tgen.wrapping_sub(1),
                sounds_gen: sgen.wrapping_sub(1),
                det: Detector::new(rate),
            });
            if tr.epoch != epoch {
                *tr = Track {
                    epoch,
                    catalog_gen: gen.wrapping_sub(1),
                    tagger_gen: tgen.wrapping_sub(1),
                    sounds_gen: sgen.wrapping_sub(1),
                    det: Detector::new(rate),
                };
                if source == Some(id) {
                    source = None;
                }
            }
            if tr.catalog_gen != gen {
                tr.catalog_gen = gen;
                tr.det.set_catalog(SHARED.catalogs.lock().unwrap().get(&uid).cloned());
            }
            if tr.sounds_gen != sgen {
                tr.sounds_gen = sgen;
                tr.det.set_sounds(sounds.as_ref().filter(|(u, _)| *u == uid).map(|(_, s)| s.clone()));
            }
            if tr.tagger_gen != tgen {
                tr.tagger_gen = tgen;
                let s = if source == Some(id) { SHARED.tagger.lock().unwrap().clone() } else { None };
                tr.det.set_tagger(s);
            }
            tr.det.primary = loudest.get(&uid).is_none_or(|e| e.0 == id);
            let mut out = Out { uid, track: id };
            let mut had = false;
            loop {
                let n = tap.ring.pop(&mut buf);
                if n == 0 {
                    break;
                }
                had = true;
                // The last sample popped sits as far before the newest one fed as the backlog.
                let taken = tap.taken.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
                let fed = tap.fed.load(Ordering::Acquire);
                let fed_ns = tap.fed_ns.load(Ordering::Relaxed);
                let behind = fed.saturating_sub(taken) * 1_000_000_000 / rate.max(1) as u64;
                tr.det.set_anchor(fed_ns.saturating_sub(behind));
                let [fired, quieted, music] = tr.det.process(&buf[..n], sens, &mut out);
                SHARED.fired.fetch_add(fired, Ordering::Relaxed);
                SHARED.quieted.fetch_add(quieted, Ordering::Relaxed);
                SHARED.music.fetch_add(music, Ordering::Relaxed);
            }
            if had && source.is_none() && rate == tagger::shm::RATE {
                source = Some(id);
                tr.tagger_gen = tgen.wrapping_sub(1); // links on the next pass
            }
            let status = tr.det.music_status();
            if !status.is_empty() {
                *SHARED.music_status.lock().unwrap() = status;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;
    const S: u64 = 1_000_000_000;

    #[derive(Default)]
    struct Rec(usize);

    impl Sink for Rec {
        fn event(&mut self, _: Kind, _: f32, _: f32) {
            self.0 += 1;
        }
        fn levels(&mut self, _: &[f32]) {}
    }

    /// Shots, each a crack and a thump out of silence, at these seconds.
    fn shots(secs: f32, at: &[f32]) -> Vec<f32> {
        let mut x = vec![0f32; (secs * RATE as f32) as usize];
        let mut r = 7u64;
        for &a in at {
            let start = (a * RATE as f32) as usize;
            for k in 0..RATE as usize / 10 {
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = (r >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
                let t = k as f32 / RATE as f32;
                x[start + k] += 0.5 * noise * (-t / 0.004).exp() + 0.4 * (2.0 * std::f32::consts::PI * 70.0 * t).sin() * (-t / 0.03).exp();
            }
        }
        x
    }

    #[test]
    fn the_games_calls_settle_hits() {
        // The audio's first sample is at 100 s on the calls' clock.
        let t0 = 100 * S;
        let ms = |s: f32| t0 + (s * 1000.0) as u64 * 1_000_000;
        let posts = [
            (ms(0.0), 1, "Ev_bgm_battle"),
            (ms(0.42), 2, "Play_Gun_Fire"),     // shot at 0.5: fires
            (ms(1.42), 3, "Ev_sfx_ui_click"),   // shot at 1.5: quiet
            (ms(2.42), 2, "Play_Gun_Fire"),     // shot at 2.5: fires
            (ms(3.42), 4, ""),                  // shot at 3.5: an id only, the rules
            (ms(4.42), 2, "Play_Gun_Fire"),     // no onset: plays where its sound should be
                                                // shot at 5.5: nothing new: quiet
        ];
        let x = shots(6.0, &[0.5, 1.5, 2.5, 3.5, 5.5]);
        let mut d = Detector::new(RATE);
        d.set_sounds(Some(Arc::new(Mutex::new(Sounds::from_posts(&posts)))));
        d.trace = Some(Vec::new());
        let mut rec = Rec::default();
        for (k, c) in x.chunks(RATE as usize / 50).enumerate() {
            d.set_anchor(t0 + ((k + 1) * c.len()) as u64 * S / RATE as u64);
            d.process(c, 1.0, &mut rec);
        }
        let trace = d.trace.unwrap();
        // By shot: a quiet crack lets its thump through as an onset of its own, quiet too.
        let by_shot = |q: bool| {
            let mut v: Vec<u64> = trace.iter().filter(|t| (t.1 > 0) == q).map(|t| t.0 / 100).collect();
            v.dedup();
            v
        };
        let (fired, quiet) = (by_shot(false), by_shot(true));
        assert_eq!(fired, [5, 25, 35, 45], "trace {trace:?}");
        assert_eq!(quiet, [15, 55], "trace {trace:?}");
    }
}
