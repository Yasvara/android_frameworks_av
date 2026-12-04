//! A game's own sound calls as evidence for its hits. framefx/sounds, inside the game, records the
//! events it posts into a ring this side maps read-only (system_server hands it over). An onset
//! right after the game started a gun, a blast or a skill plays; any other onset stays quiet: one
//! after only music, UI, a voice line or a named sound of no vibrating kind, or after no new event
//! at all (a beat of the music, which plays on from one event, an ambience loop). An event known
//! only by its id leaves the hit to the tagger, and so does everything while the game posts nothing.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{fence, AtomicU64, Ordering};

// Mirrors frameworks/libs/framefx/sounds/rust/src/ring.rs.
const MAGIC: u32 = u32::from_le_bytes(*b"FXSN");
const VERSION: u32 = 1;
const HEADER: usize = 4096;
const RECORD: usize = 128;
const TEXT: usize = 88;
const POST: u32 = 1;
const NAME: u32 = 8;

/// Events this long before an onset can be its sound: the engine's frame, its buffer and the
/// track's.
const BEFORE_NS: u64 = 400_000_000;
/// ...and this long after it: the two clocks' jitter.
const AFTER_NS: u64 = 30_000_000;
/// A game silent this long posts nothing this side can use: its hooks are gone, or another engine
/// plays. Menus may go minutes with only their music.
const LIVE_NS: u64 = 600_000_000_000;
/// Posts kept behind the newest: the window, and the worker running behind the audio.
const KEEP_NS: u64 = BEFORE_NS + 2_000_000_000;

/// What a sound is, in the tagger's label order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Gun,
    Explosion,
    Impact,
    Swing,
    Skill,
    Fire,
    Footstep,
    Engine,
    Ui,
    Voice,
    Music,
    Ambience,
}

impl Class {
    pub fn vibrates(self) -> bool {
        matches!(self, Class::Gun | Class::Explosion | Class::Impact | Class::Swing | Class::Skill | Class::Fire)
    }

    /// Which of several starting at once makes the hit.
    pub(crate) fn rank(self) -> u8 {
        match self {
            Class::Explosion => 6,
            Class::Gun => 5,
            Class::Impact => 4,
            Class::Fire => 3,
            Class::Skill => 2,
            Class::Swing => 1,
            _ => 0,
        }
    }
}

/// What an event name says, by its words, first what the sound is for (a voice line, the music,
/// the UI), then what it depicts, so a voiced attack stays a voice line. None for a name that
/// says neither; `Some(None)` for a call that starts no sound (stop, set, mute).
pub fn classify(name: &str) -> Option<Option<Class>> {
    let lower = name.to_ascii_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .map(|w| w.trim_end_matches(|c: char| c.is_ascii_digit()))
        .filter(|w| !w.is_empty())
        .collect();
    // A plural counts as its word (skills, hits).
    let any = |list: &[&str]| words.iter().any(|w| list.contains(w) || (w.len() > 3 && w.strip_suffix('s').is_some_and(|s| list.contains(&s))));
    let prefix = |list: &[&str]| words.iter().any(|w| list.iter().any(|p| w.starts_with(p)));
    if any(&["stop", "pause", "resume", "mute", "unmute", "set", "reset", "init", "load", "unload", "rtpc", "state"]) {
        return Some(None);
    }
    let class = if any(&["vo", "voice", "vox", "speech", "talk", "chat", "dialogue"]) {
        Class::Voice
    } else if any(&["bgm", "music", "mus", "jukebox", "song", "stinger"]) || prefix(&["music"]) {
        Class::Music
    } else if any(&["ui", "menu", "click", "button", "btn", "hud", "popup", "page", "tab", "gacha", "reward", "notify", "notice", "tips", "login", "toast"]) {
        Class::Ui
    } else if any(&["amb", "env", "weather", "rain", "birds", "insects", "standby", "idle"]) || prefix(&["ambien", "environment"]) {
        // Idle loops with it: a character standing, a monster waiting to charge.
        Class::Ambience
    } else if any(&["foot", "step", "steps", "walk", "run", "jog", "sprint", "land", "jump", "foley", "cloth", "move", "movement", "locomotion"]) || prefix(&["footstep"]) {
        Class::Footstep
    } else if any(&["engine", "vehicle", "car", "motor"]) {
        Class::Engine
    } else if any(&["blast", "bomb", "grenade", "boom", "detonate"]) || prefix(&["explo"]) {
        Class::Explosion
    } else if any(&["flame", "flamethrower", "burn", "torch"]) {
        Class::Fire
    } else if any(&["gun", "shot", "shoot", "rifle", "pistol", "smg", "sniper", "shotgun", "bullet", "fire", "muzzle"]) || prefix(&["gunshot"]) {
        Class::Gun
    } else if any(&["hit", "impact", "dmg", "damage", "punch", "smash", "slam", "crash", "crit", "break", "shatter", "collide"]) {
        Class::Impact
    } else if any(&["swing", "swish", "whoosh", "woosh", "slash", "swipe"]) {
        Class::Swing
    } else if any(&["skill", "ult", "ultimate", "burst", "attack", "atk", "cast", "spell", "combat", "battle", "elemental", "charge", "ability"]) {
        Class::Skill
    } else {
        return None;
    };
    Some(Some(class))
}

/// What the game's calls say about one onset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    /// It started this just before.
    Started(Class),
    /// It started only sounds that don't vibrate, or nothing.
    Quiet,
    /// It started a sound known here only by its id, or it posts nothing: the tagger decides.
    Unknown,
}

/// What a name says a call does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Named {
    /// Starts no sound: a stop, a setting.
    Silent,
    Class(Class),
    /// A sound of no class here, so of no vibrating kind.
    Other,
}

/// Classes in table code order (the tagger's label order).
const CLASSES: [Class; 12] = [
    Class::Gun,
    Class::Explosion,
    Class::Impact,
    Class::Swing,
    Class::Skill,
    Class::Fire,
    Class::Footstep,
    Class::Engine,
    Class::Ui,
    Class::Voice,
    Class::Music,
    Class::Ambience,
];

impl Named {
    pub fn of(name: &str) -> Self {
        match classify(name) {
            Some(None) => Named::Silent,
            Some(Some(c)) => Named::Class(c),
            None => Named::Other,
        }
    }

    /// Its byte in an event table: 0 silent, 1 other, 2 + the class's label index.
    fn code(self) -> u8 {
        match self {
            Named::Silent => 0,
            Named::Other => 1,
            Named::Class(c) => 2 + CLASSES.iter().position(|&x| x == c).unwrap_or(0) as u8,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Named::Silent),
            1 => Some(Named::Other),
            c => CLASSES.get(c as usize - 2).map(|&c| Named::Class(c)),
        }
    }
}

/// Event id → what its sound is, for a game whose calls carry ids only: hentak_scan builds it from
/// the game's own soundbanks.
pub type EventTable = HashMap<u32, Named>;

const TABLE_MAGIC: &[u8; 4] = b"HTEV";
const TABLE_VERSION: u32 = 1;

/// An event table file: "HTEV", u32 version, u64 fingerprint of the files it was read from, u32
/// count, then count × (u32 id, u8 code).
pub fn encode_table(fingerprint: u64, entries: &[(u32, Named)]) -> Vec<u8> {
    let mut b = Vec::with_capacity(20 + entries.len() * 5);
    b.extend_from_slice(TABLE_MAGIC);
    b.extend_from_slice(&TABLE_VERSION.to_le_bytes());
    b.extend_from_slice(&fingerprint.to_le_bytes());
    b.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for &(id, named) in entries {
        b.extend_from_slice(&id.to_le_bytes());
        b.push(named.code());
    }
    b
}

/// The fingerprint and entries of an event table file.
pub fn decode_table(b: &[u8]) -> Option<(u64, EventTable)> {
    if b.get(..4)? != TABLE_MAGIC || u32::from_le_bytes(b.get(4..8)?.try_into().ok()?) != TABLE_VERSION {
        return None;
    }
    let fingerprint = u64::from_le_bytes(b.get(8..16)?.try_into().ok()?);
    let count = u32::from_le_bytes(b.get(16..20)?.try_into().ok()?) as usize;
    let rows = b.get(20..20 + count.checked_mul(5)?)?;
    let table = rows
        .chunks_exact(5)
        .filter_map(|r| Some((u32::from_le_bytes(r[..4].try_into().ok()?), Named::from_code(r[4])?)))
        .collect();
    Some((fingerprint, table))
}

/// A post as heard here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Heard {
    Class(Class),
    Other,
    Unnamed,
}

// In a game that names none of its calls and has no table, ids are learnt from what follows their posts: an id whose posts are
// often followed, at the game's latency, by an onset near the loudest lately is the player's own
// gun, reload or hit (the closest, loudest sounds), and plays like a named one. Distant enemy fire
// and ambience stay with the rules.
const LEARN_POSTS: u32 = 4;
const LEARN_HITS: f32 = 0.4;
const LEARN_DROP_HITS: f32 = 0.2;
const LEARN_DB: f32 = -15.0;
const LEARN_DROP_DB: f32 = -18.0;
const LEARN_GUN_DB: f32 = -6.0;
const LEARN_EMA: f32 = 0.3;
const LEARN_MAX_IDS: usize = 4096;

/// What one id's posts have been followed by.
#[derive(Clone, Copy, Debug, Default)]
struct Learnt {
    posts: u32,
    hits: u32,
    /// Onset loudness against the loudest lately, dB, averaged toward the latest.
    rel_db: f32,
    class: Option<Class>,
}

impl Learnt {
    fn judge(&mut self) {
        if self.posts < LEARN_POSTS {
            return;
        }
        let rate = self.hits as f32 / self.posts as f32;
        if rate >= LEARN_HITS && self.rel_db >= LEARN_DB {
            self.class = Some(if self.rel_db >= LEARN_GUN_DB { Class::Gun } else { Class::Impact });
        } else if rate < LEARN_DROP_HITS || self.rel_db < LEARN_DROP_DB {
            self.class = None;
        }
    }
}

pub struct Sounds {
    base: *const u8,
    len: usize,
    unmap: bool,
    capacity: u64,
    next: u64,
    /// id → what its name says, from the names the game hashed and the posts that named their event.
    names: HashMap<u32, Named>,
    /// What the game's banks say of ids it never names.
    table: Option<std::sync::Arc<EventTable>>,
    /// Time, what it was, its place among all posts read, its id, and whether an onset was put
    /// down to it.
    posts: VecDeque<(u64, Heard, u64, u32, bool)>,
    /// Ids nothing names, by what followed them.
    learnt: HashMap<u32, Learnt>,
    /// Posts handed out by [`Sounds::take_vibrating`] so far, by place.
    taken: u64,
    last_post: u64,
    /// The newest call of any kind: a game busy with its engine is live even when all it does is
    /// stop, set and name things (a menu under its BGM).
    last_call: u64,
    /// When the ring was attached: a game starting up has hooked its engine before its first call.
    attached: u64,
    /// Posts read, and of those named here.
    pub read: u64,
    pub named: u64,
}

// SAFETY: the mapping is read-only here and owned by this value; one thread polls it at a time.
unsafe impl Send for Sounds {}

extern "C" {
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

impl Sounds {
    /// Adopts a read-only mapping of a game's ring; None if it isn't one (the caller keeps it then).
    ///
    /// # Safety
    /// `base` maps `len` readable bytes, page aligned, that nobody else unmaps. With `unmap`, the
    /// value munmaps it when dropped.
    pub unsafe fn adopt(base: *const u8, len: usize, unmap: bool) -> Option<Self> {
        if base.is_null() || len < HEADER {
            return None;
        }
        // SAFETY: the header page is inside the mapping.
        let word = |at: usize| unsafe { std::ptr::read_volatile(base.add(at) as *const u32) };
        let (capacity, record) = (word(8) as usize, word(12) as usize);
        if word(0) != MAGIC || word(4) != VERSION || record != RECORD || !capacity.is_power_of_two() || HEADER + capacity * RECORD > len {
            return None;
        }
        Some(Self {
            base,
            len,
            unmap,
            capacity: capacity as u64,
            next: 0,
            names: HashMap::new(),
            table: None,
            posts: VecDeque::new(),
            learnt: HashMap::new(),
            taken: 0,
            last_post: 0,
            last_call: 0,
            attached: 0,
            read: 0,
            named: 0,
        })
    }

    fn head(&self) -> u64 {
        // SAFETY: offset 64 of the header, 8-aligned in a page-aligned mapping.
        unsafe { &*(self.base.add(64) as *const AtomicU64) }.load(Ordering::Acquire)
    }

    /// Record `i`, unless a writer is in it or has moved past it.
    fn record(&self, i: u64) -> Option<(u64, u32, u32, [u8; TEXT])> {
        let at = HEADER + (i & (self.capacity - 1)) as usize * RECORD;
        // SAFETY: the slot is inside the mapping; a torn read is caught by the sequence check.
        unsafe {
            let p = self.base.add(at);
            let seq = &*(p as *const AtomicU64);
            if seq.load(Ordering::Acquire) != i + 1 {
                return None;
            }
            let t = std::ptr::read_volatile(p.add(8) as *const u64);
            let kind = std::ptr::read_volatile(p.add(16) as *const u32);
            let a = std::ptr::read_volatile(p.add(20) as *const u32);
            let mut text = [0u8; TEXT];
            for (k, b) in text.iter_mut().enumerate() {
                *b = std::ptr::read_volatile(p.add(40 + k));
            }
            fence(Ordering::Acquire);
            (seq.load(Ordering::Relaxed) == i + 1).then_some((t, kind, a, text))
        }
    }

    /// Posts at the given times (CLOCK_MONOTONIC ns) of these ids, named or not, with no ring
    /// behind them.
    #[cfg(test)]
    pub fn from_posts(posts: &[(u64, u32, &str)]) -> Self {
        let mut s = Self {
            base: std::ptr::null(),
            len: 0,
            unmap: false,
            capacity: 1,
            next: 0,
            names: HashMap::new(),
            table: None,
            posts: VecDeque::new(),
            learnt: HashMap::new(),
            taken: 0,
            last_post: 0,
            last_call: 0,
            attached: 0,
            read: 0,
            named: 0,
        };
        for &(t, id, name) in posts {
            s.post(t, id, name);
        }
        s
    }

    /// Reads what the game posted since the last call.
    pub fn poll(&mut self) {
        if self.base.is_null() {
            return;
        }
        let head = self.head();
        let mut i = self.next.max(head.saturating_sub(self.capacity));
        while i < head {
            if let Some((t, kind, a, text)) = self.record(i) {
                self.last_call = self.last_call.max(t);
                let n = text.iter().position(|&c| c == 0).unwrap_or(TEXT);
                let name = std::str::from_utf8(&text[..n]).unwrap_or("");
                match kind {
                    NAME if !name.is_empty() => {
                        self.names.insert(a, Named::of(name));
                    }
                    POST => self.post(t, a, name),
                    _ => {}
                }
            }
            i += 1;
        }
        self.next = head;
        let newest = self.last_post;
        while self.posts.front().is_some_and(|p| p.0 + KEEP_NS < newest) {
            self.posts.pop_front();
        }
    }

    /// Marks the ring attached at `now` (CLOCK_MONOTONIC ns).
    pub fn set_attached(&mut self, now: u64) {
        self.attached = now;
    }

    /// The game's event table, for ids its calls never name.
    pub fn set_table(&mut self, table: Option<std::sync::Arc<EventTable>>) {
        self.table = table;
    }

    pub fn table_len(&self) -> usize {
        self.table.as_ref().map_or(0, |t| t.len())
    }

    fn post(&mut self, t: u64, id: u32, name: &str) {
        self.last_call = self.last_call.max(t);
        let named = if name.is_empty() {
            self.names.get(&id).or_else(|| self.table.as_ref()?.get(&id)).copied().or_else(|| {
                // Only for a game nothing names: where names or a table exist, the rest are theirs.
                let learning = self.table.is_none() && self.names.is_empty();
                if !learning || (self.learnt.len() >= LEARN_MAX_IDS && !self.learnt.contains_key(&id)) {
                    return None;
                }
                let l = self.learnt.entry(id).or_default();
                l.posts += 1;
                l.judge();
                l.class.map(Named::Class)
            })
        } else {
            let n = Named::of(name);
            self.names.insert(id, n);
            Some(n)
        };
        self.read += 1;
        let heard = match named {
            Some(Named::Silent) => return,
            Some(Named::Class(c)) => Heard::Class(c),
            Some(Named::Other) => Heard::Other,
            None => Heard::Unnamed,
        };
        if heard != Heard::Unnamed {
            self.named += 1;
        }
        self.last_post = self.last_post.max(t);
        self.posts.push_back((t, heard, self.read, id, false));
    }

    /// Whether the game called its engine lately, as of `now` (CLOCK_MONOTONIC ns).
    pub fn live(&self, now: u64) -> bool {
        let since = if self.last_call != 0 { self.last_call } else { self.attached };
        since != 0 && now < since + LIVE_NS
    }

    /// Vibrating posts not handed out yet, in the order read, leaving out any older than `since`
    /// (CLOCK_MONOTONIC ns): each goes to one taker once.
    pub fn take_vibrating(&mut self, since: u64) -> Vec<(u64, Class)> {
        let taken = self.taken;
        let out = self
            .posts
            .iter()
            .filter(|p| p.2 > taken && p.0 >= since)
            .filter_map(|&(t, heard, ..)| match heard {
                Heard::Class(c) if c.vibrates() => Some((t, c)),
                _ => None,
            })
            .collect();
        self.taken = self.read;
        out
    }

    /// Puts an onset at `onset`, `rel_db` against the loudest lately, down to the learnt ids posted
    /// `lag` before it (the game's latency, give or take), each post once.
    pub fn learn(&mut self, onset: u64, lag: std::ops::RangeInclusive<u64>, rel_db: f32) {
        let (from, to) = (onset.saturating_sub(*lag.end()), onset.saturating_sub(*lag.start()));
        let mut ids: Vec<u32> = Vec::new();
        for p in self.posts.iter_mut().filter(|p| p.0 >= from && p.0 <= to && !p.4) {
            if self.learnt.contains_key(&p.3) && !ids.contains(&p.3) {
                p.4 = true;
                ids.push(p.3);
            }
        }
        for id in ids {
            let Some(l) = self.learnt.get_mut(&id) else { continue };
            l.rel_db = if l.hits == 0 { rel_db } else { l.rel_db + (rel_db - l.rel_db) * LEARN_EMA };
            l.hits = (l.hits + 1).min(l.posts);
            l.judge();
        }
    }

    /// Ids learnt to vibrate.
    pub fn learnt_len(&self) -> usize {
        self.learnt.values().filter(|l| l.class.is_some()).count()
    }

    /// The evidence for an onset at `onset` (CLOCK_MONOTONIC ns).
    pub fn evidence(&self, onset: u64) -> Evidence {
        if !self.live(onset) {
            return Evidence::Unknown;
        }
        let (from, to) = (onset.saturating_sub(BEFORE_NS), onset + AFTER_NS);
        let mut best: Option<Class> = None;
        let mut unnamed = false;
        for &(_, heard, ..) in self.posts.iter().filter(|p| p.0 >= from && p.0 <= to) {
            match heard {
                Heard::Class(c) if c.vibrates() => {
                    if best.is_none_or(|b| c.rank() > b.rank()) {
                        best = Some(c);
                    }
                }
                Heard::Unnamed => unnamed = true,
                Heard::Class(_) | Heard::Other => {}
            }
        }
        match best {
            Some(c) => Evidence::Started(c),
            None if unnamed => Evidence::Unknown,
            None => Evidence::Quiet,
        }
    }
}

impl Sounds {
    /// The posts from `before_ns` ahead of an onset to just after it, as class@ms-before, for a
    /// trace.
    pub fn around(&self, onset: u64, before_ns: u64) -> String {
        let from = onset.saturating_sub(before_ns);
        let mut out = String::new();
        for &(t, heard, ..) in self.posts.iter().filter(|p| p.0 >= from && p.0 <= onset + AFTER_NS) {
            let what = match heard {
                Heard::Class(c) => format!("{c:?}"),
                Heard::Other => "Other".into(),
                Heard::Unnamed => "Id".into(),
            };
            let ms = (onset as i64 - t as i64) / 1_000_000;
            out.push_str(&format!(" {what}@{ms}"));
        }
        out
    }
}

impl Drop for Sounds {
    fn drop(&mut self) {
        if self.unmap {
            // SAFETY: the mapping this value adopted with `unmap`, unused from here on.
            unsafe { munmap(self.base as *mut u8, self.len) };
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_game_that_only_stops_things_is_still_live() {
        const S: u64 = 1_000_000_000;
        let s = Sounds::from_posts(&[(10 * S, 1, "Ev_sfx_menu_login_loop_01_stop")]);
        assert!(s.live(11 * S));
        assert_eq!(s.evidence(11 * S), Evidence::Quiet, "BGM under a menu stays quiet");
    }

    #[test]
    fn ids_followed_by_loud_onsets_learn_to_vibrate() {
        const MS: u64 = 1_000_000;
        let posts: Vec<(u64, u32, &str)> = (1..=5u64).flat_map(|k| [(k * 1000 * MS, 9, ""), (k * 1000 * MS + 5 * MS, 4, "")]).collect();
        let mut s = Sounds::from_posts(&posts);
        for k in 1..=5u64 {
            // Each shot (id 9) is heard 100 ms on at the top of the mix; id 4 rides along.
            s.learn(k * 1000 * MS + 100 * MS, 50 * MS..=210 * MS, -2.0);
        }
        assert_eq!(s.learnt_len(), 2, "both posted right before every shot");
        // An ambience id posted on its own, with onsets far under the loudest, stays out.
        for k in 6..=12u64 {
            s.post(k * 1000 * MS, 7, "");
            s.learn(k * 1000 * MS + 100 * MS, 50 * MS..=210 * MS, -25.0);
        }
        assert_eq!(s.learnt.get(&7).and_then(|l| l.class), None);
        s.post(20_000 * MS, 9, "");
        assert_eq!(s.take_vibrating(0).last(), Some(&(20_000 * MS, Class::Gun)));
        // Its posts stop being followed by anything: it goes back to the rules.
        for k in 21..=40u64 {
            s.post(k * 1000 * MS, 9, "");
        }
        assert_eq!(s.learnt.get(&9).and_then(|l| l.class), None);
    }
    use super::*;

    const CAP: usize = 64;

    /// A ring as framefx/sounds lays it out, in 8-aligned memory.
    struct Fake {
        words: Vec<u64>,
        head: u64,
    }

    impl Fake {
        fn new() -> Self {
            let mut f = Fake { words: vec![0; (HEADER + CAP * RECORD) / 8], head: 0 };
            let b = f.bytes();
            b[0..4].copy_from_slice(&MAGIC.to_le_bytes());
            b[4..8].copy_from_slice(&VERSION.to_le_bytes());
            b[8..12].copy_from_slice(&(CAP as u32).to_le_bytes());
            b[12..16].copy_from_slice(&(RECORD as u32).to_le_bytes());
            f
        }

        fn bytes(&mut self) -> &mut [u8] {
            // SAFETY: plain integers viewed as their bytes.
            unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr() as *mut u8, self.words.len() * 8) }
        }

        fn push(&mut self, t_ms: u64, kind: u32, a: u32, text: &str) {
            let i = self.head;
            let at = HEADER + (i as usize % CAP) * RECORD;
            let b = self.bytes();
            b[at + 8..at + 16].copy_from_slice(&(t_ms * 1_000_000).to_le_bytes());
            b[at + 16..at + 20].copy_from_slice(&kind.to_le_bytes());
            b[at + 20..at + 24].copy_from_slice(&a.to_le_bytes());
            b[at + 40..at + 40 + TEXT].fill(0);
            b[at + 40..at + 40 + text.len()].copy_from_slice(text.as_bytes());
            b[at..at + 8].copy_from_slice(&(i + 1).to_le_bytes());
            self.head += 1;
            let h = self.head;
            self.bytes()[64..72].copy_from_slice(&h.to_le_bytes());
        }

        fn sounds(&mut self) -> Sounds {
            let len = self.words.len() * 8;
            // SAFETY: the fake outlives the reader in each test; nothing unmaps it.
            unsafe { Sounds::adopt(self.words.as_ptr() as *const u8, len, false) }.unwrap()
        }
    }

    const MS: u64 = 1_000_000;

    #[test]
    fn names_say_what_a_sound_is_for_first() {
        assert_eq!(classify("Ev_sfx_ui_global_common_click"), Some(Some(Class::Ui)));
        assert_eq!(classify("Ev_bgm_menu_login"), Some(Some(Class::Music)));
        assert_eq!(classify("Ev_vo_battle_attack_01"), Some(Some(Class::Voice)));
        assert_eq!(classify("Play_Weapon_AK47_Fire_1P"), Some(Some(Class::Gun)));
        assert_eq!(classify("Play_Grenade_Explosion"), Some(Some(Class::Explosion)));
        assert_eq!(classify("Ev_sfx_battle_hit_heavy"), Some(Some(Class::Impact)));
        assert_eq!(classify("Ev_sfx_avatar_skill_ult02"), Some(Some(Class::Skill)));
        assert_eq!(classify("Ev_sfx_menu_login_loop_01_stop"), Some(None));
        assert_eq!(classify("Ev_global_set_bgm_state"), Some(None));
        assert_eq!(classify("Ev_sfx_cinematic_cutscene"), None);
        assert_eq!(classify("Ev_sfx_monster_maze_StandBy_Charge_W5_Pam_00"), Some(Some(Class::Ambience)));
        assert_eq!(classify("Ev_sfx_ui_menu_dialog_small_fadeIn"), Some(Some(Class::Ui)));
    }

    #[test]
    fn a_skill_plays_a_beat_stays_quiet() {
        let mut f = Fake::new();
        f.push(1000, POST, 1, "Ev_bgm_battle");
        f.push(5000, POST, 2, "Ev_sfx_avatar_skill_e");
        let mut s = f.sounds();
        s.poll();
        assert_eq!(s.evidence(5080 * MS), Evidence::Started(Class::Skill));
        // Beats with no event of their own, soon after the skill and long after.
        assert_eq!(s.evidence(6500 * MS), Evidence::Quiet);
        assert_eq!(s.evidence(9000 * MS), Evidence::Quiet);
    }

    #[test]
    fn ids_named_by_the_game_and_unnamed_ones() {
        let mut f = Fake::new();
        f.push(10, NAME, 77, "Ev_sfx_ui_global_common_click");
        f.push(20, NAME, 99, "Ev_sfx_common_object_show");
        f.push(2000, POST, 77, "");
        f.push(2500, POST, 88, "");
        f.push(3000, POST, 99, "");
        let mut s = f.sounds();
        s.poll();
        assert_eq!(s.evidence(2050 * MS), Evidence::Quiet);
        assert_eq!(s.evidence(2550 * MS), Evidence::Unknown);
        // Named, of no class: no vibrating kind.
        assert_eq!(s.evidence(3050 * MS), Evidence::Quiet);
        assert_eq!((s.read, s.named), (3, 2));
    }

    #[test]
    fn the_banks_name_ids_the_game_never_names() {
        let entries = [(10, Named::Class(Class::Skill)), (11, Named::Class(Class::Music)), (12, Named::Other), (13, Named::Silent)];
        let (fp, table) = decode_table(&encode_table(42, &entries)).unwrap();
        assert_eq!((fp, table.len()), (42, 4));
        let mut f = Fake::new();
        f.push(1000, POST, 11, "");
        f.push(1500, POST, 10, "");
        f.push(2000, POST, 12, "");
        f.push(2500, POST, 99, "");
        let mut s = f.sounds();
        s.set_table(Some(std::sync::Arc::new(table)));
        s.poll();
        assert_eq!(s.evidence(1050 * MS), Evidence::Quiet);
        assert_eq!(s.evidence(1550 * MS), Evidence::Started(Class::Skill));
        assert_eq!(s.evidence(2050 * MS), Evidence::Quiet);
        assert_eq!(s.evidence(2550 * MS), Evidence::Unknown);
        assert_eq!(classify("char_skills"), Some(Some(Class::Skill)));
    }

    #[test]
    fn a_silent_game_leaves_it_to_the_tagger() {
        let mut f = Fake::new();
        f.push(1000, POST, 1, "Ev_bgm_menu");
        let mut s = f.sounds();
        s.poll();
        assert_eq!(s.evidence(60_000 * MS), Evidence::Quiet);
        assert_eq!(s.evidence(700_000 * MS), Evidence::Unknown);
    }

    #[test]
    fn follows_the_ring_across_polls_and_wraps() {
        let mut f = Fake::new();
        let mut s = f.sounds();
        for k in 0..(CAP as u64 + 10) {
            f.push(1000 + k, POST, 5, "Ev_sfx_ui_tab");
        }
        s.poll();
        assert_eq!(s.read, CAP as u64);
        f.push(3000, POST, 6, "Play_Gun_Fire");
        s.poll();
        assert_eq!(s.evidence(3050 * MS), Evidence::Started(Class::Gun));
    }
}
