//! Wwise soundbank hierarchies (HIRC): which bus each event's sounds play on, and so what each
//! event is, for a game whose calls carry event ids only. Bus names come back from their ids
//! (FNV-1 of the lowercased name) by trying names made of the words Wwise projects name buses with,
//! and a bus with no telling name takes its parent's.

use crate::sounds::{classify, Class, Named};
use std::collections::{HashMap, HashSet};

/// Bank versions whose node layout this reads: v134 has bOverrideAttachmentParams ahead of the
/// output bus and the parent.
pub fn supported(version: u32) -> bool {
    version == 134
}

const SOUND: u8 = 2;
const ACTION: u8 = 3;
const EVENT: u8 = 4;
const BUS: u8 = 8;
const AUX_BUS: u8 = 18;
const MUSIC_NODES: std::ops::RangeInclusive<u8> = 10..=13;
const PLAY: u16 = 0x0403;
/// Deepest object or bus chain followed.
const DEPTH: usize = 32;

/// Where NodeBaseParams starts in a node's body, by type: a sound leads with its source (plugin
/// u32, stream type u8, source id u32, in-memory size u32, bits u8), music nodes with a flags byte.
fn base_params_at(kind: u8) -> Option<usize> {
    match kind {
        SOUND => Some(14),
        5 | 6 | 7 | 9 => Some(0),
        10 | 12 | 13 => Some(1),
        _ => None,
    }
}

fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?))
}

/// Wwise's id of a name.
pub fn wwise_id(name: &str) -> u32 {
    fnv1(0x811c_9dc5, name.as_bytes())
}

fn fnv1(mut h: u32, bytes: &[u8]) -> u32 {
    for &c in bytes {
        h = h.wrapping_mul(0x0100_0193) ^ c.to_ascii_lowercase() as u32;
    }
    h
}

#[derive(Default)]
pub struct Hierarchy {
    kinds: HashMap<u32, u8>,
    events: HashMap<u32, Vec<u32>>,
    actions: HashMap<u32, (u16, u32)>,
    parents: HashMap<u32, u32>,
    out_bus: HashMap<u32, u32>,
    bus_parents: HashMap<u32, u32>,
}

impl Hierarchy {
    /// Adds the objects of one HIRC chunk's body.
    pub fn add(&mut self, hirc: &[u8]) {
        let Some(count) = u32_at(hirc, 0) else { return };
        let mut at = 4;
        for _ in 0..count {
            let (Some(&kind), Some(size), Some(id)) = (hirc.get(at), u32_at(hirc, at + 1), u32_at(hirc, at + 5)) else { return };
            let Some(body) = hirc.get(at + 9..at + 5 + size as usize) else { return };
            at += 5 + size as usize;
            self.kinds.insert(id, kind);
            match kind {
                EVENT => {
                    if let Some(list) = event_actions(body) {
                        self.events.insert(id, list);
                    }
                }
                ACTION => {
                    if let (Some(t), Some(target)) = (body.get(..2), u32_at(body, 2)) {
                        self.actions.insert(id, (u16::from_le_bytes([t[0], t[1]]), target));
                    }
                }
                BUS | AUX_BUS => {
                    if let Some(parent) = u32_at(body, 0) {
                        self.bus_parents.insert(id, parent);
                    }
                }
                _ => {
                    if let Some((bus, parent)) = base_params_at(kind).and_then(|at| bus_and_parent(body, at)) {
                        self.out_bus.insert(id, bus);
                        self.parents.insert(id, parent);
                    }
                }
            }
        }
    }

    /// What each event this can place is: Silent when it plays nothing, else by the buses of what
    /// it plays (music nodes are music wherever they play). Events played on buses with no name
    /// found anywhere up their chain are left out, for the tagger.
    pub fn classify(&self) -> Vec<(u32, Named)> {
        let names = bus_names(&self.bus_parents.keys().copied().collect());
        let mut by_bus: HashMap<u32, Option<Named>> = HashMap::new();
        let mut out = Vec::with_capacity(self.events.len());
        for (&event, list) in &self.events {
            let targets: Vec<u32> = list.iter().filter_map(|a| self.actions.get(a)).filter(|a| a.0 == PLAY).map(|a| a.1).collect();
            if targets.is_empty() {
                out.push((event, Named::Silent));
                continue;
            }
            let mut heard = Vec::with_capacity(targets.len());
            for t in targets {
                let named = if self.kinds.get(&t).is_some_and(|k| MUSIC_NODES.contains(k)) {
                    Some(Named::Class(Class::Music))
                } else {
                    let bus = self.output_bus(t);
                    *by_bus.entry(bus).or_insert_with(|| self.bus_class(bus, &names))
                };
                heard.push(named);
            }
            if let Some(n) = combine(&heard) {
                out.push((event, n));
            }
        }
        out.sort_unstable_by_key(|e| e.0);
        out
    }

    fn output_bus(&self, mut node: u32) -> u32 {
        for _ in 0..DEPTH {
            match self.out_bus.get(&node) {
                Some(&bus) if bus != 0 => return bus,
                _ => {}
            }
            match self.parents.get(&node) {
                Some(&p) if p != 0 => node = p,
                _ => return 0,
            }
        }
        0
    }

    /// The first bus up the chain whose name tells a class; Other when names were found but none
    /// tells; None when no bus on the chain has a name found.
    fn bus_class(&self, mut bus: u32, names: &HashMap<u32, String>) -> Option<Named> {
        let mut named = false;
        for _ in 0..DEPTH {
            if bus == 0 {
                break;
            }
            if let Some(name) = names.get(&bus) {
                named = true;
                if let Some(Some(c)) = classify(name) {
                    return Some(Named::Class(c));
                }
            }
            bus = self.bus_parents.get(&bus).copied().unwrap_or(0);
        }
        named.then_some(Named::Other)
    }
}

/// The event's action ids: a variable-length count, then the ids.
fn event_actions(body: &[u8]) -> Option<Vec<u32>> {
    let (mut count, mut at) = (0usize, 0usize);
    loop {
        let c = *body.get(at)?;
        at += 1;
        count = count << 7 | (c & 0x7f) as usize;
        if c & 0x80 == 0 {
            break;
        }
    }
    (0..count).map(|i| u32_at(body, at + 4 * i)).collect()
}

/// NodeBaseParams at `at`: parent-FX override and the FX count, the FX (bypass bits and 7 bytes
/// each) when any, the attachment override, then the output bus override and the direct parent.
fn bus_and_parent(body: &[u8], at: usize) -> Option<(u32, u32)> {
    let fx = *body.get(at + 1)? as usize;
    let at = at + 2 + if fx > 0 { 1 + 7 * fx } else { 0 } + 1;
    Some((u32_at(body, at)?, u32_at(body, at + 4)?))
}

/// One event's sounds together: the strongest that vibrates, else what the rest are; None when
/// any of them is unplaced.
fn combine(heard: &[Option<Named>]) -> Option<Named> {
    let mut best: Option<Class> = None;
    for &h in heard {
        match h? {
            Named::Class(c) if c.vibrates() && best.is_none_or(|b| c.rank() > b.rank()) => best = Some(c),
            _ => {}
        }
    }
    if let Some(c) = best {
        return Some(Named::Class(c));
    }
    let quiet = heard.iter().flatten().find_map(|h| match h {
        Named::Class(c) => Some(*c),
        _ => None,
    });
    Some(quiet.map_or(Named::Other, Named::Class))
}

/// Words Wwise projects name buses with.
const WORDS: &[&str] = &[
    "master", "audio", "bus", "sfx", "vo", "voice", "ui", "amb", "ambience", "ambient", "env", "environment", "foley",
    "footstep", "footsteps", "step", "combat", "battle", "skill", "skills", "weapon", "weapons", "hit", "hits", "impact",
    "explosion", "avatar", "monster", "monsters", "npc", "player", "char", "character", "cinematic", "cutscene", "story",
    "dialog", "dialogue", "system", "menu", "gadget", "element", "elemental", "burst", "attack", "mute", "duck", "reverb",
    "effect", "effects", "general", "common", "world", "weather", "creature", "vehicle", "quest", "gacha", "wish", "talk",
    "chat", "other", "misc", "nature", "water", "wind", "fire", "boss", "enemy", "party", "self", "local", "remote", "main",
    "team", "2d", "3d", "loop", "oneshot", "movement", "move", "locomotion", "jump", "swim", "climb", "glide", "death",
    "heal", "shield", "buff", "notify", "tutorial", "video", "music", "bgm", "instrument", "event", "domain", "dungeon",
    "activity", "hud", "normal", "special", "emote", "emotion", "breath", "body", "cloth", "equip", "interact", "pickup",
    "collect", "open", "chest", "door", "mechanism", "puzzle", "animal", "bird", "fish", "insect", "wildlife", "ambiance",
    "bed", "spot", "emitter", "point", "area", "room", "indoor", "outdoor", "cave", "city", "town", "forest", "sea",
    "river", "rain", "thunder", "storm", "abyss", "elite", "small", "big", "large", "little", "child", "male", "female",
    "boy", "girl", "man", "woman", "vocal", "vox", "lines", "line", "chatter", "effort", "efforts", "exertion", "grunt",
    "pain", "hurt", "scream", "yell", "shout", "sing", "song", "dynamic", "static", "high", "low", "mid", "front", "back",
    "pc", "mobile", "console", "send", "aux", "dry", "wet", "sidechain", "compress", "limiter", "attacks", "atks",
    "skill_e", "skill_q", "ult", "ultimate", "elementalburst", "elementalskill", "reaction", "reactions", "catalyst",
    "bow", "sword", "claymore", "polearm", "projectile", "bullet", "arrow", "magic", "spell", "cast", "gun", "guns",
    "shot", "shots", "fps", "1p", "3p", "own", "others", "friendly", "explosions", "grenade", "melee", "ranged", "voices",
];

/// Names for the ids found among names of up to three words.
fn bus_names(ids: &HashSet<u32>) -> HashMap<u32, String> {
    let mut found = HashMap::new();
    let mut take = |h: u32, parts: &[&str]| {
        if ids.contains(&h) {
            found.entry(h).or_insert_with(|| parts.join("_"));
        }
    };
    for a in WORDS {
        let ha = fnv1(0x811c_9dc5, a.as_bytes());
        take(ha, &[a]);
        for b in WORDS {
            let hab = fnv1(fnv1(ha, b"_"), b.as_bytes());
            take(hab, &[a, b]);
            let hab_ = fnv1(hab, b"_");
            for c in WORDS {
                take(fnv1(hab_, c.as_bytes()), &[a, b, c]);
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(kind: u8, id: u32, body: &[u8]) -> Vec<u8> {
        let mut v = vec![kind];
        v.extend_from_slice(&(body.len() as u32 + 4).to_le_bytes());
        v.extend_from_slice(&id.to_le_bytes());
        v.extend_from_slice(body);
        v
    }

    /// An actor-mixer style node: NodeBaseParams at 0, no FX.
    fn node(bus: u32, parent: u32) -> Vec<u8> {
        let mut b = vec![0u8, 0, 0];
        b.extend_from_slice(&bus.to_le_bytes());
        b.extend_from_slice(&parent.to_le_bytes());
        b
    }

    fn play(target: u32) -> Vec<u8> {
        let mut b = PLAY.to_le_bytes().to_vec();
        b.extend_from_slice(&target.to_le_bytes());
        b.push(0);
        b
    }

    fn event(actions: &[u32]) -> Vec<u8> {
        let mut b = vec![actions.len() as u8];
        for a in actions {
            b.extend_from_slice(&a.to_le_bytes());
        }
        b
    }

    #[test]
    fn ids_are_wwise_hashes() {
        assert_eq!(wwise_id("Play_Footstep"), wwise_id("play_footstep"));
        assert_eq!(wwise_id("music_bus"), 2680856269);
        assert_eq!(wwise_id("char_skills"), 1199212870);
    }

    #[test]
    fn events_take_their_class_from_the_named_bus_up_the_chain() {
        let (sfx, char_combat, skill_child, ui, mystery) = (wwise_id("sfx_bus"), wwise_id("char_combat"), 7001, wwise_id("ui_bus"), 7002);
        // Mixers: one routed to the unnamed child of char_combat, one to ui, one to sfx only, one
        // to an unnamed root; a node under the first mixer that sets no bus of its own.
        let mut objs = vec![
            item(BUS, sfx, &0u32.to_le_bytes()),
            item(BUS, char_combat, &sfx.to_le_bytes()),
            item(BUS, skill_child, &char_combat.to_le_bytes()),
            item(BUS, ui, &0u32.to_le_bytes()),
            item(BUS, mystery, &0u32.to_le_bytes()),
            item(7, 100, &node(skill_child, 0)),
            item(7, 101, &node(ui, 0)),
            item(7, 102, &node(sfx, 0)),
            item(7, 103, &node(mystery, 0)),
            item(5, 110, &node(0, 100)),
            item(12, 120, &[0u8; 16]),
        ];
        for (a, t) in [(200, 110), (201, 101), (202, 102), (203, 103), (204, 120)] {
            objs.push(item(ACTION, a, &play(t)));
        }
        let mut stop = 0x0103u16.to_le_bytes().to_vec();
        stop.extend_from_slice(&110u32.to_le_bytes());
        stop.push(0);
        objs.push(item(ACTION, 205, &stop));
        for (e, acts) in [(300, vec![200]), (301, vec![201]), (302, vec![202]), (303, vec![203]), (304, vec![204]), (305, vec![205]), (306, vec![201, 200])] {
            objs.push(item(EVENT, e, &event(&acts)));
        }
        let mut hirc = (objs.len() as u32).to_le_bytes().to_vec();
        for o in objs {
            hirc.extend_from_slice(&o);
        }
        let mut h = Hierarchy::default();
        h.add(&hirc);
        let got: HashMap<u32, Named> = h.classify().into_iter().collect();
        assert_eq!(got.get(&300), Some(&Named::Class(Class::Skill)));
        assert_eq!(got.get(&301), Some(&Named::Class(Class::Ui)));
        assert_eq!(got.get(&302), Some(&Named::Other));
        assert_eq!(got.get(&303), None);
        assert_eq!(got.get(&304), Some(&Named::Class(Class::Music)));
        assert_eq!(got.get(&305), Some(&Named::Silent));
        assert_eq!(got.get(&306), Some(&Named::Class(Class::Skill)));
    }
}
