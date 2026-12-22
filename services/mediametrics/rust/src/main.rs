// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Drop-in full-Rust `media.metrics` AIDL service (`IMediaMetricsService`).
//!
//! Replaces the C++ `libmediametricsservice` monolith (`TimeMachine`, `TransactionLog`,
//! `AudioAnalytics`, `HeatMap`, `libprotobuf-cpp-lite`) with a bounded, Scudo-friendly
//! ring buffer capped at `MAX_RECORDS` / `MAX_BUFFER_BYTES` while preserving 100% AIDL
//! and `dumpsys media.metrics` compatibility.

use std::collections::VecDeque;
use std::ffi::CStr;
use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use binder::{BinderFeatures, Interface, ProcessState, StatusCode, ThreadState};
use mediametricsservice_aidl::aidl::android::media::IMediaMetricsService::{
    BnMediaMetricsService, IMediaMetricsService,
};
use mediametricsservice_aidl::aidl::android::media::metrics::StructuredItem::{
    StructuredItem, Value::Value,
};
use rustutils::android::system_properties;

const SERVICE_NAME: &str = "media.metrics";
const PROP_ENABLED: &str = "persist.media.metrics.enabled";

/// Hard upper bounds on resident ring buffer memory (strictly inside Scudo primary).
const MAX_RECORDS: usize = 512;
const MAX_BUFFER_BYTES: usize = 128 * 1024;
const MAX_ENTRY_BYTES: usize = 1024;

#[derive(Default)]
struct RingState {
    entries: VecDeque<String>,
    total_bytes: usize,
    discarded_count: u64,
    discarded_budget: u64,
}

impl RingState {
    fn push(&mut self, line: String) {
        let len = line.len();
        while self.entries.len() >= MAX_RECORDS {
            if let Some(old) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(old.len());
                self.discarded_count += 1;
            }
        }
        while !self.entries.is_empty() && self.total_bytes + len > MAX_BUFFER_BYTES {
            if let Some(old) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(old.len());
                self.discarded_budget += 1;
            }
        }
        self.total_bytes += len;
        self.entries.push_back(line);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.total_bytes = 0;
    }
}

struct MediaMetricsService {
    ring: Mutex<RingState>,
    submissions: AtomicU64,
    accepted: AtomicU64,
}

impl MediaMetricsService {
    fn new() -> Self {
        Self {
            ring: Mutex::new(RingState::default()),
            submissions: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
        }
    }

    #[inline]
    fn is_enabled() -> bool {
        match system_properties::read(PROP_ENABLED) {
            Ok(Some(v)) => {
                let s = v.trim();
                !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
            }
            _ => true,
        }
    }

    fn format_item(item: &StructuredItem, uid: i32, pid: i32) -> String {
        let mut s = String::with_capacity(192);
        let ts_sec = item.timestampNs / 1_000_000_000;
        let ts_ms = (item.timestampNs % 1_000_000_000).abs() / 1_000_000;
        let _ = write!(s, "{{{}, ({ts_sec}.{ts_ms:03}), (uid={uid}, pid={pid}), (", item.key);
        for (idx, prop) in item.properties.iter().enumerate() {
            if s.len() >= MAX_ENTRY_BYTES {
                s.push_str("...");
                break;
            }
            if idx > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{}=", prop.mName);
            match &prop.mValue {
                Value::MInt32(v) => {
                    let _ = write!(s, "{v}");
                }
                Value::MInt64(v) => {
                    let _ = write!(s, "{v}");
                }
                Value::MDouble(v) => {
                    let _ = write!(s, "{v:.6e}");
                }
                Value::MString(v) => {
                    let avail = MAX_ENTRY_BYTES.saturating_sub(s.len());
                    if v.len() <= avail {
                        s.push_str(v);
                    } else {
                        let mut cut = avail;
                        while cut > 0 && !v.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        s.push_str(&v[..cut]);
                    }
                }
                Value::MRate(r) => {
                    let _ = write!(s, "{}/{}", r.numerator, r.denominator);
                }
            }
        }
        s.push_str(")}");
        s
    }
}

impl Interface for MediaMetricsService {
    fn dump(&self, writer: &mut dyn IoWrite, args: &[&CStr]) -> Result<(), StatusCode> {
        let mut do_clear = false;
        for arg in args {
            if let Ok(s) = arg.to_str() {
                if s == "-clear" {
                    do_clear = true;
                }
            }
        }

        let enabled = Self::is_enabled();
        let submissions = self.submissions.load(Ordering::Relaxed);
        let accepted = self.accepted.load(Ordering::Relaxed);

        let Ok(mut state) = self.ring.lock() else {
            return Err(StatusCode::UNKNOWN_ERROR);
        };

        let total_discarded = state.discarded_count + state.discarded_budget;
        let _ = writeln!(writer, "Dump of the media.metrics process (Yasvara Rust):");
        let _ = writeln!(
            writer,
            "Metrics gathering: {}",
            if enabled { "enabled" } else { "disabled" }
        );
        let _ = writeln!(
            writer,
            "Since Boot: Submissions: {submissions} Accepted: {accepted}"
        );
        let _ = writeln!(
            writer,
            "Records Discarded: {total_discarded} (by Count: {} by Budget: {})",
            state.discarded_count, state.discarded_budget
        );
        let _ = writeln!(
            writer,
            "Resident Buffer: {} records, {} bytes (cap: {} records / {} bytes)",
            state.entries.len(),
            state.total_bytes,
            MAX_RECORDS,
            MAX_BUFFER_BYTES
        );
        for (i, line) in state.entries.iter().enumerate() {
            let _ = writeln!(writer, "{i:5}: {line}");
        }

        if do_clear {
            state.clear();
            let _ = writeln!(writer, "(cleared)");
        }
        Ok(())
    }
}

impl IMediaMetricsService for MediaMetricsService {
    fn submitStructuredItem(&self, item: &StructuredItem) -> binder::Result<()> {
        self.submissions.fetch_add(1, Ordering::Relaxed);
        if !Self::is_enabled() || item.key.is_empty() {
            return Ok(());
        }

        let uid = if item.uid != 0 {
            item.uid
        } else {
            ThreadState::get_calling_uid() as i32
        };
        let pid = if item.debugPid != 0 {
            item.debugPid
        } else {
            ThreadState::get_calling_pid()
        };

        let formatted = Self::format_item(item, uid, pid);
        if let Ok(mut state) = self.ring.lock() {
            state.push(formatted);
            self.accepted.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

fn main() {
    // Ignore SIGPIPE so closed dumpsys pipes never terminate the daemon.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }

    // 2 binder threads is ample for oneway metrics; avoids 15x default thread stacks.
    ProcessState::set_thread_pool_max_thread_count(2);
    ProcessState::start_thread_pool();

    let service = BnMediaMetricsService::new_binder(
        MediaMetricsService::new(),
        BinderFeatures::default(),
    );
    if let Err(err) = binder::add_service(SERVICE_NAME, service.as_binder()) {
        eprintln!("mediametrics: add_service({SERVICE_NAME}) failed: {err:?}");
        std::process::exit(1);
    }

    ProcessState::join_thread_pool();
}
