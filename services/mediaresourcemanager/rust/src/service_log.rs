//! Rust ring-buffer implementation of `android::ServiceLog` for `mediaresourcemanager`.
//! Preserves exact `dumpsys media.resource_manager` output formatting with zero `String8` churn.

use std::collections::VecDeque;
use std::sync::Mutex;

pub const DEFAULT_MAX_NUM: usize = 100;

pub struct MrmServiceLog {
    max_num: usize,
    logs: Mutex<VecDeque<String>>,
}

impl MrmServiceLog {
    pub fn new(max_num: usize) -> Self {
        let cap = if max_num == 0 { 1 } else { max_num };
        Self {
            max_num,
            logs: Mutex::new(VecDeque::with_capacity(cap)),
        }
    }

    pub fn add(&self, msg: &str) {
        if self.max_num == 0 {
            return;
        }
        let ts = format_local_timestamp();
        let mut line = String::with_capacity(ts.len() + 1 + msg.len());
        line.push_str(&ts);
        line.push(' ');
        line.push_str(msg);

        let Ok(mut guard) = self.logs.lock() else {
            return;
        };
        if guard.len() == self.max_num {
            guard.pop_back();
        }
        // AOSP RingBuffer<String8> stores newest at front ("most recent at top").
        guard.push_front(line);
    }

    pub fn to_formatted_string(&self, line_prefix: Option<&str>) -> String {
        let Ok(guard) = self.logs.lock() else {
            return String::new();
        };
        let prefix = line_prefix.unwrap_or("");
        let approx_bytes = guard.len() * (prefix.len() + 64) + 32;
        let mut out = String::with_capacity(approx_bytes);

        for entry in guard.iter() {
            out.push_str(prefix);
            out.push_str(entry);
            out.push('\n');
        }
        if guard.len() == self.max_num {
            out.push_str(prefix);
            out.push_str("...\n");
        } else if guard.is_empty() {
            out.push_str(prefix);
            out.push_str("[no events yet]\n");
        }
        out
    }
}

fn format_local_timestamp() -> String {
    // Use thread-safe `localtime_r` + `strftime("%m-%d %T")` matching C++ ServiceLog.cpp.
    // SAFETY: stack-allocated `time_t`, `tm`, and `[u8; 64]` buffer passed to libc.
    unsafe {
        let now: libc::time_t = libc::time(core::ptr::null_mut());
        let mut tm: libc::tm = core::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            return String::from("00-00 00:00:00");
        }
        let mut buf = [0u8; 64];
        let fmt = b"%m-%d %T\0";
        let n = libc::strftime(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            fmt.as_ptr() as *const libc::c_char,
            &tm,
        );
        if n == 0 {
            return String::from("00-00 00:00:00");
        }
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}
