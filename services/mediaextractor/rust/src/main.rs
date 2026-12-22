//! Yasvara Rust daemon entrypoint for `/system/bin/mediaextractor` (`media.extractor`).
//!
//! Strictly preserves AOSP pre-minijail initialization ordering so no disallowed syscalls
//! occur after `SetUpMinijail("/apex/com.android.media/etc/seccomp_policy/mediaextractor.policy")`.

extern "C" {
    fn mediaextractor_bridge_pre_minijail();
    fn mediaextractor_bridge_enter_minijail();
    fn mediaextractor_bridge_run_service();
}

fn main() {
    // 1. Pre-minijail: limitProcessMemory, SIGPIPE ignore, report_sysprop_change() (b/62255959).
    // SAFETY: C++ bridge invokes standard Android startup helpers before seccomp activation.
    unsafe {
        mediaextractor_bridge_pre_minijail();
    }

    // 2. Activate seccomp sandbox (`mediaextractor.policy` + optional vendor policy).
    unsafe {
        mediaextractor_bridge_enter_minijail();
    }

    // 3. Set thread/process name safely via prctl(PR_SET_NAME) (allowed by mediaextractor-arm64.policy)
    //    instead of UB `strcpy(argv[0], ...)`.
    unsafe {
        let name = b"media.extractor\0";
        libc::prctl(libc::PR_SET_NAME, name.as_ptr(), 0, 0, 0);
    }

    // 4. Register `media.extractor` with ServiceManager and join Binder threadpool.
    unsafe {
        mediaextractor_bridge_run_service();
    }
}
