// Copyright (C) 2026 Yasvara OS Project
// SPDX-License-Identifier: Apache-2.0
//
// Pure Rust drmserver daemon for Yasvara OS (SM8735 / ARMv9.2, 0 SVE/SVE2).

#[macro_use]
mod sys;
mod binder_service;
mod drm_manager;
mod plugin_loader;

use crate::sys::{
    signal, ABinderProcess_joinThreadPool, ABinderProcess_startThreadPool, SIGPIPE, SIG_IGN,
};

fn main() {
    unsafe {
        signal(SIGPIPE, SIG_IGN);
    }

    if let Err(err) = binder_service::instantiate() {
        alog_e!("Failed to start DrmManagerService: status={}", err);
        std::process::exit(1);
    }

    unsafe {
        ABinderProcess_startThreadPool();
        ABinderProcess_joinThreadPool();
    }
}
