// Copyright (C) 2026 Yasvara OS Project
// SPDX-License-Identifier: Apache-2.0
//
// Low-level FFI bindings for drmserver: libc, libdl, liblog, libselinux, libbinder_ndk.
// Zero external crates; strictly ARMv9.2 scalar/NEON safe (0 SVE/SVE2).

#![allow(dead_code, non_camel_case_types, non_upper_case_globals)]

use std::ffi::{c_char, c_int, c_void};

pub type pid_t = i32;
pub type uid_t = u32;
pub type size_t = usize;
pub type ssize_t = isize;
pub type binder_status_t = i32;
pub type transaction_code_t = u32;
pub type binder_flags_t = u32;

// ---- Signal constants ----
pub const SIGPIPE: c_int = 13;
pub const SIG_IGN: usize = 1;

// ---- dlopen flags ----
pub const RTLD_LAZY: c_int = 0x0001;

// ---- Android UIDs ----
pub const AID_MEDIA: uid_t = 1013;

// ---- Binder status codes ----
pub const STATUS_OK: binder_status_t = 0;
pub const STATUS_UNKNOWN_ERROR: binder_status_t = -2_147_483_648;
pub const STATUS_BAD_VALUE: binder_status_t = -22;
pub const STATUS_PERMISSION_DENIED: binder_status_t = -1;
pub const STATUS_UNKNOWN_TRANSACTION: binder_status_t = -2;

// ---- DRM Framework error codes (from drm_framework_common.h) ----
pub const DRM_NO_ERROR: i32 = 0;
pub const DRM_ERROR_BASE: i32 = -2000;
pub const DRM_ERROR_UNKNOWN: i32 = DRM_ERROR_BASE;
pub const DRM_ERROR_NO_LICENSE: i32 = DRM_ERROR_BASE - 1;
pub const DRM_ERROR_LICENSE_EXPIRED: i32 = DRM_ERROR_BASE - 2;
pub const DRM_ERROR_SESSION_NOT_OPENED: i32 = DRM_ERROR_BASE - 3;
pub const DRM_ERROR_DECRYPT_UNIT_NOT_INITIALIZED: i32 = DRM_ERROR_BASE - 4;
pub const DRM_ERROR_DECRYPT: i32 = DRM_ERROR_BASE - 5;
pub const DRM_ERROR_CANNOT_HANDLE: i32 = DRM_ERROR_BASE - 6;
pub const DRM_ERROR_TAMPER_DETECTED: i32 = DRM_ERROR_BASE - 7;
pub const DRM_ERROR_NO_PERMISSION: i32 = DRM_ERROR_BASE - 8;

pub const DRM_OBJECT_TYPE_UNKNOWN: i32 = 0x00;
pub const RIGHTS_STATUS_INVALID: i32 = 0x01;
pub const DECRYPT_FILE_ERROR: isize = -1;
pub const INVALID_BUFFER_LENGTH: i32 = -1;
pub const MAX_BINDER_TRANSACTION_SIZE: usize = (1024 * 1024) - (4096 * 2);

// ---- Android log priorities ----
pub const ANDROID_LOG_VERBOSE: c_int = 2;
pub const ANDROID_LOG_INFO: c_int = 4;
pub const ANDROID_LOG_WARN: c_int = 5;
pub const ANDROID_LOG_ERROR: c_int = 6;
pub const ANDROID_LOG_FATAL: c_int = 7;

// ---- SELinux callbacks ----
pub const SELINUX_CB_LOG: c_int = 0;

pub type LogCallbackFn = unsafe extern "C" fn(c_int, *const c_char, ...) -> c_int;

#[repr(C)]
pub union SelinuxCallback {
    pub func_log: LogCallbackFn,
}

// ---- Opaque libbinder_ndk types ----
#[repr(C)]
pub struct AIBinder {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AIBinder_Class {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AParcel {
    _private: [u8; 0],
}

pub type AIBinder_Class_onCreate = unsafe extern "C" fn(args: *mut c_void) -> *mut c_void;
pub type AIBinder_Class_onDestroy = unsafe extern "C" fn(user_data: *mut c_void);
pub type AIBinder_Class_onTransact = unsafe extern "C" fn(
    binder: *mut AIBinder,
    code: transaction_code_t,
    in_parcel: *const AParcel,
    out_parcel: *mut AParcel,
) -> binder_status_t;
pub type AIBinder_onDump = unsafe extern "C" fn(
    binder: *mut AIBinder,
    fd: c_int,
    args: *mut *const c_char,
    num_args: u32,
) -> binder_status_t;

// ---- libc / bionic ----
extern "C" {
    pub fn signal(signum: c_int, handler: usize) -> usize;
    pub fn write(fd: c_int, buf: *const c_void, count: size_t) -> ssize_t;
    pub fn close(fd: c_int) -> c_int;
    pub fn __system_property_get(key: *const c_char, value: *mut c_char) -> c_int;
}

// ---- libdl ----
#[link(name = "dl")]
extern "C" {
    pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub fn dlclose(handle: *mut c_void) -> c_int;
    pub fn dlerror() -> *const c_char;
}

// ---- liblog ----
#[link(name = "log")]
extern "C" {
    pub fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

// ---- libselinux ----
#[link(name = "selinux")]
extern "C" {
    pub fn is_selinux_enabled() -> c_int;
    pub fn getcon(con: *mut *mut c_char) -> c_int;
    pub fn getpidcon(pid: pid_t, con: *mut *mut c_char) -> c_int;
    pub fn freecon(con: *mut c_char);
    pub fn selinux_check_access(
        scon: *const c_char,
        tcon: *const c_char,
        tclass: *const c_char,
        perm: *const c_char,
        auditdata: *mut c_void,
    ) -> c_int;
    pub fn selinux_set_callback(ty: c_int, cb: SelinuxCallback);
    pub fn selinux_log_callback(ty: c_int, fmt: *const c_char, ...) -> c_int;
}

// ---- libbinder_ndk ----
#[link(name = "binder_ndk")]
extern "C" {
    pub fn AIBinder_Class_define(
        interface_descriptor: *const c_char,
        on_create: AIBinder_Class_onCreate,
        on_destroy: AIBinder_Class_onDestroy,
        on_transact: AIBinder_Class_onTransact,
    ) -> *mut AIBinder_Class;
    pub fn AIBinder_Class_setOnDump(clazz: *mut AIBinder_Class, on_dump: AIBinder_onDump);

    pub fn AIBinder_new(clazz: *const AIBinder_Class, args: *mut c_void) -> *mut AIBinder;
    pub fn AIBinder_getUserData(binder: *mut AIBinder) -> *mut c_void;
    pub fn AIBinder_incStrong(binder: *mut AIBinder);
    pub fn AIBinder_decStrong(binder: *mut AIBinder);
    pub fn AIBinder_setRequestingSid(binder: *mut AIBinder, requesting_sid: bool);
    pub fn AIBinder_getCallingUid() -> uid_t;
    pub fn AIBinder_getCallingPid() -> pid_t;
    pub fn AIBinder_getCallingSid() -> *const c_char;

    pub fn AIBinder_prepareTransaction(
        binder: *mut AIBinder,
        in_parcel: *mut *mut AParcel,
    ) -> binder_status_t;
    pub fn AIBinder_transact(
        binder: *mut AIBinder,
        code: transaction_code_t,
        in_parcel: *mut *mut AParcel,
        out_parcel: *mut *mut AParcel,
        flags: binder_flags_t,
    ) -> binder_status_t;

    pub fn AServiceManager_addService(
        binder: *mut AIBinder,
        instance: *const c_char,
    ) -> binder_status_t;

    pub fn ABinderProcess_startThreadPool();
    pub fn ABinderProcess_joinThreadPool();

    pub fn AParcel_delete(parcel: *mut AParcel);
    pub fn AParcel_getDataSize(parcel: *const AParcel) -> i32;
    pub fn AParcel_getDataPosition(parcel: *const AParcel) -> i32;
    pub fn AParcel_readInt32(parcel: *const AParcel, value: *mut i32) -> binder_status_t;
    pub fn AParcel_writeInt32(parcel: *mut AParcel, value: i32) -> binder_status_t;
    pub fn AParcel_readInt64(parcel: *const AParcel, value: *mut i64) -> binder_status_t;
    pub fn AParcel_writeInt64(parcel: *mut AParcel, value: i64) -> binder_status_t;
    pub fn AParcel_readStrongBinder(
        parcel: *const AParcel,
        binder: *mut *mut AIBinder,
    ) -> binder_status_t;
    pub fn AParcel_readParcelFileDescriptor(
        parcel: *const AParcel,
        fd: *mut c_int,
    ) -> binder_status_t;
}

pub fn get_property_i64(key: &str, default_val: i64) -> i64 {
    let mut k = Vec::with_capacity(key.len() + 1);
    k.extend_from_slice(key.as_bytes());
    k.push(0);
    let mut buf = [0u8; 92];
    let len = unsafe {
        __system_property_get(k.as_ptr() as *const c_char, buf.as_mut_ptr() as *mut c_char)
    };
    if len <= 0 {
        return default_val;
    }
    let s = core::str::from_utf8(&buf[..len as usize]).unwrap_or("");
    s.trim().parse::<i64>().unwrap_or(default_val)
}

pub fn android_log(prio: c_int, msg: &str) {
    let mut buf = Vec::with_capacity(msg.len() + 1);
    buf.extend_from_slice(msg.as_bytes());
    buf.push(0);
    unsafe {
        __android_log_write(
            prio,
            b"drmserver\0".as_ptr() as *const c_char,
            buf.as_ptr() as *const c_char,
        );
    }
}

#[macro_export]
macro_rules! alog_i {
    ($($arg:tt)*) => {
        $crate::sys::android_log($crate::sys::ANDROID_LOG_INFO, &format!($($arg)*))
    };
}

#[macro_export]
macro_rules! alog_w {
    ($($arg:tt)*) => {
        $crate::sys::android_log($crate::sys::ANDROID_LOG_WARN, &format!($($arg)*))
    };
}

#[macro_export]
macro_rules! alog_e {
    ($($arg:tt)*) => {
        $crate::sys::android_log($crate::sys::ANDROID_LOG_ERROR, &format!($($arg)*))
    };
}
