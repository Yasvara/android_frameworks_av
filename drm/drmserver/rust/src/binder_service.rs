// Copyright (C) 2026 Yasvara OS Project
// SPDX-License-Identifier: Apache-2.0
//
// Full IDrmManagerService Binder service ("drm.IDrmManagerService" / "drm.drmManager")
// over libbinder_ndk with exact libbinder String8 & DecryptHandle wire parity,
// plus SELinux "drmservice" + AID_MEDIA enforcement.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use crate::drm_manager::{
    DecryptHandleData, DrmInfoData, DrmInfoRequestData, DrmManager, DrmRightsData,
    ServiceListenerRef,
};
use crate::sys::{
    binder_status_t, close, freecon, getcon, getpidcon, is_selinux_enabled, selinux_check_access,
    selinux_log_callback, selinux_set_callback, transaction_code_t, write, AIBinder,
    AIBinder_Class_define, AIBinder_Class_setOnDump, AIBinder_getCallingPid,
    AIBinder_getCallingSid, AIBinder_getCallingUid, AIBinder_getUserData, AIBinder_new,
    AIBinder_setRequestingSid, AParcel, AParcel_getDataPosition, AParcel_getDataSize,
    AParcel_readInt32, AParcel_readInt64, AParcel_readParcelFileDescriptor,
    AParcel_readStrongBinder, AParcel_writeInt32, AParcel_writeInt64, AServiceManager_addService,
    SelinuxCallback, AID_MEDIA, DRM_ERROR_NO_PERMISSION, DRM_NO_ERROR, INVALID_BUFFER_LENGTH,
    MAX_BINDER_TRANSACTION_SIZE, SELINUX_CB_LOG, STATUS_BAD_VALUE, STATUS_OK,
    STATUS_UNKNOWN_TRANSACTION,
};

const SERVICE_NAME: &[u8] = b"drm.drmManager\0";
const INTERFACE_DESCRIPTOR: &[u8] = b"drm.IDrmManagerService\0";
const SELINUX_CLASS_DRMSERVICE: &[u8] = b"drmservice\0";

// ---- IDrmManagerService transaction codes (FIRST_CALL_TRANSACTION = 1) ----
const TXN_ADD_UNIQUEID: u32 = 1;
const TXN_REMOVE_UNIQUEID: u32 = 2;
const TXN_ADD_CLIENT: u32 = 3;
const TXN_REMOVE_CLIENT: u32 = 4;
const TXN_SET_DRM_SERVICE_LISTENER: u32 = 5;
const TXN_INSTALL_DRM_ENGINE: u32 = 6;
const TXN_GET_CONSTRAINTS_FROM_CONTENT: u32 = 7;
const TXN_GET_METADATA_FROM_CONTENT: u32 = 8;
const TXN_CAN_HANDLE: u32 = 9;
const TXN_PROCESS_DRM_INFO: u32 = 10;
const TXN_ACQUIRE_DRM_INFO: u32 = 11;
const TXN_SAVE_RIGHTS: u32 = 12;
const TXN_GET_ORIGINAL_MIMETYPE: u32 = 13;
const TXN_GET_DRM_OBJECT_TYPE: u32 = 14;
const TXN_CHECK_RIGHTS_STATUS: u32 = 15;
const TXN_CONSUME_RIGHTS: u32 = 16;
const TXN_SET_PLAYBACK_STATUS: u32 = 17;
const TXN_VALIDATE_ACTION: u32 = 18;
const TXN_REMOVE_RIGHTS: u32 = 19;
const TXN_REMOVE_ALL_RIGHTS: u32 = 20;
const TXN_OPEN_CONVERT_SESSION: u32 = 21;
const TXN_CONVERT_DATA: u32 = 22;
const TXN_CLOSE_CONVERT_SESSION: u32 = 23;
const TXN_GET_ALL_SUPPORT_INFO: u32 = 24;
const TXN_OPEN_DECRYPT_SESSION: u32 = 25;
const TXN_OPEN_DECRYPT_SESSION_FROM_URI: u32 = 26;
const TXN_OPEN_DECRYPT_SESSION_FOR_STREAMING: u32 = 27;
const TXN_CLOSE_DECRYPT_SESSION: u32 = 28;
const TXN_INITIALIZE_DECRYPT_UNIT: u32 = 29;
const TXN_DECRYPT: u32 = 30;
const TXN_FINALIZE_DECRYPT_UNIT: u32 = 31;
const TXN_PREAD: u32 = 32;

#[derive(Clone, Copy)]
enum DrmPerm {
    ConsumeRights,
    SetPlaybackStatus,
    OpenDecryptSession,
    CloseDecryptSession,
    InitializeDecryptUnit,
    Decrypt,
    FinalizeDecryptUnit,
    Pread,
}

impl DrmPerm {
    fn label(self) -> &'static [u8] {
        match self {
            DrmPerm::ConsumeRights => b"consumeRights\0",
            DrmPerm::SetPlaybackStatus => b"setPlaybackStatus\0",
            DrmPerm::OpenDecryptSession => b"openDecryptSession\0",
            DrmPerm::CloseDecryptSession => b"closeDecryptSession\0",
            DrmPerm::InitializeDecryptUnit => b"initializeDecryptUnit\0",
            DrmPerm::Decrypt => b"decrypt\0",
            DrmPerm::FinalizeDecryptUnit => b"finalizeDecryptUnit\0",
            DrmPerm::Pread => b"pread\0",
        }
    }
}

struct SelinuxState {
    enabled: bool,
    drmserver_context: Vec<u8>,
}

static SELINUX_STATE: OnceLock<Mutex<SelinuxState>> = OnceLock::new();

fn init_selinux() {
    let enabled = unsafe { is_selinux_enabled() } > 0;
    let mut ctx_bytes = Vec::new();
    if enabled {
        let mut raw_ctx: *mut c_char = ptr::null_mut();
        if unsafe { getcon(&mut raw_ctx) } != 0 || raw_ctx.is_null() {
            alog_e!("SELinux: DrmManagerService failed to get context. Aborting.");
            std::process::abort();
        }
        let s = unsafe { CStr::from_ptr(raw_ctx).to_bytes_with_nul().to_vec() };
        unsafe { freecon(raw_ctx) };
        ctx_bytes = s;
    }

    unsafe {
        selinux_set_callback(
            SELINUX_CB_LOG,
            SelinuxCallback {
                func_log: selinux_log_callback,
            },
        );
    }

    let _ = SELINUX_STATE.set(Mutex::new(SelinuxState {
        enabled,
        drmserver_context: ctx_bytes,
    }));
}

fn is_protected_call_allowed(perm: DrmPerm) -> bool {
    let uid = unsafe { AIBinder_getCallingUid() };
    if uid != AID_MEDIA {
        return false;
    }
    let Some(lock) = SELINUX_STATE.get() else {
        return true;
    };
    let guard = lock.lock().unwrap();
    if !guard.enabled {
        return true;
    }

    let spid = unsafe { AIBinder_getCallingPid() };
    let ssid = unsafe { AIBinder_getCallingSid() };
    let mut sctx_alloc: *mut c_char = ptr::null_mut();

    let scon = if !ssid.is_null() {
        ssid
    } else {
        if unsafe { getpidcon(spid, &mut sctx_alloc) } != 0 || sctx_alloc.is_null() {
            alog_e!("SELinux: getpidcon(pid={}) failed.", spid);
            return false;
        }
        sctx_alloc as *const c_char
    };

    let allowed = unsafe {
        selinux_check_access(
            scon,
            guard.drmserver_context.as_ptr() as *const c_char,
            SELINUX_CLASS_DRMSERVICE.as_ptr() as *const c_char,
            perm.label().as_ptr() as *const c_char,
            ptr::null_mut(),
        ) == 0
    };

    if !sctx_alloc.is_null() {
        unsafe { freecon(sctx_alloc) };
    }
    allowed
}

// ============================================================================
// Exact libbinder Parcel helpers (String8, raw bytes, DecryptHandle) over AParcel
// ============================================================================

#[inline]
fn parcel_avail(p: *const AParcel) -> usize {
    let sz = unsafe { AParcel_getDataSize(p) };
    let pos = unsafe { AParcel_getDataPosition(p) };
    if sz > pos {
        (sz - pos) as usize
    } else {
        0
    }
}

fn read_i32(p: *const AParcel) -> i32 {
    let mut v: i32 = 0;
    unsafe { AParcel_readInt32(p, &mut v) };
    v
}

fn read_i64(p: *const AParcel) -> i64 {
    let mut v: i64 = 0;
    unsafe { AParcel_readInt64(p, &mut v) };
    v
}

fn write_i32(p: *mut AParcel, v: i32) {
    unsafe { AParcel_writeInt32(p, v) };
}

fn write_i64(p: *mut AParcel, v: i64) {
    unsafe { AParcel_writeInt64(p, v) };
}

/// Reads `len` raw bytes padded to 4-byte boundary (matching `Parcel::readInplace`).
fn read_raw_padded(p: *const AParcel, len: usize) -> Option<Vec<u8>> {
    if len > parcel_avail(p) || len > MAX_BINDER_TRANSACTION_SIZE {
        return None;
    }
    if len == 0 {
        return Some(Vec::new());
    }
    let words = (len + 3) / 4;
    let mut out = Vec::with_capacity(words * 4);
    for _ in 0..words {
        let mut w: i32 = 0;
        if unsafe { AParcel_readInt32(p, &mut w) } != STATUS_OK {
            return None;
        }
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.truncate(len);
    Some(out)
}

/// Writes `bytes` padded with zero bytes to a 4-byte boundary (matching `Parcel::write`).
fn write_raw_padded(p: *mut AParcel, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let mut i = 0;
    while i < bytes.len() {
        let mut word = [0u8; 4];
        let rem = (bytes.len() - i).min(4);
        word[..rem].copy_from_slice(&bytes[i..i + rem]);
        write_i32(p, i32::from_le_bytes(word));
        i += 4;
    }
}

/// Reads `libbinder` `Parcel::readString8()` (int32 len + len+1 NUL-terminated UTF-8 padded to 4).
fn read_string8(p: *const AParcel) -> String {
    let len = read_i32(p);
    if len < 0 {
        return String::new();
    }
    let total = (len as usize) + 1;
    let Some(mut bytes) = read_raw_padded(p, total) else {
        return String::new();
    };
    if bytes.last() == Some(&0) {
        bytes.pop();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Writes `libbinder` `Parcel::writeString8()` (int32 len + len+1 NUL-terminated UTF-8 padded to 4).
fn write_string8(p: *mut AParcel, s: &str) {
    let b = s.as_bytes();
    write_i32(p, b.len() as i32);
    let mut buf = Vec::with_capacity(b.len() + 1);
    buf.extend_from_slice(b);
    buf.push(0);
    write_raw_padded(p, &buf);
}

fn read_decrypt_handle(p: *const AParcel) -> DecryptHandleData {
    if parcel_avail(p) == 0 {
        return DecryptHandleData::default();
    }
    let decrypt_id = read_i32(p);
    let mime_type = read_string8(p);
    let decrypt_api_type = read_i32(p);
    let status = read_i32(p);

    let cc_size = read_i32(p).max(0).min(1024) as usize;
    let mut copy_control = Vec::with_capacity(cc_size);
    for _ in 0..cc_size {
        let k = read_i32(p);
        let v = read_i32(p);
        copy_control.push((k, v));
    }

    let ext_size = read_i32(p).max(0).min(1024) as usize;
    let mut extended_data = Vec::with_capacity(ext_size);
    for _ in 0..ext_size {
        let k = read_string8(p);
        let v = read_string8(p);
        extended_data.push((k, v));
    }

    let buf_len = read_i32(p);
    let decrypt_buffer_length = if buf_len != INVALID_BUFFER_LENGTH {
        Some(buf_len)
    } else {
        None
    };

    DecryptHandleData {
        decrypt_id,
        mime_type,
        decrypt_api_type,
        status,
        copy_control,
        extended_data,
        decrypt_buffer_length,
    }
}

fn write_decrypt_handle(p: *mut AParcel, h: &DecryptHandleData) {
    write_i32(p, h.decrypt_id);
    write_string8(p, &h.mime_type);
    write_i32(p, h.decrypt_api_type);
    write_i32(p, h.status);

    write_i32(p, h.copy_control.len() as i32);
    for &(k, v) in &h.copy_control {
        write_i32(p, k);
        write_i32(p, v);
    }

    write_i32(p, h.extended_data.len() as i32);
    for (k, v) in &h.extended_data {
        write_string8(p, k);
        write_string8(p, v);
    }

    write_i32(p, h.decrypt_buffer_length.unwrap_or(INVALID_BUFFER_LENGTH));
}

// ============================================================================
// AIBinder_Class callbacks & service instantiation
// ============================================================================

unsafe extern "C" fn on_create(args: *mut c_void) -> *mut c_void {
    args
}

unsafe extern "C" fn on_destroy(user_data: *mut c_void) {
    if !user_data.is_null() {
        drop(Box::from_raw(user_data as *mut DrmManager));
    }
}

unsafe extern "C" fn on_dump(
    binder: *mut AIBinder,
    fd: c_int,
    _args: *mut *const c_char,
    _num_args: u32,
) -> binder_status_t {
    let mgr_ptr = AIBinder_getUserData(binder) as *const DrmManager;
    if mgr_ptr.is_null() {
        return STATUS_OK;
    }
    let summary = (*mgr_ptr).dump_summary();
    let _ = write(fd, summary.as_ptr() as *const c_void, summary.len());
    STATUS_OK
}

unsafe extern "C" fn on_transact(
    binder: *mut AIBinder,
    code: transaction_code_t,
    in_p: *const AParcel,
    out_p: *mut AParcel,
) -> binder_status_t {
    let mgr_ptr = AIBinder_getUserData(binder) as *const DrmManager;
    if mgr_ptr.is_null() {
        return STATUS_BAD_VALUE;
    }
    let mgr = &*mgr_ptr;
    let uid = AIBinder_getCallingUid();

    match code {
        TXN_ADD_UNIQUEID => {
            let is_native = read_i32(in_p) != 0;
            write_i32(out_p, mgr.add_unique_id(is_native));
            DRM_NO_ERROR
        }
        TXN_REMOVE_UNIQUEID => {
            mgr.remove_unique_id(read_i32(in_p));
            DRM_NO_ERROR
        }
        TXN_ADD_CLIENT => {
            mgr.add_client(read_i32(in_p));
            DRM_NO_ERROR
        }
        TXN_REMOVE_CLIENT => {
            mgr.remove_client(read_i32(in_p));
            DRM_NO_ERROR
        }
        TXN_SET_DRM_SERVICE_LISTENER => {
            let unique_id = read_i32(in_p);
            let mut listener_binder: *mut AIBinder = ptr::null_mut();
            let _ = AParcel_readStrongBinder(in_p, &mut listener_binder);
            let listener = ServiceListenerRef::from_raw(listener_binder);
            let status = mgr.set_drm_service_listener(unique_id, listener);
            write_i32(out_p, status);
            DRM_NO_ERROR
        }
        TXN_INSTALL_DRM_ENGINE => DRM_NO_ERROR,
        TXN_GET_CONSTRAINTS_FROM_CONTENT => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            let action = read_i32(in_p);
            if let Some(c) = mgr.get_constraints(unique_id, &path, action, uid) {
                write_i32(out_p, c.entries.len() as i32);
                for (k, v) in &c.entries {
                    write_string8(out_p, k);
                    if v.is_empty() {
                        write_i32(out_p, 0);
                    } else {
                        let mut z = v.clone();
                        z.push(0);
                        write_i32(out_p, z.len() as i32);
                        write_raw_padded(out_p, &z);
                    }
                }
            }
            DRM_NO_ERROR
        }
        TXN_GET_METADATA_FROM_CONTENT => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            if let Some(m) = mgr.get_metadata(unique_id, &path, uid) {
                write_i32(out_p, m.entries.len() as i32);
                for (k, v) in &m.entries {
                    write_string8(out_p, k);
                    if v.is_empty() {
                        write_i32(out_p, 0);
                    } else {
                        let mut z = v.clone();
                        z.push(0);
                        write_i32(out_p, z.len() as i32);
                        write_raw_padded(out_p, &z);
                    }
                }
            }
            DRM_NO_ERROR
        }
        TXN_CAN_HANDLE => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            let mime = read_string8(in_p);
            write_i32(out_p, mgr.can_handle(unique_id, &path, &mime, uid) as i32);
            DRM_NO_ERROR
        }
        TXN_PROCESS_DRM_INFO => {
            let unique_id = read_i32(in_p);
            let info_type = read_i32(in_p);
            let buf_sz = read_i32(in_p) as usize;
            let Some(data) = read_raw_padded(in_p, buf_sz) else {
                return STATUS_BAD_VALUE;
            };
            let mime_type = read_string8(in_p);
            let count = read_i32(in_p).max(0).min(1024) as usize;
            let mut attributes = Vec::with_capacity(count);
            for _ in 0..count {
                let k = read_string8(in_p);
                let v = read_string8(in_p);
                attributes.push((k, if v == "NULL" { String::new() } else { v }));
            }
            let info = DrmInfoData {
                info_type,
                data,
                mime_type,
                attributes,
            };
            if let Some(st) = mgr.process_drm_info(unique_id, &info, uid) {
                write_i32(out_p, st.status_code);
                write_i32(out_p, st.info_type);
                write_string8(out_p, &st.mime_type);
                if let Some(b) = st.data {
                    write_i32(out_p, b.len() as i32);
                    if !b.is_empty() {
                        write_raw_padded(out_p, &b);
                    }
                }
            }
            DRM_NO_ERROR
        }
        TXN_ACQUIRE_DRM_INFO => {
            let unique_id = read_i32(in_p);
            let info_type = read_i32(in_p);
            let mime_type = read_string8(in_p);
            let count = read_i32(in_p).max(0).min(1024) as usize;
            let mut attributes = Vec::with_capacity(count);
            for _ in 0..count {
                if parcel_avail(in_p) == 0 {
                    break;
                }
                let k = read_string8(in_p);
                if k == "FileDescriptorKey" {
                    let mut fd: c_int = -1;
                    let _ = AParcel_readParcelFileDescriptor(in_p, &mut fd);
                    attributes.push((k, fd.to_string()));
                } else {
                    let v = read_string8(in_p);
                    attributes.push((k, if v == "NULL" { String::new() } else { v }));
                }
            }
            let req = DrmInfoRequestData {
                info_type,
                mime_type,
                attributes,
            };
            if let Some(info) = mgr.acquire_drm_info(unique_id, &req, uid) {
                write_i32(out_p, info.info_type);
                write_i32(out_p, info.data.len() as i32);
                if !info.data.is_empty() {
                    write_raw_padded(out_p, &info.data);
                }
                write_string8(out_p, &info.mime_type);
                write_i32(out_p, info.attributes.len() as i32);
                for (k, v) in &info.attributes {
                    write_string8(out_p, k);
                    write_string8(out_p, if v.is_empty() { "NULL" } else { v });
                }
            }
            DRM_NO_ERROR
        }
        TXN_SAVE_RIGHTS => {
            let unique_id = read_i32(in_p);
            let buf_sz = read_i32(in_p) as usize;
            let Some(data) = read_raw_padded(in_p, buf_sz) else {
                write_i32(out_p, STATUS_BAD_VALUE);
                return DRM_NO_ERROR;
            };
            let norm = |s: String| if s == "NULL" { String::new() } else { s };
            let rights = DrmRightsData {
                data,
                mime_type: norm(read_string8(in_p)),
                account_id: norm(read_string8(in_p)),
                subscription_id: norm(read_string8(in_p)),
            };
            let rights_path = norm(read_string8(in_p));
            let content_path = norm(read_string8(in_p));
            let status = mgr.save_rights(unique_id, &rights, &rights_path, &content_path, uid);
            write_i32(out_p, status);
            DRM_NO_ERROR
        }
        TXN_GET_ORIGINAL_MIMETYPE => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            let is_fd_valid = read_i32(in_p);
            let mut fd: c_int = -1;
            if is_fd_valid != 0 {
                let _ = AParcel_readParcelFileDescriptor(in_p, &mut fd);
            }
            let mime = mgr.get_original_mime_type(unique_id, &path, fd, uid);
            if fd >= 0 {
                close(fd);
            }
            write_string8(out_p, &mime);
            DRM_NO_ERROR
        }
        TXN_GET_DRM_OBJECT_TYPE => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            let mime = read_string8(in_p);
            write_i32(out_p, mgr.get_drm_object_type(unique_id, &path, &mime, uid));
            DRM_NO_ERROR
        }
        TXN_CHECK_RIGHTS_STATUS => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            let action = read_i32(in_p);
            write_i32(out_p, mgr.check_rights_status(unique_id, &path, action, uid));
            DRM_NO_ERROR
        }
        TXN_CONSUME_RIGHTS => {
            let unique_id = read_i32(in_p);
            let handle = read_decrypt_handle(in_p);
            let action = read_i32(in_p);
            let reserve = read_i32(in_p) != 0;
            let status = if is_protected_call_allowed(DrmPerm::ConsumeRights) {
                mgr.consume_rights(unique_id, &handle, action, reserve)
            } else {
                DRM_ERROR_NO_PERMISSION
            };
            write_i32(out_p, status);
            DRM_NO_ERROR
        }
        TXN_SET_PLAYBACK_STATUS => {
            let unique_id = read_i32(in_p);
            let handle = read_decrypt_handle(in_p);
            let playback_status = read_i32(in_p);
            let position = read_i64(in_p);
            let status = if is_protected_call_allowed(DrmPerm::SetPlaybackStatus) {
                mgr.set_playback_status(unique_id, &handle, playback_status, position)
            } else {
                DRM_ERROR_NO_PERMISSION
            };
            write_i32(out_p, status);
            DRM_NO_ERROR
        }
        TXN_VALIDATE_ACTION => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            let action = read_i32(in_p);
            let output_type = read_i32(in_p);
            let configuration = read_i32(in_p);
            let ok = mgr.validate_action(unique_id, &path, action, output_type, configuration);
            write_i32(out_p, ok as i32);
            DRM_NO_ERROR
        }
        TXN_REMOVE_RIGHTS => {
            let unique_id = read_i32(in_p);
            let path = read_string8(in_p);
            write_i32(out_p, mgr.remove_rights(unique_id, &path, uid));
            DRM_NO_ERROR
        }
        TXN_REMOVE_ALL_RIGHTS => {
            let unique_id = read_i32(in_p);
            write_i32(out_p, mgr.remove_all_rights(unique_id, uid));
            DRM_NO_ERROR
        }
        TXN_OPEN_CONVERT_SESSION => {
            let unique_id = read_i32(in_p);
            let mime = read_string8(in_p);
            write_i32(out_p, mgr.open_convert_session(unique_id, &mime, uid));
            DRM_NO_ERROR
        }
        TXN_CONVERT_DATA => {
            let unique_id = read_i32(in_p);
            let convert_id = read_i32(in_p);
            let buf_sz = read_i32(in_p) as usize;
            let Some(input_data) = read_raw_padded(in_p, buf_sz) else {
                return STATUS_BAD_VALUE;
            };
            if let Some(st) = mgr.convert_data(unique_id, convert_id, &input_data) {
                write_i32(out_p, st.status_code);
                write_i64(out_p, st.offset);
                if let Some(b) = st.converted_data {
                    write_i32(out_p, b.len() as i32);
                    if !b.is_empty() {
                        write_raw_padded(out_p, &b);
                    }
                }
            }
            DRM_NO_ERROR
        }
        TXN_CLOSE_CONVERT_SESSION => {
            let unique_id = read_i32(in_p);
            let convert_id = read_i32(in_p);
            if let Some(st) = mgr.close_convert_session(unique_id, convert_id) {
                write_i32(out_p, st.status_code);
                write_i64(out_p, st.offset);
                if let Some(b) = st.converted_data {
                    write_i32(out_p, b.len() as i32);
                    if !b.is_empty() {
                        write_raw_padded(out_p, &b);
                    }
                }
            }
            DRM_NO_ERROR
        }
        TXN_GET_ALL_SUPPORT_INFO => {
            let unique_id = read_i32(in_p);
            let infos = mgr.get_all_support_info(unique_id);
            write_i32(out_p, infos.len() as i32);
            for info in &infos {
                write_i32(out_p, info.file_suffixes.len() as i32);
                for s in &info.file_suffixes {
                    write_string8(out_p, s);
                }
                write_i32(out_p, info.mime_types.len() as i32);
                for m in &info.mime_types {
                    write_string8(out_p, m);
                }
                write_string8(out_p, &info.description);
            }
            write_i32(out_p, DRM_NO_ERROR);
            DRM_NO_ERROR
        }
        TXN_OPEN_DECRYPT_SESSION => {
            let unique_id = read_i32(in_p);
            let mut fd: c_int = -1;
            let _ = AParcel_readParcelFileDescriptor(in_p, &mut fd);
            let offset = read_i64(in_p);
            let length = read_i64(in_p);
            let mime = read_string8(in_p);
            if is_protected_call_allowed(DrmPerm::OpenDecryptSession) {
                if let Some(h) = mgr.open_decrypt_session_fd(unique_id, fd, offset, length, &mime, uid)
                {
                    write_decrypt_handle(out_p, &h);
                }
            }
            if fd >= 0 {
                close(fd);
            }
            DRM_NO_ERROR
        }
        TXN_OPEN_DECRYPT_SESSION_FROM_URI => {
            let unique_id = read_i32(in_p);
            let uri = read_string8(in_p);
            let mime = read_string8(in_p);
            if is_protected_call_allowed(DrmPerm::OpenDecryptSession) {
                if let Some(h) = mgr.open_decrypt_session_uri(unique_id, &uri, &mime, uid) {
                    write_decrypt_handle(out_p, &h);
                }
            }
            DRM_NO_ERROR
        }
        TXN_OPEN_DECRYPT_SESSION_FOR_STREAMING => {
            let unique_id = read_i32(in_p);
            let buf_sz = read_i32(in_p).max(0) as usize;
            let buf = read_raw_padded(in_p, buf_sz).unwrap_or_default();
            let mime = read_string8(in_p);
            if is_protected_call_allowed(DrmPerm::OpenDecryptSession) {
                if let Some(h) = mgr.open_decrypt_session_streaming(unique_id, &buf, &mime, uid) {
                    write_decrypt_handle(out_p, &h);
                }
            }
            DRM_NO_ERROR
        }
        TXN_CLOSE_DECRYPT_SESSION => {
            let unique_id = read_i32(in_p);
            let handle = read_decrypt_handle(in_p);
            let status = if is_protected_call_allowed(DrmPerm::CloseDecryptSession) {
                mgr.close_decrypt_session(unique_id, &handle)
            } else {
                DRM_ERROR_NO_PERMISSION
            };
            write_i32(out_p, status);
            DRM_NO_ERROR
        }
        TXN_INITIALIZE_DECRYPT_UNIT => {
            let unique_id = read_i32(in_p);
            let handle = read_decrypt_handle(in_p);
            let unit_id = read_i32(in_p);
            let buf_sz = read_i32(in_p) as usize;
            let Some(header_info) = read_raw_padded(in_p, buf_sz) else {
                write_i32(out_p, STATUS_BAD_VALUE);
                return DRM_NO_ERROR;
            };
            let status = if is_protected_call_allowed(DrmPerm::InitializeDecryptUnit) {
                mgr.initialize_decrypt_unit(unique_id, &handle, unit_id, &header_info)
            } else {
                DRM_ERROR_NO_PERMISSION
            };
            write_i32(out_p, status);
            DRM_NO_ERROR
        }
        TXN_DECRYPT => {
            let unique_id = read_i32(in_p);
            let handle = read_decrypt_handle(in_p);
            let unit_id = read_i32(in_p);
            let dec_sz = read_i32(in_p) as usize;
            let enc_sz = read_i32(in_p) as usize;
            if dec_sz > MAX_BINDER_TRANSACTION_SIZE {
                write_i32(out_p, STATUS_BAD_VALUE);
                write_i32(out_p, 0);
                return DRM_NO_ERROR;
            }
            let Some(enc_buf) = read_raw_padded(in_p, enc_sz) else {
                write_i32(out_p, STATUS_BAD_VALUE);
                write_i32(out_p, 0);
                return DRM_NO_ERROR;
            };
            let iv = if parcel_avail(in_p) > 0 {
                let iv_len = read_i32(in_p) as usize;
                read_raw_padded(in_p, iv_len)
            } else {
                None
            };
            let (status, dec_out) = if is_protected_call_allowed(DrmPerm::Decrypt) {
                mgr.decrypt(unique_id, &handle, unit_id, &enc_buf, dec_sz, iv.as_deref())
            } else {
                (DRM_ERROR_NO_PERMISSION, Vec::new())
            };
            write_i32(out_p, status);
            if status == DRM_NO_ERROR {
                write_i32(out_p, dec_out.len() as i32);
                write_raw_padded(out_p, &dec_out);
            }
            DRM_NO_ERROR
        }
        TXN_FINALIZE_DECRYPT_UNIT => {
            let unique_id = read_i32(in_p);
            let handle = read_decrypt_handle(in_p);
            let unit_id = read_i32(in_p);
            let status = if is_protected_call_allowed(DrmPerm::FinalizeDecryptUnit) {
                mgr.finalize_decrypt_unit(unique_id, &handle, unit_id)
            } else {
                DRM_ERROR_NO_PERMISSION
            };
            write_i32(out_p, status);
            DRM_NO_ERROR
        }
        TXN_PREAD => {
            let unique_id = read_i32(in_p);
            let handle = read_decrypt_handle(in_p);
            let num_bytes = read_i32(in_p) as usize;
            if num_bytes > MAX_BINDER_TRANSACTION_SIZE {
                write_i32(out_p, STATUS_BAD_VALUE);
                return DRM_NO_ERROR;
            }
            let offset = read_i64(in_p);
            let (res, data) = if is_protected_call_allowed(DrmPerm::Pread) {
                mgr.pread(unique_id, &handle, num_bytes, offset)
            } else {
                (DRM_ERROR_NO_PERMISSION as isize, Vec::new())
            };
            write_i32(out_p, res as i32);
            if res > 0 {
                write_raw_padded(out_p, &data[..(res as usize).min(data.len())]);
            }
            DRM_NO_ERROR
        }
        _ => STATUS_UNKNOWN_TRANSACTION,
    }
}

pub fn instantiate() -> Result<(), binder_status_t> {
    init_selinux();

    let clazz = unsafe {
        AIBinder_Class_define(
            INTERFACE_DESCRIPTOR.as_ptr() as *const c_char,
            on_create,
            on_destroy,
            on_transact,
        )
    };
    if clazz.is_null() {
        alog_e!("Failed to define AIBinder_Class for drm.IDrmManagerService");
        return Err(STATUS_BAD_VALUE);
    }
    unsafe { AIBinder_Class_setOnDump(clazz, on_dump) };

    let mgr = Box::into_raw(Box::new(DrmManager::new())) as *mut c_void;
    let binder = unsafe { AIBinder_new(clazz, mgr) };
    if binder.is_null() {
        unsafe { drop(Box::from_raw(mgr as *mut DrmManager)) };
        alog_e!("Failed to instantiate AIBinder for drm.drmManager");
        return Err(STATUS_BAD_VALUE);
    }

    unsafe { AIBinder_setRequestingSid(binder, true) };

    let status = unsafe {
        AServiceManager_addService(binder, SERVICE_NAME.as_ptr() as *const c_char)
    };
    if status != STATUS_OK {
        alog_e!("AServiceManager_addService(drm.drmManager) failed: {}", status);
        return Err(status);
    }

    alog_i!("drm.drmManager service registered (Pure Rust)");
    Ok(())
}
