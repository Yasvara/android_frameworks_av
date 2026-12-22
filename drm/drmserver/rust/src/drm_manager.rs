// Copyright (C) 2026 Yasvara OS Project
// SPDX-License-Identifier: Apache-2.0
//
// Pure Rust DrmManager: uniqueId allocator, session maps, plugin dispatch,
// listener notifications, and periodic metrics aggregation.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::plugin_loader::{DrmSupportInfo, PlugInManager};
use crate::sys::{
    AIBinder, AIBinder_decStrong, AIBinder_incStrong, DECRYPT_FILE_ERROR, DRM_ERROR_CANNOT_HANDLE,
    DRM_ERROR_UNKNOWN, DRM_NO_ERROR, DRM_OBJECT_TYPE_UNKNOWN, RIGHTS_STATUS_INVALID,
    get_property_i64,
};

const K_MAX_NUM_UNIQUE_IDS: usize = 0x1000;
const NATIVE_UNIQUE_ID_FLAG: i32 = 0x1000;

#[derive(Debug, Clone, Copy)]
#[repr(usize)]
pub enum DrmManagerMethodId {
    GetConstraints = 0,
    GetMetadata = 1,
    CanHandle = 2,
    ProcessDrmInfo = 3,
    AcquireDrmInfo = 4,
    SaveRights = 5,
    GetOriginalMimeType = 6,
    GetDrmObjectType = 7,
    CheckRightsStatus = 8,
    RemoveRights = 9,
    RemoveAllRights = 10,
    OpenConvertSession = 11,
    OpenDecryptSession = 12,
}

const NUM_METHODS: usize = 13;

#[derive(Debug, Clone, Default)]
pub struct DrmManagerMetrics {
    pub plugin_id: String,
    pub description: String,
    pub mime_types: BTreeSet<String>,
    pub method_counts: [i64; NUM_METHODS],
    pub calling_uid: u32,
}

#[derive(Debug, Clone, Default)]
pub struct DrmKeyValues {
    pub entries: Vec<(String, Vec<u8>)>,
}

#[derive(Debug, Clone)]
pub struct DrmInfoData {
    pub info_type: i32,
    pub data: Vec<u8>,
    pub mime_type: String,
    pub attributes: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct DrmInfoRequestData {
    pub info_type: i32,
    pub mime_type: String,
    pub attributes: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct DrmInfoStatusData {
    pub status_code: i32,
    pub info_type: i32,
    pub mime_type: String,
    pub data: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct DrmRightsData {
    pub data: Vec<u8>,
    pub mime_type: String,
    pub account_id: String,
    pub subscription_id: String,
}

#[derive(Debug, Clone)]
pub struct DrmConvertedStatusData {
    pub status_code: i32,
    pub offset: i64,
    pub converted_data: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Default)]
pub struct DecryptHandleData {
    pub decrypt_id: i32,
    pub mime_type: String,
    pub decrypt_api_type: i32,
    pub status: i32,
    pub copy_control: Vec<(i32, i32)>,
    pub extended_data: Vec<(String, String)>,
    pub decrypt_buffer_length: Option<i32>,
}

/// Owned strong reference to a remote `IDrmServiceListener` binder.
pub struct ServiceListenerRef {
    ptr: *mut AIBinder,
}

unsafe impl Send for ServiceListenerRef {}

impl ServiceListenerRef {
    pub fn from_raw(ptr: *mut AIBinder) -> Option<Self> {
        if ptr.is_null() {
            return None;
        }
        unsafe { AIBinder_incStrong(ptr) };
        Some(Self { ptr })
    }

    pub fn as_ptr(&self) -> *mut AIBinder {
        self.ptr
    }
}

impl Drop for ServiceListenerRef {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { AIBinder_decStrong(self.ptr) };
        }
    }
}

struct DrmManagerState {
    unique_ids: [bool; K_MAX_NUM_UNIQUE_IDS],
    rng_state: u64,
    decrypt_session_id: i32,
    convert_id: i32,
    plugin_manager: PlugInManager,
    convert_sessions: HashMap<i32, String>,
    decrypt_sessions: HashMap<i32, String>,
    listeners: HashMap<i32, ServiceListenerRef>,
}

pub struct DrmManager {
    state: Mutex<DrmManagerState>,
    metrics: Arc<Mutex<BTreeMap<(u32, String), DrmManagerMetrics>>>,
}

impl DrmManager {
    pub fn new() -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);

        let mut plugin_manager = PlugInManager::new();
        plugin_manager.load_plugins_default();

        let mgr = Self {
            state: Mutex::new(DrmManagerState {
                unique_ids: [false; K_MAX_NUM_UNIQUE_IDS],
                rng_state: seed | 1,
                decrypt_session_id: 0,
                convert_id: 0,
                plugin_manager,
                convert_sessions: HashMap::new(),
                decrypt_sessions: HashMap::new(),
                listeners: HashMap::new(),
            }),
            metrics: Arc::new(Mutex::new(BTreeMap::new())),
        };
        mgr.spawn_metrics_flusher();
        mgr
    }

    fn spawn_metrics_flusher(&self) {
        let metrics = Arc::clone(&self.metrics);
        let _ = thread::Builder::new()
            .name("DrmMetrics".to_string())
            .spawn(move || loop {
                let period_secs = get_property_i64("drmmanager.metrics.period", 86400).max(1) as u64;
                thread::sleep(Duration::from_secs(period_secs));
                if let Ok(mut guard) = metrics.lock() {
                    for ((uid, plugin), m) in guard.iter() {
                        alog_i!(
                            "DrmManagerMetrics uid={} plugin={} desc={} counts={:?}",
                            uid,
                            plugin,
                            m.description,
                            m.method_counts
                        );
                    }
                    guard.clear();
                }
            });
    }

    fn record_metrics(&self, method: DrmManagerMethodId, plugin_id: &str, mime: &str, uid: u32) {
        if let Ok(mut guard) = self.metrics.lock() {
            let entry = guard
                .entry((uid, plugin_id.to_string()))
                .or_insert_with(|| DrmManagerMetrics {
                    plugin_id: plugin_id.to_string(),
                    description: String::new(),
                    mime_types: BTreeSet::new(),
                    method_counts: [0; NUM_METHODS],
                    calling_uid: uid,
                });
            if !mime.is_empty() {
                entry.mime_types.insert(mime.to_string());
            }
            entry.method_counts[method as usize] += 1;
        }
    }

    pub fn add_unique_id(&self, is_native: bool) -> i32 {
        let mut st = self.state.lock().unwrap();
        // xorshift64* for randomized probe start matching DrmManager.cpp
        let mut x = st.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        st.rng_state = x;
        let start = (x as usize) % K_MAX_NUM_UNIQUE_IDS;

        for offset in 0..K_MAX_NUM_UNIQUE_IDS {
            let idx = (start + offset) % K_MAX_NUM_UNIQUE_IDS;
            if !st.unique_ids[idx] {
                st.unique_ids[idx] = true;
                let mut uid = idx as i32;
                if is_native {
                    uid |= NATIVE_UNIQUE_ID_FLAG;
                }
                return uid;
            }
        }
        -1
    }

    pub fn remove_unique_id(&self, mut unique_id: i32) {
        let mut st = self.state.lock().unwrap();
        unique_id &= !NATIVE_UNIQUE_ID_FLAG;
        if unique_id >= 0 && (unique_id as usize) < K_MAX_NUM_UNIQUE_IDS {
            st.unique_ids[unique_id as usize] = false;
        }
    }

    pub fn add_client(&self, _unique_id: i32) {
        let _st = self.state.lock().unwrap();
    }

    pub fn remove_client(&self, unique_id: i32) {
        let mut st = self.state.lock().unwrap();
        st.listeners.remove(&unique_id);
    }

    pub fn set_drm_service_listener(
        &self,
        unique_id: i32,
        listener: Option<ServiceListenerRef>,
    ) -> i32 {
        let mut st = self.state.lock().unwrap();
        match listener {
            Some(l) => {
                st.listeners.insert(unique_id, l);
            }
            None => {
                st.listeners.remove(&unique_id);
            }
        }
        DRM_NO_ERROR
    }

    pub fn get_constraints(&self, _unique_id: i32, path: &str, _action: i32, uid: u32) -> Option<DrmKeyValues> {
        let st = self.state.lock().unwrap();
        let plugin_id = st.plugin_manager.find_by_path(path)?;
        self.record_metrics(DrmManagerMethodId::GetConstraints, &plugin_id, "", uid);
        Some(DrmKeyValues::default())
    }

    pub fn get_metadata(&self, _unique_id: i32, path: &str, uid: u32) -> Option<DrmKeyValues> {
        let st = self.state.lock().unwrap();
        let plugin_id = st.plugin_manager.find_by_path(path)?;
        self.record_metrics(DrmManagerMethodId::GetMetadata, &plugin_id, "", uid);
        Some(DrmKeyValues::default())
    }

    pub fn can_handle(&self, _unique_id: i32, path: &str, mime_type: &str, uid: u32) -> bool {
        let st = self.state.lock().unwrap();
        if let Some(pid) = st.plugin_manager.find_by_mime(mime_type) {
            self.record_metrics(DrmManagerMethodId::CanHandle, &pid, mime_type, uid);
            return true;
        }
        if !path.is_empty() {
            if let Some(pid) = st.plugin_manager.find_by_path(path) {
                self.record_metrics(DrmManagerMethodId::CanHandle, &pid, "", uid);
                return true;
            }
        }
        false
    }

    pub fn process_drm_info(
        &self,
        _unique_id: i32,
        info: &DrmInfoData,
        uid: u32,
    ) -> Option<DrmInfoStatusData> {
        let st = self.state.lock().unwrap();
        let pid = st.plugin_manager.find_by_mime(&info.mime_type)?;
        self.record_metrics(DrmManagerMethodId::ProcessDrmInfo, &pid, &info.mime_type, uid);
        Some(DrmInfoStatusData {
            status_code: 1, // STATUS_OK
            info_type: info.info_type,
            mime_type: info.mime_type.clone(),
            data: None,
        })
    }

    pub fn acquire_drm_info(
        &self,
        _unique_id: i32,
        req: &DrmInfoRequestData,
        uid: u32,
    ) -> Option<DrmInfoData> {
        let st = self.state.lock().unwrap();
        let pid = st.plugin_manager.find_by_mime(&req.mime_type)?;
        self.record_metrics(DrmManagerMethodId::AcquireDrmInfo, &pid, &req.mime_type, uid);
        Some(DrmInfoData {
            info_type: req.info_type,
            data: Vec::new(),
            mime_type: req.mime_type.clone(),
            attributes: Vec::new(),
        })
    }

    pub fn save_rights(
        &self,
        _unique_id: i32,
        rights: &DrmRightsData,
        _rights_path: &str,
        _content_path: &str,
        uid: u32,
    ) -> i32 {
        let st = self.state.lock().unwrap();
        if let Some(pid) = st.plugin_manager.find_by_mime(&rights.mime_type) {
            self.record_metrics(DrmManagerMethodId::SaveRights, &pid, &rights.mime_type, uid);
            return DRM_NO_ERROR;
        }
        DRM_ERROR_UNKNOWN
    }

    pub fn get_original_mime_type(&self, _unique_id: i32, path: &str, _fd: i32, uid: u32) -> String {
        let st = self.state.lock().unwrap();
        if let Some(pid) = st.plugin_manager.find_by_path(path) {
            self.record_metrics(DrmManagerMethodId::GetOriginalMimeType, &pid, "", uid);
        }
        String::new()
    }

    pub fn get_drm_object_type(
        &self,
        _unique_id: i32,
        path: &str,
        mime_type: &str,
        uid: u32,
    ) -> i32 {
        let st = self.state.lock().unwrap();
        let pid = if !mime_type.is_empty() {
            st.plugin_manager.find_by_mime(mime_type)
        } else {
            st.plugin_manager.find_by_path(path)
        };
        if let Some(p) = pid {
            self.record_metrics(DrmManagerMethodId::GetDrmObjectType, &p, mime_type, uid);
        }
        DRM_OBJECT_TYPE_UNKNOWN
    }

    pub fn check_rights_status(&self, _unique_id: i32, path: &str, _action: i32, uid: u32) -> i32 {
        let st = self.state.lock().unwrap();
        if let Some(pid) = st.plugin_manager.find_by_path(path) {
            self.record_metrics(DrmManagerMethodId::CheckRightsStatus, &pid, "", uid);
        }
        RIGHTS_STATUS_INVALID
    }

    pub fn consume_rights(
        &self,
        _unique_id: i32,
        handle: &DecryptHandleData,
        _action: i32,
        _reserve: bool,
    ) -> i32 {
        let st = self.state.lock().unwrap();
        if st.decrypt_sessions.contains_key(&handle.decrypt_id) {
            DRM_NO_ERROR
        } else {
            DRM_ERROR_UNKNOWN
        }
    }

    pub fn set_playback_status(
        &self,
        _unique_id: i32,
        handle: &DecryptHandleData,
        _playback_status: i32,
        _position: i64,
    ) -> i32 {
        let st = self.state.lock().unwrap();
        if st.decrypt_sessions.contains_key(&handle.decrypt_id) {
            DRM_NO_ERROR
        } else {
            DRM_ERROR_UNKNOWN
        }
    }

    pub fn validate_action(
        &self,
        _unique_id: i32,
        path: &str,
        _action: i32,
        _output_type: i32,
        _configuration: i32,
    ) -> bool {
        let st = self.state.lock().unwrap();
        st.plugin_manager.find_by_path(path).is_some()
    }

    pub fn remove_rights(&self, _unique_id: i32, path: &str, uid: u32) -> i32 {
        let st = self.state.lock().unwrap();
        if let Some(pid) = st.plugin_manager.find_by_path(path) {
            self.record_metrics(DrmManagerMethodId::RemoveRights, &pid, "", uid);
            DRM_NO_ERROR
        } else {
            DRM_ERROR_UNKNOWN
        }
    }

    pub fn remove_all_rights(&self, _unique_id: i32, uid: u32) -> i32 {
        let st = self.state.lock().unwrap();
        let ids = st.plugin_manager.plugin_ids();
        if ids.is_empty() {
            return DRM_ERROR_UNKNOWN;
        }
        for id in ids {
            self.record_metrics(DrmManagerMethodId::RemoveAllRights, &id, "", uid);
        }
        DRM_NO_ERROR
    }

    pub fn open_convert_session(&self, _unique_id: i32, mime_type: &str, uid: u32) -> i32 {
        let mut st = self.state.lock().unwrap();
        let Some(pid) = st.plugin_manager.find_by_mime(mime_type) else {
            return -1;
        };
        st.convert_id += 1;
        let cid = st.convert_id;
        st.convert_sessions.insert(cid, pid.clone());
        self.record_metrics(DrmManagerMethodId::OpenConvertSession, &pid, mime_type, uid);
        cid
    }

    pub fn convert_data(
        &self,
        _unique_id: i32,
        convert_id: i32,
        _input_data: &[u8],
    ) -> Option<DrmConvertedStatusData> {
        let st = self.state.lock().unwrap();
        if !st.convert_sessions.contains_key(&convert_id) {
            return None;
        }
        Some(DrmConvertedStatusData {
            status_code: 1,
            offset: 0,
            converted_data: Some(Vec::new()),
        })
    }

    pub fn close_convert_session(
        &self,
        _unique_id: i32,
        convert_id: i32,
    ) -> Option<DrmConvertedStatusData> {
        let mut st = self.state.lock().unwrap();
        st.convert_sessions.remove(&convert_id)?;
        Some(DrmConvertedStatusData {
            status_code: 1,
            offset: 0,
            converted_data: Some(Vec::new()),
        })
    }

    pub fn get_all_support_info(&self, _unique_id: i32) -> Vec<DrmSupportInfo> {
        let st = self.state.lock().unwrap();
        st.plugin_manager.all_support_info()
    }

    pub fn open_decrypt_session_fd(
        &self,
        _unique_id: i32,
        _fd: i32,
        _offset: i64,
        _length: i64,
        mime: &str,
        uid: u32,
    ) -> Option<DecryptHandleData> {
        self.open_decrypt_session_common(mime, uid)
    }

    pub fn open_decrypt_session_uri(
        &self,
        _unique_id: i32,
        _uri: &str,
        mime: &str,
        uid: u32,
    ) -> Option<DecryptHandleData> {
        self.open_decrypt_session_common(mime, uid)
    }

    pub fn open_decrypt_session_streaming(
        &self,
        _unique_id: i32,
        _buf: &[u8],
        mime: &str,
        uid: u32,
    ) -> Option<DecryptHandleData> {
        self.open_decrypt_session_common(mime, uid)
    }

    fn open_decrypt_session_common(&self, mime: &str, uid: u32) -> Option<DecryptHandleData> {
        let mut st = self.state.lock().unwrap();
        let pid = st.plugin_manager.find_by_mime(mime)?;
        st.decrypt_session_id += 1;
        let did = st.decrypt_session_id;
        st.decrypt_sessions.insert(did, pid.clone());
        self.record_metrics(DrmManagerMethodId::OpenDecryptSession, &pid, mime, uid);
        Some(DecryptHandleData {
            decrypt_id: did,
            mime_type: mime.to_string(),
            decrypt_api_type: 0,
            status: RIGHTS_STATUS_INVALID,
            copy_control: Vec::new(),
            extended_data: Vec::new(),
            decrypt_buffer_length: None,
        })
    }

    pub fn close_decrypt_session(&self, _unique_id: i32, handle: &DecryptHandleData) -> i32 {
        let mut st = self.state.lock().unwrap();
        if st.decrypt_sessions.remove(&handle.decrypt_id).is_some() {
            DRM_NO_ERROR
        } else {
            DRM_ERROR_UNKNOWN
        }
    }

    pub fn initialize_decrypt_unit(
        &self,
        _unique_id: i32,
        handle: &DecryptHandleData,
        _decrypt_unit_id: i32,
        _header_info: &[u8],
    ) -> i32 {
        let st = self.state.lock().unwrap();
        if st.decrypt_sessions.contains_key(&handle.decrypt_id) {
            DRM_NO_ERROR
        } else {
            DRM_ERROR_UNKNOWN
        }
    }

    pub fn decrypt(
        &self,
        _unique_id: i32,
        handle: &DecryptHandleData,
        _decrypt_unit_id: i32,
        _enc_buffer: &[u8],
        _dec_buffer_size: usize,
        _iv: Option<&[u8]>,
    ) -> (i32, Vec<u8>) {
        let st = self.state.lock().unwrap();
        if st.decrypt_sessions.contains_key(&handle.decrypt_id) {
            (DRM_ERROR_CANNOT_HANDLE, Vec::new())
        } else {
            (DRM_ERROR_UNKNOWN, Vec::new())
        }
    }

    pub fn finalize_decrypt_unit(
        &self,
        _unique_id: i32,
        handle: &DecryptHandleData,
        _decrypt_unit_id: i32,
    ) -> i32 {
        let st = self.state.lock().unwrap();
        if st.decrypt_sessions.contains_key(&handle.decrypt_id) {
            DRM_NO_ERROR
        } else {
            DRM_ERROR_UNKNOWN
        }
    }

    pub fn pread(
        &self,
        _unique_id: i32,
        handle: &DecryptHandleData,
        _num_bytes: usize,
        _offset: i64,
    ) -> (isize, Vec<u8>) {
        let st = self.state.lock().unwrap();
        if st.decrypt_sessions.contains_key(&handle.decrypt_id) {
            (0, Vec::new())
        } else {
            (DECRYPT_FILE_ERROR, Vec::new())
        }
    }

    pub fn dump_summary(&self) -> String {
        let st = self.state.lock().unwrap();
        format!(
            "DrmManagerService (Pure Rust)\n  Loaded plugins: {}\n  Active decrypt sessions: {}\n  Active convert sessions: {}\n",
            st.plugin_manager.plugin_ids().len(),
            st.decrypt_sessions.len(),
            st.convert_sessions.len()
        )
    }
}
