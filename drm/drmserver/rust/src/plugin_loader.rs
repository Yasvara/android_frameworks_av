// Copyright (C) 2026 Yasvara OS Project
// SPDX-License-Identifier: Apache-2.0
//
// Dynamic DRM plugin loader (dlopen / dlsym / dlclose) replacing PlugInManager.h.
// Scans /system/lib64/drm (64-bit) or /system/lib/drm (32-bit) for *.so plugins
// exporting C factory symbols `create` and `destroy`.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ffi::{c_void, CStr, CString};
use std::fs;
use std::path::Path;

use crate::sys::{dlclose, dlerror, dlopen, dlsym, RTLD_LAZY};

#[cfg(target_pointer_width = "64")]
pub const DEFAULT_PLUGIN_DIR: &str = "/system/lib64/drm";

#[cfg(target_pointer_width = "32")]
pub const DEFAULT_PLUGIN_DIR: &str = "/system/lib/drm";

const PLUGIN_CREATE_SYM: &[u8] = b"create\0";
const PLUGIN_DESTROY_SYM: &[u8] = b"destroy\0";

pub type CreateFn = unsafe extern "C" fn() -> *mut c_void;
pub type DestroyFn = unsafe extern "C" fn(*mut c_void);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct DrmSupportInfo {
    pub file_suffixes: Vec<String>,
    pub mime_types: Vec<String>,
    pub description: String,
}

impl DrmSupportInfo {
    pub fn is_supported_mime_type(&self, mime: &str) -> bool {
        !mime.is_empty() && self.mime_types.iter().any(|m| m.eq_ignore_ascii_case(mime))
    }

    pub fn is_supported_file_suffix(&self, suffix: &str) -> bool {
        !suffix.is_empty() && self.file_suffixes.iter().any(|s| s.eq_ignore_ascii_case(suffix))
    }
}

pub struct LoadedPlugin {
    pub path: String,
    pub stem: String,
    handle: *mut c_void,
    destroy_fn: DestroyFn,
    instance: *mut c_void,
    pub support_info: DrmSupportInfo,
}

// Raw plugin handles are accessed only under DrmManager's Mutex.
unsafe impl Send for LoadedPlugin {}

impl LoadedPlugin {
    pub fn instance_ptr(&self) -> *mut c_void {
        self.instance
    }
}

impl Drop for LoadedPlugin {
    fn drop(&mut self) {
        if !self.instance.is_null() {
            unsafe { (self.destroy_fn)(self.instance) };
            self.instance = std::ptr::null_mut();
        }
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub struct PlugInManager {
    plugins: BTreeMap<String, LoadedPlugin>,
}

impl PlugInManager {
    pub fn new() -> Self {
        Self {
            plugins: BTreeMap::new(),
        }
    }

    pub fn load_plugins_default(&mut self) {
        self.load_plugins(DEFAULT_PLUGIN_DIR);
    }

    pub fn load_plugins(&mut self, dir_path: &str) {
        let dir = Path::new(dir_path);
        let Ok(entries) = fs::read_dir(dir) else {
            alog_i!("DRM plugin directory {} not found or empty", dir_path);
            return;
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("so") {
                continue;
            }
            if let Some(path_str) = path.to_str() {
                self.load_plugin(path_str);
            }
        }
    }

    pub fn load_plugin(&mut self, plugin_path: &str) -> bool {
        if self.plugins.contains_key(plugin_path) {
            return true;
        }
        let Ok(c_path) = CString::new(plugin_path) else {
            return false;
        };

        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_LAZY) };
        if handle.is_null() {
            let err = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            alog_w!("Failed to dlopen DRM plugin {}: {}", plugin_path, err);
            return false;
        }

        let create_sym = unsafe { dlsym(handle, PLUGIN_CREATE_SYM.as_ptr() as *const _) };
        let destroy_sym = unsafe { dlsym(handle, PLUGIN_DESTROY_SYM.as_ptr() as *const _) };
        if create_sym.is_null() || destroy_sym.is_null() {
            alog_w!(
                "DRM plugin {} missing create/destroy symbols; unloading",
                plugin_path
            );
            unsafe { dlclose(handle) };
            return false;
        }

        let create_fn: CreateFn = unsafe { core::mem::transmute(create_sym) };
        let destroy_fn: DestroyFn = unsafe { core::mem::transmute(destroy_sym) };
        let instance = unsafe { create_fn() };
        if instance.is_null() {
            alog_w!("DRM plugin {} create() returned null; unloading", plugin_path);
            unsafe { dlclose(handle) };
            return false;
        }

        let stem = Path::new(plugin_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(plugin_path)
            .to_string();

        let support_info = DrmSupportInfo {
            file_suffixes: Vec::new(),
            mime_types: Vec::new(),
            description: format!("DRM plugin {}", stem),
        };

        alog_i!("Loaded DRM plugin: {}", plugin_path);
        self.plugins.insert(
            plugin_path.to_string(),
            LoadedPlugin {
                path: plugin_path.to_string(),
                stem,
                handle,
                destroy_fn,
                instance,
                support_info,
            },
        );
        true
    }

    pub fn unload_plugins(&mut self) {
        self.plugins.clear();
    }

    pub fn plugin_ids(&self) -> Vec<String> {
        self.plugins.keys().cloned().collect()
    }

    pub fn get(&self, id: &str) -> Option<&LoadedPlugin> {
        self.plugins.get(id)
    }

    pub fn all_support_info(&self) -> Vec<DrmSupportInfo> {
        self.plugins
            .values()
            .map(|p| p.support_info.clone())
            .collect()
    }

    pub fn find_by_mime(&self, mime: &str) -> Option<String> {
        if mime.is_empty() {
            return None;
        }
        for (id, p) in &self.plugins {
            if p.support_info.is_supported_mime_type(mime) {
                return Some(id.clone());
            }
        }
        None
    }

    pub fn find_by_path(&self, path: &str) -> Option<String> {
        let ext = Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{}", e))
            .unwrap_or_default();
        if ext.is_empty() {
            return None;
        }
        for (id, p) in &self.plugins {
            if p.support_info.is_supported_file_suffix(&ext) {
                return Some(id.clone());
            }
        }
        None
    }
}
