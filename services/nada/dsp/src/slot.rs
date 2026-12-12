//! One stage position in the chain, wait-free triple buffer, and clickless bypass fader.
//!
//! The control thread publishes structural stage changes through an atomic pointer and
//! in-place parameter snapshots through a wait-free `TripleBuf<T>`. The audio thread
//! never allocates, frees, or locks a mutex.

use crate::simd::{crossfade_frames, crossfade_ramp};
use crate::{Frame, Stage, StageParam};
use std::cell::UnsafeCell;
use std::ptr::null_mut;
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

/// Wait-free single-producer / single-consumer triple buffer for `Copy` snapshots.
/// Zero heap allocations and zero locks on both producer (control) and consumer (RT audio) threads.
pub struct TripleBuf<T: Copy> {
    slots: [UnsafeCell<T>; 3],
    write_idx: AtomicU8,
    mid: AtomicU8,
    read_idx: AtomicU8,
}

// SAFETY: `write_idx` is exclusively owned by the single producer, `read_idx` by the single
// consumer, and `mid` transfers ownership of the middle slot atomically with AcqRel ordering.
unsafe impl<T: Copy + Send> Send for TripleBuf<T> {}
unsafe impl<T: Copy + Send> Sync for TripleBuf<T> {}

impl<T: Copy + Default> Default for TripleBuf<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Copy> TripleBuf<T> {
    pub fn new(init: T) -> Self {
        TripleBuf {
            slots: [UnsafeCell::new(init), UnsafeCell::new(init), UnsafeCell::new(init)],
            write_idx: AtomicU8::new(0),
            mid: AtomicU8::new(1),
            read_idx: AtomicU8::new(2),
        }
    }

    /// Producer (control thread): writes a new snapshot and publishes it wait-free.
    #[inline]
    pub fn write(&self, val: T) {
        let wi = self.write_idx.load(Relaxed) as usize;
        // SAFETY: `wi` is exclusively owned by the producer until swapped into `mid`.
        unsafe {
            *self.slots[wi].get() = val;
        }
        let prev = self.mid.swap((1 << 2) | (wi as u8), AcqRel);
        self.write_idx.store(prev & 3, Relaxed);
    }

    /// Consumer (RT audio thread): returns `Some(val)` if a newer snapshot was published.
    #[inline]
    pub fn read(&self) -> Option<T> {
        let cur = self.mid.load(Acquire);
        if (cur & 4) == 0 {
            return None;
        }
        let ri = self.read_idx.load(Relaxed);
        let prev = self.mid.swap(ri, AcqRel);
        let new_ri = (prev & 3) as usize;
        self.read_idx.store(new_ri as u8, Relaxed);
        // SAFETY: `new_ri` is now exclusively owned by the consumer after Acquire swap.
        Some(unsafe { *self.slots[new_ri].get() })
    }
}

/// Clickless `7.5 ms` smooth crossfader for slot bypass and `eq.bypass_ext`.
#[derive(Clone, Copy, Debug)]
pub struct BypassFader {
    mix: f64,
    target: f64,
    step_mag: f64,
}

impl Default for BypassFader {
    fn default() -> Self {
        BypassFader { mix: 1.0, target: 1.0, step_mag: 1.0 / 360.0 }
    }
}

impl BypassFader {
    pub fn set_rate(&mut self, rate: u32) {
        let frames = (rate.max(1) as f64 * 0.0075).round().max(1.0);
        self.step_mag = 1.0 / frames;
    }

    pub fn set_bypass(&mut self, bypassed: bool) {
        self.target = if bypassed { 0.0 } else { 1.0 };
    }

    #[inline]
    pub fn is_bypassed(&self) -> bool {
        self.mix <= 0.0 && self.target <= 0.0
    }

    #[inline]
    pub fn is_active_full(&self) -> bool {
        self.mix >= 1.0 && self.target >= 1.0
    }

    #[inline]
    pub fn apply(&mut self, wet: &mut [Frame], dry: &[Frame]) {
        if self.is_active_full() {
            return;
        }
        if self.is_bypassed() {
            wet.copy_from_slice(&dry[..wet.len()]);
            return;
        }
        let step = if self.target > self.mix { self.step_mag } else { -self.step_mag };
        self.mix = crossfade_ramp(wet, dry, self.mix, step, self.target);
    }
}

/// A stage built for one sample rate; `stage: None` switches the position off.
pub struct StageBox {
    pub rate: u32,
    pub stage: Option<Box<dyn Stage>>,
}

#[derive(Default)]
pub struct SlotShared {
    pending: AtomicPtr<StageBox>,
    retired: AtomicPtr<StageBox>,
    param_dirty: AtomicBool,
}

impl SlotShared {
    /// Control thread only (one at a time).
    pub fn publish(&self, b: StageBox) {
        self.drain();
        let old = self.pending.swap(Box::into_raw(Box::new(b)), AcqRel);
        free(old);
        self.drain();
    }

    pub fn mark_param_dirty(&self) {
        self.param_dirty.store(true, Release);
    }

    pub fn clear_param_dirty(&self) {
        self.param_dirty.store(false, Release);
    }

    pub fn drain(&self) {
        free(self.retired.swap(null_mut(), AcqRel));
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.load(Acquire).is_null() || self.param_dirty.load(Acquire)
    }
}

impl Drop for SlotShared {
    fn drop(&mut self) {
        free(*self.pending.get_mut());
        free(*self.retired.get_mut());
    }
}

fn free(p: *mut StageBox) {
    if !p.is_null() {
        // SAFETY: every non-null pointer in a slot came from Box::into_raw and has one owner.
        drop(unsafe { Box::from_raw(p) });
    }
}

/// Audio-thread side.
pub struct SlotRt {
    cur: *mut StageBox,
    prev: *mut StageBox,
    fade: u32,
    fade_len: u32,
}

// SAFETY: the boxes are owned by this slot and only touched by the thread that owns it.
unsafe impl Send for SlotRt {}

impl Default for SlotRt {
    fn default() -> Self {
        SlotRt { cur: null_mut(), prev: null_mut(), fade: 0, fade_len: 1 }
    }
}

fn stage<'a>(p: *mut StageBox, rate: u32) -> Option<&'a mut Box<dyn Stage>> {
    // SAFETY: non-null slot pointers are live boxes owned by the calling thread.
    let b = unsafe { p.as_mut() }?;
    if b.rate != rate {
        return None;
    }
    b.stage.as_mut()
}

impl SlotRt {
    /// Takes a published stage when no fade is running and the hand-back pointer is free.
    #[inline]
    pub fn poll(&mut self, sh: &SlotShared, fade_len: u32) {
        if self.fade != 0 || sh.pending.load(Acquire).is_null() || !sh.retired.load(Acquire).is_null() {
            return;
        }
        let p = sh.pending.swap(null_mut(), AcqRel);
        if p.is_null() {
            return;
        }
        self.prev = self.cur;
        self.cur = p;
        self.fade_len = fade_len.max(1);
        self.fade = self.fade_len;
    }

    /// Updates the currently active stage in place without dropping filter history.
    #[inline]
    pub fn update_params(&mut self, rate: u32, p: &StageParam<'_>) -> bool {
        if let Some(s) = stage(self.cur, rate) {
            s.update_params(p)
        } else {
            false
        }
    }

    #[inline]
    pub fn live(&self, rate: u32) -> bool {
        self.fade != 0 || stage(self.cur, rate).is_some()
    }

    #[inline]
    pub fn run(&mut self, sh: &SlotShared, rate: u32, x: &mut [Frame], scratch: &mut [Frame]) {
        if self.fade == 0 {
            if let Some(s) = stage(self.cur, rate) {
                s.process(x);
            }
            return;
        }
        let old = &mut scratch[..x.len()];
        old.copy_from_slice(x);
        if let Some(s) = stage(self.prev, rate) {
            s.process(old);
        }
        if let Some(s) = stage(self.cur, rate) {
            s.process(x);
        }
        crossfade_frames(x, old, self.fade, self.fade_len);
        self.fade = self.fade.saturating_sub(x.len() as u32);
        if self.fade == 0 && !self.prev.is_null() {
            sh.retired.store(self.prev, Release);
            self.prev = null_mut();
        }
    }

    /// Smoothly fades the active stage out to dry over `fade_len` frames (e.g. 5 ms overload shed),
    /// then hands the old stage back to the control thread via `retired`.
    pub fn fade_out(&mut self, sh: &SlotShared, fade_len: u32) -> bool {
        if self.fade != 0 || self.cur.is_null() || !sh.retired.load(Acquire).is_null() {
            return false;
        }
        self.prev = self.cur;
        self.cur = null_mut();
        self.fade_len = fade_len.max(1);
        self.fade = self.fade_len;
        true
    }

    /// Drops the stage at once (overload). Returns false when the hand-back pointer is busy.
    pub fn kill(&mut self, sh: &SlotShared) -> bool {
        if self.fade != 0 || self.cur.is_null() || !sh.retired.load(Acquire).is_null() {
            return false;
        }
        sh.retired.store(self.cur, Release);
        self.cur = null_mut();
        true
    }

    pub fn reset(&mut self, rate: u32) {
        for p in [self.cur, self.prev] {
            if let Some(s) = stage(p, rate) {
                s.reset();
            }
        }
    }
}

impl Drop for SlotRt {
    fn drop(&mut self) {
        free(self.cur);
        free(self.prev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triple_buf_wait_free_round_trip() {
        let tb = TripleBuf::new(0u64);
        assert_eq!(tb.read(), None);
        tb.write(1);
        tb.write(2);
        tb.write(3);
        assert_eq!(tb.read(), Some(3));
        assert_eq!(tb.read(), None);
        tb.write(42);
        assert_eq!(tb.read(), Some(42));
    }

    #[test]
    fn bypass_fader_ramps_smoothly() {
        let mut f = BypassFader::default();
        f.set_rate(48000);
        f.set_bypass(true);
        let dry = vec![[1.0, 1.0]; 180];
        let mut wet = vec![[0.0, 0.0]; 180];
        f.apply(&mut wet, &dry);
        // Halfway through 7.5 ms (360 frames): smooth ramp, no jump.
        assert!(wet[0][0] < 0.02 && wet[179][0] > 0.45 && wet[179][0] < 0.55);
        let mut wet2 = vec![[0.0, 0.0]; 240];
        let dry2 = vec![[1.0, 1.0]; 240];
        f.apply(&mut wet2, &dry2);
        assert!(f.is_bypassed());
        assert_eq!(wet2[239], [1.0, 1.0]);
    }
}
