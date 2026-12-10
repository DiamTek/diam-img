//! Volatile memory scrubbing primitives for anti-forensic pixel zeroization.

use core::sync::atomic::{Ordering, compiler_fence};

/// Overwrites every byte of `buf` with `0u8` using volatile writes followed by a
/// sequentially consistent compiler fence so dead-store elimination cannot elide the scrub.
pub fn volatile_zero(buf: &mut [u8]) {
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    for offset in 0..len {
        // SAFETY: `offset < len` and `ptr` is valid for `len` mutable bytes derived from `&mut [u8]`.
        unsafe {
            core::ptr::write_volatile(ptr.add(offset), 0u8);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Overwrites every `f32` element of `buf` with `0.0f32` using volatile writes and a fence.
pub fn volatile_zero_f32(buf: &mut [f32]) {
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    for offset in 0..len {
        // SAFETY: `offset < len` and `ptr` is valid for `len` mutable `f32` elements from `&mut [f32]`.
        unsafe {
            core::ptr::write_volatile(ptr.add(offset), 0.0f32);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// RAII guard that volatile-zeros a borrowed byte slice on drop.
pub struct ZeroizeGuard<'a> {
    buf: &'a mut [u8],
}

impl<'a> ZeroizeGuard<'a> {
    /// Wraps `buf` so its contents are volatile-scrubbed when the guard leaves scope.
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf }
    }

    /// Returns an immutable view of the guarded buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.buf
    }

    /// Returns a mutable view of the guarded buffer.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf
    }
}

impl Drop for ZeroizeGuard<'_> {
    fn drop(&mut self) {
        volatile_zero(self.buf);
    }
}