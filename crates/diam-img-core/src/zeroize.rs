// diam-img
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

//! Volatile memory scrubbing primitives for anti-forensic pixel zeroization.

use core::sync::atomic::{Ordering, compiler_fence};

/// Overwrites every byte of `buf` with `0u8` using volatile writes followed by a
/// sequentially consistent compiler fence so dead-store elimination cannot elide the scrub.
pub fn volatile_zero(buf: &mut [u8]) {
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    for offset in 0..len {
        // SAFETY: `offset < len` and `ptr` is valid for `len` mutable bytes derived from `&mut [u8]`.
        #[allow(unsafe_code)]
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
        #[allow(unsafe_code)]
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