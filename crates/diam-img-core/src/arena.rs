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

//! Fixed-capacity, bump-allocated working arena with automatic volatile scrubbing.

use crate::error::DiamError;
use crate::zeroize::volatile_zero;

/// Default fixed arena size (4 MiB).
pub const DEFAULT_ARENA_BYTES: usize = 4 * 1024 * 1024;

const ARENA_ALIGN: usize = 64;

/// Saved bump offset for LIFO scoped allocations inside an [`Arena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaCheckpoint {
    offset: usize,
}

/// Fixed-RAM bump allocator operating over a caller-provided backing slice.
///
/// Enforces deterministic memory ceilings in `#![no_std]` environments and volatile-zeros
/// allocated memory when scopes unwind, checkpoints are restored, or the arena drops.
pub struct Arena<'a> {
    buf: &'a mut [u8],
    offset: usize,
    peak: usize,
    base_offset: usize,
    scrub_full_on_drop: bool,
}

impl<'a> Arena<'a> {
    /// Creates a new top-level arena backed by `buf`.
    ///
    /// The entire backing buffer is volatile-scrubbed when the arena is dropped.
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            offset: 0,
            peak: 0,
            base_offset: 0,
            scrub_full_on_drop: true,
        }
    }

    /// Total capacity of this arena view in bytes.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Currently allocated bytes relative to this arena view.
    #[must_use]
    pub const fn used(&self) -> usize {
        self.offset
    }

    /// High-water mark of bytes used across this arena (including nested scopes).
    #[must_use]
    pub const fn peak(&self) -> usize {
        self.base_offset.saturating_add(self.peak)
    }

    /// Remaining unallocated bytes before hitting the arena ceiling.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.offset)
    }

    /// Records the current bump offset so temporary allocations can be reclaimed via [`Self::restore`].
    #[must_use]
    pub const fn checkpoint(&self) -> ArenaCheckpoint {
        ArenaCheckpoint {
            offset: self.offset,
        }
    }

    /// Rewinds the bump pointer to `checkpoint` and volatile-zeros the released region.
    pub fn restore(&mut self, checkpoint: ArenaCheckpoint) {
        if checkpoint.offset < self.offset {
            if let Some(tail) = self.buf.get_mut(checkpoint.offset..self.offset) {
                volatile_zero(tail);
            }
            self.offset = checkpoint.offset;
        }
    }

    /// Computes aligned `[start, end)` bounds for a `len`-byte allocation without modifying state.
    fn plan_alloc(&self, len: usize, align: usize) -> Result<(usize, usize), DiamError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(DiamError::InvalidHeader);
        }

        let base_addr = self.buf.as_ptr() as usize;
        let cur_addr = base_addr
            .checked_add(self.offset)
            .ok_or(DiamError::ArenaExhausted)?;
        let mask = align - 1;
        let aligned_addr = cur_addr
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or(DiamError::ArenaExhausted)?;
        let aligned_start = aligned_addr
            .checked_sub(base_addr)
            .ok_or(DiamError::ArenaExhausted)?;
        let end = aligned_start
            .checked_add(len)
            .ok_or(DiamError::ArenaExhausted)?;

        if end > self.buf.len() {
            return Err(DiamError::ArenaExhausted);
        }
        Ok((aligned_start, end))
    }

    /// Allocates `len` zero-initialized bytes aligned to 64 bytes.
    pub fn alloc_bytes(&mut self, len: usize) -> Result<&mut [u8], DiamError> {
        self.alloc_aligned(len, ARENA_ALIGN)
    }

    /// Allocates `len` zero-initialized bytes aligned to `align` (must be a power of two).
    pub fn alloc_aligned(&mut self, len: usize, align: usize) -> Result<&mut [u8], DiamError> {
        let (aligned_start, end) = self.plan_alloc(len, align)?;
        self.offset = end;
        if end > self.peak {
            self.peak = end;
        }
        let slice = self
            .buf
            .get_mut(aligned_start..end)
            .ok_or(DiamError::ArenaExhausted)?;
        slice.fill(0);
        Ok(slice)
    }

    /// Borrows `len` zero-initialized bytes alongside a nested sub-arena over the remaining
    /// capacity, volatile-scrubbing both when `f` returns.
    pub fn with_alloc<R>(
        &mut self,
        len: usize,
        f: impl FnOnce(&mut [u8], &mut Arena<'_>) -> Result<R, DiamError>,
    ) -> Result<R, DiamError> {
        self.with_alloc_aligned(len, ARENA_ALIGN, f)
    }

    /// Borrows `len` zero-initialized `align`-aligned bytes alongside a nested sub-arena.
    pub fn with_alloc_aligned<R>(
        &mut self,
        len: usize,
        align: usize,
        f: impl FnOnce(&mut [u8], &mut Arena<'_>) -> Result<R, DiamError>,
    ) -> Result<R, DiamError> {
        let (aligned_start, end) = self.plan_alloc(len, align)?;
        if end > self.peak {
            self.peak = end;
        }
        let tail = self
            .buf
            .get_mut(aligned_start..)
            .ok_or(DiamError::ArenaExhausted)?;
        let (allocated, rest) = tail
            .split_at_mut_checked(len)
            .ok_or(DiamError::ArenaExhausted)?;
        allocated.fill(0);

        let child_base = self.base_offset.saturating_add(end);
        let mut sub = Arena {
            buf: rest,
            offset: 0,
            peak: 0,
            base_offset: child_base,
            scrub_full_on_drop: false,
        };
        let result = f(allocated, &mut sub);
        let total_peak = end.saturating_add(sub.peak);
        if total_peak > self.peak {
            self.peak = total_peak;
        }
        drop(sub);
        volatile_zero(allocated);
        result
    }

    /// Resets the bump pointer to zero and volatile-zeros the active region.
    pub fn scrub(&mut self) {
        let used = self.offset.min(self.buf.len());
        if let Some(active) = self.buf.get_mut(..used) {
            volatile_zero(active);
        }
        self.offset = 0;
    }

    /// Volatile-zeros the entire backing buffer and resets the bump pointer and peak.
    pub fn scrub_all(&mut self) {
        volatile_zero(self.buf);
        self.offset = 0;
        self.peak = 0;
    }
}

impl Drop for Arena<'_> {
    fn drop(&mut self) {
        if self.scrub_full_on_drop {
            volatile_zero(self.buf);
        } else {
            let touched = self.peak.min(self.buf.len());
            if let Some(region) = self.buf.get_mut(..touched) {
                volatile_zero(region);
            }
        }
    }
}

/// Heap-backed fixed-capacity arena container available when the `std` feature is enabled.
///
/// Allocates once upon construction (`OwnedArena::new`) and performs zero heap allocations
/// during image processing. Volatile-zeros the entire allocation on drop.
#[cfg(feature = "std")]
pub struct OwnedArena {
    buf: std::boxed::Box<[u8]>,
}

#[cfg(feature = "std")]
impl OwnedArena {
    /// Allocates a new fixed-capacity arena of `bytes` bytes (minimum 64 bytes).
    #[must_use]
    pub fn new(bytes: usize) -> Self {
        let cap = bytes.max(ARENA_ALIGN);
        Self {
            buf: std::vec![0u8; cap].into_boxed_slice(),
        }
    }

    /// Fallible variant of [`OwnedArena::new`] that returns `None` instead of aborting
    /// when the allocation cannot be satisfied.
    #[must_use]
    pub fn try_new(bytes: usize) -> Option<Self> {
        let cap = bytes.max(ARENA_ALIGN);
        let mut v: std::vec::Vec<u8> = std::vec::Vec::new();
        v.try_reserve_exact(cap).ok()?;
        v.resize(cap, 0);
        Some(Self {
            buf: v.into_boxed_slice(),
        })
    }

    /// Allocates an arena with [`DEFAULT_ARENA_BYTES`] (4 MiB) capacity.
    #[must_use]
    pub fn default_4mib() -> Self {
        Self::new(DEFAULT_ARENA_BYTES)
    }

    /// Returns the total capacity of the backing buffer in bytes.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Borrows the backing storage as a fresh [`Arena`] for a single sanitization operation.
    pub fn as_arena(&mut self) -> Arena<'_> {
        Arena::new(&mut self.buf)
    }

    /// Volatile-zeros the entire backing buffer immediately.
    pub fn scrub_all(&mut self) {
        volatile_zero(&mut self.buf);
    }
}

#[cfg(feature = "std")]
impl Drop for OwnedArena {
    fn drop(&mut self) {
        volatile_zero(&mut self.buf);
    }
}
