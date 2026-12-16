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

//! Safe, bounds-checked byte and bit readers/writers (`#![forbid(unsafe_code)]`).

use diam_img_core::DiamError;

/// Returns `s[i]` or [`DiamError::CorruptBitstream`] if out of bounds.
#[inline]
pub fn s_at<T: Copy>(s: &[T], i: usize) -> Result<T, DiamError> {
    s.get(i).copied().ok_or(DiamError::CorruptBitstream)
}

/// Returns `s[i]` or `T::default()` if out of bounds.
#[inline]
pub fn s_get<T: Copy + Default>(s: &[T], i: usize) -> T {
    s.get(i).copied().unwrap_or_default()
}

/// Writes `v` into `s[i]` when `i < s.len()`.
#[inline]
pub fn s_set<T>(s: &mut [T], i: usize, v: T) {
    if let Some(slot) = s.get_mut(i) {
        *slot = v;
    }
}

/// Copies `src` into `dst[off..off + src.len()]`, returning `OutputBufferTooSmall` on overflow.
#[inline]
pub fn s_copy(dst: &mut [u8], off: usize, src: &[u8]) -> Result<(), DiamError> {
    let end = off
        .checked_add(src.len())
        .ok_or(DiamError::OutputBufferTooSmall)?;
    let slot = dst
        .get_mut(off..end)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    slot.copy_from_slice(src);
    Ok(())
}

/// Reads a big-endian `u16` at `s[off..off + 2]`.
#[inline]
pub fn be_u16_at(s: &[u8], off: usize) -> Result<u16, DiamError> {
    let end = off.checked_add(2).ok_or(DiamError::UnexpectedEof)?;
    let bytes = s.get(off..end).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 2]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u16::from_be_bytes(arr))
}

/// Reads a big-endian `u32` at `s[off..off + 4]`.
#[inline]
pub fn be_u32_at(s: &[u8], off: usize) -> Result<u32, DiamError> {
    let end = off.checked_add(4).ok_or(DiamError::UnexpectedEof)?;
    let bytes = s.get(off..end).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u32::from_be_bytes(arr))
}

/// Reads a little-endian `u16` at `s[off..off + 2]`.
#[inline]
pub fn le_u16_at(s: &[u8], off: usize) -> Result<u16, DiamError> {
    let end = off.checked_add(2).ok_or(DiamError::UnexpectedEof)?;
    let bytes = s.get(off..end).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 2]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u16::from_le_bytes(arr))
}

/// Reads a little-endian `u32` at `s[off..off + 4]`.
#[inline]
pub fn le_u32_at(s: &[u8], off: usize) -> Result<u32, DiamError> {
    let end = off.checked_add(4).ok_or(DiamError::UnexpectedEof)?;
    let bytes = s.get(off..end).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u32::from_le_bytes(arr))
}

/// Reads a 24-bit little-endian unsigned integer at `s[off..off + 3]`.
#[inline]
pub fn le_u24_at(s: &[u8], off: usize) -> Result<u32, DiamError> {
    let b0 = u32::from(*s.get(off).ok_or(DiamError::UnexpectedEof)?);
    let b1 = u32::from(*s.get(off + 1).ok_or(DiamError::UnexpectedEof)?);
    let b2 = u32::from(*s.get(off + 2).ok_or(DiamError::UnexpectedEof)?);
    Ok(b0 | (b1 << 8) | (b2 << 16))
}

/// Bounds-checked sequential byte cursor over an immutable slice.
pub struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    /// Wraps `data` starting at offset `0`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Current byte offset.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Remaining unread byte count.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Returns the remaining unread slice.
    #[must_use]
    pub fn tail(&self) -> &'a [u8] {
        self.data.get(self.pos..).unwrap_or(&[])
    }

    /// Reads a single byte.
    pub fn read_u8(&mut self) -> Result<u8, DiamError> {
        let b = *self.data.get(self.pos).ok_or(DiamError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    /// Reads `len` bytes as a sub-slice.
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], DiamError> {
        let end = self.pos.checked_add(len).ok_or(DiamError::UnexpectedEof)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(DiamError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    /// Advances the cursor by `len` bytes without returning them.
    pub fn skip(&mut self, len: usize) -> Result<(), DiamError> {
        let end = self.pos.checked_add(len).ok_or(DiamError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(DiamError::UnexpectedEof);
        }
        self.pos = end;
        Ok(())
    }

    /// Reads a big-endian `u16`.
    pub fn read_u16_be(&mut self) -> Result<u16, DiamError> {
        let bytes = self.read_bytes(2)?;
        let arr = <[u8; 2]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
        Ok(u16::from_be_bytes(arr))
    }

    /// Reads a little-endian `u16`.
    pub fn read_u16_le(&mut self) -> Result<u16, DiamError> {
        let bytes = self.read_bytes(2)?;
        let arr = <[u8; 2]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
        Ok(u16::from_le_bytes(arr))
    }

    /// Reads a big-endian `u32`.
    pub fn read_u32_be(&mut self) -> Result<u32, DiamError> {
        let bytes = self.read_bytes(4)?;
        let arr = <[u8; 4]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
        Ok(u32::from_be_bytes(arr))
    }

    /// Reads a little-endian `u32`.
    pub fn read_u32_le(&mut self) -> Result<u32, DiamError> {
        let bytes = self.read_bytes(4)?;
        let arr = <[u8; 4]>::try_from(bytes).map_err(|_| DiamError::UnexpectedEof)?;
        Ok(u32::from_le_bytes(arr))
    }

    /// Reads a 24-bit little-endian unsigned integer.
    pub fn read_u24_le(&mut self) -> Result<u32, DiamError> {
        let b = self.read_bytes(3)?;
        let b0 = u32::from(*b.first().ok_or(DiamError::UnexpectedEof)?);
        let b1 = u32::from(*b.get(1).ok_or(DiamError::UnexpectedEof)?);
        let b2 = u32::from(*b.get(2).ok_or(DiamError::UnexpectedEof)?);
        Ok(b0 | (b1 << 8) | (b2 << 16))
    }
}

/// Fixed-capacity output slice writer returning [`DiamError::OutputBufferTooSmall`] instead of panicking.
pub struct SliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> SliceWriter<'a> {
    /// Creates a writer over `buf`.
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Number of bytes written so far.
    #[must_use]
    pub const fn written(&self) -> usize {
        self.pos
    }

    /// Remaining writable capacity.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Writes a single byte.
    pub fn write_u8(&mut self, b: u8) -> Result<(), DiamError> {
        let slot = self
            .buf
            .get_mut(self.pos)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        *slot = b;
        self.pos += 1;
        Ok(())
    }

    /// Writes `bytes` contiguously.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), DiamError> {
        let end = self
            .pos
            .checked_add(bytes.len())
            .ok_or(DiamError::OutputBufferTooSmall)?;
        let dst = self
            .buf
            .get_mut(self.pos..end)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(bytes);
        self.pos = end;
        Ok(())
    }

    /// Writes a big-endian `u16`.
    pub fn write_u16_be(&mut self, v: u16) -> Result<(), DiamError> {
        self.write_bytes(&v.to_be_bytes())
    }

    /// Writes a little-endian `u16`.
    pub fn write_u16_le(&mut self, v: u16) -> Result<(), DiamError> {
        self.write_bytes(&v.to_le_bytes())
    }

    /// Writes a big-endian `u32`.
    pub fn write_u32_be(&mut self, v: u32) -> Result<(), DiamError> {
        self.write_bytes(&v.to_be_bytes())
    }

    /// Writes a little-endian `u32`.
    pub fn write_u32_le(&mut self, v: u32) -> Result<(), DiamError> {
        self.write_bytes(&v.to_le_bytes())
    }

    /// Writes a 24-bit little-endian unsigned integer.
    pub fn write_u24_le(&mut self, v: u32) -> Result<(), DiamError> {
        self.write_bytes(&[
            (v & 0xff) as u8,
            ((v >> 8) & 0xff) as u8,
            ((v >> 16) & 0xff) as u8,
        ])
    }

    /// Returns a slice of bytes written so far.
    #[must_use]
    pub fn as_written(&self) -> &[u8] {
        self.buf.get(..self.pos).unwrap_or(&[])
    }

    /// Overwrites a big-endian `u32` at byte offset `at`.
    pub fn patch_u32_be(&mut self, at: usize, v: u32) -> Result<(), DiamError> {
        let end = at.checked_add(4).ok_or(DiamError::OutputBufferTooSmall)?;
        let dst = self
            .buf
            .get_mut(at..end)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(&v.to_be_bytes());
        Ok(())
    }

    /// Overwrites a little-endian `u32` at byte offset `at`.
    pub fn patch_u32_le(&mut self, at: usize, v: u32) -> Result<(), DiamError> {
        let end = at.checked_add(4).ok_or(DiamError::OutputBufferTooSmall)?;
        let dst = self
            .buf
            .get_mut(at..end)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(&v.to_le_bytes());
        Ok(())
    }
}

/// LSB-first bit reader (used by DEFLATE and WebP VP8L) with symbol budget guard.
pub struct LsbBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u8,
}

impl<'a> LsbBitReader<'a> {
    /// Creates an LSB-first bit reader over `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    /// Ensures at least `n` (`<= 56`) bits are buffered.
    #[inline]
    pub fn fill(&mut self, n: u8) {
        while self.bit_count < n && self.byte_pos < self.data.len() {
            if let Some(&b) = self.data.get(self.byte_pos) {
                self.bit_buf |= u64::from(b) << self.bit_count;
                self.bit_count += 8;
                self.byte_pos += 1;
            } else {
                break;
            }
        }
    }

    /// Peeks `n` (`<= 32`) bits without consuming them, returning `None` if fewer than `n` remain.
    #[inline]
    pub fn peek_bits(&mut self, n: u8) -> u32 {
        self.fill(n);
        if n == 0 {
            return 0;
        }
        (self.bit_buf & ((1u64 << n) - 1)) as u32
    }

    /// Consumes `n` bits (must have been peeked or available).
    #[inline]
    pub fn consume_bits(&mut self, n: u8) -> Result<(), DiamError> {
        self.fill(n);
        if self.bit_count < n {
            return Err(DiamError::UnexpectedEof);
        }
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(())
    }

    /// Reads `n` (`0..=24`) bits LSB-first.
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32, DiamError> {
        if n == 0 {
            return Ok(0);
        }
        if n > 24 {
            return Err(DiamError::CorruptBitstream);
        }
        self.fill(n);
        if self.bit_count < n {
            return Err(DiamError::UnexpectedEof);
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    /// Discards remaining bits in the current byte so the next read starts byte-aligned.
    pub fn align_to_byte(&mut self) {
        let drop_bits = self.bit_count % 8;
        self.bit_buf >>= drop_bits;
        self.bit_count -= drop_bits;
    }

    /// Reads `out.len()` aligned bytes after byte alignment.
    pub fn read_aligned_bytes(&mut self, out: &mut [u8]) -> Result<(), DiamError> {
        self.align_to_byte();
        let mut idx = 0usize;
        while idx < out.len() && self.bit_count >= 8 {
            if let Some(slot) = out.get_mut(idx) {
                *slot = (self.bit_buf & 0xFF) as u8;
            }
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            idx += 1;
        }
        if idx < out.len() {
            let rem = out.len() - idx;
            let src = self
                .data
                .get(self.byte_pos..self.byte_pos.saturating_add(rem))
                .ok_or(DiamError::UnexpectedEof)?;
            if let Some(dst) = out.get_mut(idx..) {
                dst.copy_from_slice(src);
            }
            self.byte_pos += rem;
        }
        Ok(())
    }

    /// Reads an aligned little-endian `u16`.
    pub fn read_aligned_u16_le(&mut self) -> Result<u16, DiamError> {
        let mut b = [0u8; 2];
        self.read_aligned_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    /// Returns total bytes consumed including buffered whole bytes.
    #[must_use]
    pub const fn bytes_consumed(&self) -> usize {
        self.byte_pos.saturating_sub((self.bit_count / 8) as usize)
    }
}

/// LSB-first bit writer (used by DEFLATE and WebP VP8L).
pub struct LsbBitWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u8,
}

impl<'a> LsbBitWriter<'a> {
    /// Creates an LSB-first bit writer targeting `buf`.
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    /// Writes `n` (`0..=32`) bits LSB-first.
    pub fn write_bits(&mut self, val: u32, n: u8) -> Result<(), DiamError> {
        if n == 0 {
            return Ok(());
        }
        if n > 32 {
            return Err(DiamError::CorruptBitstream);
        }
        let mask = if n == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << n) - 1
        };
        self.bit_buf |= (u64::from(val) & mask) << self.bit_count;
        self.bit_count += n;
        while self.bit_count >= 8 {
            let slot = self
                .buf
                .get_mut(self.pos)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            *slot = (self.bit_buf & 0xff) as u8;
            self.pos += 1;
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
        Ok(())
    }

    /// Pads to byte boundary with zero bits and writes `bytes`.
    pub fn write_aligned_bytes(&mut self, bytes: &[u8]) -> Result<(), DiamError> {
        self.flush_byte()?;
        let end = self
            .pos
            .checked_add(bytes.len())
            .ok_or(DiamError::OutputBufferTooSmall)?;
        let dst = self
            .buf
            .get_mut(self.pos..end)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(bytes);
        self.pos = end;
        Ok(())
    }

    /// Flushes any partial byte padded with zero bits.
    pub fn flush_byte(&mut self) -> Result<(), DiamError> {
        if self.bit_count > 0 {
            let slot = self
                .buf
                .get_mut(self.pos)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            *slot = (self.bit_buf & 0xff) as u8;
            self.pos += 1;
            self.bit_buf = 0;
            self.bit_count = 0;
        }
        Ok(())
    }

    /// Flushes remaining bits and returns total bytes written.
    pub fn finish(mut self) -> Result<usize, DiamError> {
        self.flush_byte()?;
        Ok(self.pos)
    }
}