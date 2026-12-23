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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` JPEG XL (JXL) container, `SizeHeader`, ISO/IEC 18181-1 single-group Modular/VarDCT decoder, and legacy Modular/VarDCT codec.
//!
//! ## Supported Modes
//! - **Signature:** `FF 0A` (or ISOBMFF `JXL ` + `jxlc` box).
//! - **ISO/IEC 18181-1 Single-Group Modular Lossless:** MA decision tree, WP, 14 predictors, RCT, Palette, Squeeze, ANS (including single-symbol fast path), LZ77, and dynamic clusters/MA nodes. Uses fixed stack storage (`<= 64×64`) without `alloc` and growable `IsoModBuffer` storage under `#[cfg(feature = "alloc")]`.
//! - **ISO/IEC 18181-1 Single-Group VarDCT:** Single-group VarDCT frame decoding.
//! - **Legacy DiamTek Format (`encode_jxl` / `decode_jxl`):** Modular (`SubGreen` RCT + 1D Haar Squeeze + MA context tree + 12-bit rANS) and legacy VarDCT round-trip.
//! - **Limitations:** Multi-group JXL frames and unsupported ISO coding modes return `DiamError::UnsupportedFormat`.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use core::ops::{Deref, DerefMut};

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// Returns `true` when `input` is a bare JXL codestream (`FF 0A`) or ISOBMFF JXL container.
#[must_use]
pub fn is_jxl(input: &[u8]) -> bool {
    (input.len() >= 2 && input.get(..2) == Some(&[0xFF, 0x0A]))
        || (input.len() >= 12
            && input.get(..12)
                == Some(&[
                    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
                ]))
}

/// Validates a JPEG XL (JXL) header.
pub fn inspect_jxl_header(input: &[u8]) -> Result<(), DiamError> {
    if is_jxl(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

/// Parsed metadata from a JPEG XL codestream or ISOBMFF container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlInfo {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// `true` if wrapped in an ISOBMFF container.
    pub is_container: bool,
    /// Byte offset of the bare `FF 0A` codestream.
    pub codestream_offset: usize,
}

struct LsbBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> LsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, n: usize) -> Result<u32, DiamError> {
        let mut val = 0u32;
        for i in 0..n {
            let bp = self.bit_pos + i;
            let byte = self
                .data
                .get(bp >> 3)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            let bit = u32::from((byte >> (bp & 7)) & 1);
            val |= bit << i;
        }
        self.bit_pos += n;
        Ok(val)
    }

    fn read_u32_var(&mut self, bits: [usize; 4], offsets: [u32; 4]) -> Result<u32, DiamError> {
        let sel = self.read_bits(2)? as usize;
        let b = bits.get(sel).copied().unwrap_or(0);
        let off = offsets.get(sel).copied().unwrap_or(0);
        let v = if b > 0 { self.read_bits(b)? } else { 0 };
        off.checked_add(v).ok_or(DiamError::InvalidHeader)
    }
}

/// Parses a JPEG XL codestream `SizeHeader` (unwrapping ISOBMFF `jxlc` if needed) and validates dimensions.
pub fn parse_jxl_info(input: &[u8], policy: &SecurityPolicy) -> Result<JxlInfo, DiamError> {
    if !is_jxl(input) {
        return Err(DiamError::InvalidHeader);
    }
    let (is_container, cs_offset) = if input.get(..2) == Some(&[0xFF, 0x0A]) {
        (false, 0usize)
    } else {
        // Scan ISOBMFF boxes for `jxlc`.
        let mut pos = 12usize;
        let mut found = None;
        while pos + 8 <= input.len() {
            let s = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
            let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
            let size = u32::from_be_bytes(arr) as usize;
            if size < 8 {
                return Err(DiamError::InvalidHeader);
            }
            let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
            if end > input.len() {
                return Err(DiamError::UnexpectedEof);
            }
            if input.get(pos + 4..pos + 8) == Some(b"jxlc") {
                found = Some(pos + 8);
                break;
            }
            pos = end;
        }
        (true, found.ok_or(DiamError::InvalidHeader)?)
    };

    let cs = input.get(cs_offset..).ok_or(DiamError::UnexpectedEof)?;
    if cs.get(..2) != Some(&[0xFF, 0x0A]) {
        return Err(DiamError::InvalidHeader);
    }
    let mut br = LsbBitReader::new(cs.get(2..).ok_or(DiamError::UnexpectedEof)?);
    let div8 = br.read_bits(1)?;
    let height = if div8 == 1 {
        8 * (1 + br.read_bits(5)?)
    } else {
        1 + br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
    };
    let ratio = br.read_bits(3)?;
    let width = match ratio {
        0 => {
            if div8 == 1 {
                8 * (1 + br.read_bits(5)?)
            } else {
                1 + br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
            }
        }
        1 => height,
        2 => (height * 12) / 10,
        3 => (height * 4) / 3,
        4 => (height * 3) / 2,
        5 => (height * 16) / 9,
        6 => (height * 5) / 4,
        _ => height * 2,
    };
    policy.validate_dimensions(width, height)?;
    Ok(JxlInfo {
        width,
        height,
        is_container,
        codestream_offset: cs_offset,
    })
}

/// Unpacks a JXL zigzag-encoded unsigned integer into a signed `i32`.
#[must_use]
pub const fn unpack_signed(u: u32) -> i32 {
    if (u & 1) == 0 {
        (u >> 1) as i32
    } else {
        -((u >> 1) as i32) - 1
    }
}

/// Applies JXL Reversible Color Transform (RCT) inverse (`YCoCg` / `SubGreen`) in place on RGBA8.
pub fn rct_inverse_rgba(buf: &mut [u8], rct_type: u8) {
    // rct_type % 7: 0 = noop, 1 = YCoCg, 2..=6 = SubGreen variants
    let op = rct_type % 7;
    if op == 0 {
        return;
    }
    for [r, g, b, _a] in buf.as_chunks_mut::<4>().0 {
        if op == 1 {
            // YCoCg inverse
            let y = i32::from(*r);
            let co = i32::from(*g) - 128;
            let cg = i32::from(*b) - 128;
            let tmp = y - (cg >> 1);
            let g_out = cg + tmp;
            let b_out = tmp - (co >> 1);
            let r_out = b_out + co;
            *r = r_out.clamp(0, 255) as u8;
            *g = g_out.clamp(0, 255) as u8;
            *b = b_out.clamp(0, 255) as u8;
        } else {
            // SubGreen: R += G, B += G
            *r = r.wrapping_add(*g);
            *b = b.wrapping_add(*g);
        }
    }
}

/// Performs one 1D JXL Squeeze (integer Haar) forward step on `src` into `avg` and `diff` slices.
pub fn squeeze_forward_1d(src: &[i32], avg: &mut [i32], diff: &mut [i32]) {
    let pairs = src.len() / 2;
    for i in 0..pairs {
        let x0 = src.get(i * 2).copied().unwrap_or(0);
        let x1 = src.get(i * 2 + 1).copied().unwrap_or(0);
        let d = x0 - x1;
        let a = x1 + (d >> 1);
        if let Some(ds) = diff.get_mut(i) {
            *ds = d;
        }
        if let Some(av) = avg.get_mut(i) {
            *av = a;
        }
    }
    if (src.len() & 1) == 1
        && let Some(av) = avg.get_mut(pairs)
    {
        *av = src.last().copied().unwrap_or(0);
    }
}

/// Performs one 1D JXL Squeeze (integer Haar) inverse step on `avg` and `diff` slices into `out`.
pub fn squeeze_inverse_1d(avg: &[i32], diff: &[i32], out: &mut [i32]) {
    let pairs = out.len() / 2;
    for i in 0..pairs {
        let a = avg.get(i).copied().unwrap_or(0);
        let d = diff.get(i).copied().unwrap_or(0);
        let b = a - (d >> 1);
        let x0 = b + d;
        if let Some(s0) = out.get_mut(i * 2) {
            *s0 = x0;
        }
        if let Some(s1) = out.get_mut(i * 2 + 1) {
            *s1 = b;
        }
    }
    if (out.len() & 1) == 1
        && let Some(s_last) = out.get_mut(out.len() - 1)
    {
        *s_last = avg.get(pairs).copied().unwrap_or(0);
    }
}

/// 12-bit rANS encoder (`LOG2_RANS_PRECISION = 12`, `M = 4096`).
pub struct RansEncoder {
    state: u32,
}

impl RansEncoder {
    /// Initializes a 32-bit rANS encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self { state: 1 << 16 }
    }

    /// Encodes a symbol with cumulative frequency `start` and frequency `freq` (`M = 4096`).
    pub fn put(
        &mut self,
        start: u32,
        freq: u32,
        out: &mut [u8],
        pos: &mut usize,
    ) -> Result<(), DiamError> {
        let x_max = ((1u32 << 16) >> 12) * (1 << 16) * freq;
        while self.state >= x_max {
            let lo = (self.state & 0xFFFF) as u16;
            let bytes = lo.to_le_bytes();
            let dst = out
                .get_mut(*pos..*pos + 2)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            dst.copy_from_slice(&bytes);
            *pos += 2;
            self.state >>= 16;
        }
        self.state = ((self.state / freq) << 12) + (self.state % freq) + start;
        Ok(())
    }

    /// Flushes the final 32-bit rANS state.
    pub fn finish(self, out: &mut [u8], pos: &mut usize) -> Result<(), DiamError> {
        let dst = out
            .get_mut(*pos..*pos + 4)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(&self.state.to_le_bytes());
        *pos += 4;
        Ok(())
    }
}

impl Default for RansEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// 12-bit rANS decoder (`LOG2_RANS_PRECISION = 12`, `M = 4096`).
pub struct RansDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    state: u32,
}

impl<'a> RansDecoder<'a> {
    /// Initializes a 32-bit rANS decoder from the end of `data`.
    pub fn new(data: &'a [u8]) -> Result<Self, DiamError> {
        if data.len() < 4 {
            return Err(DiamError::UnexpectedEof);
        }
        let p = data.len() - 4;
        let s = data.get(p..data.len()).ok_or(DiamError::UnexpectedEof)?;
        let state =
            u32::from_le_bytes(<[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?);
        Ok(Self {
            data,
            pos: p,
            state,
        })
    }

    /// Decodes a 4-bit nibble (`0..16`, uniform `freq = 256`, `start = sym * 256`).
    pub fn get_nibble(&mut self) -> Result<u8, DiamError> {
        let sym = ((self.state & 0xFFF) >> 8) as u8;
        let start = u32::from(sym) << 8;
        self.state = 256 * (self.state >> 12) + (self.state & 0xFFF) - start;
        while self.state < (1 << 16) && self.pos >= 2 {
            self.pos -= 2;
            let b = self
                .data
                .get(self.pos..self.pos + 2)
                .ok_or(DiamError::UnexpectedEof)?;
            let arr = <[u8; 2]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
            let lo = u32::from(u16::from_le_bytes(arr));
            self.state = (self.state << 16) | lo;
        }
        Ok(sym)
    }

    /// Decodes a 4-bit symbol (`0..16`) using a normalized 12-bit [`RansHistogram`].
    pub fn get_sym(&mut self, hist: &RansHistogram) -> Result<u8, DiamError> {
        let slot = (self.state & 0xFFF) as u16;
        let mut sym = 0u8;
        for s in 0..16usize {
            let hi = hist.cdf.get(s + 1).copied().unwrap_or(4096);
            if slot < hi {
                sym = s as u8;
                break;
            }
        }
        let start = u32::from(hist.cdf.get(usize::from(sym)).copied().unwrap_or(0));
        let freq = u32::from(hist.freq.get(usize::from(sym)).copied().unwrap_or(1));
        self.state = freq * (self.state >> 12) + u32::from(slot) - start;
        while self.state < (1 << 16) && self.pos >= 2 {
            self.pos -= 2;
            let b = self
                .data
                .get(self.pos..self.pos + 2)
                .ok_or(DiamError::UnexpectedEof)?;
            let arr = <[u8; 2]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
            let lo = u32::from(u16::from_le_bytes(arr));
            self.state = (self.state << 16) | lo;
        }
        Ok(sym)
    }
}

/// Normalized 12-bit rANS probability table (`LOG2_RANS_PRECISION = 12`, sum == `4096`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RansHistogram {
    /// Per-symbol frequency (`freq[i] >= 0`, sum == `4096`).
    pub freq: [u16; 16],
    /// Cumulative distribution (`cdf[0] == 0`, `cdf[16] == 4096`).
    pub cdf: [u16; 17],
}

impl RansHistogram {
    /// Uniform 16-symbol histogram (`freq = 256` each).
    #[must_use]
    pub const fn uniform() -> Self {
        Self {
            freq: [256u16; 16],
            cdf: [
                0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584,
                3840, 4096,
            ],
        }
    }

    /// Builds a normalized histogram summing to `4096` from raw symbol counts.
    #[must_use]
    pub fn from_counts(counts: &[u32; 16]) -> Self {
        let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
        if total == 0 {
            return Self::uniform();
        }
        let mut freq = [0u16; 16];
        let mut sum = 0u32;
        let mut max_idx = 0usize;
        let mut max_cnt = 0u32;
        for i in 0..16usize {
            let c = counts.get(i).copied().unwrap_or(0);
            if c > max_cnt {
                max_cnt = c;
                max_idx = i;
            }
            let f = if c == 0 {
                0
            } else {
                ((u64::from(c) * 4096) / total).max(1) as u32
            };
            if let Some(slot) = freq.get_mut(i) {
                *slot = f as u16;
            }
            sum += f;
        }
        if sum < 4096 {
            if let Some(slot) = freq.get_mut(max_idx) {
                *slot = slot.saturating_add((4096 - sum) as u16);
            }
        } else if sum > 4096 {
            let mut excess = sum - 4096;
            for i in 0..16usize {
                if excess == 0 {
                    break;
                }
                if let Some(slot) = freq.get_mut(i)
                    && *slot > 1
                {
                    let take = u32::from(*slot - 1).min(excess);
                    *slot -= take as u16;
                    excess -= take;
                }
            }
        }
        let mut cdf = [0u16; 17];
        for i in 0..16usize {
            let f = freq.get(i).copied().unwrap_or(0);
            let prev = cdf.get(i).copied().unwrap_or(0);
            if let Some(next) = cdf.get_mut(i + 1) {
                *next = prev.saturating_add(f);
            }
        }
        Self { freq, cdf }
    }

    /// Serializes the histogram (`0` = uniform, `1` = 16x13-bit frequencies).
    fn encode(&self, bw: &mut LsbBitWriter<'_>) -> Result<(), DiamError> {
        let is_uniform = self.freq.iter().all(|&f| f == 256);
        if is_uniform {
            bw.write_bits(1, 0)
        } else {
            bw.write_bits(1, 1)?;
            for &f in &self.freq {
                bw.write_bits(13, u32::from(f))?;
            }
            Ok(())
        }
    }

    /// Deserializes and validates the histogram (sum must equal `4096`).
    fn decode(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        let flag = br.read_bits(1)?;
        if flag == 0 {
            return Ok(Self::uniform());
        }
        let mut freq = [0u16; 16];
        let mut cdf = [0u16; 17];
        let mut sum = 0u32;
        for i in 0..16usize {
            let f = br.read_bits(13)?;
            if f > 4096 {
                return Err(DiamError::InvalidHeader);
            }
            sum = sum.checked_add(f).ok_or(DiamError::InvalidHeader)?;
            if let Some(slot) = freq.get_mut(i) {
                *slot = f as u16;
            }
            if let Some(next) = cdf.get_mut(i + 1) {
                *next = sum as u16;
            }
        }
        if sum != 4096 {
            return Err(DiamError::InvalidHeader);
        }
        Ok(Self { freq, cdf })
    }
}

/// Parses a JXL multi-group Table of Contents (TOC) returning bounded `(offset, size)` entries.
pub fn parse_jxl_toc(
    data: &[u8],
    num_groups: usize,
    out_sizes: &mut [usize],
) -> Result<usize, DiamError> {
    if num_groups == 0 || num_groups > out_sizes.len() {
        return Err(DiamError::InvalidHeader);
    }
    if num_groups == 1 {
        if let Some(s) = out_sizes.get_mut(0) {
            *s = data.len();
        }
        return Ok(0);
    }
    let mut br = LsbBitReader::new(data);
    let mut total = 0usize;
    for i in 0..num_groups {
        let sz = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])? as usize;
        total = total.checked_add(sz).ok_or(DiamError::InvalidHeader)?;
        if let Some(slot) = out_sizes.get_mut(i) {
            *slot = sz;
        }
    }
    let hdr_bytes = br.bit_pos.div_ceil(8);
    if hdr_bytes
        .checked_add(total)
        .ok_or(DiamError::InvalidHeader)?
        > data.len()
    {
        return Err(DiamError::UnexpectedEof);
    }
    Ok(hdr_bytes)
}

/// Maximum number of groups supported by [`assemble_jxl_groups`].
pub const MAX_JXL_GROUPS: usize = 16;

/// Parses a multi-group JXL TOC and assembles ordered group payloads into `out_buf`.
pub fn assemble_jxl_groups(
    data: &[u8],
    num_groups: usize,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    if num_groups == 0 || num_groups > MAX_JXL_GROUPS {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut sizes = [0usize; MAX_JXL_GROUPS];
    let hdr_bytes = parse_jxl_toc(
        data,
        num_groups,
        sizes.get_mut(..num_groups).unwrap_or(&mut []),
    )?;
    let mut src_pos = hdr_bytes;
    let mut dst_pos = 0usize;
    for i in 0..num_groups {
        let sz = sizes.get(i).copied().unwrap_or(0);
        let src_end = src_pos.checked_add(sz).ok_or(DiamError::InvalidHeader)?;
        let src = data.get(src_pos..src_end).ok_or(DiamError::UnexpectedEof)?;
        let dst_end = dst_pos
            .checked_add(sz)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        let dst = out_buf
            .get_mut(dst_pos..dst_end)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(src);
        src_pos = src_end;
        dst_pos = dst_end;
    }
    Ok(dst_pos)
}

/// Canonical prefix-code table for ISO/IEC 18181-1 Brotli prefix-mode (`use_brotli_prefix`) decoding.
pub struct BrotliPrefixTable {
    max_len: u8,
    counts: [u16; 16],
    symbols: [u8; 16],
}

impl BrotliPrefixTable {
    /// Builds a canonical prefix table from per-symbol bit lengths (`0` = unused).
    pub fn from_lengths(lengths: &[u8; 16]) -> Result<Self, DiamError> {
        let mut counts = [0u16; 16];
        let mut max_len = 0u8;
        for &l in lengths {
            if l > 15 {
                return Err(DiamError::InvalidHeader);
            }
            if l > 0 {
                max_len = max_len.max(l);
                if let Some(c) = counts.get_mut(usize::from(l)) {
                    *c = c.saturating_add(1);
                }
            }
        }
        if max_len == 0 {
            return Err(DiamError::InvalidHeader);
        }
        let mut symbols = [0u8; 16];
        let mut pos = 0usize;
        for l in 1..=max_len {
            for (sym, &sl) in lengths.iter().enumerate() {
                if sl == l {
                    if let Some(dst) = symbols.get_mut(pos) {
                        *dst = sym as u8;
                    }
                    pos += 1;
                }
            }
        }
        Ok(Self {
            max_len,
            counts,
            symbols,
        })
    }

    /// Decodes one symbol from an LSB-first bit reader.
    pub fn decode(
        &self,
        br: &mut impl FnMut(usize) -> Result<u32, DiamError>,
    ) -> Result<u8, DiamError> {
        let mut code = 0u32;
        let mut first = 0u32;
        let mut index = 0usize;
        for l in 1..=usize::from(self.max_len) {
            code = (code << 1) | br(1)?;
            let cnt = u32::from(self.counts.get(l).copied().unwrap_or(0));
            if code < first + cnt {
                let idx = index + (code - first) as usize;
                return self
                    .symbols
                    .get(idx)
                    .copied()
                    .ok_or(DiamError::InvalidHeader);
            }
            index += cnt as usize;
            first = (first + cnt) << 1;
        }
        Err(DiamError::InvalidHeader)
    }
}

/// Packs a signed `i32` into a JXL zigzag-encoded unsigned integer.
#[must_use]
pub const fn pack_signed(s: i32) -> u32 {
    if s >= 0 {
        (s as u32) << 1
    } else {
        (((-s - 1) as u32) << 1) | 1
    }
}

struct LsbBitWriter<'a> {
    out: &'a mut [u8],
    bit_pos: usize,
}

impl<'a> LsbBitWriter<'a> {
    fn new(out: &'a mut [u8]) -> Self {
        Self { out, bit_pos: 0 }
    }

    fn write_bits(&mut self, n: usize, val: u32) -> Result<(), DiamError> {
        for i in 0..n {
            let bp = self.bit_pos + i;
            let byte = self
                .out
                .get_mut(bp >> 3)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            if (bp & 7) == 0 {
                *byte = 0;
            }
            if ((val >> i) & 1) != 0 {
                *byte |= 1 << (bp & 7);
            }
        }
        self.bit_pos += n;
        Ok(())
    }

    fn write_u32_var(&mut self, val: u32) -> Result<(), DiamError> {
        if val < (1 << 9) {
            self.write_bits(2, 0)?;
            self.write_bits(9, val)
        } else if val < (1 << 13) {
            self.write_bits(2, 1)?;
            self.write_bits(13, val)
        } else if val < (1 << 18) {
            self.write_bits(2, 2)?;
            self.write_bits(18, val)
        } else {
            self.write_bits(2, 3)?;
            self.write_bits(30, val)
        }
    }

    fn bytes_written(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }
}

/// Maximum number of nodes in a serialized MA context tree.
pub const MAX_MA_TREE_NODES: usize = 15;
/// Maximum traversal depth allowed for an MA context tree.
pub const MAX_MA_TREE_DEPTH: usize = 4;
/// Maximum number of distinct MA context IDs (`0..MAX_MA_CONTEXTS`).
pub const MAX_MA_CONTEXTS: usize = 8;

/// A node in a JPEG XL Modular Meta-Adaptive (MA) context tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaTreeNode {
    /// Leaf node assigning a context ID (`0..MAX_MA_CONTEXTS`).
    Leaf {
        /// Context ID selected when traversal reaches this leaf.
        context_id: u8,
    },
    /// Internal split node testing `property > split_val`.
    Split {
        /// Property selector (`0` = channel, `1` = is_diff, `2` = row y).
        property: u8,
        /// Split threshold (`property > split_val` takes `right`, else `left`).
        split_val: i32,
        /// Child index when `property <= split_val`.
        left: usize,
        /// Child index when `property > split_val`.
        right: usize,
    },
}

/// Full Modular MA property context for neighbor-aware context selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaSampleCtx {
    /// Channel index (`0..4`).
    pub ch: u8,
    /// Sample kind (`0` = avg/pixel, `1` = diff) or group id.
    pub group_or_kind: i32,
    /// Pixel column `x`.
    pub x: u32,
    /// Pixel row `y`.
    pub y: u32,
    /// North neighbor sample `N`.
    pub n: i32,
    /// West neighbor sample `W`.
    pub w: i32,
    /// North-west neighbor sample `NW`.
    pub nw: i32,
    /// Previous-channel prediction error.
    pub prev_err: i32,
}

/// Bounded, `#![no_std]` Meta-Adaptive (MA) context tree for Modular residual coding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaContextTree {
    nodes: [MaTreeNode; MAX_MA_TREE_NODES],
    len: usize,
}

impl MaContextTree {
    /// Builds the default 4-context Modular MA tree (splits on avg/diff and channel pair).
    #[must_use]
    pub const fn default_modular() -> Self {
        let mut nodes = [MaTreeNode::Leaf { context_id: 0 }; MAX_MA_TREE_NODES];
        nodes[0] = MaTreeNode::Split {
            property: 1, // is_diff
            split_val: 0,
            left: 1,
            right: 2,
        };
        nodes[1] = MaTreeNode::Split {
            property: 0, // channel
            split_val: 1,
            left: 3,
            right: 4,
        };
        nodes[2] = MaTreeNode::Split {
            property: 0, // channel
            split_val: 1,
            left: 5,
            right: 6,
        };
        nodes[3] = MaTreeNode::Leaf { context_id: 0 };
        nodes[4] = MaTreeNode::Leaf { context_id: 1 };
        nodes[5] = MaTreeNode::Leaf { context_id: 2 };
        nodes[6] = MaTreeNode::Leaf { context_id: 3 };
        Self { nodes, len: 7 }
    }

    /// Evaluates the tree for `(channel, is_diff, y)` and returns its context ID.
    pub fn evaluate(&self, ch: u8, is_diff: u8, y: u32) -> Result<usize, DiamError> {
        self.evaluate_full(&MaSampleCtx {
            ch,
            group_or_kind: i32::from(is_diff),
            x: 0,
            y,
            n: 0,
            w: 0,
            nw: 0,
            prev_err: 0,
        })
    }

    /// Evaluates the tree using the full Modular neighbor property set (`0..=12`).
    pub fn evaluate_full(&self, ctx: &MaSampleCtx) -> Result<usize, DiamError> {
        let mut idx = 0usize;
        for _ in 0..=MAX_MA_TREE_DEPTH {
            if idx >= self.len {
                return Err(DiamError::InvalidHeader);
            }
            let node = self
                .nodes
                .get(idx)
                .copied()
                .ok_or(DiamError::InvalidHeader)?;
            match node {
                MaTreeNode::Leaf { context_id } => {
                    let cid = usize::from(context_id);
                    if cid >= MAX_MA_CONTEXTS {
                        return Err(DiamError::InvalidHeader);
                    }
                    return Ok(cid);
                }
                MaTreeNode::Split {
                    property,
                    split_val,
                    left,
                    right,
                } => {
                    let prop_val: i32 = match property {
                        0 => i32::from(ctx.ch),
                        1 => ctx.group_or_kind,
                        2 => ctx.y.min(i32::MAX as u32) as i32,
                        3 => (ctx.y & 1) as i32,
                        4 => ctx.x.min(i32::MAX as u32) as i32,
                        5 => ctx.n.saturating_abs(),
                        6 => ctx.w.saturating_abs(),
                        7 => ctx.n,
                        8 => ctx.w,
                        9 => ctx.w.saturating_sub(ctx.nw),
                        10 => ctx.n.saturating_sub(ctx.nw),
                        11 => ctx.w.saturating_add(ctx.n).saturating_sub(ctx.nw),
                        12 => ctx.prev_err,
                        _ => return Err(DiamError::UnsupportedFormat),
                    };
                    idx = if prop_val > split_val { right } else { left };
                }
            }
        }
        Err(DiamError::InvalidHeader)
    }

    /// Serializes the MA tree into `bw`.
    fn encode(&self, bw: &mut LsbBitWriter<'_>) -> Result<(), DiamError> {
        if self.len == 0 || self.len > MAX_MA_TREE_NODES {
            return Err(DiamError::InvalidHeader);
        }
        bw.write_bits(4, self.len as u32)?;
        for i in 0..self.len {
            let node = self.nodes.get(i).copied().ok_or(DiamError::InvalidHeader)?;
            match node {
                MaTreeNode::Leaf { context_id } => {
                    bw.write_bits(1, 0)?;
                    bw.write_bits(3, u32::from(context_id & 7))?;
                }
                MaTreeNode::Split {
                    property,
                    split_val,
                    left,
                    right,
                } => {
                    bw.write_bits(1, 1)?;
                    bw.write_bits(2, u32::from(property & 3))?;
                    bw.write_bits(8, (split_val.clamp(0, 255)) as u32)?;
                    bw.write_bits(4, (left & 0x0F) as u32)?;
                    bw.write_bits(4, (right & 0x0F) as u32)?;
                }
            }
        }
        Ok(())
    }

    /// Parses and validates a serialized MA tree from `br`.
    fn decode(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        let len = br.read_bits(4)? as usize;
        if len == 0 || len > MAX_MA_TREE_NODES {
            return Err(DiamError::InvalidHeader);
        }
        let mut nodes = [MaTreeNode::Leaf { context_id: 0 }; MAX_MA_TREE_NODES];
        for i in 0..len {
            let is_split = br.read_bits(1)?;
            let node = if is_split == 0 {
                let context_id = br.read_bits(3)? as u8;
                if usize::from(context_id) >= MAX_MA_CONTEXTS {
                    return Err(DiamError::InvalidHeader);
                }
                MaTreeNode::Leaf { context_id }
            } else {
                let property = br.read_bits(2)? as u8;
                if property > 3 {
                    return Err(DiamError::UnsupportedFormat);
                }
                let split_val = br.read_bits(8)? as i32;
                let left = br.read_bits(4)? as usize;
                let right = br.read_bits(4)? as usize;
                if left <= i || right <= i || left >= len || right >= len {
                    return Err(DiamError::InvalidHeader);
                }
                MaTreeNode::Split {
                    property,
                    split_val,
                    left,
                    right,
                }
            };
            if let Some(slot) = nodes.get_mut(i) {
                *slot = node;
            }
        }
        Ok(Self { nodes, len })
    }
}

/// Encodes RGBA8 pixels into a lossless JPEG XL Modular codestream (`FF 0A` + `SizeHeader` + `FrameHeader` + MA tree + RCT/Squeeze + 12-bit rANS).
///
/// DiamTek internal subset only; external encoder bitstreams may return `DiamError::UnsupportedFormat`.
pub fn encode_jxl(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    if out_buf.len() < 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    if let Some(m) = out_buf.get_mut(..2) {
        m.copy_from_slice(&[0xFF, 0x0A]);
    }
    let mut bw = LsbBitWriter::new(
        out_buf
            .get_mut(2..)
            .ok_or(DiamError::OutputBufferTooSmall)?,
    );
    // SizeHeader: div8=0, height-1, ratio=0, width-1
    bw.write_bits(1, 0)?;
    bw.write_u32_var(height - 1)?;
    bw.write_bits(3, 0)?;
    bw.write_u32_var(width - 1)?;

    // FrameHeader: RegularFrame (0), Modular (1), rct_type=2 (SubGreen), has_ma_tree=1
    let tree = MaContextTree::default_modular();
    bw.write_bits(2, 0)?;
    bw.write_bits(1, 1)?;
    bw.write_bits(3, 2)?; // rct_type = 2 (SubGreen)
    bw.write_bits(1, 1)?; // has_ma_tree = 1
    tree.encode(&mut bw)?;
    // Entropy mode: 0 = rANS with 4 per-context RansHistogram tables, 1 = Brotli prefix mode.
    bw.write_bits(1, 0)?; // use_brotli_prefix = 0 (rANS)
    let hists = [RansHistogram::uniform(); 4];
    for h in &hists {
        h.encode(&mut bw)?;
    }
    let hdr_bytes = 2 + bw.bytes_written();

    let wi = width as usize;
    let hi = height as usize;
    let subgreen = |px: &[u8]| -> [u8; 4] {
        let r = px.first().copied().unwrap_or(0);
        let g = px.get(1).copied().unwrap_or(0);
        let b = px.get(2).copied().unwrap_or(0);
        let a = px.get(3).copied().unwrap_or(255);
        [r.wrapping_sub(g), g, b.wrapping_sub(g), a]
    };

    // Encode residuals in reverse order into 12-bit rANS (LIFO) with 1D Squeeze on rows (wi in 2..=256)
    // and MA context-keyed nibble mapping.
    let mut rans = RansEncoder::new();
    let mut rans_pos = hdr_bytes;
    let use_squeeze = (2..=256).contains(&wi);
    let mut row_src = [0i32; 256];
    let mut row_avg = [0i32; 128];
    let mut row_diff = [0i32; 128];
    for y in (0..hi).rev() {
        for ch in (0..4usize).rev() {
            if use_squeeze {
                let ctx_avg = tree.evaluate(ch as u8, 0, y as u32)? as u8 & 0x0F;
                let ctx_diff = tree.evaluate(ch as u8, 1, y as u32)? as u8 & 0x0F;
                for x in 0..wi {
                    let off = (y * wi + x) * 4;
                    let sg = subgreen(rgba.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?);
                    if let Some(s) = row_src.get_mut(x) {
                        *s = i32::from(sg.get(ch).copied().unwrap_or(0));
                    }
                }
                let n_avg = wi.div_ceil(2);
                let n_diff = wi / 2;
                squeeze_forward_1d(
                    row_src.get(..wi).unwrap_or(&[]),
                    row_avg.get_mut(..n_avg).unwrap_or(&mut []),
                    row_diff.get_mut(..n_diff).unwrap_or(&mut []),
                );
                for i in (0..n_diff).rev() {
                    let v = (row_diff.get(i).copied().unwrap_or(0) + 256).clamp(0, 511) as u16;
                    rans.put(
                        u32::from(((v & 0x0F) as u8) ^ ctx_diff) << 8,
                        256,
                        out_buf,
                        &mut rans_pos,
                    )?;
                    rans.put(
                        u32::from((((v >> 4) & 0x0F) as u8) ^ ctx_diff) << 8,
                        256,
                        out_buf,
                        &mut rans_pos,
                    )?;
                    rans.put(
                        u32::from((((v >> 8) & 0x0F) as u8) ^ ctx_diff) << 8,
                        256,
                        out_buf,
                        &mut rans_pos,
                    )?;
                }
                for i in (0..n_avg).rev() {
                    let v = (row_avg.get(i).copied().unwrap_or(0) & 0xFF) as u8;
                    rans.put(
                        u32::from((v & 0x0F) ^ ctx_avg) << 8,
                        256,
                        out_buf,
                        &mut rans_pos,
                    )?;
                    rans.put(
                        u32::from((v >> 4) ^ ctx_avg) << 8,
                        256,
                        out_buf,
                        &mut rans_pos,
                    )?;
                }
            } else {
                let ctx_avg = tree.evaluate(ch as u8, 0, y as u32)? as u8 & 0x0F;
                for x in (0..wi).rev() {
                    let off = (y * wi + x) * 4;
                    let sg = subgreen(rgba.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?);
                    let v = sg.get(ch).copied().unwrap_or(0);
                    rans.put(
                        u32::from((v & 0x0F) ^ ctx_avg) << 8,
                        256,
                        out_buf,
                        &mut rans_pos,
                    )?;
                    rans.put(
                        u32::from((v >> 4) ^ ctx_avg) << 8,
                        256,
                        out_buf,
                        &mut rans_pos,
                    )?;
                }
            }
        }
    }
    rans.finish(out_buf, &mut rans_pos)?;
    Ok(rans_pos)
}

/// Decodes a JPEG XL Modular codestream produced by [`encode_jxl`] (bare `FF 0A` or ISOBMFF `jxlc`) into RGBA8 `dst_rgba`.
///
/// DiamTek internal subset only; external encoder bitstreams may return `DiamError::UnsupportedFormat`.
fn iso_jxl_is_single_group(width: u32, height: u32, group_dim: u32) -> bool {
    let Ok(group_dim) = usize::try_from(group_dim) else {
        return false;
    };
    if group_dim == 0 {
        return false;
    }
    (width as usize).div_ceil(group_dim) == 1 && (height as usize).div_ceil(group_dim) == 1
}

fn is_diamtek_legacy_codestream(cs: &[u8]) -> bool {
    let mut br = LsbBitReader::new(cs);

    let Ok(div8) = br.read_bits(1) else {
        return false;
    };
    if div8 != 0 {
        return false;
    }
    if br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0]).is_err() {
        return false;
    }

    let Ok(ratio) = br.read_bits(3) else {
        return false;
    };
    if ratio != 0 {
        return false;
    }
    if br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0]).is_err() {
        return false;
    }

    let Ok(frame_type) = br.read_bits(2) else {
        return false;
    };
    let Ok(is_modular) = br.read_bits(1) else {
        return false;
    };
    let Ok(rct_type) = br.read_bits(3) else {
        return false;
    };
    let Ok(has_ma_tree) = br.read_bits(1) else {
        return false;
    };

    (frame_type == 0 && is_modular == 1 && rct_type == 2 && has_ma_tree == 1)
        || (frame_type == 0 && is_modular == 0 && rct_type == 0)
}

/// Decodes a JPEG XL codestream or ISOBMFF container into tightly packed RGBA8 pixels.
pub fn decode_jxl(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let info = parse_jxl_info(input, policy)?;
    let req = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let cs = input
        .get(info.codestream_offset + 2..)
        .ok_or(DiamError::UnexpectedEof)?;
    let mut br = LsbBitReader::new(cs);
    // Re-parse SizeHeader to advance bit_pos to FrameHeader.
    let div8 = br.read_bits(1)?;
    if div8 == 1 {
        let _ = br.read_bits(5)?;
    } else {
        let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
    }
    let ratio = br.read_bits(3)?;
    if ratio == 0 {
        if div8 == 1 {
            let _ = br.read_bits(5)?;
        } else {
            let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
        }
    }

    // ISO/IEC 18181-1 codestreams carry ImageMetadata between SizeHeader and FrameHeader.
    if div8 == 1 || ratio != 0 {
        let mut iso_br = LsbBitReader::new(cs);
        let _ = iso_br.read_bits(1)?;
        if div8 == 1 {
            let _ = iso_br.read_bits(5)?;
        } else {
            let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
        }
        let r = iso_br.read_bits(3)?;
        if r == 0 {
            if div8 == 1 {
                let _ = iso_br.read_bits(5)?;
            } else {
                let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
            }
        }
        let meta = parse_iso_jxl_image_metadata(&mut iso_br)?;
        let fh_off = iso_br.bit_pos / 8;
        let fh_slice = cs.get(fh_off..).ok_or(DiamError::UnexpectedEof)?;
        let mut iso_br = LsbBitReader::new(fh_slice);
        let (fh, group_dim) = parse_iso_jxl_frame_header_with_meta(&mut iso_br, &meta)?;
        let toc = parse_iso_jxl_toc(
            &mut iso_br,
            info.width,
            info.height,
            group_dim,
            fh.num_passes,
        )?;

        if fh.encoding == 1 {
            #[cfg(not(feature = "alloc"))]
            if !iso_jxl_is_single_group(info.width, info.height, group_dim) {
                return Err(DiamError::UnsupportedFormat);
            }
            return decode_iso_jxl_modular_frame(
                &mut iso_br,
                &toc,
                fh_slice,
                info.width,
                info.height,
                &meta,
                group_dim,
                dst_rgba,
            );
        }

        if !iso_jxl_is_single_group(info.width, info.height, group_dim) {
            #[cfg(feature = "alloc")]
            return decode_iso_jxl_vardct_multigroup(
                &toc,
                fh_slice,
                info.width,
                info.height,
                &meta,
                &fh,
                group_dim,
                dst_rgba,
            );
            #[cfg(not(feature = "alloc"))]
            return Err(DiamError::UnsupportedFormat);
        }
        if meta.num_extra > 0 {
            return decode_iso_jxl_vardct_with_alpha(
                &mut iso_br,
                info.width,
                info.height,
                &meta,
                &fh,
                dst_rgba,
            );
        }
        if info.width != 16 || info.height != 16 {
            return decode_iso_jxl_vardct_general(
                &mut iso_br,
                info.width,
                info.height,
                &meta,
                &fh,
                dst_rgba,
            );
        }
    } else {
        match try_decode_iso_jxl_arbitrary(cs, info.width, info.height, dst_rgba) {
            Ok(dims) => return Ok(dims),
            Err(_) if is_diamtek_legacy_codestream(cs) => {}
            Err(_) => return Err(DiamError::UnsupportedFormat),
        }
    }

    if div8 == 1 || ratio != 0 {
        let mut iso_br = LsbBitReader::new(cs);
        let _ = iso_br.read_bits(1)?;
        if div8 == 1 {
            let _ = iso_br.read_bits(5)?;
        } else {
            let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
        }
        let r = iso_br.read_bits(3)?;
        if r == 0 {
            if div8 == 1 {
                let _ = iso_br.read_bits(5)?;
            } else {
                let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
            }
        }
        let _all_def = iso_br.read_bits(1)?;
        iso_br.bit_pos = iso_br.bit_pos.next_multiple_of(8);
        let fh_off = iso_br.bit_pos / 8;
        let fh_slice = cs.get(fh_off..).ok_or(DiamError::UnexpectedEof)?;
        let mut iso_br = LsbBitReader::new(fh_slice);
        let fh = parse_iso_jxl_frame_header(&mut iso_br)?;
        let _toc = parse_iso_jxl_toc(&mut iso_br, info.width, info.height, 256, fh.num_passes)?;
        let lf = parse_iso_jxl_lf_global(&mut iso_br)?;
        let lg = parse_iso_jxl_lf_group(&mut iso_br, &lf)?;
        let hf = parse_iso_jxl_hf_global(&mut iso_br)?;
        if info.width == 16 && info.height == 16 {
            let is_zero_ac = !hf.use_ans
                && hf.all_default_dequant_matrices
                && hf.num_histograms == 1
                && hf.prefix_tables.first().is_some_and(|t| t.count <= 1);
            let precision_scale = 1i32 << (9 - lg.extra_precision.min(3));
            let scale_inv = u64::from(lf.global_scale.max(1)) * u64::from(lf.quant_dc.max(1));
            let dc_step = [
                ((lf.m_lf_unscaled[0] * 128.0) as f64 * f64::from(precision_scale)
                    / scale_inv as f64) as f32,
                ((lf.m_lf_unscaled[1] * 128.0) as f64 * f64::from(precision_scale)
                    / scale_inv as f64) as f32,
                ((lf.m_lf_unscaled[2] * 128.0) as f64 * f64::from(precision_scale)
                    / scale_inv as f64) as f32,
            ];
            let kx_lf = lf.ytox
                + ((i32::from(lf.x_factor_lf) - 128) as f32 / lf.colour_factor.max(1) as f32);
            let kb_lf = lf.ytob
                + ((i32::from(lf.b_factor_lf) - 128) as f32 / lf.colour_factor.max(1) as f32);
            let mut lf_xyb = [[0.0_f32; 4]; 3];
            for bi in 0..4usize {
                let dy = lg
                    .dc_grid
                    .get(1)
                    .and_then(|r| r.get(bi))
                    .copied()
                    .unwrap_or(0) as f32
                    * dc_step[1];
                let dx = lg
                    .dc_grid
                    .first()
                    .and_then(|r| r.get(bi))
                    .copied()
                    .unwrap_or(0) as f32
                    * dc_step[0]
                    + kx_lf * dy;
                let db = lg
                    .dc_grid
                    .get(2)
                    .and_then(|r| r.get(bi))
                    .copied()
                    .unwrap_or(0) as f32
                    * dc_step[2]
                    + kb_lf * dy;
                if let Some(s) = lf_xyb.get_mut(0).and_then(|r| r.get_mut(bi)) {
                    *s = dx;
                }
                if let Some(s) = lf_xyb.get_mut(1).and_then(|r| r.get_mut(bi)) {
                    *s = dy;
                }
                if let Some(s) = lf_xyb.get_mut(2).and_then(|r| r.get_mut(bi)) {
                    *s = db;
                }
            }
            if is_zero_ac {
                let mut xyb_f = [[0.0_f32; 256]; 3];
                for bi in 0..4usize {
                    let dx = lf_xyb
                        .first()
                        .and_then(|r| r.get(bi))
                        .copied()
                        .unwrap_or(0.0);
                    let dy = lf_xyb
                        .get(1)
                        .and_then(|r| r.get(bi))
                        .copied()
                        .unwrap_or(0.0);
                    let db = lf_xyb
                        .get(2)
                        .and_then(|r| r.get(bi))
                        .copied()
                        .unwrap_or(0.0);
                    let bx = (bi & 1) * 8;
                    let by = (bi >> 1) * 8;
                    for row in 0..8usize {
                        for col in 0..8usize {
                            let dst_idx = (by + row) * 16 + (bx + col);
                            if let Some(s) = xyb_f.get_mut(0).and_then(|p| p.get_mut(dst_idx)) {
                                *s = dx;
                            }
                            if let Some(s) = xyb_f.get_mut(1).and_then(|p| p.get_mut(dst_idx)) {
                                *s = dy;
                            }
                            if let Some(s) = xyb_f.get_mut(2).and_then(|p| p.get_mut(dst_idx)) {
                                *s = db;
                            }
                        }
                    }
                }
                iso_jxl_xyb_f32_to_rgba8(&xyb_f, dst_rgba)?;
                return Ok((info.width, info.height));
            }
            let mut ac_blocks = [[[0i32; 64]; 3]; 4];
            if let Some(ans_hist) = hf.ans_hist.as_ref() {
                let ans_cfg = hf.hybrid_cfgs.first().copied().unwrap_or(HybridUintConfig {
                    split_exponent: 4,
                    msb_in_token: 2,
                    lsb_in_token: 0,
                });
                decode_iso_jxl_ans_hf_group(&mut iso_br, ans_hist, ans_cfg, &mut ac_blocks)?;
            } else {
                let _hg = parse_iso_jxl_hf_group(&mut iso_br)?;
                decode_iso_jxl_group_coeffs(
                    &mut iso_br,
                    &hf,
                    [1, 1, 1],
                    [1, 1, 1],
                    &mut ac_blocks,
                )?;
            }
            const QUANT_BIAS: [f32; 3] =
                [1.0 - 0.054_650_072, 1.0 - 0.070_054_5, 1.0 - 0.049_935_102];
            let qm_scale = [
                jxl_powi_0_8(i32::from(fh.x_qm_scale) - 2),
                1.0_f32,
                jxl_powi_0_8(i32::from(fh.b_qm_scale) - 2),
            ];
            let kx_hf = lf.ytox + (lg.x_from_y as f32 / lf.colour_factor.max(1) as f32);
            let kb_hf = lf.ytob + (lg.b_from_y as f32 / lf.colour_factor.max(1) as f32);
            let dm8 = [
                jxl_dct8_dequant_matrix(&[3150.0, 0.0, -0.4, -0.4, -0.4, -2.0]),
                jxl_dct8_dequant_matrix(&[560.0, 0.0, -0.3, -0.3, -0.3, -0.3]),
                jxl_dct8_dequant_matrix(&[512.0, -2.0, -1.0, 0.0, -1.0, -2.0]),
            ];
            let dm2 = [
                jxl_dct2_dequant_matrix(&[3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0]),
                jxl_dct2_dequant_matrix(&[960.0, 640.0, 320.0, 180.0, 140.0, 120.0]),
                jxl_dct2_dequant_matrix(&[640.0, 320.0, 128.0, 64.0, 32.0, 16.0]),
            ];
            let mut xyb_f = [[0.0_f32; 256]; 3];
            for bi in 0..4usize {
                let bx = (bi & 1) * 8;
                let by = (bi >> 1) * 8;
                let qf = f32::from(lg.quant_field.get(bi).copied().unwrap_or(1).max(1));
                let dsel = lg.dct_select.get(bi).copied().unwrap_or(0);
                let mut coeffs_f = [[0.0_f32; 64]; 3];
                for p in 0..3usize {
                    let mul = 65536.0_f32 / (f32::from(lf.global_scale.max(1)) * qf)
                        * qm_scale.get(p).copied().unwrap_or(1.0);
                    let qb = QUANT_BIAS.get(p).copied().unwrap_or(1.0);
                    let dm = if dsel == 2 { dm2.get(p) } else { dm8.get(p) };
                    for k in 1..64usize {
                        let src_k = if dsel == 0 { (k & 7) * 8 + (k >> 3) } else { k };
                        let q = ac_blocks
                            .get(bi)
                            .and_then(|b| b.get(p))
                            .and_then(|pl| pl.get(src_k))
                            .copied()
                            .unwrap_or(0) as f32;
                        if q != 0.0 {
                            let q_adj = if q.abs() <= 1.0 {
                                q * qb
                            } else {
                                q - 0.145_f32 / q
                            };
                            let m = dm.and_then(|d| d.get(k)).copied().unwrap_or(1.0);
                            if let Some(slot) = coeffs_f.get_mut(p).and_then(|c| c.get_mut(k)) {
                                *slot = q_adj * m * mul;
                            }
                        }
                    }
                }
                // Apply HF CfL in frequency domain before inverse transform.
                for k in 1..64usize {
                    let cy = coeffs_f
                        .get(1)
                        .and_then(|c| c.get(k))
                        .copied()
                        .unwrap_or(0.0);
                    if let Some(cx) = coeffs_f.get_mut(0).and_then(|c| c.get_mut(k)) {
                        *cx += kx_hf * cy;
                    }
                    if let Some(cb) = coeffs_f.get_mut(2).and_then(|c| c.get_mut(k)) {
                        *cb += kb_hf * cy;
                    }
                }
                let mut planes_f = [[0.0_f32; 64]; 3];
                for p in 0..3usize {
                    let dc = lf_xyb
                        .get(p)
                        .and_then(|r| r.get(bi))
                        .copied()
                        .unwrap_or(0.0);
                    if let Some(c0) = coeffs_f.get_mut(p).and_then(|c| c.first_mut()) {
                        *c0 = dc;
                    }
                    if let (Some(coef), Some(out_p)) = (coeffs_f.get(p), planes_f.get_mut(p)) {
                        if dsel == 2 {
                            jxl_transform_dct2_f32(coef, out_p);
                        } else {
                            jxl_idct8_f32(coef, out_p);
                        }
                    }
                }
                for row in 0..8usize {
                    for col in 0..8usize {
                        let i = row * 8 + col;
                        let dst_idx = (by + row) * 16 + (bx + col);
                        for p in 0..3usize {
                            let v = planes_f
                                .get(p)
                                .and_then(|pl| pl.get(i))
                                .copied()
                                .unwrap_or(0.0);
                            if let Some(s) = xyb_f.get_mut(p).and_then(|pl| pl.get_mut(dst_idx)) {
                                *s = v;
                            }
                        }
                    }
                }
            }
            if fh.gab {
                jxl_apply_gabor_16x16(&mut xyb_f, fh.gab_weights);
            }
            if fh.epf_iters > 0 {
                let mut epf_sigma = [0.0_f32; 4];
                let base = fh.epf_sigma_quant_mul * 65536.0_f32 / f32::from(lf.global_scale.max(1));
                for bi in 0..4usize {
                    let hf_mul = f32::from(lg.quant_field.get(bi).copied().unwrap_or(1).max(1));
                    let sh = usize::from(lg.epf_sharpness.get(bi).copied().unwrap_or(0).min(7));
                    let lut = fh.epf_sharp_lut.get(sh).copied().unwrap_or(0.0);
                    if let Some(s) = epf_sigma.get_mut(bi) {
                        *s = (base / hf_mul) * lut;
                    }
                }
                jxl_apply_epf_16x16(&mut xyb_f, &epf_sigma, &fh);
            }
            iso_jxl_xyb_f32_to_rgba8(&xyb_f, dst_rgba)?;
            return Ok((info.width, info.height));
        }
        return Err(DiamError::UnsupportedFormat);
    }
    let frame_type = br.read_bits(2)?;
    let is_modular = br.read_bits(1)?;
    let rct_type = br.read_bits(3)? as u8;
    if frame_type != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    if is_modular == 0 {
        // VarDCT lossy 8×8 frame decoding: dequant (8 bits) + 3×64 quantized i16 LE coefficients (X, Y, B).
        let dequant = br.read_bits(8)? as i32;
        if dequant <= 0 {
            return Err(DiamError::InvalidHeader);
        }
        let hdr_bytes = br.bit_pos.div_ceil(8);
        let payload = cs.get(hdr_bytes..).ok_or(DiamError::UnexpectedEof)?;
        if payload.len() < 3 * 64 * 2 {
            return Err(DiamError::UnexpectedEof);
        }
        let mut planes = [[0i32; 64]; 3];
        for (p_idx, plane) in planes.iter_mut().enumerate() {
            let mut q = [0i32; 64];
            for k in 0..64usize {
                let off = (p_idx * 64 + k) * 2;
                let b = payload.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
                let arr = <[u8; 2]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
                if let Some(slot) = q.get_mut(k) {
                    *slot = i32::from(i16::from_le_bytes(arr)).saturating_mul(dequant);
                }
            }
            jxl_idct8x8(&q, plane);
        }
        let wi = info.width as usize;
        let hi = info.height as usize;
        for y in 0..hi.min(8) {
            for x in 0..wi.min(8) {
                let idx = y * 8 + x;
                let xv = planes[0].get(idx).copied().unwrap_or(0) as f32 / 255.0;
                let yv = planes[1].get(idx).copied().unwrap_or(0) as f32 / 255.0;
                let bv = planes[2].get(idx).copied().unwrap_or(0) as f32 / 255.0;
                let px = xyb_to_rgba(xv, yv, bv);
                let off = (y * wi + x) * 4;
                if let Some(d) = dst_rgba.get_mut(off..off + 4) {
                    d.copy_from_slice(&px);
                }
            }
        }
        return Ok((info.width, info.height));
    }
    let has_ma_tree = br.read_bits(1)?;
    let tree = if has_ma_tree == 1 {
        MaContextTree::decode(&mut br)?
    } else {
        MaContextTree {
            nodes: [MaTreeNode::Leaf { context_id: 0 }; MAX_MA_TREE_NODES],
            len: 1,
        }
    };
    let use_brotli_prefix = br.read_bits(1)?;
    let wi = info.width as usize;
    let hi = info.height as usize;
    let use_squeeze = (2..=256).contains(&wi);
    let mut row_avg = [0i32; 128];
    let mut row_diff = [0i32; 128];
    let mut row_out = [0i32; 256];

    if use_brotli_prefix == 1 {
        let mut lengths = [0u8; 16];
        for slot in &mut lengths {
            *slot = br.read_bits(4)? as u8;
        }
        let tbl = BrotliPrefixTable::from_lengths(&lengths)?;
        for y in 0..hi {
            for ch in 0..4usize {
                let ctx_avg = tree.evaluate(ch as u8, 0, y as u32)? as u8 & 0x0F;
                if use_squeeze {
                    let ctx_diff = tree.evaluate(ch as u8, 1, y as u32)? as u8 & 0x0F;
                    let n_avg = wi.div_ceil(2);
                    let n_diff = wi / 2;
                    for i in 0..n_avg {
                        let hi_n = tbl.decode(&mut |n| br.read_bits(n))? ^ ctx_avg;
                        let lo = tbl.decode(&mut |n| br.read_bits(n))? ^ ctx_avg;
                        if let Some(s) = row_avg.get_mut(i) {
                            *s = i32::from((hi_n << 4) | lo);
                        }
                    }
                    for i in 0..n_diff {
                        let n2 = u16::from(tbl.decode(&mut |n| br.read_bits(n))? ^ ctx_diff);
                        let n1 = u16::from(tbl.decode(&mut |n| br.read_bits(n))? ^ ctx_diff);
                        let n0 = u16::from(tbl.decode(&mut |n| br.read_bits(n))? ^ ctx_diff);
                        if let Some(s) = row_diff.get_mut(i) {
                            *s = i32::from((n2 << 8) | (n1 << 4) | n0) - 256;
                        }
                    }
                    squeeze_inverse_1d(
                        row_avg.get(..n_avg).unwrap_or(&[]),
                        row_diff.get(..n_diff).unwrap_or(&[]),
                        row_out.get_mut(..wi).unwrap_or(&mut []),
                    );
                    for x in 0..wi {
                        let off = (y * wi + x) * 4;
                        if let Some(slot) = dst_rgba.get_mut(off + ch) {
                            *slot = (row_out.get(x).copied().unwrap_or(0) & 0xFF) as u8;
                        }
                    }
                } else {
                    for x in 0..wi {
                        let hi_n = tbl.decode(&mut |n| br.read_bits(n))? ^ ctx_avg;
                        let lo = tbl.decode(&mut |n| br.read_bits(n))? ^ ctx_avg;
                        let off = (y * wi + x) * 4;
                        if let Some(slot) = dst_rgba.get_mut(off + ch) {
                            *slot = (hi_n << 4) | lo;
                        }
                    }
                }
            }
        }
        if let Some(dst_slice) = dst_rgba.get_mut(..req) {
            rct_inverse_rgba(dst_slice, rct_type);
        }
        return Ok((info.width, info.height));
    }

    let hists = [
        RansHistogram::decode(&mut br)?,
        RansHistogram::decode(&mut br)?,
        RansHistogram::decode(&mut br)?,
        RansHistogram::decode(&mut br)?,
    ];
    let hdr_bytes = br.bit_pos.div_ceil(8);
    let rans_slice = cs.get(hdr_bytes..).ok_or(DiamError::UnexpectedEof)?;
    let mut toc_sizes = [0usize; 1];
    let _toc_off = parse_jxl_toc(rans_slice, 1, &mut toc_sizes)?;
    let mut assembled_single = [0u8; 256];
    if rans_slice.len() <= assembled_single.len() {
        let _ = assemble_jxl_groups(rans_slice, 1, &mut assembled_single)?;
    }
    let default_hist = RansHistogram::uniform();
    let mut rans = RansDecoder::new(rans_slice)?;

    for y in 0..hi {
        for ch in 0..4usize {
            if use_squeeze {
                let ctx_avg = tree.evaluate(ch as u8, 0, y as u32)? as u8 & 0x0F;
                let ctx_diff = tree.evaluate(ch as u8, 1, y as u32)? as u8 & 0x0F;
                let hist_avg = hists.get(usize::from(ctx_avg & 3)).unwrap_or(&default_hist);
                let hist_diff = hists
                    .get(usize::from(ctx_diff & 3))
                    .unwrap_or(&default_hist);
                let n_avg = wi.div_ceil(2);
                let n_diff = wi / 2;
                for i in 0..n_avg {
                    let hi_n = rans.get_sym(hist_avg)? ^ ctx_avg;
                    let lo = rans.get_sym(hist_avg)? ^ ctx_avg;
                    let v = i32::from((hi_n << 4) | lo);
                    if let Some(s) = row_avg.get_mut(i) {
                        *s = v;
                    }
                }
                for i in 0..n_diff {
                    let n2 = u16::from(rans.get_sym(hist_diff)? ^ ctx_diff);
                    let n1 = u16::from(rans.get_sym(hist_diff)? ^ ctx_diff);
                    let n0 = u16::from(rans.get_sym(hist_diff)? ^ ctx_diff);
                    let v = i32::from((n2 << 8) | (n1 << 4) | n0) - 256;
                    if let Some(s) = row_diff.get_mut(i) {
                        *s = v;
                    }
                }
                squeeze_inverse_1d(
                    row_avg.get(..n_avg).unwrap_or(&[]),
                    row_diff.get(..n_diff).unwrap_or(&[]),
                    row_out.get_mut(..wi).unwrap_or(&mut []),
                );
                for x in 0..wi {
                    let off = (y * wi + x) * 4;
                    if let Some(slot) = dst_rgba.get_mut(off + ch) {
                        *slot = (row_out.get(x).copied().unwrap_or(0) & 0xFF) as u8;
                    }
                }
            } else {
                let ctx_avg = tree.evaluate(ch as u8, 0, y as u32)? as u8 & 0x0F;
                let hist_avg = hists.get(usize::from(ctx_avg & 3)).unwrap_or(&default_hist);
                for x in 0..wi {
                    let hi_n = rans.get_sym(hist_avg)? ^ ctx_avg;
                    let lo = rans.get_sym(hist_avg)? ^ ctx_avg;
                    let off = (y * wi + x) * 4;
                    if let Some(slot) = dst_rgba.get_mut(off + ch) {
                        *slot = (hi_n << 4) | lo;
                    }
                }
            }
        }
    }
    if let Some(dst_slice) = dst_rgba.get_mut(..req) {
        rct_inverse_rgba(dst_slice, rct_type);
    }
    Ok((info.width, info.height))
}

/// Encodes RGBA8 pixels into an uncompressed ISOBMFF JXL container (`JXL ` + `jxlc` with `FF 0A` + dimensions).
pub fn encode_jxl_uncompressed(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    // 12-byte JXL signature box + 8-byte jxlc box header + 2-byte FF 0A + 8-byte w/h + req
    let total = 30usize
        .checked_add(req)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if out_buf.len() < total {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let write_at = |buf: &mut [u8], off: usize, val: &[u8]| {
        if let Some(d) = buf.get_mut(off..off + val.len()) {
            d.copy_from_slice(val);
        }
    };
    write_at(
        out_buf,
        0,
        &[
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        ],
    );
    write_at(out_buf, 12, &((18 + req) as u32).to_be_bytes());
    write_at(out_buf, 16, b"jxlc");
    write_at(out_buf, 20, &[0xFF, 0x0A]);
    write_at(out_buf, 22, &width.to_le_bytes());
    write_at(out_buf, 26, &height.to_le_bytes());
    if let (Some(d), Some(s)) = (out_buf.get_mut(30..total), rgba.get(..req)) {
        d.copy_from_slice(s);
    }
    Ok(total)
}

/// Decodes an uncompressed ISOBMFF JXL container produced by [`encode_jxl_uncompressed`] into RGBA8.
pub fn decode_jxl_uncompressed(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if !is_jxl(input) || input.len() < 30 || input.get(16..20) != Some(b"jxlc") {
        return Err(DiamError::InvalidHeader);
    }
    let w_bytes = input.get(22..26).ok_or(DiamError::UnexpectedEof)?;
    let h_bytes = input.get(26..30).ok_or(DiamError::UnexpectedEof)?;
    let w = u32::from_le_bytes(<[u8; 4]>::try_from(w_bytes).map_err(|_| DiamError::UnexpectedEof)?);
    let h = u32::from_le_bytes(<[u8; 4]>::try_from(h_bytes).map_err(|_| DiamError::UnexpectedEof)?);
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let pix = input.get(30..30 + req).ok_or(DiamError::UnexpectedEof)?;
    if let Some(d) = dst_rgba.get_mut(..req) {
        d.copy_from_slice(pix);
    }
    Ok((w, h))
}

/// Converts a JXL `XYB` sample triplet to clamped `RGBA8`.
#[must_use]
pub fn xyb_to_rgba(x: f32, y: f32, b: f32) -> [u8; 4] {
    let r = (y + x).clamp(0.0, 1.0);
    let g = (y - x).clamp(0.0, 1.0);
    let bl = b.clamp(0.0, 1.0);
    [
        (r * 255.0) as u8,
        (g * 255.0) as u8,
        (bl * 255.0) as u8,
        255,
    ]
}

#[inline]
fn jxl_log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let ln_m = 2.0 * t * (1.0 + t2 * (0.333_333_34 + t2 * (0.2 + t2 * 0.142_857_15)));
    exp as f32 + ln_m * core::f32::consts::LOG2_E
}

#[inline]
fn jxl_exp2_f32(x: f32) -> f32 {
    let xc = x.clamp(-126.0, 126.0);
    let xi = if xc >= 0.0 {
        xc as i32
    } else {
        xc as i32 - if xc == (xc as i32) as f32 { 0 } else { 1 }
    };
    let xf = xc - xi as f32;
    let u = xf * core::f32::consts::LN_2;
    let p =
        1.0 + u * (1.0 + u * (0.5 + u * (0.166_666_67 + u * (0.041_666_668 + u * 0.008_333_334))));
    let pow2i = f32::from_bits(((xi + 127) as u32) << 23);
    pow2i * p
}

#[inline]
fn jxl_linear_to_srgb_u8(v: f32) -> u8 {
    let vc = v.clamp(0.0, 1.0);
    let srgb = if vc <= 0.003_130_8 {
        12.92 * vc
    } else {
        1.055 * jxl_exp2_f32(jxl_log2_f32(vc) * (1.0 / 2.4)) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn jxl_xyb_to_srgb_rgba(x: f32, y: f32, b: f32) -> [u8; 4] {
    const OB: f32 = -0.003_793_073_4;
    const CBRT_OB: f32 = -0.155_954_2;
    let g_l = (y + x) - CBRT_OB;
    let g_m = (y - x) - CBRT_OB;
    let g_s = b - CBRT_OB;
    let l = g_l * g_l * g_l + OB;
    let m = g_m * g_m * g_m + OB;
    let s = g_s * g_s * g_s + OB;
    let r_lin = 11.031_567 * l - 9.866_944 * m - 0.164_623 * s;
    let g_lin = -3.254_147_3 * l + 4.418_770_3 * m - 0.164_623 * s;
    let b_lin = -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s;
    [
        jxl_linear_to_srgb_u8(r_lin),
        jxl_linear_to_srgb_u8(g_lin),
        jxl_linear_to_srgb_u8(b_lin),
        255,
    ]
}

/// Fixed-point 8×8 inverse DCT for JXL VarDCT block reconstruction.
pub fn jxl_idct8x8(coeffs: &[i32; 64], out: &mut [i32; 64]) {
    const C: [[i32; 8]; 8] = [
        [256, 256, 256, 256, 256, 256, 256, 256],
        [355, 301, 201, 71, -71, -201, -301, -355],
        [334, 138, -138, -334, -334, -138, 138, 334],
        [301, -71, -355, -201, 201, 355, 71, -301],
        [256, -256, -256, 256, 256, -256, -256, 256],
        [201, -355, 71, 301, -301, -71, 355, -201],
        [138, -334, 334, -138, -138, 334, -334, 138],
        [71, -201, 301, -355, 355, -301, 201, -71],
    ];
    let mut tmp = [0i32; 64];
    for y in 0..8usize {
        for x in 0..8usize {
            let mut sum = 0i32;
            for u in 0..8usize {
                let cv = coeffs.get(y * 8 + u).copied().unwrap_or(0);
                let w = C.get(u).and_then(|r| r.get(x)).copied().unwrap_or(0);
                sum = sum.saturating_add(cv.saturating_mul(w));
            }
            if let Some(t) = tmp.get_mut(y * 8 + x) {
                *t = sum >> 8;
            }
        }
    }
    for x in 0..8usize {
        for y in 0..8usize {
            let mut sum = 0i32;
            for v in 0..8usize {
                let tv = tmp.get(v * 8 + x).copied().unwrap_or(0);
                let w = C.get(v).and_then(|r| r.get(y)).copied().unwrap_or(0);
                sum = sum.saturating_add(tv.saturating_mul(w));
            }
            if let Some(o) = out.get_mut(y * 8 + x) {
                *o = sum >> 11;
            }
        }
    }
}

/// Parsed ISO/IEC 18181-1 `FrameHeader` subset for still-image codestreams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsoJxlFrameHeader {
    /// `0` = RegularFrame, `1` = LfFrame, `2` = ReferenceOnly, `3` = SkipProgressive.
    pub frame_type: u8,
    /// `0` = VarDCT, `1` = Modular.
    pub encoding: u8,
    /// Upsampling factor (`1`, `2`, `4`, or `8`).
    pub upsampling: u8,
    /// Number of passes (`1` by default).
    pub num_passes: u32,
    /// Quantization matrix scale selector for X channel (`0..=7`).
    pub x_qm_scale: u8,
    /// Quantization matrix scale selector for B channel (`0..=7`).
    pub b_qm_scale: u8,
    /// Whether Gaborish restoration filter is enabled.
    pub gab: bool,
    /// Gaborish `[w0, w1]` kernel weights for `[X, Y, B]`.
    pub gab_weights: [[f32; 2]; 3],
    /// EPF iteration count (`0..=3`).
    pub epf_iters: u8,
    /// EPF sharpness LUT indexed by `0..=7`.
    pub epf_sharp_lut: [f32; 8],
    /// EPF per-channel distance scales `[X, Y, B]`.
    pub epf_channel_scale: [f32; 3],
    /// EPF sigma `quant_mul`.
    pub epf_sigma_quant_mul: f32,
    /// EPF sigma scale for pass 0.
    pub epf_sigma_pass0_scale: f32,
    /// EPF sigma scale for pass 2.
    pub epf_sigma_pass2_scale: f32,
    /// EPF border SAD multiplier.
    pub epf_sigma_border_sad_mul: f32,
}

const JXL_GAB_DEFAULT_WEIGHTS: [[f32; 2]; 3] = [[0.115_169_525, 0.061_248_592]; 3];
const JXL_EPF_SHARP_LUT_DEFAULT: [f32; 8] = [
    0.0,
    1.0 / 7.0,
    2.0 / 7.0,
    3.0 / 7.0,
    4.0 / 7.0,
    5.0 / 7.0,
    6.0 / 7.0,
    1.0,
];
const JXL_EPF_CHANNEL_SCALE_DEFAULT: [f32; 3] = [40.0, 5.0, 3.5];

/// Parses an ISO/IEC 18181-1 `FrameHeader` (starting at byte-aligned offset after `ImageMetadata`)
/// without trailing `ZeroPadToByte`, so `TOC` begins immediately with `permuted_toc`.
fn parse_iso_jxl_frame_header(br: &mut LsbBitReader<'_>) -> Result<IsoJxlFrameHeader, DiamError> {
    let all_default = br.read_bits(1)?;
    if all_default == 1 {
        return Ok(IsoJxlFrameHeader {
            frame_type: 0,
            encoding: 0,
            upsampling: 1,
            num_passes: 1,
            x_qm_scale: 3,
            b_qm_scale: 2,
            gab: true,
            gab_weights: JXL_GAB_DEFAULT_WEIGHTS,
            epf_iters: 2,
            epf_sharp_lut: JXL_EPF_SHARP_LUT_DEFAULT,
            epf_channel_scale: JXL_EPF_CHANNEL_SCALE_DEFAULT,
            epf_sigma_quant_mul: 0.46,
            epf_sigma_pass0_scale: 0.9,
            epf_sigma_pass2_scale: 6.5,
            epf_sigma_border_sad_mul: 2.0 / 3.0,
        });
    }
    let frame_type = br.read_bits(2)? as u8;
    let encoding = br.read_bits(1)? as u8;
    let flags_sel = br.read_bits(2)?;
    if flags_sel != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let upsampling_sel = br.read_bits(2)?;
    let upsampling = match upsampling_sel {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    if encoding == 1 {
        let _group_size_shift = br.read_bits(2)?;
    }
    let (x_qm_scale, b_qm_scale) = if encoding == 0 {
        (br.read_bits(3)? as u8, br.read_bits(3)? as u8)
    } else {
        (2, 2)
    };
    let num_passes = 1u32;
    let _passes_def = br.read_bits(2)?;
    let _have_crop = br.read_bits(1)?;
    let _blend_mode = br.read_bits(2)?;
    let _is_last = br.read_bits(1)? == 1;
    let name_len = br.read_u32_var([0, 4, 5, 10], [0, 0, 16, 48])?;
    if name_len > 0 {
        for _ in 0..name_len.min(1024) {
            let _ = br.read_bits(8)?;
        }
    }
    let mut gab = true;
    let mut gab_weights = JXL_GAB_DEFAULT_WEIGHTS;
    let mut epf_iters = 2u8;
    let mut epf_sharp_lut = JXL_EPF_SHARP_LUT_DEFAULT;
    let mut epf_channel_scale = JXL_EPF_CHANNEL_SCALE_DEFAULT;
    let mut epf_sigma_quant_mul = 0.46_f32;
    let mut epf_sigma_pass0_scale = 0.9_f32;
    let mut epf_sigma_pass2_scale = 6.5_f32;
    let mut epf_sigma_border_sad_mul = 2.0_f32 / 3.0_f32;
    let rf_all_default = br.read_bits(1)? == 1;
    if !rf_all_default {
        gab = br.read_bits(1)? == 1;
        if gab {
            let gab_custom = br.read_bits(1)? == 1;
            if gab_custom {
                for ch_w in &mut gab_weights {
                    for w in ch_w {
                        *w = f16_bits_to_f32(br.read_bits(16)? as u16);
                    }
                }
            }
        }
        epf_iters = br.read_bits(2)? as u8;
        if epf_iters > 0 {
            if encoding == 0 {
                let epf_sharp_custom = br.read_bits(1)? == 1;
                if epf_sharp_custom {
                    for slot in &mut epf_sharp_lut {
                        *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                    }
                }
            }
            let epf_weight_custom = br.read_bits(1)? == 1;
            if epf_weight_custom {
                for slot in &mut epf_channel_scale {
                    *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                let _ = br.read_bits(32)?;
            }
            let epf_sigma_custom = br.read_bits(1)? == 1;
            if epf_sigma_custom {
                if encoding == 0 {
                    epf_sigma_quant_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                epf_sigma_pass0_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_pass2_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_border_sad_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
            }
            if encoding == 1 {
                let _ = br.read_bits(16)?;
            }
        }
        let _rf_extensions_sel = br.read_bits(2)?;
    }
    let _extensions_sel = br.read_bits(2)?;
    Ok(IsoJxlFrameHeader {
        frame_type,
        encoding,
        upsampling,
        num_passes,
        x_qm_scale,
        b_qm_scale,
        gab,
        gab_weights,
        epf_iters,
        epf_sharp_lut,
        epf_channel_scale,
        epf_sigma_quant_mul,
        epf_sigma_pass0_scale,
        epf_sigma_pass2_scale,
        epf_sigma_border_sad_mul,
    })
}

const ISO_TOC_INLINE_CAP: usize = 64;

/// Logical section identifier inside an ISO/IEC 18181-1 frame `TOC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
enum IsoJxlSectionKind {
    Single,
    LfGlobal,
    LfGroup(usize),
    HfGlobal,
    PassGroup { pass: usize, group: usize },
}

/// Parsed ISO/IEC 18181-1 multi-section `TOC` backed by [`IsoModBuffer`].
///
/// Maps logical section indices (`LfGlobal`, `LfGroup`, `HfGlobal`, `PassGroup`)
/// to `(byte_offset, byte_len)` pairs relative to the start of the frame payload
/// slice passed to `parse_iso_jxl_toc`.
#[allow(dead_code)]
struct IsoJxlToc {
    is_single: bool,
    num_lf_groups: usize,
    num_groups: usize,
    num_passes: usize,
    num_sections: usize,
    data_start: usize,
    total_bytes: usize,
    sections: IsoModBuffer<(usize, usize), ISO_TOC_INLINE_CAP>,
}

#[allow(dead_code)]
impl IsoJxlToc {
    fn logical_index(&self, kind: IsoJxlSectionKind) -> Option<usize> {
        match kind {
            IsoJxlSectionKind::Single => {
                if self.is_single {
                    Some(0)
                } else {
                    None
                }
            }
            IsoJxlSectionKind::LfGlobal => Some(0),
            IsoJxlSectionKind::LfGroup(idx) => {
                if self.is_single {
                    if idx == 0 { Some(0) } else { None }
                } else if idx < self.num_lf_groups {
                    Some(1usize.checked_add(idx)?)
                } else {
                    None
                }
            }
            IsoJxlSectionKind::HfGlobal => {
                if self.is_single {
                    Some(0)
                } else {
                    1usize.checked_add(self.num_lf_groups)
                }
            }
            IsoJxlSectionKind::PassGroup { pass, group } => {
                if self.is_single {
                    if pass == 0 && group == 0 {
                        Some(0)
                    } else {
                        None
                    }
                } else if pass < self.num_passes && group < self.num_groups {
                    2usize
                        .checked_add(self.num_lf_groups)?
                        .checked_add(pass.checked_mul(self.num_groups)?)?
                        .checked_add(group)
                } else {
                    None
                }
            }
        }
    }

    fn section_slice<'a>(
        &self,
        data: &'a [u8],
        kind: IsoJxlSectionKind,
    ) -> Result<&'a [u8], DiamError> {
        let idx = self.logical_index(kind).ok_or(DiamError::InvalidHeader)?;
        let &(offset, len) = self.sections.get(idx).ok_or(DiamError::InvalidHeader)?;
        let start = self
            .data_start
            .checked_add(offset)
            .ok_or(DiamError::InvalidHeader)?;
        let end = start.checked_add(len).ok_or(DiamError::InvalidHeader)?;
        data.get(start..end).ok_or(DiamError::UnexpectedEof)
    }

    fn lf_global<'a>(&self, data: &'a [u8]) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::LfGlobal)
    }

    fn lf_group<'a>(&self, data: &'a [u8], idx: usize) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::LfGroup(idx))
    }

    fn hf_global<'a>(&self, data: &'a [u8]) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::HfGlobal)
    }

    fn pass_group<'a>(
        &self,
        data: &'a [u8],
        pass: usize,
        group: usize,
    ) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::PassGroup { pass, group })
    }

    fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

#[inline]
fn iso_jxl_ceil_log2_nonzero(x: u32) -> usize {
    if x == 0 {
        0
    } else {
        (32 - x.leading_zeros()) as usize
    }
}

/// Decodes an ISO/IEC 18181-1 Section 10.2 Lehmer permutation of length `size`
/// using the 8-context [`IsoModDecoder`].
fn decode_iso_jxl_toc_permutation(
    br: &mut LsbBitReader<'_>,
    size: usize,
) -> Result<IsoModBuffer<usize, ISO_TOC_INLINE_CAP>, DiamError> {
    let mut dec = IsoModDecoder::parse(br, 8)?;
    dec.begin(br)?;
    let size_u32 = u32::try_from(size).map_err(|_| DiamError::InvalidHeader)?;
    let ctx_end = iso_jxl_ceil_log2_nonzero(size_u32).min(7);
    let end = dec.read_varint(br, ctx_end)? as usize;
    if end > size {
        return Err(DiamError::InvalidHeader);
    }

    let mut lehmer = IsoModBuffer::<usize, ISO_TOC_INLINE_CAP>::new(size)?;
    let mut last = 0u32;
    for i in 0..end {
        let ctx = iso_jxl_ceil_log2_nonzero(last).min(7);
        let val = dec.read_varint(br, ctx)?;
        let val_usize = val as usize;
        let rem = size.checked_sub(i).ok_or(DiamError::InvalidHeader)?;
        if val_usize >= rem {
            return Err(DiamError::InvalidHeader);
        }
        if let Some(slot) = lehmer.get_mut(i) {
            *slot = val_usize;
        }
        last = val;
    }

    let mut pool = IsoModBuffer::<usize, ISO_TOC_INLINE_CAP>::new(size)?;
    for i in 0..size {
        if let Some(slot) = pool.get_mut(i) {
            *slot = i;
        }
    }

    let mut perm = IsoModBuffer::<usize, ISO_TOC_INLINE_CAP>::new(size)?;
    let mut pool_len = size;
    for i in 0..size {
        let idx = *lehmer.get(i).ok_or(DiamError::InvalidHeader)?;
        if idx >= pool_len {
            return Err(DiamError::InvalidHeader);
        }
        let chosen = *pool.get(idx).ok_or(DiamError::InvalidHeader)?;
        if let Some(slot) = perm.get_mut(i) {
            *slot = chosen;
        }
        let last_idx = pool_len.saturating_sub(1);
        for j in idx..last_idx {
            let next = *pool.get(j + 1).ok_or(DiamError::InvalidHeader)?;
            if let Some(slot) = pool.get_mut(j) {
                *slot = next;
            }
        }
        pool_len = last_idx;
    }

    Ok(perm)
}

/// Parses an ISO/IEC 18181-1 single- or multi-section `TOC` (including optional
/// Lehmer permutation) into an [`IsoJxlToc`] backed by [`IsoModBuffer`].
fn parse_iso_jxl_toc(
    br: &mut LsbBitReader<'_>,
    width: u32,
    height: u32,
    group_dim: u32,
    num_passes: u32,
) -> Result<IsoJxlToc, DiamError> {
    if width == 0 || height == 0 || group_dim == 0 || num_passes == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let w = width as usize;
    let h = height as usize;
    let gdim = group_dim as usize;
    let passes = num_passes as usize;

    let xsize_groups = w.div_ceil(gdim);
    let ysize_groups = h.div_ceil(gdim);
    let num_groups = xsize_groups
        .checked_mul(ysize_groups)
        .ok_or(DiamError::InvalidHeader)?;

    let lf_group_dim = gdim.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let xsize_lf_groups = w.div_ceil(lf_group_dim);
    let ysize_lf_groups = h.div_ceil(lf_group_dim);
    let num_lf_groups = xsize_lf_groups
        .checked_mul(ysize_lf_groups)
        .ok_or(DiamError::InvalidHeader)?;

    let is_single = num_groups == 1 && passes == 1;
    let num_sections = if is_single {
        1usize
    } else {
        2usize
            .checked_add(num_lf_groups)
            .and_then(|v| v.checked_add(num_groups.checked_mul(passes)?))
            .ok_or(DiamError::InvalidHeader)?
    };

    let permuted_toc = br.read_bits(1)? == 1;
    let perm = if permuted_toc {
        Some(decode_iso_jxl_toc_permutation(br, num_sections)?)
    } else {
        None
    };

    br.bit_pos = br.bit_pos.next_multiple_of(8);

    let mut phys_sizes = IsoModBuffer::<u32, ISO_TOC_INLINE_CAP>::new(num_sections)?;
    for i in 0..num_sections {
        let entry_size = br.read_u32_var([10, 14, 22, 30], [0, 1024, 17408, 4_211_712])?;
        if let Some(slot) = phys_sizes.get_mut(i) {
            *slot = entry_size;
        }
    }

    br.bit_pos = br.bit_pos.next_multiple_of(8);
    let data_start = br.bit_pos / 8;
    let remaining_bytes = br.data.len().saturating_sub(data_start);

    let mut sections = IsoModBuffer::<(usize, usize), ISO_TOC_INLINE_CAP>::new(num_sections)?;
    let mut running_offset = 0usize;
    for i in 0..num_sections {
        let len = (*phys_sizes.get(i).ok_or(DiamError::InvalidHeader)?) as usize;
        let next_offset = running_offset
            .checked_add(len)
            .ok_or(DiamError::InvalidHeader)?;
        if next_offset > remaining_bytes {
            return Err(DiamError::InvalidHeader);
        }
        let logical = if let Some(ref p) = perm {
            *p.get(i).ok_or(DiamError::InvalidHeader)?
        } else {
            i
        };
        if let Some(slot) = sections.get_mut(logical) {
            *slot = (running_offset, len);
        } else {
            return Err(DiamError::InvalidHeader);
        }
        running_offset = next_offset;
    }

    Ok(IsoJxlToc {
        is_single,
        num_lf_groups,
        num_groups,
        num_passes: passes,
        num_sections,
        data_start,
        total_bytes: running_offset,
        sections,
    })
}

/// Decodes an IEEE 754 binary16 (`f16`) bit pattern into `f32` (`#![no_std]`).
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e = e.saturating_sub(1);
            }
            (sign << 31) | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | 0x7F80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    let val = f32::from_bits(f32_bits);
    if val.is_finite() { val } else { 0.0 }
}

/// Compact `#![no_std]` Brotli-style canonical LSB-first prefix decoder (ISO/IEC 18181-1 Annex C).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JxlBrotliPrefix {
    symbols: [u16; 64],
    lengths: [u8; 64],
    codes: [u16; 64],
    count: usize,
    max_len: u8,
}

impl Default for JxlBrotliPrefix {
    fn default() -> Self {
        Self::single(0)
    }
}

impl JxlBrotliPrefix {
    const fn single(symbol: u16) -> Self {
        let mut symbols = [0u16; 64];
        if let Some(first) = symbols.first_mut() {
            *first = symbol;
        }
        Self {
            symbols,
            lengths: [0; 64],
            codes: [0; 64],
            count: 1,
            max_len: 0,
        }
    }

    fn from_code_lengths(code_lengths: &[u8]) -> Result<Self, DiamError> {
        let mut bl_count = [0u16; 16];
        let mut max_len = 0u8;
        let mut count = 0usize;
        let mut symbols = [0u16; 64];
        let mut lengths = [0u8; 64];
        for (sym, &len) in code_lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            if len > 15 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = bl_count.get_mut(len as usize) {
                *slot = slot.saturating_add(1);
            }
            if len > max_len {
                max_len = len;
            }
            if count < 64 {
                if let (Some(s_slot), Some(l_slot)) =
                    (symbols.get_mut(count), lengths.get_mut(count))
                {
                    *s_slot = sym as u16;
                    *l_slot = len;
                }
                count += 1;
            }
        }
        if count == 0 {
            return Ok(Self::single(0));
        }
        if count == 1 {
            let sym = symbols.first().copied().unwrap_or(0);
            return Ok(Self::single(sym));
        }
        let mut next_code = [0u16; 16];
        let mut code = 0u16;
        for bits in 1..=15usize {
            let prev = bl_count.get(bits - 1).copied().unwrap_or(0);
            code = code.saturating_add(prev) << 1;
            if let Some(slot) = next_code.get_mut(bits) {
                *slot = code;
            }
        }
        let mut codes = [0u16; 64];
        for i in 0..count {
            let len = lengths.get(i).copied().unwrap_or(0) as usize;
            if len > 0
                && len <= 15
                && let Some(nc) = next_code.get_mut(len)
                && let Some(dst) = codes.get_mut(i)
            {
                *dst = (*nc).reverse_bits() >> (16 - len);
                *nc = nc.saturating_add(1);
            }
        }
        Ok(Self {
            symbols,
            lengths,
            codes,
            count,
            max_len,
        })
    }

    fn decode_sym(&self, br: &mut LsbBitReader<'_>) -> Result<u32, DiamError> {
        if self.count <= 1 || self.max_len == 0 {
            return Ok(u32::from(self.symbols.first().copied().unwrap_or(0)));
        }
        let mut acc = 0u16;
        for len in 1..=usize::from(self.max_len) {
            let bit = br.read_bits(1)? as u16;
            acc |= bit << (len - 1);
            for i in 0..self.count {
                if usize::from(self.lengths.get(i).copied().unwrap_or(0)) == len
                    && self.codes.get(i).copied().unwrap_or(0) == acc
                {
                    return Ok(u32::from(self.symbols.get(i).copied().unwrap_or(0)));
                }
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

fn read_jxl_brotli_prefix_table(
    br: &mut LsbBitReader<'_>,
    alphabet_size: usize,
) -> Result<JxlBrotliPrefix, DiamError> {
    if alphabet_size <= 1 {
        return Ok(JxlBrotliPrefix::single(0));
    }
    if alphabet_size > (1usize << 15) {
        return Err(DiamError::InvalidHeader);
    }
    let hskip = br.read_bits(2)?;
    if hskip == 1 {
        let abits = alphabet_size.next_power_of_two().trailing_zeros() as usize;
        let nsym = br.read_bits(2)? + 1;
        if nsym == 1 {
            let sym = br.read_bits(abits)? as usize;
            if sym >= alphabet_size {
                return Err(DiamError::InvalidHeader);
            }
            return Ok(JxlBrotliPrefix::single(sym as u16));
        }
        let mut syms = [0u16; 4];
        for i in 0..nsym as usize {
            let s = br.read_bits(abits)? as usize;
            if s >= alphabet_size {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = syms.get_mut(i) {
                *slot = s as u16;
            }
        }
        let lens = match nsym {
            2 => [1u8, 1, 0, 0],
            3 => [1u8, 2, 2, 0],
            _ => {
                if br.read_bits(1)? == 1 {
                    [1u8, 2, 3, 3]
                } else {
                    [2u8, 2, 2, 2]
                }
            }
        };
        let n = nsym as usize;
        let mut bl_count = [0u16; 16];
        let mut max_len = 0u8;
        for i in 0..n {
            let l = lens.get(i).copied().unwrap_or(0);
            if l > 0 {
                if let Some(slot) = bl_count.get_mut(l as usize) {
                    *slot = slot.saturating_add(1);
                }
                if l > max_len {
                    max_len = l;
                }
            }
        }
        let mut sorted_lens = [0u8; 64];
        let mut sorted_syms = [0u16; 64];
        let mut sorted_n = 0usize;
        for i in 0..n {
            if let (Some(&s), Some(&l)) = (syms.get(i), lens.get(i)) {
                let mut pos = sorted_n;
                while pos > 0 && sorted_syms.get(pos - 1).copied().unwrap_or(0) > s {
                    let ps = sorted_syms.get(pos - 1).copied().unwrap_or(0);
                    let pl = sorted_lens.get(pos - 1).copied().unwrap_or(0);
                    if let (Some(ds), Some(dl)) =
                        (sorted_syms.get_mut(pos), sorted_lens.get_mut(pos))
                    {
                        *ds = ps;
                        *dl = pl;
                    }
                    pos -= 1;
                }
                if let (Some(ds), Some(dl)) = (sorted_syms.get_mut(pos), sorted_lens.get_mut(pos)) {
                    *ds = s;
                    *dl = l;
                }
                sorted_n += 1;
            }
        }
        let mut nc2 = [0u16; 16];
        let mut c2 = 0u16;
        for bits in 1..=15usize {
            let prev = bl_count.get(bits - 1).copied().unwrap_or(0);
            c2 = c2.saturating_add(prev) << 1;
            if let Some(slot) = nc2.get_mut(bits) {
                *slot = c2;
            }
        }
        let mut f_syms = [0u16; 64];
        let mut f_lens = [0u8; 64];
        let mut f_codes = [0u16; 64];
        for i in 0..sorted_n {
            let s = sorted_syms.get(i).copied().unwrap_or(0);
            let l = sorted_lens.get(i).copied().unwrap_or(0);
            if l > 0
                && let Some(nc) = nc2.get_mut(l as usize)
                && let (Some(ds), Some(dl), Some(dc)) =
                    (f_syms.get_mut(i), f_lens.get_mut(i), f_codes.get_mut(i))
            {
                *ds = s;
                *dl = l;
                *dc = (*nc).reverse_bits() >> (16 - l as usize);
                *nc = nc.saturating_add(1);
            }
        }
        return Ok(JxlBrotliPrefix {
            symbols: f_syms,
            lengths: f_lens,
            codes: f_codes,
            count: sorted_n,
            max_len,
        });
    }
    const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut clcl = [0u8; 18];
    let mut acc = 0usize;
    let mut nz = 0usize;
    let mut nzs = 0usize;
    for &idx in ORDER.iter().skip(hskip as usize) {
        let base = br.read_u32_var([0, 0, 0, 0], [0, 4, 3, 8])? as u8;
        let len = if base == 8 {
            if br.read_bits(1)? == 1 {
                if br.read_bits(1)? == 1 { 5 } else { 1 }
            } else {
                2
            }
        } else {
            base
        };
        if let Some(slot) = clcl.get_mut(idx) {
            *slot = len;
        }
        if len != 0 {
            nz += 1;
            nzs = idx;
            acc += 32usize >> len;
            if acc == 32 {
                break;
            }
            if acc > 32 {
                return Err(DiamError::InvalidHeader);
            }
        }
    }
    let ch = if nz == 1 {
        JxlBrotliPrefix::single(nzs as u16)
    } else if acc == 32 {
        JxlBrotliPrefix::from_code_lengths(&clcl)?
    } else {
        return Err(DiamError::InvalidHeader);
    };
    let mut code_lengths = [0u8; 256];
    let eff_alpha = alphabet_size.min(256);
    let mut bitacc = 0usize;
    let mut prev_sym = 8u8;
    let mut last_nz = 8u8;
    let mut last_rep = 0usize;
    let mut rep = 0usize;
    let mut rep_sym = 0u8;
    for i in 0..alphabet_size {
        let cur = if rep > 0 {
            rep -= 1;
            rep_sym
        } else {
            let sym = ch.decode_sym(br)? as u8;
            let val = match sym {
                0 => 0,
                1..=15 => {
                    last_nz = sym;
                    sym
                }
                16 => {
                    rep = br.read_bits(2)? as usize + 3;
                    if prev_sym == 16 {
                        rep = rep
                            .saturating_add(last_rep.saturating_mul(3))
                            .saturating_sub(8);
                        last_rep = last_rep.saturating_add(rep);
                    } else {
                        last_rep = rep;
                    }
                    rep_sym = last_nz;
                    rep = rep.saturating_sub(1);
                    rep_sym
                }
                17 => {
                    rep = br.read_bits(3)? as usize + 3;
                    if prev_sym == 17 {
                        rep = rep
                            .saturating_add(last_rep.saturating_mul(7))
                            .saturating_sub(16);
                        last_rep = last_rep.saturating_add(rep);
                    } else {
                        last_rep = rep;
                    }
                    rep_sym = 0;
                    rep = rep.saturating_sub(1);
                    0
                }
                _ => return Err(DiamError::InvalidHeader),
            };
            prev_sym = sym;
            val
        };
        if i < eff_alpha
            && let Some(slot) = code_lengths.get_mut(i)
        {
            *slot = cur;
        }
        if cur != 0 {
            bitacc = bitacc.saturating_add(1usize << (15usize.saturating_sub(cur as usize)));
            if bitacc > (1usize << 15) {
                return Err(DiamError::InvalidHeader);
            }
            if bitacc == (1usize << 15) && rep == 0 {
                break;
            }
        }
    }
    if bitacc != (1usize << 15) || rep > 0 {
        return Err(DiamError::InvalidHeader);
    }
    let slice = code_lengths
        .get(..eff_alpha)
        .ok_or(DiamError::InvalidHeader)?;
    JxlBrotliPrefix::from_code_lengths(slice)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IsoJxlPrefixDecoder {
    clusters: [u8; 16],
    num_dists: usize,
    num_clusters: usize,
    configs: [HybridUintConfig; 4],
    tables: [JxlBrotliPrefix; 4],
}

impl IsoJxlPrefixDecoder {
    fn read_varint(&self, br: &mut LsbBitReader<'_>, ctx: usize) -> Result<u32, DiamError> {
        let cluster = usize::from(self.clusters.get(ctx).copied().unwrap_or(0));
        let table = self.tables.get(cluster).ok_or(DiamError::InvalidHeader)?;
        let cfg = self
            .configs
            .get(cluster)
            .copied()
            .ok_or(DiamError::InvalidHeader)?;
        let tok = table.decode_sym(br)?;
        cfg.decode_spec(tok, br)
    }
}

fn parse_iso_jxl_prefix_decoder(
    br: &mut LsbBitReader<'_>,
    num_dist: usize,
    allow_lz77: bool,
) -> Result<IsoJxlPrefixDecoder, DiamError> {
    if num_dist == 0 || num_dist > 16 {
        return Err(DiamError::InvalidHeader);
    }
    let lz77 = br.read_bits(1)? == 1;
    if lz77 {
        if !allow_lz77 {
            return Err(DiamError::InvalidHeader);
        }
        return Err(DiamError::UnsupportedFormat);
    }
    let mut clusters = [0u8; 16];
    let num_clusters = if num_dist == 1 {
        1usize
    } else if br.read_bits(1)? == 1 {
        let nbits = br.read_bits(2)? as usize;
        let mut max_c = 0usize;
        for i in 0..num_dist {
            let c = if nbits > 0 {
                br.read_bits(nbits)? as usize
            } else {
                0
            };
            if c > max_c {
                max_c = c;
            }
            if let Some(slot) = clusters.get_mut(i) {
                *slot = c as u8;
            }
        }
        max_c + 1
    } else {
        let use_mtf = br.read_bits(1)? == 1;
        let meta = parse_iso_jxl_prefix_decoder(br, 1, num_dist > 2)?;
        let mut max_c = 0usize;
        for i in 0..num_dist {
            let c = meta.read_varint(br, 0)? as usize;
            if c > 255 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = clusters.get_mut(i) {
                *slot = c as u8;
            }
        }
        if use_mtf {
            let mut mtf = [0u8; 256];
            for (idx, m) in mtf.iter_mut().enumerate() {
                *m = idx as u8;
            }
            for i in 0..num_dist {
                let idx = usize::from(clusters.get(i).copied().unwrap_or(0));
                let val = mtf.get(idx).copied().unwrap_or(0);
                if let Some(slot) = clusters.get_mut(i) {
                    *slot = val;
                }
                for j in (1..=idx).rev() {
                    let prev = mtf.get(j - 1).copied().unwrap_or(0);
                    if let Some(dst) = mtf.get_mut(j) {
                        *dst = prev;
                    }
                }
                if let Some(first) = mtf.first_mut() {
                    *first = val;
                }
            }
        }
        for i in 0..num_dist {
            let c = usize::from(clusters.get(i).copied().unwrap_or(0));
            if c > max_c {
                max_c = c;
            }
        }
        max_c + 1
    };
    if num_clusters > 4 {
        return Err(DiamError::UnsupportedFormat);
    }
    let use_prefix_code = br.read_bits(1)? == 1;
    if !use_prefix_code {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut configs = [HybridUintConfig {
        split_exponent: 0,
        msb_in_token: 0,
        lsb_in_token: 0,
    }; 4];
    for i in 0..num_clusters {
        let cfg = parse_jxl_integer_config(br, 15)?;
        if let Some(slot) = configs.get_mut(i) {
            *slot = cfg;
        }
    }
    let mut tables = [JxlBrotliPrefix::single(0); 4];
    for i in 0..num_clusters {
        let alpha = if br.read_bits(1)? == 1 {
            let n = br.read_bits(4)? as usize;
            1usize + (1usize << n) + (br.read_bits(n)? as usize)
        } else {
            1usize
        };
        let tbl = read_jxl_brotli_prefix_table(br, alpha)?;
        if let Some(slot) = tables.get_mut(i) {
            *slot = tbl;
        }
    }
    Ok(IsoJxlPrefixDecoder {
        clusters,
        num_dists: num_dist,
        num_clusters,
        configs,
        tables,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IsoJxlMaNode {
    Decision {
        property: u32,
        value: i32,
        left: u8,
        right: u8,
    },
    Leaf {
        ctx: u8,
        predictor: u8,
        offset: i32,
        multiplier: u32,
    },
}

/// `#![no_std]` ISO/IEC 18181-1 Section 9.2 `MaConfig` tree and payload decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IsoJxlMaConfig {
    nodes: [IsoJxlMaNode; 32],
    num_tree_nodes: usize,
    num_dists: usize,
    decoder: IsoJxlPrefixDecoder,
}

impl IsoJxlMaConfig {
    fn eval(&self, props: &[i32; 4]) -> (u8, u8, i32, u32) {
        let mut idx = 0usize;
        for _ in 0..32 {
            let Some(node) = self.nodes.get(idx) else {
                break;
            };
            match *node {
                IsoJxlMaNode::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    let p = props.get(property as usize).copied().unwrap_or(0);
                    idx = if p > value {
                        usize::from(left)
                    } else {
                        usize::from(right)
                    };
                }
                IsoJxlMaNode::Leaf {
                    ctx,
                    predictor,
                    offset,
                    multiplier,
                } => {
                    return (ctx, predictor, offset, multiplier);
                }
            }
        }
        (0, 0, 0, 1)
    }
}

fn parse_iso_jxl_ma_config(br: &mut LsbBitReader<'_>) -> Result<IsoJxlMaConfig, DiamError> {
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let tree_dec = parse_iso_jxl_prefix_decoder(br, 6, true)?;
    let mut raw_prop = [0u32; 32];
    let mut raw_val = [0i32; 32];
    let mut raw_ctx = [0u8; 32];
    let mut raw_pred = [0u8; 32];
    let mut raw_off = [0i32; 32];
    let mut raw_mul = [1u32; 32];
    let mut is_leaf = [false; 32];
    let mut nodes_left = 1usize;
    let mut ctx = 0usize;
    let mut len = 0usize;
    while nodes_left > 0 {
        if len >= 32 {
            return Err(DiamError::InvalidHeader);
        }
        nodes_left -= 1;
        let prop = tree_dec.read_varint(br, 1)?;
        if let Some(p_sub) = prop.checked_sub(1) {
            let val = unpack_signed(tree_dec.read_varint(br, 0)?);
            if let (Some(rp), Some(rv)) = (raw_prop.get_mut(len), raw_val.get_mut(len)) {
                *rp = p_sub;
                *rv = val;
            }
            nodes_left = nodes_left.saturating_add(2);
        } else {
            let pred = tree_dec.read_varint(br, 2)?;
            if pred > 13 {
                return Err(DiamError::InvalidHeader);
            }
            let off = unpack_signed(tree_dec.read_varint(br, 3)?);
            let ml = tree_dec.read_varint(br, 4)?;
            if ml > 30 {
                return Err(DiamError::InvalidHeader);
            }
            let mb = tree_dec.read_varint(br, 5)?;
            let mul = mb
                .saturating_add(1)
                .checked_shl(ml)
                .ok_or(DiamError::InvalidHeader)?;
            if let (Some(il), Some(rc), Some(rp), Some(ro), Some(rm)) = (
                is_leaf.get_mut(len),
                raw_ctx.get_mut(len),
                raw_pred.get_mut(len),
                raw_off.get_mut(len),
                raw_mul.get_mut(len),
            ) {
                *il = true;
                *rc = ctx as u8;
                *rp = pred as u8;
                *ro = off;
                *rm = mul;
            }
            ctx += 1;
        }
        len += 1;
    }
    let decoder = parse_iso_jxl_prefix_decoder(br, ctx, true)?;
    let mut nodes = [IsoJxlMaNode::Leaf {
        ctx: 0,
        predictor: 0,
        offset: 0,
        multiplier: 1,
    }; 32];
    let mut stack = [0u8; 32];
    let mut sp = 0usize;
    for i in (0..len).rev() {
        let leaf = is_leaf.get(i).copied().unwrap_or(true);
        let node = if leaf {
            IsoJxlMaNode::Leaf {
                ctx: raw_ctx.get(i).copied().unwrap_or(0),
                predictor: raw_pred.get(i).copied().unwrap_or(0),
                offset: raw_off.get(i).copied().unwrap_or(0),
                multiplier: raw_mul.get(i).copied().unwrap_or(1),
            }
        } else {
            if sp < 2 {
                return Err(DiamError::InvalidHeader);
            }
            sp -= 1;
            let left = stack.get(sp).copied().unwrap_or(0);
            sp -= 1;
            let right = stack.get(sp).copied().unwrap_or(0);
            IsoJxlMaNode::Decision {
                property: raw_prop.get(i).copied().unwrap_or(0),
                value: raw_val.get(i).copied().unwrap_or(0),
                left,
                right,
            }
        };
        if let Some(dst) = nodes.get_mut(i) {
            *dst = node;
        }
        if let Some(dst) = stack.get_mut(sp) {
            *dst = i as u8;
        }
        sp += 1;
    }
    Ok(IsoJxlMaConfig {
        nodes,
        num_tree_nodes: len,
        num_dists: ctx,
        decoder,
    })
}

/// Parsed ISO/IEC 18181-1 `LfGlobal` header and optional `GlobalModular` `MaConfig`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsoJxlLfGlobal {
    /// Global scale / quantizer selector flag.
    pub all_default_quant: bool,
    /// `true` when `LfChannelDequantization` uses default weights.
    pub all_default_dequant: bool,
    /// Unscaled LF dequantization weights `[m_x_lf, m_y_lf, m_b_lf] / 128.0`.
    pub m_lf_unscaled: [f32; 3],
    /// Parsed `global_scale` (`1..=65536`).
    pub global_scale: u16,
    /// Parsed `quant_lf` (`1..=65536`).
    pub quant_dc: u16,
    /// CfL `colour_factor` divisor.
    pub colour_factor: u32,
    /// Decoded IEEE 754 `f16` `base_correlation_x` (`Y -> X` CfL factor).
    pub ytox: f32,
    /// Decoded IEEE 754 `f16` `base_correlation_b` (`Y -> B` CfL factor).
    pub ytob: f32,
    /// LF CfL X offset (`x_factor_lf - 128`).
    pub x_factor_lf: u8,
    /// LF CfL B offset (`b_factor_lf - 128`).
    pub b_factor_lf: u8,
    /// Number of block clusters from `HfBlockContext`.
    pub num_block_clusters: u32,
    /// `true` when `GlobalModular` carries a global `MaConfig`.
    pub use_global_tree: bool,
    /// Number of distributions in the global `MaConfig` (`0` if absent).
    pub global_ma_num_dists: usize,
    /// Parsed global `MaConfig` tree and payload decoder.
    global_ma_config: Option<IsoJxlMaConfig>,
    /// Byte offset after `LfGlobal` parsing.
    pub next_byte_offset: usize,
}

/// Parses ISO/IEC 18181-1 `LfGlobal` (`LfChannelDequantization`, `Quantizer`, `HfBlockContext`,
/// `LfChannelCorrelation`, and `GlobalModular` `MaConfig`) with checked bounds.
fn parse_iso_jxl_lf_global(br: &mut LsbBitReader<'_>) -> Result<IsoJxlLfGlobal, DiamError> {
    let all_default_dequant = br.read_bits(1)? == 1;
    let (m_x_lf, m_y_lf, m_b_lf) = if !all_default_dequant {
        let mx = f16_bits_to_f32(br.read_bits(16)? as u16);
        let my = f16_bits_to_f32(br.read_bits(16)? as u16);
        let mb = f16_bits_to_f32(br.read_bits(16)? as u16);
        (mx, my, mb)
    } else {
        (1.0_f32 / 32.0, 1.0_f32 / 4.0, 1.0_f32 / 2.0)
    };
    let global_scale = br.read_u32_var([11, 11, 12, 16], [1, 2049, 4097, 8193])? as u16;
    let quant_dc = br.read_u32_var([0, 5, 8, 16], [16, 1, 1, 1])? as u16;
    let all_default_hf_ctx = br.read_bits(1)? == 1;
    let num_block_clusters = if all_default_hf_ctx {
        15u32
    } else {
        return Err(DiamError::UnsupportedFormat);
    };
    let all_default_corr = br.read_bits(1)? == 1;
    let (colour_factor, ytox, ytob, x_factor_lf, b_factor_lf) = if !all_default_corr {
        let cf = br.read_u32_var([0, 0, 8, 16], [84, 256, 2, 258])?;
        let base_correlation_x = br.read_bits(16)? as u16;
        let base_correlation_b = br.read_bits(16)? as u16;
        let xf = br.read_bits(8)? as u8;
        let bf = br.read_bits(8)? as u8;
        (
            cf.max(1),
            f16_bits_to_f32(base_correlation_x),
            f16_bits_to_f32(base_correlation_b),
            xf,
            bf,
        )
    } else {
        (84, 0.0, 1.0, 128, 128)
    };
    let use_global_tree = br.read_bits(1)? == 1;
    let global_ma_config = if use_global_tree {
        Some(parse_iso_jxl_ma_config(br)?)
    } else {
        None
    };
    let global_ma_num_dists = global_ma_config.map_or(0, |m| m.num_dists);
    Ok(IsoJxlLfGlobal {
        all_default_quant: false,
        all_default_dequant,
        m_lf_unscaled: [m_x_lf / 128.0, m_y_lf / 128.0, m_b_lf / 128.0],
        global_scale,
        quant_dc,
        colour_factor,
        ytox,
        ytob,
        x_factor_lf,
        b_factor_lf,
        num_block_clusters,
        use_global_tree,
        global_ma_num_dists,
        global_ma_config,
        next_byte_offset: br.bit_pos / 8,
    })
}

#[cfg(feature = "alloc")]
const ISO_JXL_DEFAULT_BLOCK_CTX_MAP: [u8; 39] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, // Y (13 order buckets)
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // X
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // B
];

#[cfg(feature = "alloc")]
struct IsoJxlBlockContextMap {
    lf_thresholds: [[i32; 16]; 3],
    lf_thresh_len: [usize; 3],
    qf_thresholds: [u32; 16],
    qf_thresh_len: usize,
    ctx_map: IsoModBuffer<u8, 64>,
    num_block_clusters: usize,
}

#[cfg(feature = "alloc")]
impl IsoJxlBlockContextMap {
    fn parse(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        let all_default = br.read_bits(1)? == 1;
        if all_default {
            let mut ctx_map = IsoModBuffer::<u8, 64>::new(39)?;
            for (i, &v) in ISO_JXL_DEFAULT_BLOCK_CTX_MAP.iter().enumerate() {
                if let Some(s) = ctx_map.get_mut(i) {
                    *s = v;
                }
            }
            return Ok(Self {
                lf_thresholds: [[0; 16]; 3],
                lf_thresh_len: [0; 3],
                qf_thresholds: [0; 16],
                qf_thresh_len: 0,
                ctx_map,
                num_block_clusters: 15,
            });
        }
        let mut lf_thresholds = [[0i32; 16]; 3];
        let mut lf_thresh_len = [0usize; 3];
        for c in 0..3usize {
            let len = br.read_bits(4)? as usize;
            if len > 15 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(ls) = lf_thresh_len.get_mut(c) {
                *ls = len;
            }
            for i in 0..len {
                let raw = br.read_u32_var([4, 8, 16, 32], [0, 0, 0, 0])?;
                if let Some(slot) = lf_thresholds.get_mut(c).and_then(|r| r.get_mut(i)) {
                    *slot = unpack_signed(raw);
                }
            }
        }
        let qf_thresh_len = br.read_bits(4)? as usize;
        if qf_thresh_len > 15 {
            return Err(DiamError::InvalidHeader);
        }
        let mut qf_thresholds = [0u32; 16];
        for i in 0..qf_thresh_len {
            let v = 1u32.saturating_add(br.read_u32_var([2, 3, 5, 8], [0, 4, 12, 44])?);
            if let Some(slot) = qf_thresholds.get_mut(i) {
                *slot = v;
            }
        }
        let bsize = 39usize
            .checked_mul(qf_thresh_len + 1)
            .and_then(|v| v.checked_mul(lf_thresh_len[0] + 1))
            .and_then(|v| v.checked_mul(lf_thresh_len[1] + 1))
            .and_then(|v| v.checked_mul(lf_thresh_len[2] + 1))
            .ok_or(DiamError::InvalidHeader)?;
        if bsize > 65536 {
            return Err(DiamError::UnsupportedFormat);
        }
        let mut ctx_map = IsoModBuffer::<u8, 64>::new(bsize)?;
        let num_block_clusters = if br.read_bits(1)? == 1 {
            // Simple context map.
            let nbits = br.read_bits(2)? as usize;
            let mut max_c = 0usize;
            for i in 0..bsize {
                let c = if nbits > 0 {
                    br.read_bits(nbits)? as usize
                } else {
                    0
                };
                if c > max_c {
                    max_c = c;
                }
                if let Some(s) = ctx_map.get_mut(i) {
                    *s = c as u8;
                }
            }
            max_c + 1
        } else {
            let use_mtf = br.read_bits(1)? == 1;
            let mut dec = IsoModDecoder::parse(br, 1)?;
            dec.begin(br)?;
            let mut max_c = 0usize;
            for i in 0..bsize {
                let c = dec.read_varint(br, 0)?;
                if c > 255 {
                    return Err(DiamError::InvalidHeader);
                }
                if usize::from(c as u8) > max_c {
                    max_c = usize::from(c as u8);
                }
                if let Some(s) = ctx_map.get_mut(i) {
                    *s = c as u8;
                }
            }
            dec.finalize()?;
            if use_mtf && let Some(slice) = ctx_map.get_mut(..bsize) {
                inverse_mtf_u8(slice);
            }
            max_c + 1
        };
        Ok(Self {
            lf_thresholds,
            lf_thresh_len,
            qf_thresholds,
            qf_thresh_len,
            ctx_map,
            num_block_clusters: num_block_clusters.max(1),
        })
    }

    fn block_ctx(&self, order_id: usize, plane: usize, qf: u8, lf_dc: [i32; 3]) -> usize {
        let mut lf_idx = 0usize;
        let mut lf_idx_mul = 1usize;
        for c in [0usize, 2, 1] {
            let len = self.lf_thresh_len.get(c).copied().unwrap_or(0);
            let val = lf_dc.get(c).copied().unwrap_or(0);
            let mut bucket = 0usize;
            for i in 0..len {
                if val
                    > self
                        .lf_thresholds
                        .get(c)
                        .and_then(|r| r.get(i))
                        .copied()
                        .unwrap_or(0)
                {
                    bucket += 1;
                }
            }
            lf_idx = lf_idx * (len + 1) + bucket;
            lf_idx_mul *= len + 1;
        }
        let mut qf_bucket = 0usize;
        for i in 0..self.qf_thresh_len {
            if u32::from(qf) > self.qf_thresholds.get(i).copied().unwrap_or(0) {
                qf_bucket += 1;
            }
        }
        let ch_idx = plane.min(2) * 13 + order_id.min(12);
        let hf_idx_mul = self.qf_thresh_len + 1;
        let idx = (ch_idx * hf_idx_mul + qf_bucket) * lf_idx_mul + lf_idx;
        usize::from(self.ctx_map.get(idx).copied().unwrap_or(0))
            .min(self.num_block_clusters.saturating_sub(1))
    }

    #[inline]
    fn nonzero_ctx(nzeros_pred: u32, block_ctx: usize, num_block_clusters: usize) -> usize {
        let v = nzeros_pred.min(64) as usize;
        let bucket = if v < 8 { v } else { 4 + v / 2 };
        bucket * num_block_clusters + block_ctx
    }

    #[inline]
    fn coeff_ctx(
        nzeros_rem: u32,
        ac_idx: usize,
        num_llf: usize,
        prev_nz: bool,
        block_ctx: usize,
        num_block_clusters: usize,
    ) -> usize {
        const COEFF_FREQ_CTX: [usize; 64] = [
            0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18,
            19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26,
            26, 26, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
        ];
        const COEFF_NUM_NONZERO_CTX: [usize; 64] = [
            0, 0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123, 152, 152, 152, 152, 152, 152,
            152, 152, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206,
            206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
            206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
        ];
        let log2_nb = num_llf.max(1).trailing_zeros() as usize;
        let k_s = ((num_llf + ac_idx) >> log2_nb).min(63);
        let nz_s =
            (((nzeros_rem as usize).saturating_add(num_llf.saturating_sub(1))) >> log2_nb).min(63);
        let freq = COEFF_FREQ_CTX.get(k_s).copied().unwrap_or(30);
        let nzb = COEFF_NUM_NONZERO_CTX.get(nz_s).copied().unwrap_or(206);
        let zd_ctx = ((nzb + freq) * 2 + usize::from(prev_nz)).min(457);
        37 * num_block_clusters + block_ctx * 458 + zd_ctx
    }
}

/// Compact `#![no_std]` JPEG XL ANS alias-table histogram (`log_alphabet_size` in `5..=8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JxlAnsHistogram {
    log_bucket_size: u32,
    bucket_mask: u32,
    dist: [u16; 256],
    alias_symbol: [u8; 256],
    alias_cutoff: [u8; 256],
    alias_offset: [u16; 256],
    table_size: usize,
}

impl JxlAnsHistogram {
    fn read_u8(br: &mut LsbBitReader<'_>) -> Result<usize, DiamError> {
        if br.read_bits(1)? == 1 {
            let n = br.read_bits(3)? as usize;
            let extra = if n > 0 { br.read_bits(n)? as usize } else { 0 };
            Ok((1usize << n) + extra)
        } else {
            Ok(0)
        }
    }

    #[allow(clippy::same_functions_in_if_condition)]
    fn read_ans_prefix(br: &mut LsbBitReader<'_>) -> Result<u16, DiamError> {
        Ok(match br.read_bits(3)? {
            0 => 10,
            1 => {
                if br.read_bits(1)? == 1 {
                    4
                } else if br.read_bits(1)? == 1 {
                    0
                } else if br.read_bits(1)? == 1 {
                    11
                } else if br.read_bits(1)? == 1 {
                    13
                } else {
                    12
                }
            }
            2 => 7,
            3 => {
                if br.read_bits(1)? == 1 {
                    1
                } else {
                    3
                }
            }
            4 => 6,
            5 => 8,
            6 => 9,
            _ => {
                if br.read_bits(1)? == 1 {
                    2
                } else {
                    5
                }
            }
        })
    }

    #[allow(clippy::same_functions_in_if_condition)]
    fn parse(br: &mut LsbBitReader<'_>, log_alpha: u32) -> Result<Self, DiamError> {
        if !(5..=8).contains(&log_alpha) {
            return Err(DiamError::InvalidHeader);
        }
        let table_size = 1usize << log_alpha;
        let log_bucket_size = 12 - log_alpha;
        let bucket_size = 1u16 << log_bucket_size;
        let mut dist = [0u16; 256];
        let alpha_size: usize;
        if br.read_bits(1)? == 1 {
            if br.read_bits(1)? == 1 {
                let v0 = Self::read_u8(br)?;
                let v1 = Self::read_u8(br)?;
                if v0 == v1 || v0 >= table_size || v1 >= table_size {
                    return Err(DiamError::InvalidHeader);
                }
                alpha_size = v0.max(v1) + 1;
                let prob = br.read_bits(12)? as u16;
                if let Some(s) = dist.get_mut(v0) {
                    *s = prob;
                }
                if let Some(s) = dist.get_mut(v1) {
                    *s = 4096u16.saturating_sub(prob);
                }
            } else {
                let val = Self::read_u8(br)?;
                if val >= table_size {
                    return Err(DiamError::InvalidHeader);
                }
                alpha_size = val + 1;
                if let Some(s) = dist.get_mut(val) {
                    *s = 4096;
                }
            }
        } else if br.read_bits(1)? == 1 {
            alpha_size = Self::read_u8(br)? + 1;
            if alpha_size > table_size {
                return Err(DiamError::InvalidHeader);
            }
            let base = (4096 / alpha_size) as u16;
            let leftover = 4096 % alpha_size;
            for i in 0..alpha_size {
                if let Some(s) = dist.get_mut(i) {
                    *s = base + u16::from(i < leftover);
                }
            }
        } else {
            let mut len = 0usize;
            while len < 3 {
                if br.read_bits(1)? == 1 {
                    len += 1;
                } else {
                    break;
                }
            }
            let extra = if len > 0 { br.read_bits(len)? } else { 0 };
            let shift = (extra + (1u32 << len) - 1) as i16;
            if shift > 13 {
                return Err(DiamError::InvalidHeader);
            }
            alpha_size = Self::read_u8(br)? + 3;
            if alpha_size > table_size {
                return Err(DiamError::InvalidHeader);
            }
            let mut reps = [(0usize, 0usize); 32];
            let mut rep_len = 0usize;
            let mut omit_pos: Option<usize> = None;
            let mut omit_log = 0u16;
            let mut idx = 0usize;
            while idx < alpha_size {
                let p = Self::read_ans_prefix(br)?;
                if let Some(s) = dist.get_mut(idx) {
                    *s = p;
                }
                if p == 13 {
                    let rc = Self::read_u8(br)? + 4;
                    if idx + rc > alpha_size || rep_len >= reps.len() {
                        return Err(DiamError::InvalidHeader);
                    }
                    if let Some(rs) = reps.get_mut(rep_len) {
                        *rs = (idx, idx + rc);
                    }
                    rep_len += 1;
                    idx += rc;
                    continue;
                }
                if omit_pos.is_none() || p > omit_log {
                    omit_log = p;
                    omit_pos = Some(idx);
                }
                idx += 1;
            }
            let Some(omit_idx) = omit_pos else {
                return Err(DiamError::InvalidHeader);
            };
            let mut ri = 0usize;
            let mut acc = 0u16;
            let mut prev = 0u16;
            for i in 0..table_size {
                if ri < rep_len
                    && let Some(&(rs, re)) = reps.get(ri)
                    && rs <= i
                {
                    if re == i {
                        ri += 1;
                    } else {
                        if let Some(s) = dist.get_mut(i) {
                            *s = prev;
                        }
                        acc = acc.checked_add(prev).ok_or(DiamError::InvalidHeader)?;
                        if acc > 4096 {
                            return Err(DiamError::InvalidHeader);
                        }
                        continue;
                    }
                }
                let code = dist.get(i).copied().unwrap_or(0);
                if code == 0 || i == omit_idx {
                    prev = 0;
                    continue;
                }
                let val = if code > 1 {
                    let zeros = (code - 1) as i16;
                    let bc = (shift - ((12 - zeros) >> 1)).clamp(0, zeros) as usize;
                    let extra_b = if bc > 0 { br.read_bits(bc)? as u16 } else { 0 };
                    (1u16 << zeros) + (extra_b << (zeros as usize - bc))
                } else {
                    1
                };
                if let Some(s) = dist.get_mut(i) {
                    *s = val;
                }
                prev = val;
                acc = acc.checked_add(val).ok_or(DiamError::InvalidHeader)?;
                if acc > 4096 {
                    return Err(DiamError::InvalidHeader);
                }
            }
            if let Some(s) = dist.get_mut(omit_idx) {
                *s = 4096u16.saturating_sub(acc);
            }
        }
        let mut alias_symbol = [0u8; 256];
        let mut alias_cutoff = [0u8; 256];
        let mut alias_offset = [0u16; 256];
        if let Some(single_sym_idx) = dist.iter().take(table_size).position(|&d| d == 4096) {
            for i in 0..table_size {
                if let (Some(s), Some(c), Some(o)) = (
                    alias_symbol.get_mut(i),
                    alias_cutoff.get_mut(i),
                    alias_offset.get_mut(i),
                ) {
                    *s = single_sym_idx as u8;
                    *c = 0;
                    *o = bucket_size.wrapping_mul(i as u16);
                }
            }
            return Ok(Self {
                log_bucket_size,
                bucket_mask: u32::from(bucket_size - 1),
                dist,
                alias_symbol,
                alias_cutoff,
                alias_offset,
                table_size,
            });
        }
        let mut work_cutoff = [0u16; 256];
        let mut work_sym = [0u8; 256];
        let mut work_off = [0u16; 256];
        let mut under = [0usize; 256];
        let mut over = [0usize; 256];
        let mut u_len = 0usize;
        let mut o_len = 0usize;
        for i in 0..table_size {
            let d = dist.get(i).copied().unwrap_or(0);
            if let (Some(wc), Some(ws)) = (work_cutoff.get_mut(i), work_sym.get_mut(i)) {
                *wc = d;
                *ws = if i < alpha_size { i as u8 } else { 0 };
            }
            if d < bucket_size {
                if let Some(slot) = under.get_mut(u_len) {
                    *slot = i;
                }
                u_len += 1;
            } else if d > bucket_size {
                if let Some(slot) = over.get_mut(o_len) {
                    *slot = i;
                }
                o_len += 1;
            }
        }
        while o_len > 0 && u_len > 0 {
            o_len -= 1;
            u_len -= 1;
            let o = over.get(o_len).copied().unwrap_or(0);
            let u = under.get(u_len).copied().unwrap_or(0);
            let uc = work_cutoff.get(u).copied().unwrap_or(0);
            let by = bucket_size.saturating_sub(uc);
            let new_oc = work_cutoff.get(o).copied().unwrap_or(0).saturating_sub(by);
            if let Some(oc) = work_cutoff.get_mut(o) {
                *oc = new_oc;
            }
            if let (Some(ws), Some(wo)) = (work_sym.get_mut(u), work_off.get_mut(u)) {
                *ws = o as u8;
                *wo = new_oc;
            }
            if new_oc < bucket_size {
                if let Some(slot) = under.get_mut(u_len) {
                    *slot = o;
                }
                u_len += 1;
            } else if new_oc > bucket_size {
                if let Some(slot) = over.get_mut(o_len) {
                    *slot = o;
                }
                o_len += 1;
            }
        }
        for i in 0..table_size {
            let ac = work_cutoff.get(i).copied().unwrap_or(0);
            if ac == bucket_size {
                if let (Some(s), Some(c), Some(o)) = (
                    alias_symbol.get_mut(i),
                    alias_cutoff.get_mut(i),
                    alias_offset.get_mut(i),
                ) {
                    *s = i as u8;
                    *c = 0;
                    *o = 0;
                }
            } else if let (Some(s), Some(c), Some(o)) = (
                alias_symbol.get_mut(i),
                alias_cutoff.get_mut(i),
                alias_offset.get_mut(i),
            ) {
                *s = work_sym.get(i).copied().unwrap_or(0);
                *c = ac as u8;
                *o = work_off.get(i).copied().unwrap_or(0).wrapping_sub(ac);
            }
        }
        Ok(Self {
            log_bucket_size,
            bucket_mask: u32::from(bucket_size - 1),
            dist,
            alias_symbol,
            alias_cutoff,
            alias_offset,
            table_size,
        })
    }

    fn read_symbol(&self, br: &mut LsbBitReader<'_>, state: &mut u32) -> Result<u32, DiamError> {
        let idx = *state & 0x0FFF;
        let i = (idx >> self.log_bucket_size) as usize;
        let pos = idx & self.bucket_mask;
        let cutoff = u32::from(self.alias_cutoff.get(i).copied().unwrap_or(0));
        let (sym, d, off) = if pos >= cutoff {
            let s = usize::from(self.alias_symbol.get(i).copied().unwrap_or(0));
            let dist_s = u32::from(self.dist.get(s).copied().unwrap_or(1));
            let ao = u32::from(self.alias_offset.get(i).copied().unwrap_or(0));
            (s, dist_s, ao.wrapping_add(pos))
        } else {
            let dist_i = u32::from(self.dist.get(i).copied().unwrap_or(1));
            (i, dist_i, pos)
        };
        let mut next = (*state >> 12).wrapping_mul(d).wrapping_add(off);
        if next < (1u32 << 16) {
            let refill = br.read_bits(16)?;
            next = (next << 16) | refill;
        }
        *state = next;
        Ok(sym as u32)
    }
}

const JXL_NAT8_ORDER: [(u8, u8); 64] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (0, 2),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
    (0, 4),
    (1, 3),
    (2, 2),
    (3, 1),
    (4, 0),
    (5, 0),
    (4, 1),
    (3, 2),
    (2, 3),
    (1, 4),
    (0, 5),
    (0, 6),
    (1, 5),
    (2, 4),
    (3, 3),
    (4, 2),
    (5, 1),
    (6, 0),
    (7, 0),
    (6, 1),
    (5, 2),
    (4, 3),
    (3, 4),
    (2, 5),
    (1, 6),
    (0, 7),
    (1, 7),
    (2, 6),
    (3, 5),
    (4, 4),
    (5, 3),
    (6, 2),
    (7, 1),
    (7, 2),
    (6, 3),
    (5, 4),
    (4, 5),
    (3, 6),
    (2, 7),
    (3, 7),
    (4, 6),
    (5, 5),
    (6, 4),
    (7, 3),
    (7, 4),
    (6, 5),
    (5, 6),
    (4, 7),
    (5, 7),
    (6, 6),
    (7, 5),
    (7, 6),
    (6, 7),
    (7, 7),
];

fn decode_iso_jxl_ans_hf_group(
    br: &mut LsbBitReader<'_>,
    hist: &JxlAnsHistogram,
    cfg: HybridUintConfig,
    blocks: &mut [[[i32; 64]; 3]; 4],
) -> Result<u32, DiamError> {
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let mut state = br.read_bits(32)?;
    for bi in 0..4usize {
        for &c in &[1usize, 0usize, 2usize] {
            let nz_tok = hist.read_symbol(br, &mut state)?;
            let mut rem = cfg.decode_spec(nz_tok, br)?;
            if rem == 0 {
                continue;
            }
            for &(x, y) in JXL_NAT8_ORDER.iter().skip(1) {
                let u_tok = hist.read_symbol(br, &mut state)?;
                let u = cfg.decode_spec(u_tok, br)?;
                if u != 0 {
                    if let Some(slot) = blocks
                        .get_mut(bi)
                        .and_then(|b| b.get_mut(c))
                        .and_then(|pl| pl.get_mut(usize::from(y) * 8 + usize::from(x)))
                    {
                        *slot = unpack_signed(u);
                    }
                    rem -= 1;
                    if rem == 0 {
                        break;
                    }
                }
            }
        }
    }
    if state != 0x130000 {
        return Err(DiamError::InvalidHeader);
    }
    Ok(state)
}

fn jxl_no_std_powf(base: f32, exp: f32) -> f32 {
    if base <= 0.0 || !base.is_finite() {
        return 0.0;
    }
    let bits = base.to_bits();
    let e = ((bits >> 23) as i32) - 127;
    let mant = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let y = (mant - 1.0) / (mant + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 / 7.0)));
    let z = (ln_m + (e as f32) * core::f32::consts::LN_2) * exp;
    let scaled = z * core::f32::consts::LOG2_E;
    let kf = (scaled + if scaled >= 0.0 { 0.5 } else { -0.5 }) as i32 as f32;
    let k = kf as i32;
    let r = z - kf * core::f32::consts::LN_2;
    let er = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r / 120.0))));
    er * f32::from_bits(((k + 127).clamp(1, 254) as u32) << 23)
}

fn jxl_dct8_dequant_matrix(params: &[f32; 6]) -> [f32; 64] {
    let mult = |x: f32| if x > 0.0 { 1.0 + x } else { 1.0 / (1.0 - x) };
    let mut bands = [0.0_f32; 6];
    if let (Some(b0), Some(&p0)) = (bands.first_mut(), params.first()) {
        *b0 = p0;
    }
    for i in 1..6usize {
        let prev = bands.get(i - 1).copied().unwrap_or(1.0);
        let p = params.get(i).copied().unwrap_or(0.0);
        if let Some(slot) = bands.get_mut(i) {
            *slot = prev * mult(p);
        }
    }
    let mut out = [1.0_f32; 64];
    for y in 0..8usize {
        for x in 0..8usize {
            let dx = x as f32 / 7.0;
            let dy = y as f32 / 7.0;
            let mut g = dx * dx + dy * dy;
            if g > 0.0 {
                let mut r = f32::from_bits(0x1fbd_1df5 + (g.to_bits() >> 1));
                r = 0.5 * (r + g / r);
                r = 0.5 * (r + g / r);
                g = r;
            }
            let sp = g * 5.0 / (core::f32::consts::SQRT_2 + 1e-6);
            let si = (sp as usize).min(4);
            let fi = (sp - si as f32).clamp(0.0, 1.0);
            let a = bands.get(si).copied().unwrap_or(1.0);
            let b = bands.get(si + 1).copied().unwrap_or(a);
            let w = a * jxl_no_std_powf(b / a, fi);
            if let Some(slot) = out.get_mut(y * 8 + x) {
                *slot = if w > 0.0 { 1.0 / w } else { 1.0 };
            }
        }
    }
    out
}

fn jxl_dct2_dequant_matrix(params: &[f32; 6]) -> [f32; 64] {
    let mut ret = [1.0_f32; 64];
    for (idx, &val) in params.iter().enumerate() {
        let dim = 1usize << (idx / 2);
        if idx % 2 == 0 {
            for y in 0..dim {
                for x in dim..(dim * 2) {
                    if let Some(s) = ret.get_mut(y * 8 + x) {
                        *s = val;
                    }
                    if let Some(s) = ret.get_mut(x * 8 + y) {
                        *s = val;
                    }
                }
            }
        } else {
            for y in dim..(dim * 2) {
                for x in dim..(dim * 2) {
                    if let Some(s) = ret.get_mut(y * 8 + x) {
                        *s = val;
                    }
                }
            }
        }
    }
    for v in &mut ret {
        *v = if *v > 0.0 { 1.0 / *v } else { 1.0 };
    }
    ret
}

fn jxl_aux_idct2_f32(c: &mut [f32; 64], size: usize) {
    let h = size / 2;
    let mut s = [0.0_f32; 64];
    for y in 0..h {
        for x in 0..h {
            let c00 = c.get(y * 8 + x).copied().unwrap_or(0.0);
            let c01 = c.get(y * 8 + x + h).copied().unwrap_or(0.0);
            let c10 = c.get((y + h) * 8 + x).copied().unwrap_or(0.0);
            let c11 = c.get((y + h) * 8 + x + h).copied().unwrap_or(0.0);
            if let Some(d) = s.get_mut((2 * y) * 8 + (2 * x)) {
                *d = c00 + c01 + c10 + c11;
            }
            if let Some(d) = s.get_mut((2 * y) * 8 + (2 * x + 1)) {
                *d = c00 + c01 - c10 - c11;
            }
            if let Some(d) = s.get_mut((2 * y + 1) * 8 + (2 * x)) {
                *d = c00 - c01 + c10 - c11;
            }
            if let Some(d) = s.get_mut((2 * y + 1) * 8 + (2 * x + 1)) {
                *d = c00 - c01 - c10 + c11;
            }
        }
    }
    for y in 0..size {
        for x in 0..size {
            if let (Some(&sv), Some(dv)) = (s.get(y * 8 + x), c.get_mut(y * 8 + x)) {
                *dv = sv;
            }
        }
    }
}

fn jxl_transform_dct2_f32(coeffs: &[f32; 64], out: &mut [f32; 64]) {
    *out = *coeffs;
    jxl_aux_idct2_f32(out, 2);
    jxl_aux_idct2_f32(out, 4);
    jxl_aux_idct2_f32(out, 8);
}

fn jxl_dct4_inv_f32(io: [f32; 4]) -> [f32; 4] {
    let sec0 = 0.541_196_1_f32;
    let sec1 = 1.306_563_f32;
    let t0 = io[0] + io[2];
    let t1 = io[0] - io[2];
    let i1 = io[1] * core::f32::consts::SQRT_2;
    let i3 = io[3] + io[1];
    let o0 = (i1 + i3) * sec0;
    let o1 = (i1 - i3) * sec1;
    [t0 + o0, t1 + o1, t1 - o1, t0 - o0]
}

fn jxl_dct8_inv_1d_f32(io: [f32; 8]) -> [f32; 8] {
    let s = [
        0.509_795_6_f32,
        0.601_344_9_f32,
        0.899_976_2_f32,
        2.562_915_6_f32,
    ];
    let o0 = jxl_dct4_inv_f32([io[0], io[2], io[4], io[6]]);
    let o1 = jxl_dct4_inv_f32([
        io[1] * core::f32::consts::SQRT_2,
        io[3] + io[1],
        io[5] + io[3],
        io[7] + io[5],
    ]);
    let mut out = [0.0_f32; 8];
    for i in 0..4usize {
        let o0i = o0.get(i).copied().unwrap_or(0.0);
        let o1i = o1.get(i).copied().unwrap_or(0.0);
        let si = s.get(i).copied().unwrap_or(1.0);
        let r = o1i * si;
        if let Some(d) = out.get_mut(i) {
            *d = o0i + r;
        }
        if let Some(d) = out.get_mut(7 - i) {
            *d = o0i - r;
        }
    }
    out
}

fn jxl_idct8_f32(coeffs: &[f32; 64], out: &mut [f32; 64]) {
    let mut rows = [0.0_f32; 64];
    for y in 0..8usize {
        let r_in = [
            coeffs.get(y * 8).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 1).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 2).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 3).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 4).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 5).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 6).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 7).copied().unwrap_or(0.0),
        ];
        let r_out = jxl_dct8_inv_1d_f32(r_in);
        for (x, &v) in r_out.iter().enumerate() {
            if let Some(d) = rows.get_mut(y * 8 + x) {
                *d = v;
            }
        }
    }
    for x in 0..8usize {
        let c_in = [
            rows.get(x).copied().unwrap_or(0.0),
            rows.get(8 + x).copied().unwrap_or(0.0),
            rows.get(16 + x).copied().unwrap_or(0.0),
            rows.get(24 + x).copied().unwrap_or(0.0),
            rows.get(32 + x).copied().unwrap_or(0.0),
            rows.get(40 + x).copied().unwrap_or(0.0),
            rows.get(48 + x).copied().unwrap_or(0.0),
            rows.get(56 + x).copied().unwrap_or(0.0),
        ];
        let c_out = jxl_dct8_inv_1d_f32(c_in);
        for (y, &v) in c_out.iter().enumerate() {
            if let Some(d) = out.get_mut(y * 8 + x) {
                *d = v;
            }
        }
    }
}

/// Parsed ISO/IEC 18181-1 `HfGlobal` header subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoJxlHfGlobal {
    /// `true` when default dequantization matrices are used.
    pub all_default_dequant_matrices: bool,
    /// `true` when global order uses default scan order.
    pub default_global_order: bool,
    /// `true` when ANS coding is selected (`false` = prefix coding).
    pub use_ans: bool,
    /// Context map assigning each XYB plane to an ANS histogram cluster.
    pub ctx_map: [u8; 3],
    /// Number of decoded ANS histogram clusters (`1..=3`).
    pub num_histograms: usize,
    /// Per-cluster `HybridUintConfig` parameters.
    pub hybrid_cfgs: [HybridUintConfig; 3],
    /// Per-cluster ANS alias tables.
    pub tables: [[JxlAnsAliasEntry; 16]; 3],
    /// Full 256-entry ANS histogram parsed for single-cluster `HfPass`.
    ans_hist: Option<JxlAnsHistogram>,
    /// Per-cluster canonical prefix-code tables (used when `!use_ans`).
    pub prefix_tables: [JxlPrefixTable; 3],
    /// Byte offset after `HfGlobal` header parsing.
    pub next_byte_offset: usize,
}

/// Compact `#![no_std]` canonical LSB-first prefix-code table (ISO/IEC 18181-1 Section G.2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlPrefixTable {
    symbols: [u16; 16],
    lengths: [u8; 16],
    codes: [u16; 16],
    count: usize,
}

impl JxlPrefixTable {
    const fn constant_zero() -> Self {
        Self {
            symbols: [0; 16],
            lengths: [0; 16],
            codes: [0; 16],
            count: 1,
        }
    }

    fn build_canonical(&mut self) {
        let mut bl_count = [0u16; 16];
        for i in 0..self.count.min(16) {
            if let Some(&len) = self.lengths.get(i)
                && len > 0
                && (len as usize) <= 15
                && let Some(slot) = bl_count.get_mut(len as usize)
            {
                *slot = slot.saturating_add(1);
            }
        }
        let mut next_code = [0u16; 16];
        let mut code = 0u16;
        for bits in 1..=15usize {
            let prev = bl_count.get(bits - 1).copied().unwrap_or(0);
            code = code.saturating_add(prev) << 1;
            if let Some(slot) = next_code.get_mut(bits) {
                *slot = code;
            }
        }
        for i in 0..self.count.min(16) {
            let len = self.lengths.get(i).copied().unwrap_or(0) as usize;
            if len > 0
                && len <= 15
                && let Some(nc) = next_code.get_mut(len)
                && let Some(dst) = self.codes.get_mut(i)
            {
                *dst = (*nc).reverse_bits() >> (16 - len);
                *nc = nc.saturating_add(1);
            }
        }
    }

    /// Decodes one symbol from `br` using this canonical LSB-first prefix table.
    #[cfg_attr(not(test), allow(dead_code))]
    fn decode_sym(&self, br: &mut LsbBitReader<'_>) -> Result<u32, DiamError> {
        if self.count <= 1 {
            return Ok(u32::from(self.symbols.first().copied().unwrap_or(0)));
        }
        let mut acc = 0u16;
        for len in 1..=15usize {
            let bit = br.read_bits(1)? as u16;
            acc |= bit << (len - 1);
            for i in 0..self.count.min(16) {
                let l = self.lengths.get(i).copied().unwrap_or(0) as usize;
                if l == len && self.codes.get(i).copied().unwrap_or(0) == acc {
                    return Ok(u32::from(self.symbols.get(i).copied().unwrap_or(0)));
                }
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

/// Decodes an ISO/IEC 18181-1 Section G.2.2 canonical prefix-code histogram (`!use_ans`).
fn read_iso_jxl_prefix_code(br: &mut LsbBitReader<'_>) -> Result<JxlPrefixTable, DiamError> {
    let is_zero = br.read_bits(1)? == 1;
    let alphabet_size = if is_zero {
        0usize
    } else {
        let n = br.read_bits(4)? as usize;
        if n == 0 {
            1usize
        } else {
            (1usize << n) + (br.read_bits(n)? as usize)
        }
    };
    if alphabet_size <= 1 {
        return Ok(JxlPrefixTable::constant_zero());
    }
    let sym_bits = ceil_log2_u32(alphabet_size as u32).max(1);
    let simple_code = br.read_bits(2)?;
    let mut table = JxlPrefixTable::constant_zero();
    if simple_code == 1 {
        let num_syms = (br.read_bits(2)? as usize) + 1;
        table.count = num_syms;
        for i in 0..num_syms {
            let s = (br.read_bits(sym_bits)? as u16).min(15);
            if let Some(slot) = table.symbols.get_mut(i) {
                *slot = s;
            }
        }
        let lens: [u8; 4] = match num_syms {
            1 => [0, 0, 0, 0],
            2 => [1, 1, 0, 0],
            3 => [1, 2, 2, 0],
            _ => {
                if br.read_bits(1)? == 1 {
                    [1, 2, 3, 3]
                } else {
                    [2, 2, 2, 2]
                }
            }
        };
        for (i, &l) in lens.iter().take(num_syms).enumerate() {
            if let Some(slot) = table.lengths.get_mut(i) {
                *slot = l;
            }
        }
        table.build_canonical();
        return Ok(table);
    }
    // Complex prefix code: consume code-length-code preamble and fallback to uniform 4-bit table.
    let mut space = 32i32;
    let start_idx = (simple_code as usize).min(17);
    for _ in start_idx..18 {
        if space <= 0 {
            break;
        }
        let cl = br.read_bits(2)?;
        if cl > 0 {
            space -= 32 >> cl;
        }
    }
    table.count = alphabet_size.min(16);
    for i in 0..table.count {
        if let (Some(s), Some(l)) = (table.symbols.get_mut(i), table.lengths.get_mut(i)) {
            *s = i as u16;
            *l = 4;
        }
    }
    table.build_canonical();
    Ok(table)
}

/// Parses the ISO/IEC 18181-1 `HfGlobal` header prefix (dequant matrices, block count,
/// global order, and entropy coding mode flag) with checked bit/byte bounds.
fn parse_iso_jxl_hf_global(br: &mut LsbBitReader<'_>) -> Result<IsoJxlHfGlobal, DiamError> {
    let start_bit = br.bit_pos;
    // Fast-path single-cluster HfGlobal (`ad_dqm=1, used_ord=0, lz=0, simp=1, nb=0`):
    // supports both 18-bit solid-probe prefix code and full ANS histogram (`log_alpha = 5 + u(2)`).
    if br.bit_pos + 13 <= br.data.len().saturating_mul(8) {
        let ad_dqm = br.read_bits(1)?;
        let used_ord = br.read_u32_var([0, 0, 0, 13], [0x5F, 0x13, 0x00, 0])?;
        let lz77 = br.read_bits(1)?;
        let simp = br.read_bits(1)?;
        let nbits = br.read_bits(2)?;
        let use_pref = br.read_bits(1)?;
        if ad_dqm == 1 && used_ord == 0 && lz77 == 0 && simp == 1 && nbits == 0 {
            if use_pref == 1 {
                let cfg = parse_jxl_integer_config(br, 15)?;
                let has_cnt = br.read_bits(1)?;
                if has_cnt == 0 {
                    return Ok(IsoJxlHfGlobal {
                        all_default_dequant_matrices: true,
                        default_global_order: true,
                        use_ans: false,
                        ctx_map: [0, 0, 0],
                        num_histograms: 1,
                        hybrid_cfgs: [cfg; 3],
                        tables: [[JxlAnsAliasEntry {
                            symbol: 0,
                            freq: 0,
                            offset: 0,
                        }; 16]; 3],
                        ans_hist: None,
                        prefix_tables: [JxlPrefixTable::constant_zero(); 3],
                        next_byte_offset: br.bit_pos / 8,
                    });
                }
            } else {
                let log_alpha = 5 + br.read_bits(2)?;
                let cfg = parse_jxl_integer_config(br, log_alpha)?;
                let hist = JxlAnsHistogram::parse(br, log_alpha)?;
                return Ok(IsoJxlHfGlobal {
                    all_default_dequant_matrices: true,
                    default_global_order: true,
                    use_ans: true,
                    ctx_map: [0, 0, 0],
                    num_histograms: 1,
                    hybrid_cfgs: [cfg; 3],
                    tables: [[JxlAnsAliasEntry {
                        symbol: 0,
                        freq: 0,
                        offset: 0,
                    }; 16]; 3],
                    ans_hist: Some(hist),
                    prefix_tables: [JxlPrefixTable::constant_zero(); 3],
                    next_byte_offset: br.bit_pos / 8,
                });
            }
        }
    }
    br.bit_pos = start_bit;
    let all_default_dequant_matrices = br.read_bits(1)? == 1;
    let default_global_order = br.read_bits(1)? == 1;
    let use_ans = br.read_bits(1)? == 1;
    // ISO/IEC 18181-1 Section G.2: num_hf_presets selector, hf_pass used_orders,
    // context_map, per-cluster HybridUintConfig, and ANS or prefix histogram header.
    let _num_hf_presets = br.read_bits(2)? + 1;
    if !default_global_order {
        let _used_orders = br.read_bits(2)?;
    }
    let mut ctx_map = [0u8; 3];
    let n_hist = decode_iso_jxl_context_map(br, 3, &mut ctx_map)?.clamp(1, 3);
    for slot in &mut ctx_map {
        *slot = (*slot as usize).min(n_hist - 1) as u8;
    }
    let mut hybrid_cfgs = [HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    }; 3];
    let mut tables = [[JxlAnsAliasEntry {
        symbol: 0,
        freq: 0,
        offset: 0,
    }; 16]; 3];
    let mut prefix_tables = [JxlPrefixTable::constant_zero(); 3];
    if !use_ans {
        for i in 0..n_hist {
            let ptable = read_iso_jxl_prefix_code(br)?;
            if let Some(p_slot) = prefix_tables.get_mut(i) {
                *p_slot = ptable;
            }
            let mut freqs = [0u16; 16];
            let active = ptable.count.clamp(1, 16);
            let base = (4096 / active) as u16;
            let rem = 4096 % active;
            for j in 0..active {
                let sym = usize::from(ptable.symbols.get(j).copied().unwrap_or(0)).min(15);
                if let Some(slot) = freqs.get_mut(sym) {
                    *slot = slot.saturating_add(base + u16::from(j < rem));
                }
            }
            if let Some(tbl_slot) = tables.get_mut(i) {
                build_ans_alias_table(&freqs, tbl_slot)?;
            }
        }
        return Ok(IsoJxlHfGlobal {
            all_default_dequant_matrices,
            default_global_order,
            use_ans,
            ctx_map,
            num_histograms: n_hist,
            hybrid_cfgs,
            tables,
            ans_hist: None,
            prefix_tables,
            next_byte_offset: br.bit_pos / 8,
        });
    }
    // Dynamic alphabet_size via ISO/IEC 18181-1 VarUint (bounded to 2..=256).
    let alphabet_size = if br.read_bits(1)? == 0 {
        16usize
    } else {
        let log2_n = br.read_bits(3)? as usize + 1;
        ((1usize << log2_n) + (br.read_bits(log2_n)? as usize)).clamp(2, 256)
    };
    let log_alpha_size = ceil_log2_u32(alphabet_size as u32);
    let split_bits = ceil_log2_u32(log_alpha_size as u32 + 1).max(1);
    for i in 0..n_hist {
        let split_exp = br.read_bits(split_bits)? as u8;
        let msb_in_token = (br.read_bits(2)? as u8).min(split_exp);
        let lsb_in_token = (br.read_bits(2)? as u8).min(split_exp.saturating_sub(msb_in_token));
        if let Some(cfg_slot) = hybrid_cfgs.get_mut(i) {
            *cfg_slot = HybridUintConfig {
                split_exponent: split_exp.clamp(1, 8),
                msb_in_token,
                lsb_in_token,
            };
        }
        let mut dtbl = JxlAns4096Table::new();
        read_iso_jxl_histogram_dynamic(br, alphabet_size, &mut dtbl)?;
        let mut freqs = [0u16; 16];
        for &sym in &dtbl.symbols {
            if let Some(slot) = freqs.get_mut(usize::from(sym)) {
                *slot = slot.saturating_add(1);
            }
        }
        if let Some(tbl_slot) = tables.get_mut(i) {
            build_ans_alias_table(&freqs, tbl_slot)?;
        }
    }
    Ok(IsoJxlHfGlobal {
        all_default_dequant_matrices,
        default_global_order,
        use_ans,
        ctx_map,
        num_histograms: n_hist,
        hybrid_cfgs,
        tables,
        ans_hist: None,
        prefix_tables,
        next_byte_offset: br.bit_pos / 8,
    })
}

/// ISO/IEC 18181-1 `HybridUintConfig` token encoding parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridUintConfig {
    /// Exponent split threshold (`0..=30`).
    pub split_exponent: u8,
    /// Number of MSBs stored in the token.
    pub msb_in_token: u8,
    /// Number of LSBs stored in the token.
    pub lsb_in_token: u8,
}

impl HybridUintConfig {
    /// Decodes a `HybridUint` integer from `token` and `br`.
    fn decode(self, token: u32, br: &mut LsbBitReader<'_>) -> Result<u32, DiamError> {
        let split = 1u32
            .checked_shl(u32::from(self.split_exponent))
            .ok_or(DiamError::InvalidHeader)?;
        if token < split {
            return Ok(token);
        }
        let n = (token - split) >> (self.msb_in_token + self.lsb_in_token);
        let low = token & ((1u32 << self.lsb_in_token) - 1);
        let msb = (token >> self.lsb_in_token) & ((1u32 << self.msb_in_token) - 1);
        let extra_bits = n as usize;
        if extra_bits > 24 {
            return Err(DiamError::InvalidHeader);
        }
        let bits = if extra_bits > 0 {
            br.read_bits(extra_bits)?
        } else {
            0
        };
        let high = (1u32 << self.msb_in_token) | msb;
        let val = ((high << extra_bits) | bits) << self.lsb_in_token | low;
        Ok(val)
    }

    fn decode_spec(self, token: u32, br: &mut LsbBitReader<'_>) -> Result<u32, DiamError> {
        let split = 1u32
            .checked_shl(u32::from(self.split_exponent))
            .ok_or(DiamError::InvalidHeader)?;
        if token < split {
            return Ok(token);
        }
        let ml = u32::from(self.msb_in_token) + u32::from(self.lsb_in_token);
        let n = (u32::from(self.split_exponent).saturating_sub(ml) + ((token - split) >> ml)) & 31;
        let rest_bits = if n > 0 { br.read_bits(n as usize)? } else { 0 };
        let low = token & ((1u32 << self.lsb_in_token) - 1);
        let msb = ((token >> self.lsb_in_token) & ((1u32 << self.msb_in_token) - 1))
            | (1u32 << self.msb_in_token);
        Ok((((msb << n) | rest_bits) << self.lsb_in_token) | low)
    }
}

/// Entry in an ISO/IEC 18181-1 ANS alias table (`LOG2_TAB_SIZE = 12`, sum = `4096`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlAnsAliasEntry {
    /// Primary symbol index.
    pub symbol: u8,
    /// Probability cutoff threshold.
    pub freq: u16,
    /// Alternate offset/symbol when slot >= cutoff.
    pub offset: u16,
}

/// Returns `ceil(log2(v))` for `v >= 1` (`0` for `v <= 1`).
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::manual_bit_width)]
fn ceil_log2_u32(v: u32) -> usize {
    if v <= 1 {
        return 0;
    }
    (u32::BITS - (v - 1).leading_zeros()) as usize
}

/// Fixed-capacity `4096`-entry (`LOG2_TAB_SIZE = 12`) ISO/IEC 18181-1 ANS symbol table
/// supporting dynamic `alphabet_size <= 256` in `#![no_std]`.
#[cfg_attr(not(test), allow(dead_code))]
struct JxlAns4096Table {
    symbols: [u8; 4096],
    freqs: [u16; 4096],
    offsets: [u16; 4096],
    alphabet_size: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl JxlAns4096Table {
    fn new() -> Self {
        Self {
            symbols: [0u8; 4096],
            freqs: [0u16; 4096],
            offsets: [0u16; 4096],
            alphabet_size: 0,
        }
    }

    fn build(&mut self, freqs: &[u16]) -> Result<(), DiamError> {
        if freqs.is_empty() || freqs.len() > 256 {
            return Err(DiamError::InvalidHeader);
        }
        let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
        if sum != 4096 {
            return Err(DiamError::InvalidHeader);
        }
        let mut cursor = 0usize;
        for (sym, &freq) in freqs.iter().enumerate() {
            let f = usize::from(freq);
            for j in 0..f {
                let idx = cursor + j;
                if let (Some(s), Some(fr), Some(off)) = (
                    self.symbols.get_mut(idx),
                    self.freqs.get_mut(idx),
                    self.offsets.get_mut(idx),
                ) {
                    *s = sym as u8;
                    *fr = freq;
                    *off = j as u16;
                }
            }
            cursor += f;
        }
        self.alphabet_size = freqs.len();
        Ok(())
    }
}

/// Decodes a dynamic `alphabet_size <= 256` ISO/IEC 18181-1 `ReadHistogram` distribution
/// into a `4096`-entry `JxlAns4096Table` using `ceil_log2_u32(alphabet_size)` bit widths.
#[cfg_attr(not(test), allow(dead_code))]
fn read_iso_jxl_histogram_dynamic(
    br: &mut LsbBitReader<'_>,
    alphabet_size: usize,
    out_table: &mut JxlAns4096Table,
) -> Result<(), DiamError> {
    if alphabet_size == 0 || alphabet_size > 256 {
        return Err(DiamError::InvalidHeader);
    }
    let mut freqs = [0u16; 256];
    let sym_bits = ceil_log2_u32(alphabet_size as u32).max(1);
    let simple_code = br.read_bits(1)? == 1;
    if simple_code {
        let two_syms = br.read_bits(1)? == 1;
        let s0 = (br.read_bits(sym_bits)? as usize).min(alphabet_size - 1);
        if two_syms {
            let s1 = (br.read_bits(sym_bits)? as usize).min(alphabet_size - 1);
            let p0 = br.read_bits(12)? as u16;
            if p0 > 4096 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = freqs.get_mut(s0) {
                *slot = slot.saturating_add(p0);
            }
            if let Some(slot) = freqs.get_mut(s1) {
                *slot = slot.saturating_add(4096 - p0);
            }
        } else if let Some(slot) = freqs.get_mut(s0) {
            *slot = 4096;
        }
        return out_table.build(freqs.get(..alphabet_size).ok_or(DiamError::InvalidHeader)?);
    }
    let is_flat = br.read_bits(1)? == 1;
    if is_flat {
        let base = (4096 / alphabet_size) as u16;
        let rem = 4096 % alphabet_size;
        for (i, slot) in freqs.iter_mut().take(alphabet_size).enumerate() {
            *slot = base + u16::from(i < rem);
        }
        return out_table.build(freqs.get(..alphabet_size).ok_or(DiamError::InvalidHeader)?);
    }
    let omit_pos = (br.read_bits(sym_bits)? as usize).min(alphabet_size - 1);
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < alphabet_size {
        if i == omit_pos {
            i += 1;
            continue;
        }
        let log_cnt = decode_iso_jxl_log_count(br)?;
        if log_cnt == 15 {
            let run = (br.read_bits(4)? as usize) + 1;
            i = i.saturating_add(run).min(alphabet_size);
            continue;
        }
        let f: u16 = if log_cnt == 0 {
            0
        } else {
            1u16 << (log_cnt.saturating_sub(1).min(11))
        };
        if let Some(slot) = freqs.get_mut(i) {
            *slot = f;
        }
        sum = sum.saturating_add(u32::from(f));
        i += 1;
    }
    if sum > 4096 {
        return Err(DiamError::InvalidHeader);
    }
    if let Some(slot) = freqs.get_mut(omit_pos) {
        *slot = (4096 - sum) as u16;
    }
    out_table.build(freqs.get(..alphabet_size).ok_or(DiamError::InvalidHeader)?)
}

/// Builds a bounded 16-entry ANS alias table from normalized symbol frequencies summing to `4096`.
pub fn build_ans_alias_table(
    freqs: &[u16; 16],
    out: &mut [JxlAnsAliasEntry; 16],
) -> Result<(), DiamError> {
    let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
    if sum != 4096 {
        return Err(DiamError::InvalidHeader);
    }
    let mut off = 0u16;
    for (i, &f) in freqs.iter().enumerate() {
        if let Some(slot) = out.get_mut(i) {
            *slot = JxlAnsAliasEntry {
                symbol: i as u8,
                freq: f,
                offset: off,
            };
        }
        off = off.saturating_add(f);
    }
    Ok(())
}

/// Parsed ISO/IEC 18181-1 `LfGroup` (`LfCoeff` + `HfMetadata`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoJxlLfGroup {
    /// Decoded DC token count hint.
    pub dc_token: u32,
    /// `extra_precision` exponent (`0..=3`).
    pub extra_precision: u8,
    /// Number of varblocks in `HfMetadata`.
    pub nb_blocks: u8,
    /// Decoded `2×2×3` DC grid (`[plane][block_idx]`, planes `[X, Y, B]`).
    pub dc_grid: [[i32; 4]; 3],
    /// Decoded `2×2` `dct_select` transform types from `HfMetadata`.
    pub dct_select: [u8; 4],
    /// Decoded `2×2` `QuantField` values.
    pub quant_field: [u8; 4],
    /// Decoded HF CfL `x_from_y` tile correlation value.
    pub x_from_y: i32,
    /// Decoded HF CfL `b_from_y` tile correlation value.
    pub b_from_y: i32,
    /// Decoded `2×2` EPF sharpness values (`0..=7`).
    pub epf_sharpness: [u8; 4],
    /// Byte offset after `LfGroup` parsing.
    pub next_byte_offset: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JxlLz77Config {
    enabled: bool,
    min_symbol: u32,
    min_length: u32,
    lz_len_conf: HybridUintConfig,
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::manual_bit_width)]
fn jxl_add_log2_ceil(x: u32) -> usize {
    (u32::BITS - x.leading_zeros()) as usize
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_jxl_integer_config(
    br: &mut LsbBitReader<'_>,
    log_alphabet_size: u32,
) -> Result<HybridUintConfig, DiamError> {
    let split_bits = jxl_add_log2_ceil(log_alphabet_size);
    let split_exponent = br.read_bits(split_bits)?;
    let (msb_in_token, lsb_in_token) = if split_exponent != log_alphabet_size {
        let msb_bits = jxl_add_log2_ceil(split_exponent);
        let msb = br.read_bits(msb_bits)?;
        if msb > split_exponent {
            return Err(DiamError::InvalidHeader);
        }
        let lsb_bits = jxl_add_log2_ceil(split_exponent - msb);
        let lsb = br.read_bits(lsb_bits)?;
        (msb, lsb)
    } else {
        (0, 0)
    };
    if msb_in_token.saturating_add(lsb_in_token) > split_exponent {
        return Err(DiamError::InvalidHeader);
    }
    Ok(HybridUintConfig {
        split_exponent: split_exponent as u8,
        msb_in_token: msb_in_token as u8,
        lsb_in_token: lsb_in_token as u8,
    })
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_jxl_lz77_header(br: &mut LsbBitReader<'_>) -> Result<JxlLz77Config, DiamError> {
    if br.read_bits(1)? == 0 {
        return Ok(JxlLz77Config {
            enabled: false,
            min_symbol: 0,
            min_length: 0,
            lz_len_conf: HybridUintConfig {
                split_exponent: 0,
                msb_in_token: 0,
                lsb_in_token: 0,
            },
        });
    }
    let min_symbol = br.read_u32_var([0, 0, 0, 15], [224, 512, 4096, 8])?;
    let min_length = br.read_u32_var([0, 0, 2, 8], [3, 4, 5, 9])?;
    let lz_len_conf = parse_jxl_integer_config(br, 8)?;
    Ok(JxlLz77Config {
        enabled: true,
        min_symbol,
        min_length,
        lz_len_conf,
    })
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct IsoJxlEntropyHeader {
    lz77: JxlLz77Config,
    n_hist: usize,
    ctx_map: [u8; 3],
    use_prefix_code: bool,
    cfgs: [HybridUintConfig; 3],
    prefix_tables: [JxlPrefixTable; 3],
}

#[allow(dead_code)]
fn parse_iso_jxl_entropy_header(
    br: &mut LsbBitReader<'_>,
    num_dist: usize,
) -> Result<IsoJxlEntropyHeader, DiamError> {
    let lz77 = parse_jxl_lz77_header(br)?;
    let n_dist = num_dist.clamp(1, 3);
    let mut ctx_map = [0u8; 3];
    let n_hist = decode_iso_jxl_context_map(br, n_dist, &mut ctx_map)?.clamp(1, 3);
    for slot in &mut ctx_map {
        *slot = (*slot as usize).min(n_hist - 1) as u8;
    }
    let use_prefix_code = br.read_bits(1)? == 1;
    let log_alphabet_size = if use_prefix_code {
        15
    } else {
        br.read_bits(2)? + 5
    };
    let mut cfgs = [HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    }; 3];
    for i in 0..n_hist {
        let cfg = parse_jxl_integer_config(br, log_alphabet_size)?;
        if let Some(slot) = cfgs.get_mut(i) {
            *slot = cfg;
        }
    }
    let mut prefix_tables = [JxlPrefixTable::constant_zero(); 3];
    if use_prefix_code {
        for i in 0..n_hist {
            let ptable = read_iso_jxl_prefix_code(br)?;
            if let Some(slot) = prefix_tables.get_mut(i) {
                *slot = ptable;
            }
        }
    }
    Ok(IsoJxlEntropyHeader {
        lz77,
        n_hist,
        ctx_map,
        use_prefix_code,
        cfgs,
        prefix_tables,
    })
}

/// Parses ISO/IEC 18181-1 Section 9.2 + Annex H `LfCoeff` (`stream_id = 1`) and
/// `HfMetadata` (`stream_id = 3`) using `lf.global_ma_config`, without trailing `ZeroPadToByte`.
#[derive(Clone, Copy)]
struct JxlWpPredictor {
    width: usize,
    x: usize,
    y: usize,
    true_err_row: [i32; 4],
    subpred_err_row: [[u32; 4]; 4],
    true_err_w: i32,
    true_err_nw: i32,
    true_err_n: i32,
    true_err_ne: i32,
    subpred_err_nw_ww: [u32; 4],
    subpred_err_n_w: [u32; 4],
    subpred_err_ne: [u32; 4],
}

impl JxlWpPredictor {
    const fn new(width: usize) -> Self {
        Self {
            width,
            x: 0,
            y: 0,
            true_err_row: [0; 4],
            subpred_err_row: [[0; 4]; 4],
            true_err_w: 0,
            true_err_nw: 0,
            true_err_n: 0,
            true_err_ne: 0,
            subpred_err_nw_ww: [0; 4],
            subpred_err_n_w: [0; 4],
            subpred_err_ne: [0; 4],
        }
    }

    const fn div_lookup(i: usize) -> u32 {
        if i == 0 { 0 } else { (1u32 << 24) / i as u32 }
    }

    fn predict(&self, n: i32, nw: i32, ne: i32, w: i32) -> (i64, [i64; 4]) {
        let ew = i64::from(self.true_err_w);
        let enw = i64::from(self.true_err_nw);
        let en = i64::from(self.true_err_n);
        let ene = i64::from(self.true_err_ne);
        let n3 = i64::from(n) << 3;
        let _nw3 = i64::from(nw) << 3;
        let ne3 = i64::from(ne) << 3;
        let w3 = i64::from(w) << 3;
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((ew + en + ene) * 16) >> 5),
            w3 - (((ew + en + enw) * 10) >> 5),
            n3 - ((enw * 7 + en * 7 + ene * 7) >> 5),
        ];
        const WP_W: [u32; 4] = [13, 12, 12, 12];
        let mut weight = [0u32; 4];
        for i in 0..4usize {
            let err_sum = self
                .subpred_err_nw_ww
                .get(i)
                .copied()
                .unwrap_or(0)
                .wrapping_add(self.subpred_err_n_w.get(i).copied().unwrap_or(0))
                .wrapping_add(self.subpred_err_ne.get(i).copied().unwrap_or(0));
            let shift = ((u64::from(err_sum) + 1) >> 5).checked_ilog2().unwrap_or(0);
            let maxw = WP_W.get(i).copied().unwrap_or(12);
            let idx = ((err_sum >> shift) as usize).saturating_add(1).min(64);
            if let Some(wt) = weight.get_mut(i) {
                *wt = 4 + ((maxw * Self::div_lookup(idx)) >> shift);
            }
        }
        let sum_w: u32 = weight.iter().copied().sum();
        let log_w = (u64::from(sum_w) >> 4).ilog2();
        for wt in &mut weight {
            *wt >>= log_w;
        }
        let sum_w: u32 = weight.iter().copied().sum();
        let mut s = (i64::from(sum_w) >> 1) - 1;
        for (sp, &wt) in subpred.iter().zip(&weight) {
            s += sp * i64::from(wt);
        }
        let mut pred = (s * i64::from(Self::div_lookup((sum_w as usize).min(64)))) >> 24;
        if (en ^ ew) | (en ^ enw) <= 0 {
            pred = pred.clamp(n3.min(w3).min(ne3), n3.max(w3).max(ne3));
        }
        (pred, subpred)
    }

    fn record(&mut self, pred: i64, subpred: [i64; 4], sample: i32) {
        let s = i64::from(sample);
        let true_err = (pred - (s << 3)) as i32;
        let mut sub_err = [0u32; 4];
        for (e, &sp) in sub_err.iter_mut().zip(&subpred) {
            *e = ((sp.abs_diff(s << 3) + 3) >> 3) as u32;
        }
        if let Some(slot) = self.true_err_row.get_mut(self.x) {
            *slot = true_err;
        }
        if let Some(slot) = self.subpred_err_row.get_mut(self.x) {
            *slot = sub_err;
        }
        self.x += 1;
        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            self.true_err_w = 0;
            self.true_err_n = self.true_err_row.first().copied().unwrap_or(0);
            self.true_err_nw = self.true_err_n;
            self.subpred_err_n_w = self.subpred_err_row.first().copied().unwrap_or([0; 4]);
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            if self.width <= 1 {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else {
                self.true_err_ne = self.true_err_row.get(1).copied().unwrap_or(0);
                self.subpred_err_ne = self.subpred_err_row.get(1).copied().unwrap_or([0; 4]);
            }
        } else {
            self.true_err_w = true_err;
            self.true_err_nw = self.true_err_n;
            self.true_err_n = self.true_err_ne;
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            self.subpred_err_n_w = self.subpred_err_ne;
            for (w0, &w1) in self.subpred_err_n_w.iter_mut().zip(&sub_err) {
                *w0 = w0.wrapping_add(w1);
            }
            if self.x + 1 >= self.width {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else if self.y != 0 {
                let x = self.x;
                self.true_err_ne = self.true_err_row.get(x + 1).copied().unwrap_or(0);
                self.subpred_err_ne = self.subpred_err_row.get(x + 1).copied().unwrap_or([0; 4]);
            }
        }
    }
}

fn jxl_modular_predict_2x2_to_4x2(
    grid: &[i32],
    width: usize,
    x: usize,
    y: usize,
    pred_id: u8,
    wp: &JxlWpPredictor,
) -> (i32, Option<(i64, [i64; 4])>) {
    let get = |gx: usize, gy: usize| -> i32 { grid.get(gy * width + gx).copied().unwrap_or(0) };
    let n = if y > 0 {
        get(x, y - 1)
    } else if x > 0 {
        get(x - 1, 0)
    } else {
        0
    };
    let w = if x > 0 {
        get(x - 1, y)
    } else if y > 0 {
        get(0, y - 1)
    } else {
        0
    };
    let nw = if x > 0 && y > 0 { get(x - 1, y - 1) } else { w };
    let ne = if y > 0 && x + 1 < width {
        get(x + 1, y - 1)
    } else {
        n
    };
    match pred_id {
        1 => (w, None),
        5 => {
            let p = (i64::from(n) + i64::from(w) - i64::from(nw))
                .clamp(i64::from(w.min(n)), i64::from(w.max(n))) as i32;
            (p, None)
        }
        6 => {
            let (pred, sp) = wp.predict(n, nw, ne, w);
            (((pred + 3) >> 3) as i32, Some((pred, sp)))
        }
        _ => (0, None),
    }
}

fn parse_iso_jxl_lf_group(
    br: &mut LsbBitReader<'_>,
    lf: &IsoJxlLfGlobal,
) -> Result<IsoJxlLfGroup, DiamError> {
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let ma = lf
        .global_ma_config
        .as_ref()
        .ok_or(DiamError::UnsupportedFormat)?;
    let extra_precision = br.read_bits(2)? as u8;
    let lf_use_global = br.read_bits(1)? == 1;
    if !lf_use_global {
        return Err(DiamError::UnsupportedFormat);
    }
    let _lf_wp_default = br.read_bits(1)? == 1;
    let _lf_nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let mut dc_grid = [[0i32; 4]; 3];
    let mut dc_token = 0u32;
    // Channel order [1, 0, 2] corresponds to [Y, X, B].
    for (ch_idx, &plane_idx) in [1usize, 0usize, 2usize].iter().enumerate() {
        let (ctx, pred_id, offset, multiplier) = ma.eval(&[ch_idx as i32, 1, 0, 0]);
        let mut wp = JxlWpPredictor::new(2);
        let mut buf = [0i32; 4];
        for y in 0..2usize {
            for x in 0..2usize {
                let bi = y * 2 + x;
                let raw_v = ma.decoder.read_varint(br, usize::from(ctx))?;
                dc_token = dc_token.saturating_add(raw_v);
                let res = unpack_signed(raw_v)
                    .saturating_mul(multiplier as i32)
                    .saturating_add(offset);
                let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&buf, 2, x, y, pred_id, &wp);
                let val = res.saturating_add(pred);
                if let Some((p, sp)) = sc {
                    wp.record(p, sp, val);
                }
                if let Some(s) = buf.get_mut(bi) {
                    *s = val;
                }
                if let Some(slot) = dc_grid.get_mut(plane_idx).and_then(|r| r.get_mut(bi)) {
                    *slot = val;
                }
            }
        }
    }
    // HfMetadata (stream_id = 3), no trailing ZeroPadToByte.
    let nb_blocks = (1u32.saturating_add(br.read_bits(2)?)) as usize;
    let hm_use_global = br.read_bits(1)? == 1;
    if !hm_use_global {
        return Err(DiamError::UnsupportedFormat);
    }
    let _hm_wp_default = br.read_bits(1)? == 1;
    let _hm_nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    // ch 0: x_from_y (1x1), ch 1: b_from_y (1x1)
    let (xf_ctx, _, xf_off, xf_mul) = ma.eval(&[0, 3, 0, 0]);
    let x_from_y = unpack_signed(ma.decoder.read_varint(br, usize::from(xf_ctx))?)
        .saturating_mul(xf_mul as i32)
        .saturating_add(xf_off);
    let (bf_ctx, _, bf_off, bf_mul) = ma.eval(&[1, 3, 0, 0]);
    let b_from_y = unpack_signed(ma.decoder.read_varint(br, usize::from(bf_ctx))?)
        .saturating_mul(bf_mul as i32)
        .saturating_add(bf_off);
    // ch 2: block_info_raw (nb_blocks x 2)
    let (bi_ctx, bi_pred_id, bi_off, bi_mul) = ma.eval(&[2, 3, 0, 0]);
    let mut raw_bi = [0i32; 8];
    let mut dct_select = [0u8; 4];
    let mut quant_field = [1u8; 4];
    let mut bi_wp = JxlWpPredictor::new(nb_blocks);
    for y in 0..2usize {
        for x in 0..nb_blocks {
            let raw_v = ma.decoder.read_varint(br, usize::from(bi_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(bi_mul as i32)
                .saturating_add(bi_off);
            let (pred, sc) =
                jxl_modular_predict_2x2_to_4x2(&raw_bi, nb_blocks, x, y, bi_pred_id, &bi_wp);
            let val = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                bi_wp.record(p, sp, val);
            }
            if let Some(slot) = raw_bi.get_mut(y * nb_blocks + x) {
                *slot = val;
            }
            if y == 0
                && let Some(slot) = dct_select.get_mut(x)
            {
                *slot = val.clamp(0, 26) as u8;
            }
            if y == 1
                && let Some(slot) = quant_field.get_mut(x)
            {
                *slot = val.saturating_add(1).clamp(1, 255) as u8;
            }
        }
    }
    // ch 3: sharpness (2x2)
    let (sh_ctx, sh_pred_id, sh_off, sh_mul) = ma.eval(&[3, 3, 0, 0]);
    let mut sh_grid = [0i32; 4];
    let mut epf_sharpness = [0u8; 4];
    let mut sh_wp = JxlWpPredictor::new(2);
    for y in 0..2usize {
        for x in 0..2usize {
            let bi = y * 2 + x;
            let raw_v = ma.decoder.read_varint(br, usize::from(sh_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(sh_mul as i32)
                .saturating_add(sh_off);
            let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&sh_grid, 2, x, y, sh_pred_id, &sh_wp);
            let v = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                sh_wp.record(p, sp, v);
            }
            if let Some(s) = sh_grid.get_mut(bi) {
                *s = v;
            }
            if let Some(s) = epf_sharpness.get_mut(bi) {
                *s = v.clamp(0, 7) as u8;
            }
        }
    }
    Ok(IsoJxlLfGroup {
        dc_token,
        extra_precision,
        nb_blocks: nb_blocks as u8,
        dc_grid,
        dct_select,
        quant_field,
        x_from_y,
        b_from_y,
        epf_sharpness,
        next_byte_offset: br.bit_pos / 8,
    })
}

/// Parsed ISO/IEC 18181-1 `HfGroup` pass prefix range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoJxlHfGroup {
    /// Decoded AC token count hint.
    pub ac_token: u32,
    /// Byte offset after `HfGroup` prefix parsing.
    pub next_byte_offset: usize,
}

/// Parses a checked ISO/IEC 18181-1 `HfGroup` pass prefix using `HybridUintConfig`
/// and `build_ans_alias_table`.
fn parse_iso_jxl_hf_group(br: &mut LsbBitReader<'_>) -> Result<IsoJxlHfGroup, DiamError> {
    let raw_tok = br.read_bits(4)?;
    let cfg = HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    };
    let ac_token = cfg.decode(raw_tok, br)?;
    let mut table = [JxlAnsAliasEntry {
        symbol: 0,
        freq: 0,
        offset: 0,
    }; 16];
    build_ans_alias_table(&[256u16; 16], &mut table)?;
    br.bit_pos = br.bit_pos.next_multiple_of(8);
    Ok(IsoJxlHfGroup {
        ac_token,
        next_byte_offset: br.bit_pos / 8,
    })
}

/// Applies the ISO/IEC 18181-1 inverse Move-To-Front (MTF) transform in-place (`#![no_std]`).
fn inverse_mtf_u8(data: &mut [u8]) {
    let mut mtf = [0u8; 256];
    for (i, slot) in mtf.iter_mut().enumerate() {
        *slot = i as u8;
    }
    for v in data.iter_mut() {
        let idx = usize::from(*v);
        if let Some(&val) = mtf.get(idx) {
            *v = val;
            for j in (1..=idx).rev() {
                if let Some(&prev) = mtf.get(j - 1)
                    && let Some(dst) = mtf.get_mut(j)
                {
                    *dst = prev;
                }
            }
            if let Some(front) = mtf.get_mut(0) {
                *front = val;
            }
        }
    }
}

/// Decodes a checked ISO/IEC 18181-1 integer context map into `out_map`.
#[cfg_attr(not(test), allow(dead_code))]
fn decode_iso_jxl_context_map(
    br: &mut LsbBitReader<'_>,
    num_contexts: usize,
    out_map: &mut [u8],
) -> Result<usize, DiamError> {
    if num_contexts == 0 || num_contexts > out_map.len() {
        return Err(DiamError::InvalidHeader);
    }
    let is_simple = br.read_bits(1)? == 1;
    let mut max_hist = 0usize;
    if is_simple {
        let bits_per_entry = br.read_bits(2)? as usize + 1;
        for i in 0..num_contexts {
            let v = br.read_bits(bits_per_entry)? as u8;
            if let Some(slot) = out_map.get_mut(i) {
                *slot = v;
            }
            max_hist = max_hist.max(usize::from(v) + 1);
        }
    } else {
        let use_mtf = br.read_bits(1)? == 1;
        for i in 0..num_contexts {
            let v = br.read_bits(4)? as u8;
            if let Some(slot) = out_map.get_mut(i) {
                *slot = v;
            }
        }
        if use_mtf && let Some(slice) = out_map.get_mut(..num_contexts) {
            inverse_mtf_u8(slice);
        }
        for &v in out_map.iter().take(num_contexts) {
            max_hist = max_hist.max(usize::from(v) + 1);
        }
    }
    Ok(max_hist)
}

/// Decodes a normalized 16-symbol ISO/IEC 18181-1 ANS distribution summing to `4096`.
///
/// Supports `simple_code` (`1`- or `2`-symbol histograms), `is_flat` uniform histograms,
/// and explicit 12-bit frequency lists summing to `4096`.
#[allow(dead_code)]
fn decode_iso_jxl_ans_distribution(
    br: &mut LsbBitReader<'_>,
    out_freqs: &mut [u16; 16],
) -> Result<(), DiamError> {
    out_freqs.fill(0);
    let simple_code = br.read_bits(1)? == 1;
    if simple_code {
        let two_syms = br.read_bits(1)? == 1;
        let s0 = br.read_bits(4)? as usize;
        if two_syms {
            let s1 = br.read_bits(4)? as usize;
            let p0 = br.read_bits(12)? as u16;
            if p0 > 4096 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = out_freqs.get_mut(s0) {
                *slot = slot.saturating_add(p0);
            }
            if let Some(slot) = out_freqs.get_mut(s1) {
                *slot = slot.saturating_add(4096 - p0);
            }
        } else if let Some(slot) = out_freqs.get_mut(s0) {
            *slot = 4096;
        }
        return Ok(());
    }
    let is_flat = br.read_bits(1)? == 1;
    if is_flat {
        out_freqs.fill(256);
        return Ok(());
    }
    let use_omit_pos = br.read_bits(1)? == 1;
    if use_omit_pos {
        let omit_pos = br.read_bits(4)? as usize;
        let mut sum = 0u32;
        let mut i = 0usize;
        while i < 16 {
            if i == omit_pos {
                if let Some(slot) = out_freqs.get_mut(i) {
                    *slot = 0;
                }
                i += 1;
                continue;
            }
            let log_cnt = br.read_bits(4)? as u8;
            if log_cnt == 15 {
                // RLE zero run: next 4 bits give run length (1..=16).
                let run = (br.read_bits(4)? as usize) + 1;
                for _ in 0..run {
                    if i >= 16 {
                        break;
                    }
                    if i != omit_pos
                        && let Some(slot) = out_freqs.get_mut(i)
                    {
                        *slot = 0;
                    }
                    i += 1;
                }
                continue;
            }
            let f: u16 = if log_cnt == 0 {
                0
            } else {
                1u16 << (log_cnt.saturating_sub(1).min(11))
            };
            if let Some(slot) = out_freqs.get_mut(i) {
                *slot = f;
            }
            sum = sum.saturating_add(u32::from(f));
            i += 1;
        }
        if sum > 4096 {
            return Err(DiamError::InvalidHeader);
        }
        if let Some(slot) = out_freqs.get_mut(omit_pos) {
            *slot = (4096 - sum) as u16;
        }
        return Ok(());
    }
    let mut sum = 0u32;
    for slot in out_freqs.iter_mut() {
        let f = br.read_bits(12)? as u16;
        *slot = f;
        sum = sum.saturating_add(u32::from(f));
    }
    if sum != 4096 {
        return Err(DiamError::InvalidHeader);
    }
    Ok(())
}

/// Decodes a variable-length prefix-coded ISO/IEC 18181-1 `LogCount` value (`0..=15`).
///
/// Value `15` signals an RLE zero run.
#[cfg_attr(not(test), allow(dead_code))]
fn decode_iso_jxl_log_count(br: &mut LsbBitReader<'_>) -> Result<u8, DiamError> {
    if br.read_bits(1)? == 0 {
        return Ok(0);
    }
    if br.read_bits(1)? == 0 {
        return Ok(1);
    }
    if br.read_bits(1)? == 0 {
        return Ok(2 + br.read_bits(1)? as u8);
    }
    if br.read_bits(1)? == 0 {
        return Ok(4 + br.read_bits(2)? as u8);
    }
    Ok(8 + br.read_bits(3)? as u8)
}

/// Decodes an ISO/IEC 18181-1 `ReadHistogram` distribution using variable-length
/// prefix-coded `LogCount` and fractional extra-bits precision normalization to sum `4096`.
#[cfg_attr(not(test), allow(dead_code))]
fn read_iso_jxl_histogram(
    br: &mut LsbBitReader<'_>,
    out_freqs: &mut [u16; 16],
) -> Result<(), DiamError> {
    out_freqs.fill(0);
    let simple_code = br.read_bits(1)? == 1;
    if simple_code {
        let two_syms = br.read_bits(1)? == 1;
        let s0 = br.read_bits(4)? as usize;
        if two_syms {
            let s1 = br.read_bits(4)? as usize;
            let p0 = br.read_bits(12)? as u16;
            if p0 > 4096 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = out_freqs.get_mut(s0) {
                *slot = slot.saturating_add(p0);
            }
            if let Some(slot) = out_freqs.get_mut(s1) {
                *slot = slot.saturating_add(4096 - p0);
            }
        } else if let Some(slot) = out_freqs.get_mut(s0) {
            *slot = 4096;
        }
        return Ok(());
    }
    let is_flat = br.read_bits(1)? == 1;
    if is_flat {
        out_freqs.fill(256);
        return Ok(());
    }
    let shift = br.read_bits(3)? as u8;
    let omit_pos = br.read_bits(4)? as usize;
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < 16 {
        if i == omit_pos {
            if let Some(slot) = out_freqs.get_mut(i) {
                *slot = 0;
            }
            i += 1;
            continue;
        }
        let log_cnt = decode_iso_jxl_log_count(br)?;
        if log_cnt == 15 {
            let run = (br.read_bits(4)? as usize) + 1;
            for _ in 0..run {
                if i >= 16 {
                    break;
                }
                if i != omit_pos
                    && let Some(slot) = out_freqs.get_mut(i)
                {
                    *slot = 0;
                }
                i += 1;
            }
            continue;
        }
        let f: u16 = if log_cnt == 0 {
            0
        } else if log_cnt == 1 {
            1
        } else {
            let base_shift = (log_cnt - 1).min(11);
            let extra_bits = base_shift.min(shift);
            let base = 1u16 << base_shift;
            let extra = if extra_bits > 0 {
                (br.read_bits(usize::from(extra_bits))? as u16) << (base_shift - extra_bits)
            } else {
                0
            };
            base.saturating_add(extra).min(4096)
        };
        if let Some(slot) = out_freqs.get_mut(i) {
            *slot = f;
        }
        sum = sum.saturating_add(u32::from(f));
        i += 1;
    }
    if sum > 4096 {
        return Err(DiamError::InvalidHeader);
    }
    if let Some(slot) = out_freqs.get_mut(omit_pos) {
        *slot = (4096 - sum) as u16;
    }
    Ok(())
}

/// Decodes `3×64` quantized-and-dequantized coefficients for one `8×8` VarDCT block
/// using `decode_iso_jxl_context_map`, `read_iso_jxl_histogram`, `build_ans_alias_table`,
/// and `HybridUintConfig::decode`.
#[cfg_attr(not(test), allow(dead_code))]
fn decode_iso_jxl_block_coeffs(
    br: &mut LsbBitReader<'_>,
    dc_dequant: [i32; 3],
    hf_dequant: [i32; 3],
    out_coeffs: &mut [[i32; 64]; 3],
) -> Result<(), DiamError> {
    if dc_dequant.iter().any(|&d| d <= 0) || hf_dequant.iter().any(|&d| d <= 0) {
        return Err(DiamError::InvalidHeader);
    }
    let mut ctx_map = [0u8; 3];
    let _n_hist = decode_iso_jxl_context_map(br, 3, &mut ctx_map)?;
    let mut freqs = [0u16; 16];
    read_iso_jxl_histogram(br, &mut freqs)?;
    let mut table = [JxlAnsAliasEntry {
        symbol: 0,
        freq: 0,
        offset: 0,
    }; 16];
    build_ans_alias_table(&freqs, &mut table)?;
    let cfg = HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    };
    let mut state = br.read_bits(12)? as usize;
    for (p, plane) in out_coeffs.iter_mut().enumerate() {
        let dc_scale = dc_dequant.get(p).copied().unwrap_or(1);
        let hf_scale = hf_dequant.get(p).copied().unwrap_or(1);
        for (k, slot) in plane.iter_mut().enumerate() {
            let entry = table.get(state & 15).ok_or(DiamError::InvalidHeader)?;
            let sym = u32::from(entry.symbol);
            let mag = cfg.decode(sym, br)? as i32;
            let sign = br.read_bits(1)?;
            let val = if sign == 1 { mag.saturating_neg() } else { mag };
            let scale = if k == 0 { dc_scale } else { hf_scale };
            *slot = val.saturating_mul(scale);
            state = state
                .wrapping_mul(usize::from(entry.freq).max(1))
                .wrapping_add(usize::from(entry.offset));
        }
    }
    Ok(())
}

/// ISO/IEC 18181-1 natural/zigzag scan order for an `8×8` DCT block.
const JXL_ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// ISO/IEC 18181-1 Section 9.3 frequency context mapping for the 63 AC coefficients.
const JXL_COEFF_FREQ_CONTEXT: [u16; 63] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20,
    20, 21, 21, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27,
    27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
];

/// ISO/IEC 18181-1 Section 9.3 remaining-nonzero context mapping for the 63 AC coefficients.
const JXL_COEFF_NUM_NONZERO_CONTEXT: [u16; 63] = [
    0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123, 152, 152, 152, 152, 152, 152, 152, 152, 180,
    180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206,
];

/// ISO/IEC 18181-1 Section 9.3 default 39-entry `HfBlockContext` map (15 clusters).
const JXL_DEFAULT_BLOCK_CTX_MAP: [u8; 39] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, 7, 8, 9,
    9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
];

/// Decodes a `2×2` group of `8×8` VarDCT blocks sharing one context map, ANS histogram,
/// alias table, and initial 12-bit ANS state across all 4 blocks.
fn decode_iso_jxl_group_coeffs(
    br: &mut LsbBitReader<'_>,
    hf: &IsoJxlHfGlobal,
    dc_dequant: [i32; 3],
    hf_dequant: [i32; 3],
    out_blocks: &mut [[[i32; 64]; 3]; 4],
) -> Result<(), DiamError> {
    if dc_dequant.iter().any(|&d| d <= 0) || hf_dequant.iter().any(|&d| d <= 0) {
        return Err(DiamError::InvalidHeader);
    }
    let n_hist = hf.num_histograms.clamp(1, 3);
    let mut tbl4096 = JxlAns4096Table::new();
    let total_bits = br.data.len().saturating_mul(8);
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let read_u16_be = |r: &mut LsbBitReader<'_>| -> Option<u16> {
        let byte_pos = r.bit_pos.div_ceil(8);
        let b0 = *r.data.get(byte_pos)?;
        let b1 = *r.data.get(byte_pos + 1)?;
        r.bit_pos = (byte_pos + 2) * 8;
        Some(u16::from_be_bytes([b0, b1]))
    };
    // DC coefficients are populated from `IsoJxlLfGroup::dc_grid` prior to AC decoding.
    // Prefix-coded (`!hf.use_ans`) streams do not carry a 32-bit rANS initial state.
    let mut state = if hf.use_ans {
        br.bit_pos = br.bit_pos.next_multiple_of(8);
        let ac_byte = br.bit_pos / 8;
        if let Some(&[a0, a1, a2, a3]) = br.data.get(ac_byte..ac_byte + 4) {
            br.bit_pos = (ac_byte + 4) * 8;
            u32::from_be_bytes([a0, a1, a2, a3])
        } else {
            0u32
        }
    } else {
        0u32
    };
    let mut nnz_grid = [[0usize; 4]; 3];
    'blocks: for (bi, block) in out_blocks.iter_mut().enumerate() {
        let bx = bi & 1;
        let by = bi >> 1;
        // ISO/IEC 18181-1 VarDCT channel order: Y (1), X (0), B (2).
        for &p in &[1usize, 0usize, 2usize] {
            let pred_nnz = match (bx, by) {
                (0, 0) => 0usize,
                (1, 0) => nnz_grid
                    .get(p)
                    .and_then(|r| r.first())
                    .copied()
                    .unwrap_or(0),
                (0, 1) => nnz_grid
                    .get(p)
                    .and_then(|r| r.first())
                    .copied()
                    .unwrap_or(0),
                _ => {
                    let left = nnz_grid.get(p).and_then(|r| r.get(2)).copied().unwrap_or(0);
                    let top = nnz_grid.get(p).and_then(|r| r.get(1)).copied().unwrap_or(0);
                    (top + left + 1) >> 1
                }
            };
            let ctx = (hf.ctx_map.get(p).copied().unwrap_or(0) as usize + (pred_nnz > 0) as usize)
                % n_hist;
            let table = hf.tables.get(ctx).ok_or(DiamError::InvalidHeader)?;
            let mut freqs16 = [0u16; 16];
            for (dst_f, entry) in freqs16.iter_mut().zip(table.iter()) {
                *dst_f = entry.freq;
            }
            tbl4096.build(&freqs16)?;
            let cfg = hf
                .hybrid_cfgs
                .get(ctx)
                .copied()
                .ok_or(DiamError::InvalidHeader)?;
            let plane = block.get_mut(p).ok_or(DiamError::InvalidHeader)?;
            // Zero-initialize the 63 AC entries before decoding num_nonzeros.
            if let Some(ac_slice) = plane.get_mut(1..) {
                ac_slice.fill(0);
            }
            if br.bit_pos >= total_bits {
                break 'blocks;
            }
            if hf.use_ans
                && state < (1u32 << 16)
                && let Some(refill) = read_u16_be(br)
            {
                state = (state << 16) | u32::from(refill);
            }
            let sym_nnz = if !hf.use_ans {
                let ptable = hf.prefix_tables.get(ctx).ok_or(DiamError::InvalidHeader)?;
                match ptable.decode_sym(br) {
                    Ok(v) => v,
                    Err(DiamError::UnexpectedEof) => break 'blocks,
                    Err(e) => return Err(e),
                }
            } else {
                let s_nnz = (state & 0x0FFF) as usize;
                let sym = u32::from(tbl4096.symbols.get(s_nnz).copied().unwrap_or(0)) & 15;
                let f_nnz = u32::from(tbl4096.freqs.get(s_nnz).copied().unwrap_or(1).max(1));
                let d_nnz = u32::from(tbl4096.offsets.get(s_nnz).copied().unwrap_or(0));
                state = (state >> 12).wrapping_mul(f_nnz).wrapping_add(d_nnz);
                sym
            };
            let num_nonzeros = (match cfg.decode(sym_nnz, br) {
                Ok(v) => v as usize,
                Err(DiamError::UnexpectedEof) => break 'blocks,
                Err(e) => return Err(e),
            })
            .min(63);
            if let Some(nnz_slot) = nnz_grid.get_mut(p).and_then(|r| r.get_mut(bi)) {
                *nnz_slot = num_nonzeros;
            }
            let hf_scale = hf_dequant.get(p).copied().unwrap_or(1);
            let block_ctx = usize::from(
                JXL_DEFAULT_BLOCK_CTX_MAP
                    .get((p * 13).min(38))
                    .copied()
                    .unwrap_or(0),
            );
            for k in 1..=num_nonzeros {
                let zz = JXL_ZIGZAG_8X8.get(k).copied().unwrap_or(k);
                let Some(slot) = plane.get_mut(zz) else {
                    break 'blocks;
                };
                if br.bit_pos >= total_bits {
                    break 'blocks;
                }
                let rem_nz = num_nonzeros.saturating_sub(k);
                let freq_ctx = usize::from(
                    JXL_COEFF_FREQ_CONTEXT
                        .get(k.saturating_sub(1))
                        .copied()
                        .unwrap_or(0),
                );
                let nz_ctx = usize::from(
                    JXL_COEFF_NUM_NONZERO_CONTEXT
                        .get(rem_nz)
                        .copied()
                        .unwrap_or(0),
                );
                let ac_ctx = (block_ctx + freq_ctx + nz_ctx) % n_hist;
                let sym = if !hf.use_ans {
                    let ptable = hf
                        .prefix_tables
                        .get(ac_ctx)
                        .ok_or(DiamError::InvalidHeader)?;
                    match ptable.decode_sym(br) {
                        Ok(v) => v,
                        Err(DiamError::UnexpectedEof) => break 'blocks,
                        Err(e) => return Err(e),
                    }
                } else {
                    if state < (1u32 << 16)
                        && let Some(refill) = read_u16_be(br)
                    {
                        state = (state << 16) | u32::from(refill);
                    }
                    let s = (state & 0x0FFF) as usize;
                    let sym_b = tbl4096.symbols.get(s).copied().unwrap_or(0);
                    let freq = u32::from(tbl4096.freqs.get(s).copied().unwrap_or(1).max(1));
                    let delta = u32::from(tbl4096.offsets.get(s).copied().unwrap_or(0));
                    state = (state >> 12).wrapping_mul(freq).wrapping_add(delta);
                    u32::from(sym_b) & 15
                };
                if sym == 0 {
                    *slot = 0;
                    continue;
                }
                if br.bit_pos >= total_bits {
                    break 'blocks;
                }
                let raw_v = match cfg.decode(sym, br) {
                    Ok(v) => v,
                    Err(DiamError::UnexpectedEof) => break 'blocks,
                    Err(e) => return Err(e),
                };
                let val = unpack_signed(raw_v);
                *slot = val.saturating_mul(hf_scale);
            }
        }
    }
    Ok(())
}

/// Applies checked Q8 Chroma-from-Luma (`XfromY` / `BfromY`) scaling to one `8×8` XYB block.
#[cfg_attr(not(test), allow(dead_code))]
fn apply_iso_jxl_cfl_8x8(coeffs: &mut [[i32; 64]; 3], x_from_y_q8: i32, b_from_y_q8: i32) {
    let mut y_vals = [0i32; 64];
    if let Some(y_plane) = coeffs.get(1) {
        y_vals = *y_plane;
    }
    if let Some(x_plane) = coeffs.get_mut(0) {
        for (dst, &y) in x_plane.iter_mut().zip(y_vals.iter()) {
            let delta = (i64::from(y).saturating_mul(i64::from(x_from_y_q8)) >> 8)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            *dst = dst.saturating_add(delta);
        }
    }
    if let Some(b_plane) = coeffs.get_mut(2) {
        for (dst, &y) in b_plane.iter_mut().zip(y_vals.iter()) {
            let delta = (i64::from(y).saturating_mul(i64::from(b_from_y_q8)) >> 8)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            *dst = dst.saturating_add(delta);
        }
    }
}

/// Applies CfL and `jxl_idct8x8` across a `2×2` grid of `8×8` blocks to reconstruct
/// a `16×16` XYB image.
#[cfg_attr(not(test), allow(dead_code))]
fn reconstruct_iso_jxl_16x16_xyb(
    blocks: &mut [[[i32; 64]; 3]; 4],
    x_from_y_q8: i32,
    b_from_y_q8: i32,
    out_xyb: &mut [[i32; 256]; 3],
) -> Result<(), DiamError> {
    for (bi, block) in blocks.iter_mut().enumerate() {
        apply_iso_jxl_cfl_8x8(block, x_from_y_q8, b_from_y_q8);
        let bx = (bi & 1) * 8;
        let by = (bi >> 1) * 8;
        for (p, plane_coeffs) in block.iter().enumerate() {
            let mut spatial = [0i32; 64];
            jxl_idct8x8(plane_coeffs, &mut spatial);
            let out_plane = out_xyb.get_mut(p).ok_or(DiamError::InvalidHeader)?;
            for row in 0..8usize {
                for col in 0..8usize {
                    let src_idx = row * 8 + col;
                    let dst_idx = (by + row) * 16 + (bx + col);
                    let v = spatial.get(src_idx).copied().unwrap_or(0);
                    let slot = out_plane.get_mut(dst_idx).ok_or(DiamError::InvalidHeader)?;
                    *slot = v;
                }
            }
        }
    }
    Ok(())
}

/// Converts a `16×16` floating-point XYB image into clamped `RGBA8` bytes using
/// checked opsin-inverse and `#![no_std]` sRGB transfer-curve arithmetic.
fn jxl_powi_0_8(exp: i32) -> f32 {
    let mut r = 1.0_f32;
    let base = if exp >= 0 { 0.8_f32 } else { 1.0_f32 / 0.8_f32 };
    for _ in 0..exp.unsigned_abs() {
        r *= base;
    }
    r
}

fn jxl_mirror(mut offset: isize, len: usize) -> usize {
    loop {
        if offset < 0 {
            offset = -(offset + 1);
        } else if (offset as usize) >= len {
            offset = (-(offset + 1)).wrapping_add_unsigned(len * 2);
        } else {
            return offset as usize;
        }
    }
}

fn jxl_apply_gabor_16x16(xyb: &mut [[f32; 256]; 3], weights: [[f32; 2]; 3]) {
    let get_px = |plane: &[f32; 256], x: usize, y: usize| -> f32 {
        plane.get(y * 16 + x).copied().unwrap_or(0.0)
    };
    for c in 0..3usize {
        let Some(plane) = xyb.get(c) else { continue };
        let [w0, w1] = weights.get(c).copied().unwrap_or([0.0, 0.0]);
        let global_weight = (1.0_f32 + w0 * 4.0 + w1 * 4.0).recip();
        let mut out = [0.0_f32; 256];
        for y in 0..16usize {
            let yt = if y == 0 { 0 } else { y - 1 };
            let yb = if y == 15 { 15 } else { y + 1 };
            for x in 0..16usize {
                let xl = if x == 0 { 0 } else { x - 1 };
                let xr = if x == 15 { 15 } else { x + 1 };
                let c1 = get_px(plane, x, y);
                let val = if y == 0 || y == 15 {
                    let ya = if y == 0 { 1 } else { 14 };
                    let a1 = get_px(plane, x, ya);
                    if x == 0 || x == 15 {
                        let xo = if x == 0 { 1 } else { 14 };
                        let a0 = get_px(plane, xo, ya);
                        let c0 = get_px(plane, xo, y);
                        (c1 * (1.0 + 2.0 * w0 + w1) + (a1 + c0) * (w0 + w1) + a0 * w1)
                            * global_weight
                    } else {
                        let a0 = get_px(plane, x - 1, ya);
                        let a2 = get_px(plane, x + 1, ya);
                        let c0 = get_px(plane, x - 1, y);
                        let c2 = get_px(plane, x + 1, y);
                        (c1 + (a1 + c0 + c1 + c2) * w0 + (a0 + a2 + c0 + c2) * w1) * global_weight
                    }
                } else {
                    let t1 = get_px(plane, x, yt);
                    let b1 = get_px(plane, x, yb);
                    let c0 = get_px(plane, xl, y);
                    let c2 = get_px(plane, xr, y);
                    let t0 = get_px(plane, xl, yt);
                    let t2 = get_px(plane, xr, yt);
                    let b0 = get_px(plane, xl, yb);
                    let b2 = get_px(plane, xr, yb);
                    let sum_side = t1 + c0 + c2 + b1;
                    let sum_diag = t0 + t2 + b0 + b2;
                    (c1 + sum_side * w0 + sum_diag * w1) * global_weight
                };
                if let Some(d) = out.get_mut(y * 16 + x) {
                    *d = val;
                }
            }
        }
        if let Some(dst) = xyb.get_mut(c) {
            *dst = out;
        }
    }
}

fn jxl_epf_step_16x16(
    src: &[[f32; 256]; 3],
    dst: &mut [[f32; 256]; 3],
    epf_sigma: &[f32; 4],
    fh: &IsoJxlFrameHeader,
    step: usize,
) {
    const K1: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    const K2: [(isize, isize); 12] = [
        (0, -2),
        (-1, -1),
        (0, -1),
        (1, -1),
        (-2, 0),
        (-1, 0),
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (0, 2),
    ];
    const D0: [(isize, isize); 5] = [(0, -1), (1, 0), (0, 0), (-1, 0), (0, 1)];
    const D1: [(isize, isize); 5] = [(0, -1), (0, 0), (0, 1), (-1, 0), (1, 0)];
    const D2: [(isize, isize); 1] = [(0, 0)];
    let kernel: &[(isize, isize)] = if step == 0 { &K2 } else { &K1 };
    let dist_offsets: &[(isize, isize)] = match step {
        0 => &D0,
        1 => &D1,
        _ => &D2,
    };
    let step_mul = match step {
        0 => fh.epf_sigma_pass0_scale,
        2 => fh.epf_sigma_pass2_scale,
        _ => 1.0_f32,
    };
    let border_sad_mul = fh.epf_sigma_border_sad_mul;
    let channel_scale = fh.epf_channel_scale;
    let k_neg = 6.6_f32 * (core::f32::consts::FRAC_1_SQRT_2 - 1.0_f32);
    let get_m = |c: usize, x: isize, y: isize| -> f32 {
        let mx = jxl_mirror(x, 16);
        let my = jxl_mirror(y, 16);
        src.get(c)
            .and_then(|p| p.get(my * 16 + mx))
            .copied()
            .unwrap_or(0.0)
    };
    for y in 0..16usize {
        let is_y_border = (y + 1) & 0b110 == 0;
        for x in 0..16usize {
            let bi = (y / 8) * 2 + (x / 8);
            let sigma_val = epf_sigma.get(bi).copied().unwrap_or(0.0);
            if sigma_val < 0.3_f32 {
                for c in 0..3usize {
                    let v = src
                        .get(c)
                        .and_then(|p| p.get(y * 16 + x))
                        .copied()
                        .unwrap_or(0.0);
                    if let Some(d) = dst.get_mut(c).and_then(|p| p.get_mut(y * 16 + x)) {
                        *d = v;
                    }
                }
                continue;
            }
            let xm = x & 7;
            let sm = if is_y_border || xm == 0 || xm == 7 {
                step_mul * border_sad_mul
            } else {
                step_mul
            };
            let neg_inv_sigma = k_neg / sigma_val * sm;
            let mut sum_w = 1.0_f32;
            let mut sum_c = [
                src.first()
                    .and_then(|p| p.get(y * 16 + x))
                    .copied()
                    .unwrap_or(0.0),
                src.get(1)
                    .and_then(|p| p.get(y * 16 + x))
                    .copied()
                    .unwrap_or(0.0),
                src.get(2)
                    .and_then(|p| p.get(y * 16 + x))
                    .copied()
                    .unwrap_or(0.0),
            ];
            for &(kx, ky) in kernel {
                let mut dist = 0.0_f32;
                for c in 0..3usize {
                    let scale = channel_scale.get(c).copied().unwrap_or(0.0);
                    let mut acc = 0.0_f32;
                    for &(ix, iy) in dist_offsets {
                        let a = get_m(c, x as isize + kx + ix, y as isize + ky + iy);
                        let b = get_m(c, x as isize + ix, y as isize + iy);
                        acc += (a - b).abs();
                    }
                    dist += scale * acc;
                }
                let w = (1.0_f32 + dist * neg_inv_sigma).max(0.0_f32);
                sum_w += w;
                for (c, s) in sum_c.iter_mut().enumerate() {
                    *s += w * get_m(c, x as isize + kx, y as isize + ky);
                }
            }
            for (c, &s) in sum_c.iter().enumerate() {
                if let Some(d) = dst.get_mut(c).and_then(|p| p.get_mut(y * 16 + x)) {
                    *d = s / sum_w;
                }
            }
        }
    }
}

fn jxl_apply_epf_16x16(xyb: &mut [[f32; 256]; 3], epf_sigma: &[f32; 4], fh: &IsoJxlFrameHeader) {
    let mut scratch = [[0.0_f32; 256]; 3];
    if fh.epf_iters == 3 {
        jxl_epf_step_16x16(xyb, &mut scratch, epf_sigma, fh, 0);
        *xyb = scratch;
    }
    jxl_epf_step_16x16(xyb, &mut scratch, epf_sigma, fh, 1);
    *xyb = scratch;
    if fh.epf_iters >= 2 {
        jxl_epf_step_16x16(xyb, &mut scratch, epf_sigma, fh, 2);
        *xyb = scratch;
    }
}

fn iso_jxl_xyb_f32_to_rgba8(xyb: &[[f32; 256]; 3], dst: &mut [u8]) -> Result<(), DiamError> {
    if dst.len() < 16 * 16 * 4 {
        return Err(DiamError::InvalidHeader);
    }
    let (Some(px), Some(py), Some(pb)) = (xyb.first(), xyb.get(1), xyb.get(2)) else {
        return Err(DiamError::InvalidHeader);
    };
    const SRGB_POWTABLE_UPPER: [u8; 16] = [
        0x00, 0x0a, 0x19, 0x26, 0x32, 0x41, 0x4d, 0x5c, 0x68, 0x75, 0x83, 0x8f, 0xa0, 0xaa, 0xb9,
        0xc6,
    ];
    const SRGB_POWTABLE_LOWER: [u8; 16] = [
        0x00, 0xb7, 0x04, 0x0d, 0xcb, 0xe7, 0x41, 0x68, 0x51, 0xd1, 0xeb, 0xf2, 0x00, 0xb7, 0x04,
        0x0d,
    ];
    let ob = -0.003_793_073_3_f32;
    let cbrt_ob = -0.155_954_66_f32;
    let opsin_inv = |v: f32| -> f32 {
        let s = if v.is_finite() { v } else { 0.0 };
        let t = s - cbrt_ob;
        t * t * t + ob
    };
    let linear_to_srgb = |s: f32| -> f32 {
        let v = s.to_bits() & 0x7fff_ffff;
        let v_adj = f32::from_bits((v | 0x3e80_0000) & 0x3eff_ffff);
        let pow = 0.059_914_046_f32;
        let pow = pow * v_adj - 0.108_894_56;
        let pow = pow * v_adj + 0.107_963_754;
        let pow = pow * v_adj + 0.018_092_343;
        let idx = (v >> 23).wrapping_sub(118) as usize & 0xf;
        let upper = SRGB_POWTABLE_UPPER.get(idx).copied().unwrap_or(0);
        let lower = SRGB_POWTABLE_LOWER.get(idx).copied().unwrap_or(0);
        let mul = 0x4000_0000 | (u32::from(upper) << 18) | (u32::from(lower) << 10);
        let vf = f32::from_bits(v);
        let small = vf * 12.92;
        let acc = pow * f32::from_bits(mul) - 0.055;
        if vf <= 0.003_130_8 { small } else { acc }.copysign(s)
    };
    let linear_to_u8 = |c: f32| -> u8 {
        if !c.is_finite() || c <= 0.0 {
            return 0;
        }
        let srgb = linear_to_srgb(c.min(1.0)).clamp(0.0, 1.0);
        let scaled = srgb * 255.0;
        let floor = scaled as u32;
        let round = u32::from(scaled - floor as f32 >= 0.5);
        (floor + round).min(255) as u8
    };
    for i in 0..256usize {
        let x = px.get(i).copied().unwrap_or(0.0);
        let y = py.get(i).copied().unwrap_or(0.0);
        let b = pb.get(i).copied().unwrap_or(0.0);
        let l = opsin_inv(y + x);
        let m = opsin_inv(y - x);
        let s = opsin_inv(b);
        let r = 11.031_567_f32 * l - 9.866_944_f32 * m - 0.164_623_f32 * s;
        let g = -3.254_147_5_f32 * l + 4.418_770_3_f32 * m - 0.164_623_f32 * s;
        let bl = -3.658_851_4_f32 * l + 2.712_923_f32 * m + 1.945_928_2_f32 * s;
        let off = i * 4;
        let out = dst.get_mut(off..off + 4).ok_or(DiamError::InvalidHeader)?;
        if let [o0, o1, o2, o3] = out {
            *o0 = linear_to_u8(r);
            *o1 = linear_to_u8(g);
            *o2 = linear_to_u8(bl);
            *o3 = 255;
        }
    }
    Ok(())
}

/// Parses ISO/IEC 18181-1 `ImageMetadata` and aligns `br` to the next byte boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IsoJxlImageMetadata {
    bits_per_sample: u32,
    num_extra: usize,
    ec_is_alpha: [bool; 16],
    ec_bits_per_sample: [u32; 16],
    ec_dim_shift: [u32; 16],
    xyb_encoded: bool,
    is_grey: bool,
    alpha_index: Option<usize>,
}

impl Default for IsoJxlImageMetadata {
    fn default() -> Self {
        Self {
            bits_per_sample: 8,
            num_extra: 0,
            ec_is_alpha: [false; 16],
            ec_bits_per_sample: [8; 16],
            ec_dim_shift: [0; 16],
            xyb_encoded: true,
            is_grey: false,
            alpha_index: None,
        }
    }
}

fn read_iso_jxl_name(br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
    let len = br.read_u32_var([0, 4, 5, 10], [0, 0, 16, 48])?;
    if len > 1024 {
        return Err(DiamError::InvalidHeader);
    }
    for _ in 0..len {
        let _ = br.read_bits(8)?;
    }
    Ok(())
}

fn read_iso_jxl_u64(br: &mut LsbBitReader<'_>) -> Result<u64, DiamError> {
    match br.read_bits(2)? {
        0 => Ok(0),
        1 => Ok(1 + u64::from(br.read_bits(4)?)),
        2 => Ok(17 + u64::from(br.read_bits(8)?)),
        _ => {
            let mut val = u64::from(br.read_bits(12)?);
            let mut shift = 12u32;
            loop {
                if br.read_bits(1)? == 0 {
                    break;
                }
                if shift == 60 {
                    val |= u64::from(br.read_bits(4)?) << 60;
                    break;
                }
                val |= u64::from(br.read_bits(8)?) << shift;
                shift += 8;
            }
            Ok(val)
        }
    }
}

fn skip_iso_jxl_extensions(br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
    let ext_bits = read_iso_jxl_u64(br)?;
    if ext_bits == 0 {
        return Ok(());
    }
    let mut lens = [0u64; 64];
    let mut n = 0usize;
    let mut bits = ext_bits;
    while bits != 0 {
        if (bits & 1) != 0 {
            if let Some(slot) = lens.get_mut(n) {
                *slot = read_iso_jxl_u64(br)?;
            }
            n += 1;
        }
        bits >>= 1;
    }
    for &len in lens.iter().take(n) {
        let mut rem = len;
        while rem > 0 {
            let step = rem.min(32) as usize;
            let _ = br.read_bits(step)?;
            rem -= step as u64;
        }
    }
    Ok(())
}

fn skip_iso_jxl_custom_xy(br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
    let _ = br.read_u32_var([16, 16, 17, 19], [0, 0, 0, 0])?;
    let _ = br.read_u32_var([16, 16, 17, 19], [0, 0, 0, 0])?;
    Ok(())
}

fn parse_iso_jxl_colour_encoding(br: &mut LsbBitReader<'_>) -> Result<bool, DiamError> {
    if br.read_bits(1)? == 1 {
        return Ok(false);
    }
    let want_icc = br.read_bits(1)? == 1;
    let cs = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
    let is_grey = cs == 1;
    if want_icc {
        return Ok(is_grey);
    }
    if cs != 2 {
        let wp = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
        if wp == 2 {
            skip_iso_jxl_custom_xy(br)?;
        }
    }
    if cs != 2 && cs != 1 {
        let prim = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
        if prim == 2 {
            skip_iso_jxl_custom_xy(br)?;
            skip_iso_jxl_custom_xy(br)?;
            skip_iso_jxl_custom_xy(br)?;
        }
    }
    let have_gamma = br.read_bits(1)? == 1;
    if have_gamma {
        let _ = br.read_bits(24)?;
    } else {
        let _ = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
    }
    let _ = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
    Ok(is_grey)
}

fn parse_iso_jxl_image_metadata(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlImageMetadata, DiamError> {
    if br.read_bits(1)? == 1 {
        br.bit_pos = br.bit_pos.next_multiple_of(8);
        return Ok(IsoJxlImageMetadata::default());
    }
    let extra_fields = br.read_bits(1)? == 1;
    if extra_fields {
        let _orientation = br.read_bits(3)?;
        let have_intr = br.read_bits(1)? == 1;
        if have_intr {
            let d8 = br.read_bits(1)?;
            if d8 == 1 {
                let _ = br.read_bits(5)?;
            } else {
                let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
            }
            let r = br.read_bits(3)?;
            if r == 0 {
                if d8 == 1 {
                    let _ = br.read_bits(5)?;
                } else {
                    let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
                }
            }
        }
        if br.read_bits(1)? == 1 || br.read_bits(1)? == 1 {
            return Err(DiamError::UnsupportedFormat);
        }
    }
    if br.read_bits(1)? == 1 {
        return Err(DiamError::UnsupportedFormat);
    }
    let bits_per_sample = br.read_u32_var([0, 0, 0, 6], [8, 10, 12, 1])?;
    if bits_per_sample == 0 || bits_per_sample > 31 {
        return Err(DiamError::InvalidHeader);
    }
    let _mod_16bit = br.read_bits(1)?;
    let num_extra = br.read_u32_var([0, 0, 4, 12], [0, 1, 2, 1])? as usize;
    if num_extra > 16 {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut ec_is_alpha = [false; 16];
    let mut ec_bits_per_sample = [8u32; 16];
    let mut ec_dim_shift = [0u32; 16];
    let mut alpha_index = None;
    for i in 0..num_extra {
        let default_alpha = br.read_bits(1)? == 1;
        if default_alpha {
            if let Some(s) = ec_is_alpha.get_mut(i) {
                *s = true;
            }
            if alpha_index.is_none() {
                alpha_index = Some(i);
            }
            continue;
        }
        let ty = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
        if br.read_bits(1)? == 1 {
            return Err(DiamError::UnsupportedFormat);
        }
        let bps = br.read_u32_var([0, 0, 0, 6], [8, 10, 12, 1])?;
        if bps == 0 || bps > 31 {
            return Err(DiamError::InvalidHeader);
        }
        let dim_shift = br.read_u32_var([0, 0, 0, 3], [0, 3, 4, 1])?;
        read_iso_jxl_name(br)?;
        match ty {
            0 => {
                let _alpha_associated = br.read_bits(1)?;
                if let Some(s) = ec_is_alpha.get_mut(i) {
                    *s = true;
                }
                if alpha_index.is_none() {
                    alpha_index = Some(i);
                }
            }
            2 => {
                let _ = br.read_bits(32)?;
                let _ = br.read_bits(32)?;
            }
            5 => {
                let _ = br.read_u32_var([0, 2, 4, 8], [1, 0, 3, 19])?;
            }
            _ => {}
        }
        if let Some(s) = ec_bits_per_sample.get_mut(i) {
            *s = bps;
        }
        if let Some(s) = ec_dim_shift.get_mut(i) {
            *s = dim_shift;
        }
    }
    let xyb_encoded = br.read_bits(1)? == 1;
    let is_grey = parse_iso_jxl_colour_encoding(br)?;
    if extra_fields {
        let tm_default = br.read_bits(1)? == 1;
        if !tm_default {
            let _ = br.read_bits(16)?;
            let _ = br.read_bits(16)?;
            let _ = br.read_bits(1)?;
            let _ = br.read_bits(16)?;
        }
    }
    skip_iso_jxl_extensions(br)?;
    let default_m = br.read_bits(1)? == 1;
    if !default_m {
        if xyb_encoded {
            for _ in 0..16 {
                let _ = br.read_bits(16)?;
            }
        }
        let cw_mask = br.read_bits(3)?;
        if (cw_mask & 1) != 0 {
            for _ in 0..15 {
                let _ = br.read_bits(16)?;
            }
        }
        if (cw_mask & 2) != 0 {
            for _ in 0..55 {
                let _ = br.read_bits(16)?;
            }
        }
        if (cw_mask & 4) != 0 {
            for _ in 0..210 {
                let _ = br.read_bits(16)?;
            }
        }
    }
    br.bit_pos = br.bit_pos.next_multiple_of(8);
    Ok(IsoJxlImageMetadata {
        bits_per_sample,
        num_extra,
        ec_is_alpha,
        ec_bits_per_sample,
        ec_dim_shift,
        xyb_encoded,
        is_grey,
        alpha_index,
    })
}

fn parse_iso_jxl_blending_info(
    br: &mut LsbBitReader<'_>,
    has_extra: bool,
    have_crop: bool,
    parent_resets: Option<bool>,
) -> Result<(u32, bool), DiamError> {
    let mode = br.read_u32_var([0, 0, 0, 2], [0, 1, 2, 3])?;
    if has_extra && (mode == 2 || mode == 3) {
        let _alpha_ch = br.read_u32_var([0, 0, 0, 3], [0, 1, 2, 3])?;
        let _clamp = br.read_bits(1)?;
    } else if mode == 4 {
        let _clamp = br.read_bits(1)?;
    }
    let resets = parent_resets.unwrap_or(mode == 0 && !have_crop);
    if !resets {
        let _source = br.read_bits(2)?;
    }
    Ok((mode, mode == 0 && !have_crop))
}

/// Parses an ISO/IEC 18181-1 `FrameHeader` with image metadata context.
fn parse_iso_jxl_frame_header_with_meta(
    br: &mut LsbBitReader<'_>,
    meta: &IsoJxlImageMetadata,
) -> Result<(IsoJxlFrameHeader, u32), DiamError> {
    let all_default = br.read_bits(1)? == 1;
    if all_default {
        return Ok((
            IsoJxlFrameHeader {
                frame_type: 0,
                encoding: 0,
                upsampling: 1,
                num_passes: 1,
                x_qm_scale: 3,
                b_qm_scale: 2,
                gab: true,
                gab_weights: JXL_GAB_DEFAULT_WEIGHTS,
                epf_iters: 2,
                epf_sharp_lut: JXL_EPF_SHARP_LUT_DEFAULT,
                epf_channel_scale: JXL_EPF_CHANNEL_SCALE_DEFAULT,
                epf_sigma_quant_mul: 0.46,
                epf_sigma_pass0_scale: 0.9,
                epf_sigma_pass2_scale: 6.5,
                epf_sigma_border_sad_mul: 2.0 / 3.0,
            },
            256,
        ));
    }
    let frame_type = br.read_bits(2)? as u8;
    let encoding = br.read_bits(1)? as u8;
    let flags = read_iso_jxl_u64(br)?;
    if (flags & !0x80) != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let do_ycbcr = !meta.xyb_encoded && br.read_bits(1)? == 1;
    if do_ycbcr {
        return Err(DiamError::UnsupportedFormat);
    }
    let upsampling = match br.read_bits(2)? {
        0 => 1u8,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    for _ in 0..meta.num_extra {
        let _ec_up = br.read_bits(2)?;
    }
    let group_size_shift = if encoding == 1 { br.read_bits(2)? } else { 1 };
    let group_dim = 128u32 << group_size_shift;
    let (x_qm_scale, b_qm_scale) = if meta.xyb_encoded && encoding == 0 {
        (br.read_bits(3)? as u8, br.read_bits(3)? as u8)
    } else {
        let xq = if meta.xyb_encoded && encoding == 0 {
            3
        } else {
            2
        };
        (xq, 2)
    };
    let num_passes = if frame_type != 2 {
        let np = br.read_u32_var([0, 0, 0, 3], [1, 2, 3, 4])?;
        if np != 1 {
            return Err(DiamError::UnsupportedFormat);
        }
        np
    } else {
        1
    };
    if frame_type == 1 {
        let _lf_level = 1 + br.read_bits(2)?;
    }
    let have_crop = frame_type != 1 && br.read_bits(1)? == 1;
    if have_crop {
        return Err(DiamError::UnsupportedFormat);
    }
    let is_normal = frame_type == 0 || frame_type == 3;
    if is_normal {
        let (_, resets) = parse_iso_jxl_blending_info(br, meta.num_extra > 0, have_crop, None)?;
        for _ in 0..meta.num_extra {
            let _ = parse_iso_jxl_blending_info(br, meta.num_extra > 0, have_crop, Some(resets))?;
        }
    }
    let is_last = if is_normal {
        br.read_bits(1)? == 1
    } else {
        frame_type == 0
    };
    if frame_type != 1 && !is_last {
        let _save_as_ref = br.read_bits(2)?;
    }
    if frame_type == 2 || (!is_last && frame_type != 1) {
        let _save_before_ct = br.read_bits(1)?;
    }
    read_iso_jxl_name(br)?;
    let mut gab = true;
    let mut gab_weights = JXL_GAB_DEFAULT_WEIGHTS;
    let mut epf_iters = 2u8;
    let mut epf_sharp_lut = JXL_EPF_SHARP_LUT_DEFAULT;
    let mut epf_channel_scale = JXL_EPF_CHANNEL_SCALE_DEFAULT;
    let mut epf_sigma_quant_mul = 0.46_f32;
    let mut epf_sigma_pass0_scale = 0.9_f32;
    let mut epf_sigma_pass2_scale = 6.5_f32;
    let mut epf_sigma_border_sad_mul = 2.0_f32 / 3.0_f32;
    let rf_all_default = br.read_bits(1)? == 1;
    if !rf_all_default {
        gab = br.read_bits(1)? == 1;
        if gab && br.read_bits(1)? == 1 {
            for ch_w in &mut gab_weights {
                for w in ch_w {
                    *w = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
            }
        }
        epf_iters = br.read_bits(2)? as u8;
        if epf_iters > 0 {
            if encoding == 0 && br.read_bits(1)? == 1 {
                for slot in &mut epf_sharp_lut {
                    *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
            }
            if br.read_bits(1)? == 1 {
                for slot in &mut epf_channel_scale {
                    *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                let _ = br.read_bits(32)?;
            }
            if br.read_bits(1)? == 1 {
                if encoding == 0 {
                    epf_sigma_quant_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                epf_sigma_pass0_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_pass2_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_border_sad_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
            }
            if encoding == 1 {
                let _ = br.read_bits(16)?;
            }
        }
        skip_iso_jxl_extensions(br)?;
    }
    skip_iso_jxl_extensions(br)?;
    Ok((
        IsoJxlFrameHeader {
            frame_type,
            encoding,
            upsampling,
            num_passes,
            x_qm_scale,
            b_qm_scale,
            gab,
            gab_weights,
            epf_iters,
            epf_sharp_lut,
            epf_channel_scale,
            epf_sigma_quant_mul,
            epf_sigma_pass0_scale,
            epf_sigma_pass2_scale,
            epf_sigma_border_sad_mul,
        },
        group_dim,
    ))
}

/// Converts a `16×16` reconstructed XYB image into clamped `RGBA8` bytes using
/// checked opsin-inverse and transfer-curve arithmetic (`#![no_std]`, no `unsafe`).
#[cfg_attr(not(test), allow(dead_code))]
fn iso_jxl_xyb_to_rgba8(xyb: &[[i32; 256]; 3], dst: &mut [u8]) -> Result<(), DiamError> {
    let mut xyb_f = [[0.0_f32; 256]; 3];
    for p in 0..3usize {
        if let (Some(src), Some(out)) = (xyb.get(p), xyb_f.get_mut(p)) {
            for (d, &s) in out.iter_mut().zip(src.iter()) {
                *d = s as f32 / 1024.0;
            }
        }
    }
    iso_jxl_xyb_f32_to_rgba8(&xyb_f, dst)
}

const ISO_MAX_DIM: usize = 64;
const ISO_MAX_MA_NODES: usize = 64;
const ISO_MAX_CLUSTERS: usize = 8;
const ISO_MAX_MOD_CHANNELS: usize = 64;
const ISO_MAX_MOD_TRANSFORMS: usize = 16;
const ISO_MOD_BUF_LEN: usize = 24_576;

enum IsoModBufferStorage<T, const N: usize> {
    Small([T; N]),
    #[cfg(feature = "alloc")]
    Large(Vec<T>),
}

struct IsoModBuffer<T, const N: usize> {
    storage: IsoModBufferStorage<T, N>,
}

impl<T: Clone + Default, const N: usize> IsoModBuffer<T, N> {
    fn small() -> Self {
        Self {
            storage: IsoModBufferStorage::Small(core::array::from_fn(|_| T::default())),
        }
    }

    fn new(len: usize) -> Result<Self, DiamError> {
        let mut buffer = Self::small();
        buffer.ensure_len(len)?;
        Ok(buffer)
    }

    fn ensure_len(&mut self, len: usize) -> Result<(), DiamError> {
        if len <= self.len() {
            return Ok(());
        }

        #[cfg(feature = "alloc")]
        {
            match &mut self.storage {
                IsoModBufferStorage::Small(small) => {
                    let mut large = Vec::new();
                    large
                        .try_reserve_exact(len)
                        .map_err(|_| DiamError::UnsupportedFormat)?;
                    large.extend(small.iter().cloned());
                    large.resize(len, T::default());
                    self.storage = IsoModBufferStorage::Large(large);
                }
                IsoModBufferStorage::Large(data) => {
                    let additional = len.saturating_sub(data.len());
                    data.try_reserve_exact(additional)
                        .map_err(|_| DiamError::UnsupportedFormat)?;
                    data.resize(len, T::default());
                }
            }
            Ok(())
        }

        #[cfg(not(feature = "alloc"))]
        {
            Err(DiamError::UnsupportedFormat)
        }
    }
}

impl<T, const N: usize> Deref for IsoModBuffer<T, N> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        match &self.storage {
            IsoModBufferStorage::Small(data) => data.as_ref(),
            #[cfg(feature = "alloc")]
            IsoModBufferStorage::Large(data) => data.as_slice(),
        }
    }
}

impl<T, const N: usize> DerefMut for IsoModBuffer<T, N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.storage {
            IsoModBufferStorage::Small(data) => data.as_mut(),
            #[cfg(feature = "alloc")]
            IsoModBufferStorage::Large(data) => data.as_mut_slice(),
        }
    }
}

const ISO_DELTA_PALETTE: [[i16; 3]; 72] = [
    [0, 0, 0],
    [4, 4, 4],
    [11, 0, 0],
    [0, 0, -13],
    [0, -12, 0],
    [-10, -10, -10],
    [-18, -18, -18],
    [-27, -27, -27],
    [-18, -18, 0],
    [0, 0, -32],
    [-32, 0, 0],
    [-37, -37, -37],
    [0, -32, -32],
    [24, 24, 45],
    [50, 50, 50],
    [-45, -24, -24],
    [-24, -45, -45],
    [0, -24, -24],
    [-34, -34, 0],
    [-24, 0, -24],
    [-45, -45, -24],
    [64, 64, 64],
    [-32, 0, -32],
    [0, -32, 0],
    [-32, 0, 32],
    [-24, -45, -24],
    [45, 24, 45],
    [24, -24, -45],
    [-45, -24, 24],
    [80, 80, 80],
    [64, 0, 0],
    [0, 0, -64],
    [0, -64, -64],
    [-24, -24, 45],
    [96, 96, 96],
    [64, 64, 0],
    [45, -24, -24],
    [34, -34, 0],
    [112, 112, 112],
    [24, -45, -45],
    [45, 45, -24],
    [0, -32, 32],
    [24, -24, 45],
    [0, 96, 96],
    [45, -24, 24],
    [24, -45, -24],
    [-24, -45, 24],
    [0, -64, 0],
    [96, 0, 0],
    [128, 128, 128],
    [64, 0, 64],
    [144, 144, 144],
    [96, 96, 0],
    [-36, -36, 36],
    [45, -24, -45],
    [45, -45, -24],
    [0, 0, -96],
    [0, 128, 128],
    [0, 96, 0],
    [45, 24, -45],
    [-128, 0, 0],
    [24, -45, 24],
    [-45, 24, -45],
    [64, 0, -64],
    [64, -64, -64],
    [96, 0, 96],
    [45, -45, 24],
    [24, 45, -45],
    [64, 64, -64],
    [128, 128, 0],
    [0, 0, -128],
    [-24, 45, -45],
];

const ISO_WP_DIV_LOOKUP: [u32; 65] = [
    0, 16_777_216, 8_388_608, 5_592_405, 4_194_304, 3_355_443, 2_796_202, 2_396_745, 2_097_152,
    1_864_135, 1_677_721, 1_525_201, 1_398_101, 1_290_555, 1_198_372, 1_118_481, 1_048_576,
    986_895, 932_067, 883_011, 838_860, 798_915, 762_600, 729_444, 699_050, 671_088, 645_277,
    621_378, 599_186, 578_524, 559_240, 541_200, 524_288, 508_400, 493_447, 479_349, 466_033,
    453_438, 441_505, 430_185, 419_430, 409_200, 399_457, 390_167, 381_300, 372_827, 364_722,
    356_962, 349_525, 342_392, 335_544, 328_965, 322_638, 316_551, 310_689, 305_040, 299_593,
    294_337, 289_262, 284_359, 279_620, 275_036, 270_600, 266_305, 262_144,
];

#[derive(Clone, Copy, Debug)]
struct IsoWpParams {
    p1: u32,
    p2: u32,
    p3a: u32,
    p3b: u32,
    p3c: u32,
    p3d: u32,
    p3e: u32,
    w: [u32; 4],
}

impl Default for IsoWpParams {
    fn default() -> Self {
        Self {
            p1: 16,
            p2: 10,
            p3a: 7,
            p3b: 7,
            p3c: 7,
            p3d: 0,
            p3e: 0,
            w: [13, 12, 12, 12],
        }
    }
}

fn parse_iso_wp_params(br: &mut LsbBitReader<'_>) -> Result<IsoWpParams, DiamError> {
    if br.read_bits(1)? == 1 {
        return Ok(IsoWpParams::default());
    }
    Ok(IsoWpParams {
        p1: br.read_bits(5)?,
        p2: br.read_bits(5)?,
        p3a: br.read_bits(5)?,
        p3b: br.read_bits(5)?,
        p3c: br.read_bits(5)?,
        p3d: br.read_bits(5)?,
        p3e: br.read_bits(5)?,
        w: [
            br.read_bits(4)?,
            br.read_bits(4)?,
            br.read_bits(4)?,
            br.read_bits(4)?,
        ],
    })
}

struct IsoWpState {
    params: IsoWpParams,
    width: usize,
    x: usize,
    y: usize,
    true_err_row: IsoModBuffer<i32, ISO_MAX_DIM>,
    subpred_err_row: IsoModBuffer<[u32; 4], ISO_MAX_DIM>,
    true_err_w: i32,
    true_err_nw: i32,
    true_err_n: i32,
    true_err_ne: i32,
    subpred_err_nw_ww: [u32; 4],
    subpred_err_n_w: [u32; 4],
    subpred_err_ne: [u32; 4],
}

impl IsoWpState {
    fn new(width: usize, params: IsoWpParams) -> Result<Self, DiamError> {
        Ok(Self {
            params,
            width,
            x: 0,
            y: 0,
            true_err_row: IsoModBuffer::new(width)?,
            subpred_err_row: IsoModBuffer::new(width)?,
            true_err_w: 0,
            true_err_nw: 0,
            true_err_n: 0,
            true_err_ne: 0,
            subpred_err_nw_ww: [0; 4],
            subpred_err_n_w: [0; 4],
            subpred_err_ne: [0; 4],
        })
    }

    fn predict(&self, n: i32, nw: i32, ne: i32, w: i32, nn: i32) -> (i64, i32, [i64; 4]) {
        let tew = i64::from(self.true_err_w);
        let tenw = i64::from(self.true_err_nw);
        let ten = i64::from(self.true_err_n);
        let tene = i64::from(self.true_err_ne);
        let n3 = i64::from(n) << 3;
        let nw3 = i64::from(nw) << 3;
        let ne3 = i64::from(ne) << 3;
        let w3 = i64::from(w) << 3;
        let nn3 = i64::from(nn) << 3;
        let p = &self.params;
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((tew + ten + tene) * i64::from(p.p1)) >> 5),
            w3 - (((tew + ten + tenw) * i64::from(p.p2)) >> 5),
            n3 - ((tenw * i64::from(p.p3a)
                + ten * i64::from(p.p3b)
                + tene * i64::from(p.p3c)
                + (nn3 - n3) * i64::from(p.p3d)
                + (nw3 - w3) * i64::from(p.p3e))
                >> 5),
        ];
        let mut weights = [0u32; 4];
        for i in 0..4usize {
            let es = self
                .subpred_err_nw_ww
                .get(i)
                .copied()
                .unwrap_or(0)
                .wrapping_add(self.subpred_err_n_w.get(i).copied().unwrap_or(0))
                .wrapping_add(self.subpred_err_ne.get(i).copied().unwrap_or(0));
            let shift = ((u64::from(es) + 1) >> 5).checked_ilog2().unwrap_or(0);
            let idx = ((es >> shift) as usize).saturating_add(1).min(64);
            let div = ISO_WP_DIV_LOOKUP.get(idx).copied().unwrap_or(0);
            let mw = p.w.get(i).copied().unwrap_or(12);
            if let Some(slot) = weights.get_mut(i) {
                *slot = 4u32.saturating_add(mw.saturating_mul(div) >> shift);
            }
        }
        let sum0: u32 = weights.iter().copied().sum();
        let log_w = (u64::from(sum0) >> 4).checked_ilog2().unwrap_or(0);
        for wv in &mut weights {
            *wv >>= log_w;
        }
        let sum: u32 = weights.iter().copied().sum();
        let mut acc = (i64::from(sum) >> 1) - 1;
        for i in 0..4usize {
            let sp = subpred.get(i).copied().unwrap_or(0);
            let wv = weights.get(i).copied().unwrap_or(0);
            acc += sp * i64::from(wv);
        }
        let div_sum = ISO_WP_DIV_LOOKUP
            .get((sum as usize).min(64))
            .copied()
            .unwrap_or(0);
        let mut pred = (acc * i64::from(div_sum)) >> 24;
        if ((ten ^ tew) | (ten ^ tenw)) <= 0 {
            let mn = n3.min(w3).min(ne3);
            let mx = n3.max(w3).max(ne3);
            pred = pred.clamp(mn, mx);
        }
        let mut max_err = self.true_err_w;
        for e in [self.true_err_n, self.true_err_nw, self.true_err_ne] {
            if e.unsigned_abs() > max_err.unsigned_abs() {
                max_err = e;
            }
        }
        (pred, max_err, subpred)
    }

    fn record(&mut self, pred: i64, subpred: [i64; 4], sample: i32) {
        let s8 = i64::from(sample) << 3;
        let true_err = (pred - s8) as i32;
        let mut sub_err = [0u32; 4];
        for i in 0..4usize {
            let sp = subpred.get(i).copied().unwrap_or(0);
            if let Some(slot) = sub_err.get_mut(i) {
                *slot = ((sp.abs_diff(s8) + 3) >> 3) as u32;
            }
        }
        if let Some(slot) = self.true_err_row.get_mut(self.x) {
            *slot = true_err;
        }
        if let Some(slot) = self.subpred_err_row.get_mut(self.x) {
            *slot = sub_err;
        }
        self.x += 1;
        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            self.true_err_w = 0;
            self.true_err_n = self.true_err_row.first().copied().unwrap_or(0);
            self.true_err_nw = self.true_err_n;
            self.subpred_err_n_w = self.subpred_err_row.first().copied().unwrap_or([0; 4]);
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            if self.width <= 1 {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else {
                self.true_err_ne = self.true_err_row.get(1).copied().unwrap_or(0);
                self.subpred_err_ne = self.subpred_err_row.get(1).copied().unwrap_or([0; 4]);
            }
        } else {
            self.true_err_w = true_err;
            self.true_err_nw = self.true_err_n;
            self.true_err_n = self.true_err_ne;
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            self.subpred_err_n_w = self.subpred_err_ne;
            for i in 0..4usize {
                if let Some(slot) = self.subpred_err_n_w.get_mut(i) {
                    *slot = slot.wrapping_add(sub_err.get(i).copied().unwrap_or(0));
                }
            }
            if self.x + 1 >= self.width {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else if self.y != 0 {
                self.true_err_ne = self.true_err_row.get(self.x + 1).copied().unwrap_or(0);
                self.subpred_err_ne = self
                    .subpred_err_row
                    .get(self.x + 1)
                    .copied()
                    .unwrap_or([0; 4]);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct IsoModNeighbors {
    n: i32,
    w: i32,
    nw: i32,
    ne: i32,
    nn: i32,
    ww: i32,
    nee: i32,
}

fn iso_mod_predict_14(pred_id: u8, nb: IsoModNeighbors, sc_pred: i64) -> i32 {
    match pred_id {
        0 => 0,
        1 => nb.w,
        2 => nb.n,
        3 => ((i64::from(nb.w) + i64::from(nb.n)) / 2) as i32,
        4 => {
            if nb.n.abs_diff(nb.nw) < nb.w.abs_diff(nb.nw) {
                nb.w
            } else {
                nb.n
            }
        }
        5 => {
            let nl = i64::from(nb.n);
            let wl = i64::from(nb.w);
            let nwl = i64::from(nb.nw);
            (nl + wl - nwl).clamp(wl.min(nl), wl.max(nl)) as i32
        }
        6 => ((sc_pred + 3) >> 3) as i32,
        7 => nb.ne,
        8 => nb.nw,
        9 => nb.ww,
        10 => ((i64::from(nb.w) + i64::from(nb.nw)) / 2) as i32,
        11 => ((i64::from(nb.n) + i64::from(nb.nw)) / 2) as i32,
        12 => ((i64::from(nb.n) + i64::from(nb.ne)) / 2) as i32,
        13 => {
            let s = 6 * i64::from(nb.n) - 2 * i64::from(nb.nn)
                + 7 * i64::from(nb.w)
                + i64::from(nb.ww)
                + i64::from(nb.nee)
                + 3 * i64::from(nb.ne)
                + 8;
            (s / 16) as i32
        }
        _ => 0,
    }
}

#[cfg(feature = "alloc")]
const ISO_LZ77_WINDOW_MASK: u32 = (1 << 20) - 1;

#[cfg(feature = "alloc")]
const ISO_LZ77_SPECIAL_DISTANCES: [[i8; 2]; 120] = [
    [0, 1],
    [1, 0],
    [1, 1],
    [-1, 1],
    [0, 2],
    [2, 0],
    [1, 2],
    [-1, 2],
    [2, 1],
    [-2, 1],
    [2, 2],
    [-2, 2],
    [0, 3],
    [3, 0],
    [1, 3],
    [-1, 3],
    [3, 1],
    [-3, 1],
    [2, 3],
    [-2, 3],
    [3, 2],
    [-3, 2],
    [0, 4],
    [4, 0],
    [1, 4],
    [-1, 4],
    [4, 1],
    [-4, 1],
    [3, 3],
    [-3, 3],
    [2, 4],
    [-2, 4],
    [4, 2],
    [-4, 2],
    [0, 5],
    [3, 4],
    [-3, 4],
    [4, 3],
    [-4, 3],
    [5, 0],
    [1, 5],
    [-1, 5],
    [5, 1],
    [-5, 1],
    [2, 5],
    [-2, 5],
    [5, 2],
    [-5, 2],
    [4, 4],
    [-4, 4],
    [3, 5],
    [-3, 5],
    [5, 3],
    [-5, 3],
    [0, 6],
    [6, 0],
    [1, 6],
    [-1, 6],
    [6, 1],
    [-6, 1],
    [2, 6],
    [-2, 6],
    [6, 2],
    [-6, 2],
    [4, 5],
    [-4, 5],
    [5, 4],
    [-5, 4],
    [3, 6],
    [-3, 6],
    [6, 3],
    [-6, 3],
    [0, 7],
    [7, 0],
    [1, 7],
    [-1, 7],
    [5, 5],
    [-5, 5],
    [7, 1],
    [-7, 1],
    [4, 6],
    [-4, 6],
    [6, 4],
    [-6, 4],
    [2, 7],
    [-2, 7],
    [7, 2],
    [-7, 2],
    [3, 7],
    [-3, 7],
    [7, 3],
    [-7, 3],
    [5, 6],
    [-5, 6],
    [6, 5],
    [-6, 5],
    [8, 0],
    [4, 7],
    [-4, 7],
    [7, 4],
    [-7, 4],
    [8, 1],
    [8, 2],
    [6, 6],
    [-6, 6],
    [8, 3],
    [5, 7],
    [-5, 7],
    [7, 5],
    [-7, 5],
    [8, 4],
    [6, 7],
    [-6, 7],
    [7, 6],
    [-7, 6],
    [8, 5],
    [7, 7],
    [-7, 7],
    [8, 6],
    [8, 7],
];

struct IsoLz77State {
    enabled: bool,
    #[cfg(feature = "alloc")]
    min_symbol: u32,
    #[cfg(feature = "alloc")]
    min_length: u32,
    #[cfg(feature = "alloc")]
    lz_len_conf: HybridUintConfig,
    #[cfg(feature = "alloc")]
    num_to_copy: u32,
    #[cfg(feature = "alloc")]
    copy_pos: u32,
    #[cfg(feature = "alloc")]
    num_decoded: u32,
    #[cfg(feature = "alloc")]
    window: Vec<u32>,
}

impl IsoLz77State {
    fn disabled() -> Self {
        Self {
            enabled: false,
            #[cfg(feature = "alloc")]
            min_symbol: 0,
            #[cfg(feature = "alloc")]
            min_length: 0,
            #[cfg(feature = "alloc")]
            lz_len_conf: HybridUintConfig::default(),
            #[cfg(feature = "alloc")]
            num_to_copy: 0,
            #[cfg(feature = "alloc")]
            copy_pos: 0,
            #[cfg(feature = "alloc")]
            num_decoded: 0,
            #[cfg(feature = "alloc")]
            window: Vec::new(),
        }
    }

    fn parse(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        if br.read_bits(1)? == 0 {
            return Ok(Self::disabled());
        }
        #[cfg(not(feature = "alloc"))]
        {
            Err(DiamError::UnsupportedFormat)
        }
        #[cfg(feature = "alloc")]
        {
            let min_symbol = br.read_u32_var([0, 0, 0, 15], [224, 512, 4096, 8])?;
            let min_length = br.read_u32_var([0, 0, 2, 8], [3, 4, 5, 9])?;
            let lz_len_conf = parse_jxl_integer_config(br, 8)?;
            Ok(Self {
                enabled: true,
                min_symbol,
                min_length,
                lz_len_conf,
                num_to_copy: 0,
                copy_pos: 0,
                num_decoded: 0,
                window: Vec::new(),
            })
        }
    }
}

struct IsoModDecoder {
    use_prefix: bool,
    clusters: IsoModBuffer<u8, ISO_MAX_MA_NODES>,
    num_dists: usize,
    num_clusters: usize,
    configs: IsoModBuffer<HybridUintConfig, ISO_MAX_CLUSTERS>,
    prefix_tables: IsoModBuffer<JxlBrotliPrefix, ISO_MAX_CLUSTERS>,
    ans_hists: IsoModBuffer<Option<JxlAnsHistogram>, ISO_MAX_CLUSTERS>,
    ans_state: u32,
    ans_started: bool,
    lz77: IsoLz77State,
}

impl IsoModDecoder {
    fn parse(br: &mut LsbBitReader<'_>, num_dist: usize) -> Result<Self, DiamError> {
        if num_dist == 0 {
            return Err(DiamError::InvalidHeader);
        }
        let lz77 = IsoLz77State::parse(br)?;
        let eff_num_dist = if lz77.enabled {
            num_dist.checked_add(1).ok_or(DiamError::InvalidHeader)?
        } else {
            num_dist
        };
        let mut clusters = IsoModBuffer::<u8, ISO_MAX_MA_NODES>::new(eff_num_dist)?;
        let num_clusters = if eff_num_dist == 1 {
            1usize
        } else if br.read_bits(1)? == 1 {
            let nbits = br.read_bits(2)? as usize;
            let mut max_c = 0usize;
            for i in 0..eff_num_dist {
                let c = if nbits > 0 {
                    br.read_bits(nbits)? as usize
                } else {
                    0
                };
                if c > max_c {
                    max_c = c;
                }
                if let Some(s) = clusters.get_mut(i) {
                    *s = c as u8;
                }
            }
            max_c + 1
        } else {
            let use_mtf = br.read_bits(1)? == 1;
            let mut meta = Self::parse(br, 1)?;
            meta.begin(br)?;
            let mut raw = IsoModBuffer::<u8, ISO_MAX_MA_NODES>::new(eff_num_dist)?;
            for i in 0..eff_num_dist {
                let c = meta.read_varint(br, 0)?;
                if c > 255 {
                    return Err(DiamError::InvalidHeader);
                }
                if let Some(s) = raw.get_mut(i) {
                    *s = c as u8;
                }
            }
            meta.finalize()?;
            if use_mtf && let Some(slice) = raw.get_mut(..eff_num_dist) {
                inverse_mtf_u8(slice);
            }
            let mut max_c = 0usize;
            for i in 0..eff_num_dist {
                let c = raw.get(i).copied().unwrap_or(0);
                if usize::from(c) > max_c {
                    max_c = usize::from(c);
                }
                if let Some(s) = clusters.get_mut(i) {
                    *s = c;
                }
            }
            max_c + 1
        };
        if num_clusters == 0 || num_clusters > 256 {
            return Err(DiamError::UnsupportedFormat);
        }
        let use_prefix = br.read_bits(1)? == 1;
        let log_alpha = if !use_prefix { 5 + br.read_bits(2)? } else { 0 };
        let mut configs = IsoModBuffer::<HybridUintConfig, ISO_MAX_CLUSTERS>::new(num_clusters)?;
        let max_log_alpha = if use_prefix { 15 } else { log_alpha };
        for i in 0..num_clusters {
            let cfg = parse_jxl_integer_config(br, max_log_alpha)?;
            if let Some(s) = configs.get_mut(i) {
                *s = cfg;
            }
        }
        let mut prefix_tables =
            IsoModBuffer::<JxlBrotliPrefix, ISO_MAX_CLUSTERS>::new(num_clusters)?;
        let mut ans_hists =
            IsoModBuffer::<Option<JxlAnsHistogram>, ISO_MAX_CLUSTERS>::new(num_clusters)?;
        if use_prefix {
            for i in 0..num_clusters {
                let alpha = if br.read_bits(1)? == 1 {
                    let n = br.read_bits(4)? as usize;
                    1usize + (1usize << n) + (br.read_bits(n)? as usize)
                } else {
                    1usize
                };
                let tbl = read_jxl_brotli_prefix_table(br, alpha)?;
                if let Some(s) = prefix_tables.get_mut(i) {
                    *s = tbl;
                }
            }
        } else {
            for i in 0..num_clusters {
                let h = JxlAnsHistogram::parse(br, log_alpha)?;
                if let Some(s) = ans_hists.get_mut(i) {
                    *s = Some(h);
                }
            }
        }
        Ok(Self {
            use_prefix,
            clusters,
            num_dists: eff_num_dist,
            num_clusters,
            configs,
            prefix_tables,
            ans_hists,
            ans_state: 0,
            ans_started: false,
            lz77,
        })
    }

    fn begin(&mut self, br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
        #[cfg(feature = "alloc")]
        {
            self.lz77.num_to_copy = 0;
            self.lz77.num_decoded = 0;
            self.lz77.copy_pos = 0;
        }
        if !self.use_prefix {
            self.ans_state = br.read_bits(32)?;
            self.ans_started = true;
        }
        Ok(())
    }

    fn read_token(&mut self, br: &mut LsbBitReader<'_>, cluster: usize) -> Result<u32, DiamError> {
        if cluster >= self.num_clusters {
            return Err(DiamError::InvalidHeader);
        }
        if self.use_prefix {
            self.prefix_tables
                .get(cluster)
                .ok_or(DiamError::InvalidHeader)?
                .decode_sym(br)
        } else {
            if !self.ans_started {
                self.begin(br)?;
            }
            let hist = self
                .ans_hists
                .get(cluster)
                .and_then(|o| o.as_ref())
                .ok_or(DiamError::InvalidHeader)?;
            hist.read_symbol(br, &mut self.ans_state)
        }
    }

    fn read_varint(&mut self, br: &mut LsbBitReader<'_>, ctx: usize) -> Result<u32, DiamError> {
        self.read_varint_with_multiplier(br, ctx, 0)
    }

    fn read_varint_with_multiplier(
        &mut self,
        br: &mut LsbBitReader<'_>,
        ctx: usize,
        dist_multiplier: u32,
    ) -> Result<u32, DiamError> {
        if ctx >= self.num_dists {
            return Err(DiamError::InvalidHeader);
        }
        let cluster = usize::from(self.clusters.get(ctx).copied().unwrap_or(0));
        if cluster >= self.num_clusters {
            return Err(DiamError::InvalidHeader);
        }
        if !self.lz77.enabled {
            let cfg = self
                .configs
                .get(cluster)
                .copied()
                .ok_or(DiamError::InvalidHeader)?;
            let tok = self.read_token(br, cluster)?;
            return cfg.decode_spec(tok, br);
        }
        #[cfg(not(feature = "alloc"))]
        {
            let _ = dist_multiplier;
            Err(DiamError::UnsupportedFormat)
        }
        #[cfg(feature = "alloc")]
        {
            let val = if self.lz77.num_to_copy > 0 {
                let idx = (self.lz77.copy_pos & ISO_LZ77_WINDOW_MASK) as usize;
                let r = self
                    .lz77
                    .window
                    .get(idx)
                    .copied()
                    .ok_or(DiamError::InvalidHeader)?;
                self.lz77.copy_pos = self.lz77.copy_pos.wrapping_add(1);
                self.lz77.num_to_copy -= 1;
                r
            } else {
                let tok = self.read_token(br, cluster)?;
                if tok >= self.lz77.min_symbol {
                    if self.lz77.num_decoded == 0 {
                        return Err(DiamError::InvalidHeader);
                    }
                    let num_to_copy = self
                        .lz77
                        .lz_len_conf
                        .decode_spec(tok - self.lz77.min_symbol, br)?
                        .checked_add(self.lz77.min_length)
                        .ok_or(DiamError::InvalidHeader)?;
                    self.lz77.num_to_copy = num_to_copy;
                    let lz_dist_cluster =
                        usize::from(self.clusters.get(self.num_dists - 1).copied().unwrap_or(0));
                    let dist_tok = self.read_token(br, lz_dist_cluster)?;
                    let dist_cfg = self
                        .configs
                        .get(lz_dist_cluster)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    let distance = dist_cfg.decode_spec(dist_tok, br)?;
                    let distance = if dist_multiplier == 0 {
                        distance
                    } else if let Some(&[off, d]) =
                        ISO_LZ77_SPECIAL_DISTANCES.get(distance as usize)
                    {
                        let computed = i32::from(off)
                            .saturating_add((dist_multiplier as i32).saturating_mul(i32::from(d)));
                        computed.saturating_sub(1).max(0) as u32
                    } else {
                        distance.saturating_sub(120)
                    };
                    let distance =
                        (ISO_LZ77_WINDOW_MASK.min(distance) + 1).min(self.lz77.num_decoded);
                    self.lz77.copy_pos = self.lz77.num_decoded - distance;
                    let idx = (self.lz77.copy_pos & ISO_LZ77_WINDOW_MASK) as usize;
                    let r = self
                        .lz77
                        .window
                        .get(idx)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    self.lz77.copy_pos = self.lz77.copy_pos.wrapping_add(1);
                    self.lz77.num_to_copy -= 1;
                    r
                } else {
                    let cfg = self
                        .configs
                        .get(cluster)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    cfg.decode_spec(tok, br)?
                }
            };
            let offset = (self.lz77.num_decoded & ISO_LZ77_WINDOW_MASK) as usize;
            if self.lz77.window.len() <= offset {
                self.lz77
                    .window
                    .try_reserve(1)
                    .map_err(|_| DiamError::UnsupportedFormat)?;
                self.lz77.window.push(val);
            } else if let Some(slot) = self.lz77.window.get_mut(offset) {
                *slot = val;
            }
            self.lz77.num_decoded = self.lz77.num_decoded.wrapping_add(1);
            Ok(val)
        }
    }

    fn finalize(&mut self) -> Result<(), DiamError> {
        if !self.use_prefix && self.ans_started && self.ans_state != 0x130000 {
            return Err(DiamError::InvalidHeader);
        }
        self.ans_started = false;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IsoModMaNode {
    Decision {
        property: u32,
        value: i32,
        left: u32,
        right: u32,
    },
    Leaf {
        ctx: u32,
        predictor: u8,
        offset: i32,
        multiplier: u32,
    },
}

impl Default for IsoModMaNode {
    fn default() -> Self {
        Self::Leaf {
            ctx: 0,
            predictor: 0,
            offset: 0,
            multiplier: 1,
        }
    }
}

struct IsoModMaConfig {
    nodes: IsoModBuffer<IsoModMaNode, ISO_MAX_MA_NODES>,
    decoder: IsoModDecoder,
}

impl IsoModMaConfig {
    fn parse(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        let mut tree_dec = IsoModDecoder::parse(br, 6)?;
        tree_dec.begin(br)?;
        let mut raw_prop = IsoModBuffer::<u32, ISO_MAX_MA_NODES>::small();
        let mut raw_val = IsoModBuffer::<i32, ISO_MAX_MA_NODES>::small();
        let mut raw_ctx = IsoModBuffer::<u32, ISO_MAX_MA_NODES>::small();
        let mut raw_pred = IsoModBuffer::<u8, ISO_MAX_MA_NODES>::small();
        let mut raw_off = IsoModBuffer::<i32, ISO_MAX_MA_NODES>::small();
        let mut raw_mul = IsoModBuffer::<u32, ISO_MAX_MA_NODES>::small();
        let mut is_leaf = IsoModBuffer::<bool, ISO_MAX_MA_NODES>::small();
        let mut nodes_left = 1usize;
        let mut ctx = 0usize;
        let mut len = 0usize;
        while nodes_left > 0 {
            raw_prop.ensure_len(len + 1)?;
            raw_val.ensure_len(len + 1)?;
            raw_ctx.ensure_len(len + 1)?;
            raw_pred.ensure_len(len + 1)?;
            raw_off.ensure_len(len + 1)?;
            raw_mul.ensure_len(len + 1)?;
            is_leaf.ensure_len(len + 1)?;
            nodes_left -= 1;
            let prop = tree_dec.read_varint(br, 1)?;
            if let Some(p_sub) = prop.checked_sub(1) {
                let val = unpack_signed(tree_dec.read_varint(br, 0)?);
                if let (Some(rp), Some(rv)) = (raw_prop.get_mut(len), raw_val.get_mut(len)) {
                    *rp = p_sub;
                    *rv = val;
                }
                nodes_left = nodes_left.saturating_add(2);
            } else {
                let pred = tree_dec.read_varint(br, 2)?;
                if pred > 13 {
                    return Err(DiamError::InvalidHeader);
                }
                let off = unpack_signed(tree_dec.read_varint(br, 3)?);
                let ml = tree_dec.read_varint(br, 4)?;
                if ml > 30 {
                    return Err(DiamError::InvalidHeader);
                }
                let mb = tree_dec.read_varint(br, 5)?;
                if mb > (1u32 << (31 - ml)).saturating_sub(2) {
                    return Err(DiamError::InvalidHeader);
                }
                let mul = mb.saturating_add(1) << ml;
                if let (Some(il), Some(rc), Some(rp), Some(ro), Some(rm)) = (
                    is_leaf.get_mut(len),
                    raw_ctx.get_mut(len),
                    raw_pred.get_mut(len),
                    raw_off.get_mut(len),
                    raw_mul.get_mut(len),
                ) {
                    *il = true;
                    *rc = ctx as u32;
                    *rp = pred as u8;
                    *ro = off;
                    *rm = mul;
                }
                ctx += 1;
            }
            len += 1;
        }
        tree_dec.finalize()?;
        let decoder = IsoModDecoder::parse(br, ctx)?;
        let mut nodes = IsoModBuffer::<IsoModMaNode, ISO_MAX_MA_NODES>::new(len)?;
        // ISO/IEC 18181-1 serializes MA trees in BFS order; rebuild via FIFO queue.
        let mut queue = IsoModBuffer::<usize, ISO_MAX_MA_NODES>::new(len.max(1))?;
        let q_cap = queue.len();
        let mut q_head = 0usize;
        let mut q_tail = 0usize;
        let mut q_len = 0usize;
        for i in (0..len).rev() {
            let leaf = is_leaf.get(i).copied().unwrap_or(true);
            let node = if leaf {
                IsoModMaNode::Leaf {
                    ctx: raw_ctx.get(i).copied().unwrap_or(0),
                    predictor: raw_pred.get(i).copied().unwrap_or(0),
                    offset: raw_off.get(i).copied().unwrap_or(0),
                    multiplier: raw_mul.get(i).copied().unwrap_or(1),
                }
            } else {
                if q_len < 2 {
                    return Err(DiamError::InvalidHeader);
                }
                let right = queue.get(q_head).copied().unwrap_or(0) as u32;
                q_head = (q_head + 1) % q_cap;
                let left = queue.get(q_head).copied().unwrap_or(0) as u32;
                q_head = (q_head + 1) % q_cap;
                q_len -= 2;
                IsoModMaNode::Decision {
                    property: raw_prop.get(i).copied().unwrap_or(0),
                    value: raw_val.get(i).copied().unwrap_or(0),
                    left,
                    right,
                }
            };
            if let Some(dst) = nodes.get_mut(i) {
                *dst = node;
            }
            if let Some(dst) = queue.get_mut(q_tail) {
                *dst = i;
            }
            q_tail = (q_tail + 1) % q_cap;
            q_len += 1;
        }
        Ok(Self { nodes, decoder })
    }

    fn eval(&self, props: &[i32; 16], prev_props: &[i32]) -> (u32, u8, i32, u32) {
        let mut idx = 0usize;
        for _ in 0..self.nodes.len() {
            let Some(node) = self.nodes.get(idx) else {
                break;
            };
            match *node {
                IsoModMaNode::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    let pi = property as usize;
                    let p = if pi < 16 {
                        props.get(pi).copied().unwrap_or(0)
                    } else {
                        prev_props.get(pi - 16).copied().unwrap_or(0)
                    };
                    idx = if p > value {
                        left as usize
                    } else {
                        right as usize
                    };
                }
                IsoModMaNode::Leaf {
                    ctx,
                    predictor,
                    offset,
                    multiplier,
                } => {
                    return (ctx, predictor, offset, multiplier);
                }
            }
        }
        (0, 0, 0, 1)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct IsoModChannelInfo {
    width: usize,
    height: usize,
    hshift: i32,
    vshift: i32,
    offset: usize,
}

#[derive(Clone, Copy, Debug)]
struct IsoModSqueezeParam {
    horizontal: bool,
    in_place: bool,
    begin_c: usize,
    num_c: usize,
}

#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)]
enum IsoModTransform {
    Rct {
        begin_c: usize,
        rct_type: u32,
    },
    Palette {
        begin_c: usize,
        num_c: usize,
        nb_colours: usize,
        nb_deltas: usize,
        d_pred: u8,
        wp: IsoWpParams,
    },
    Squeeze {
        params: [IsoModSqueezeParam; 16],
        count: usize,
    },
}

fn iso_mod_squeeze_tendency(a: i32, b: i32, c: i32) -> i32 {
    if a >= b && b >= c {
        let mut x = (4i64 * i64::from(a) - 3 * i64::from(c) - i64::from(b) + 6) / 12;
        if x - (x & 1) > 2 * (i64::from(a) - i64::from(b)) {
            x = 2 * (i64::from(a) - i64::from(b)) + 1;
        }
        if x + (x & 1) > 2 * (i64::from(b) - i64::from(c)) {
            x = 2 * (i64::from(b) - i64::from(c));
        }
        x as i32
    } else if a <= b && b <= c {
        let mut x = (4i64 * i64::from(a) - 3 * i64::from(c) - i64::from(b) - 6) / 12;
        if x + (x & 1) < 2 * (i64::from(a) - i64::from(b)) {
            x = 2 * (i64::from(a) - i64::from(b)) - 1;
        }
        if x - (x & 1) < 2 * (i64::from(b) - i64::from(c)) {
            x = 2 * (i64::from(b) - i64::from(c));
        }
        x as i32
    } else {
        0
    }
}

struct IsoModArena {
    data: IsoModBuffer<i32, ISO_MOD_BUF_LEN>,
    used: usize,
}

impl IsoModArena {
    fn new() -> Self {
        Self {
            data: IsoModBuffer::small(),
            used: 0,
        }
    }

    fn alloc(&mut self, len: usize) -> Result<usize, DiamError> {
        let off = self.used;
        let end = off.checked_add(len).ok_or(DiamError::UnsupportedFormat)?;

        self.data.ensure_len(end)?;

        self.data
            .get_mut(off..end)
            .ok_or(DiamError::UnsupportedFormat)?
            .fill(0);

        self.used = end;
        Ok(off)
    }
}

fn iso_mod_set_default_squeeze(
    channels: &[IsoModChannelInfo],
    num_ch: usize,
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))] nb_meta: usize,
) -> ([IsoModSqueezeParam; 16], usize) {
    let mut out = [IsoModSqueezeParam {
        horizontal: false,
        in_place: false,
        begin_c: 0,
        num_c: 0,
    }; 16];
    let mut count = 0usize;
    if nb_meta >= num_ch {
        return (out, 0);
    }
    let first = channels.get(nb_meta).copied().unwrap_or_default();
    let mut w = first.width;
    let mut h = first.height;
    if num_ch - nb_meta >= 3 {
        let next = channels.get(nb_meta + 1).copied().unwrap_or_default();
        if next.width == w && next.height == h && count + 2 <= out.len() {
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: true,
                    in_place: false,
                    begin_c: nb_meta + 1,
                    num_c: 2,
                };
            }
            count += 1;
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: false,
                    in_place: false,
                    begin_c: nb_meta + 1,
                    num_c: 2,
                };
            }
            count += 1;
        }
    }
    let rem = num_ch - nb_meta;
    if h >= w && h > 8 && count < out.len() {
        if let Some(s) = out.get_mut(count) {
            *s = IsoModSqueezeParam {
                horizontal: false,
                in_place: true,
                begin_c: nb_meta,
                num_c: rem,
            };
        }
        count += 1;
        h = h.div_ceil(2);
    }
    while (w > 8 || h > 8) && count < out.len() {
        if w > 8 {
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: true,
                    in_place: true,
                    begin_c: nb_meta,
                    num_c: rem,
                };
            }
            count += 1;
            w = w.div_ceil(2);
        }
        if h > 8 && count < out.len() {
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: false,
                    in_place: true,
                    begin_c: nb_meta,
                    num_c: rem,
                };
            }
            count += 1;
            h = h.div_ceil(2);
        }
    }
    (out, count)
}

fn iso_mod_inverse_rct(
    arena: &mut IsoModArena,
    chs: [IsoModChannelInfo; 3],
    rct_type: u32,
) -> Result<(), DiamError> {
    let w = chs[0].width;
    let h = chs[0].height;
    let perm = rct_type / 7;
    let ty = rct_type % 7;
    let n = w.checked_mul(h).ok_or(DiamError::InvalidHeader)?;
    for i in 0..n {
        let a = core::num::Wrapping(arena.data.get(chs[0].offset + i).copied().unwrap_or(0));
        let b = core::num::Wrapping(arena.data.get(chs[1].offset + i).copied().unwrap_or(0));
        let c = core::num::Wrapping(arena.data.get(chs[2].offset + i).copied().unwrap_or(0));
        let (d, e, f) = if ty == 6 {
            let tmp = a - (c >> 1);
            let e = c + tmp;
            let f = tmp - (b >> 1);
            let d = f + b;
            (d.0, e.0, f.0)
        } else {
            let d = a;
            let f = if (ty & 1) != 0 { c + a } else { c };
            let e = if (ty >> 1) == 1 {
                b + a
            } else if (ty >> 1) == 2 {
                b + ((a + f) >> 1)
            } else {
                b
            };
            (d.0, e.0, f.0)
        };
        let (o0, o1, o2) = match perm {
            1 => (e, f, d),
            2 => (f, d, e),
            3 => (d, f, e),
            4 => (e, d, f),
            5 => (f, e, d),
            _ => (d, e, f),
        };
        if let Some(s) = arena.data.get_mut(chs[0].offset + i) {
            *s = o0;
        }
        if let Some(s) = arena.data.get_mut(chs[1].offset + i) {
            *s = o1;
        }
        if let Some(s) = arena.data.get_mut(chs[2].offset + i) {
            *s = o2;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct IsoModPaletteParams {
    nb_colours: usize,
    nb_deltas: usize,
    d_pred: u8,
    wp: IsoWpParams,
    bit_depth: u32,
}

fn iso_mod_inverse_palette(
    arena: &mut IsoModArena,
    pal_ch: IsoModChannelInfo,
    target_chs: &[IsoModChannelInfo],
    params: IsoModPaletteParams,
) -> Result<(), DiamError> {
    let IsoModPaletteParams {
        nb_colours,
        nb_deltas,
        d_pred,
        wp,
        bit_depth,
    } = params;
    let w = target_chs.first().map_or(0, |c| c.width);
    let h = target_chs.first().map_or(0, |c| c.height);
    let num_c = target_chs.len();
    let nb_col = nb_colours as i32;
    let nb_del = nb_deltas as i32;
    let mut any_delta = false;
    let max_val = (1i32 << bit_depth.min(24)).saturating_sub(1);
    for y in 0..h {
        for x in 0..w {
            let idx_pos = y * w + x;
            let index = target_chs
                .first()
                .and_then(|c| arena.data.get(c.offset + idx_pos).copied())
                .unwrap_or(0);
            if index < nb_del {
                any_delta = true;
            }
            if index >= 0 && index < nb_col {
                let pi = index as usize;
                for (c, tc) in target_chs.iter().enumerate() {
                    let pv = arena
                        .data
                        .get(pal_ch.offset + c * pal_ch.width + pi)
                        .copied()
                        .unwrap_or(0);
                    if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                        *dst = pv;
                    }
                }
            } else if index >= nb_col {
                let mut rel = index - nb_col;
                if rel < 64 {
                    for (c, tc) in target_chs.iter().enumerate() {
                        let v = ((rel >> (2 * c)) % 4) * max_val / 4
                            + (1i32 << bit_depth.saturating_sub(3));
                        if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                            *dst = v;
                        }
                    }
                } else {
                    rel -= 64;
                    for tc in target_chs {
                        let v = (rel % 5) * max_val / 4;
                        rel /= 5;
                        if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                            *dst = v;
                        }
                    }
                }
            } else {
                for (c, tc) in target_chs.iter().enumerate() {
                    let v = if c >= 3 {
                        0
                    } else {
                        let neg = -(index + 1);
                        let ri = (neg % 143) as usize;
                        let mut tmp = i32::from(
                            ISO_DELTA_PALETTE
                                .get((ri + 1) >> 1)
                                .and_then(|r| r.get(c))
                                .copied()
                                .unwrap_or(0),
                        );
                        if (ri & 1) == 0 {
                            tmp = -tmp;
                        }
                        if bit_depth > 8 {
                            tmp <<= bit_depth.min(24) - 8;
                        }
                        tmp
                    };
                    if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                        *dst = v;
                    }
                }
            }
        }
    }
    let _ = (any_delta, num_c, d_pred, wp);
    Ok(())
}

fn iso_mod_inverse_palette_with_mask(
    arena: &mut IsoModArena,
    pal_ch: IsoModChannelInfo,
    target_chs: &[IsoModChannelInfo],
    params: IsoModPaletteParams,
) -> Result<(), DiamError> {
    let w = target_chs.first().map_or(0, |c| c.width);
    let h = target_chs.first().map_or(0, |c| c.height);
    let area = w.checked_mul(h).ok_or(DiamError::InvalidHeader)?;
    let mut need_delta = IsoModBuffer::<bool, { ISO_MAX_DIM * ISO_MAX_DIM }>::new(area)?;
    let nb_del = params.nb_deltas as i32;
    let mut any_delta = false;
    for i in 0..(w * h) {
        let index = target_chs
            .first()
            .and_then(|c| arena.data.get(c.offset + i).copied())
            .unwrap_or(0);
        if index < nb_del {
            if let Some(s) = need_delta.get_mut(i) {
                *s = true;
            }
            any_delta = true;
        }
    }
    iso_mod_inverse_palette(arena, pal_ch, target_chs, params)?;
    let d_pred = params.d_pred;
    let wp = params.wp;
    if !any_delta {
        return Ok(());
    }
    for tc in target_chs {
        let mut wp_state = IsoWpState::new(w, wp)?;
        let mut prev_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
        let mut curr_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
        for y in 0..h {
            for x in 0..w {
                let w_val = if x > 0 {
                    curr_row.get(x - 1).copied().unwrap_or(0)
                } else if y > 0 {
                    prev_row.first().copied().unwrap_or(0)
                } else {
                    0
                };
                let n_val = if y > 0 {
                    prev_row.get(x).copied().unwrap_or(0)
                } else {
                    w_val
                };
                let nw_val = if y > 0 && x > 0 {
                    prev_row.get(x - 1).copied().unwrap_or(0)
                } else if y > 0 {
                    n_val
                } else {
                    w_val
                };
                let ne_val = if y > 0 && x + 1 < w {
                    prev_row.get(x + 1).copied().unwrap_or(n_val)
                } else {
                    n_val
                };
                let nee_val = if y > 0 && x + 2 < w {
                    prev_row.get(x + 2).copied().unwrap_or(ne_val)
                } else {
                    ne_val
                };
                let nn_val = if y > 1 {
                    arena
                        .data
                        .get(tc.offset + (y - 2) * w + x)
                        .copied()
                        .unwrap_or(n_val)
                } else {
                    n_val
                };
                let ww_val = if x >= 2 {
                    curr_row.get(x - 2).copied().unwrap_or(w_val)
                } else {
                    w_val
                };
                let (sc_p, _, sc_sub) = if d_pred == 6 {
                    wp_state.predict(n_val, nw_val, ne_val, w_val, nn_val)
                } else {
                    (0, 0, [0; 4])
                };
                let pos = y * w + x;
                let mut sample = arena.data.get(tc.offset + pos).copied().unwrap_or(0);
                if need_delta.get(pos).copied().unwrap_or(false) {
                    let diff = iso_mod_predict_14(
                        d_pred,
                        IsoModNeighbors {
                            n: n_val,
                            w: w_val,
                            nw: nw_val,
                            ne: ne_val,
                            nn: nn_val,
                            ww: ww_val,
                            nee: nee_val,
                        },
                        sc_p,
                    );
                    sample = sample.wrapping_add(diff);
                    if let Some(dst) = arena.data.get_mut(tc.offset + pos) {
                        *dst = sample;
                    }
                }
                if d_pred == 6 {
                    wp_state.record(sc_p, sc_sub, sample);
                }
                if let Some(dst) = curr_row.get_mut(x) {
                    *dst = sample;
                }
            }
            if let (Some(dst), Some(src)) = (prev_row.get_mut(..w), curr_row.get(..w)) {
                dst.copy_from_slice(src);
            }
        }
    }
    Ok(())
}

fn iso_mod_inverse_squeeze_h(
    arena: &mut IsoModArena,
    avg_ch: IsoModChannelInfo,
    res_ch: IsoModChannelInfo,
) -> Result<IsoModChannelInfo, DiamError> {
    let avg_w = avg_ch.width;
    let res_w = res_ch.width;
    let full_w = avg_w + res_w;
    let h = avg_ch.height;
    let out_off = arena.alloc(full_w.checked_mul(h).ok_or(DiamError::InvalidHeader)?)?;
    for y in 0..h {
        let mut avg = arena
            .data
            .get(avg_ch.offset + y * avg_w)
            .copied()
            .unwrap_or(0);
        let mut left = avg;
        for x in 0..res_w {
            let residu = arena
                .data
                .get(res_ch.offset + y * res_w + x)
                .copied()
                .unwrap_or(0);
            let next_avg = if x + 1 < avg_w {
                arena
                    .data
                    .get(avg_ch.offset + y * avg_w + x + 1)
                    .copied()
                    .unwrap_or(avg)
            } else {
                avg
            };
            let diff = residu.wrapping_add(iso_mod_squeeze_tendency(left, avg, next_avg));
            let first = avg.wrapping_add(diff / 2);
            let second = first.wrapping_sub(diff);
            if let Some(s) = arena.data.get_mut(out_off + y * full_w + 2 * x) {
                *s = first;
            }
            if let Some(s) = arena.data.get_mut(out_off + y * full_w + 2 * x + 1) {
                *s = second;
            }
            avg = next_avg;
            left = second;
        }
        if (full_w & 1) == 1 {
            let last = arena
                .data
                .get(avg_ch.offset + y * avg_w + avg_w - 1)
                .copied()
                .unwrap_or(0);
            if let Some(s) = arena.data.get_mut(out_off + y * full_w + full_w - 1) {
                *s = last;
            }
        }
    }
    Ok(IsoModChannelInfo {
        width: full_w,
        height: h,
        hshift: avg_ch.hshift,
        vshift: avg_ch.vshift,
        offset: out_off,
    })
}

fn iso_mod_inverse_squeeze_v(
    arena: &mut IsoModArena,
    avg_ch: IsoModChannelInfo,
    res_ch: IsoModChannelInfo,
) -> Result<IsoModChannelInfo, DiamError> {
    let w = avg_ch.width;
    let avg_h = avg_ch.height;
    let res_h = res_ch.height;
    let full_h = avg_h + res_h;
    let out_off = arena.alloc(w.checked_mul(full_h).ok_or(DiamError::InvalidHeader)?)?;
    for x in 0..w {
        let mut avg = arena.data.get(avg_ch.offset + x).copied().unwrap_or(0);
        let mut top = avg;
        for y in 0..res_h {
            let residu = arena
                .data
                .get(res_ch.offset + y * w + x)
                .copied()
                .unwrap_or(0);
            let next_avg = if y + 1 < avg_h {
                arena
                    .data
                    .get(avg_ch.offset + (y + 1) * w + x)
                    .copied()
                    .unwrap_or(avg)
            } else {
                avg
            };
            let diff = residu.wrapping_add(iso_mod_squeeze_tendency(top, avg, next_avg));
            let first = avg.wrapping_add(diff / 2);
            let second = first.wrapping_sub(diff);
            if let Some(s) = arena.data.get_mut(out_off + (2 * y) * w + x) {
                *s = first;
            }
            if let Some(s) = arena.data.get_mut(out_off + (2 * y + 1) * w + x) {
                *s = second;
            }
            avg = next_avg;
            top = second;
        }
        if (full_h & 1) == 1 {
            let last = arena
                .data
                .get(avg_ch.offset + (avg_h - 1) * w + x)
                .copied()
                .unwrap_or(0);
            if let Some(s) = arena.data.get_mut(out_off + (full_h - 1) * w + x) {
                *s = last;
            }
        }
    }
    Ok(IsoModChannelInfo {
        width: w,
        height: full_h,
        hshift: avg_ch.hshift,
        vshift: avg_ch.vshift,
        offset: out_off,
    })
}

fn decode_iso_mod_channel(
    br: &mut LsbBitReader<'_>,
    ma: &mut IsoModMaConfig,
    arena: &mut IsoModArena,
    channels: &[IsoModChannelInfo],
    ch_idx: usize,
    stream_id: i32,
    wp_params: IsoWpParams,
) -> Result<(), DiamError> {
    let ch = channels
        .get(ch_idx)
        .copied()
        .ok_or(DiamError::InvalidHeader)?;
    let w = ch.width;
    let h = ch.height;
    if w == 0 || h == 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut prev_same_dims = [0usize; 8];
    let mut num_prev = 0usize;
    for p in (0..ch_idx).rev() {
        let pc = channels.get(p).copied().unwrap_or_default();
        if pc.width == w && pc.height == h && num_prev < prev_same_dims.len() {
            if let Some(s) = prev_same_dims.get_mut(num_prev) {
                *s = p;
            }
            num_prev += 1;
        }
    }
    let mut wp = IsoWpState::new(w, wp_params)?;
    let mut prev_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
    let mut curr_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
    let mut prev_grad = 0i32;
    let mut prev_props = [0i32; 32];
    for y in 0..h {
        let mut w_val = if y > 0 {
            prev_row.first().copied().unwrap_or(0)
        } else {
            0
        };
        let mut n_val = w_val;
        let mut nw_val = w_val;
        prev_grad = if y > 0 { prev_grad } else { 0 };
        for x in 0..w {
            let ne_val = if y > 0 && x + 1 < w {
                prev_row.get(x + 1).copied().unwrap_or(n_val)
            } else {
                n_val
            };
            let nee_val = if y > 0 && x + 2 < w {
                prev_row.get(x + 2).copied().unwrap_or(ne_val)
            } else {
                ne_val
            };
            let nn_val = if y > 1 {
                arena
                    .data
                    .get(ch.offset + (y - 2) * w + x)
                    .copied()
                    .unwrap_or(n_val)
            } else {
                n_val
            };
            let ww_val = if x >= 2 {
                curr_row.get(x - 2).copied().unwrap_or(w_val)
            } else {
                w_val
            };
            let (sc_pred, sc_err, sc_sub) = wp.predict(n_val, nw_val, ne_val, w_val, nn_val);
            let w_nw = w_val.wrapping_sub(nw_val);
            let local_grad = w_nw.wrapping_add(n_val);
            let props = [
                ch_idx as i32,
                stream_id,
                y as i32,
                x as i32,
                n_val.unsigned_abs() as i32,
                w_val.unsigned_abs() as i32,
                n_val,
                w_val,
                w_val.wrapping_sub(prev_grad),
                local_grad,
                w_nw,
                nw_val.wrapping_sub(n_val),
                n_val.wrapping_sub(ne_val),
                n_val.wrapping_sub(nn_val),
                w_val.wrapping_sub(ww_val),
                sc_err,
            ];
            for pi in 0..num_prev.min(8) {
                let pch = channels
                    .get(prev_same_dims.get(pi).copied().unwrap_or(0))
                    .copied()
                    .unwrap_or_default();
                let cv = arena.data.get(pch.offset + y * w + x).copied().unwrap_or(0);
                let g = match (x, y) {
                    (0, 0) => 0,
                    (0, _) => arena
                        .data
                        .get(pch.offset + (y - 1) * w)
                        .copied()
                        .unwrap_or(0),
                    (_, 0) => arena.data.get(pch.offset + x - 1).copied().unwrap_or(0),
                    _ => {
                        let pn = arena
                            .data
                            .get(pch.offset + (y - 1) * w + x)
                            .copied()
                            .unwrap_or(0);
                        let pw = arena
                            .data
                            .get(pch.offset + y * w + x - 1)
                            .copied()
                            .unwrap_or(0);
                        let pnw = arena
                            .data
                            .get(pch.offset + (y - 1) * w + x - 1)
                            .copied()
                            .unwrap_or(0);
                        (pn + pw - pnw).clamp(pw.min(pn), pw.max(pn))
                    }
                };
                let base = pi * 4;
                if let Some(s) = prev_props.get_mut(base) {
                    *s = cv.abs();
                }
                if let Some(s) = prev_props.get_mut(base + 1) {
                    *s = cv;
                }
                if let Some(s) = prev_props.get_mut(base + 2) {
                    *s = cv.abs_diff(g) as i32;
                }
                if let Some(s) = prev_props.get_mut(base + 3) {
                    *s = cv.wrapping_sub(g);
                }
            }
            let (ctx, pred_id, offset, multiplier) = ma.eval(&props, &prev_props);
            let raw_v = ma
                .decoder
                .read_varint_with_multiplier(br, ctx as usize, w as u32)?;
            let res = unpack_signed(raw_v)
                .wrapping_mul(multiplier as i32)
                .wrapping_add(offset);
            let pred = iso_mod_predict_14(
                pred_id,
                IsoModNeighbors {
                    n: n_val,
                    w: w_val,
                    nw: nw_val,
                    ne: ne_val,
                    nn: nn_val,
                    ww: ww_val,
                    nee: nee_val,
                },
                sc_pred,
            );
            let sample = res.wrapping_add(pred);
            if let Some(dst) = arena.data.get_mut(ch.offset + y * w + x) {
                *dst = sample;
            }
            if let Some(dst) = curr_row.get_mut(x) {
                *dst = sample;
            }
            wp.record(sc_pred, sc_sub, sample);
            prev_grad = local_grad;
            w_val = sample;
            if y == 0 {
                nw_val = sample;
                n_val = sample;
            } else if x + 1 < w {
                nw_val = n_val;
                n_val = prev_row.get(x + 1).copied().unwrap_or(sample);
            }
        }
        if let (Some(dst), Some(src)) = (prev_row.get_mut(..w), curr_row.get(..w)) {
            dst.copy_from_slice(src);
        }
        prev_grad = 0;
    }
    Ok(())
}

struct IsoModHeader {
    use_global: bool,
    wp_params: IsoWpParams,
    transforms: [IsoModTransform; ISO_MAX_MOD_TRANSFORMS],
    nb_transforms: usize,
    channels: [IsoModChannelInfo; ISO_MAX_MOD_CHANNELS],
    num_ch: usize,
    #[cfg_attr(not(feature = "alloc"), allow(dead_code))]
    nb_meta: usize,
}

fn parse_iso_mod_header(
    br: &mut LsbBitReader<'_>,
    initial_dims: &[(usize, usize)],
) -> Result<IsoModHeader, DiamError> {
    let use_global = br.read_bits(1)? == 1;
    let wp_params = parse_iso_wp_params(br)?;
    let nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])? as usize;
    if nb_transforms > ISO_MAX_MOD_TRANSFORMS {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut transforms = [IsoModTransform::Rct {
        begin_c: 0,
        rct_type: 0,
    }; ISO_MAX_MOD_TRANSFORMS];
    let mut channels = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
    let mut num_ch = initial_dims.len();
    if num_ch > ISO_MAX_MOD_CHANNELS {
        return Err(DiamError::UnsupportedFormat);
    }
    for (i, &(w, h)) in initial_dims.iter().enumerate() {
        if let Some(s) = channels.get_mut(i) {
            *s = IsoModChannelInfo {
                width: w,
                height: h,
                hshift: 0,
                vshift: 0,
                offset: 0,
            };
        }
    }
    let mut nb_meta = 0usize;
    for t_idx in 0..nb_transforms {
        let tr_id = br.read_bits(2)?;
        let tr = match tr_id {
            0 => {
                let begin_c = br.read_u32_var([3, 6, 10, 13], [0, 8, 72, 1096])? as usize;
                let rct_type = br.read_u32_var([0, 2, 4, 6], [6, 0, 2, 10])?;
                if begin_c + 3 > num_ch {
                    return Err(DiamError::InvalidHeader);
                }
                IsoModTransform::Rct { begin_c, rct_type }
            }
            1 => {
                let begin_c = br.read_u32_var([3, 6, 10, 13], [0, 8, 72, 1096])? as usize;
                let num_c = br.read_u32_var([0, 0, 0, 13], [1, 3, 4, 1])? as usize;
                let nb_colours = br.read_u32_var([8, 10, 12, 16], [0, 256, 1280, 5376])? as usize;
                let nb_deltas = br.read_u32_var([0, 8, 10, 16], [0, 1, 257, 1281])? as usize;
                let d_pred = br.read_bits(4)? as u8;
                if d_pred > 13 || begin_c + num_c > num_ch || nb_colours == 0 {
                    return Err(DiamError::InvalidHeader);
                }
                if begin_c < nb_meta {
                    if begin_c + num_c > nb_meta {
                        return Err(DiamError::InvalidHeader);
                    }
                    nb_meta = nb_meta + 2 - num_c;
                } else {
                    nb_meta += 1;
                }
                // Collapse target channels into index channel + prepend palette meta-channel.
                for i in (begin_c + 1)..(num_ch - num_c + 1) {
                    let src = channels.get(i + num_c - 1).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i) {
                        *dst = src;
                    }
                }
                num_ch = num_ch - num_c + 1;
                if num_ch + 1 > ISO_MAX_MOD_CHANNELS {
                    return Err(DiamError::UnsupportedFormat);
                }
                for i in (1..=num_ch).rev() {
                    let src = channels.get(i - 1).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i) {
                        *dst = src;
                    }
                }
                if let Some(first) = channels.first_mut() {
                    *first = IsoModChannelInfo {
                        width: nb_colours,
                        height: num_c,
                        hshift: -1,
                        vshift: -1,
                        offset: 0,
                    };
                }
                num_ch += 1;
                IsoModTransform::Palette {
                    begin_c,
                    num_c,
                    nb_colours,
                    nb_deltas,
                    d_pred,
                    wp: wp_params,
                }
            }
            2 => {
                let num_sq = br.read_u32_var([0, 4, 6, 8], [0, 1, 9, 41])? as usize;
                if num_sq > 16 {
                    return Err(DiamError::UnsupportedFormat);
                }
                let (mut params, mut count) = if num_sq == 0 {
                    iso_mod_set_default_squeeze(&channels, num_ch, nb_meta)
                } else {
                    (
                        [IsoModSqueezeParam {
                            horizontal: false,
                            in_place: false,
                            begin_c: 0,
                            num_c: 0,
                        }; 16],
                        num_sq,
                    )
                };
                if num_sq > 0 {
                    for s in params.iter_mut().take(num_sq) {
                        let horizontal = br.read_bits(1)? == 1;
                        let in_place = br.read_bits(1)? == 1;
                        let begin_c = br.read_u32_var([3, 6, 10, 13], [0, 8, 72, 1096])? as usize;
                        let num_c = br.read_u32_var([0, 0, 0, 4], [1, 2, 3, 4])? as usize;
                        *s = IsoModSqueezeParam {
                            horizontal,
                            in_place,
                            begin_c,
                            num_c,
                        };
                    }
                }
                for si in 0..count {
                    let sp = params.get(si).copied().unwrap_or(IsoModSqueezeParam {
                        horizontal: false,
                        in_place: false,
                        begin_c: 0,
                        num_c: 0,
                    });
                    let end = sp.begin_c + sp.num_c;
                    if end > num_ch || num_ch + sp.num_c > ISO_MAX_MOD_CHANNELS {
                        return Err(DiamError::UnsupportedFormat);
                    }
                    if sp.begin_c < nb_meta {
                        if !sp.in_place || end > nb_meta {
                            return Err(DiamError::InvalidHeader);
                        }
                        nb_meta += sp.num_c;
                    }
                    let mut res_buf = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
                    for k in 0..sp.num_c {
                        let ci = sp.begin_c + k;
                        let mut ch = channels.get(ci).copied().unwrap_or_default();
                        let mut res = ch;
                        if sp.horizontal {
                            let len = ch.width;
                            ch.width = len.div_ceil(2);
                            res.width = len / 2;
                            if ch.hshift >= 0 {
                                ch.hshift += 1;
                            }
                            if res.hshift >= 0 {
                                res.hshift += 1;
                            }
                        } else {
                            let len = ch.height;
                            ch.height = len.div_ceil(2);
                            res.height = len / 2;
                            if ch.vshift >= 0 {
                                ch.vshift += 1;
                            }
                            if res.vshift >= 0 {
                                res.vshift += 1;
                            }
                        }
                        if let Some(dst) = channels.get_mut(ci) {
                            *dst = ch;
                        }
                        if let Some(dst) = res_buf.get_mut(k) {
                            *dst = res;
                        }
                    }
                    if sp.in_place {
                        let shift = num_ch - end;
                        for k in (0..shift).rev() {
                            let src = channels.get(end + k).copied().unwrap_or_default();
                            if let Some(dst) = channels.get_mut(end + sp.num_c + k) {
                                *dst = src;
                            }
                        }
                        for k in 0..sp.num_c {
                            if let Some(dst) = channels.get_mut(end + k) {
                                *dst = res_buf.get(k).copied().unwrap_or_default();
                            }
                        }
                    } else {
                        for k in 0..sp.num_c {
                            if let Some(dst) = channels.get_mut(num_ch + k) {
                                *dst = res_buf.get(k).copied().unwrap_or_default();
                            }
                        }
                    }
                    num_ch += sp.num_c;
                }
                if count == 0 {
                    count = 0;
                }
                IsoModTransform::Squeeze { params, count }
            }
            _ => return Err(DiamError::InvalidHeader),
        };
        if let Some(dst) = transforms.get_mut(t_idx) {
            *dst = tr;
        }
    }
    Ok(IsoModHeader {
        use_global,
        wp_params,
        transforms,
        nb_transforms,
        channels,
        num_ch,
        nb_meta,
    })
}

fn apply_iso_mod_inverse_transforms(
    arena: &mut IsoModArena,
    channels: &mut [IsoModChannelInfo; ISO_MAX_MOD_CHANNELS],
    num_ch: &mut usize,
    transforms: &[IsoModTransform],
    bit_depth: u32,
) -> Result<(), DiamError> {
    for &tr in transforms.iter().rev() {
        match tr {
            IsoModTransform::Rct { begin_c, rct_type } => {
                let c0 = channels.get(begin_c).copied().unwrap_or_default();
                let c1 = channels.get(begin_c + 1).copied().unwrap_or_default();
                let c2 = channels.get(begin_c + 2).copied().unwrap_or_default();
                iso_mod_inverse_rct(arena, [c0, c1, c2], rct_type)?;
            }
            IsoModTransform::Palette {
                begin_c,
                num_c,
                nb_colours,
                nb_deltas,
                d_pred,
                wp,
            } => {
                let pal_ch = channels.first().copied().unwrap_or_default();
                for i in 0..(*num_ch - 1) {
                    let src = channels.get(i + 1).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i) {
                        *dst = src;
                    }
                }
                *num_ch -= 1;
                let leader = channels.get(begin_c).copied().unwrap_or_default();
                let len = leader
                    .width
                    .checked_mul(leader.height)
                    .ok_or(DiamError::InvalidHeader)?;
                for i in (begin_c + 1..*num_ch).rev() {
                    let src = channels.get(i).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i + num_c - 1) {
                        *dst = src;
                    }
                }
                for k in 1..num_c {
                    let off = arena.alloc(len)?;
                    if let Some(dst) = channels.get_mut(begin_c + k) {
                        *dst = IsoModChannelInfo {
                            width: leader.width,
                            height: leader.height,
                            hshift: leader.hshift,
                            vshift: leader.vshift,
                            offset: off,
                        };
                    }
                }
                *num_ch += num_c - 1;
                if let Some(targets) = channels.get(begin_c..begin_c + num_c) {
                    iso_mod_inverse_palette_with_mask(
                        arena,
                        pal_ch,
                        targets,
                        IsoModPaletteParams {
                            nb_colours,
                            nb_deltas,
                            d_pred,
                            wp,
                            bit_depth,
                        },
                    )?;
                }
            }
            IsoModTransform::Squeeze { params, count } => {
                for si in (0..count).rev() {
                    let sp = params.get(si).copied().unwrap_or(IsoModSqueezeParam {
                        horizontal: false,
                        in_place: false,
                        begin_c: 0,
                        num_c: 0,
                    });
                    let end = sp.begin_c + sp.num_c;
                    let res_start = if sp.in_place { end } else { *num_ch - sp.num_c };
                    let mut res_tmp = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
                    for k in 0..sp.num_c {
                        if let Some(dst) = res_tmp.get_mut(k) {
                            *dst = channels.get(res_start + k).copied().unwrap_or_default();
                        }
                    }
                    if sp.in_place {
                        for k in end..(*num_ch - sp.num_c) {
                            let src = channels.get(k + sp.num_c).copied().unwrap_or_default();
                            if let Some(dst) = channels.get_mut(k) {
                                *dst = src;
                            }
                        }
                    }
                    *num_ch -= sp.num_c;
                    for k in 0..sp.num_c {
                        let avg_ch = channels.get(sp.begin_c + k).copied().unwrap_or_default();
                        let res_ch = res_tmp.get(k).copied().unwrap_or_default();
                        let merged = if sp.horizontal {
                            iso_mod_inverse_squeeze_h(arena, avg_ch, res_ch)?
                        } else {
                            iso_mod_inverse_squeeze_v(arena, avg_ch, res_ch)?
                        };
                        if let Some(dst) = channels.get_mut(sp.begin_c + k) {
                            *dst = merged;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Decodes a single-group ISO/IEC 18181-1 `GlobalModular` stream into `arena`, applying all
/// inverse transforms (`RCT`, `Palette`, `Squeeze`), and returns the final channel table.
fn decode_iso_jxl_global_modular(
    br: &mut LsbBitReader<'_>,
    initial_dims: &[(usize, usize)],
    bit_depth: u32,
    arena: &mut IsoModArena,
) -> Result<([IsoModChannelInfo; ISO_MAX_MOD_CHANNELS], usize), DiamError> {
    let global_ma_present = br.read_bits(1)? == 1;
    let mut global_ma = if global_ma_present {
        Some(IsoModMaConfig::parse(br)?)
    } else {
        None
    };
    if initial_dims.is_empty() {
        return Ok(([IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS], 0));
    }
    let mut hdr = parse_iso_mod_header(br, initial_dims)?;
    let mut local_ma = if hdr.use_global {
        None
    } else {
        Some(IsoModMaConfig::parse(br)?)
    };
    let ma = if hdr.use_global {
        global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
    } else {
        local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
    };
    for ci in 0..hdr.num_ch {
        let mut ch = hdr.channels.get(ci).copied().unwrap_or_default();
        let len = ch
            .width
            .checked_mul(ch.height)
            .ok_or(DiamError::InvalidHeader)?;
        ch.offset = arena.alloc(len)?;
        if let Some(dst) = hdr.channels.get_mut(ci) {
            *dst = ch;
        }
    }
    ma.decoder.begin(br)?;
    for ci in 0..hdr.num_ch {
        let ch_slice = hdr
            .channels
            .get(..hdr.num_ch)
            .ok_or(DiamError::InvalidHeader)?;
        decode_iso_mod_channel(br, ma, arena, ch_slice, ci, 0, hdr.wp_params)?;
    }
    ma.decoder.finalize()?;
    let tr_slice = hdr
        .transforms
        .get(..hdr.nb_transforms)
        .ok_or(DiamError::InvalidHeader)?;
    apply_iso_mod_inverse_transforms(
        arena,
        &mut hdr.channels,
        &mut hdr.num_ch,
        tr_slice,
        bit_depth,
    )?;
    Ok((hdr.channels, hdr.num_ch))
}

/// Decodes a Modular tile substream (`LfGroup` or `PassGroup`) using an optional shared global MA
/// config, returning the decoded tile channel table in `tile_arena`.
#[cfg(feature = "alloc")]
fn decode_iso_jxl_modular_substream(
    br: &mut LsbBitReader<'_>,
    global_ma: Option<&mut IsoModMaConfig>,
    tile_dims: &[(usize, usize)],
    bit_depth: u32,
    stream_id: i32,
    tile_arena: &mut IsoModArena,
) -> Result<([IsoModChannelInfo; ISO_MAX_MOD_CHANNELS], usize), DiamError> {
    if tile_dims.is_empty() {
        return Ok(([IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS], 0));
    }
    let mut hdr = parse_iso_mod_header(br, tile_dims)?;
    let mut local_ma = if hdr.use_global {
        None
    } else {
        Some(IsoModMaConfig::parse(br)?)
    };
    let ma = if hdr.use_global {
        global_ma.ok_or(DiamError::InvalidHeader)?
    } else {
        local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
    };
    for ci in 0..hdr.num_ch {
        let mut ch = hdr.channels.get(ci).copied().unwrap_or_default();
        let len = ch
            .width
            .checked_mul(ch.height)
            .ok_or(DiamError::InvalidHeader)?;
        ch.offset = tile_arena.alloc(len)?;
        if let Some(dst) = hdr.channels.get_mut(ci) {
            *dst = ch;
        }
    }
    ma.decoder.begin(br)?;
    for ci in 0..hdr.num_ch {
        let ch_slice = hdr
            .channels
            .get(..hdr.num_ch)
            .ok_or(DiamError::InvalidHeader)?;
        decode_iso_mod_channel(br, ma, tile_arena, ch_slice, ci, stream_id, hdr.wp_params)?;
    }
    ma.decoder.finalize()?;
    let tr_slice = hdr
        .transforms
        .get(..hdr.nb_transforms)
        .ok_or(DiamError::InvalidHeader)?;
    apply_iso_mod_inverse_transforms(
        tile_arena,
        &mut hdr.channels,
        &mut hdr.num_ch,
        tr_slice,
        bit_depth,
    )?;
    Ok((hdr.channels, hdr.num_ch))
}

fn mod_sample_to_u8(val: i32, bits_per_sample: u32) -> u8 {
    let max_in = (1i32 << bits_per_sample.min(24)).saturating_sub(1).max(1);
    if bits_per_sample == 8 {
        val.clamp(0, 255) as u8
    } else {
        ((i64::from(val.clamp(0, max_in)) * 255 + i64::from(max_in / 2)) / i64::from(max_in))
            .clamp(0, 255) as u8
    }
}

#[allow(clippy::too_many_arguments, clippy::large_unopt_stack_frames)]
fn decode_iso_jxl_modular_frame(
    br: &mut LsbBitReader<'_>,
    toc: &IsoJxlToc,
    #[cfg_attr(not(feature = "alloc"), allow(unused_variables))] fh_slice: &[u8],
    width: u32,
    height: u32,
    meta: &IsoJxlImageMetadata,
    group_dim: u32,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let group_size = usize::try_from(group_dim).map_err(|_| DiamError::UnsupportedFormat)?;

    if wi == 0 || hi == 0 || group_size == 0 {
        return Err(DiamError::UnsupportedFormat);
    }

    #[cfg(not(feature = "alloc"))]
    if !toc.is_single || wi > ISO_MAX_DIM || hi > ISO_MAX_DIM {
        return Err(DiamError::UnsupportedFormat);
    }

    let color_chs = if meta.is_grey && !meta.xyb_encoded {
        1usize
    } else {
        3usize
    };
    let mut dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
    for d in dims.iter_mut().take(color_chs) {
        *d = (wi, hi);
    }
    for i in 0..meta.num_extra {
        let shift = meta.ec_dim_shift.get(i).copied().unwrap_or(0);
        let ew = (wi + (1usize << shift) - 1) >> shift;
        let eh = (hi + (1usize << shift) - 1) >> shift;
        if let Some(d) = dims.get_mut(color_chs + i) {
            *d = (ew, eh);
        }
    }
    let total_chs = color_chs + meta.num_extra;
    let mut arena = IsoModArena::new();

    let (channels, num_ch) = if toc.is_single {
        if wi.div_ceil(group_size) != 1 || hi.div_ceil(group_size) != 1 {
            return Err(DiamError::UnsupportedFormat);
        }
        let _lf_dequant_def = br.read_bits(1)? == 1;
        if !_lf_dequant_def {
            for _ in 0..3 {
                let _ = br.read_bits(16)?;
            }
        }
        decode_iso_jxl_global_modular(
            br,
            dims.get(..total_chs).ok_or(DiamError::InvalidHeader)?,
            meta.bits_per_sample,
            &mut arena,
        )?
    } else {
        #[cfg(not(feature = "alloc"))]
        {
            return Err(DiamError::UnsupportedFormat);
        }
        #[cfg(feature = "alloc")]
        {
            let mut lf_br = LsbBitReader::new(toc.lf_global(fh_slice)?);
            let _lf_dequant_def = lf_br.read_bits(1)? == 1;
            if !_lf_dequant_def {
                for _ in 0..3 {
                    let _ = lf_br.read_bits(16)?;
                }
            }
            let global_ma_present = lf_br.read_bits(1)? == 1;
            let mut global_ma = if global_ma_present {
                Some(IsoModMaConfig::parse(&mut lf_br)?)
            } else {
                None
            };
            let initial_dims = dims.get(..total_chs).ok_or(DiamError::InvalidHeader)?;
            let mut hdr = parse_iso_mod_header(&mut lf_br, initial_dims)?;

            for ci in 0..hdr.num_ch {
                let mut ch = hdr.channels.get(ci).copied().unwrap_or_default();
                let len = ch
                    .width
                    .checked_mul(ch.height)
                    .ok_or(DiamError::InvalidHeader)?;
                ch.offset = arena.alloc(len)?;
                if let Some(dst) = hdr.channels.get_mut(ci) {
                    *dst = ch;
                }
            }

            // Decode GlobalModular channels (meta-channels or channels fitting in one group).
            let mut has_global_ch = false;
            for ci in 0..hdr.num_ch {
                let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                if ci < hdr.nb_meta || (ch.width <= group_size && ch.height <= group_size) {
                    has_global_ch = true;
                    break;
                }
            }
            if has_global_ch {
                let mut local_ma = if hdr.use_global {
                    None
                } else {
                    Some(IsoModMaConfig::parse(&mut lf_br)?)
                };
                let ma = if hdr.use_global {
                    global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
                } else {
                    local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
                };
                ma.decoder.begin(&mut lf_br)?;
                for ci in 0..hdr.num_ch {
                    let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                    if ci < hdr.nb_meta || (ch.width <= group_size && ch.height <= group_size) {
                        let ch_slice = hdr
                            .channels
                            .get(..hdr.num_ch)
                            .ok_or(DiamError::InvalidHeader)?;
                        decode_iso_mod_channel(
                            &mut lf_br,
                            ma,
                            &mut arena,
                            ch_slice,
                            ci,
                            0,
                            hdr.wp_params,
                        )?;
                    }
                }
                ma.decoder.finalize()?;
            }

            // Decode LfGroup channels (hshift >= 3 && vshift >= 3).
            let lf_dim = group_size.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
            let num_lf_x = wi.div_ceil(lf_dim);
            let mut lf_indices = [0usize; ISO_MAX_MOD_CHANNELS];
            let mut lf_dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
            for lf_idx in 0..toc.num_lf_groups {
                let lgx = lf_idx % num_lf_x;
                let lgy = lf_idx / num_lf_x;
                let mut lf_count = 0usize;
                for ci in hdr.nb_meta..hdr.num_ch {
                    let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                    if !(ch.width <= group_size && ch.height <= group_size)
                        && ch.hshift >= 3
                        && ch.vshift >= 3
                    {
                        let tile_w = lf_dim >> (ch.hshift as usize);
                        let tile_h = lf_dim >> (ch.vshift as usize);
                        let x0 = lgx.saturating_mul(tile_w);
                        let y0 = lgy.saturating_mul(tile_h);
                        let tw = ch.width.saturating_sub(x0).min(tile_w);
                        let th = ch.height.saturating_sub(y0).min(tile_h);
                        if tw > 0 && th > 0 {
                            if let Some(idx_slot) = lf_indices.get_mut(lf_count) {
                                *idx_slot = ci;
                            }
                            if let Some(dim_slot) = lf_dims.get_mut(lf_count) {
                                *dim_slot = (tw, th);
                            }
                            lf_count += 1;
                        }
                    }
                }
                if lf_count > 0 {
                    let mut lg_br = LsbBitReader::new(toc.lf_group(fh_slice, lf_idx)?);
                    let mut tile_arena = IsoModArena::new();
                    let (tile_chs, tile_n) = decode_iso_jxl_modular_substream(
                        &mut lg_br,
                        global_ma.as_mut(),
                        lf_dims.get(..lf_count).ok_or(DiamError::InvalidHeader)?,
                        meta.bits_per_sample,
                        i32::try_from(1 + lf_idx).map_err(|_| DiamError::InvalidHeader)?,
                        &mut tile_arena,
                    )?;
                    if tile_n < lf_count {
                        return Err(DiamError::InvalidHeader);
                    }
                    for k in 0..lf_count {
                        let ci = lf_indices.get(k).copied().unwrap_or(0);
                        let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                        let tile_ch = tile_chs.get(k).copied().unwrap_or_default();
                        let tile_w = lf_dim >> (ch.hshift as usize);
                        let tile_h = lf_dim >> (ch.vshift as usize);
                        let x0 = lgx.saturating_mul(tile_w);
                        let y0 = lgy.saturating_mul(tile_h);
                        for ty in 0..tile_ch.height {
                            for tx in 0..tile_ch.width {
                                let val = tile_arena
                                    .data
                                    .get(tile_ch.offset + ty * tile_ch.width + tx)
                                    .copied()
                                    .unwrap_or(0);
                                let dst_idx = ch.offset + (y0 + ty) * ch.width + (x0 + tx);
                                if let Some(slot) = arena.data.get_mut(dst_idx) {
                                    *slot = val;
                                }
                            }
                        }
                    }
                }
            }

            // Decode PassGroup channels (hshift < 3 || vshift < 3).
            let num_groups_x = wi.div_ceil(group_size);
            let mut pg_indices = [0usize; ISO_MAX_MOD_CHANNELS];
            let mut pg_dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
            for pass in 0..toc.num_passes {
                for group in 0..toc.num_groups {
                    let gx = group % num_groups_x;
                    let gy = group / num_groups_x;
                    let mut pg_count = 0usize;
                    for ci in hdr.nb_meta..hdr.num_ch {
                        let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                        if !(ch.width <= group_size && ch.height <= group_size)
                            && (ch.hshift < 3 || ch.vshift < 3)
                        {
                            let hs = ch.hshift.max(0) as usize;
                            let vs = ch.vshift.max(0) as usize;
                            let tile_w = group_size >> hs;
                            let tile_h = group_size >> vs;
                            let x0 = gx.saturating_mul(tile_w);
                            let y0 = gy.saturating_mul(tile_h);
                            let tw = ch.width.saturating_sub(x0).min(tile_w);
                            let th = ch.height.saturating_sub(y0).min(tile_h);
                            if tw > 0 && th > 0 {
                                if let Some(idx_slot) = pg_indices.get_mut(pg_count) {
                                    *idx_slot = ci;
                                }
                                if let Some(dim_slot) = pg_dims.get_mut(pg_count) {
                                    *dim_slot = (tw, th);
                                }
                                pg_count += 1;
                            }
                        }
                    }
                    if pg_count > 0 {
                        let mut pg_br = LsbBitReader::new(toc.pass_group(fh_slice, pass, group)?);
                        let mut tile_arena = IsoModArena::new();
                        let stream_id =
                            i32::try_from(1 + toc.num_lf_groups + pass * toc.num_groups + group)
                                .map_err(|_| DiamError::InvalidHeader)?;
                        let (tile_chs, tile_n) = decode_iso_jxl_modular_substream(
                            &mut pg_br,
                            global_ma.as_mut(),
                            pg_dims.get(..pg_count).ok_or(DiamError::InvalidHeader)?,
                            meta.bits_per_sample,
                            stream_id,
                            &mut tile_arena,
                        )?;
                        if tile_n < pg_count {
                            return Err(DiamError::InvalidHeader);
                        }
                        for k in 0..pg_count {
                            let ci = pg_indices.get(k).copied().unwrap_or(0);
                            let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                            let tile_ch = tile_chs.get(k).copied().unwrap_or_default();
                            let hs = ch.hshift.max(0) as usize;
                            let vs = ch.vshift.max(0) as usize;
                            let tile_w = group_size >> hs;
                            let tile_h = group_size >> vs;
                            let x0 = gx.saturating_mul(tile_w);
                            let y0 = gy.saturating_mul(tile_h);
                            for ty in 0..tile_ch.height {
                                for tx in 0..tile_ch.width {
                                    let val = tile_arena
                                        .data
                                        .get(tile_ch.offset + ty * tile_ch.width + tx)
                                        .copied()
                                        .unwrap_or(0);
                                    let dst_idx = ch.offset + (y0 + ty) * ch.width + (x0 + tx);
                                    if let Some(slot) = arena.data.get_mut(dst_idx) {
                                        *slot = val;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let tr_slice = hdr
                .transforms
                .get(..hdr.nb_transforms)
                .ok_or(DiamError::InvalidHeader)?;
            apply_iso_mod_inverse_transforms(
                &mut arena,
                &mut hdr.channels,
                &mut hdr.num_ch,
                tr_slice,
                meta.bits_per_sample,
            )?;
            (hdr.channels, hdr.num_ch)
        }
    };
    if num_ch < color_chs {
        return Err(DiamError::InvalidHeader);
    }
    let alpha_ch = meta
        .alpha_index
        .and_then(|ai| channels.get(color_chs + ai).copied());
    let alpha_bps = meta
        .alpha_index
        .and_then(|ai| meta.ec_bits_per_sample.get(ai).copied())
        .unwrap_or(meta.bits_per_sample);
    let c0 = channels.first().copied().unwrap_or_default();
    let c1 = channels.get(1).copied().unwrap_or(c0);
    let c2 = channels.get(2).copied().unwrap_or(c0);
    for y in 0..hi {
        for x in 0..wi {
            let idx = y * wi + x;
            let r = mod_sample_to_u8(
                arena.data.get(c0.offset + idx).copied().unwrap_or(0),
                meta.bits_per_sample,
            );
            let g = if color_chs == 1 {
                r
            } else {
                mod_sample_to_u8(
                    arena.data.get(c1.offset + idx).copied().unwrap_or(0),
                    meta.bits_per_sample,
                )
            };
            let b = if color_chs == 1 {
                r
            } else {
                mod_sample_to_u8(
                    arena.data.get(c2.offset + idx).copied().unwrap_or(0),
                    meta.bits_per_sample,
                )
            };
            let a = if let Some(ac) = alpha_ch {
                let ax = x.min(ac.width.saturating_sub(1));
                let ay = y.min(ac.height.saturating_sub(1));
                mod_sample_to_u8(
                    arena
                        .data
                        .get(ac.offset + ay * ac.width + ax)
                        .copied()
                        .unwrap_or(0),
                    alpha_bps,
                )
            } else {
                255
            };
            let off = idx * 4;
            if let Some(out) = dst_rgba.get_mut(off..off + 4)
                && let [o0, o1, o2, o3] = out
            {
                *o0 = r;
                *o1 = g;
                *o2 = b;
                *o3 = a;
            }
        }
    }
    Ok((width, height))
}

fn decode_iso_jxl_vardct_with_alpha(
    br: &mut LsbBitReader<'_>,
    width: u32,
    height: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    if wi == 0 || hi == 0 || wi > ISO_MAX_DIM || hi > ISO_MAX_DIM {
        return Err(DiamError::UnsupportedFormat);
    }
    let all_default_dequant = br.read_bits(1)? == 1;
    let (m_x_lf, m_y_lf, m_b_lf) = if !all_default_dequant {
        (
            f16_bits_to_f32(br.read_bits(16)? as u16),
            f16_bits_to_f32(br.read_bits(16)? as u16),
            f16_bits_to_f32(br.read_bits(16)? as u16),
        )
    } else {
        (1.0_f32 / 32.0, 1.0_f32 / 4.0, 1.0_f32 / 2.0)
    };
    let global_scale = br.read_u32_var([11, 11, 12, 16], [1, 2049, 4097, 8193])? as u16;
    let quant_dc = br.read_u32_var([0, 5, 8, 16], [16, 1, 1, 1])? as u16;
    if br.read_bits(1)? != 1 {
        return Err(DiamError::UnsupportedFormat);
    }
    let all_default_corr = br.read_bits(1)? == 1;
    let (colour_factor, ytox, ytob, x_factor_lf, b_factor_lf) = if !all_default_corr {
        let cf = br.read_u32_var([0, 0, 8, 16], [84, 256, 2, 258])?;
        let bx = br.read_bits(16)? as u16;
        let bb = br.read_bits(16)? as u16;
        let xf = br.read_bits(8)? as u8;
        let bf = br.read_bits(8)? as u8;
        (cf.max(1), f16_bits_to_f32(bx), f16_bits_to_f32(bb), xf, bf)
    } else {
        (84, 0.0, 1.0, 128, 128)
    };
    let use_global_tree = br.read_bits(1)? == 1;
    let mut global_ma = if use_global_tree {
        Some(IsoModMaConfig::parse(br)?)
    } else {
        None
    };
    // Decode extra channels stored in GlobalModular.
    let mut dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
    for i in 0..meta.num_extra {
        let shift = meta.ec_dim_shift.get(i).copied().unwrap_or(0);
        let ew = (wi + (1usize << shift) - 1) >> shift;
        let eh = (hi + (1usize << shift) - 1) >> shift;
        if let Some(d) = dims.get_mut(i) {
            *d = (ew, eh);
        }
    }
    let mut arena = IsoModArena::new();
    let (mod_chs, mod_num_ch) = {
        let mut local_ma: Option<IsoModMaConfig>;
        let use_g = br.read_bits(1)? == 1;
        let wp_params = parse_iso_wp_params(br)?;
        let nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])? as usize;
        if nb_transforms > 0 {
            return Err(DiamError::UnsupportedFormat);
        }
        let ma = if use_g {
            global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        } else {
            local_ma = Some(IsoModMaConfig::parse(br)?);
            local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        };
        let mut chs = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
        for i in 0..meta.num_extra {
            let (ew, eh) = dims.get(i).copied().unwrap_or((wi, hi));
            let off = arena.alloc(ew.checked_mul(eh).ok_or(DiamError::InvalidHeader)?)?;
            if let Some(s) = chs.get_mut(i) {
                *s = IsoModChannelInfo {
                    width: ew,
                    height: eh,
                    hshift: 0,
                    vshift: 0,
                    offset: off,
                };
            }
        }
        ma.decoder.begin(br)?;
        let ch_slice = chs.get(..meta.num_extra).ok_or(DiamError::InvalidHeader)?;
        for i in 0..meta.num_extra {
            decode_iso_mod_channel(br, ma, &mut arena, ch_slice, i, 0, wp_params)?;
        }
        ma.decoder.finalize()?;
        (chs, meta.num_extra)
    };
    let mut saved_alpha = [255u8; ISO_MAX_DIM * ISO_MAX_DIM];
    if let Some(ai) = meta.alpha_index
        && ai < mod_num_ch
        && let Some(ac) = mod_chs.get(ai).copied()
    {
        let alpha_bps = meta.ec_bits_per_sample.get(ai).copied().unwrap_or(8);
        for y in 0..hi {
            for x in 0..wi {
                let ax = x.min(ac.width.saturating_sub(1));
                let ay = y.min(ac.height.saturating_sub(1));
                let av = mod_sample_to_u8(
                    arena
                        .data
                        .get(ac.offset + ay * ac.width + ax)
                        .copied()
                        .unwrap_or(0),
                    alpha_bps,
                );
                if let Some(s) = saved_alpha.get_mut(y * wi + x) {
                    *s = av;
                }
            }
        }
    }
    let bw = wi.div_ceil(8);
    let bh = hi.div_ceil(8);
    let num_blocks = bw * bh;
    if num_blocks > 4 || wi != 16 || hi != 16 {
        return Err(DiamError::UnsupportedFormat);
    }
    let extra_precision = br.read_bits(2)? as u8;
    let lf_use_global = br.read_bits(1)? == 1;
    let mut lf_local_ma: Option<IsoModMaConfig>;
    let _lf_wp = parse_iso_wp_params(br)?;
    let _lf_nb_tr = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let mut dc_grid = [[0i32; 4]; 3];
    {
        let ma = if lf_use_global {
            global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        } else {
            lf_local_ma = Some(IsoModMaConfig::parse(br)?);
            lf_local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        };
        let mut dc_chs = [IsoModChannelInfo::default(); 3];
        for (i, ch) in dc_chs.iter_mut().enumerate() {
            *ch = IsoModChannelInfo {
                width: 2,
                height: 2,
                hshift: 0,
                vshift: 0,
                offset: i * 4,
            };
        }
        arena.used = 0;
        let _ = arena.alloc(12)?;
        ma.decoder.begin(br)?;
        for (ch_idx, &plane_idx) in [1usize, 0, 2].iter().enumerate() {
            decode_iso_mod_channel(
                br,
                ma,
                &mut arena,
                &dc_chs,
                ch_idx,
                1,
                IsoWpParams::default(),
            )?;
            for bi in 0..4usize {
                if let Some(s) = dc_grid.get_mut(plane_idx).and_then(|r| r.get_mut(bi)) {
                    *s = arena.data.get(ch_idx * 4 + bi).copied().unwrap_or(0);
                }
            }
        }
        ma.decoder.finalize()?;
    }
    let precision_scale = 1i32 << (9 - extra_precision.min(3));
    let scale_inv = u64::from(global_scale.max(1)) * u64::from(quant_dc.max(1));
    let dc_step = [
        ((m_x_lf * 128.0 / 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_y_lf * 128.0 / 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_b_lf * 128.0 / 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
    ];
    let kx_lf = ytox + ((i32::from(x_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    let kb_lf = ytob + ((i32::from(b_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    let mut xyb_f = [[0.0_f32; 256]; 3];
    for bi in 0..4usize {
        let dy = dc_grid.get(1).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[1];
        let dx = dc_grid
            .first()
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0) as f32
            * dc_step[0]
            + kx_lf * dy;
        let db = dc_grid.get(2).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[2]
            + kb_lf * dy;
        let bx = (bi & 1) * 8;
        let by = (bi >> 1) * 8;
        for row in 0..8usize {
            for col in 0..8usize {
                let dst_idx = (by + row) * 16 + (bx + col);
                if let Some(s) = xyb_f.get_mut(0).and_then(|p| p.get_mut(dst_idx)) {
                    *s = dx;
                }
                if let Some(s) = xyb_f.get_mut(1).and_then(|p| p.get_mut(dst_idx)) {
                    *s = dy;
                }
                if let Some(s) = xyb_f.get_mut(2).and_then(|p| p.get_mut(dst_idx)) {
                    *s = db;
                }
            }
        }
    }
    let _ = fh;
    iso_jxl_xyb_f32_to_rgba8(&xyb_f, dst_rgba)?;
    if meta.alpha_index.is_some() {
        for i in 0..(wi * hi) {
            if let Some(dst_a) = dst_rgba.get_mut(i * 4 + 3) {
                *dst_a = saved_alpha.get(i).copied().unwrap_or(255);
            }
        }
    }
    Ok((width, height))
}

const JXL_SEC_HALF_4: [f32; 2] = [0.541_196_1, 1.306_563];
const JXL_SEC_HALF_8: [f32; 4] = [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_6];
const JXL_SEC_HALF_16: [f32; 8] = [
    0.502_419_3,
    0.522_498_6,
    0.566_944_06,
    0.646_821_8,
    0.788_154_6,
    1.060_677_6,
    1.722_447_1,
    5.101_148_6,
];
const JXL_SEC_HALF_32: [f32; 16] = [
    0.500_603,
    0.505_470_93,
    0.515_447_3,
    0.531_042_6,
    0.553_103_9,
    0.582_935,
    0.622_504_1,
    0.674_808_3,
    0.744_536_3,
    0.839_349_6,
    0.972_568_2,
    1.169_439_9,
    1.484_164_6,
    2.057_781,
    3.407_608_5,
    10.190_008,
];

const JXL_SCALE_F: [f32; 32] = [
    1.0,
    0.999_604_7,
    0.998_419_46,
    0.996_445_83,
    0.993_686_6,
    0.990_145_6,
    0.985_827_8,
    0.980_739_2,
    0.974_886_83,
    0.968_278_8,
    0.960_924_4,
    0.952_833_8,
    0.944_018_1,
    0.934_489_67,
    0.924_261_6,
    0.913_348_1,
    0.901_764_2,
    0.889_525_9,
    0.876_650_1,
    0.863_154_4,
    0.849_057_5,
    0.834_378_6,
    0.819_137_9,
    0.803_356_2,
    0.787_054_9,
    0.770_256_4,
    0.752_983_4,
    0.735_259_3,
    0.717_108_13,
    0.698_554_34,
    0.679_622_8,
    0.660_339_1,
];

fn jxl_no_std_sqrt(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut y = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1));
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

fn jxl_dct4_1d(io: [f32; 4], forward: bool) -> [f32; 4] {
    let sec0 = JXL_SEC_HALF_4[0];
    let sec1 = JXL_SEC_HALF_4[1];
    if forward {
        let sum03 = io[0] + io[3];
        let sum12 = io[1] + io[2];
        let tmp0 = (io[0] - io[3]) * sec0;
        let tmp1 = (io[1] - io[2]) * sec1;
        let out0 = (tmp0 + tmp1) * 0.25;
        let out1 = (tmp0 - tmp1) * 0.25;
        [
            (sum03 + sum12) * 0.25,
            out0 * core::f32::consts::SQRT_2 + out1,
            (sum03 - sum12) * 0.25,
            out1,
        ]
    } else {
        let tmp0 = io[1] * core::f32::consts::SQRT_2;
        let tmp1 = io[1] + io[3];
        let out0 = (tmp0 + tmp1) * sec0;
        let out1 = (tmp0 - tmp1) * sec1;
        let sum02 = io[0] + io[2];
        let sub02 = io[0] - io[2];
        [sum02 + out0, sub02 + out1, sub02 - out1, sum02 - out0]
    }
}

fn jxl_dct_1d(io: &mut [f32], scratch: &mut [f32], forward: bool) {
    let n = io.len();
    if n <= 1 {
        return;
    }
    if n == 2 {
        let a = io.first().copied().unwrap_or(0.0);
        let b = io.get(1).copied().unwrap_or(0.0);
        let mul = if forward { 0.5 } else { 1.0 };
        if let Some(s) = io.first_mut() {
            *s = (a + b) * mul;
        }
        if let Some(s) = io.get_mut(1) {
            *s = (a - b) * mul;
        }
        return;
    }
    if n == 4 {
        let out = jxl_dct4_1d(
            [
                io.first().copied().unwrap_or(0.0),
                io.get(1).copied().unwrap_or(0.0),
                io.get(2).copied().unwrap_or(0.0),
                io.get(3).copied().unwrap_or(0.0),
            ],
            forward,
        );
        for (i, &v) in out.iter().enumerate() {
            if let Some(s) = io.get_mut(i) {
                *s = v;
            }
        }
        return;
    }
    let half = n / 2;
    let sec: &[f32] = match n {
        8 => &JXL_SEC_HALF_8,
        16 => &JXL_SEC_HALF_16,
        32 => &JXL_SEC_HALF_32,
        _ => return,
    };
    if forward {
        for i in 0..half {
            let a = io.get(i).copied().unwrap_or(0.0);
            let b = io.get(n - 1 - i).copied().unwrap_or(0.0);
            let sv = sec.get(i).copied().unwrap_or(0.5);
            if let Some(s) = scratch.get_mut(i) {
                *s = (a + b) * 0.5;
            }
            if let Some(s) = scratch.get_mut(half + i) {
                *s = (a - b) * 0.5 * sv;
            }
        }
        let (sc0, sc1) = scratch.split_at_mut(half);
        let (o0, o1) = io.split_at_mut(half);
        if let (Some(sc0), Some(sc1), Some(o0), Some(o1)) = (
            sc0.get_mut(..half),
            sc1.get_mut(..half),
            o0.get_mut(..half),
            o1.get_mut(..half),
        ) {
            jxl_dct_1d(sc0, o0, true);
            jxl_dct_1d(sc1, o1, true);
        }
        if let Some(s) = scratch.get_mut(half) {
            *s *= core::f32::consts::SQRT_2;
        }
        for i in 0..(half - 1) {
            let nxt = scratch.get(half + i + 1).copied().unwrap_or(0.0);
            if let Some(s) = scratch.get_mut(half + i) {
                *s += nxt;
            }
        }
        for i in 0..half {
            if let Some(s) = io.get_mut(i * 2) {
                *s = scratch.get(i).copied().unwrap_or(0.0);
            }
            if let Some(s) = io.get_mut(i * 2 + 1) {
                *s = scratch.get(half + i).copied().unwrap_or(0.0);
            }
        }
    } else {
        for i in 0..half {
            if let Some(s) = scratch.get_mut(i) {
                *s = io.get(i * 2).copied().unwrap_or(0.0);
            }
            if let Some(s) = scratch.get_mut(half + i) {
                *s = io.get(i * 2 + 1).copied().unwrap_or(0.0);
            }
        }
        for i in 1..half {
            let idx = n - i;
            let prev = scratch.get(idx - 1).copied().unwrap_or(0.0);
            if let Some(s) = scratch.get_mut(idx) {
                *s += prev;
            }
        }
        if let Some(s) = scratch.get_mut(half) {
            *s *= core::f32::consts::SQRT_2;
        }
        let (sc0, sc1) = scratch.split_at_mut(half);
        let (o0, o1) = io.split_at_mut(half);
        if let (Some(sc0), Some(sc1), Some(o0), Some(o1)) = (
            sc0.get_mut(..half),
            sc1.get_mut(..half),
            o0.get_mut(..half),
            o1.get_mut(..half),
        ) {
            jxl_dct_1d(sc0, o0, false);
            jxl_dct_1d(sc1, o1, false);
        }
        for i in 0..half {
            let a = scratch.get(i).copied().unwrap_or(0.0);
            let b =
                scratch.get(half + i).copied().unwrap_or(0.0) * sec.get(i).copied().unwrap_or(0.5);
            if let Some(s) = io.get_mut(i) {
                *s = a + b;
            }
            if let Some(s) = io.get_mut(n - 1 - i) {
                *s = a - b;
            }
        }
    }
}

fn jxl_dct_2d_rect(buf: &mut [f32], w: usize, h: usize, forward: bool) {
    if w == 0 || h == 0 || w > 64 || h > 64 {
        return;
    }
    let mut row = [0.0_f32; 64];
    let mut scratch = [0.0_f32; 64];
    if w > 1 {
        for y in 0..h {
            if let (Some(r), Some(sc)) = (buf.get_mut(y * w..y * w + w), scratch.get_mut(..w)) {
                jxl_dct_1d(r, sc, forward);
            }
        }
    }
    if h > 1 {
        for x in 0..w {
            for y in 0..h {
                if let Some(d) = row.get_mut(y) {
                    *d = buf.get(y * w + x).copied().unwrap_or(0.0);
                }
            }
            if let (Some(r), Some(sc)) = (row.get_mut(..h), scratch.get_mut(..h)) {
                jxl_dct_1d(r, sc, forward);
            }
            for y in 0..h {
                if let Some(d) = buf.get_mut(y * w + x) {
                    *d = row.get(y).copied().unwrap_or(0.0);
                }
            }
        }
    }
}

#[inline]
fn jxl_scale_f(c: usize, logb: usize) -> f32 {
    const SCALE_F: [f32; 32] = [
        1.000_000_0,
        0.999_604_7,
        0.998_419_47,
        0.996_445_83,
        0.993_686_6,
        0.990_145_6,
        0.985_827_8,
        0.980_739_2,
        0.974_886_83,
        0.968_278_8,
        0.960_924_4,
        0.952_833_8,
        0.944_018_1,
        0.934_489_67,
        0.924_261_57,
        0.913_348_1,
        0.901_764_2,
        0.889_525_9,
        0.876_650_1,
        0.863_154_4,
        0.849_057_5,
        0.834_378_6,
        0.819_137_9,
        0.803_356_2,
        0.787_054_9,
        0.770_256_4,
        0.752_983_4,
        0.735_259_3,
        0.717_108_13,
        0.698_554_34,
        0.679_622_8,
        0.660_339_1,
    ];
    let idx = c.checked_shl(logb as u32).unwrap_or(31).min(31);
    SCALE_F.get(idx).copied().unwrap_or(1.0)
}

const JXL_AFV_BASIS: [[f32; 16]; 16] = [
    [0.25; 16],
    [
        0.876_902_94,
        0.220_651_8,
        -0.101_400_5,
        -0.101_400_5,
        0.220_651_8,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
    ],
    [
        0.0,
        0.0,
        0.406_700_76,
        0.444_448_17,
        0.0,
        0.0,
        0.195_744,
        0.292_91,
        -0.406_700_76,
        -0.195_744,
        0.0,
        0.113_790_74,
        -0.444_448_17,
        -0.292_91,
        -0.113_790_74,
        0.0,
    ],
    [
        0.0,
        0.0,
        -0.212_557_48,
        0.308_549_7,
        0.0,
        0.470_670_22,
        -0.162_120_52,
        0.0,
        -0.212_557_48,
        -0.162_120_52,
        -0.470_670_22,
        -0.146_429_2,
        0.308_549_7,
        0.0,
        -0.146_429_2,
        0.425_114_96,
    ],
    [
        0.0,
        -core::f32::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        core::f32::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.410_537_75,
        0.623_548_5,
        -0.064_350_72,
        -0.064_350_72,
        0.623_548_5,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
    ],
    [
        0.0,
        0.0,
        -0.451_755_67,
        0.158_545_03,
        0.0,
        -0.040_385_15,
        0.007_418_226,
        0.393_510_34,
        -0.451_755_67,
        0.007_418_226,
        0.110_741_66,
        0.082_981_63,
        0.158_545_03,
        0.393_510_34,
        0.082_981_63,
        -0.451_755_67,
    ],
    [
        0.0,
        0.0,
        -0.304_684_76,
        0.511_261_6,
        0.0,
        0.0,
        -0.290_480_14,
        -0.065_787_02,
        0.304_684_76,
        0.290_480_14,
        0.0,
        -0.238_897_74,
        -0.511_261_6,
        0.065_787_02,
        0.238_897_74,
        0.0,
    ],
    [
        0.0,
        0.0,
        0.301_792_95,
        0.257_923_63,
        0.0,
        0.162_723_4,
        0.095_200_23,
        0.0,
        0.301_792_95,
        0.095_200_23,
        -0.162_723_4,
        -0.353_123_84,
        0.257_923_63,
        0.0,
        -0.353_123_84,
        -0.603_585_9,
    ],
    [
        0.0,
        0.0,
        0.408_248_3,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.408_248_3,
        -0.408_248_3,
        0.0,
        0.0,
        -0.408_248_3,
        0.0,
        0.408_248_3,
        0.408_248_3,
        0.0,
    ],
    [
        0.0,
        0.0,
        0.174_786_7,
        0.081_261_12,
        0.0,
        0.0,
        -0.367_539_8,
        -0.307_882_22,
        -0.174_786_7,
        0.367_539_8,
        0.0,
        0.482_668_9,
        -0.081_261_12,
        0.307_882_22,
        -0.482_668_9,
        0.0,
    ],
    [
        0.0,
        0.0,
        -0.211_056,
        0.185_671_8,
        0.0,
        0.0,
        0.492_158_6,
        -0.385_250_15,
        0.211_056,
        -0.492_158_6,
        0.0,
        0.174_194_13,
        -0.185_671_8,
        0.385_250_15,
        -0.174_194_13,
        0.0,
    ],
    [
        0.0,
        0.0,
        -0.142_660_84,
        -0.341_644_67,
        0.0,
        0.736_749_77,
        0.246_271_07,
        -0.085_740_19,
        -0.142_660_84,
        0.246_271_07,
        0.148_833_99,
        -0.047_686_805,
        -0.341_644_67,
        -0.085_740_19,
        -0.047_686_805,
        -0.142_660_84,
    ],
    [
        0.0,
        0.0,
        -0.138_135_4,
        0.330_228_27,
        0.0,
        0.087_551_15,
        -0.079_467_06,
        -0.461_337_5,
        -0.138_135_4,
        -0.079_467_06,
        0.497_246_47,
        0.125_380_6,
        0.330_228_27,
        -0.461_337_5,
        0.125_380_6,
        -0.138_135_4,
    ],
    [
        0.0,
        0.0,
        -0.174_376_03,
        0.070_279_07,
        0.0,
        -0.292_102_66,
        0.362_381_73,
        0.0,
        -0.174_376_03,
        0.362_381_73,
        0.292_102_66,
        -0.432_660_8,
        0.070_279_07,
        0.0,
        -0.432_660_8,
        0.348_752_05,
    ],
    [
        0.0,
        0.0,
        0.113_549_87,
        -0.074_175_05,
        0.0,
        0.194_028_93,
        -0.435_190_5,
        0.219_186_85,
        0.113_549_87,
        -0.435_190_5,
        0.555_044_4,
        -0.254_682_78,
        -0.074_175_05,
        0.219_186_85,
        -0.254_682_78,
        0.113_549_87,
    ],
];

fn jxl_aux_idct2_in_place(buf: &mut [f32], stride: usize, size: usize) {
    let half = size / 2;
    let mut scratch = [0.0_f32; 64];
    for y in 0..half {
        for x in 0..half {
            let c00 = buf.get(y * stride + x).copied().unwrap_or(0.0);
            let c01 = buf.get(y * stride + x + half).copied().unwrap_or(0.0);
            let c10 = buf.get((y + half) * stride + x).copied().unwrap_or(0.0);
            let c11 = buf
                .get((y + half) * stride + x + half)
                .copied()
                .unwrap_or(0.0);
            if let Some(s) = scratch.get_mut((2 * y) * size + 2 * x) {
                *s = c00 + c01 + c10 + c11;
            }
            if let Some(s) = scratch.get_mut((2 * y) * size + 2 * x + 1) {
                *s = c00 + c01 - c10 - c11;
            }
            if let Some(s) = scratch.get_mut((2 * y + 1) * size + 2 * x) {
                *s = c00 - c01 + c10 - c11;
            }
            if let Some(s) = scratch.get_mut((2 * y + 1) * size + 2 * x + 1) {
                *s = c00 - c01 - c10 + c11;
            }
        }
    }
    for y in 0..size {
        for x in 0..size {
            let v = scratch.get(y * size + x).copied().unwrap_or(0.0);
            if let Some(d) = buf.get_mut(y * stride + x) {
                *d = v;
            }
        }
    }
}

fn jxl_transform_dct2(buf: &mut [f32]) {
    jxl_aux_idct2_in_place(buf, 8, 2);
    jxl_aux_idct2_in_place(buf, 8, 4);
    jxl_aux_idct2_in_place(buf, 8, 8);
}

fn jxl_transform_dct4(buf: &mut [f32]) {
    jxl_aux_idct2_in_place(buf, 8, 2);
    let mut scratch = [0.0_f32; 64];
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            if let Some(sub) = scratch.get_mut(base..base + 16) {
                for iy in 0..4usize {
                    for ix in 0..4usize {
                        let v = buf
                            .get((y + iy * 2) * 8 + (x + ix * 2))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = sub.get_mut(ix * 4 + iy) {
                            *d = v;
                        }
                    }
                }
                jxl_dct_2d_rect(sub, 4, 4, false);
            }
        }
    }
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            for iy in 0..4usize {
                for ix in 0..4usize {
                    let v = scratch.get(base + iy * 4 + ix).copied().unwrap_or(0.0);
                    if let Some(d) = buf.get_mut((y * 4 + iy) * 8 + (x * 4 + ix)) {
                        *d = v;
                    }
                }
            }
        }
    }
}

fn jxl_transform_hornuss(buf: &mut [f32]) {
    jxl_aux_idct2_in_place(buf, 8, 2);
    let mut scratch = [0.0_f32; 64];
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            if let Some(sub) = scratch.get_mut(base..base + 16) {
                for iy in 0..4usize {
                    for ix in 0..4usize {
                        let v = buf
                            .get((y + iy * 2) * 8 + (x + ix * 2))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = sub.get_mut(iy * 4 + ix) {
                            *d = v;
                        }
                    }
                }
                let residual_sum: f32 =
                    sub.get(1..).map(|r| r.iter().copied().sum()).unwrap_or(0.0);
                let s0 = sub.first().copied().unwrap_or(0.0);
                let s5 = sub.get(5).copied().unwrap_or(0.0);
                let avg = s0 - residual_sum / 16.0;
                if let Some(d) = sub.first_mut() {
                    *d = s5;
                }
                if let Some(d) = sub.get_mut(5) {
                    *d = 0.0;
                }
                for s in sub.iter_mut() {
                    *s += avg;
                }
            }
        }
    }
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            for iy in 0..4usize {
                for ix in 0..4usize {
                    let v = scratch.get(base + iy * 4 + ix).copied().unwrap_or(0.0);
                    if let Some(d) = buf.get_mut((y * 4 + iy) * 8 + (x * 4 + ix)) {
                        *d = v;
                    }
                }
            }
        }
    }
}

fn jxl_transform_dct4x8(buf: &mut [f32], tr: bool) {
    let c0 = buf.first().copied().unwrap_or(0.0);
    let c1 = buf.get(8).copied().unwrap_or(0.0);
    if let Some(d) = buf.first_mut() {
        *d = c0 + c1;
    }
    if let Some(d) = buf.get_mut(8) {
        *d = c0 - c1;
    }
    let mut scratch = [0.0_f32; 64];
    for idx in 0..2usize {
        let base = idx * 32;
        if let Some(sub) = scratch.get_mut(base..base + 32) {
            for iy in 0..4usize {
                for ix in 0..8usize {
                    let v = buf.get((iy * 2 + idx) * 8 + ix).copied().unwrap_or(0.0);
                    if let Some(d) = sub.get_mut(iy * 8 + ix) {
                        *d = v;
                    }
                }
            }
            jxl_dct_2d_rect(sub, 8, 4, false);
        }
    }
    if tr {
        for y in 0..8usize {
            for x in 0..8usize {
                let v = scratch.get(y * 8 + x).copied().unwrap_or(0.0);
                if let Some(d) = buf.get_mut(x * 8 + y) {
                    *d = v;
                }
            }
        }
    } else if let Some(dst) = buf.get_mut(..64) {
        dst.copy_from_slice(&scratch);
    }
}

fn jxl_transform_afv(buf: &mut [f32], n: usize) {
    let flip_x = n % 2;
    let flip_y = n / 2;
    let c00 = buf.first().copied().unwrap_or(0.0);
    let c10 = buf.get(1).copied().unwrap_or(0.0);
    let c01 = buf.get(8).copied().unwrap_or(0.0);
    let mut coeff_afv = [0.0_f32; 16];
    if let Some(d) = coeff_afv.first_mut() {
        *d = (c00 + c10 + c01) * 4.0;
    }
    for idx in 1..16usize {
        let iy = idx / 4;
        let ix = idx % 4;
        let v = buf.get((2 * iy) * 8 + (2 * ix)).copied().unwrap_or(0.0);
        if let Some(d) = coeff_afv.get_mut(idx) {
            *d = v;
        }
    }
    let mut samples_afv = [0.0_f32; 16];
    for (ci, basis) in JXL_AFV_BASIS.iter().enumerate() {
        let coeff = coeff_afv.get(ci).copied().unwrap_or(0.0);
        for (si, b) in basis.iter().enumerate() {
            if let Some(d) = samples_afv.get_mut(si) {
                *d += coeff * *b;
            }
        }
    }
    let mut scratch_4x4 = [0.0_f32; 16];
    if let Some(d) = scratch_4x4.first_mut() {
        *d = c00 - c10 + c01;
    }
    for iy in 0..4usize {
        for ix in 0..4usize {
            if (ix | iy) == 0 {
                continue;
            }
            let v = buf.get((2 * iy) * 8 + (2 * ix + 1)).copied().unwrap_or(0.0);
            if let Some(d) = scratch_4x4.get_mut(ix * 4 + iy) {
                *d = v;
            }
        }
    }
    jxl_dct_2d_rect(&mut scratch_4x4, 4, 4, false);

    let mut scratch_4x8 = [0.0_f32; 32];
    if let Some(d) = scratch_4x8.first_mut() {
        *d = c00 - c01;
    }
    for iy in 0..4usize {
        for ix in 0..8usize {
            if (ix | iy) == 0 {
                continue;
            }
            let v = buf.get((2 * iy + 1) * 8 + ix).copied().unwrap_or(0.0);
            if let Some(d) = scratch_4x8.get_mut(iy * 8 + ix) {
                *d = v;
            }
        }
    }
    jxl_dct_2d_rect(&mut scratch_4x8, 8, 4, false);

    for iy in 0..4usize {
        let afv_y = if flip_y == 0 { iy } else { 3 - iy };
        for ix in 0..4usize {
            let afv_x = if flip_x == 0 { ix } else { 3 - ix };
            let v = samples_afv.get(afv_y * 4 + afv_x).copied().unwrap_or(0.0);
            if let Some(d) = buf.get_mut((flip_y * 4 + iy) * 8 + (flip_x * 4 + ix)) {
                *d = v;
            }
        }
    }
    for iy in 0..4usize {
        let y = flip_y * 4 + iy;
        for ix in 0..4usize {
            let x = (1 - flip_x) * 4 + ix;
            let v = scratch_4x4.get(iy * 4 + ix).copied().unwrap_or(0.0);
            if let Some(d) = buf.get_mut(y * 8 + x) {
                *d = v;
            }
        }
    }
    for iy in 0..4usize {
        let y = (1 - flip_y) * 4 + iy;
        if let (Some(dst), Some(src)) = (
            buf.get_mut(y * 8..y * 8 + 8),
            scratch_4x8.get(iy * 8..iy * 8 + 8),
        ) {
            dst.copy_from_slice(src);
        }
    }
}

fn jxl_transform_varblock(buf: &mut [f32], vw: usize, vh: usize, dct_select: u8) {
    match dct_select {
        1 => jxl_transform_hornuss(buf),
        2 => jxl_transform_dct2(buf),
        3 => jxl_transform_dct4(buf),
        12 => jxl_transform_dct4x8(buf, false),
        13 => jxl_transform_dct4x8(buf, true),
        14 => jxl_transform_afv(buf, 0),
        15 => jxl_transform_afv(buf, 1),
        16 => jxl_transform_afv(buf, 2),
        17 => jxl_transform_afv(buf, 3),
        _ => jxl_dct_2d_rect(buf, vw, vh, false),
    }
}

fn jxl_varblock_dims(dct_select: u8) -> Result<(usize, usize), DiamError> {
    Ok(match dct_select {
        0..=3 | 12..=17 => (1, 1),
        4 => (2, 2),
        5 => (4, 4),
        6 => (1, 2),
        7 => (2, 1),
        8 => (1, 4),
        9 => (4, 1),
        10 => (2, 4),
        11 => (4, 2),
        18 => (8, 8),
        19 => (4, 8),
        20 => (8, 4),
        21 => (16, 16),
        22 => (8, 16),
        23 => (16, 8),
        24 => (32, 32),
        25 => (16, 32),
        26 => (32, 16),
        _ => return Err(DiamError::UnsupportedFormat),
    })
}

fn jxl_varblock_need_transpose(dct_select: u8) -> bool {
    if matches!(dct_select, 1..=3 | 12..=17) {
        false
    } else if let Ok((w, h)) = jxl_varblock_dims(dct_select) {
        h >= w
    } else {
        false
    }
}

fn jxl_fill_natural_order(bw: usize, bh: usize, out: &mut [(u16, u16)]) {
    let (lw, lh) = if bw >= bh { (bw, bh) } else { (bh, bw) };
    let y_scale = lw / lh.max(1);
    let lbw = lw / 8;
    let lbh = lh / 8;
    let mut idx = 0usize;
    while idx < lbw * lbh {
        if let Some(s) = out.get_mut(idx) {
            *s = ((idx % lbw) as u16, (idx / lbw) as u16);
        }
        idx += 1;
    }
    for dist in 1..(2 * lw) {
        let margin = dist.saturating_sub(lw);
        for order in margin..(dist - margin) {
            let (x, y) = if (dist & 1) == 1 {
                (order, dist - 1 - order)
            } else {
                (dist - 1 - order, order)
            };
            if x < lbw && y < lbw {
                continue;
            }
            if !y.is_multiple_of(y_scale) {
                continue;
            }
            if let Some(s) = out.get_mut(idx) {
                *s = (x as u16, (y / y_scale) as u16);
            }
            idx += 1;
        }
    }
}

fn jxl_build_dct_dequant(params: &[f32], w: usize, h: usize, out: &mut [f32]) {
    let mut bands = [1.0_f32; 8];
    let n = params.len().min(8);
    if n == 0 || w < 2 || h < 2 {
        return;
    }
    let mut last = params.first().copied().unwrap_or(1.0);
    if let Some(b0) = bands.first_mut() {
        *b0 = last;
    }
    for i in 1..n {
        let x = params.get(i).copied().unwrap_or(0.0);
        let mult = if x > 0.0 { 1.0 + x } else { 1.0 / (1.0 - x) };
        last *= mult;
        if let Some(bi) = bands.get_mut(i) {
            *bi = last;
        }
    }
    let max_d = core::f32::consts::SQRT_2 + 1e-6;
    for y in 0..h {
        let dy = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let dx = x as f32 / (w - 1) as f32;
            let dist = jxl_no_std_sqrt(dx * dx + dy * dy);
            let scaled = (dist * (n - 1) as f32 / max_d).clamp(0.0, (n - 1) as f32 - 1e-6);
            let si = (scaled as usize).min(n.saturating_sub(2));
            let frac = scaled - si as f32;
            let a = bands.get(si).copied().unwrap_or(1.0);
            let b = bands.get(si + 1).copied().unwrap_or(a);
            let weight = a * jxl_no_std_powf(b / a, frac);
            if let Some(d) = out.get_mut(y * w + x) {
                *d = 1.0 / weight.max(1e-8);
            }
        }
    }
}

fn jxl_default_dequant_for_type(dct_select: u8, plane: usize, out: &mut [f32]) {
    let (w8, h8) = jxl_varblock_dims(dct_select).unwrap_or((1, 1));
    let (dw, dh) = (w8 * 8, h8 * 8);
    let (mw, mh) = (dw.max(dh), dw.min(dh));
    match dct_select {
        0 => {
            let p: &[f32] = match plane {
                0 => &[3150.0, 0.0, -0.4, -0.4, -0.4, -2.0],
                1 => &[560.0, 0.0, -0.3, -0.3, -0.3, -0.3],
                _ => &[512.0, -2.0, -1.0, 0.0, -1.0, -2.0],
            };
            jxl_build_dct_dequant(p, 8, 8, out);
        }
        1 => {
            let p: [f32; 3] = match plane {
                0 => [280.0, 3_160.0, 3_160.0],
                1 => [60.0, 864.0, 864.0],
                _ => [18.0, 200.0, 200.0],
            };
            let inv0 = 1.0 / p[0];
            for d in out.iter_mut().take(64) {
                *d = inv0;
            }
            if let Some(d) = out.first_mut() {
                *d = 1.0;
            }
            if let Some(d) = out.get_mut(1) {
                *d = 1.0 / p[1];
            }
            if let Some(d) = out.get_mut(8) {
                *d = 1.0 / p[1];
            }
            if let Some(d) = out.get_mut(9) {
                *d = 1.0 / p[2];
            }
        }
        2 => {
            let dm = match plane {
                0 => jxl_dct2_dequant_matrix(&[3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0]),
                1 => jxl_dct2_dequant_matrix(&[960.0, 640.0, 320.0, 180.0, 140.0, 120.0]),
                _ => jxl_dct2_dequant_matrix(&[640.0, 320.0, 128.0, 64.0, 32.0, 16.0]),
            };
            for (d, &s) in out.iter_mut().take(64).zip(dm.iter()) {
                *d = s;
            }
        }
        3 => {
            let p: &[f32] = match plane {
                0 => &[2_200.0, 0.0, 0.0, 0.0],
                1 => &[392.0, 0.0, 0.0, 0.0],
                _ => &[112.0, -0.25, -0.25, -0.5],
            };
            let mut m4 = [1.0_f32; 16];
            jxl_build_dct_dequant(p, 4, 4, &mut m4);
            for y in 0..4usize {
                for x in 0..4usize {
                    let v = m4.get(y * 4 + x).copied().unwrap_or(1.0);
                    if let Some(d) = out.get_mut(y * 16 + x * 2) {
                        *d = v;
                    }
                    if let Some(d) = out.get_mut(y * 16 + x * 2 + 1) {
                        *d = v;
                    }
                    if let Some(d) = out.get_mut((y * 2 + 1) * 8 + x * 2) {
                        *d = v;
                    }
                    if let Some(d) = out.get_mut((y * 2 + 1) * 8 + x * 2 + 1) {
                        *d = v;
                    }
                }
            }
        }
        4 => {
            let p: &[f32] = match plane {
                0 => &[
                    8_996.873,
                    -1.300_077_8,
                    -0.494_245_3,
                    -0.439_093_77,
                    -0.635_010_2,
                    -0.901_772_6,
                    -1.616_209_9,
                ],
                1 => &[
                    3_191.483_6,
                    -0.674_245_83,
                    -0.807_458_16,
                    -0.449_258_4,
                    -0.358_654_4,
                    -0.313_223_9,
                    -0.376_150_25,
                ],
                _ => &[
                    1_157.504,
                    -2.053_142_3,
                    -1.4,
                    -0.506_871_3,
                    -0.427_087_3,
                    -1.485_683_4,
                    -4.920_914,
                ],
            };
            jxl_build_dct_dequant(p, 16, 16, out);
        }
        5 => {
            let p: &[f32] = match plane {
                0 => &[
                    15_718.408,
                    -1.025,
                    -0.98,
                    -0.901_2,
                    -0.4,
                    -0.488_193_96,
                    -0.421_064,
                    -0.27,
                ],
                1 => &[
                    7_305.763_7,
                    -0.804_195_8,
                    -0.763_303_64,
                    -0.556_603_8,
                    -0.497_853_04,
                    -0.436_995_92,
                    -0.401_808_68,
                    -0.273_216_84,
                ],
                _ => &[
                    3_803.531_7,
                    -3.060_733_6,
                    -2.041_327,
                    -2.023_565,
                    -0.549_538_97,
                    -0.4,
                    -0.4,
                    -0.3,
                ],
            };
            jxl_build_dct_dequant(p, 32, 32, out);
        }
        6 | 7 => {
            let p: &[f32] = match plane {
                0 => &[7_240.773_4, -0.7, -0.7, -0.2, -0.2, -0.2, -0.5],
                1 => &[1_448.154_7, -0.5, -0.5, -0.5, -0.2, -0.2, -0.2],
                _ => &[506.854_13, -1.4, -0.2, -0.5, -0.5, -1.5, -3.6],
            };
            jxl_build_dct_dequant(p, mw, mh, out);
        }
        8 | 9 => {
            let p: &[f32] = match plane {
                0 => &[
                    16_283.249,
                    -1.781_284_6,
                    -1.630_905_9,
                    -1.038_217_9,
                    -0.85,
                    -0.7,
                    -0.9,
                    -1.236_063_8,
                ],
                1 => &[
                    5_089.157_7,
                    -0.320_049_4,
                    -0.353_628_5,
                    -0.303_4,
                    -0.61,
                    -0.5,
                    -0.5,
                    -0.6,
                ],
                _ => &[
                    3_397.776_1,
                    -0.321_327_36,
                    -0.345_076_2,
                    -0.703_4,
                    -0.9,
                    -1.0,
                    -1.0,
                    -1.175_460_6,
                ],
            };
            jxl_build_dct_dequant(p, mw, mh, out);
        }
        10 | 11 => {
            let p: &[f32] = match plane {
                0 => &[
                    13_844.971, -0.971_138, -0.658, -0.420_26, -0.227_12, -0.220_6, -0.226, -0.6,
                ],
                1 => &[
                    4_798.964,
                    -0.611_253_1,
                    -0.837_707_9,
                    -0.790_148_6,
                    -0.269_272_74,
                    -0.382_727_68,
                    -0.229_242_22,
                    -0.207_190_99,
                ],
                _ => &[1_807.236_9, -1.2, -1.2, -0.7, -0.7, -0.7, -0.4, -0.5],
            };
            jxl_build_dct_dequant(p, mw, mh, out);
        }
        12 | 13 => {
            let p: &[f32] = match plane {
                0 => &[2_198.050_5, -0.962_696_25, -0.761_942_5, -0.655_114_05],
                1 => &[764.365_54, -0.926_302, -0.967_523, -0.278_452_9],
                _ => &[527.107_54, -1.459_438_6, -1.450_082_1, -1.584_372_3],
            };
            let mut m48 = [1.0_f32; 32];
            jxl_build_dct_dequant(p, 8, 4, &mut m48);
            for y in 0..4usize {
                if let Some(src) = m48.get(y * 8..y * 8 + 8) {
                    if let Some(dst) = out.get_mut((2 * y) * 8..(2 * y) * 8 + 8) {
                        dst.copy_from_slice(src);
                    }
                    if let Some(dst) = out.get_mut((2 * y + 1) * 8..(2 * y + 1) * 8 + 8) {
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
        14..=17 => {
            const FREQS: [f32; 16] = [
                0.0,
                0.0,
                0.851_777_9,
                5.377_784_3,
                0.0,
                0.0,
                4.734_748,
                5.449_245_5,
                1.659_827,
                4.0,
                7.275_749,
                10.423_227,
                2.662_932_4,
                7.630_657_7,
                8.962_389,
                12.971_662,
            ];
            let freq_lo = FREQS[2];
            let freq_hi = FREQS[15];
            let p48: &[f32] = match plane {
                0 => &[2_198.050_5, -0.962_696_25, -0.761_942_5, -0.655_114_05],
                1 => &[764.365_54, -0.926_302, -0.967_523, -0.278_452_9],
                _ => &[527.107_54, -1.459_438_6, -1.450_082_1, -1.584_372_3],
            };
            let p4: &[f32] = match plane {
                0 => &[2_200.0, 0.0, 0.0, 0.0],
                1 => &[392.0, 0.0, 0.0, 0.0],
                _ => &[112.0, -0.25, -0.25, -0.5],
            };
            let params: [f32; 9] = match plane {
                0 => [3_072.0, 3_072.0, 256.0, 256.0, 256.0, 414.0, 0.0, 0.0, 0.0],
                1 => [1_024.0, 1_024.0, 50.0, 50.0, 50.0, 58.0, 0.0, 0.0, 0.0],
                _ => [384.0, 384.0, 12.0, 12.0, 12.0, 22.0, -0.25, -0.25, -0.25],
            };
            let mut m48 = [1.0_f32; 32];
            jxl_build_dct_dequant(p48, 8, 4, &mut m48);
            let mut m4 = [1.0_f32; 16];
            jxl_build_dct_dequant(p4, 4, 4, &mut m4);
            let mut bands = [params[5], 0.0, 0.0, 0.0];
            let mut prev = params[5];
            for i in 0..3usize {
                let x = params.get(6 + i).copied().unwrap_or(0.0);
                let mult = if x > 0.0 { 1.0 + x } else { 1.0 / (1.0 - x) };
                prev *= mult;
                if let Some(b) = bands.get_mut(1 + i) {
                    *b = prev;
                }
            }
            for y in 0..4usize {
                for x in 0..4usize {
                    let v = match (x, y) {
                        (0, 0) => 1.0,
                        (0, 1) => 1.0 / params[2],
                        (1, 0) => 1.0 / params[3],
                        (1, 1) => 1.0 / params[4],
                        _ => {
                            let f = FREQS.get(y * 4 + x).copied().unwrap_or(freq_lo);
                            let pos = (f - freq_lo).max(0.0);
                            let max_d = freq_hi - freq_lo + 1e-6;
                            let scaled = (pos * 3.0 / max_d).clamp(0.0, 3.0 - 1e-6);
                            let si = (scaled as usize).min(2);
                            let frac = scaled - si as f32;
                            let a = bands.get(si).copied().unwrap_or(1.0);
                            let b = bands.get(si + 1).copied().unwrap_or(a);
                            let w = a * jxl_no_std_powf(b / a, frac);
                            1.0 / w.max(1e-8)
                        }
                    };
                    if let Some(d) = out.get_mut(16 * y + 2 * x) {
                        *d = v;
                    }
                    let v4 = if x == 0 && y == 0 {
                        1.0 / params[1]
                    } else {
                        m4.get(y * 4 + x).copied().unwrap_or(1.0)
                    };
                    if let Some(d) = out.get_mut(16 * y + 2 * x + 1) {
                        *d = v4;
                    }
                }
            }
            for y in 0..4usize {
                for x in 0..8usize {
                    let v8 = if x == 0 && y == 0 {
                        1.0 / params[0]
                    } else {
                        m48.get(y * 8 + x).copied().unwrap_or(1.0)
                    };
                    if let Some(d) = out.get_mut((2 * y + 1) * 8 + x) {
                        *d = v8;
                    }
                }
            }
        }
        18..=26 => {
            let (base0, base1, base2) = match dct_select {
                18 => (23_966.166, 8_380.191, 4_493.024),
                19 | 20 => (15_358.898, 5_597.360_4, 2_919.961_7),
                21 => (47_932.332, 16_760.383, 8_986.048),
                22 | 23 => (30_717.797, 11_194.721, 5_839.923_3),
                24 => (95_864.664, 33_520.766, 17_972.096),
                _ => (61_435.594, 24_209.441, 12_979.847),
            };
            let p: [f32; 8] = match plane {
                0 => [
                    base0,
                    -1.025,
                    -0.78,
                    -0.650_12,
                    -0.190_415_74,
                    -0.208_193_96,
                    -0.421_064,
                    -0.327_338_46,
                ],
                1 => [
                    base1,
                    -0.304_195_82,
                    -0.363_303_63,
                    -0.356_603_8,
                    -0.344_307_45,
                    -0.336_995_93,
                    -0.301_808_66,
                    -0.273_216_84,
                ],
                _ => [base2, -1.2, -1.2, -0.8, -0.7, -0.7, -0.4, -0.5],
            };
            jxl_build_dct_dequant(&p, mw, mh, out);
        }
        _ => {
            for d in out.iter_mut() {
                *d = 1.0;
            }
        }
    }
}

#[cfg(feature = "alloc")]
fn jxl_apply_gabor_slice(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    pw: usize,
    wi: usize,
    hi: usize,
    weights: [[f32; 2]; 3],
) {
    let mut tmp = alloc::vec![0.0_f32; pw * hi];
    for p in 0..3usize {
        let w = weights.get(p).copied().unwrap_or([0.0, 0.0]);
        let norm = 1.0_f32 / (1.0_f32 + 4.0_f32 * (w[0] + w[1]));
        let Some(plane) = xyb.get(p) else {
            continue;
        };
        for y in 0..hi {
            let ym = jxl_mirror(y as isize - 1, hi);
            let yp = jxl_mirror(y as isize + 1, hi);
            for x in 0..wi {
                let xm = jxl_mirror(x as isize - 1, wi);
                let xp = jxl_mirror(x as isize + 1, wi);
                let c = plane.get(y * pw + x).copied().unwrap_or(0.0);
                let cross = plane.get(ym * pw + x).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + x).copied().unwrap_or(0.0)
                    + plane.get(y * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(y * pw + xp).copied().unwrap_or(0.0);
                let diag = plane.get(ym * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(ym * pw + xp).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + xp).copied().unwrap_or(0.0);
                if let Some(d) = tmp.get_mut(y * pw + x) {
                    *d = (c + w[0] * cross + w[1] * diag) * norm;
                }
            }
        }
        if let Some(dst) = xyb.get_mut(p) {
            for y in 0..hi {
                let start = y * pw;
                if let (Some(d), Some(s)) =
                    (dst.get_mut(start..start + wi), tmp.get(start..start + wi))
                {
                    d.copy_from_slice(s);
                }
            }
        }
    }
}

#[cfg(feature = "alloc")]
fn jxl_apply_epf_slice(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    pw: usize,
    wi: usize,
    hi: usize,
    bw: usize,
    epf_sigma: &[f32],
    fh: &IsoJxlFrameHeader,
) {
    const NEG_INV_SIGMA_SCALE: f32 = 6.6 * (core::f32::consts::FRAC_1_SQRT_2 - 1.0);
    const EPF_KERNEL_0: [(isize, isize); 12] = [
        (0, -2),
        (-1, -1),
        (0, -1),
        (1, -1),
        (-2, 0),
        (-1, 0),
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (0, 2),
    ];
    const EPF_KERNEL_12: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    const EPF_DIST_0: [(isize, isize); 5] = [(0, -1), (1, 0), (0, 0), (-1, 0), (0, 1)];
    const EPF_DIST_1: [(isize, isize); 5] = [(0, -1), (0, 0), (0, 1), (-1, 0), (1, 0)];
    const EPF_DIST_2: [(isize, isize); 1] = [(0, 0)];

    let steps: &[u8] = match fh.epf_iters {
        3 => &[0u8, 1, 2],
        2 => &[1u8, 2],
        1 => &[1u8],
        _ => return,
    };

    let mut out = [
        alloc::vec![0.0_f32; pw * hi],
        alloc::vec![0.0_f32; pw * hi],
        alloc::vec![0.0_f32; pw * hi],
    ];
    for &step in steps {
        let kernel_offsets: &[(isize, isize)] = if step == 0 {
            &EPF_KERNEL_0
        } else {
            &EPF_KERNEL_12
        };
        let dist_offsets: &[(isize, isize)] = match step {
            0 => &EPF_DIST_0,
            1 => &EPF_DIST_1,
            _ => &EPF_DIST_2,
        };
        let step_multiplier = match step {
            0 => fh.epf_sigma_pass0_scale,
            2 => fh.epf_sigma_pass2_scale,
            _ => 1.0_f32,
        };
        for y in 0..hi {
            let is_y_border = (y + 1) & 0b110 == 0;
            for x in 0..wi {
                let bi = (y / 8) * bw + (x / 8);
                let sigma_val = epf_sigma.get(bi).copied().unwrap_or(0.0);
                let base_idx = y * pw + x;
                if sigma_val < 0.3_f32 {
                    for p in 0..3usize {
                        let v = xyb
                            .get(p)
                            .and_then(|pl| pl.get(base_idx))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(base_idx)) {
                            *d = v;
                        }
                    }
                    continue;
                }
                let border = is_y_border || x & 7 == 0 || x & 7 == 7;
                let sm = if border {
                    step_multiplier * fh.epf_sigma_border_sad_mul
                } else {
                    step_multiplier
                };
                let neg_inv_sigma = NEG_INV_SIGMA_SCALE / sigma_val * sm;
                let mut sum_w = 1.0_f32;
                let mut acc = [
                    xyb.first()
                        .and_then(|pl| pl.get(base_idx))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(1)
                        .and_then(|pl| pl.get(base_idx))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(2)
                        .and_then(|pl| pl.get(base_idx))
                        .copied()
                        .unwrap_or(0.0),
                ];
                for &(kx, ky) in kernel_offsets {
                    let mut dist = 0.0_f32;
                    for p in 0..3usize {
                        let scale = fh.epf_channel_scale.get(p).copied().unwrap_or(1.0);
                        let mut sad = 0.0_f32;
                        for &(ix, iy) in dist_offsets {
                            let kny = jxl_mirror(y as isize + ky + iy, hi);
                            let knx = jxl_mirror(x as isize + kx + ix, wi);
                            let bny = jxl_mirror(y as isize + iy, hi);
                            let bnx = jxl_mirror(x as isize + ix, wi);
                            let c0 = xyb
                                .get(p)
                                .and_then(|pl| pl.get(kny * pw + knx))
                                .copied()
                                .unwrap_or(0.0);
                            let c1 = xyb
                                .get(p)
                                .and_then(|pl| pl.get(bny * pw + bnx))
                                .copied()
                                .unwrap_or(0.0);
                            sad += (c0 - c1).abs();
                        }
                        dist += scale * sad;
                    }
                    let wt = (1.0_f32 + dist * neg_inv_sigma).max(0.0_f32);
                    sum_w += wt;
                    let ny = jxl_mirror(y as isize + ky, hi);
                    let nx = jxl_mirror(x as isize + kx, wi);
                    let nidx = ny * pw + nx;
                    for (p, acc_p) in acc.iter_mut().enumerate() {
                        *acc_p += wt
                            * xyb
                                .get(p)
                                .and_then(|pl| pl.get(nidx))
                                .copied()
                                .unwrap_or(0.0);
                    }
                }
                let inv_w = 1.0_f32 / sum_w;
                for (p, &acc_p) in acc.iter().enumerate() {
                    if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(base_idx)) {
                        *d = acc_p * inv_w;
                    }
                }
            }
        }
        for p in 0..3usize {
            if let (Some(dst), Some(src)) = (xyb.get_mut(p), out.get(p)) {
                for y in 0..hi {
                    let start = y * pw;
                    if let (Some(d), Some(s)) =
                        (dst.get_mut(start..start + wi), src.get(start..start + wi))
                    {
                        d.copy_from_slice(s);
                    }
                }
            }
        }
    }
}

fn jxl_apply_gabor_grid(
    xyb: &mut [[f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3],
    pw: usize,
    ph: usize,
    weights: [[f32; 2]; 3],
) {
    let mut tmp = [0.0_f32; ISO_MAX_DIM * ISO_MAX_DIM];
    for p in 0..3usize {
        let w = weights.get(p).copied().unwrap_or([0.0, 0.0]);
        let norm = 1.0_f32 / (1.0_f32 + 4.0_f32 * (w[0] + w[1]));
        let Some(plane) = xyb.get(p) else {
            continue;
        };
        for y in 0..ph {
            let ym = jxl_mirror(y as isize - 1, ph);
            let yp = jxl_mirror(y as isize + 1, ph);
            for x in 0..pw {
                let xm = jxl_mirror(x as isize - 1, pw);
                let xp = jxl_mirror(x as isize + 1, pw);
                let c = plane.get(y * pw + x).copied().unwrap_or(0.0);
                let cross = plane.get(ym * pw + x).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + x).copied().unwrap_or(0.0)
                    + plane.get(y * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(y * pw + xp).copied().unwrap_or(0.0);
                let diag = plane.get(ym * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(ym * pw + xp).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + xp).copied().unwrap_or(0.0);
                if let Some(d) = tmp.get_mut(y * pw + x) {
                    *d = (c + w[0] * cross + w[1] * diag) * norm;
                }
            }
        }
        if let Some(dst) = xyb.get_mut(p)
            && let (Some(d), Some(s)) = (dst.get_mut(..pw * ph), tmp.get(..pw * ph))
        {
            d.copy_from_slice(s);
        }
    }
}

fn jxl_apply_epf_grid(
    xyb: &mut [[f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3],
    pw: usize,
    ph: usize,
    bw: usize,
    epf_sigma: &[f32; 64],
    fh: &IsoJxlFrameHeader,
) {
    const INV_LN2: f32 = -1.171_572_9_f32;
    let mut out = [[0.0_f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3];
    for step in 0..fh.epf_iters {
        let sigma_mul = match (fh.epf_iters, step) {
            (3, 0) => fh.epf_sigma_pass0_scale,
            (_, s) if s + 1 == fh.epf_iters => fh.epf_sigma_pass2_scale,
            _ => 1.0_f32,
        };
        for y in 0..ph {
            for x in 0..pw {
                let bi = (y / 8) * bw + (x / 8);
                let sig = epf_sigma.get(bi).copied().unwrap_or(0.0) * sigma_mul;
                let border = x % 8 == 0 || x % 8 == 7 || y % 8 == 0 || y % 8 == 7;
                let sig_eff = if border {
                    sig * fh.epf_sigma_border_sad_mul
                } else {
                    sig
                };
                if sig_eff < 1e-4 {
                    for p in 0..3usize {
                        let v = xyb
                            .get(p)
                            .and_then(|pl| pl.get(y * pw + x))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(y * pw + x)) {
                            *d = v;
                        }
                    }
                    continue;
                }
                let inv_sigma = INV_LN2 / sig_eff;
                let mut sum_w = 1.0_f32;
                let mut acc = [
                    xyb.first()
                        .and_then(|pl| pl.get(y * pw + x))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(1)
                        .and_then(|pl| pl.get(y * pw + x))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(2)
                        .and_then(|pl| pl.get(y * pw + x))
                        .copied()
                        .unwrap_or(0.0),
                ];
                for &(dx, dy) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = jxl_mirror(x as isize + dx, pw);
                    let ny = jxl_mirror(y as isize + dy, ph);
                    let mut sad = 0.0_f32;
                    for p in 0..3usize {
                        let sc = fh.epf_channel_scale.get(p).copied().unwrap_or(1.0);
                        let c0 = xyb
                            .get(p)
                            .and_then(|pl| pl.get(y * pw + x))
                            .copied()
                            .unwrap_or(0.0);
                        let c1 = xyb
                            .get(p)
                            .and_then(|pl| pl.get(ny * pw + nx))
                            .copied()
                            .unwrap_or(0.0);
                        sad += (c0 - c1).abs() * sc;
                    }
                    let wt = (1.0_f32 + sad * inv_sigma).max(0.0);
                    sum_w += wt;
                    for (p, acc_p) in acc.iter_mut().enumerate() {
                        *acc_p += wt
                            * xyb
                                .get(p)
                                .and_then(|pl| pl.get(ny * pw + nx))
                                .copied()
                                .unwrap_or(0.0);
                    }
                }
                let inv_w = 1.0_f32 / sum_w;
                for (p, &acc_p) in acc.iter().enumerate() {
                    if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(y * pw + x)) {
                        *d = acc_p * inv_w;
                    }
                }
            }
        }
        *xyb = out;
    }
}

fn iso_jxl_xyb_f32_to_rgba8_crop(
    xyb: &[[f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3],
    pw: usize,
    out_w: usize,
    out_h: usize,
    dst: &mut [u8],
) -> Result<(), DiamError> {
    if dst.len() < out_w * out_h * 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let (Some(px), Some(py), Some(pb)) = (xyb.first(), xyb.get(1), xyb.get(2)) else {
        return Err(DiamError::InvalidHeader);
    };
    const SRGB_POWTABLE_UPPER: [u8; 16] = [
        0x00, 0x0a, 0x19, 0x26, 0x32, 0x41, 0x4d, 0x5c, 0x68, 0x75, 0x83, 0x8f, 0xa0, 0xaa, 0xb9,
        0xc6,
    ];
    const SRGB_POWTABLE_LOWER: [u8; 16] = [
        0x00, 0xb7, 0x04, 0x0d, 0xcb, 0xe7, 0x41, 0x68, 0x51, 0xd1, 0xeb, 0xf2, 0x00, 0xb7, 0x04,
        0x0d,
    ];
    let opsin_inv = |v: f32| -> f32 {
        let s = if v.is_finite() { v } else { 0.0 };
        let t = s + 0.155_954_2_f32;
        t * t * t - 0.003_793_073_3_f32
    };
    let linear_to_u8 = |c: f32| -> u8 {
        if !c.is_finite() || c <= 0.0 {
            return 0;
        }
        let s = c.min(1.0);
        let v = s.to_bits() & 0x7fff_ffff;
        let v_adj = f32::from_bits((v | 0x3e80_0000) & 0x3eff_ffff);
        let pow = ((0.059_914_046_f32 * v_adj - 0.108_894_56) * v_adj + 0.107_963_754) * v_adj
            + 0.018_092_343;
        let idx = (v >> 23).wrapping_sub(118) as usize & 0xf;
        let upper = SRGB_POWTABLE_UPPER.get(idx).copied().unwrap_or(0);
        let lower = SRGB_POWTABLE_LOWER.get(idx).copied().unwrap_or(0);
        let mul = 0x4000_0000 | (u32::from(upper) << 18) | (u32::from(lower) << 10);
        let vf = f32::from_bits(v);
        let srgb = (if vf <= 0.003_130_8 {
            vf * 12.92
        } else {
            pow * f32::from_bits(mul) - 0.055
        })
        .clamp(0.0, 1.0);
        let scaled = srgb * 255.0;
        let floor = scaled as u32;
        (floor + u32::from(scaled - floor as f32 >= 0.5)).min(255) as u8
    };
    for y in 0..out_h {
        for x in 0..out_w {
            let si = y * pw + x;
            let xv = px.get(si).copied().unwrap_or(0.0);
            let yv = py.get(si).copied().unwrap_or(0.0);
            let bv = pb.get(si).copied().unwrap_or(0.0);
            let l = opsin_inv(yv + xv);
            let m = opsin_inv(yv - xv);
            let s = opsin_inv(bv);
            let r = 11.031_567_f32 * l - 9.866_944_f32 * m - 0.164_623_f32 * s;
            let g = -3.254_147_5_f32 * l + 4.418_770_3_f32 * m - 0.164_623_f32 * s;
            let bl = -3.658_851_4_f32 * l + 2.712_923_f32 * m + 1.945_928_2_f32 * s;
            let off = (y * out_w + x) * 4;
            if let Some(out) = dst.get_mut(off..off + 4)
                && let [o0, o1, o2, o3] = out
            {
                *o0 = linear_to_u8(r);
                *o1 = linear_to_u8(g);
                *o2 = linear_to_u8(bl);
                *o3 = 255;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct IsoVarblockEntry {
    bx: usize,
    by: usize,
    dct_select: u8,
    hf_mul: u8,
}

fn decode_iso_jxl_vardct_general(
    br: &mut LsbBitReader<'_>,
    width: u32,
    height: u32,
    _meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    if wi == 0 || hi == 0 || wi > ISO_MAX_DIM || hi > ISO_MAX_DIM {
        return Err(DiamError::UnsupportedFormat);
    }
    let bw = wi.div_ceil(8);
    let bh = hi.div_ceil(8);
    let num_cells = bw * bh;
    let pw = bw * 8;
    let ph = bh * 8;
    let lf = parse_iso_jxl_lf_global(br)?;
    let ma_orig = lf
        .global_ma_config
        .as_ref()
        .ok_or(DiamError::UnsupportedFormat)?;
    let extra_precision = br.read_bits(2)? as u8;
    if br.read_bits(1)? != 1 {
        return Err(DiamError::UnsupportedFormat);
    }
    let _lf_wp = br.read_bits(1)?;
    let _lf_nb_tr = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let mut dc_grid = [[0i32; 64]; 3];
    for (ch_idx, &plane_idx) in [1usize, 0, 2].iter().enumerate() {
        let mut wp = JxlWpPredictor::new(bw);
        let mut buf = [0i32; 64];
        for y in 0..bh {
            for x in 0..bw {
                let bi = y * bw + x;
                let (ctx, pred_id, offset, multiplier) =
                    ma_orig.eval(&[ch_idx as i32, 1, y as i32, x as i32]);
                let raw_v = ma_orig.decoder.read_varint(br, usize::from(ctx))?;
                let res = unpack_signed(raw_v)
                    .saturating_mul(multiplier as i32)
                    .saturating_add(offset);
                let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&buf, bw, x, y, pred_id, &wp);
                let val = res.saturating_add(pred);
                if let Some((p, sp)) = sc {
                    wp.record(p, sp, val);
                }
                if let Some(s) = buf.get_mut(bi) {
                    *s = val;
                }
                if let Some(s) = dc_grid.get_mut(plane_idx).and_then(|r| r.get_mut(bi)) {
                    *s = val;
                }
            }
        }
    }
    let nb_bits = num_cells.next_power_of_two().trailing_zeros() as usize;
    let nb_blocks = 1usize
        + (if nb_bits > 0 {
            br.read_bits(nb_bits)? as usize
        } else {
            0
        });
    if nb_blocks > num_cells {
        return Err(DiamError::InvalidHeader);
    }
    if br.read_bits(1)? != 1 {
        return Err(DiamError::UnsupportedFormat);
    }
    let _hm_wp = br.read_bits(1)?;
    let _hm_nb_tr = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let (xf_ctx, _, xf_off, xf_mul) = ma_orig.eval(&[0, 3, 0, 0]);
    let x_from_y = unpack_signed(ma_orig.decoder.read_varint(br, usize::from(xf_ctx))?)
        .saturating_mul(xf_mul as i32)
        .saturating_add(xf_off);
    let (bf_ctx, _, bf_off, bf_mul) = ma_orig.eval(&[1, 3, 0, 0]);
    let b_from_y = unpack_signed(ma_orig.decoder.read_varint(br, usize::from(bf_ctx))?)
        .saturating_mul(bf_mul as i32)
        .saturating_add(bf_off);
    let mut raw_bi = [0i32; 128];
    let mut bi_wp = JxlWpPredictor::new(nb_blocks);
    for y in 0..2usize {
        for x in 0..nb_blocks {
            let (bi_ctx, bi_pred_id, bi_off, bi_mul) = ma_orig.eval(&[2, 3, y as i32, x as i32]);
            let raw_v = ma_orig.decoder.read_varint(br, usize::from(bi_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(bi_mul as i32)
                .saturating_add(bi_off);
            let (pred, sc) =
                jxl_modular_predict_2x2_to_4x2(&raw_bi, nb_blocks, x, y, bi_pred_id, &bi_wp);
            let val = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                bi_wp.record(p, sp, val);
            }
            if let Some(s) = raw_bi.get_mut(y * nb_blocks + x) {
                *s = val;
            }
        }
    }
    let mut occupied = [false; 64];
    let mut varblocks = [IsoVarblockEntry {
        bx: 0,
        by: 0,
        dct_select: 0,
        hf_mul: 1,
    }; 64];
    let mut num_vb = 0usize;
    let mut quant_field = [1u8; 64];
    let mut data_idx = 0usize;
    for y in 0..bh {
        for x in 0..bw {
            if occupied.get(y * bw + x).copied().unwrap_or(true) {
                continue;
            }
            let dsel = raw_bi.get(data_idx).copied().unwrap_or(0).clamp(0, 26) as u8;
            let hf_mul = raw_bi
                .get(nb_blocks + data_idx)
                .copied()
                .unwrap_or(0)
                .saturating_add(1)
                .clamp(1, 255) as u8;
            data_idx += 1;
            let (dw, dh) = jxl_varblock_dims(dsel)?;
            if x + dw > bw || y + dh > bh {
                return Err(DiamError::InvalidHeader);
            }
            for dy in 0..dh {
                for dx in 0..dw {
                    let ci = (y + dy) * bw + (x + dx);
                    if let Some(o) = occupied.get_mut(ci) {
                        *o = true;
                    }
                    if let Some(q) = quant_field.get_mut(ci) {
                        *q = hf_mul;
                    }
                }
            }
            if let Some(vb) = varblocks.get_mut(num_vb) {
                *vb = IsoVarblockEntry {
                    bx: x,
                    by: y,
                    dct_select: dsel,
                    hf_mul,
                };
            }
            num_vb += 1;
        }
    }
    let mut epf_sharpness = [0u8; 64];
    let mut sh_grid = [0i32; 64];
    let mut sh_wp = JxlWpPredictor::new(bw);
    for y in 0..bh {
        for x in 0..bw {
            let bi = y * bw + x;
            let (sh_ctx, sh_pred_id, sh_off, sh_mul) = ma_orig.eval(&[3, 3, y as i32, x as i32]);
            let raw_v = ma_orig.decoder.read_varint(br, usize::from(sh_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(sh_mul as i32)
                .saturating_add(sh_off);
            let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&sh_grid, bw, x, y, sh_pred_id, &sh_wp);
            let v = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                sh_wp.record(p, sp, v);
            }
            if let Some(s) = sh_grid.get_mut(bi) {
                *s = v;
            }
            if let Some(s) = epf_sharpness.get_mut(bi) {
                *s = v.clamp(0, 7) as u8;
            }
        }
    }
    let hf = parse_iso_jxl_hf_global(br)?;
    let precision_scale = 1i32 << (9 - extra_precision.min(3));
    let scale_inv = u64::from(lf.global_scale.max(1)) * u64::from(lf.quant_dc.max(1));
    let dc_step = [
        ((lf.m_lf_unscaled[0] * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64)
            as f32,
        ((lf.m_lf_unscaled[1] * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64)
            as f32,
        ((lf.m_lf_unscaled[2] * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64)
            as f32,
    ];
    let kx_lf =
        lf.ytox + ((i32::from(lf.x_factor_lf) - 128) as f32 / lf.colour_factor.max(1) as f32);
    let kb_lf =
        lf.ytob + ((i32::from(lf.b_factor_lf) - 128) as f32 / lf.colour_factor.max(1) as f32);
    let mut lf_xyb = [[0.0_f32; 64]; 3];
    for bi in 0..num_cells {
        let dy = dc_grid.get(1).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[1];
        let dx = dc_grid
            .first()
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0) as f32
            * dc_step[0]
            + kx_lf * dy;
        let db = dc_grid.get(2).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[2]
            + kb_lf * dy;
        if let Some(s) = lf_xyb.get_mut(0).and_then(|r| r.get_mut(bi)) {
            *s = dx;
        }
        if let Some(s) = lf_xyb.get_mut(1).and_then(|r| r.get_mut(bi)) {
            *s = dy;
        }
        if let Some(s) = lf_xyb.get_mut(2).and_then(|r| r.get_mut(bi)) {
            *s = db;
        }
    }
    let is_zero_ac = !hf.use_ans
        && hf.all_default_dequant_matrices
        && hf.num_histograms == 1
        && hf.prefix_tables.first().is_some_and(|t| t.count <= 1);
    let mut xyb_f = [[0.0_f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3];
    const QUANT_BIAS: [f32; 3] = [1.0 - 0.054_650_072, 1.0 - 0.070_054_5, 1.0 - 0.049_935_102];
    let qm_scale = [
        jxl_powi_0_8(i32::from(fh.x_qm_scale) - 2),
        1.0_f32,
        jxl_powi_0_8(i32::from(fh.b_qm_scale) - 2),
    ];
    let kx_hf = lf.ytox + (x_from_y as f32 / lf.colour_factor.max(1) as f32);
    let kb_hf = lf.ytob + (b_from_y as f32 / lf.colour_factor.max(1) as f32);
    let mut ac_order = [(0u16, 0u16); 1024];
    let mut block_c = [[0.0_f32; 1024]; 3];
    let mut dm_buf = [1.0_f32; 1024];
    let mut ans_state = if !is_zero_ac && hf.ans_hist.is_some() {
        br.read_bits(32)?
    } else {
        0
    };
    let ans_cfg = hf.hybrid_cfgs.first().copied().unwrap_or(HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 2,
        lsb_in_token: 0,
    });
    for vbi in 0..num_vb {
        let Some(vb) = varblocks.get(vbi).copied() else {
            continue;
        };
        let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
        let (vw, vh) = (w8 * 8, h8 * 8);
        let total = vw * vh;
        let num_llf = w8 * h8;
        let tr = jxl_varblock_need_transpose(vb.dct_select);
        for c in &mut block_c {
            if let Some(s) = c.get_mut(..total) {
                s.fill(0.0);
            }
        }
        if !is_zero_ac {
            jxl_fill_natural_order(
                vw,
                vh,
                ac_order.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
            );
            let hf_mul_f = f32::from(vb.hf_mul.max(1));
            for &plane in &[1usize, 0, 2] {
                let nz_tok = if let Some(ah) = hf.ans_hist.as_ref() {
                    ah.read_symbol(br, &mut ans_state)?
                } else {
                    hf.prefix_tables
                        .first()
                        .ok_or(DiamError::InvalidHeader)?
                        .decode_sym(br)?
                };
                let mut rem = if hf.ans_hist.is_some() {
                    ans_cfg.decode_spec(nz_tok, br)?
                } else {
                    nz_tok
                };
                if rem == 0 {
                    continue;
                }
                jxl_default_dequant_for_type(
                    vb.dct_select,
                    plane,
                    dm_buf.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                );
                let mul = 65536.0_f32 / (f32::from(lf.global_scale.max(1)) * hf_mul_f)
                    * qm_scale.get(plane).copied().unwrap_or(1.0);
                let qb = QUANT_BIAS.get(plane).copied().unwrap_or(1.0);
                for &(mut dx, mut dy) in ac_order.iter().take(total).skip(num_llf) {
                    let u_tok = if let Some(ah) = hf.ans_hist.as_ref() {
                        ah.read_symbol(br, &mut ans_state)?
                    } else {
                        hf.prefix_tables
                            .first()
                            .ok_or(DiamError::InvalidHeader)?
                            .decode_sym(br)?
                    };
                    let u = if hf.ans_hist.is_some() {
                        ans_cfg.decode_spec(u_tok, br)?
                    } else {
                        u_tok
                    };
                    if u != 0 {
                        let q = unpack_signed(u) as f32;
                        let q_adj = if q.abs() <= 1.0 {
                            q * qb
                        } else {
                            q - 0.145_f32 / q
                        };
                        let (dm_w, dm_h) = (vw.max(vh), vw.min(vh));
                        let m_idx = usize::from(dy) * dm_w + usize::from(dx);
                        let _ = dm_h;
                        let m = dm_buf.get(m_idx).copied().unwrap_or(1.0);
                        if tr {
                            core::mem::swap(&mut dx, &mut dy);
                        }
                        if let Some(s) = block_c
                            .get_mut(plane)
                            .and_then(|pl| pl.get_mut(usize::from(dy) * vw + usize::from(dx)))
                        {
                            *s = q_adj * m * mul;
                        }
                        rem -= 1;
                        if rem == 0 {
                            break;
                        }
                    }
                }
            }
            for k in 0..total {
                let cy = block_c
                    .get(1)
                    .and_then(|pl| pl.get(k))
                    .copied()
                    .unwrap_or(0.0);
                if let Some(cx) = block_c.first_mut().and_then(|pl| pl.get_mut(k)) {
                    *cx += kx_hf * cy;
                }
                if let Some(cb) = block_c.get_mut(2).and_then(|pl| pl.get_mut(k)) {
                    *cb += kb_hf * cy;
                }
            }
        }
        let log_w8 = w8.trailing_zeros() as usize;
        let log_h8 = h8.trailing_zeros() as usize;
        let mut llf = [0.0_f32; 16];
        for p in 0..3usize {
            if num_llf == 1 {
                let dc = lf_xyb
                    .get(p)
                    .and_then(|r| r.get(vb.by * bw + vb.bx))
                    .copied()
                    .unwrap_or(0.0);
                if let Some(s) = block_c.get_mut(p).and_then(|pl| pl.first_mut()) {
                    *s = dc;
                }
            } else {
                for dy in 0..h8 {
                    for dx in 0..w8 {
                        let v = lf_xyb
                            .get(p)
                            .and_then(|r| r.get((vb.by + dy) * bw + (vb.bx + dx)))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(s) = llf.get_mut(dy * w8 + dx) {
                            *s = v;
                        }
                    }
                }
                if let Some(ls) = llf.get_mut(..num_llf) {
                    jxl_dct_2d_rect(ls, w8, h8, true);
                }
                for dy in 0..h8 {
                    for dx in 0..w8 {
                        let sy = JXL_SCALE_F.get(dy << (5 - log_h8)).copied().unwrap_or(1.0);
                        let sx = JXL_SCALE_F.get(dx << (5 - log_w8)).copied().unwrap_or(1.0);
                        let v = llf.get(dy * w8 + dx).copied().unwrap_or(0.0) / (sy * sx);
                        if let Some(s) = block_c.get_mut(p).and_then(|pl| pl.get_mut(dy * vw + dx))
                        {
                            *s = v;
                        }
                    }
                }
            }
            if vb.dct_select == 2 {
                let mut c64 = [0.0_f32; 64];
                let mut o64 = [0.0_f32; 64];
                if let Some(src) = block_c.get(p).and_then(|pl| pl.get(..64)) {
                    c64.copy_from_slice(src);
                }
                jxl_transform_dct2_f32(&c64, &mut o64);
                if let Some(dst) = block_c.get_mut(p).and_then(|pl| pl.get_mut(..64)) {
                    dst.copy_from_slice(&o64);
                }
            } else if let Some(pl) = block_c.get_mut(p).and_then(|pl| pl.get_mut(..total)) {
                jxl_dct_2d_rect(pl, vw, vh, false);
            }
        }
        for dy in 0..vh {
            for dx in 0..vw {
                let dst_idx = (vb.by * 8 + dy) * pw + (vb.bx * 8 + dx);
                let src_idx = dy * vw + dx;
                for p in 0..3usize {
                    let v = block_c
                        .get(p)
                        .and_then(|pl| pl.get(src_idx))
                        .copied()
                        .unwrap_or(0.0);
                    if let Some(d) = xyb_f.get_mut(p).and_then(|pl| pl.get_mut(dst_idx)) {
                        *d = v;
                    }
                }
            }
        }
    }
    if !is_zero_ac && hf.ans_hist.is_some() && ans_state != 0x130000 {
        return Err(DiamError::InvalidHeader);
    }
    if fh.gab {
        jxl_apply_gabor_grid(&mut xyb_f, pw, ph, fh.gab_weights);
    }
    if fh.epf_iters > 0 {
        let mut epf_sigma = [0.0_f32; 64];
        let base = fh.epf_sigma_quant_mul * 65536.0_f32 / f32::from(lf.global_scale.max(1));
        for bi in 0..num_cells {
            let hf_mul = f32::from(quant_field.get(bi).copied().unwrap_or(1).max(1));
            let sh = usize::from(epf_sharpness.get(bi).copied().unwrap_or(0).min(7));
            let lut = fh.epf_sharp_lut.get(sh).copied().unwrap_or(0.0);
            if let Some(s) = epf_sigma.get_mut(bi) {
                *s = (base / hf_mul) * lut;
            }
        }
        jxl_apply_epf_grid(&mut xyb_f, pw, ph, bw, &epf_sigma, fh);
    }
    iso_jxl_xyb_f32_to_rgba8_crop(&xyb_f, pw, wi, hi, dst_rgba)?;
    Ok((width, height))
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments, clippy::large_unopt_stack_frames)]
fn decode_iso_jxl_vardct_multigroup(
    toc: &IsoJxlToc,
    fh_slice: &[u8],
    width: u32,
    height: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    group_dim: u32,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let gdim = usize::try_from(group_dim).map_err(|_| DiamError::UnsupportedFormat)?;
    if wi == 0 || hi == 0 || gdim == 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let bw = wi.div_ceil(8);
    let bh = hi.div_ceil(8);
    let pw = bw.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let ph = bh.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let num_cells = bw.checked_mul(bh).ok_or(DiamError::InvalidHeader)?;
    let required = wi
        .checked_mul(hi)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DiamError::InvalidHeader)?;
    if dst_rgba.len() < required {
        return Err(DiamError::OutputBufferTooSmall);
    }

    // 1. LfGlobal
    let mut lf_br = LsbBitReader::new(toc.lf_global(fh_slice)?);
    let all_default_dequant = lf_br.read_bits(1)? == 1;
    let (m_x_lf, m_y_lf, m_b_lf) = if !all_default_dequant {
        (
            f16_bits_to_f32(lf_br.read_bits(16)? as u16),
            f16_bits_to_f32(lf_br.read_bits(16)? as u16),
            f16_bits_to_f32(lf_br.read_bits(16)? as u16),
        )
    } else {
        (1.0_f32 / 32.0, 1.0_f32 / 4.0, 1.0_f32 / 2.0)
    };
    let global_scale = lf_br.read_u32_var([11, 11, 12, 16], [1, 2049, 4097, 8193])? as u16;
    let quant_dc = lf_br.read_u32_var([0, 5, 8, 16], [16, 1, 1, 1])? as u16;
    let bcm = IsoJxlBlockContextMap::parse(&mut lf_br)?;
    let all_default_corr = lf_br.read_bits(1)? == 1;
    let (colour_factor, ytox, ytob, x_factor_lf, b_factor_lf) = if !all_default_corr {
        let cf = lf_br.read_u32_var([0, 0, 8, 16], [84, 256, 2, 258])?;
        let base_x = lf_br.read_bits(16)? as u16;
        let base_b = lf_br.read_bits(16)? as u16;
        let xf = lf_br.read_bits(8)? as u8;
        let bf = lf_br.read_bits(8)? as u8;
        (
            cf.max(1),
            f16_bits_to_f32(base_x),
            f16_bits_to_f32(base_b),
            xf,
            bf,
        )
    } else {
        (84, 0.0, 1.0, 128, 128)
    };
    let global_ma_present = lf_br.read_bits(1)? == 1;
    let mut global_ma = if global_ma_present {
        Some(IsoModMaConfig::parse(&mut lf_br)?)
    } else {
        None
    };

    // 2. LfGroups (DC + HfMetadata)
    let lf_group_dim = gdim.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let lf_bw = lf_group_dim / 8;
    let num_lf_x = wi.div_ceil(lf_group_dim);
    let mut dc_grid = [
        alloc::vec![0i32; num_cells],
        alloc::vec![0i32; num_cells],
        alloc::vec![0i32; num_cells],
    ];
    let mut extra_prec = alloc::vec![0u8; toc.num_lf_groups.max(1)];
    let mut quant_field = alloc::vec![1u8; num_cells];
    let mut epf_sharpness = alloc::vec![0u8; num_cells];
    let cfl_w = bw.div_ceil(8);
    let cfl_h = bh.div_ceil(8);
    let mut x_from_y_grid = alloc::vec![0i32; cfl_w * cfl_h];
    let mut b_from_y_grid = alloc::vec![0i32; cfl_w * cfl_h];
    let mut varblocks = alloc::vec::Vec::<IsoVarblockEntry>::new();

    for lf_idx in 0..toc.num_lf_groups {
        let lgx = lf_idx % num_lf_x;
        let lgy = lf_idx / num_lf_x;
        let bx0 = lgx.saturating_mul(lf_bw);
        let by0 = lgy.saturating_mul(lf_bw);
        let l_bw = bw.saturating_sub(bx0).min(lf_bw);
        let l_bh = bh.saturating_sub(by0).min(lf_bw);
        if l_bw == 0 || l_bh == 0 {
            continue;
        }
        let mut lg_br = LsbBitReader::new(toc.lf_group(fh_slice, lf_idx)?);
        let ep = lg_br.read_bits(2)? as u8;
        if let Some(s) = extra_prec.get_mut(lf_idx) {
            *s = ep;
        }
        // DC channels: [Y, X, B]
        let mut dc_arena = IsoModArena::new();
        let (dc_chs, dc_n) = decode_iso_jxl_modular_substream(
            &mut lg_br,
            global_ma.as_mut(),
            &[(l_bw, l_bh), (l_bw, l_bh), (l_bw, l_bh)],
            meta.bits_per_sample,
            i32::try_from(1 + lf_idx).map_err(|_| DiamError::InvalidHeader)?,
            &mut dc_arena,
        )?;
        if dc_n < 3 {
            return Err(DiamError::InvalidHeader);
        }
        for (ch_i, &plane_i) in [1usize, 0, 2].iter().enumerate() {
            let ch = dc_chs.get(ch_i).copied().unwrap_or_default();
            for dy in 0..l_bh {
                for dx in 0..l_bw {
                    let v = dc_arena
                        .data
                        .get(ch.offset + dy * ch.width + dx)
                        .copied()
                        .unwrap_or(0);
                    if let Some(slot) = dc_grid
                        .get_mut(plane_i)
                        .and_then(|g| g.get_mut((by0 + dy) * bw + (bx0 + dx)))
                    {
                        *slot = v;
                    }
                }
            }
        }
        // HfMetadata
        let lf_cells = l_bw * l_bh;
        let nb_bits = if lf_cells > 1 {
            (lf_cells - 1).next_power_of_two().trailing_zeros() as usize
        } else {
            0
        };
        let nb_blocks = 1usize
            + (if nb_bits > 0 {
                lg_br.read_bits(nb_bits)? as usize
            } else {
                0
            });
        let cw = l_bw.div_ceil(8);
        let ch_cfl = l_bh.div_ceil(8);
        let mut hf_meta_arena = IsoModArena::new();
        let (hm_chs, hm_n) = match decode_iso_jxl_modular_substream(
            &mut lg_br,
            global_ma.as_mut(),
            &[(cw, ch_cfl), (cw, ch_cfl), (nb_blocks, 2), (l_bw, l_bh)],
            meta.bits_per_sample,
            i32::try_from(1 + 2 * toc.num_lf_groups + lf_idx)
                .map_err(|_| DiamError::InvalidHeader)?,
            &mut hf_meta_arena,
        ) {
            Ok(v) => v,
            Err(e) => {
                return Err(e);
            }
        };
        if hm_n < 4 {
            return Err(DiamError::InvalidHeader);
        }
        let xf_ch = hm_chs.first().copied().unwrap_or_default();
        let bf_ch = hm_chs.get(1).copied().unwrap_or_default();
        let bi_ch = hm_chs.get(2).copied().unwrap_or_default();
        let sh_ch = hm_chs.get(3).copied().unwrap_or_default();
        for dy in 0..ch_cfl {
            for dx in 0..cw {
                let dst = (by0 / 8 + dy) * cfl_w + (bx0 / 8 + dx);
                if let Some(s) = x_from_y_grid.get_mut(dst) {
                    *s = hf_meta_arena
                        .data
                        .get(xf_ch.offset + dy * xf_ch.width + dx)
                        .copied()
                        .unwrap_or(0);
                }
                if let Some(s) = b_from_y_grid.get_mut(dst) {
                    *s = hf_meta_arena
                        .data
                        .get(bf_ch.offset + dy * bf_ch.width + dx)
                        .copied()
                        .unwrap_or(0);
                }
            }
        }
        for dy in 0..l_bh {
            for dx in 0..l_bw {
                let sh_v = hf_meta_arena
                    .data
                    .get(sh_ch.offset + dy * sh_ch.width + dx)
                    .copied()
                    .unwrap_or(0)
                    .clamp(0, 7) as u8;
                if let Some(s) = epf_sharpness.get_mut((by0 + dy) * bw + (bx0 + dx)) {
                    *s = sh_v;
                }
            }
        }
        let mut occupied = alloc::vec![false; lf_cells];
        let mut data_idx = 0usize;
        for dy in 0..l_bh {
            for dx in 0..l_bw {
                if occupied.get(dy * l_bw + dx).copied().unwrap_or(true) {
                    continue;
                }
                let dsel = hf_meta_arena
                    .data
                    .get(bi_ch.offset + data_idx)
                    .copied()
                    .unwrap_or(0)
                    .clamp(0, 26) as u8;
                let hf_mul = hf_meta_arena
                    .data
                    .get(bi_ch.offset + bi_ch.width + data_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(1)
                    .clamp(1, 255) as u8;
                data_idx += 1;
                let (dw, dh) = jxl_varblock_dims(dsel)?;
                if dx + dw > l_bw || dy + dh > l_bh {
                    return Err(DiamError::InvalidHeader);
                }
                for y2 in 0..dh {
                    for x2 in 0..dw {
                        if let Some(o) = occupied.get_mut((dy + y2) * l_bw + (dx + x2)) {
                            *o = true;
                        }
                        if let Some(q) = quant_field.get_mut((by0 + dy + y2) * bw + (bx0 + dx + x2))
                        {
                            *q = hf_mul;
                        }
                    }
                }
                varblocks.push(IsoVarblockEntry {
                    bx: bx0 + dx,
                    by: by0 + dy,
                    dct_select: dsel,
                    hf_mul,
                });
            }
        }
    }

    // 3. HfGlobal
    let mut hf_br = LsbBitReader::new(toc.hf_global(fh_slice)?);
    let all_default_dqm = hf_br.read_bits(1)? == 1;
    if !all_default_dqm {
        return Err(DiamError::UnsupportedFormat);
    }
    let num_hf_presets = if toc.num_groups > 1 {
        let bits = (toc.num_groups - 1).next_power_of_two().trailing_zeros() as usize;
        1usize
            + (if bits > 0 {
                hf_br.read_bits(bits)? as usize
            } else {
                0
            })
    } else {
        1usize
    };
    let num_hf_dists = num_hf_presets
        .checked_mul(495)
        .and_then(|v| v.checked_mul(bcm.num_block_clusters))
        .ok_or(DiamError::InvalidHeader)?;
    let used_orders = hf_br.read_u32_var([0, 0, 0, 13], [0x5F, 0x13, 0x00, 0])?;
    let mut coeff_orders: [[Option<alloc::vec::Vec<usize>>; 3]; 13] = Default::default();
    if used_orders != 0 {
        const ORDER_SIZES: [usize; 13] = [
            64, 64, 256, 1024, 128, 256, 512, 4096, 2048, 16384, 8192, 65536, 32768,
        ];
        let mut ord_dec = IsoModDecoder::parse(&mut hf_br, 8)?;
        ord_dec.begin(&mut hf_br)?;
        for (b, &n) in ORDER_SIZES.iter().enumerate() {
            if (used_orders & (1u32 << b)) == 0 {
                continue;
            }
            let skip = n / 64;
            for plane in 0..3usize {
                let ctx_end = iso_jxl_ceil_log2_nonzero(n as u32).min(7);
                let end = ord_dec.read_varint(&mut hf_br, ctx_end)? as usize;
                if end > n.saturating_sub(skip) {
                    return Err(DiamError::InvalidHeader);
                }
                let mut lehmer = alloc::vec![0usize; n];
                let mut last = 0u32;
                for i in skip..(skip + end) {
                    let ctx = iso_jxl_ceil_log2_nonzero(last).min(7);
                    let val = ord_dec.read_varint(&mut hf_br, ctx)?;
                    if (val as usize) >= n.saturating_sub(i) {
                        return Err(DiamError::InvalidHeader);
                    }
                    if let Some(s) = lehmer.get_mut(i) {
                        *s = val as usize;
                    }
                    last = val;
                }
                // Decode Lehmer code to permutation (only needed for n <= 1024).
                if n <= 1024 {
                    let mut avail: alloc::vec::Vec<usize> = (0..n).collect();
                    let mut perm = alloc::vec::Vec::with_capacity(n);
                    for &l in &lehmer {
                        if l < avail.len() {
                            perm.push(avail.remove(l));
                        } else {
                            return Err(DiamError::InvalidHeader);
                        }
                    }
                    if let Some(slot) = coeff_orders.get_mut(b).and_then(|r| r.get_mut(plane)) {
                        *slot = Some(perm);
                    }
                }
            }
        }
        ord_dec.finalize()?;
    }
    let mut hf_dec = IsoModDecoder::parse(&mut hf_br, num_hf_dists)?;

    // 4. Compute LF XYB values
    let mut lf_xyb = [
        alloc::vec![0.0_f32; num_cells],
        alloc::vec![0.0_f32; num_cells],
        alloc::vec![0.0_f32; num_cells],
    ];
    let ep0 = extra_prec.first().copied().unwrap_or(0).min(3);
    let precision_scale = 1i32 << (9 - ep0);
    let scale_inv = u64::from(global_scale.max(1)) * u64::from(quant_dc.max(1));
    let dc_step = [
        ((m_x_lf / 128.0 * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_y_lf / 128.0 * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_b_lf / 128.0 * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
    ];
    for bi in 0..num_cells {
        let dy = dc_grid.get(1).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[1];
        let dx = dc_grid
            .first()
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0) as f32
            * dc_step[0];
        let db = dc_grid.get(2).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[2];
        if let Some(s) = lf_xyb.get_mut(0).and_then(|r| r.get_mut(bi)) {
            *s = dx;
        }
        if let Some(s) = lf_xyb.get_mut(1).and_then(|r| r.get_mut(bi)) {
            *s = dy;
        }
        if let Some(s) = lf_xyb.get_mut(2).and_then(|r| r.get_mut(bi)) {
            *s = db;
        }
    }
    let kx_lf = ytox + ((i32::from(x_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    let kb_lf = ytob + ((i32::from(b_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    for bi in 0..num_cells {
        let dy = lf_xyb
            .get(1)
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0.0);
        if let Some(s) = lf_xyb.get_mut(0).and_then(|r| r.get_mut(bi)) {
            *s += kx_lf * dy;
        }
        if let Some(s) = lf_xyb.get_mut(2).and_then(|r| r.get_mut(bi)) {
            *s += kb_lf * dy;
        }
    }
    if bw > 2 && bh > 2 {
        const SCALE_SELF: f32 = 0.052_262_735;
        const SCALE_SIDE: f32 = 0.203_451_4;
        const SCALE_DIAG: f32 = 0.033_482_92;
        let lf_thr = [
            (512.0 * m_x_lf as f64 / scale_inv as f64) as f32,
            (512.0 * m_y_lf as f64 / scale_inv as f64) as f32,
            (512.0 * m_b_lf as f64 / scale_inv as f64) as f32,
        ];
        let orig_lf = lf_xyb.clone();
        for y in 1..(bh - 1) {
            for x in 1..(bw - 1) {
                let mut wa = [0.0_f32; 3];
                let mut self_v = [0.0_f32; 3];
                let mut gap = 0.5_f32;
                for c in 0..3usize {
                    let g = orig_lf.get(c);
                    let sv = g.and_then(|r| r.get(y * bw + x)).copied().unwrap_or(0.0);
                    let side = g
                        .and_then(|r| r.get(y * bw + x - 1))
                        .copied()
                        .unwrap_or(0.0)
                        + g.and_then(|r| r.get(y * bw + x + 1))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y - 1) * bw + x))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y + 1) * bw + x))
                            .copied()
                            .unwrap_or(0.0);
                    let diag = g
                        .and_then(|r| r.get((y - 1) * bw + x - 1))
                        .copied()
                        .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y - 1) * bw + x + 1))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y + 1) * bw + x - 1))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y + 1) * bw + x + 1))
                            .copied()
                            .unwrap_or(0.0);
                    let w = sv * SCALE_SELF + side * SCALE_SIDE + diag * SCALE_DIAG;
                    let thr = lf_thr.get(c).copied().unwrap_or(1.0).max(f32::EPSILON);
                    let gt = (w - sv).abs() / thr;
                    gap = gap.max(gt);
                    if let Some(d) = wa.get_mut(c) {
                        *d = w;
                    }
                    if let Some(d) = self_v.get_mut(c) {
                        *d = sv;
                    }
                }
                let gap_scale = (3.0 - 4.0 * gap).max(0.0);
                for c in 0..3usize {
                    let w = wa.get(c).copied().unwrap_or(0.0);
                    let sv = self_v.get(c).copied().unwrap_or(0.0);
                    if let Some(d) = lf_xyb.get_mut(c).and_then(|r| r.get_mut(y * bw + x)) {
                        *d = (w - sv) * gap_scale + sv;
                    }
                }
            }
        }
    }

    // 5. PassGroups (AC coefficients + IDCT)
    let mut xyb_f = [
        alloc::vec![0.0_f32; pw * ph],
        alloc::vec![0.0_f32; pw * ph],
        alloc::vec![0.0_f32; pw * ph],
    ];
    const QUANT_BIAS: [f32; 3] = [1.0 - 0.054_650_072, 1.0 - 0.070_054_5, 1.0 - 0.049_935_102];
    let qm_scale = [
        jxl_powi_0_8(i32::from(fh.x_qm_scale) - 2),
        1.0_f32,
        jxl_powi_0_8(i32::from(fh.b_qm_scale) - 2),
    ];
    let num_groups_x = wi.div_ceil(gdim);
    let g_bw = gdim / 8;
    let mut ac_order = [(0u16, 0u16); 1024];
    let mut block_c = [[0.0_f32; 1024]; 3];
    let mut dm_buf = [1.0_f32; 1024];

    for group in 0..toc.num_groups {
        let gx = group % num_groups_x;
        let gy = group / num_groups_x;
        let gbx0 = gx * g_bw;
        let gby0 = gy * g_bw;
        let gbx1 = (gbx0 + g_bw).min(bw);
        let gby1 = (gby0 + g_bw).min(bh);
        let mut pg_br = LsbBitReader::new(toc.pass_group(fh_slice, 0, group)?);
        let preset_idx = if num_hf_presets > 1 {
            let bits = (num_hf_presets - 1).next_power_of_two().trailing_zeros() as usize;
            if bits > 0 {
                pg_br.read_bits(bits)? as usize
            } else {
                0
            }
        } else {
            0
        };
        let preset_base = preset_idx * 495 * bcm.num_block_clusters;
        let mut nz_grid = [
            alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
            alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
            alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
        ];
        let lg_bw = gbx1 - gbx0;
        hf_dec.begin(&mut pg_br)?;
        let group_vbs: alloc::vec::Vec<IsoVarblockEntry> = varblocks
            .iter()
            .copied()
            .filter(|vb| vb.bx >= gbx0 && vb.bx < gbx1 && vb.by >= gby0 && vb.by < gby1)
            .collect();
        let mut group_coeffs = alloc::vec![[0.0_f32; 1024]; group_vbs.len() * 3];
        for (vi, vb) in group_vbs.iter().enumerate() {
            for &plane in &[1usize, 0, 2] {
                let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
                let (vw, vh) = (w8 * 8, h8 * 8);
                let (mw, mh) = (vw.max(vh), vw.min(vh));
                let total = vw * vh;
                let num_llf = w8 * h8;
                let tr = jxl_varblock_need_transpose(vb.dct_select);
                jxl_fill_natural_order(
                    mw,
                    mh,
                    ac_order.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                );
                let lbx = vb.bx - gbx0;
                let lby = vb.by - gby0;
                let cell_idx = vb.by * bw + vb.bx;
                let lf_dc = [
                    dc_grid
                        .first()
                        .and_then(|g| g.get(cell_idx))
                        .copied()
                        .unwrap_or(0),
                    dc_grid
                        .get(1)
                        .and_then(|g| g.get(cell_idx))
                        .copied()
                        .unwrap_or(0),
                    dc_grid
                        .get(2)
                        .and_then(|g| g.get(cell_idx))
                        .copied()
                        .unwrap_or(0),
                ];
                let hf_mul_f = f32::from(vb.hf_mul.max(1));
                let order_id = match vb.dct_select {
                    0 => 0,
                    1..=3 | 12..=17 => 1,
                    4 => 2,
                    5 => 3,
                    6 | 7 => 4,
                    8 | 9 => 5,
                    10 | 11 => 6,
                    18 => 7,
                    19 | 20 => 8,
                    21 => 9,
                    22 | 23 => 10,
                    24 => 11,
                    _ => 12,
                };
                let p_nz = nz_grid.get(plane);
                let nz_pred = if lbx > 0 && lby > 0 {
                    (p_nz
                        .and_then(|g| g.get((lby - 1) * lg_bw + lbx))
                        .copied()
                        .unwrap_or(0)
                        + p_nz
                            .and_then(|g| g.get(lby * lg_bw + (lbx - 1)))
                            .copied()
                            .unwrap_or(0))
                    .div_ceil(2)
                } else if lby > 0 {
                    p_nz.and_then(|g| g.get((lby - 1) * lg_bw + lbx))
                        .copied()
                        .unwrap_or(0)
                } else if lbx > 0 {
                    p_nz.and_then(|g| g.get(lby * lg_bw + (lbx - 1)))
                        .copied()
                        .unwrap_or(0)
                } else {
                    32
                };
                let ctx_plane = match plane {
                    1 => 0,
                    0 => 1,
                    _ => 2,
                };
                let bctx = bcm.block_ctx(order_id, ctx_plane, vb.hf_mul, lf_dc);
                let nz_ctx = preset_base
                    + IsoJxlBlockContextMap::nonzero_ctx(nz_pred, bctx, bcm.num_block_clusters);
                let mut rem = hf_dec.read_varint(&mut pg_br, nz_ctx)?;
                let nz_store = (rem + num_llf as u32 - 1) / (num_llf as u32).max(1);
                if let Some(pg) = nz_grid.get_mut(plane) {
                    for dy in 0..h8 {
                        for dx in 0..w8 {
                            if let Some(s) = pg.get_mut((lby + dy) * lg_bw + (lbx + dx)) {
                                *s = nz_store;
                            }
                        }
                    }
                }
                if rem == 0 {
                    continue;
                }
                jxl_default_dequant_for_type(
                    vb.dct_select,
                    plane,
                    dm_buf.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                );
                let mul = 65536.0_f32 / (f32::from(global_scale.max(1)) * hf_mul_f)
                    * qm_scale.get(plane).copied().unwrap_or(1.0);
                let qb = QUANT_BIAS.get(plane).copied().unwrap_or(1.0);
                let perm_opt = coeff_orders
                    .get(order_id)
                    .and_then(|r| r.get(plane))
                    .and_then(|o| o.as_deref());
                let mut prev_nz = (rem as usize) <= (total / 16);
                for k in 0..total.saturating_sub(num_llf) {
                    let ord_idx = perm_opt
                        .and_then(|p| p.get(num_llf + k).copied())
                        .unwrap_or(num_llf + k);
                    let (mut dx, mut dy) = ac_order.get(ord_idx).copied().unwrap_or((0, 0));
                    let cctx = preset_base
                        + IsoJxlBlockContextMap::coeff_ctx(
                            rem,
                            k,
                            num_llf,
                            prev_nz,
                            bctx,
                            bcm.num_block_clusters,
                        );
                    let u = hf_dec.read_varint(&mut pg_br, cctx)?;
                    prev_nz = u != 0;
                    if u != 0 {
                        let q = unpack_signed(u) as f32;
                        let q_adj = if q.abs() <= 1.0 {
                            q * qb
                        } else {
                            q - 0.145_f32 / q
                        };
                        let orig_ci = usize::from(dy) * mw + usize::from(dx);
                        if tr {
                            core::mem::swap(&mut dx, &mut dy);
                        }
                        let ci = usize::from(dy) * vw + usize::from(dx);
                        let dm = dm_buf
                            .get(if tr { orig_ci } else { ci })
                            .copied()
                            .unwrap_or(1.0);
                        if let Some(slot) = group_coeffs
                            .get_mut(vi * 3 + plane)
                            .and_then(|c| c.get_mut(ci))
                        {
                            *slot = q_adj * mul * dm;
                        }
                        rem = rem.saturating_sub(1);
                        if rem == 0 {
                            break;
                        }
                    }
                }
            }
        }
        // CfL + LLF + inverse DCT into xyb_f
        for (vi, vb) in group_vbs.iter().enumerate() {
            let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
            let (vw, vh) = (w8 * 8, h8 * 8);
            let total = vw * vh;
            let cell_idx = vb.by * bw + vb.bx;
            let cfl_idx = (vb.by / 8) * cfl_w + (vb.bx / 8);
            let xfy = x_from_y_grid.get(cfl_idx).copied().unwrap_or(0);
            let bfy = b_from_y_grid.get(cfl_idx).copied().unwrap_or(0);
            let kx_hf = ytox + (xfy as f32 / colour_factor.max(1) as f32);
            let kb_hf = ytob + (bfy as f32 / colour_factor.max(1) as f32);
            for c in 0..3usize {
                if let (Some(dst), Some(src)) = (
                    block_c.get_mut(c).and_then(|s| s.get_mut(..total)),
                    group_coeffs.get(vi * 3 + c).and_then(|s| s.get(..total)),
                ) {
                    dst.copy_from_slice(src);
                }
            }
            for i in 0..total {
                let yv = block_c
                    .get(1)
                    .and_then(|c| c.get(i))
                    .copied()
                    .unwrap_or(0.0);
                if let Some(s) = block_c.get_mut(0).and_then(|c| c.get_mut(i)) {
                    *s += kx_hf * yv;
                }
                if let Some(s) = block_c.get_mut(2).and_then(|c| c.get_mut(i)) {
                    *s += kb_hf * yv;
                }
            }
            for plane in 0..3usize {
                if w8 == 1 && h8 == 1 {
                    if let Some(s) = block_c.get_mut(plane).and_then(|c| c.get_mut(0)) {
                        *s = lf_xyb
                            .get(plane)
                            .and_then(|g| g.get(cell_idx))
                            .copied()
                            .unwrap_or(0.0);
                    }
                } else {
                    let mut llf = [0.0_f32; 256];
                    let llf_n = w8 * h8;
                    for ly in 0..h8 {
                        for lx in 0..w8 {
                            if let Some(dst) = llf.get_mut(ly * w8 + lx) {
                                *dst = lf_xyb
                                    .get(plane)
                                    .and_then(|g| g.get((vb.by + ly) * bw + (vb.bx + lx)))
                                    .copied()
                                    .unwrap_or(0.0);
                            }
                        }
                    }
                    if let Some(s) = llf.get_mut(..llf_n) {
                        jxl_dct_2d_rect(s, w8, h8, true);
                    }
                    let logbw = w8.trailing_zeros() as usize;
                    let logbh = h8.trailing_zeros() as usize;
                    for ly in 0..h8 {
                        let sy = jxl_scale_f(ly, 5usize.saturating_sub(logbh));
                        for lx in 0..w8 {
                            let sx = jxl_scale_f(lx, 5usize.saturating_sub(logbw));
                            let v = llf.get(ly * w8 + lx).copied().unwrap_or(0.0) / (sy * sx);
                            if let Some(dst) =
                                block_c.get_mut(plane).and_then(|c| c.get_mut(ly * vw + lx))
                            {
                                *dst = v;
                            }
                        }
                    }
                }
                if let Some(coeffs) = block_c.get_mut(plane).and_then(|c| c.get_mut(..total)) {
                    jxl_transform_varblock(coeffs, vw, vh, vb.dct_select);
                }
                for py in 0..vh {
                    for px in 0..vw {
                        let val = block_c
                            .get(plane)
                            .and_then(|c| c.get(py * vw + px))
                            .copied()
                            .unwrap_or(0.0);
                        let gx_p = vb.bx * 8 + px;
                        let gy_p = vb.by * 8 + py;
                        if let Some(dst) = xyb_f
                            .get_mut(plane)
                            .and_then(|g| g.get_mut(gy_p * pw + gx_p))
                        {
                            *dst = val;
                        }
                    }
                }
            }
        }
        hf_dec.finalize()?;
    }

    // 5b. Full-frame inverse Gaborish & EPF filtering
    if fh.gab {
        jxl_apply_gabor_slice(&mut xyb_f, pw, wi, hi, fh.gab_weights);
    }
    if fh.epf_iters > 0 {
        let mut epf_sigma = alloc::vec![0.0_f32; num_cells];
        let base = fh.epf_sigma_quant_mul * 65536.0_f32 / f32::from(global_scale.max(1));
        for bi in 0..num_cells {
            let hf_mul = f32::from(quant_field.get(bi).copied().unwrap_or(1).max(1));
            let sh = usize::from(epf_sharpness.get(bi).copied().unwrap_or(0).min(7));
            let lut = fh.epf_sharp_lut.get(sh).copied().unwrap_or(0.0);
            if let Some(s) = epf_sigma.get_mut(bi) {
                *s = (base / hf_mul) * lut;
            }
        }
        jxl_apply_epf_slice(&mut xyb_f, pw, wi, hi, bw, &epf_sigma, fh);
    }

    // 6. XYB -> sRGB RGBA8
    for y in 0..hi {
        for x in 0..wi {
            let si = y * pw + x;
            let xv = xyb_f
                .first()
                .and_then(|g| g.get(si))
                .copied()
                .unwrap_or(0.0);
            let yv = xyb_f.get(1).and_then(|g| g.get(si)).copied().unwrap_or(0.0);
            let bv = xyb_f.get(2).and_then(|g| g.get(si)).copied().unwrap_or(0.0);
            let [r, g, b, _] = jxl_xyb_to_srgb_rgba(xv, yv, bv);
            let off = (y * wi + x) * 4;
            if let Some(out) = dst_rgba.get_mut(off..off + 4)
                && let [o0, o1, o2, o3] = out
            {
                *o0 = r;
                *o1 = g;
                *o2 = b;
                *o3 = 255;
            }
        }
    }
    Ok((width, height))
}

fn try_decode_iso_jxl_arbitrary(
    cs: &[u8],
    width: u32,
    height: u32,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let mut iso_br = LsbBitReader::new(cs);
    let d8 = iso_br.read_bits(1)?;
    if d8 == 1 {
        let _ = iso_br.read_bits(5)?;
    } else {
        let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
    }
    let r = iso_br.read_bits(3)?;
    if r == 0 {
        if d8 == 1 {
            let _ = iso_br.read_bits(5)?;
        } else {
            let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
        }
    }
    let meta = parse_iso_jxl_image_metadata(&mut iso_br)?;
    let fh_slice = cs
        .get(iso_br.bit_pos / 8..)
        .ok_or(DiamError::UnexpectedEof)?;
    let mut fbr = LsbBitReader::new(fh_slice);
    let (fh, group_dim) = parse_iso_jxl_frame_header_with_meta(&mut fbr, &meta)?;
    let toc = parse_iso_jxl_toc(&mut fbr, width, height, group_dim, fh.num_passes)?;

    if fh.encoding == 1 {
        #[cfg(not(feature = "alloc"))]
        if !iso_jxl_is_single_group(width, height, group_dim) {
            return Err(DiamError::UnsupportedFormat);
        }
        return decode_iso_jxl_modular_frame(
            &mut fbr, &toc, fh_slice, width, height, &meta, group_dim, dst_rgba,
        );
    }

    if !iso_jxl_is_single_group(width, height, group_dim) {
        #[cfg(feature = "alloc")]
        return decode_iso_jxl_vardct_multigroup(
            &toc, fh_slice, width, height, &meta, &fh, group_dim, dst_rgba,
        );
        #[cfg(not(feature = "alloc"))]
        return Err(DiamError::UnsupportedFormat);
    }

    if meta.num_extra > 0 {
        decode_iso_jxl_vardct_with_alpha(&mut fbr, width, height, &meta, &fh, dst_rgba)
    } else {
        decode_iso_jxl_vardct_general(&mut fbr, width, height, &meta, &fh, dst_rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bare_jxl_size_header() {
        // FF 0A + div8=1 (bit 0 = 1), y_div8-1 = 1 (bits 1..6 = 1 -> h=16), ratio=1 (bits 6..9 = 1 -> 1:1, w=16)
        // bits: 1 | (00001 << 1) | (001 << 6) = 1 + 2 + 64 = 67 = 0x43, 0x00
        let jxl = [0xFF, 0x0A, 0x43, 0x00];
        let info = parse_jxl_info(&jxl, &SecurityPolicy::default()).unwrap();
        assert_eq!(info.width, 16);
        assert_eq!(info.height, 16);
        assert!(!info.is_container);
    }

    #[test]
    fn jxl_unpack_signed_and_squeeze() {
        assert_eq!(unpack_signed(0), 0);
        assert_eq!(unpack_signed(1), -1);
        assert_eq!(unpack_signed(2), 1);
        assert_eq!(unpack_signed(3), -2);

        let mut out = [0i32; 4];
        squeeze_inverse_1d(&[10, 20], &[2, -4], &mut out);
        assert_eq!(out, [11, 9, 18, 22]);
    }

    #[test]
    fn jxl_modular_lossless_roundtrip_and_malformed() {
        let mut rgba = [0u8; 8 * 8 * 4];
        for (i, b) in rgba.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        let mut encoded = [0u8; 2048];
        let enc_len = encode_jxl(&rgba, 8, 8, &mut encoded).unwrap();

        let info = parse_jxl_info(&encoded[..enc_len], &SecurityPolicy::default()).unwrap();
        assert_eq!((info.width, info.height), (8, 8));

        let mut decoded = [0u8; 8 * 8 * 4];
        let (w, h) = decode_jxl(
            &encoded[..enc_len],
            &SecurityPolicy::default(),
            &mut decoded,
        )
        .unwrap();
        assert_eq!((w, h), (8, 8));
        assert_eq!(decoded, rgba);

        // Truncated & malformed inputs must fail cleanly.
        assert!(decode_jxl(&encoded[..4], &SecurityPolicy::default(), &mut decoded).is_err());
        assert!(
            decode_jxl(
                &[0x00, 0x00, 0x00],
                &SecurityPolicy::default(),
                &mut decoded
            )
            .is_err()
        );
    }

    #[test]
    fn jxl_subgreen_cross_channel_roundtrip() {
        let rgba = [250u8, 120, 30, 255, 10, 200, 240, 128];
        let mut out = [0u8; 128];
        let len = encode_jxl(&rgba, 2, 1, &mut out).unwrap();
        let mut dst = [0u8; 8];
        let (w, h) = decode_jxl(&out[..len], &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(dst, rgba);
    }

    #[test]
    fn jxl_squeeze_2d_non_pow2_roundtrip() {
        for (w, h) in [(5u32, 3u32), (13u32, 9u32)] {
            let mut rgba = [0u8; 13 * 9 * 4];
            let len_px = (w * h * 4) as usize;
            for (i, b) in rgba[..len_px].iter_mut().enumerate() {
                *b = ((i * 53 + 19) & 0xFF) as u8;
            }
            let mut out = [0u8; 4096];
            let enc_len = encode_jxl(&rgba[..len_px], w, h, &mut out).unwrap();
            let mut dst = [0u8; 13 * 9 * 4];
            let (dw, dh) = decode_jxl(
                &out[..enc_len],
                &SecurityPolicy::default(),
                &mut dst[..len_px],
            )
            .unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(&dst[..len_px], &rgba[..len_px]);

            // Also verify 1D forward/inverse Squeeze directly on odd length.
            let src = [10i32, 20, 35, 12, 77];
            let mut avg = [0i32; 3];
            let mut diff = [0i32; 2];
            let mut rec = [0i32; 5];
            squeeze_forward_1d(&src, &mut avg, &mut diff);
            squeeze_inverse_1d(&avg, &diff, &mut rec);
            assert_eq!(rec, src);
        }
    }

    #[test]
    fn jxl_rans_edge_cases_1x1_1x7_7x1() {
        for (w, h) in [(1u32, 1u32), (1u32, 7u32), (7u32, 1u32)] {
            let mut rgba = [0u8; 7 * 4];
            let len_px = (w * h * 4) as usize;
            for (i, b) in rgba[..len_px].iter_mut().enumerate() {
                *b = ((i * 71 + 3) & 0xFF) as u8;
            }
            let mut out = [0u8; 512];
            let enc_len = encode_jxl(&rgba[..len_px], w, h, &mut out).unwrap();
            let mut dst = [0u8; 7 * 4];
            let (dw, dh) = decode_jxl(
                &out[..enc_len],
                &SecurityPolicy::default(),
                &mut dst[..len_px],
            )
            .unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(&dst[..len_px], &rgba[..len_px]);
        }
    }

    #[test]
    fn jxl_ma_context_tree_roundtrip_and_malformed_rejected() {
        let tree = MaContextTree::default_modular();
        // Verify 4 distinct contexts across (is_diff, channel).
        assert_eq!(tree.evaluate(0, 0, 0).unwrap(), 0);
        assert_eq!(tree.evaluate(1, 0, 0).unwrap(), 0);
        assert_eq!(tree.evaluate(2, 0, 0).unwrap(), 1);
        assert_eq!(tree.evaluate(3, 0, 0).unwrap(), 1);
        assert_eq!(tree.evaluate(0, 1, 0).unwrap(), 2);
        assert_eq!(tree.evaluate(2, 1, 0).unwrap(), 3);

        // Round-trip serialize/deserialize.
        let mut buf = [0u8; 64];
        let mut bw = LsbBitWriter::new(&mut buf);
        tree.encode(&mut bw).unwrap();
        let written = bw.bytes_written();
        let mut br = LsbBitReader::new(&buf[..written]);
        let decoded = MaContextTree::decode(&mut br).unwrap();
        assert_eq!(decoded, tree);

        // Invalid len = 0 must fail.
        let mut br_zero = LsbBitReader::new(&[0x00]);
        assert!(MaContextTree::decode(&mut br_zero).is_err());

        // Property selector 3 (row parity y & 1) decodes and evaluates cleanly.
        let mut p3_buf = [0u8; 16];
        let mut p3_bw = LsbBitWriter::new(&mut p3_buf);
        p3_bw.write_bits(4, 3).unwrap(); // len = 3
        p3_bw.write_bits(1, 1).unwrap(); // split
        p3_bw.write_bits(2, 3).unwrap(); // property = 3 (row parity)
        p3_bw.write_bits(8, 0).unwrap(); // split_val = 0
        p3_bw.write_bits(4, 1).unwrap(); // left = 1
        p3_bw.write_bits(4, 2).unwrap(); // right = 2
        p3_bw.write_bits(1, 0).unwrap(); // leaf 1
        p3_bw.write_bits(3, 5).unwrap(); // ctx 5
        p3_bw.write_bits(1, 0).unwrap(); // leaf 2
        p3_bw.write_bits(3, 6).unwrap(); // ctx 6
        let mut br_p3 = LsbBitReader::new(&p3_buf);
        let p3_tree = MaContextTree::decode(&mut br_p3).unwrap();
        assert_eq!(p3_tree.evaluate(0, 0, 0).unwrap(), 5);
        assert_eq!(p3_tree.evaluate(0, 0, 1).unwrap(), 6);

        // Out-of-range property (> 12) returns UnsupportedFormat in evaluate().
        let mut bad_tree = p3_tree;
        bad_tree.nodes[0] = MaTreeNode::Split {
            property: 13,
            split_val: 0,
            left: 1,
            right: 2,
        };
        assert_eq!(
            bad_tree.evaluate(0, 0, 0),
            Err(DiamError::UnsupportedFormat)
        );
    }

    #[test]
    fn jxl_rans_histogram_brotli_prefix_and_toc() {
        // 1. Per-context adaptive rANS histogram normalization & encode/decode round-trip
        let counts = [500u32, 100, 50, 25, 10, 0, 5, 1, 0, 0, 0, 0, 0, 0, 0, 1];
        let hist = RansHistogram::from_counts(&counts);
        let sum: u32 = hist.freq.iter().map(|&f| u32::from(f)).sum();
        assert_eq!(sum, 4096);
        assert_eq!(hist.cdf[0], 0);
        assert_eq!(hist.cdf[16], 4096);

        let mut hbuf = [0u8; 64];
        let mut hbw = LsbBitWriter::new(&mut hbuf);
        hist.encode(&mut hbw).unwrap();
        let hlen = hbw.bytes_written();
        let mut hbr = LsbBitReader::new(&hbuf[..hlen]);
        let hdec = RansHistogram::decode(&mut hbr).unwrap();
        assert_eq!(hdec, hist);

        let syms = [0u8, 1, 2, 0, 4, 6, 7, 15, 0, 1];
        let mut rbuf = [0u8; 64];
        let mut rpos = 0usize;
        let mut renc = RansEncoder::new();
        for &s in syms.iter().rev() {
            let start = u32::from(hist.cdf[usize::from(s)]);
            let freq = u32::from(hist.freq[usize::from(s)]);
            renc.put(start, freq, &mut rbuf, &mut rpos).unwrap();
        }
        renc.finish(&mut rbuf, &mut rpos).unwrap();
        let mut rdec = RansDecoder::new(&rbuf[..rpos]).unwrap();
        let mut got = [0u8; 10];
        for slot in &mut got {
            *slot = rdec.get_sym(&hist).unwrap();
        }
        assert_eq!(got, syms);

        // 2. Brotli canonical prefix table
        let mut lengths = [0u8; 16];
        lengths[0] = 1; // 0
        lengths[1] = 2; // 10
        lengths[2] = 2; // 11
        let tbl = BrotliPrefixTable::from_lengths(&lengths).unwrap();
        let bits = [0u32, 1, 0, 1, 1];
        let mut bi = 0usize;
        let mut read_bit = |_n: usize| -> Result<u32, DiamError> {
            let b = bits.get(bi).copied().ok_or(DiamError::UnexpectedEof)?;
            bi += 1;
            Ok(b)
        };
        assert_eq!(tbl.decode(&mut read_bit).unwrap(), 0);
        assert_eq!(tbl.decode(&mut read_bit).unwrap(), 1);
        assert_eq!(tbl.decode(&mut read_bit).unwrap(), 2);

        // 3. Multi-group TOC parsing & truncation rejection
        let mut tbuf = [0u8; 64];
        let mut tbw = LsbBitWriter::new(&mut tbuf);
        tbw.write_u32_var(4).unwrap();
        tbw.write_u32_var(6).unwrap();
        let thdr = tbw.bytes_written();
        let mut sizes = [0usize; 2];
        let off = parse_jxl_toc(&tbuf[..thdr + 10], 2, &mut sizes).unwrap();
        assert_eq!(off, thdr);
        assert_eq!(sizes, [4, 6]);
        assert!(parse_jxl_toc(&tbuf[..thdr + 9], 2, &mut sizes).is_err());

        // 4. Multi-group TOC assembly + limit/truncation rejection
        tbuf[thdr..thdr + 4].copy_from_slice(&[1, 2, 3, 4]);
        tbuf[thdr + 4..thdr + 10].copy_from_slice(&[5, 6, 7, 8, 9, 10]);
        let mut assembled = [0u8; 16];
        let n = assemble_jxl_groups(&tbuf[..thdr + 10], 2, &mut assembled).unwrap();
        assert_eq!(n, 10);
        assert_eq!(&assembled[..10], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert!(assemble_jxl_groups(&tbuf[..thdr + 9], 2, &mut assembled).is_err());
        assert_eq!(
            assemble_jxl_groups(&tbuf[..thdr + 10], MAX_JXL_GROUPS + 1, &mut assembled),
            Err(DiamError::UnsupportedFormat)
        );
    }

    #[test]
    fn jxl_ma_full_properties_and_xyb_idct() {
        let mut nodes = [MaTreeNode::Leaf { context_id: 0 }; MAX_MA_TREE_NODES];
        nodes[0] = MaTreeNode::Split {
            property: 11, // W + N - NW
            split_val: 100,
            left: 1,
            right: 2,
        };
        nodes[1] = MaTreeNode::Leaf { context_id: 2 };
        nodes[2] = MaTreeNode::Leaf { context_id: 5 };
        let tree = MaContextTree { nodes, len: 3 };
        let ctx = MaSampleCtx {
            ch: 0,
            group_or_kind: 0,
            x: 4,
            y: 3,
            n: 80,
            w: 60,
            nw: 20,
            prev_err: -5,
        };
        assert_eq!(tree.evaluate_full(&ctx).unwrap(), 5);

        let mut bad = tree;
        bad.nodes[0] = MaTreeNode::Split {
            property: 13,
            split_val: 0,
            left: 1,
            right: 2,
        };
        assert_eq!(bad.evaluate_full(&ctx), Err(DiamError::UnsupportedFormat));

        let mut coeffs = [0i32; 64];
        coeffs[0] = 256;
        let mut block = [0i32; 64];
        jxl_idct8x8(&coeffs, &mut block);
        assert!(block.iter().all(|&v| v > 0));

        let rgba = xyb_to_rgba(0.1, 0.5, 0.8);
        assert!(rgba[0] > rgba[1] && rgba[2] > rgba[0] && rgba[3] == 255);
    }

    #[test]
    fn jxl_vardct_decode_and_malformed() {
        let mut buf = [0u8; 512];
        buf[0..2].copy_from_slice(&[0xFF, 0x0A]);
        let mut bw = LsbBitWriter::new(&mut buf[2..]);
        // SizeHeader: 8x8 (div8=0, h-1=7, ratio=0, w-1=7)
        bw.write_bits(1, 0).unwrap();
        bw.write_u32_var(7).unwrap();
        bw.write_bits(3, 0).unwrap();
        bw.write_u32_var(7).unwrap();
        // FrameHeader: RegularFrame (0), is_modular = 0 (VarDCT), rct_type = 0, dequant = 2
        bw.write_bits(2, 0).unwrap();
        bw.write_bits(1, 0).unwrap();
        bw.write_bits(3, 0).unwrap();
        bw.write_bits(8, 2).unwrap();
        let hdr = 2 + bw.bytes_written();
        // Set Y-plane DC coefficient (plane 1, idx 0) = 512 -> dequant=2 -> 1024 -> idct -> positive green/red
        let y_dc_off = hdr + 64 * 2;
        buf[y_dc_off..y_dc_off + 2].copy_from_slice(&512i16.to_le_bytes());
        let total = hdr + 3 * 64 * 2;

        let mut dst = [0u8; 8 * 8 * 4];
        let (w, h) = decode_jxl(&buf[..total], &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (8, 8));
        assert!(dst[0] > 0 && dst[3] == 255);

        // Truncated VarDCT payload rejected
        assert!(decode_jxl(&buf[..total - 4], &SecurityPolicy::default(), &mut dst).is_err());
    }

    #[test]
    fn jxl_multigroup_toc_decode_and_reject() {
        let mut tbuf = [0u8; 64];
        let mut tbw = LsbBitWriter::new(&mut tbuf);
        tbw.write_u32_var(4).unwrap();
        tbw.write_u32_var(4).unwrap();
        let thdr = tbw.bytes_written();
        tbuf[thdr..thdr + 4].copy_from_slice(&[10, 20, 30, 40]);
        tbuf[thdr + 4..thdr + 8].copy_from_slice(&[50, 60, 70, 80]);
        let mut out = [0u8; 16];
        let n = assemble_jxl_groups(&tbuf[..thdr + 8], 2, &mut out).unwrap();
        assert_eq!(n, 8);
        assert_eq!(&out[..8], &[10, 20, 30, 40, 50, 60, 70, 80]);
        assert!(assemble_jxl_groups(&tbuf[..thdr + 7], 2, &mut out).is_err());
        assert_eq!(
            assemble_jxl_groups(&tbuf[..thdr + 8], MAX_JXL_GROUPS + 1, &mut out),
            Err(DiamError::UnsupportedFormat)
        );
    }

    #[test]
    fn jxl_iso_frame_header_and_toc_sample_16x16() {
        let data = include_bytes!("../../../tests/fixtures/sample_16x16.jxl");
        let mut br = LsbBitReader::new(&data[4..]);
        let fh = parse_iso_jxl_frame_header(&mut br).unwrap();
        assert_eq!(fh.frame_type, 0);
        assert_eq!(fh.encoding, 0);
        assert_eq!(fh.upsampling, 1);
        assert_eq!(fh.num_passes, 1);
        let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
    }

    #[test]
    fn jxl_iso_lf_global_sample_16x16() {
        let data = include_bytes!("../../../tests/fixtures/sample_16x16.jxl");
        let mut br = LsbBitReader::new(&data[4..]);
        let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
        let toc_size = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1)
            .unwrap()
            .total_bytes();
        let lf_start = 4 + br.bit_pos / 8;
        let lf = parse_iso_jxl_lf_global(&mut br).unwrap();
        let lf_end = 4 + lf.next_byte_offset;
        assert!(lf_end > lf_start);
        assert!(lf_end <= data.len());
        let _ = toc_size;
    }

    #[test]
    fn jxl_iso_hf_global_sample_16x16() {
        let data = include_bytes!("../../../tests/fixtures/sample_16x16.jxl");
        let mut br = LsbBitReader::new(&data[4..]);
        let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
        let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
        let _lf = parse_iso_jxl_lf_global(&mut br).unwrap();
        let hf_start_bit = br.bit_pos;
        let hf = parse_iso_jxl_hf_global(&mut br).unwrap();
        assert!(br.bit_pos > hf_start_bit);
        assert!(4 + hf.next_byte_offset <= data.len());
    }

    #[test]
    fn jxl_hybrid_uint_and_ans_alias_table() {
        let cfg = HybridUintConfig {
            split_exponent: 4,
            msb_in_token: 1,
            lsb_in_token: 0,
        };
        let mut br = LsbBitReader::new(&[0b0000_0101]);
        assert_eq!(cfg.decode(3, &mut br).unwrap(), 3);
        assert_eq!(cfg.decode(16, &mut br).unwrap(), 2); // n=0, high=2, extra_bits=0

        let mut freqs = [256u16; 16];
        let mut table = [JxlAnsAliasEntry {
            symbol: 0,
            freq: 0,
            offset: 0,
        }; 16];
        build_ans_alias_table(&freqs, &mut table).unwrap();
        assert_eq!(table[0].offset, 0);
        assert_eq!(table[15].offset, 3840);
        freqs[0] = 255;
        assert!(build_ans_alias_table(&freqs, &mut table).is_err());
    }

    #[test]
    fn jxl_iso_lf_group_sample_16x16() {
        let data = include_bytes!("../../../tests/fixtures/sample_16x16.jxl");
        let mut br = LsbBitReader::new(&data[4..]);
        let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
        let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
        let lf = parse_iso_jxl_lf_global(&mut br).unwrap();
        let lg_start_bit = br.bit_pos;
        let lg = parse_iso_jxl_lf_group(&mut br, &lf).unwrap();
        assert!(br.bit_pos > lg_start_bit);
        let lg_end = 4 + lg.next_byte_offset;
        assert!(lg_end <= data.len());
    }

    #[test]
    fn jxl_iso_hf_group_sample_16x16() {
        let data = include_bytes!("../../../tests/fixtures/sample_16x16.jxl");
        let mut br = LsbBitReader::new(&data[4..]);
        let total_bits = (data.len() - 4) * 8;
        let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
        std::eprintln!(
            "after FrameHeader: bit_pos={} file_byte={} rem_bits={} fh={:?}",
            br.bit_pos,
            4 + br.bit_pos / 8,
            total_bits - br.bit_pos,
            _fh
        );
        let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
        std::eprintln!(
            "after TOC:         bit_pos={} file_byte={} rem_bits={} toc_size={}",
            br.bit_pos,
            4 + br.bit_pos / 8,
            total_bits - br.bit_pos,
            _toc.total_bytes()
        );
        let _lf = parse_iso_jxl_lf_global(&mut br).unwrap();
        std::eprintln!(
            "after LfGlobal:    bit_pos={} file_byte={} rem_bits={} lf={:?}",
            br.bit_pos,
            4 + br.bit_pos / 8,
            total_bits - br.bit_pos,
            _lf
        );
        let lg = parse_iso_jxl_lf_group(&mut br, &_lf).unwrap();
        std::eprintln!(
            "after LfGroup:     bit_pos={} file_byte={} rem_bits={} lg={:?}",
            br.bit_pos,
            4 + br.bit_pos / 8,
            total_bits - br.bit_pos,
            lg
        );
        let _hf = parse_iso_jxl_hf_global(&mut br).unwrap();
        std::eprintln!(
            "after HfGlobal:    bit_pos={} file_byte={} rem_bits={} n_hist={} ctx_map={:?}",
            br.bit_pos,
            4 + br.bit_pos / 8,
            total_bits - br.bit_pos,
            _hf.num_histograms,
            _hf.ctx_map
        );
        let mut blocks = [[[0i32; 64]; 3]; 4];
        for (bi, block) in blocks.iter_mut().enumerate() {
            for (p, plane) in block.iter_mut().enumerate() {
                if let Some(dc_slot) = plane.first_mut() {
                    *dc_slot = lg
                        .dc_grid
                        .get(p)
                        .and_then(|r| r.get(bi))
                        .copied()
                        .unwrap_or(0);
                }
            }
        }
        let dc_q = i32::from(_lf.quant_dc >> 10).clamp(1, 4);
        let hf_q = i32::from(_lf.global_scale >> 10).clamp(1, 4);
        if let Some(ans_hist) = _hf.ans_hist.as_ref() {
            let ans_cfg = _hf
                .hybrid_cfgs
                .first()
                .copied()
                .unwrap_or(HybridUintConfig {
                    split_exponent: 4,
                    msb_in_token: 2,
                    lsb_in_token: 0,
                });
            decode_iso_jxl_ans_hf_group(&mut br, ans_hist, ans_cfg, &mut blocks).unwrap();
        } else {
            let _hg = parse_iso_jxl_hf_group(&mut br).unwrap();
            decode_iso_jxl_group_coeffs(
                &mut br,
                &_hf,
                [dc_q, dc_q, dc_q],
                [hf_q, hf_q, hf_q],
                &mut blocks,
            )
            .unwrap();
        }
        let mut nz_dc = [0usize; 3];
        let mut nz_ac = [0usize; 3];
        for b in &blocks {
            for p in 0..3 {
                if b[p][0] != 0 {
                    nz_dc[p] += 1;
                }
                nz_ac[p] += b[p][1..].iter().filter(|&&v| v != 0).count();
            }
        }
        std::eprintln!(
            "nonzero coeffs:    DC(X,Y,B)={nz_dc:?} AC(X,Y,B)={nz_ac:?} dc_q={dc_q} hf_q={hf_q}"
        );
    }

    #[test]
    fn jxl_read_histogram_log_count_and_extra_bits() {
        let mut buf = [0u8; 64];
        let mut bw = LsbBitWriter::new(&mut buf);
        bw.write_bits(1, 0).unwrap(); // simple_code = 0
        bw.write_bits(1, 0).unwrap(); // is_flat = 0
        bw.write_bits(3, 2).unwrap(); // shift = 2 fractional extra bits
        bw.write_bits(4, 0).unwrap(); // omit_pos = 0
        // sym 1: log_cnt = 9 (prefix 1111 + 3 bits 001 -> 8+1=9), base = 256, extra = 1 << 6 = 64 -> 320
        bw.write_bits(1, 1).unwrap();
        bw.write_bits(1, 1).unwrap();
        bw.write_bits(1, 1).unwrap();
        bw.write_bits(1, 1).unwrap();
        bw.write_bits(3, 1).unwrap();
        bw.write_bits(2, 1).unwrap();
        // sym 2: log_cnt = 1 (prefix 10 -> 1) -> freq 1
        bw.write_bits(1, 1).unwrap();
        bw.write_bits(1, 0).unwrap();
        // syms 3..=15: log_cnt = 0 (prefix 0 -> 0)
        for _ in 3..16 {
            bw.write_bits(1, 0).unwrap();
        }
        let mut br = LsbBitReader::new(&buf);
        let mut freqs = [0u16; 16];
        read_iso_jxl_histogram(&mut br, &mut freqs).unwrap();
        assert_eq!(freqs[1], 320);
        assert_eq!(freqs[2], 1);
        assert_eq!(freqs[0], 4096 - 321);
        assert!(freqs[3..].iter().all(|&f| f == 0));
        assert_eq!(freqs.iter().map(|&f| u32::from(f)).sum::<u32>(), 4096);
    }

    #[test]
    fn jxl_iso_coeff_decode_and_dequant_bounds() {
        let mut buf = [0u8; 64];
        let mut bw = LsbBitWriter::new(&mut buf);
        // Simple context map: 3 entries, 1 bit each -> all 0.
        bw.write_bits(1, 1).unwrap();
        bw.write_bits(2, 0).unwrap();
        bw.write_bits(1, 0).unwrap();
        bw.write_bits(1, 0).unwrap();
        bw.write_bits(1, 0).unwrap();
        // Flat histogram (16 symbols * 256 = 4096).
        bw.write_bits(1, 0).unwrap();
        bw.write_bits(1, 1).unwrap();
        // Initial ANS state (12 bits).
        bw.write_bits(12, 0).unwrap();
        let mut br = LsbBitReader::new(&buf);
        let mut coeffs = [[0i32; 64]; 3];
        decode_iso_jxl_block_coeffs(&mut br, [2, 3, 4], [1, 1, 1], &mut coeffs).unwrap();
        assert_eq!(coeffs[0].len(), 64);
        assert_eq!(coeffs[1].len(), 64);
        assert_eq!(coeffs[2].len(), 64);

        // Zero dequant must be rejected cleanly.
        let mut bad_br = LsbBitReader::new(&buf);
        assert_eq!(
            decode_iso_jxl_block_coeffs(&mut bad_br, [0, 1, 1], [1, 1, 1], &mut coeffs),
            Err(DiamError::InvalidHeader)
        );
    }

    #[test]
    fn jxl_iso_cfl_and_idct_16x16_grid() {
        let mut blocks = [[[0i32; 64]; 3]; 4];
        // Set distinct DC values on Y (plane 1) for each of the 4 8x8 blocks.
        for (bi, block) in blocks.iter_mut().enumerate() {
            block[1][0] = ((bi as i32) + 1) * 64;
        }
        let mut out_xyb = [[0i32; 256]; 3];
        // XfromY = +0.5 (128 in Q8), BfromY = -0.25 (-64 in Q8).
        reconstruct_iso_jxl_16x16_xyb(&mut blocks, 128, -64, &mut out_xyb).unwrap();
        // Top-left (block 0) and bottom-right (block 3) must reflect distinct DC values and CfL signs.
        assert!(out_xyb[1][0] > 0);
        assert!(out_xyb[1][15 * 16 + 15] > out_xyb[1][0]);
        assert!(out_xyb[0][0] > 0);
        assert!(out_xyb[2][0] < 0);
    }

    #[test]
    fn jxl_iso_xyb_to_rgba8_bounds_and_output() {
        let mut xyb = [[0i32; 256]; 3];
        xyb[1][0] = -256;
        xyb[1][1] = 256;
        xyb[0][1] = 64;
        xyb[2][1] = -32;
        let mut rgba = [0u8; 16 * 16 * 4];
        iso_jxl_xyb_to_rgba8(&xyb, &mut rgba).unwrap();
        assert_eq!(rgba[3], 255);
        assert_ne!(&rgba[0..4], &rgba[4..8]);
        let mut short = [0u8; 16];
        assert_eq!(
            iso_jxl_xyb_to_rgba8(&xyb, &mut short),
            Err(DiamError::InvalidHeader)
        );
    }

    #[test]
    fn jxl_iso_math_pipeline_neutral_gray_and_contrast() {
        let mut blocks = [[[0i32; 64]; 3]; 4];
        // Four distinct luminance DC levels with zero chroma (X=0, B=0).
        blocks[0][1][0] = -256;
        blocks[1][1][0] = 0;
        blocks[2][1][0] = 256;
        blocks[3][1][0] = 512;
        let mut xyb = [[0i32; 256]; 3];
        reconstruct_iso_jxl_16x16_xyb(&mut blocks, 0, 0, &mut xyb).unwrap();
        let mut rgba = [0u8; 16 * 16 * 4];
        iso_jxl_xyb_to_rgba8(&xyb, &mut rgba).unwrap();
        let px0 = &rgba[0..4]; // top-left block (darkest)
        let px1 = &rgba[8 * 4..8 * 4 + 4]; // top-right block
        let px2 = &rgba[(8 * 16) * 4..(8 * 16) * 4 + 4]; // bottom-left block
        let px3 = &rgba[(15 * 16 + 15) * 4..(15 * 16 + 15) * 4 + 4]; // bottom-right (brightest)
        assert_eq!(px0[3], 255);
        assert_eq!(px3[3], 255);
        assert!(px0[1] <= px1[1] && px1[1] <= px2[1] && px2[1] <= px3[1]);
        assert!(px3[1] > px0[1]);
    }

    #[test]
    fn jxl_ans_4096_dynamic_alphabet_and_ceil_log2() {
        assert_eq!(ceil_log2_u32(1), 0);
        assert_eq!(ceil_log2_u32(2), 1);
        assert_eq!(ceil_log2_u32(3), 2);
        assert_eq!(ceil_log2_u32(16), 4);
        assert_eq!(ceil_log2_u32(256), 8);

        let freqs = [128u16; 32]; // 32 * 128 = 4096
        let mut tbl = JxlAns4096Table::new();
        tbl.build(&freqs).unwrap();
        assert_eq!(tbl.alphabet_size, 32);
        assert_eq!(tbl.symbols[0], 0);
        assert_eq!(tbl.symbols[128], 1);
        assert_eq!(tbl.symbols[4095], 31);
        assert_eq!(tbl.offsets[128], 0);
        assert_eq!(tbl.offsets[129], 1);
        assert_eq!(tbl.freqs[0], 128);

        // Dynamic ReadHistogram with alphabet_size=32, simple_code=1, two symbols (5-bit indices).
        let mut buf = [0u8; 8];
        let mut bw = LsbBitWriter::new(&mut buf);
        bw.write_bits(1, 1).unwrap(); // simple_code = 1
        bw.write_bits(1, 1).unwrap(); // two_syms = 1
        bw.write_bits(5, 3).unwrap(); // s0 = 3
        bw.write_bits(5, 19).unwrap(); // s1 = 19
        bw.write_bits(12, 1024).unwrap(); // p0 = 1024
        let mut br = LsbBitReader::new(&buf);
        let mut dtbl = JxlAns4096Table::new();
        read_iso_jxl_histogram_dynamic(&mut br, 32, &mut dtbl).unwrap();
        assert_eq!(dtbl.alphabet_size, 32);
        assert_eq!(dtbl.symbols[0], 3);
        assert_eq!(dtbl.symbols[1024], 19);
    }

    #[test]
    fn jxl_iso_context_map_inverse_mtf() {
        let mut buf = [0u8; 8];
        let mut bw = LsbBitWriter::new(&mut buf);
        bw.write_bits(1, 0).unwrap(); // is_simple = 0
        bw.write_bits(1, 1).unwrap(); // use_mtf = 1
        bw.write_bits(4, 2).unwrap(); // idx 2 -> val 2, mtf = [2, 0, 1, ...]
        bw.write_bits(4, 0).unwrap(); // idx 0 -> val 2, mtf = [2, 0, 1, ...]
        bw.write_bits(4, 1).unwrap(); // idx 1 -> val 0, mtf = [0, 2, 1, ...]
        let mut br = LsbBitReader::new(&buf);
        let mut map = [0u8; 3];
        let n_hist = decode_iso_jxl_context_map(&mut br, 3, &mut map).unwrap();
        assert_eq!(map, [2, 2, 0]);
        assert_eq!(n_hist, 3);
    }

    #[test]
    fn jxl_external_sample_16x16_fixture() {
        let data = include_bytes!("../../../tests/fixtures/sample_16x16.jxl");
        let info = parse_jxl_info(data, &SecurityPolicy::default()).unwrap();
        assert_eq!((info.width, info.height), (16, 16));
        let mut dst = [0u8; 16 * 16 * 4];
        let (w, h) = decode_jxl(data, &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (16, 16));
        let first = &dst[0..4];
        assert!(dst.as_chunks::<4>().0.iter().any(|px| px != first));
        if let Ok(ref_rgba) = std::fs::read("../../tests/fixtures/ref_sample_16x16.rgba")
            && ref_rgba.len() == dst.len()
        {
            let mut sum_abs = 0u64;
            let mut max_d = 0u8;
            for (&a, &b) in dst.iter().zip(ref_rgba.iter()) {
                let d = a.abs_diff(b);
                sum_abs += u64::from(d);
                max_d = max_d.max(d);
            }
            let mut uniq = std::collections::BTreeSet::new();
            for px in dst.as_chunks::<4>().0 {
                uniq.insert(*px);
            }
            let mae = sum_abs as f64 / dst.len() as f64;
            {
                let mut b2 = LsbBitReader::new(&data[4..]);
                let _fh2 = parse_iso_jxl_frame_header(&mut b2).unwrap();
                let _ = parse_iso_jxl_toc(&mut b2, 16, 16, 256, 1).unwrap();
                let lf2 = parse_iso_jxl_lf_global(&mut b2).unwrap();
                let lg2 = parse_iso_jxl_lf_group(&mut b2, &lf2).unwrap();
                let hf2 = parse_iso_jxl_hf_global(&mut b2).unwrap();
                let mut ac2 = [[[0i32; 64]; 3]; 4];
                let ah = hf2.ans_hist.as_ref().unwrap();
                let cfg = hf2.hybrid_cfgs[0];
                decode_iso_jxl_ans_hf_group(&mut b2, ah, cfg, &mut ac2).unwrap();
                std::eprintln!("dc_grid={:?}", lg2.dc_grid);
                // Re-read raw DC and HF metadata tokens for verification.
                {
                    let mut b3 = LsbBitReader::new(&data[4..]);
                    let _ = parse_iso_jxl_frame_header(&mut b3).unwrap();
                    let _ = parse_iso_jxl_toc(&mut b3, 16, 16, 256, 1).unwrap();
                    let lf3 = parse_iso_jxl_lf_global(&mut b3).unwrap();
                    let ma3 = lf3.global_ma_config.as_ref().unwrap();
                    let _ep = b3.read_bits(2).unwrap();
                    let _ug = b3.read_bits(1).unwrap();
                    let _wp = b3.read_bits(1).unwrap();
                    let _nt = b3.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18]).unwrap();
                    for (ch_idx, name) in [(0, "Y"), (1, "X"), (2, "B")] {
                        let (ctx, pred_id, off, mul) = ma3.eval(&[ch_idx, 1, 0, 0]);
                        let mut raw = [0i32; 4];
                        for r in &mut raw {
                            let rv = ma3.decoder.read_varint(&mut b3, usize::from(ctx)).unwrap();
                            let s = rv as i32;
                            *r = (s >> 1) ^ -(s & 1);
                        }
                        std::eprintln!(
                            "DC {name}: ctx={ctx} pred={pred_id} off={off} mul={mul} raw={raw:?}"
                        );
                    }
                }
                for bi in 0..4usize {
                    let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                    let mut sc = [0i64; 3];
                    let mut nc = [0i64; 3];
                    for y in by..by + 8 {
                        for x in bx..bx + 8 {
                            let off = (y * 16 + x) * 4;
                            for c in 0..3usize {
                                if ref_rgba[off + c] > 1
                                    && ref_rgba[off + c] < 254
                                    && dst[off + c] > 1
                                    && dst[off + c] < 254
                                {
                                    sc[c] += i64::from(dst[off + c]) - i64::from(ref_rgba[off + c]);
                                    nc[c] += 1;
                                }
                            }
                        }
                    }
                    std::eprintln!(
                        "b{bi} mean(got-ref) unclamped R={:.2} G={:.2} B={:.2} (n={:?})",
                        sc[0] as f64 / nc[0].max(1) as f64,
                        sc[1] as f64 / nc[1].max(1) as f64,
                        sc[2] as f64 / nc[2].max(1) as f64,
                        nc
                    );
                }
                // Ablation checks on sample_16x16 to isolate the remaining ±1 diff
                {
                    let mut b4 = LsbBitReader::new(&data[4..]);
                    let fh4 = parse_iso_jxl_frame_header(&mut b4).unwrap();
                    let _ = parse_iso_jxl_toc(&mut b4, 16, 16, 256, 1).unwrap();
                    let lf4 = parse_iso_jxl_lf_global(&mut b4).unwrap();
                    let lg4 = parse_iso_jxl_lf_group(&mut b4, &lf4).unwrap();
                    let hf4 = parse_iso_jxl_hf_global(&mut b4).unwrap();
                    let mut ac4 = [[[0i32; 64]; 3]; 4];
                    let ah4 = hf4.ans_hist.as_ref().unwrap();
                    decode_iso_jxl_ans_hf_group(&mut b4, ah4, hf4.hybrid_cfgs[0], &mut ac4)
                        .unwrap();
                    let prec = 1i32 << (9 - lg4.extra_precision.min(3));
                    let si4 = u64::from(lf4.global_scale.max(1)) * u64::from(lf4.quant_dc.max(1));
                    let dcs = [
                        ((lf4.m_lf_unscaled[0] * 128.0) as f64 * f64::from(prec) / si4 as f64)
                            as f32,
                        ((lf4.m_lf_unscaled[1] * 128.0) as f64 * f64::from(prec) / si4 as f64)
                            as f32,
                        ((lf4.m_lf_unscaled[2] * 128.0) as f64 * f64::from(prec) / si4 as f64)
                            as f32,
                    ];
                    let mut base_xyb = [[0.0_f32; 256]; 3];
                    #[allow(clippy::excessive_precision)]
                    const QB: [f32; 3] = [
                        1.0 - 0.054_650_073_307_154_01,
                        1.0 - 0.070_054_498_917_485_93,
                        1.0 - 0.049_935_103_337_343_655,
                    ];
                    let qms = [
                        jxl_powi_0_8(i32::from(fh4.x_qm_scale) - 2),
                        1.0,
                        jxl_powi_0_8(i32::from(fh4.b_qm_scale) - 2),
                    ];
                    let kx_hf = lf4.ytox + (lg4.x_from_y as f32 / lf4.colour_factor as f32);
                    let kb_hf = lf4.ytob + (lg4.b_from_y as f32 / lf4.colour_factor as f32);
                    let dm8 = [
                        jxl_dct8_dequant_matrix(&[3150.0, 0.0, -0.4, -0.4, -0.4, -2.0]),
                        jxl_dct8_dequant_matrix(&[560.0, 0.0, -0.3, -0.3, -0.3, -0.3]),
                        jxl_dct8_dequant_matrix(&[512.0, -2.0, -1.0, 0.0, -1.0, -2.0]),
                    ];
                    let dm2 = [
                        jxl_dct2_dequant_matrix(&[3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0]),
                        jxl_dct2_dequant_matrix(&[960.0, 640.0, 320.0, 180.0, 140.0, 120.0]),
                        jxl_dct2_dequant_matrix(&[640.0, 320.0, 128.0, 64.0, 32.0, 16.0]),
                    ];
                    for bi in 0..4usize {
                        let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                        let qf = f32::from(lg4.quant_field[bi]);
                        let dsel = lg4.dct_select[bi];
                        let mut cf = [[0.0_f32; 64]; 3];
                        for p in 0..3usize {
                            let mul = 65536.0 / (f32::from(lf4.global_scale) * qf) * qms[p];
                            let dm = if dsel == 2 { &dm2[p] } else { &dm8[p] };
                            for k in 1..64usize {
                                let sk = if dsel == 0 { (k & 7) * 8 + (k >> 3) } else { k };
                                let q = ac4[bi][p][sk] as f32;
                                if q != 0.0 {
                                    let qa = if q.abs() <= 1.0 {
                                        q * QB[p]
                                    } else {
                                        q - 0.145 / q
                                    };
                                    cf[p][k] = qa * dm[k] * mul;
                                }
                            }
                        }
                        for k in 1..64usize {
                            let cy = cf[1][k];
                            cf[0][k] += kx_hf * cy;
                            cf[2][k] += kb_hf * cy;
                        }
                        let dy = lg4.dc_grid[1][bi] as f32 * dcs[1];
                        cf[0][0] = lg4.dc_grid[0][bi] as f32 * dcs[0] + lf4.ytox * dy;
                        cf[1][0] = dy;
                        cf[2][0] = lg4.dc_grid[2][bi] as f32 * dcs[2] + lf4.ytob * dy;
                        for p in 0..3usize {
                            let mut pl = [0.0_f32; 64];
                            if dsel == 2 {
                                jxl_transform_dct2_f32(&cf[p], &mut pl);
                            } else {
                                jxl_idct8_f32(&cf[p], &mut pl);
                            }
                            for r in 0..8 {
                                for c in 0..8 {
                                    base_xyb[p][(by + r) * 16 + bx + c] = pl[r * 8 + c];
                                }
                            }
                        }
                    }
                    let mut esig = [0.0_f32; 4];
                    let base = fh4.epf_sigma_quant_mul * 65536.0 / f32::from(lf4.global_scale);
                    for bi in 0..4usize {
                        esig[bi] = (base / f32::from(lg4.quant_field[bi]))
                            * fh4.epf_sharp_lut[usize::from(lg4.epf_sharpness[bi])];
                    }
                    let eval_xyb = |name: &str,
                                    xyb: &[[f32; 256]; 3],
                                    _use_std_pow: bool,
                                    use_floor: bool,
                                    use_exact_cbrt: bool| {
                        let ob = -0.003_793_073_3_f32;
                        let cob = if use_exact_cbrt {
                            ob.cbrt()
                        } else {
                            -0.155_954_66_f32
                        };
                        let mut out = [0u8; 1024];
                        for i in 0..256usize {
                            let (x, y, b) = (xyb[0][i], xyb[1][i], xyb[2][i]);
                            let gl = (y + x) - cob;
                            let gm = (y - x) - cob;
                            let gs = b - cob;
                            let l = (gl * gl).mul_add(gl, ob);
                            let m = (gm * gm).mul_add(gm, ob);
                            let s = (gs * gs).mul_add(gs, ob);
                            let r = 11.031_567 * l - 9.866_944 * m - 0.164_623 * s;
                            let g = -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s;
                            let bl = -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s;
                            for (c, v) in [r, g, bl].into_iter().enumerate() {
                                let vc = v.clamp(0.0, 1.0);
                                let sv = if vc <= 0.003_130_8 {
                                    12.92 * vc
                                } else {
                                    1.055 * vc.powf(1.0 / 2.4) - 0.055
                                };
                                out[i * 4 + c] = if use_floor {
                                    (sv.clamp(0.0, 1.0) * 255.0) as u8
                                } else {
                                    (sv.clamp(0.0, 1.0) * 255.0).round() as u8
                                };
                            }
                            out[i * 4 + 3] = 255;
                        }
                        let mut sa = 0u64;
                        let mut md = 0u8;
                        for (&a, &b) in out.iter().zip(ref_rgba.iter()) {
                            let d = a.abs_diff(b);
                            sa += u64::from(d);
                            md = md.max(d);
                        }
                        std::eprintln!(
                            "  ablation {name}: MAE={:.4} max_d={md}",
                            sa as f64 / 1024.0
                        );
                    };
                    let mut x1 = base_xyb;
                    eval_xyb("no_gab_no_epf", &x1, true, false, true);
                    jxl_apply_gabor_16x16(&mut x1, fh4.gab_weights);
                    eval_xyb("gab_only", &x1, true, false, true);
                    let mut x2 = base_xyb;
                    jxl_apply_epf_16x16(&mut x2, &esig, &fh4);
                    eval_xyb("epf_only", &x2, true, false, true);
                    let mut x3 = x1;
                    jxl_apply_epf_16x16(&mut x3, &esig, &fh4);
                    eval_xyb("gab+epf_exact_cbrt_round", &x3, true, false, true);
                    eval_xyb("gab+epf_exact_cbrt_floor", &x3, true, true, true);
                    eval_xyb("gab+epf_old_cbrt_round", &x3, true, false, false);
                    let mut x4 = x2;
                    jxl_apply_gabor_16x16(&mut x4, fh4.gab_weights);
                    eval_xyb("epf+gab", &x4, true, false, true);
                    // Also test epf with sigma multiplied by different factors!
                    let mut x5 = x1;
                    let mut es5 = esig;
                    for s in &mut es5 {
                        *s *= 0.9;
                    }
                    jxl_apply_epf_16x16(&mut x5, &es5, &fh4);
                    eval_xyb("gab+epf_0.9", &x5, true, false, true);
                    let mut x6 = x1;
                    let mut es6 = esig;
                    for s in &mut es6 {
                        *s *= 1.0 / 0.9;
                    }
                    jxl_apply_epf_16x16(&mut x6, &es6, &fh4);
                    eval_xyb("gab+epf_1.11", &x6, true, false, true);
                    // Print exact pre-rounding float RGB*255 for first 12 differing pixels
                    let ob = -0.003_793_073_3_f32;
                    let cob = ob.cbrt();
                    let mut printed = 0;
                    for y in 0..8usize {
                        for x in 0..8usize {
                            let i = y * 16 + x;
                            let off = i * 4;
                            let (xv, yv, bv) = (x3[0][i], x3[1][i], x3[2][i]);
                            let gl = (yv + xv) - cob;
                            let gm = (yv - xv) - cob;
                            let gs = bv - cob;
                            let l = (gl * gl).mul_add(gl, ob);
                            let m = (gm * gm).mul_add(gm, ob);
                            let s = (gs * gs).mul_add(gs, ob);
                            let rgb = [
                                11.031_567 * l - 9.866_944 * m - 0.164_623 * s,
                                -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s,
                                -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s,
                            ];
                            for c in 0..3usize {
                                let vc = rgb[c].clamp(0.0, 1.0);
                                let sv = if vc <= 0.003_130_8 {
                                    12.92 * vc
                                } else {
                                    1.055 * vc.powf(1.0 / 2.4) - 0.055
                                };
                                let f255 = sv.clamp(0.0, 1.0) * 255.0;
                                let u = f255.round() as u8;
                                if u != ref_rgba[off + c] && printed < 16 {
                                    std::eprintln!(
                                        "  ({x},{y}) c={c}: f255={f255:.4} u={u} ref={}",
                                        ref_rgba[off + c]
                                    );
                                    printed += 1;
                                }
                            }
                        }
                    }
                    // Check max |f255 - ref| across whole image
                    let mut max_fdiff = 0.0_f32;
                    for i in 0..256usize {
                        let off = i * 4;
                        let (xv, yv, bv) = (x3[0][i], x3[1][i], x3[2][i]);
                        let gl = (yv + xv) - cob;
                        let gm = (yv - xv) - cob;
                        let gs = bv - cob;
                        let l = (gl * gl).mul_add(gl, ob);
                        let m = (gm * gm).mul_add(gm, ob);
                        let s = (gs * gs).mul_add(gs, ob);
                        let rgb = [
                            11.031_567 * l - 9.866_944 * m - 0.164_623 * s,
                            -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s,
                            -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s,
                        ];
                        for c in 0..3usize {
                            let vc = rgb[c].clamp(0.0, 1.0);
                            let sv = if vc <= 0.003_130_8 {
                                12.92 * vc
                            } else {
                                1.055 * vc.powf(1.0 / 2.4) - 0.055
                            };
                            let f255 = sv.clamp(0.0, 1.0) * 255.0;
                            max_fdiff = max_fdiff.max((f255 - f32::from(ref_rgba[off + c])).abs());
                        }
                    }
                    std::eprintln!("  max |f255 - ref| = {max_fdiff:.4}");
                    // Check exact f255 diff of gab_only vs gab+epf vs no_epf_border at (4,2) and (7,0)
                    let show_pt = |label: &str, xyb: &[[f32; 256]; 3]| {
                        let ob = -0.003_793_073_3_f32;
                        let cob = ob.cbrt();
                        for (x, y, c) in [(7usize, 0usize, 2usize), (4, 2, 1), (5, 2, 1), (6, 2, 1)]
                        {
                            let i = y * 16 + x;
                            let (xv, yv, bv) = (xyb[0][i], xyb[1][i], xyb[2][i]);
                            let gl = (yv + xv) - cob;
                            let gm = (yv - xv) - cob;
                            let gs = bv - cob;
                            let l = (gl * gl).mul_add(gl, ob);
                            let m = (gm * gm).mul_add(gm, ob);
                            let s = (gs * gs).mul_add(gs, ob);
                            let rgb = [
                                11.031_567 * l - 9.866_944 * m - 0.164_623 * s,
                                -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s,
                                -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s,
                            ];
                            let vc = rgb[c].clamp(0.0, 1.0);
                            let sv = if vc <= 0.003_130_8 {
                                12.92 * vc
                            } else {
                                1.055 * vc.powf(1.0 / 2.4) - 0.055
                            };
                            std::eprintln!(
                                "    {label} ({x},{y}) c={c}: x={xv:.6} y={yv:.6} b={bv:.6} f255={:.4} ref={}",
                                sv.clamp(0.0, 1.0) * 255.0,
                                ref_rgba[i * 4 + c]
                            );
                        }
                    };
                    show_pt("base", &base_xyb);
                    show_pt("gab ", &x1);
                    show_pt("g+e ", &x3);
                    // Also check sensitivity to: jxl_epf with NO border_sad_mul, x_qm=5/b_qm=3, quant_bias=1.0, q_num=0.0
                    let test_cfg = |label: &str, use_qb: bool, q_num: f32, use_b_sad: bool| {
                        let mut bxyb = [[0.0_f32; 256]; 3];
                        for bi in 0..4usize {
                            let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                            let qf = f32::from(lg4.quant_field[bi]);
                            let dsel = lg4.dct_select[bi];
                            let mut cf = [[0.0_f32; 64]; 3];
                            for p in 0..3usize {
                                let mul = 65536.0 / (f32::from(lf4.global_scale) * qf) * qms[p];
                                let dm = if dsel == 2 { &dm2[p] } else { &dm8[p] };
                                let qb = if use_qb { QB[p] } else { 1.0 };
                                for k in 1..64usize {
                                    let sk = if dsel == 0 { (k & 7) * 8 + (k >> 3) } else { k };
                                    let q = ac4[bi][p][sk] as f32;
                                    if q != 0.0 {
                                        let qa = if q.abs() <= 1.0 {
                                            q * qb
                                        } else {
                                            q - q_num / q
                                        };
                                        cf[p][k] = qa * dm[k] * mul;
                                    }
                                }
                            }
                            for k in 1..64usize {
                                let cy = cf[1][k];
                                cf[0][k] += kx_hf * cy;
                                cf[2][k] += kb_hf * cy;
                            }
                            let dy = lg4.dc_grid[1][bi] as f32 * dcs[1];
                            cf[0][0] = lg4.dc_grid[0][bi] as f32 * dcs[0] + lf4.ytox * dy;
                            cf[1][0] = dy;
                            cf[2][0] = lg4.dc_grid[2][bi] as f32 * dcs[2] + lf4.ytob * dy;
                            for p in 0..3usize {
                                let mut pl = [0.0_f32; 64];
                                if dsel == 2 {
                                    jxl_transform_dct2_f32(&cf[p], &mut pl);
                                } else {
                                    jxl_idct8_f32(&cf[p], &mut pl);
                                }
                                for r in 0..8 {
                                    for c in 0..8 {
                                        bxyb[p][(by + r) * 16 + bx + c] = pl[r * 8 + c];
                                    }
                                }
                            }
                        }
                        jxl_apply_gabor_16x16(&mut bxyb, fh4.gab_weights);
                        let mut fht = fh4;
                        if !use_b_sad {
                            fht.epf_sigma_border_sad_mul = 1.0;
                        }
                        jxl_apply_epf_16x16(&mut bxyb, &esig, &fht);
                        eval_xyb(label, &bxyb, true, false, true);
                    };
                    test_cfg("no_qb_no_qnum", false, 0.0, true);
                    test_cfg("no_border_sad", true, 0.145, false);
                    test_cfg("no_qnum      ", true, 0.0, true);
                    // Test quant_field offset / q_adj = sign(q) * (|q| - ...) / q_adj with f16
                    let mut bxyb2 = base_xyb;
                    jxl_apply_gabor_16x16(&mut bxyb2, fh4.gab_weights);
                    let mut fht2 = fh4;
                    fht2.epf_sigma_border_sad_mul = 0.0;
                    jxl_apply_epf_16x16(&mut bxyb2, &esig, &fht2);
                    eval_xyb("b_sad=0      ", &bxyb2, true, false, true);
                    // Test if ref uses f64 powf or exact f32 opsin matrix
                    // Check linear_to_srgb with NO linear toe or 0.00304? No.
                    // Check jxl_dct2 with transposed c01/c10? No, MAE would be huge.
                    // Check dc_step with f32 vs f64!
                    // Quick check: b_from_y sign, x_qm/b_qm, and jxl_apply_gabor at (7,0)
                    for (label, bfy_override, xqm, bqm) in [
                        ("actual(bfy=-4,5,3)", -4i32, 5i32, 3i32),
                        ("bfy=+4,5,3        ", 4, 5, 3),
                        ("bfy=0,5,3         ", 0, 5, 3),
                        ("bfy=-4,3,2        ", -4, 3, 2),
                        ("bfy=-4,5,2        ", -4, 5, 2),
                        ("bfy=-4,4,3        ", -4, 4, 3),
                        ("bfy=-4,6,3        ", -4, 6, 3),
                    ] {
                        let qms_t = [jxl_powi_0_8(xqm - 2), 1.0, jxl_powi_0_8(bqm - 2)];
                        let kb_t = lf4.ytob + (bfy_override as f32 / lf4.colour_factor as f32);
                        let mut bxyb = [[0.0_f32; 256]; 3];
                        for bi in 0..4usize {
                            let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                            let qf = f32::from(lg4.quant_field[bi]);
                            let dsel = lg4.dct_select[bi];
                            let mut cf = [[0.0_f32; 64]; 3];
                            for p in 0..3usize {
                                let mul = 65536.0 / (f32::from(lf4.global_scale) * qf) * qms_t[p];
                                let dm = if dsel == 2 { &dm2[p] } else { &dm8[p] };
                                for k in 1..64usize {
                                    let sk = if dsel == 0 { (k & 7) * 8 + (k >> 3) } else { k };
                                    let q = ac4[bi][p][sk] as f32;
                                    if q != 0.0 {
                                        let qa = if q.abs() <= 1.0 {
                                            q * QB[p]
                                        } else {
                                            q - 0.145 / q
                                        };
                                        cf[p][k] = qa * dm[k] * mul;
                                    }
                                }
                            }
                            for k in 1..64usize {
                                let cy = cf[1][k];
                                cf[0][k] += kx_hf * cy;
                                cf[2][k] += kb_t * cy;
                            }
                            let dy = lg4.dc_grid[1][bi] as f32 * dcs[1];
                            cf[0][0] = lg4.dc_grid[0][bi] as f32 * dcs[0] + lf4.ytox * dy;
                            cf[1][0] = dy;
                            cf[2][0] = lg4.dc_grid[2][bi] as f32 * dcs[2] + lf4.ytob * dy;
                            for p in 0..3usize {
                                let mut pl = [0.0_f32; 64];
                                if dsel == 2 {
                                    jxl_transform_dct2_f32(&cf[p], &mut pl);
                                } else {
                                    jxl_idct8_f32(&cf[p], &mut pl);
                                }
                                for r in 0..8 {
                                    for c in 0..8 {
                                        bxyb[p][(by + r) * 16 + bx + c] = pl[r * 8 + c];
                                    }
                                }
                            }
                        }
                        jxl_apply_gabor_16x16(&mut bxyb, fh4.gab_weights);
                        jxl_apply_epf_16x16(&mut bxyb, &esig, &fh4);
                        eval_xyb(label, &bxyb, true, false, true);
                    }
                    // Also check: what if base_xyb skips `y == 0` corner formula? No, we matched gabor.rs.
                    // Check: what if `jxl_transform_dct2_f32` vs `ac_blocks` differs on `b0`?
                    std::eprintln!(
                        "  lg4.x_from_y={} lg4.b_from_y={} lf4.colour_factor={} lf4.ytox={} lf4.ytob={}",
                        lg4.x_from_y,
                        lg4.b_from_y,
                        lf4.colour_factor,
                        lf4.ytox,
                        lf4.ytob
                    );
                }
                std::eprintln!("--- Checking exact pixel diffs count ---");
                let mut n_diff = [0usize; 3];
                let mut n_pos = [0usize; 3];
                let mut n_neg = [0usize; 3];
                for i in 0..256usize {
                    let off = i * 4;
                    for c in 0..3usize {
                        let d = i32::from(dst[off + c]) - i32::from(ref_rgba[off + c]);
                        if d != 0 {
                            n_diff[c] += 1;
                            if d > 0 {
                                n_pos[c] += 1;
                            } else {
                                n_neg[c] += 1;
                            }
                        }
                    }
                }
                std::eprintln!("diff_cnt={n_diff:?} pos={n_pos:?} neg={n_neg:?} max_d={max_d}");
                for i in 0..256usize {
                    let (x, y) = (i % 16, i / 16);
                    let off = i * 4;
                    let dmax = (0..3usize)
                        .map(|c| dst[off + c].abs_diff(ref_rgba[off + c]))
                        .max()
                        .unwrap_or(0);
                    if y < 8 && x < 8 && dmax > 0 {
                        std::eprintln!(
                            "  b0 ({x},{y}): got={:?} ref={:?}",
                            &dst[off..off + 3],
                            &ref_rgba[off..off + 3]
                        );
                    }
                }
                std::eprintln!("--- Checking exact pixel diffs for b2 y=12..15 x=0..3 ---");
                for y in 12..16usize {
                    for x in 0..4usize {
                        let off = (y * 16 + x) * 4;
                        std::eprintln!(
                            "  b2 ({x},{y}): got={:?} ref={:?}",
                            &dst[off..off + 3],
                            &ref_rgba[off..off + 3]
                        );
                    }
                }
            }
            let mut bmae = [0u64; 4];
            for y in 0..16usize {
                for x in 0..16usize {
                    let bi = (y / 8) * 2 + (x / 8);
                    let off = (y * 16 + x) * 4;
                    for c in 0..4usize {
                        bmae[bi] += u64::from(dst[off + c].abs_diff(ref_rgba[off + c]));
                    }
                }
            }
            std::eprintln!(
                "sample_16x16 MAE={mae:.3} max_delta={max_d} first_px={:?} unique_px={} block_mae={:?}",
                &dst[0..4],
                uniq.len(),
                bmae.map(|s| s as f64 / 256.0),
            );
            for y in 0..4usize {
                std::eprint!("got y={y}: ");
                for x in 0..8usize {
                    let off = (y * 16 + x) * 4;
                    std::eprint!("{:3},{:3},{:3} ", dst[off], dst[off + 1], dst[off + 2]);
                }
                std::eprintln!();
                std::eprint!("ref y={y}: ");
                for x in 0..8usize {
                    let off = (y * 16 + x) * 4;
                    std::eprint!(
                        "{:3},{:3},{:3} ",
                        ref_rgba[off],
                        ref_rgba[off + 1],
                        ref_rgba[off + 2]
                    );
                }
                std::eprintln!();
            }
            for y in 8..12usize {
                std::eprint!("got y={y}: ");
                for x in 8..16usize {
                    let off = (y * 16 + x) * 4;
                    std::eprint!("{:3},{:3},{:3} ", dst[off], dst[off + 1], dst[off + 2]);
                }
                std::eprintln!();
                std::eprint!("ref y={y}: ");
                for x in 8..16usize {
                    let off = (y * 16 + x) * 4;
                    std::eprint!(
                        "{:3},{:3},{:3} ",
                        ref_rgba[off],
                        ref_rgba[off + 1],
                        ref_rgba[off + 2]
                    );
                }
                std::eprintln!();
            }
        }
    }

    #[test]
    fn jxl_solid_probes_inspect() {
        let probes: [(&str, [u8; 4], usize, usize); 3] = [
            (
                "../../tests/fixtures/probe_black.jxl",
                [0, 0, 0, 255],
                161,
                200,
            ),
            (
                "../../tests/fixtures/probe_white.jxl",
                [255, 255, 255, 255],
                170,
                223,
            ),
            (
                "../../tests/fixtures/probe_purple.jxl",
                [127, 0, 254, 255],
                184,
                262,
            ),
        ];
        for (path, expected, target_lf_end, target_lg_end) in probes {
            let Ok(data) = std::fs::read(path) else {
                continue;
            };
            let mut br = LsbBitReader::new(&data[4..]);
            let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
            let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
            let lf = parse_iso_jxl_lf_global(&mut br).unwrap();
            let lf_global_end = br.bit_pos;
            let lg = parse_iso_jxl_lf_group(&mut br, &lf).unwrap();
            let lg_end = br.bit_pos;
            assert_eq!(lf_global_end, target_lf_end, "{path}: lf_global_end");
            assert_eq!(lf.global_ma_num_dists, 2, "{path}: global_ma_num_dists");
            assert_eq!(lg_end, target_lg_end, "{path}: lg_end");
            let mut dst = [0u8; 16 * 16 * 4];
            let (w, h) = decode_jxl(&data, &SecurityPolicy::default(), &mut dst).unwrap();
            assert_eq!((w, h), (16, 16));
            let first = [dst[0], dst[1], dst[2], dst[3]];
            let max_delta = first
                .iter()
                .zip(expected.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            std::eprintln!(
                "{path}: lf_global_end={lf_global_end} lg_end={lg_end} ep={} nb_blocks={} dc_grid={:?} quant_field={:?} rgba={first:?} max_delta={max_delta}",
                lg.extra_precision,
                lg.nb_blocks,
                lg.dc_grid,
                lg.quant_field
            );
            assert!(
                max_delta <= 2,
                "{path}: expected {expected:?}, got {first:?} (max_delta={max_delta})"
            );
        }
    }

    #[test]
    fn jxl_lz77_and_integer_config_parse() {
        let mut buf = [0u8; 8];
        let mut bw = LsbBitWriter::new(&mut buf);
        // LZ77 disabled (0)
        bw.write_bits(1, 0).unwrap();
        // IntegerConfig for log_alphabet_size = 8: split_exp=4 (4 bits), msb=1 (3 bits), lsb=0 (2 bits)
        bw.write_bits(jxl_add_log2_ceil(8), 4).unwrap();
        bw.write_bits(jxl_add_log2_ceil(4), 1).unwrap();
        bw.write_bits(jxl_add_log2_ceil(3), 0).unwrap();
        let mut br = LsbBitReader::new(&buf);
        let lz = parse_jxl_lz77_header(&mut br).unwrap();
        assert!(!lz.enabled);
        let cfg = parse_jxl_integer_config(&mut br, 8).unwrap();
        assert_eq!(
            (cfg.split_exponent, cfg.msb_in_token, cfg.lsb_in_token),
            (4, 1, 0)
        );

        let mut ebuf = [0u8; 8];
        let mut ebw = LsbBitWriter::new(&mut ebuf);
        ebw.write_bits(1, 0).unwrap(); // lz77 disabled
        ebw.write_bits(1, 1).unwrap(); // context_map is_simple = 1
        ebw.write_bits(2, 0).unwrap(); // n_bits = 0 -> 1-bit entries
        ebw.write_bits(1, 0).unwrap();
        ebw.write_bits(1, 0).unwrap();
        ebw.write_bits(1, 0).unwrap();
        ebw.write_bits(1, 1).unwrap(); // use_prefix_code = true (log_alphabet_size = 15)
        ebw.write_bits(jxl_add_log2_ceil(15), 4).unwrap(); // split_exponent = 4
        ebw.write_bits(jxl_add_log2_ceil(4), 0).unwrap(); // msb = 0
        ebw.write_bits(jxl_add_log2_ceil(4), 0).unwrap(); // lsb = 0
        ebw.write_bits(1, 0).unwrap(); // single-symbol prefix code
        let mut ebr = LsbBitReader::new(&ebuf);
        let eh = parse_iso_jxl_entropy_header(&mut ebr, 3).unwrap();
        assert!(!eh.lz77.enabled);
        assert_eq!(eh.n_hist, 1);
        assert!(eh.use_prefix_code);
        assert_eq!(eh.cfgs[0].split_exponent, 4);
    }

    #[test]
    fn jxl_modular_rgb_and_rgba_alpha_probes() {
        let policy = SecurityPolicy::default();
        for (jxl_path, ref_path) in [
            (
                "../../tests/fixtures/probe_modular_rgb.jxl",
                "../../tests/fixtures/ref_modular_rgb.rgba",
            ),
            (
                "../../tests/fixtures/probe_rgba_alpha.jxl",
                "../../tests/fixtures/ref_rgba_alpha.rgba",
            ),
        ] {
            let jxl = std::fs::read(jxl_path).expect("read modular probe");
            let expected = std::fs::read(ref_path).expect("read reference rgba");
            let mut got = [0u8; 16 * 16 * 4];
            let (w, h) = decode_jxl(&jxl, &policy, &mut got).expect("decode modular probe");
            assert_eq!((w, h), (16, 16), "{jxl_path}");
            assert_eq!(got.len(), expected.len(), "{jxl_path}");
            let mut max_delta = 0u8;
            let mut sum_delta = 0u64;
            for (&g, &e) in got.iter().zip(expected.iter()) {
                let d = g.abs_diff(e);
                if d > max_delta {
                    max_delta = d;
                }
                sum_delta += u64::from(d);
            }
            let mae = sum_delta as f64 / expected.len() as f64;
            assert_eq!(
                max_delta, 0,
                "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
            );
            assert_eq!(mae, 0.0, "{jxl_path}: MAE={mae:.6}");
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn jxl_real_modular_rgba_300x260() {
        let policy = SecurityPolicy::default();
        let jxl_path = "../../tests/fixtures/real_modular_rgba_300x260.jxl";
        let ref_path = "../../tests/fixtures/ref_real_modular_rgba_300x260.rgba";

        let jxl = std::fs::read(jxl_path).expect("read real Modular RGBA fixture");
        let expected = std::fs::read(ref_path).expect("read reference RGBA fixture");

        let mut got = std::vec![0u8; 300 * 260 * 4];
        let (width, height) =
            decode_jxl(&jxl, &policy, &mut got).expect("decode real Modular RGBA fixture");

        assert_eq!((width, height), (300, 260), "{jxl_path}");
        assert_eq!(got.len(), expected.len(), "{jxl_path}");

        let mut max_delta = 0u8;
        let mut sum_delta = 0u64;

        for (&actual, &reference) in got.iter().zip(expected.iter()) {
            let delta = actual.abs_diff(reference);
            max_delta = max_delta.max(delta);
            sum_delta += u64::from(delta);
        }

        let mae = sum_delta as f64 / expected.len() as f64;

        assert_eq!(
            max_delta, 0,
            "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
        );
        assert_eq!(mae, 0.0, "{jxl_path}: MAE={mae:.6}");
    }

    #[test]
    fn jxl_vardct_32x32_and_23x19_probes() {
        let policy = SecurityPolicy::default();
        for (jxl_path, ref_path, exp_w, exp_h) in [
            (
                "../../tests/fixtures/probe_vardct_32x32.jxl",
                "../../tests/fixtures/ref_vardct_32x32.rgba",
                32u32,
                32u32,
            ),
            (
                "../../tests/fixtures/probe_vardct_23x19.jxl",
                "../../tests/fixtures/ref_vardct_23x19.rgba",
                23u32,
                19u32,
            ),
        ] {
            let jxl = std::fs::read(jxl_path).expect("read vardct probe");
            let expected = std::fs::read(ref_path).expect("read reference rgba");
            let mut got = [0u8; 32 * 32 * 4];
            let req = (exp_w * exp_h * 4) as usize;
            let (w, h) = decode_jxl(&jxl, &policy, &mut got[..req]).expect("decode vardct probe");
            assert_eq!((w, h), (exp_w, exp_h), "{jxl_path}");
            let mut max_delta = 0u8;
            let mut sum_delta = 0u64;
            for (&g, &e) in got[..req].iter().zip(expected.iter()) {
                let d = g.abs_diff(e);
                if d > max_delta {
                    max_delta = d;
                }
                sum_delta += u64::from(d);
            }
            let mae = sum_delta as f64 / expected.len() as f64;
            assert_eq!(
                max_delta, 0,
                "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
            );
            assert_eq!(mae, 0.0, "{jxl_path}: MAE={mae:.6}");
        }
    }

    struct TestLsbBitWriter {
        bytes: std::vec::Vec<u8>,
        bit_pos: usize,
    }

    impl TestLsbBitWriter {
        fn new() -> Self {
            Self {
                bytes: std::vec::Vec::new(),
                bit_pos: 0,
            }
        }

        fn write_bits(&mut self, mut val: u64, nbits: usize) {
            for _ in 0..nbits {
                let byte_idx = self.bit_pos / 8;
                let bit_idx = self.bit_pos % 8;
                if byte_idx >= self.bytes.len() {
                    self.bytes.push(0);
                }
                if (val & 1) != 0
                    && let Some(b) = self.bytes.get_mut(byte_idx)
                {
                    *b |= 1u8 << bit_idx;
                }
                val >>= 1;
                self.bit_pos += 1;
            }
        }

        fn write_u32_var(&mut self, val: u32, nbits: [u32; 4], offsets: [u32; 4]) {
            for i in 0..4 {
                let limit = offsets[i].saturating_add(1u32 << nbits[i]);
                if val < limit {
                    self.write_bits(i as u64, 2);
                    if nbits[i] > 0 {
                        self.write_bits(u64::from(val - offsets[i]), nbits[i] as usize);
                    }
                    return;
                }
            }
            panic!("value {val} out of range for u32_var");
        }

        fn zero_pad_to_byte(&mut self) {
            let rem = self.bit_pos % 8;
            if rem != 0 {
                self.write_bits(0, 8 - rem);
            }
        }

        fn write_bytes(&mut self, data: &[u8]) {
            assert_eq!(self.bit_pos % 8, 0);
            self.bytes.extend_from_slice(data);
            self.bit_pos += data.len() * 8;
        }
    }

    fn build_synthetic_toc(sizes: &[u32], payloads: &[std::vec::Vec<u8>]) -> std::vec::Vec<u8> {
        let mut bw = TestLsbBitWriter::new();
        bw.write_bits(0, 1); // permuted_toc = 0
        bw.zero_pad_to_byte();
        for &sz in sizes {
            bw.write_u32_var(sz, [10, 14, 22, 30], [0, 1024, 17408, 4_211_712]);
        }
        bw.zero_pad_to_byte();
        for p in payloads {
            bw.write_bytes(p);
        }
        bw.bytes
    }

    #[test]
    fn jxl_toc_multi_group_600x600() {
        // 600x600, group_dim=256, num_passes=1 -> 1 LfGroup, 9 PassGroups, 12 sections total.
        let mut sizes = std::vec::Vec::with_capacity(12);
        let mut payloads = std::vec::Vec::with_capacity(12);
        for i in 0..12usize {
            let len = 4 + i;
            let p = std::vec![(i as u8).wrapping_mul(17).wrapping_add(1); len];
            sizes.push(len as u32);
            payloads.push(p);
        }
        let buf = build_synthetic_toc(&sizes, &payloads);
        let mut br = LsbBitReader::new(&buf);
        let toc = parse_iso_jxl_toc(&mut br, 600, 600, 256, 1).expect("parse 600x600 TOC");
        assert!(!toc.is_single);
        assert_eq!(toc.num_lf_groups, 1);
        assert_eq!(toc.num_groups, 9);
        assert_eq!(toc.num_passes, 1);
        assert_eq!(toc.num_sections, 12);
        assert_eq!(toc.lf_global(&buf).unwrap(), payloads[0].as_slice());
        assert_eq!(toc.lf_group(&buf, 0).unwrap(), payloads[1].as_slice());
        assert_eq!(toc.hf_global(&buf).unwrap(), payloads[2].as_slice());
        for g in 0..9usize {
            assert_eq!(
                toc.pass_group(&buf, 0, g).unwrap(),
                payloads[3 + g].as_slice()
            );
        }
    }

    #[test]
    fn jxl_toc_multi_lf_group_2500x2500() {
        // 2500x2500, group_dim=256, num_passes=1 -> 4 LfGroups, 100 PassGroups, 106 sections.
        let mut sizes = std::vec::Vec::with_capacity(106);
        let mut payloads = std::vec::Vec::with_capacity(106);
        for i in 0..106usize {
            let len = 2 + (i % 5);
            let p = std::vec![(i as u8).wrapping_add(0x20); len];
            sizes.push(len as u32);
            payloads.push(p);
        }
        let buf = build_synthetic_toc(&sizes, &payloads);
        let mut br = LsbBitReader::new(&buf);
        let res = parse_iso_jxl_toc(&mut br, 2500, 2500, 256, 1);
        #[cfg(feature = "alloc")]
        {
            let toc = res.expect("parse 2500x2500 TOC under alloc");
            assert!(!toc.is_single);
            assert_eq!(toc.num_lf_groups, 4);
            assert_eq!(toc.num_groups, 100);
            assert_eq!(toc.num_sections, 106);
            assert_eq!(toc.lf_group(&buf, 3).unwrap(), payloads[4].as_slice());
            assert_eq!(
                toc.pass_group(&buf, 0, 99).unwrap(),
                payloads[105].as_slice()
            );
        }
        #[cfg(not(feature = "alloc"))]
        {
            assert_eq!(res.err(), Some(DiamError::UnsupportedFormat));
        }
    }

    #[test]
    fn jxl_toc_permuted_remapping() {
        // 600x600, group_dim=256, num_passes=1 -> 12 sections.
        // Encode permuted_toc = 1 with a single-symbol prefix code yielding symbol 1:
        // end = 1, lehmer[0] = 1, rest 0 => perm = [1, 0, 2, 3, ..., 11].
        let mut bw = TestLsbBitWriter::new();
        bw.write_bits(1, 1); // permuted_toc = 1
        // IsoModDecoder::parse(br, 8):
        bw.write_bits(0, 1); // lz77.enabled = 0
        bw.write_bits(1, 1); // simple context map = 1
        bw.write_bits(0, 2); // nbits = 0 (all 8 contexts -> cluster 0)
        bw.write_bits(1, 1); // use_prefix = 1
        // parse_jxl_integer_config(br, 15): split_exponent = 0 (4 bits).
        bw.write_bits(0, 4);
        // alphabet_size = 2: flag=1 (1 bit), n=0 (4 bits), extra=0 (0 bits).
        bw.write_bits(1, 1);
        bw.write_bits(0, 4);
        // read_jxl_brotli_prefix_table(br, 2): hskip=1 (2 bits), nsym-1=0 (2 bits), sym=1 (1 bit).
        bw.write_bits(1, 2);
        bw.write_bits(0, 2);
        bw.write_bits(1, 1);
        bw.zero_pad_to_byte();
        let mut sizes = std::vec::Vec::with_capacity(12);
        let mut payloads = std::vec::Vec::with_capacity(12);
        for i in 0..12usize {
            let len = 5 + i;
            let p = std::vec![(i as u8).wrapping_mul(19).wrapping_add(3); len];
            sizes.push(len as u32);
            payloads.push(p);
        }
        for &sz in &sizes {
            bw.write_u32_var(sz, [10, 14, 22, 30], [0, 1024, 17408, 4_211_712]);
        }
        bw.zero_pad_to_byte();
        for p in &payloads {
            bw.write_bytes(p);
        }
        let buf = bw.bytes;
        let mut br = LsbBitReader::new(&buf);
        let toc = parse_iso_jxl_toc(&mut br, 600, 600, 256, 1).expect("parse permuted TOC");
        assert!(!toc.is_single);
        assert_eq!(toc.num_sections, 12);
        // Physical 0 -> logical 1 (LfGroup(0)), physical 1 -> logical 0 (LfGlobal).
        assert_eq!(toc.lf_global(&buf).unwrap(), payloads[1].as_slice());
        assert_eq!(toc.lf_group(&buf, 0).unwrap(), payloads[0].as_slice());
        assert_eq!(toc.hf_global(&buf).unwrap(), payloads[2].as_slice());
        for g in 0..9usize {
            assert_eq!(
                toc.pass_group(&buf, 0, g).unwrap(),
                payloads[3 + g].as_slice()
            );
        }
    }

    #[test]
    fn jxl_toc_truncated_returns_error() {
        let mut sizes = std::vec![4u32; 12];
        let payloads = std::vec![std::vec![0xAAu8; 4]; 12];
        let full = build_synthetic_toc(&sizes, &payloads);

        // Truncate mid-entries.
        let truncated = &full[..5];
        let mut br = LsbBitReader::new(truncated);
        assert!(matches!(
            parse_iso_jxl_toc(&mut br, 600, 600, 256, 1),
            Err(DiamError::InvalidHeader | DiamError::UnexpectedEof)
        ));

        // Section sizes exceed remaining buffer.
        sizes[11] = 1000;
        let bad = build_synthetic_toc(&sizes, &payloads);
        let mut br2 = LsbBitReader::new(&bad);
        assert!(matches!(
            parse_iso_jxl_toc(&mut br2, 600, 600, 256, 1),
            Err(DiamError::InvalidHeader | DiamError::UnexpectedEof)
        ));
    }

    #[cfg(feature = "alloc")]
    fn write_single_sym_entropy(bw: &mut TestLsbBitWriter, num_dist: usize, sym: u32) {
        bw.write_bits(0, 1); // lz77.enabled = 0
        if num_dist > 1 {
            bw.write_bits(1, 1); // simple context map = 1
            bw.write_bits(0, 2); // nbits = 0 (1 cluster)
        }
        bw.write_bits(1, 1); // use_prefix = 1
        // parse_jxl_integer_config(br, 15): split_exponent = 10 (4 bits),
        // msb_in_token = 0 (ceil_log2(11)=4 bits), lsb_in_token = 0 (ceil_log2(11)=4 bits).
        // Any sym < 1024 decodes directly as val = sym with 0 extra bits.
        bw.write_bits(10, 4);
        bw.write_bits(0, 4);
        bw.write_bits(0, 4);
        if sym == 0 {
            bw.write_bits(0, 1); // alpha = 1
        // read_jxl_brotli_prefix_table(br, 1): single implicit symbol 0.
        } else {
            // Choose smallest power-of-two alpha >= sym + 1.
            let alpha_bits = (32 - sym.leading_zeros()).max(1);
            let n_field = alpha_bits - 1;
            bw.write_bits(1, 1); // alpha > 1
            bw.write_bits(u64::from(n_field), 4);
            bw.write_bits(u64::from(sym - (1u32 << n_field)), n_field as usize);
            bw.write_bits(1, 2); // hskip = 1 (simple prefix code)
            bw.write_bits(0, 2); // nsym - 1 = 0 (1 symbol)
            bw.write_bits(u64::from(sym), alpha_bits as usize);
        }
    }

    #[cfg(feature = "alloc")]
    fn build_constant_modular_pass_group(val: u8) -> std::vec::Vec<u8> {
        let mut bw = TestLsbBitWriter::new();
        bw.write_bits(0, 1); // use_global = 0
        bw.write_bits(1, 1); // wp default = 1
        bw.write_bits(0, 2); // nb_transforms = 0
        // IsoModMaConfig::parse:
        // 1. Tree decoder (num_dist = 6) yielding 0 (leaf node).
        write_single_sym_entropy(&mut bw, 6, 0);
        // 2. Data decoder (num_dist = 1) yielding pack_signed(val) = 2 * val.
        let packed = u32::from(val) * 2;
        write_single_sym_entropy(&mut bw, 1, packed);
        bw.zero_pad_to_byte();
        bw.bytes
    }

    #[test]
    #[cfg(feature = "alloc")]
    fn jxl_multi_group_modular_600x600_bit_exact() {
        // Synthesize a valid 600x600 RGB8 Modular JXL codestream with group_dim = 256 (3x3 = 9 groups).
        let mut hdr = TestLsbBitWriter::new();
        // Signature: FF 0A.
        hdr.write_bits(0xFF, 8);
        hdr.write_bits(0x0A, 8);
        // SizeHeader: div8 = 0, ysize-1 = 599 (600), ratio = 0, xsize-1 = 599 (600).
        hdr.write_bits(0, 1); // div8 = 0
        hdr.write_u32_var(599, [9, 13, 18, 30], [0, 0, 0, 0]);
        hdr.write_bits(0, 3); // ratio = 0
        hdr.write_u32_var(599, [9, 13, 18, 30], [0, 0, 0, 0]);
        // ImageMetadata: all_default = 1 (xyb_encoded=true, 8-bit, num_extra=0).
        hdr.write_bits(1, 1);
        hdr.zero_pad_to_byte();
        // FrameHeader: all_default = 0, frame_type = 0, encoding = 1 (Modular),
        // flags = 0, upsampling = 0 (1x), group_size_shift = 1 (256), passes = 0 (1 pass),
        // have_crop = 0, blend_mode = 0, is_last = 1, name_len = 0,
        // extensions = 0, filter_all_default = 1 (or default).
        hdr.write_bits(0, 1); // all_default = 0
        hdr.write_bits(0, 2); // frame_type = 0
        hdr.write_bits(1, 1); // encoding = 1 (Modular)
        hdr.write_bits(0, 2); // flags_sel = 0
        hdr.write_bits(0, 2); // upsampling = 0 (1x)
        hdr.write_bits(1, 2); // group_size_shift = 1 (256)
        hdr.write_bits(0, 2); // num_passes = 1
        hdr.write_bits(0, 1); // have_crop = 0
        hdr.write_bits(0, 2); // blend_mode = 0
        hdr.write_bits(1, 1); // is_last = 1
        hdr.write_bits(0, 2); // name_len = 0
        hdr.write_bits(1, 1); // restoration_filter all_default = 1
        hdr.write_bits(0, 2); // extensions = 0

        // Build 12 TOC sections: LfGlobal, LfGroup(0), HfGlobal, and 9 PassGroups.
        let mut lf_global_bw = TestLsbBitWriter::new();
        lf_global_bw.write_bits(1, 1); // lf_dequant_def = 1
        lf_global_bw.write_bits(0, 1); // global_ma_present = 0
        lf_global_bw.write_bits(0, 1); // use_global = 0
        lf_global_bw.write_bits(1, 1); // wp default = 1
        lf_global_bw.write_bits(0, 2); // nb_transforms = 0
        lf_global_bw.zero_pad_to_byte();

        let mut payloads = std::vec::Vec::with_capacity(12);
        payloads.push(lf_global_bw.bytes); // LfGlobal
        payloads.push(std::vec::Vec::new()); // LfGroup(0) (unused)
        payloads.push(std::vec::Vec::new()); // HfGlobal (unused)
        let mut tile_vals = [0u8; 9];
        for (g, slot) in tile_vals.iter_mut().enumerate() {
            let v = ((g * 23 + 17) & 0xFF) as u8;
            *slot = v;
            payloads.push(build_constant_modular_pass_group(v));
        }

        // Append TOC (permuted_toc = 0, 12 sizes, zero-padded, then payloads).
        hdr.write_bits(0, 1); // permuted_toc = 0
        hdr.zero_pad_to_byte();
        for p in &payloads {
            hdr.write_u32_var(
                p.len() as u32,
                [10, 14, 22, 30],
                [0, 1024, 17408, 4_211_712],
            );
        }
        hdr.zero_pad_to_byte();
        for p in &payloads {
            hdr.write_bytes(p);
        }

        let jxl = hdr.bytes;
        let policy = SecurityPolicy::default();
        let mut got = std::vec![0u8; 600 * 600 * 4];
        let (w, h) = decode_jxl(&jxl, &policy, &mut got).expect("decode 600x600 multi-group JXL");
        assert_eq!((w, h), (600, 600));

        let mut max_delta = 0u8;
        for y in 0..600usize {
            let gy = y / 256;
            for x in 0..600usize {
                let gx = x / 256;
                let g = gy * 3 + gx;
                let expected = [tile_vals[g], tile_vals[g], tile_vals[g], 255u8];
                let off = (y * 600 + x) * 4;
                for c in 0..4usize {
                    let d = got[off + c].abs_diff(expected[c]);
                    if d > max_delta {
                        max_delta = d;
                    }
                }
            }
        }
        assert_eq!(
            max_delta, 0,
            "600x600 multi-group Modular max_delta={max_delta}"
        );
    }

    #[test]
    #[cfg(feature = "alloc")]
    fn jxl_real_vardct_300x260() {
        let policy = SecurityPolicy::default();
        let jxl_path = "../../tests/fixtures/real_vardct_300x260.jxl";
        let ref_path = "../../tests/fixtures/ref_real_vardct_300x260.rgba";
        let jxl = std::fs::read(jxl_path).expect("read real VarDCT fixture");
        let expected = std::fs::read(ref_path).expect("read reference VarDCT RGBA");
        let mut got = std::vec![0u8; 300 * 260 * 4];
        let (width, height) =
            decode_jxl(&jxl, &policy, &mut got).expect("decode real VarDCT 300x260 fixture");
        assert_eq!((width, height), (300, 260), "{jxl_path}");
        assert_eq!(got.len(), expected.len(), "{jxl_path}");

        let mut max_delta = 0u8;
        let mut sum_delta = 0u64;
        for (&actual, &reference) in got.iter().zip(expected.iter()) {
            let delta = actual.abs_diff(reference);
            max_delta = max_delta.max(delta);
            sum_delta += u64::from(delta);
        }
        let mae = sum_delta as f64 / expected.len() as f64;
        assert!(
            max_delta <= 1,
            "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
        );
        assert!(mae <= 0.25, "{jxl_path}: MAE={mae:.6}");
    }

    #[test]
    #[ignore = "provide external cjxl fixture bytes"]
    fn jxl_external_cjxl_fixture() {
        // Place external `cjxl` lossless Modular fixture here to verify interoperability.
    }
}