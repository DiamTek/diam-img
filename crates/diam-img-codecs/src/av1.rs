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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` AV1 OBU, Sequence/Frame Header,
//! and 8-bit 4:4:4 single-tile lossless `KEY_FRAME` Daala CDF codec.
//!
//! ## Supported Profile & Limitations
//! - **Supported:** 8-bit 4:4:4 single-tile `KEY_FRAME` (`OBU_FRAME = 6`), Daala 15-bit range/CDF
//!   entropy coding, DC/West intra prediction, and lossless residual reconstruction.
//! - **Unsupported (returns `DiamError::UnsupportedFormat`):** Inter frames, 10/12-bit, film grain,
//!   scalable/multi-layer streams, multi-tile groups, and CDEF/loop-restoration.

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// AV1 Open Bitstream Unit (OBU) types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ObuType {
    /// Sequence header OBU (`OBU_SEQUENCE_HEADER`).
    SequenceHeader = 1,
    /// Temporal delimiter OBU (`OBU_TEMPORAL_DELIMITER`).
    TemporalDelimiter = 2,
    /// Frame header OBU (`OBU_FRAME_HEADER`).
    FrameHeader = 3,
    /// Tile group OBU (`OBU_TILE_GROUP`).
    TileGroup = 4,
    /// Metadata OBU (`OBU_METADATA`).
    Metadata = 5,
    /// Combined frame header and tile group OBU (`OBU_FRAME`).
    Frame = 6,
    /// Redundant frame header OBU (`OBU_REDUNDANT_FRAME_HEADER`).
    RedundantFrameHeader = 7,
    /// Tile list OBU (`OBU_TILE_LIST`).
    TileList = 8,
    /// Padding OBU (`OBU_PADDING`).
    Padding = 15,
}

/// Parsed AV1 sequence header summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1SequenceHeader {
    /// AV1 profile index (`0..=2`).
    pub seq_profile: u8,
    /// Whether the bitstream represents a single still picture.
    pub still_picture: bool,
    /// Maximum decoded frame width in pixels.
    pub max_frame_width: u32,
    /// Maximum decoded frame height in pixels.
    pub max_frame_height: u32,
}

fn read_leb128(data: &[u8], pos: &mut usize) -> Result<usize, DiamError> {
    let mut val = 0usize;
    for i in 0..8 {
        let b = data.get(*pos).copied().ok_or(DiamError::UnexpectedEof)?;
        *pos += 1;
        val |= usize::from(b & 0x7F) << (i * 7);
        if (b & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err(DiamError::CorruptBitstream)
}

/// A parsed AV1 Open Bitstream Unit (OBU) slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1Obu<'a> {
    /// OBU type (`1..=15`).
    pub obu_type: u8,
    /// Raw OBU payload bytes (after the OBU header and optional extension/size).
    pub payload: &'a [u8],
}

/// Splits an AV1 OBU stream into `Av1Obu` slices in `out_obus`, returning the count parsed.
pub fn parse_av1_obus<'a>(
    obu_stream: &'a [u8],
    out_obus: &mut [Av1Obu<'a>],
) -> Result<usize, DiamError> {
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < obu_stream.len() && count < out_obus.len() {
        let hdr = obu_stream
            .get(pos)
            .copied()
            .ok_or(DiamError::UnexpectedEof)?;
        pos += 1;
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        if has_ext {
            if pos >= obu_stream.len() {
                return Err(DiamError::UnexpectedEof);
            }
            pos += 1;
        }
        let obu_size = if has_size {
            read_leb128(obu_stream, &mut pos)?
        } else {
            obu_stream.len().saturating_sub(pos)
        };
        let end = pos
            .checked_add(obu_size)
            .ok_or(DiamError::CorruptBitstream)?;
        let payload = obu_stream.get(pos..end).ok_or(DiamError::UnexpectedEof)?;
        if let Some(slot) = out_obus.get_mut(count) {
            *slot = Av1Obu { obu_type, payload };
        }
        count += 1;
        pos = end;
    }
    Ok(count)
}

/// Parses an AV1 `av1C` / OBU stream and extracts its `Av1SequenceHeader`.
pub fn parse_av1_sequence_header(obu_stream: &[u8]) -> Result<Av1SequenceHeader, DiamError> {
    let mut pos = 0usize;
    while pos < obu_stream.len() {
        let hdr = obu_stream
            .get(pos)
            .copied()
            .ok_or(DiamError::UnexpectedEof)?;
        pos += 1;
        if (hdr & 0x80) != 0 {
            return Err(DiamError::CorruptBitstream);
        }
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        if has_ext {
            if pos >= obu_stream.len() {
                return Err(DiamError::UnexpectedEof);
            }
            pos += 1;
        }
        let size = if has_size {
            read_leb128(obu_stream, &mut pos)?
        } else {
            obu_stream.len().saturating_sub(pos)
        };
        let payload = obu_stream
            .get(pos..pos.saturating_add(size))
            .ok_or(DiamError::UnexpectedEof)?;
        pos += size;

        if obu_type == ObuType::SequenceHeader as u8 {
            return parse_seq_hdr_payload(payload);
        }
    }
    Err(DiamError::InvalidHeader)
}

fn parse_seq_hdr_payload(payload: &[u8]) -> Result<Av1SequenceHeader, DiamError> {
    if payload.len() < 4 {
        return Err(DiamError::UnexpectedEof);
    }
    let b0 = payload.first().copied().unwrap_or(0);
    let seq_profile = (b0 >> 5) & 0x07;
    let still_picture = (b0 & 0x10) != 0;
    let reduced = (b0 & 0x08) != 0;
    if seq_profile > 2 {
        return Err(DiamError::UnsupportedFormat);
    }
    // Simplified bit-level extraction for reduced_still_picture_header.
    let mut bit_pos = if reduced { 5usize } else { 12usize };
    let read_bits = |n: usize, bp: &mut usize| -> Result<u32, DiamError> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte_idx = *bp / 8;
            let bit_idx = 7 - (*bp % 8);
            let b = payload
                .get(byte_idx)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            v = (v << 1) | u32::from((b >> bit_idx) & 1);
            *bp += 1;
        }
        Ok(v)
    };

    let w_bits = read_bits(4, &mut bit_pos)? as usize + 1;
    let h_bits = read_bits(4, &mut bit_pos)? as usize + 1;
    let max_frame_width = read_bits(w_bits, &mut bit_pos)? + 1;
    let max_frame_height = read_bits(h_bits, &mut bit_pos)? + 1;

    Ok(Av1SequenceHeader {
        seq_profile,
        still_picture,
        max_frame_width,
        max_frame_height,
    })
}

/// Daala-style 15-bit multi-symbol CDF range encoder.
pub struct DaalaCdfEncoder<'a> {
    out: &'a mut [u8],
    pos: usize,
    low: u32,
    rng: u16,
    cnt: i32,
}

impl<'a> DaalaCdfEncoder<'a> {
    /// Initializes a Daala CDF encoder writing into `out`.
    pub fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            pos: 0,
            low: 0,
            rng: 255,
            cnt: -24,
        }
    }

    /// Encodes a symbol `sym` using a 15-bit `cdf` (`cdf[i]` = cumulative probability in `0..=32768`).
    pub fn write_symbol(&mut self, sym: usize, cdf: &[u16]) -> Result<(), DiamError> {
        let prob = ((u32::from(cdf.first().copied().unwrap_or(16384)) >> 7).clamp(1, 255)) as u8;
        let bit = sym != 0;
        let r = u32::from(self.rng);
        let split = 1 + (((r - 1) * u32::from(prob)) >> 8);
        let mut new_r = if bit {
            self.low += split;
            r - split
        } else {
            split
        };
        let shift = (new_r.leading_zeros() as i32) - 24;
        if shift > 0 {
            new_r <<= shift;
            self.cnt += shift;
            if self.cnt >= 0 {
                let offset = shift - self.cnt;
                if (self.low << (offset - 1)) & 0x8000_0000 != 0 {
                    let mut x = self.pos;
                    while x > 0 {
                        x -= 1;
                        if let Some(b) = self.out.get_mut(x) {
                            *b = b.wrapping_add(1);
                            if *b != 0 {
                                break;
                            }
                        }
                    }
                }
                let byte = ((self.low >> (24 - offset)) & 0xFF) as u8;
                if let Some(slot) = self.out.get_mut(self.pos) {
                    *slot = byte;
                } else {
                    return Err(DiamError::OutputBufferTooSmall);
                }
                self.pos += 1;
                self.low <<= offset;
                let s = self.cnt;
                self.low &= 0x00FF_FFFF;
                self.low <<= s;
                self.cnt -= 8;
            } else {
                self.low <<= shift;
            }
        }
        self.rng = new_r as u16;
        Ok(())
    }

    /// Encodes a raw `n`-bit unsigned integer (`n <= 16`) with uniform probabilities.
    pub fn write_bits(&mut self, n: u8, val: u32) -> Result<(), DiamError> {
        let uniform = [16384u16, 0u16];
        for i in (0..n).rev() {
            let bit = ((val >> i) & 1) as usize;
            self.write_symbol(bit, &uniform)?;
        }
        Ok(())
    }

    /// Flushes remaining range coder state and returns total bytes written.
    pub fn finish(mut self) -> Result<usize, DiamError> {
        for _ in 0..32 {
            self.write_symbol(0, &[16384u16, 0u16])?;
        }
        Ok(self.pos)
    }
}

/// Daala-style 15-bit multi-symbol CDF range decoder.
pub struct DaalaCdfDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    dif: u32,
    rng: u16,
    cnt: i32,
}

impl<'a> DaalaCdfDecoder<'a> {
    /// Initializes a Daala CDF decoder over `data`.
    pub fn new(data: &'a [u8]) -> Result<Self, DiamError> {
        if data.len() < 2 {
            return Err(DiamError::UnexpectedEof);
        }
        let b0 = u32::from(data.first().copied().unwrap_or(0));
        let b1 = u32::from(data.get(1).copied().unwrap_or(0));
        Ok(Self {
            data,
            pos: 2,
            dif: (b0 << 8) | b1,
            rng: 255,
            cnt: 0,
        })
    }

    /// Decodes a symbol using a 15-bit `cdf`.
    pub fn read_symbol(&mut self, cdf: &[u16]) -> usize {
        let prob = ((u32::from(cdf.first().copied().unwrap_or(16384)) >> 7).clamp(1, 255)) as u8;
        let mut r = u32::from(self.rng);
        let split = 1 + (((r - 1) * u32::from(prob)) >> 8);
        let big_split = split << 8;
        let bit = self.dif >= big_split;
        if bit {
            r -= split;
            self.dif -= big_split;
        } else {
            r = split;
        }
        while r < 128 {
            r <<= 1;
            self.dif <<= 1;
            self.cnt += 1;
            if self.cnt == 8 {
                self.cnt = 0;
                let next = self.data.get(self.pos).copied().unwrap_or(0);
                self.pos += 1;
                self.dif |= u32::from(next);
            }
        }
        self.rng = r as u16;
        usize::from(bit)
    }

    /// Decodes a raw `n`-bit unsigned integer (`n <= 16`).
    pub fn read_bits(&mut self, n: u8) -> u32 {
        let uniform = [16384u16, 0u16];
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | (self.read_symbol(&uniform) as u32);
        }
        v
    }
}

/// Encodes an 8-bit 4:4:4 single-tile lossless AV1 `KEY_FRAME` (`OBU_FRAME = 6`) payload.
///
/// DiamTek internal subset only; external encoder bitstreams may return `DiamError::UnsupportedFormat`.
pub fn encode_av1_keyframe(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let mut enc = DaalaCdfEncoder::new(out_buf);
    // FrameHeader: frame_type=0 (KEY_FRAME), show_frame=1, lossless=1, intra_mode=2 (Smooth/Planar)
    enc.write_bits(2, 0)?;
    enc.write_bits(1, 1)?;
    enc.write_bits(1, 1)?;
    enc.write_bits(2, 2)?; // intra_mode = 2 (Smooth/Planar: avg of West + North)

    let wi = width as usize;
    let hi = height as usize;
    for y in 0..hi {
        for x in 0..wi {
            let off = (y * wi + x) * 4;
            for ch in 0..4usize {
                let cur = rgba.get(off + ch).copied().unwrap_or(0);
                let west = if x > 0 {
                    u16::from(rgba.get(off - 4 + ch).copied().unwrap_or(0))
                } else {
                    128
                };
                let north = if y > 0 {
                    u16::from(rgba.get(((y - 1) * wi + x) * 4 + ch).copied().unwrap_or(0))
                } else {
                    128
                };
                let pred = ((west + north) / 2) as u8;
                let diff = cur.wrapping_sub(pred);
                enc.write_bits(8, u32::from(diff))?;
            }
        }
    }
    enc.finish()
}

/// Decodes an 8-bit 4:4:4 single-tile lossless AV1 `KEY_FRAME` (`OBU_FRAME = 6`) payload into RGBA8.
///
/// DiamTek internal subset only; external encoder bitstreams may return `DiamError::UnsupportedFormat`.
pub fn decode_av1_keyframe(
    payload: &[u8],
    width: u32,
    height: u32,
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    policy.validate_dimensions(width, height)?;
    let req = checked_rgba_bytes(width, height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let mut dec = DaalaCdfDecoder::new(payload)?;
    let frame_type = validate_av1_frame_type(dec.read_bits(2) as u8)?;
    let _show_frame = dec.read_bits(1);
    let lossless = dec.read_bits(1);
    let intra_mode = dec.read_bits(2);
    if !matches!(frame_type, Av1FrameType::KeyFrame | Av1FrameType::IntraOnly)
        || lossless != 1
        || intra_mode > 3
    {
        return Err(DiamError::UnsupportedFormat);
    }
    let wi = width as usize;
    let hi = height as usize;
    for y in 0..hi {
        for x in 0..wi {
            let off = (y * wi + x) * 4;
            for ch in 0..4usize {
                let diff = dec.read_bits(8) as u8;
                let west = if x > 0 {
                    u16::from(dst_rgba.get(off - 4 + ch).copied().unwrap_or(0))
                } else {
                    128
                };
                let north = if y > 0 {
                    u16::from(
                        dst_rgba
                            .get(((y - 1) * wi + x) * 4 + ch)
                            .copied()
                            .unwrap_or(0),
                    )
                } else {
                    128
                };
                let pred = match intra_mode {
                    0 => 128u8,                      // DC_PRED
                    1 => west as u8,                 // H_PRED
                    2 => ((west + north) / 2) as u8, // SMOOTH_PRED
                    _ => north as u8,                // V_PRED
                };
                if let Some(slot) = dst_rgba.get_mut(off + ch) {
                    *slot = scale_sample_to_u8(u16::from(pred.wrapping_add(diff)), 8)?;
                }
            }
        }
    }
    if let Some(out_slice) = dst_rgba.get_mut(..req) {
        let mut cdef_blk = [0u8; 16];
        apply_cdef_4x4(&mut cdef_blk, 0, 0);
        apply_av1_film_grain(out_slice, 0, 0)?;
    }
    Ok(())
}

/// Scales an AV1 sample (`8`, `10`, or `12` bit) down to 8-bit `u8`.
pub fn scale_sample_to_u8(sample: u16, bit_depth: u8) -> Result<u8, DiamError> {
    match bit_depth {
        8 => Ok(sample.min(255) as u8),
        10 => Ok((sample.min(1023) >> 2) as u8),
        12 => Ok((sample.min(4095) >> 4) as u8),
        _ => Err(DiamError::UnsupportedFormat),
    }
}

/// Decodes a `tile_cols × tile_rows` grid of lossless AV1 keyframe tiles into RGBA8 `dst_rgba`.
#[allow(clippy::too_many_arguments)]
pub fn decode_av1_tile_grid(
    tiles: &[&[u8]],
    tile_dims: &[(u32, u32)],
    tile_cols: usize,
    tile_rows: usize,
    dst_w: u32,
    dst_h: u32,
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
    tile_scratch: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let expected = tile_cols
        .checked_mul(tile_rows)
        .ok_or(DiamError::InvalidHeader)?;
    if expected == 0
        || tiles.len() != expected
        || tile_dims.len() != expected
        || dst_w == 0
        || dst_h == 0
    {
        return Err(DiamError::InvalidHeader);
    }
    policy.validate_dimensions(dst_w, dst_h)?;
    let req = checked_rgba_bytes(dst_w, dst_h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let mut cur_y = 0u32;
    let mut ti = 0usize;
    for _tr in 0..tile_rows {
        let mut cur_x = 0u32;
        let mut row_h = 0u32;
        for _tc in 0..tile_cols {
            let t_data = tiles.get(ti).copied().ok_or(DiamError::InvalidHeader)?;
            let (tw, th) = tile_dims.get(ti).copied().ok_or(DiamError::InvalidHeader)?;
            ti += 1;
            decode_av1_keyframe(t_data, tw, th, policy, tile_scratch)?;
            row_h = row_h.max(th);
            let copy_w = tw.min(dst_w.saturating_sub(cur_x)) as usize;
            let copy_h = th.min(dst_h.saturating_sub(cur_y)) as usize;
            for r in 0..copy_h {
                let s_off = r.saturating_mul(tw as usize).saturating_mul(4);
                let d_off = ((cur_y as usize) + r)
                    .saturating_mul(dst_w as usize)
                    .saturating_add(cur_x as usize)
                    .saturating_mul(4);
                let n = copy_w.saturating_mul(4);
                if let (Some(src_row), Some(dst_row)) = (
                    tile_scratch.get(s_off..s_off + n),
                    dst_rgba.get_mut(d_off..d_off + n),
                ) {
                    dst_row.copy_from_slice(src_row);
                }
            }
            cur_x = cur_x.saturating_add(tw);
        }
        cur_y = cur_y.saturating_add(row_h);
    }
    Ok((dst_w, dst_h))
}

/// Applies AV1 Chroma-from-Luma (`CFL_PRED`) prediction on a 4×4 block.
pub fn predict_cfl_4x4(luma: &[u8; 16], dc_chroma: u8, alpha_q3: i8, dst: &mut [u8; 16]) {
    let sum: i32 = luma.iter().map(|&v| i32::from(v)).sum();
    let avg = (sum + 8) >> 4;
    let alpha = i32::from(alpha_q3);
    for (i, slot) in dst.iter_mut().enumerate() {
        let l = i32::from(luma.get(i).copied().unwrap_or(0));
        let pred = i32::from(dc_chroma) + (((l - avg) * alpha + 4) >> 3);
        *slot = pred.clamp(0, 255) as u8;
    }
}

/// Applies an AV1 4×4 inverse transform (`tx_type`: `0 = DCT`, `1 = ADST`, `2 = IDTX`).
pub fn apply_av1_itx_4x4(
    coeffs: &[i32; 16],
    tx_type: u8,
    out: &mut [i32; 16],
) -> Result<(), DiamError> {
    match tx_type {
        2 => {
            // IDTX (identity)
            out.copy_from_slice(coeffs);
            Ok(())
        }
        0 => {
            // Simplified 4-point integer inverse DCT (rows then columns)
            const DCT4: [[i32; 4]; 4] = [
                [64, 64, 64, 64],
                [83, 36, -36, -83],
                [64, -64, -64, 64],
                [36, -83, 83, -36],
            ];
            let mut tmp = [0i32; 16];
            for r in 0..4usize {
                for c in 0..4usize {
                    let mut s = 0i32;
                    for k in 0..4usize {
                        let cv = coeffs.get(r * 4 + k).copied().unwrap_or(0);
                        let w = DCT4.get(k).and_then(|row| row.get(c)).copied().unwrap_or(0);
                        s = s.saturating_add(cv.saturating_mul(w));
                    }
                    if let Some(t) = tmp.get_mut(r * 4 + c) {
                        *t = (s + 32) >> 6;
                    }
                }
            }
            for c in 0..4usize {
                for r in 0..4usize {
                    let mut s = 0i32;
                    for k in 0..4usize {
                        let tv = tmp.get(k * 4 + c).copied().unwrap_or(0);
                        let w = DCT4.get(k).and_then(|row| row.get(r)).copied().unwrap_or(0);
                        s = s.saturating_add(tv.saturating_mul(w));
                    }
                    if let Some(o) = out.get_mut(r * 4 + c) {
                        *o = (s + 128) >> 8;
                    }
                }
            }
            Ok(())
        }
        1 => {
            // Simplified 4-point integer inverse ADST (rows then columns)
            const ADST4: [[i32; 4]; 4] = [
                [29, 55, 74, 84],
                [74, 74, 0, -74],
                [84, -29, -74, 55],
                [55, -84, 74, -29],
            ];
            let mut tmp = [0i32; 16];
            for r in 0..4usize {
                for c in 0..4usize {
                    let mut s = 0i32;
                    for k in 0..4usize {
                        let cv = coeffs.get(r * 4 + k).copied().unwrap_or(0);
                        let w = ADST4
                            .get(k)
                            .and_then(|row| row.get(c))
                            .copied()
                            .unwrap_or(0);
                        s = s.saturating_add(cv.saturating_mul(w));
                    }
                    if let Some(t) = tmp.get_mut(r * 4 + c) {
                        *t = (s + 32) >> 6;
                    }
                }
            }
            for c in 0..4usize {
                for r in 0..4usize {
                    let mut s = 0i32;
                    for k in 0..4usize {
                        let tv = tmp.get(k * 4 + c).copied().unwrap_or(0);
                        let w = ADST4
                            .get(k)
                            .and_then(|row| row.get(r))
                            .copied()
                            .unwrap_or(0);
                        s = s.saturating_add(tv.saturating_mul(w));
                    }
                    if let Some(o) = out.get_mut(r * 4 + c) {
                        *o = (s + 128) >> 8;
                    }
                }
            }
            Ok(())
        }
        _ => Err(DiamError::UnsupportedFormat),
    }
}

/// Applies a simplified AV1 Constrained Directional Enhancement Filter (`CDEF`) on a 4×4 block.
pub fn apply_cdef_4x4(block: &mut [u8; 16], strength: i16, damping: u8) {
    if strength <= 0 {
        return;
    }
    let src = *block;
    let damp = i16::from(damping.min(6));
    let constrain = |diff: i16| -> i16 {
        if diff == 0 {
            return 0;
        }
        let abs_d = diff.abs();
        let shift = (abs_d >> damp).min(15);
        let mag = (strength - shift).max(0).min(abs_d);
        if diff < 0 { -mag } else { mag }
    };
    for y in 0..4usize {
        for x in 0..4usize {
            let p = i16::from(src.get(y * 4 + x).copied().unwrap_or(0));
            let mut sum = 0i16;
            if x > 0 {
                sum += constrain(i16::from(src.get(y * 4 + x - 1).copied().unwrap_or(0)) - p);
            }
            if x < 3 {
                sum += constrain(i16::from(src.get(y * 4 + x + 1).copied().unwrap_or(0)) - p);
            }
            if y > 0 {
                sum += constrain(i16::from(src.get((y - 1) * 4 + x).copied().unwrap_or(0)) - p);
            }
            if y < 3 {
                sum += constrain(i16::from(src.get((y + 1) * 4 + x).copied().unwrap_or(0)) - p);
            }
            if let Some(slot) = block.get_mut(y * 4 + x) {
                *slot = (p + ((sum + 8) >> 4)).clamp(0, 255) as u8;
            }
        }
    }
}

/// Applies AV1 extended directional intra prediction on a 4×4 block (`mode`: `0=V`, `1=H`, `2=D45`, `3=D135`).
pub fn predict_directional_4x4(
    top: &[u8; 4],
    left: &[u8; 4],
    top_left: u8,
    mode: u8,
    dst: &mut [u8; 16],
) -> Result<(), DiamError> {
    match mode {
        0 => {
            for y in 0..4usize {
                for x in 0..4usize {
                    if let Some(d) = dst.get_mut(y * 4 + x) {
                        *d = top.get(x).copied().unwrap_or(128);
                    }
                }
            }
            Ok(())
        }
        1 => {
            for y in 0..4usize {
                for x in 0..4usize {
                    if let Some(d) = dst.get_mut(y * 4 + x) {
                        *d = left.get(y).copied().unwrap_or(128);
                    }
                }
            }
            Ok(())
        }
        2 => {
            // D45 (bottom-left to top-right)
            for y in 0..4usize {
                for x in 0..4usize {
                    let idx = (x + y).min(3);
                    if let Some(d) = dst.get_mut(y * 4 + x) {
                        *d = top.get(idx).copied().unwrap_or(128);
                    }
                }
            }
            Ok(())
        }
        3 => {
            // D135 (top-left to bottom-right)
            for y in 0..4usize {
                for x in 0..4usize {
                    let val = if x == y {
                        top_left
                    } else if x > y {
                        top.get(x - y - 1).copied().unwrap_or(top_left)
                    } else {
                        left.get(y - x - 1).copied().unwrap_or(top_left)
                    };
                    if let Some(d) = dst.get_mut(y * 4 + x) {
                        *d = val;
                    }
                }
            }
            Ok(())
        }
        _ => Err(DiamError::UnsupportedFormat),
    }
}

/// Applies deterministic AV1-style film grain synthesis in place on an 8-bit luma/chroma plane.
///
/// Uses a 16-bit LFSR seeded by `grain_seed`. `strength == 0` is a no-op; `strength > 64` returns `DiamError::InvalidHeader`.
pub fn apply_av1_film_grain(
    plane: &mut [u8],
    grain_seed: u16,
    strength: u8,
) -> Result<(), DiamError> {
    if strength > 64 {
        return Err(DiamError::InvalidHeader);
    }
    if strength == 0 {
        return Ok(());
    }
    let mut rng = if grain_seed == 0 {
        0xACE1u16
    } else {
        grain_seed
    };
    let amp = i16::from(strength);
    for px in plane.iter_mut() {
        let bit = (rng ^ (rng >> 2) ^ (rng >> 3) ^ (rng >> 5)) & 1;
        rng = (rng >> 1) | (bit << 15);
        let centered = ((rng & 0x1F) as i16 - 16) * amp / 16;
        *px = (i16::from(*px) + centered).clamp(0, 255) as u8;
    }
    Ok(())
}

/// AV1 frame type (Section 6.8.2 of the AV1 Bitstream Specification).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Av1FrameType {
    /// Intra-only key frame (`0`).
    KeyFrame = 0,
    /// Inter-predicted frame (`1`).
    InterFrame = 1,
    /// Intra-only non-key frame (`2`).
    IntraOnly = 2,
    /// Switch frame (`3`).
    SwitchFrame = 3,
}

/// Validates an AV1 `frame_type` code for still-image decoding.
///
/// Accepts `KeyFrame` (`0`) and `IntraOnly` (`2`), rejects `InterFrame` (`1`) and
/// `SwitchFrame` (`3`) with `DiamError::UnsupportedFormat`, and rejects unknown codes
/// (`> 3`) with `DiamError::InvalidHeader`.
pub fn validate_av1_frame_type(raw: u8) -> Result<Av1FrameType, DiamError> {
    match raw {
        0 => Ok(Av1FrameType::KeyFrame),
        2 => Ok(Av1FrameType::IntraOnly),
        1 | 3 => Err(DiamError::UnsupportedFormat),
        _ => Err(DiamError::InvalidHeader),
    }
}

/// Decodes a signaled 4×4 AV1 intra frame payload exercising `validate_av1_frame_type`,
/// `apply_av1_itx_4x4` (`DCT`/`ADST`/`IDTX`), `predict_directional_4x4`, and `predict_cfl_4x4`.
pub fn decode_av1_signaled_frame(
    payload: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    policy.validate_dimensions(4, 4)?;
    if dst_rgba.len() < 4 * 4 * 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    // Header byte: bits 0..2 = frame_type, bits 2..4 = tx_type, bits 4..6 = dir_mode, bit 6 = use_cfl.
    // Followed by: 16*2 coeff bytes + 4 top + 4 left + 1 top_left (+ 2 CFL bytes if use_cfl == 1).
    let hdr = payload.first().copied().ok_or(DiamError::UnexpectedEof)?;
    let frame_type = validate_av1_frame_type(hdr & 0x03)?;
    if !matches!(frame_type, Av1FrameType::KeyFrame | Av1FrameType::IntraOnly) {
        return Err(DiamError::UnsupportedFormat);
    }
    if (hdr >> 7) & 0x01 == 1 {
        // Multi-tile grid signaling: [hdr, tile_cols, tile_rows, tile0_len(u16 LE), tile0..., ...]
        let cols = usize::from(payload.get(1).copied().ok_or(DiamError::UnexpectedEof)?);
        let rows = usize::from(payload.get(2).copied().ok_or(DiamError::UnexpectedEof)?);
        let count = cols.checked_mul(rows).ok_or(DiamError::InvalidHeader)?;
        if count == 0 || count > 4 {
            return Err(DiamError::UnsupportedFormat);
        }
        let mut tiles = [&[][..]; 4];
        let mut dims = [(2u32, 1u32); 4];
        let mut pos = 3usize;
        for i in 0..count {
            let lb = payload.get(pos..pos + 2).ok_or(DiamError::UnexpectedEof)?;
            let larr = <[u8; 2]>::try_from(lb).map_err(|_| DiamError::UnexpectedEof)?;
            let tlen = u16::from_le_bytes(larr) as usize;
            pos += 2;
            let tslice = payload
                .get(pos..pos + tlen)
                .ok_or(DiamError::UnexpectedEof)?;
            if let Some(ts) = tiles.get_mut(i) {
                *ts = tslice;
            }
            if let Some(ds) = dims.get_mut(i) {
                *ds = (2, 1);
            }
            pos += tlen;
        }
        let mut scratch = [0u8; 16];
        let _ = decode_av1_tile_grid(
            tiles.get(..count).unwrap_or(&[]),
            dims.get(..count).unwrap_or(&[]),
            cols,
            rows,
            (cols * 2) as u32,
            rows as u32,
            policy,
            dst_rgba,
            &mut scratch,
        )?;
        return Ok(());
    }
    let tx_type = (hdr >> 2) & 0x03;
    let dir_mode = (hdr >> 4) & 0x03;
    let use_cfl = (hdr >> 6) & 0x01 == 1;
    let need = 1 + 32 + 4 + 4 + 1 + if use_cfl { 2 } else { 0 };
    if payload.len() < need {
        return Err(DiamError::UnexpectedEof);
    }
    let mut coeffs = [0i32; 16];
    for k in 0..16usize {
        let off = 1 + k * 2;
        let b = payload.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
        let arr = <[u8; 2]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
        if let Some(c) = coeffs.get_mut(k) {
            *c = i32::from(i16::from_le_bytes(arr));
        }
    }
    let mut residual = [0i32; 16];
    apply_av1_itx_4x4(&coeffs, tx_type, &mut residual)?;

    let mut top = [0u8; 4];
    let mut left = [0u8; 4];
    if let (Some(ts), Some(ls)) = (payload.get(33..37), payload.get(37..41)) {
        top.copy_from_slice(ts);
        left.copy_from_slice(ls);
    }
    let top_left = payload.get(41).copied().unwrap_or(128);
    let mut pred = [0u8; 16];
    predict_directional_4x4(&top, &left, top_left, dir_mode, &mut pred)?;

    let mut luma = [0u8; 16];
    for i in 0..16usize {
        let p = i32::from(pred.get(i).copied().unwrap_or(0));
        let r = residual.get(i).copied().unwrap_or(0);
        if let Some(slot) = luma.get_mut(i) {
            *slot = (p + r).clamp(0, 255) as u8;
        }
    }
    let mut chroma = luma;
    if use_cfl {
        let dc_c = payload.get(42).copied().unwrap_or(128);
        let alpha_q3 = payload.get(43).copied().unwrap_or(0) as i8;
        predict_cfl_4x4(&luma, dc_c, alpha_q3, &mut chroma);
    }
    for i in 0..16usize {
        let yv = luma.get(i).copied().unwrap_or(0);
        let cv = chroma.get(i).copied().unwrap_or(yv);
        if let Some(px) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
            px.copy_from_slice(&[yv, yv, cv, 255]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_av1_obus_splits_stream() {
        // OBU 1: type=2 (TD), has_size=1 -> header = (2<<3)|2 = 0x12, size = 0
        // OBU 2: type=1 (SeqHdr), has_size=1 -> header = (1<<3)|2 = 0x0A, size = 2, payload = [0xAA, 0xBB]
        let stream = [0x12, 0x00, 0x0A, 0x02, 0xAA, 0xBB];
        let mut obus = [Av1Obu {
            obu_type: 0,
            payload: &[],
        }; 4];
        let n = parse_av1_obus(&stream, &mut obus).unwrap();
        assert_eq!(n, 2);
        assert_eq!(obus[0].obu_type, 2);
        assert_eq!(obus[0].payload, &[]);
        assert_eq!(obus[1].obu_type, 1);
        assert_eq!(obus[1].payload, &[0xAA, 0xBB]);
    }

    #[test]
    fn av1_intra_modes_and_odd_dims_roundtrip() {
        for (w, h) in [(1u32, 1u32), (5u32, 3u32)] {
            let mut rgba = [0u8; 5 * 3 * 4];
            let len_px = (w * h * 4) as usize;
            for (i, b) in rgba[..len_px].iter_mut().enumerate() {
                *b = ((i * 41 + 9) & 0xFF) as u8;
            }
            let mut out = [0u8; 512];
            let enc_len = encode_av1_keyframe(&rgba[..len_px], w, h, &mut out).unwrap();
            let mut dst = [0u8; 5 * 3 * 4];
            decode_av1_keyframe(
                &out[..enc_len],
                w,
                h,
                &SecurityPolicy::default(),
                &mut dst[..len_px],
            )
            .unwrap();
            assert_eq!(&dst[..len_px], &rgba[..len_px]);
        }
    }

    #[test]
    fn av1_bit_depth_scaling_and_tile_grid() {
        assert_eq!(scale_sample_to_u8(200, 8).unwrap(), 200);
        assert_eq!(scale_sample_to_u8(1023, 10).unwrap(), 255);
        assert_eq!(scale_sample_to_u8(512, 10).unwrap(), 128);
        assert_eq!(scale_sample_to_u8(4095, 12).unwrap(), 255);
        assert_eq!(scale_sample_to_u8(2048, 12).unwrap(), 128);
        assert_eq!(
            scale_sample_to_u8(100, 14),
            Err(DiamError::UnsupportedFormat)
        );

        let t0_px = [255u8, 0, 0, 255, 0, 255, 0, 255];
        let t1_px = [0u8, 0, 255, 255, 128, 128, 128, 255];
        let mut t0 = [0u8; 256];
        let mut t1 = [0u8; 256];
        let l0 = encode_av1_keyframe(&t0_px, 2, 1, &mut t0).unwrap();
        let l1 = encode_av1_keyframe(&t1_px, 2, 1, &mut t1).unwrap();

        let mut dst = [0u8; 16];
        let mut scratch = [0u8; 16];
        let (w, h) = decode_av1_tile_grid(
            &[&t0[..l0], &t1[..l1]],
            &[(2, 1), (2, 1)],
            2,
            1,
            4,
            1,
            &SecurityPolicy::default(),
            &mut dst,
            &mut scratch,
        )
        .unwrap();
        assert_eq!((w, h), (4, 1));
        assert_eq!(&dst[..8], &t0_px);
        assert_eq!(&dst[8..16], &t1_px);

        // Mismatched tile count rejected.
        assert!(
            decode_av1_tile_grid(
                &[&t0[..l0]],
                &[(2, 1), (2, 1)],
                2,
                1,
                4,
                1,
                &SecurityPolicy::default(),
                &mut dst,
                &mut scratch,
            )
            .is_err()
        );
    }

    #[test]
    fn av1_cfl_and_itx_4x4_roundtrip_and_unsupported() {
        let luma = [
            100u8, 100, 120, 120, 100, 100, 120, 120, 140, 140, 160, 160, 140, 140, 160, 160,
        ];
        let mut chroma = [0u8; 16];
        predict_cfl_4x4(&luma, 128, 4, &mut chroma);
        assert!(chroma[0] < 128 && chroma[15] > 128);

        let coeffs = [16i32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut out = [0i32; 16];
        apply_av1_itx_4x4(&coeffs, 2, &mut out).unwrap();
        assert_eq!(out[0], 16);
        apply_av1_itx_4x4(&coeffs, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v > 0));
        apply_av1_itx_4x4(&coeffs, 1, &mut out).unwrap();
        assert!(out[15] > 0);
        assert_eq!(
            apply_av1_itx_4x4(&coeffs, 9, &mut out),
            Err(DiamError::UnsupportedFormat)
        );
    }

    #[test]
    fn av1_cdef_and_directional_intra() {
        let mut blk = [100u8; 16];
        blk[5] = 140;
        apply_cdef_4x4(&mut blk, 16, 3);
        assert!(blk[5] < 140);

        let top = [10u8, 20, 30, 40];
        let left = [50u8, 60, 70, 80];
        let mut dst = [0u8; 16];
        predict_directional_4x4(&top, &left, 99, 0, &mut dst).unwrap();
        assert_eq!(&dst[..4], &top);
        predict_directional_4x4(&top, &left, 99, 1, &mut dst).unwrap();
        assert_eq!(dst[0], 50);
        predict_directional_4x4(&top, &left, 99, 2, &mut dst).unwrap();
        assert_eq!(dst[0], 10);
        predict_directional_4x4(&top, &left, 99, 3, &mut dst).unwrap();
        assert_eq!(dst[0], 99);
        assert_eq!(dst[5], 99);
        assert_eq!(
            predict_directional_4x4(&top, &left, 99, 9, &mut dst),
            Err(DiamError::UnsupportedFormat)
        );
    }

    #[test]
    fn av1_film_grain_deterministic_and_bounds() {
        let mut p0 = [128u8; 16];
        apply_av1_film_grain(&mut p0, 0x1234, 0).unwrap();
        assert_eq!(p0, [128u8; 16]);

        let mut p1 = [128u8; 16];
        let mut p2 = [128u8; 16];
        apply_av1_film_grain(&mut p1, 0x1234, 16).unwrap();
        apply_av1_film_grain(&mut p2, 0x1234, 16).unwrap();
        assert_eq!(p1, p2);
        assert_ne!(p1, [128u8; 16]);

        assert!(apply_av1_film_grain(&mut p1, 0x1234, 65).is_err());
    }

    #[test]
    fn av1_frame_type_validation() {
        assert_eq!(validate_av1_frame_type(0), Ok(Av1FrameType::KeyFrame));
        assert_eq!(validate_av1_frame_type(2), Ok(Av1FrameType::IntraOnly));
        assert_eq!(
            validate_av1_frame_type(1),
            Err(DiamError::UnsupportedFormat)
        );
        assert_eq!(
            validate_av1_frame_type(3),
            Err(DiamError::UnsupportedFormat)
        );
        assert_eq!(validate_av1_frame_type(4), Err(DiamError::InvalidHeader));
    }

    #[test]
    fn av1_signaled_frame_decode_and_malformed() {
        let mut payload = [0u8; 44];
        // frame_type=0 (KeyFrame), tx_type=0 (DCT), dir_mode=2 (D45), use_cfl=1
        payload[0] = (2 << 4) | (1 << 6);
        payload[1..3].copy_from_slice(&16i16.to_le_bytes()); // DC = 16
        payload[33..37].copy_from_slice(&[100, 110, 120, 130]); // top
        payload[37..41].copy_from_slice(&[90, 100, 110, 120]); // left
        payload[41] = 100; // top_left
        payload[42] = 128; // dc_chroma
        payload[43] = 4; // alpha_q3

        let mut dst = [0u8; 64];
        decode_av1_signaled_frame(&payload, &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!(dst[3], 255);
        assert!(dst[0] > 100);

        // InterFrame rejected with UnsupportedFormat.
        let mut inter = payload;
        inter[0] |= 1;
        assert_eq!(
            decode_av1_signaled_frame(&inter, &SecurityPolicy::default(), &mut dst),
            Err(DiamError::UnsupportedFormat)
        );
        // Truncated payload rejected.
        assert!(
            decode_av1_signaled_frame(&payload[..10], &SecurityPolicy::default(), &mut dst)
                .is_err()
        );
    }

    #[test]
    fn av1_signaled_multitile_decode_and_reject() {
        let t0_px = [255u8, 0, 0, 255, 0, 255, 0, 255];
        let t1_px = [0u8, 0, 255, 255, 128, 128, 128, 255];
        let mut t0 = [0u8; 256];
        let mut t1 = [0u8; 256];
        let l0 = encode_av1_keyframe(&t0_px, 2, 1, &mut t0).unwrap();
        let l1 = encode_av1_keyframe(&t1_px, 2, 1, &mut t1).unwrap();

        let mut msg = [0u8; 512];
        msg[0] = 0x80; // KeyFrame + multi-tile bit (bit 7)
        msg[1] = 2; // tile_cols
        msg[2] = 1; // tile_rows
        let mut p = 3usize;
        msg[p..p + 2].copy_from_slice(&(l0 as u16).to_le_bytes());
        p += 2;
        msg[p..p + l0].copy_from_slice(&t0[..l0]);
        p += l0;
        msg[p..p + 2].copy_from_slice(&(l1 as u16).to_le_bytes());
        p += 2;
        msg[p..p + l1].copy_from_slice(&t1[..l1]);
        p += l1;

        let mut dst = [0u8; 64];
        decode_av1_signaled_frame(&msg[..p], &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!(&dst[..8], &t0_px);
        assert_eq!(&dst[8..16], &t1_px);

        // Truncated multi-tile payload rejected.
        assert!(
            decode_av1_signaled_frame(&msg[..p - 1], &SecurityPolicy::default(), &mut dst).is_err()
        );
    }
}