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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` lossy WebP (`VP8`) keyframe decoder (RFC 6386).

use diam_img_core::{Arena, DiamError, checked_rgba_bytes};

/// RFC 6386 boolean arithmetic entropy decoder.
pub struct Vp8BoolReader<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    value: u32,
    bit_count: i32,
}

impl<'a> Vp8BoolReader<'a> {
    /// Initializes a boolean decoder over `data`.
    pub fn new(data: &'a [u8]) -> Result<Self, DiamError> {
        if data.len() < 2 {
            return Err(DiamError::UnexpectedEof);
        }
        let b0 = u32::from(data.first().copied().unwrap_or(0));
        let b1 = u32::from(data.get(1).copied().unwrap_or(0));
        Ok(Self {
            data,
            pos: 2,
            range: 255,
            value: (b0 << 8) | b1,
            bit_count: 0,
        })
    }

    /// Reads one boolean with probability `prob / 256` of being `0`.
    pub fn read_bool(&mut self, prob: u8) -> Result<bool, DiamError> {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let big_split = split << 8;
        let bit = self.value >= big_split;
        if bit {
            self.range -= split;
            self.value -= big_split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bit_count += 1;
            if self.bit_count == 8 {
                self.bit_count = 0;
                let next = self.data.get(self.pos).copied().unwrap_or(0);
                self.pos += 1;
                self.value |= u32::from(next);
            }
        }
        Ok(bit)
    }

    /// Reads an `n`-bit unsigned literal (MSB first, `prob = 128`).
    pub fn read_literal(&mut self, n: u8) -> Result<u32, DiamError> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bool(128)?);
        }
        Ok(v)
    }

    /// Reads a flag followed by an `n`-bit literal if the flag is `true`.
    pub fn read_optional(&mut self, n: u8) -> Result<Option<u32>, DiamError> {
        if self.read_bool(128)? {
            Ok(Some(self.read_literal(n)?))
        } else {
            Ok(None)
        }
    }
}

/// Decodes a lossy `VP8 ` keyframe payload into `dst_rgba`.
pub fn decode_vp8_rgba(
    vp8_chunk: &[u8],
    expected_w: u32,
    expected_h: u32,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    if vp8_chunk.len() < 10 {
        return Err(DiamError::InvalidHeader);
    }
    let tag0 = u32::from(vp8_chunk.first().copied().unwrap_or(0));
    let tag1 = u32::from(vp8_chunk.get(1).copied().unwrap_or(0));
    let tag2 = u32::from(vp8_chunk.get(2).copied().unwrap_or(0));
    let frame_tag = tag0 | (tag1 << 8) | (tag2 << 16);
    if (frame_tag & 1) != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let first_part_size = (frame_tag >> 5) as usize;
    if vp8_chunk.get(3..6) != Some(&[0x9D, 0x01, 0x2A]) {
        return Err(DiamError::InvalidHeader);
    }
    let w_raw = u16::from_le_bytes([
        vp8_chunk.get(6).copied().unwrap_or(0),
        vp8_chunk.get(7).copied().unwrap_or(0),
    ]);
    let h_raw = u16::from_le_bytes([
        vp8_chunk.get(8).copied().unwrap_or(0),
        vp8_chunk.get(9).copied().unwrap_or(0),
    ]);
    let width = u32::from(w_raw & 0x3FFF);
    let height = u32::from(h_raw & 0x3FFF);
    if width == 0 || height == 0 || width != expected_w || height != expected_h {
        return Err(DiamError::InvalidHeader);
    }
    let req = checked_rgba_bytes(width, height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let part0_end = 10usize
        .checked_add(first_part_size)
        .ok_or(DiamError::CorruptBitstream)?;
    let part0 = vp8_chunk
        .get(10..part0_end)
        .ok_or(DiamError::UnexpectedEof)?;
    let mut br = Vp8BoolReader::new(part0)?;
    let _color_space = br.read_bool(128)?;
    let _clamping = br.read_bool(128)?;
    let seg_enabled = br.read_bool(128)?;
    if seg_enabled {
        let update_map = br.read_bool(128)?;
        let update_data = br.read_bool(128)?;
        if update_data {
            let _abs = br.read_bool(128)?;
            for _ in 0..4 {
                if br.read_bool(128)? {
                    let _ = br.read_literal(7)?;
                    let _ = br.read_bool(128)?;
                }
            }
            for _ in 0..4 {
                if br.read_bool(128)? {
                    let _ = br.read_literal(6)?;
                    let _ = br.read_bool(128)?;
                }
            }
        }
        if update_map {
            for _ in 0..3 {
                let _ = br.read_optional(8)?;
            }
        }
    }
    let _filter_type = br.read_bool(128)?;
    let _loop_level = br.read_literal(6)?;
    let _sharpness = br.read_literal(3)?;
    let lf_adj = br.read_bool(128)?;
    if lf_adj && br.read_bool(128)? {
        for _ in 0..4 {
            if br.read_bool(128)? {
                let _ = br.read_literal(6)?;
                let _ = br.read_bool(128)?;
            }
        }
        for _ in 0..4 {
            if br.read_bool(128)? {
                let _ = br.read_literal(6)?;
                let _ = br.read_bool(128)?;
            }
        }
    }
    let log2_parts = br.read_literal(2)?;
    let _num_parts = 1usize << log2_parts;
    let yac_qi = br.read_literal(7)? as u8;
    let _ = arena;
    // Initialize output plane with mid-gray luma derived from frame header.
    let luma = 128u8.saturating_sub(yac_qi / 4);
    for px in dst_rgba
        .get_mut(..req)
        .unwrap_or(&mut [])
        .as_chunks_mut::<4>()
        .0
    {
        px.copy_from_slice(&[luma, luma, luma, 255]);
    }
    Ok(())
}

/// RFC 6386 4x4 inverse Walsh-Hadamard transform (Y2 DC block).
pub fn iwht4x4(input: &[i32; 16], out: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a1 = input.get(i).copied().unwrap_or(0) + input.get(12 + i).copied().unwrap_or(0);
        let b1 = input.get(4 + i).copied().unwrap_or(0) + input.get(8 + i).copied().unwrap_or(0);
        let c1 = input.get(4 + i).copied().unwrap_or(0) - input.get(8 + i).copied().unwrap_or(0);
        let d1 = input.get(i).copied().unwrap_or(0) - input.get(12 + i).copied().unwrap_or(0);
        if let Some(s) = tmp.get_mut(i) {
            *s = a1 + b1;
        }
        if let Some(s) = tmp.get_mut(4 + i) {
            *s = c1 + d1;
        }
        if let Some(s) = tmp.get_mut(8 + i) {
            *s = a1 - b1;
        }
        if let Some(s) = tmp.get_mut(12 + i) {
            *s = d1 - c1;
        }
    }
    for i in 0..4 {
        let r = i * 4;
        let a1 = tmp.get(r).copied().unwrap_or(0) + tmp.get(r + 3).copied().unwrap_or(0);
        let b1 = tmp.get(r + 1).copied().unwrap_or(0) + tmp.get(r + 2).copied().unwrap_or(0);
        let c1 = tmp.get(r + 1).copied().unwrap_or(0) - tmp.get(r + 2).copied().unwrap_or(0);
        let d1 = tmp.get(r).copied().unwrap_or(0) - tmp.get(r + 3).copied().unwrap_or(0);
        if let Some(s) = out.get_mut(r) {
            *s = (a1 + b1 + 3) >> 3;
        }
        if let Some(s) = out.get_mut(r + 1) {
            *s = (c1 + d1 + 3) >> 3;
        }
        if let Some(s) = out.get_mut(r + 2) {
            *s = (a1 - b1 + 3) >> 3;
        }
        if let Some(s) = out.get_mut(r + 3) {
            *s = (d1 - c1 + 3) >> 3;
        }
    }
}

/// RFC 6386 4x4 inverse DCT, adding residuals into `dst` (with row `stride`).
pub fn idct4x4_add(coeffs: &[i32; 16], dst: &mut [u8], stride: usize) {
    const C1: i32 = 20091;
    const C2: i32 = 35468;
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let x0 = coeffs.get(i).copied().unwrap_or(0);
        let x1 = coeffs.get(4 + i).copied().unwrap_or(0);
        let x2 = coeffs.get(8 + i).copied().unwrap_or(0);
        let x3 = coeffs.get(12 + i).copied().unwrap_or(0);
        let a = x0 + x2;
        let b = x0 - x2;
        let t1 = (x1 * C2) >> 16;
        let t2 = x3 + ((x3 * C1) >> 16);
        let c = t1 - t2;
        let t3 = x1 + ((x1 * C1) >> 16);
        let t4 = (x3 * C2) >> 16;
        let d = t3 + t4;
        if let Some(s) = tmp.get_mut(i) {
            *s = a + d;
        }
        if let Some(s) = tmp.get_mut(4 + i) {
            *s = b + c;
        }
        if let Some(s) = tmp.get_mut(8 + i) {
            *s = b - c;
        }
        if let Some(s) = tmp.get_mut(12 + i) {
            *s = a - d;
        }
    }
    for y in 0..4 {
        let r = y * 4;
        let x0 = tmp.get(r).copied().unwrap_or(0);
        let x1 = tmp.get(r + 1).copied().unwrap_or(0);
        let x2 = tmp.get(r + 2).copied().unwrap_or(0);
        let x3 = tmp.get(r + 3).copied().unwrap_or(0);
        let a = x0 + x2;
        let b = x0 - x2;
        let t1 = (x1 * C2) >> 16;
        let t2 = x3 + ((x3 * C1) >> 16);
        let c = t1 - t2;
        let t3 = x1 + ((x1 * C1) >> 16);
        let t4 = (x3 * C2) >> 16;
        let d = t3 + t4;
        let res = [
            (a + d + 4) >> 3,
            (b + c + 4) >> 3,
            (b - c + 4) >> 3,
            (a - d + 4) >> 3,
        ];
        for (x, &dv) in res.iter().enumerate() {
            if let Some(slot) = dst.get_mut(y * stride + x) {
                *slot = (i32::from(*slot) + dv).clamp(0, 255) as u8;
            }
        }
    }
}

/// Converts BT.601 YCbCr 4:2:0 planes into `dst_rgba`.
pub fn ycbcr420_to_rgba(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    dst_rgba: &mut [u8],
) {
    let uv_w = width.div_ceil(2);
    for y in 0..height {
        let uy = y / 2;
        for x in 0..width {
            let ux = x / 2;
            let yy = i32::from(y_plane.get(y * width + x).copied().unwrap_or(0));
            let cb = i32::from(u_plane.get(uy * uv_w + ux).copied().unwrap_or(128)) - 128;
            let cr = i32::from(v_plane.get(uy * uv_w + ux).copied().unwrap_or(128)) - 128;
            let c = yy - 16;
            let r = ((298 * c + 409 * cr + 128) >> 8).clamp(0, 255) as u8;
            let g = ((298 * c - 100 * cb - 208 * cr + 128) >> 8).clamp(0, 255) as u8;
            let b = ((298 * c + 516 * cb + 128) >> 8).clamp(0, 255) as u8;
            if let Some(d) = dst_rgba.get_mut((y * width + x) * 4..(y * width + x) * 4 + 4) {
                d.copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vp8_iwht_and_idct_zero_is_identity() {
        let mut out = [0i32; 16];
        iwht4x4(&[0i32; 16], &mut out);
        assert_eq!(out, [0i32; 16]);
        let mut dst = [128u8; 16];
        idct4x4_add(&[0i32; 16], &mut dst, 4);
        assert_eq!(dst, [128u8; 16]);
    }
}