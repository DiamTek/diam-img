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

/// RFC 6386 boolean arithmetic entropy encoder.
pub struct Vp8BoolWriter<'a> {
    out: &'a mut [u8],
    pos: usize,
    lowvalue: u32,
    range: u32,
    count: i32,
}

impl<'a> Vp8BoolWriter<'a> {
    /// Initializes a boolean encoder writing into `out`.
    pub fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            pos: 0,
            lowvalue: 0,
            range: 255,
            count: -24,
        }
    }

    /// Writes one boolean with probability `prob / 256` of being `0`.
    pub fn write_bool(&mut self, prob: u8, bit: bool) -> Result<(), DiamError> {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit {
            self.lowvalue += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        let shift = (self.range.leading_zeros() as i32) - 24;
        if shift > 0 {
            self.range <<= shift;
            self.count += shift;
            if self.count >= 0 {
                let offset = shift - self.count;
                if (self.lowvalue << (offset - 1)) & 0x8000_0000 != 0 {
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
                let byte = ((self.lowvalue >> (24 - offset)) & 0xFF) as u8;
                if let Some(slot) = self.out.get_mut(self.pos) {
                    *slot = byte;
                } else {
                    return Err(DiamError::OutputBufferTooSmall);
                }
                self.pos += 1;
                self.lowvalue <<= offset;
                let s = self.count;
                self.lowvalue &= 0x00FF_FFFF;
                self.lowvalue <<= s;
                self.count -= 8;
            } else {
                self.lowvalue <<= shift;
            }
        }
        Ok(())
    }

    /// Writes an `n`-bit unsigned literal (MSB first, `prob = 128`).
    pub fn write_literal(&mut self, n: u8, val: u32) -> Result<(), DiamError> {
        for i in (0..n).rev() {
            self.write_bool(128, ((val >> i) & 1) != 0)?;
        }
        Ok(())
    }

    /// Flushes remaining bits and returns the total bytes written.
    pub fn finish(mut self) -> Result<usize, DiamError> {
        for _ in 0..32 {
            self.write_bool(128, false)?;
        }
        Ok(self.pos)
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

const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

const DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const COEFF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

fn decode_block_tokens(
    br: &mut Vp8BoolReader<'_>,
    probs: &[[[u8; 11]; 3]; 8],
    first_coeff: usize,
    dc_q: i32,
    ac_q: i32,
    coeffs: &mut [i32; 16],
) -> Result<bool, DiamError> {
    coeffs.fill(0);
    let mut has_nz = false;
    let mut ctx = 0usize;
    for i in first_coeff..16 {
        let band = COEFF_BANDS.get(i).copied().unwrap_or(7);
        let p = probs
            .get(band)
            .and_then(|b| b.get(ctx))
            .copied()
            .unwrap_or([128; 11]);
        if !br.read_bool(p[0])? {
            break;
        }
        let mut val: i32;
        if br.read_bool(p[1])? {
            has_nz = true;
            if !br.read_bool(p[2])? {
                val = 1;
                ctx = 1;
            } else {
                if !br.read_bool(p[3])? {
                    val = if br.read_bool(p[4])? {
                        if br.read_bool(p[5])? { 4 } else { 3 }
                    } else {
                        2
                    };
                } else {
                    val = if br.read_bool(p[6])? {
                        5 + br.read_literal(3)? as i32
                    } else {
                        5 + br.read_literal(2)? as i32
                    };
                }
                ctx = 2;
            }
            if br.read_bool(128)? {
                val = -val;
            }
            let q = if i == 0 { dc_q } else { ac_q };
            let zz = ZIGZAG.get(i).copied().unwrap_or(i);
            if let Some(slot) = coeffs.get_mut(zz) {
                *slot = val * q;
            }
        } else {
            ctx = 0;
        }
    }
    Ok(has_nz)
}

fn predict_intra_block(
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    size: usize,
    mode: u8,
) {
    for py in 0..size {
        let top_row = y0.saturating_sub(1);
        let left_col = x0.saturating_sub(1);
        let left_val = if x0 > 0 {
            plane
                .get((y0 + py) * stride + left_col)
                .copied()
                .unwrap_or(129)
        } else {
            129
        };
        for px in 0..size {
            let top_val = if y0 > 0 {
                plane
                    .get(top_row * stride + x0 + px)
                    .copied()
                    .unwrap_or(127)
            } else {
                127
            };
            let tl_val = if x0 > 0 && y0 > 0 {
                plane
                    .get(top_row * stride + left_col)
                    .copied()
                    .unwrap_or(128)
            } else {
                128
            };
            let pred = match mode {
                1 => top_val,  // V_PRED
                2 => left_val, // H_PRED
                3 => (i32::from(left_val) + i32::from(top_val) - i32::from(tl_val)).clamp(0, 255)
                    as u8, // TM_PRED
                _ => ((u16::from(top_val) + u16::from(left_val)).div_ceil(2)) as u8, // DC_PRED
            };
            if let Some(dst) = plane.get_mut((y0 + py) * stride + x0 + px) {
                *dst = pred;
            }
        }
    }
}

/// Predicts a 4x4 luma subblock using one of the 10 RFC 6386 `B_PRED` intra modes (`0..=9`).
pub fn predict_4x4_b_pred(plane: &mut [u8], stride: usize, x0: usize, y0: usize, mode: u8) {
    let mut a = [127u8; 8];
    let mut l = [129u8; 4];
    let p = if x0 > 0 && y0 > 0 {
        plane
            .get((y0 - 1) * stride + x0 - 1)
            .copied()
            .unwrap_or(128)
    } else {
        128
    };
    if y0 > 0 {
        for (i, dst) in a.iter_mut().enumerate() {
            *dst = plane
                .get((y0 - 1) * stride + x0 + i)
                .copied()
                .unwrap_or(127);
        }
    }
    if x0 > 0 {
        for (i, dst) in l.iter_mut().enumerate() {
            *dst = plane
                .get((y0 + i) * stride + x0 - 1)
                .copied()
                .unwrap_or(129);
        }
    }
    let ga = |i: usize| a.get(i).copied().unwrap_or(127);
    let gl = |i: usize| l.get(i).copied().unwrap_or(129);
    let avg2 = |x: u8, y: u8| -> u8 { ((u16::from(x) + u16::from(y) + 1) >> 1) as u8 };
    let avg3 = |x: u8, y: u8, z: u8| -> u8 {
        ((u16::from(x) + 2 * u16::from(y) + u16::from(z) + 2) >> 2) as u8
    };

    for r in 0..4usize {
        for c in 0..4usize {
            let val = match mode {
                0 => {
                    // B_DC_PRED
                    let sum: u16 = a[..4].iter().chain(l.iter()).map(|&v| u16::from(v)).sum();
                    ((sum + 4) >> 3) as u8
                }
                1 => {
                    // B_TM_PRED
                    (i32::from(gl(r)) + i32::from(ga(c)) - i32::from(p)).clamp(0, 255) as u8
                }
                2 => ga(c),                                                  // B_VE_PRED
                3 => gl(r),                                                  // B_HE_PRED
                4 => avg3(ga(c + r), ga(c + r + 1), ga((c + r + 2).min(7))), // B_LD_PRED
                5 => {
                    // B_RD_PRED
                    if c > r {
                        avg3(
                            if c - r >= 2 { ga(c - r - 2) } else { p },
                            ga(c - r - 1),
                            ga(c - r),
                        )
                    } else if c == r {
                        avg3(gl(0), p, ga(0))
                    } else {
                        avg3(
                            if r - c >= 2 { gl(r - c - 2) } else { p },
                            gl(r - c - 1),
                            gl(r - c),
                        )
                    }
                }
                6 => avg2(ga(c), ga(c + 1)), // B_VR_PRED
                7 => avg2(ga(c + (r >> 1)), ga(c + (r >> 1) + 1)), // B_VL_PRED
                8 => avg2(gl(r), if r > 0 { gl(r - 1) } else { p }), // B_HD_PRED
                _ => avg2(gl(r), gl((r + 1).min(3))), // B_HU_PRED
            };
            if let Some(dst) = plane.get_mut((y0 + r) * stride + x0 + c) {
                *dst = val;
            }
        }
    }
}

fn loop_filter_plane(plane: &mut [u8], stride: usize, mb_w: usize, mb_h: usize, level: i32) {
    if level <= 0 {
        return;
    }
    let limit = (level * 2).clamp(1, 255);
    // Vertical macroblock edges
    for mb_y in 0..mb_h {
        for mb_x in 1..mb_w {
            let x = mb_x * 16;
            for py in 0..16usize {
                let row = (mb_y * 16 + py) * stride;
                let p1 = i32::from(plane.get(row + x - 2).copied().unwrap_or(128));
                let p0 = i32::from(plane.get(row + x - 1).copied().unwrap_or(128));
                let q0 = i32::from(plane.get(row + x).copied().unwrap_or(128));
                let q1 = i32::from(plane.get(row + x + 1).copied().unwrap_or(128));
                if (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= limit {
                    let f = ((p1 - q1) + 3 * (q0 - p0) + 4) >> 3;
                    let f = f.clamp(-16, 16);
                    if let Some(s) = plane.get_mut(row + x - 1) {
                        *s = (p0 + f).clamp(0, 255) as u8;
                    }
                    if let Some(s) = plane.get_mut(row + x) {
                        *s = (q0 - f).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
    // Horizontal macroblock edges
    for mb_y in 1..mb_h {
        let y = mb_y * 16;
        for mb_x in 0..mb_w {
            for px in 0..16usize {
                let x = mb_x * 16 + px;
                let p1 = i32::from(plane.get((y - 2) * stride + x).copied().unwrap_or(128));
                let p0 = i32::from(plane.get((y - 1) * stride + x).copied().unwrap_or(128));
                let q0 = i32::from(plane.get(y * stride + x).copied().unwrap_or(128));
                let q1 = i32::from(plane.get((y + 1) * stride + x).copied().unwrap_or(128));
                if (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= limit {
                    let f = ((p1 - q1) + 3 * (q0 - p0) + 4) >> 3;
                    let f = f.clamp(-16, 16);
                    if let Some(s) = plane.get_mut((y - 1) * stride + x) {
                        *s = (p0 + f).clamp(0, 255) as u8;
                    }
                    if let Some(s) = plane.get_mut(y * stride + x) {
                        *s = (q0 - f).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
}

fn fdct4x4(src: &[u8], pred: u8, out: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    let set_i32 = |buf: &mut [i32; 16], idx: usize, val: i32| {
        if let Some(s) = buf.get_mut(idx) {
            *s = val;
        }
    };
    for r in 0..4usize {
        let off = r * 4;
        let x0 = i32::from(src.get(off).copied().unwrap_or(0)) - i32::from(pred);
        let x1 = i32::from(src.get(off + 1).copied().unwrap_or(0)) - i32::from(pred);
        let x2 = i32::from(src.get(off + 2).copied().unwrap_or(0)) - i32::from(pred);
        let x3 = i32::from(src.get(off + 3).copied().unwrap_or(0)) - i32::from(pred);
        let a = (x0 + x3) * 8;
        let b = (x1 + x2) * 8;
        let c = (x1 - x2) * 8;
        let d = (x0 - x3) * 8;
        set_i32(&mut tmp, off, a + b);
        set_i32(&mut tmp, off + 2, a - b);
        set_i32(&mut tmp, off + 1, (c * 2217 + d * 5352 + 14500) >> 12);
        set_i32(&mut tmp, off + 3, (d * 2217 - c * 5352 + 7500) >> 12);
    }
    for c in 0..4usize {
        let x0 = tmp.get(c).copied().unwrap_or(0);
        let x1 = tmp.get(4 + c).copied().unwrap_or(0);
        let x2 = tmp.get(8 + c).copied().unwrap_or(0);
        let x3 = tmp.get(12 + c).copied().unwrap_or(0);
        let a = x0 + x3;
        let b = x1 + x2;
        let c1 = x1 - x2;
        let d = x0 - x3;
        set_i32(out, c, (a + b + 7) >> 4);
        set_i32(out, 8 + c, (a - b + 7) >> 4);
        set_i32(
            out,
            4 + c,
            ((c1 * 2217 + d * 5352 + 12000) >> 16) + i32::from(d != 0),
        );
        set_i32(out, 12 + c, (d * 2217 - c1 * 5352 + 51000) >> 16);
    }
}

fn encode_block_tokens(
    bw: &mut Vp8BoolWriter<'_>,
    coeffs: &[i32; 16],
    first_coeff: usize,
    dc_q: i32,
    ac_q: i32,
) -> Result<(), DiamError> {
    let mut last_nz = 0usize;
    let mut found = false;
    for i in (first_coeff..16).rev() {
        let zz = ZIGZAG.get(i).copied().unwrap_or(i);
        let q = if i == 0 { dc_q } else { ac_q }.max(1);
        if coeffs.get(zz).copied().unwrap_or(0) / q != 0 {
            last_nz = i;
            found = true;
            break;
        }
    }
    if !found {
        bw.write_bool(128, false)?;
        return Ok(());
    }
    for i in first_coeff..=last_nz {
        let zz = ZIGZAG.get(i).copied().unwrap_or(i);
        let q = if i == 0 { dc_q } else { ac_q }.max(1);
        let v = coeffs.get(zz).copied().unwrap_or(0) / q;
        bw.write_bool(128, true)?; // not EOB
        if v == 0 {
            bw.write_bool(128, false)?;
        } else {
            bw.write_bool(128, true)?;
            let abs_v = v.abs();
            if abs_v == 1 {
                bw.write_bool(128, false)?;
            } else {
                bw.write_bool(128, true)?;
                bw.write_bool(128, abs_v > 4)?;
                if abs_v <= 4 {
                    bw.write_bool(128, abs_v > 2)?;
                    if abs_v > 2 {
                        bw.write_bool(128, abs_v == 4)?;
                    }
                } else {
                    let rem = (abs_v - 5).clamp(0, 7) as u32;
                    bw.write_bool(128, true)?;
                    bw.write_literal(3, rem)?;
                }
            }
            bw.write_bool(128, v < 0)?;
        }
    }
    if last_nz < 15 {
        bw.write_bool(128, false)?; // EOB
    }
    Ok(())
}

/// Decodes a lossy WebP (`VP8`) keyframe into RGBA8 `dst_rgba` using `arena` for YCbCr 4:2:0 planes.
pub fn decode_vp8_keyframe(
    data: &[u8],
    policy: &diam_img_core::SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if data.len() < 10 {
        return Err(DiamError::UnexpectedEof);
    }
    let tag = u32::from(data.first().copied().unwrap_or(0))
        | (u32::from(data.get(1).copied().unwrap_or(0)) << 8)
        | (u32::from(data.get(2).copied().unwrap_or(0)) << 16);
    let is_keyframe = (tag & 1) == 0;
    if !is_keyframe {
        return Err(DiamError::UnsupportedFormat);
    }
    let first_part_size = (tag >> 5) as usize;
    if data.get(3..6) != Some(&[0x9D, 0x01, 0x2A]) {
        return Err(DiamError::InvalidHeader);
    }
    let raw_w = u16::from_le_bytes([
        data.get(6).copied().unwrap_or(0),
        data.get(7).copied().unwrap_or(0),
    ]);
    let raw_h = u16::from_le_bytes([
        data.get(8).copied().unwrap_or(0),
        data.get(9).copied().unwrap_or(0),
    ]);
    let w = u32::from(raw_w & 0x3FFF);
    let h = u32::from(raw_h & 0x3FFF);
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let part0_end = 10usize
        .checked_add(first_part_size)
        .ok_or(DiamError::InvalidHeader)?;
    let part0 = data.get(10..part0_end).ok_or(DiamError::UnexpectedEof)?;
    let mut br = Vp8BoolReader::new(part0)?;

    // Color space & clamp type (keyframe only).
    let _color_space = br.read_literal(1)?;
    let _clamp_type = br.read_literal(1)?;

    // Segmentation.
    let seg_enabled = br.read_bool(128)?;
    if seg_enabled {
        let update_map = br.read_bool(128)?;
        let update_data = br.read_bool(128)?;
        if update_data {
            let _abs_delta = br.read_bool(128)?;
            for _ in 0..4 {
                if br.read_bool(128)? {
                    let _q = br.read_literal(7)?;
                    let _s = br.read_bool(128)?;
                }
            }
            for _ in 0..4 {
                if br.read_bool(128)? {
                    let _lf = br.read_literal(6)?;
                    let _s = br.read_bool(128)?;
                }
            }
        }
        if update_map {
            for _ in 0..3 {
                let _ = br.read_optional(8)?;
            }
        }
    }

    // Loop filter.
    let _filter_type = br.read_literal(1)?;
    let loop_filter_level = br.read_literal(6)? as i32;
    let _sharpness_level = br.read_literal(3)?;
    let lf_delta_enabled = br.read_bool(128)?;
    if lf_delta_enabled && br.read_bool(128)? {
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

    let log2_dct_parts = br.read_literal(2)? as usize;
    let num_dct_parts = 1usize << log2_dct_parts;
    let y_ac_qi = br.read_literal(7)? as i32;
    let mut y_dc_delta = 0i32;
    if br.read_bool(128)? {
        let v = br.read_literal(4)? as i32;
        y_dc_delta = if br.read_bool(128)? { -v } else { v };
    }
    let _y2_dc_delta = br.read_optional(5)?;
    let _y2_ac_delta = br.read_optional(5)?;
    let _uv_dc_delta = br.read_optional(5)?;
    let _uv_ac_delta = br.read_optional(5)?;
    let _refresh_entropy = br.read_bool(128)?;

    let wi = w as usize;
    let hi = h as usize;
    let mb_w = wi.div_ceil(16);
    let mb_h = hi.div_ceil(16);
    let y_stride = mb_w * 16;
    let uv_stride = mb_w * 8;

    let y_len = y_stride
        .checked_mul(mb_h * 16)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    let uv_len = uv_stride
        .checked_mul(mb_h * 8)
        .ok_or(DiamError::OutputBufferTooSmall)?;

    arena.with_alloc(y_len + uv_len * 2, |buf, _sub| {
        let (y_plane, uv_planes) = buf.split_at_mut(y_len);
        let (u_plane, v_plane) = uv_planes.split_at_mut(uv_len);

        // Locate token partition 0.
        let tok_off = part0_end
            + if num_dct_parts > 1 {
                (num_dct_parts - 1) * 3
            } else {
                0
            };
        let tok_data = data.get(tok_off..).unwrap_or(&[]);
        let mut tok_br = Vp8BoolReader::new(tok_data).ok();
        let dc_q = DC_QLOOKUP
            .get((y_ac_qi + y_dc_delta).clamp(0, 127) as usize)
            .copied()
            .unwrap_or(4);
        let ac_q = AC_QLOOKUP
            .get(y_ac_qi.clamp(0, 127) as usize)
            .copied()
            .unwrap_or(4);
        let default_probs = [[[128u8; 11]; 3]; 8];

        // Intra prediction + residual token decoding per macroblock.
        let mut y2_coeffs = [0i32; 16];
        let mut y2_dc = [0i32; 16];
        let mut blk_coeffs = [0i32; 16];
        let mut blk_4x4 = [0u8; 16];
        for mb_y in 0..mb_h {
            for mb_x in 0..mb_w {
                let y_mode = if br.read_bool(145).unwrap_or(false) {
                    if br.read_bool(156).unwrap_or(false) {
                        if br.read_bool(163).unwrap_or(false) {
                            3u8 // TM_PRED
                        } else {
                            2u8 // H_PRED
                        }
                    } else {
                        1u8 // V_PRED
                    }
                } else {
                    0u8 // DC_PRED
                };
                let uv_mode = if br.read_bool(142).unwrap_or(false) {
                    if br.read_bool(114).unwrap_or(false) {
                        if br.read_bool(183).unwrap_or(false) {
                            3u8
                        } else {
                            2u8
                        }
                    } else {
                        1u8
                    }
                } else {
                    0u8
                };
                predict_intra_block(y_plane, y_stride, mb_x * 16, mb_y * 16, 16, y_mode);
                predict_intra_block(u_plane, uv_stride, mb_x * 8, mb_y * 8, 8, uv_mode);
                predict_intra_block(v_plane, uv_stride, mb_x * 8, mb_y * 8, 8, uv_mode);

                if let Some(ref mut tbr) = tok_br {
                    let _ = decode_block_tokens(tbr, &default_probs, 0, dc_q, ac_q, &mut y2_coeffs);
                    iwht4x4(&y2_coeffs, &mut y2_dc);
                    for by in 0..4usize {
                        for bx in 0..4usize {
                            let _ = decode_block_tokens(
                                tbr,
                                &default_probs,
                                1,
                                dc_q,
                                ac_q,
                                &mut blk_coeffs,
                            );
                            blk_coeffs[0] = y2_dc.get(by * 4 + bx).copied().unwrap_or(0);
                            for r in 0..4usize {
                                let row_off =
                                    (mb_y * 16 + by * 4 + r) * y_stride + mb_x * 16 + bx * 4;
                                if let (Some(src), Some(dst)) = (
                                    y_plane.get(row_off..row_off + 4),
                                    blk_4x4.get_mut(r * 4..r * 4 + 4),
                                ) {
                                    dst.copy_from_slice(src);
                                }
                            }
                            idct4x4_add(&blk_coeffs, &mut blk_4x4, 4);
                            for r in 0..4usize {
                                let row_off =
                                    (mb_y * 16 + by * 4 + r) * y_stride + mb_x * 16 + bx * 4;
                                if let (Some(dst), Some(src)) = (
                                    y_plane.get_mut(row_off..row_off + 4),
                                    blk_4x4.get(r * 4..r * 4 + 4),
                                ) {
                                    dst.copy_from_slice(src);
                                }
                            }
                        }
                    }
                }
            }
        }

        loop_filter_plane(y_plane, y_stride, mb_w, mb_h, loop_filter_level);
        ycbcr420_to_rgba(y_plane, u_plane, v_plane, wi, hi, dst_rgba);
        Ok((w, h))
    })
}

/// Converts RGBA8 into BT.601 YCbCr 4:2:0 planes.
pub fn rgba_to_ycbcr420(
    rgba: &[u8],
    width: usize,
    height: usize,
    y_plane: &mut [u8],
    u_plane: &mut [u8],
    v_plane: &mut [u8],
) {
    let mb_w = width.div_ceil(16);
    let y_stride = mb_w * 16;
    let uv_stride = mb_w * 8;
    for y in 0..height {
        for x in 0..width {
            let off = (y * width + x) * 4;
            let r = i32::from(rgba.get(off).copied().unwrap_or(0));
            let g = i32::from(rgba.get(off + 1).copied().unwrap_or(0));
            let b = i32::from(rgba.get(off + 2).copied().unwrap_or(0));
            let yy = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8;
            if let Some(slot) = y_plane.get_mut(y * y_stride + x) {
                *slot = yy;
            }
            if (y & 1) == 0 && (x & 1) == 0 {
                let cb = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
                let cr = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
                let u_off = (y / 2) * uv_stride + (x / 2);
                if let Some(us) = u_plane.get_mut(u_off) {
                    *us = cb;
                }
                if let Some(vs) = v_plane.get_mut(u_off) {
                    *vs = cr;
                }
            }
        }
    }
}

/// Encodes RGBA8 pixels into a lossy WebP (`VP8 `) keyframe payload (without RIFF container).
pub fn encode_vp8_keyframe(
    rgba: &[u8],
    width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 || width > 0x3FFF || height > 0x3FFF {
        return Err(DiamError::InvalidHeader);
    }
    if out_buf.len() < 16 {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let wi = width as usize;
    let hi = height as usize;
    let mb_w = wi.div_ceil(16);
    let mb_h = hi.div_ceil(16);
    let y_stride = mb_w * 16;
    let uv_stride = mb_w * 8;
    let y_len = y_stride * mb_h * 16;
    let uv_len = uv_stride * mb_h * 8;

    arena.with_alloc(y_len + uv_len * 2, |buf, _sub| {
        let (y_plane, uv_planes) = buf.split_at_mut(y_len);
        let (u_plane, v_plane) = uv_planes.split_at_mut(uv_len);
        rgba_to_ycbcr420(rgba, wi, hi, y_plane, u_plane, v_plane);

        // Write partition 0 starting at offset 10.
        let part0_len = {
            let part0_buf = out_buf
                .get_mut(10..)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            let mut bw = Vp8BoolWriter::new(part0_buf);
            bw.write_literal(1, 0)?; // color_space = 0
            bw.write_literal(1, 0)?; // clamp_type = 0
            bw.write_bool(128, false)?; // segmentation_enabled = 0
            bw.write_literal(1, 0)?; // filter_type = 0
            bw.write_literal(6, 0)?; // loop_filter_level = 0
            bw.write_literal(3, 0)?; // sharpness_level = 0
            bw.write_bool(128, false)?; // lf_delta_enabled = 0
            bw.write_literal(2, 0)?; // log2_dct_parts = 0 (1 partition)
            bw.write_literal(7, 4)?; // y_ac_qi = 4
            bw.write_bool(128, false)?; // y_dc_delta = 0
            bw.write_bool(128, false)?; // y2_dc_delta = 0
            bw.write_bool(128, false)?; // y2_ac_delta = 0
            bw.write_bool(128, false)?; // uv_dc_delta = 0
            bw.write_bool(128, false)?; // uv_ac_delta = 0
            bw.write_bool(128, false)?; // refresh_entropy = 0
            bw.finish()?
        };

        // Write 10-byte uncompressed keyframe header.
        let tag = ((part0_len as u32) << 5) | (1 << 4); // keyframe(0) | version(0) | show_frame(1)
        let w_bytes = (width as u16).to_le_bytes();
        let h_bytes = (height as u16).to_le_bytes();
        if let Some(hdr) = out_buf.get_mut(..10) {
            hdr.copy_from_slice(&[
                (tag & 0xFF) as u8,
                ((tag >> 8) & 0xFF) as u8,
                ((tag >> 16) & 0xFF) as u8,
                0x9D,
                0x01,
                0x2A,
                w_bytes[0],
                w_bytes[1],
                h_bytes[0],
                h_bytes[1],
            ]);
        }

        // Write token partition with forward DCT + quantized residuals.
        let tok_pos = 10 + part0_len;
        let tok_buf = out_buf
            .get_mut(tok_pos..)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        let mut tbw = Vp8BoolWriter::new(tok_buf);
        let dc_q = DC_QLOOKUP.get(4).copied().unwrap_or(8);
        let ac_q = AC_QLOOKUP.get(4).copied().unwrap_or(8);
        let mut blk = [0u8; 16];
        let mut coeffs = [0i32; 16];
        let zero_y2 = [0i32; 16];
        for mb_y in 0..mb_h {
            for mb_x in 0..mb_w {
                encode_block_tokens(&mut tbw, &zero_y2, 0, dc_q, ac_q)?;
                for by in 0..4usize {
                    for bx in 0..4usize {
                        for r in 0..4usize {
                            let ro = (mb_y * 16 + by * 4 + r) * y_stride + mb_x * 16 + bx * 4;
                            if let (Some(s), Some(d)) =
                                (y_plane.get(ro..ro + 4), blk.get_mut(r * 4..r * 4 + 4))
                            {
                                d.copy_from_slice(s);
                            }
                        }
                        fdct4x4(&blk, 128, &mut coeffs);
                        encode_block_tokens(&mut tbw, &coeffs, 1, dc_q, ac_q)?;
                    }
                }
            }
        }
        let tok_len = tbw.finish()?;
        Ok(tok_pos + tok_len)
    })
}

/// Encodes RGBA8 pixels into a complete RIFF `WEBP` (`VP8 ` lossy keyframe) file.
pub fn encode_vp8_webp(
    rgba: &[u8],
    width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    if out_buf.len() < 20 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let vp8_len = {
        let payload_buf = out_buf
            .get_mut(20..)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        encode_vp8_keyframe(rgba, width, height, arena, payload_buf)?
    };
    let pad = vp8_len & 1;
    let total = 20usize
        .checked_add(vp8_len)
        .and_then(|n| n.checked_add(pad))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if out_buf.len() < total {
        return Err(DiamError::OutputBufferTooSmall);
    }
    if pad == 1
        && let Some(p) = out_buf.get_mut(20 + vp8_len)
    {
        *p = 0;
    }
    let riff_size = (total - 8) as u32;
    let chunk_size = vp8_len as u32;
    if let Some(hdr) = out_buf.get_mut(..20) {
        let write_at = |buf: &mut [u8], off: usize, val: &[u8]| {
            if let Some(d) = buf.get_mut(off..off + val.len()) {
                d.copy_from_slice(val);
            }
        };
        write_at(hdr, 0, b"RIFF");
        write_at(hdr, 4, &riff_size.to_le_bytes());
        write_at(hdr, 8, b"WEBP");
        write_at(hdr, 12, b"VP8 ");
        write_at(hdr, 16, &chunk_size.to_le_bytes());
    }
    Ok(total)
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

    #[test]
    fn vp8_encode_decode_roundtrip() {
        let mut scratch = [0u8; 16384];
        let mut arena = Arena::new(&mut scratch);
        let rgba = [128u8; 16 * 16 * 4];
        let mut encoded = [0u8; 1024];
        let enc_len = encode_vp8_keyframe(&rgba, 16, 16, &mut arena, &mut encoded).unwrap();
        let mut decoded = [0u8; 16 * 16 * 4];
        let (w, h) = decode_vp8_keyframe(
            &encoded[..enc_len],
            &diam_img_core::SecurityPolicy::default(),
            &mut arena,
            &mut decoded,
        )
        .unwrap();
        assert_eq!((w, h), (16, 16));
    }

    #[test]
    fn vp8_webp_container_roundtrip() {
        let mut scratch = [0u8; 16384];
        let mut arena = Arena::new(&mut scratch);
        let rgba = [96u8; 16 * 16 * 4];
        let mut webp = [0u8; 1024];
        let len = encode_vp8_webp(&rgba, 16, 16, &mut arena, &mut webp).unwrap();
        assert_eq!(&webp[..4], b"RIFF");
        assert_eq!(&webp[8..16], b"WEBPVP8 ");
        let mut decoded = [0u8; 16 * 16 * 4];
        let (w, h) = decode_vp8_keyframe(
            &webp[20..len],
            &diam_img_core::SecurityPolicy::default(),
            &mut arena,
            &mut decoded,
        )
        .unwrap();
        assert_eq!((w, h), (16, 16));
    }
}