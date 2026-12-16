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

//! Pure-Rust `#![no_std]` JPEG Baseline (`SOF0`) and Progressive (`SOF2`) decoder and
//! canonical metadata-free JFIF Baseline encoder.

use diam_img_core::{
    Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport, Orientation,
    SecurityPolicy, SecurityProfile, checked_rgba_bytes, identify_icc_profile,
    parse_exif_orientation,
};

use crate::bitstream::{ByteReader, SliceWriter, be_u16_at, s_at, s_get, s_set};

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const STD_LUMA_Q: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_CHROMA_Q: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

// ITU-T T.81 Annex K standard Huffman tables.
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

#[derive(Clone, Copy, Default)]
struct JpegComponent {
    id: u8,
    h_samp: u8,
    v_samp: u8,
    qt_idx: u8,
}

#[derive(Clone)]
struct JpegHuffDec {
    defined: bool,
    mincode: [i32; 17],
    maxcode: [i32; 17],
    valptr: [usize; 17],
    vals: [u8; 256],
}

impl Default for JpegHuffDec {
    fn default() -> Self {
        Self {
            defined: false,
            mincode: [0; 17],
            maxcode: [-1; 17],
            valptr: [0; 17],
            vals: [0; 256],
        }
    }
}

impl JpegHuffDec {
    fn build(&mut self, bits: &[u8; 16], vals: &[u8]) -> Result<(), DiamError> {
        let mut total = 0usize;
        for &b in bits {
            total += usize::from(b);
        }
        if total > 256 || total != vals.len() {
            return Err(DiamError::CorruptBitstream);
        }
        self.vals = [0u8; 256];
        if let Some(dst) = self.vals.get_mut(..total) {
            dst.copy_from_slice(vals);
        }

        let mut code = 0i32;
        let mut ptr = 0usize;
        for i in 1..=16usize {
            let count = usize::from(*bits.get(i - 1).unwrap_or(&0));
            if count == 0 {
                s_set(&mut self.maxcode, i, -1);
            } else {
                s_set(&mut self.valptr, i, ptr);
                s_set(&mut self.mincode, i, code);
                ptr += count;
                code += count as i32;
                s_set(&mut self.maxcode, i, code - 1);
            }
            code <<= 1;
        }
        self.defined = true;
        Ok(())
    }

    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8, DiamError> {
        if !self.defined {
            return Err(DiamError::CorruptBitstream);
        }
        let mut code = 0i32;
        for len in 1..=16usize {
            code = (code << 1) | i32::from(br.read_bit()?);
            let max_c = *self.maxcode.get(len).unwrap_or(&-1);
            if code <= max_c {
                let min_c = *self.mincode.get(len).unwrap_or(&0);
                let vptr = *self.valptr.get(len).unwrap_or(&0);
                let idx = vptr
                    + usize::try_from(code - min_c).map_err(|_| DiamError::CorruptBitstream)?;
                return self
                    .vals
                    .get(idx)
                    .copied()
                    .ok_or(DiamError::CorruptBitstream);
            }
        }
        Err(DiamError::CorruptBitstream)
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
    saw_marker: Option<u8>,
    trailing_zeros: u8,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
            saw_marker: None,
            trailing_zeros: 0,
        }
    }

    fn next_entropy_byte(&mut self) -> Result<u8, DiamError> {
        if self.saw_marker.is_some() {
            if self.trailing_zeros >= 16 {
                return Err(DiamError::UnexpectedEof);
            }
            self.trailing_zeros += 1;
            return Ok(0);
        }
        let b = *self.data.get(self.pos).ok_or(DiamError::UnexpectedEof)?;
        self.pos += 1;
        if b == 0xFF {
            let next = *self.data.get(self.pos).ok_or(DiamError::UnexpectedEof)?;
            self.pos += 1;
            if next == 0x00 {
                return Ok(0xFF);
            }
            if next == 0xFF {
                // Skip fill bytes
                let mut cur = next;
                while cur == 0xFF {
                    cur = *self.data.get(self.pos).ok_or(DiamError::UnexpectedEof)?;
                    self.pos += 1;
                }
                if cur == 0x00 {
                    return Ok(0xFF);
                }
                self.saw_marker = Some(cur);
                return Ok(0);
            }
            self.saw_marker = Some(next);
            return Ok(0);
        }
        Ok(b)
    }

    fn read_bit(&mut self) -> Result<u8, DiamError> {
        if self.bit_cnt == 0 {
            let b = self.next_entropy_byte()?;
            self.bit_buf = u32::from(b);
            self.bit_cnt = 8;
        }
        self.bit_cnt -= 1;
        Ok(((self.bit_buf >> self.bit_cnt) & 1) as u8)
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, DiamError> {
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | u32::from(self.read_bit()?);
        }
        Ok(val)
    }

    fn receive_extend(&mut self, s: u8) -> Result<i16, DiamError> {
        if s == 0 {
            return Ok(0);
        }
        if s > 15 {
            return Err(DiamError::CorruptBitstream);
        }
        let v = self.read_bits(s)? as i32;
        let vt = 1i32 << (s - 1);
        if v < vt {
            Ok((v + (-1i32 << s) + 1) as i16)
        } else {
            Ok(v as i16)
        }
    }

    fn reset_for_restart(&mut self) {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if let Some(m) = self.saw_marker {
            if (0xD0..=0xD7).contains(&m) {
                self.saw_marker = None;
            }
        } else if self.pos + 1 < self.data.len()
            && self.data.get(self.pos) == Some(&0xFF)
            && let Some(&m) = self.data.get(self.pos + 1)
            && (0xD0..=0xD7).contains(&m)
        {
            self.pos += 2;
        }
    }
}

struct JpegHeaderInfo {
    width: u32,
    height: u32,
    progressive: bool,
    num_components: u8,
    color_space: CanonicalColorSpace,
    orientation: Orientation,
    stripped_metadata_bytes: usize,
    stripped_chunk_count: u32,
    stripped_icc_bytes: usize,
    stripped_trailing_bytes: usize,
}

fn inspect_jpeg_internal(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<JpegHeaderInfo, DiamError> {
    if input.len() < 4 || input.get(..2) != Some(&[0xFF, 0xD8]) {
        return Err(DiamError::InvalidHeader);
    }

    let mut pos = 2usize;
    let mut found_sof = false;
    let mut info = JpegHeaderInfo {
        width: 0,
        height: 0,
        progressive: false,
        num_components: 0,
        color_space: CanonicalColorSpace::Srgb,
        orientation: Orientation::Normal,
        stripped_metadata_bytes: 0,
        stripped_chunk_count: 0,
        stripped_icc_bytes: 0,
        stripped_trailing_bytes: 0,
    };

    let mut marker_guard = 0usize;
    while pos < input.len() {
        marker_guard += 1;
        if marker_guard > 4096 {
            return Err(DiamError::CorruptBitstream);
        }
        while pos < input.len() && input.get(pos) != Some(&0xFF) {
            pos += 1;
        }
        while pos < input.len() && input.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let Some(&marker) = input.get(pos) else {
            break;
        };
        pos += 1;

        if marker == 0xD9 {
            info.stripped_trailing_bytes = input.len().saturating_sub(pos);
            break;
        }
        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }

        let seg_len = usize::from(be_u16_at(input, pos)?);
        if seg_len < 2 {
            return Err(DiamError::CorruptBitstream);
        }
        let payload = input
            .get(pos + 2..pos + seg_len)
            .ok_or(DiamError::UnexpectedEof)?;
        pos += seg_len;

        match marker {
            0xC0..=0xC2 => {
                if payload.len() < 6 {
                    return Err(DiamError::InvalidHeader);
                }
                let precision = s_at(payload, 0)?;
                if precision != 8 {
                    return Err(DiamError::UnsupportedFormat);
                }
                let height = u32::from(be_u16_at(payload, 1)?);
                let width = u32::from(be_u16_at(payload, 3)?);
                let ncomp = s_at(payload, 5)?;
                if !matches!(ncomp, 1 | 3) {
                    return Err(DiamError::UnsupportedFormat);
                }
                if marker == 0xC2 {
                    policy.validate_progressive_dimensions(width, height)?;
                    info.progressive = true;
                } else {
                    policy.validate_dimensions(width, height)?;
                }
                info.width = width;
                info.height = height;
                info.num_components = ncomp;
                if ncomp == 1 {
                    info.color_space = CanonicalColorSpace::Gray;
                }
                found_sof = true;
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(DiamError::UnsupportedFormat);
            }
            0xE1 => {
                if policy.allow_orientation
                    && policy.profile == SecurityProfile::Standard
                    && payload.starts_with(b"Exif\0\0")
                {
                    info.orientation = parse_exif_orientation(payload);
                }
                info.stripped_metadata_bytes += seg_len;
                info.stripped_chunk_count += 1;
            }
            0xE2 => {
                if payload.starts_with(b"ICC_PROFILE\0") && payload.len() > 14 {
                    // Only single-chunk ICC profiles matched by BLAKE3 digest; never parse ICC LUTs.
                    if s_get(payload, 12) == 1
                        && s_get(payload, 13) == 1
                        && let Some(icc_tail) = payload.get(14..)
                        && let Some(matched) = identify_icc_profile(icc_tail)
                    {
                        info.color_space = matched;
                    }
                    info.stripped_icc_bytes += seg_len;
                    info.stripped_chunk_count += 1;
                } else {
                    info.stripped_metadata_bytes += seg_len;
                    info.stripped_chunk_count += 1;
                }
            }
            0xE0 => {
                // JFIF APP0 is standard container metadata; strip/reconstruct cleanly.
                info.stripped_metadata_bytes += seg_len;
                info.stripped_chunk_count += 1;
            }
            0xE3..=0xEF | 0xFE => {
                info.stripped_metadata_bytes += seg_len;
                info.stripped_chunk_count += 1;
            }
            0xDA => {
                // Scan data follows SOS until EOI. Search forward for EOI (0xFF 0xD9) outside stuffed bytes.
                let mut scan_pos = pos;
                let mut found_eoi = false;
                while scan_pos + 1 < input.len() {
                    if input.get(scan_pos) == Some(&0xFF) {
                        let m = *input.get(scan_pos + 1).unwrap_or(&0);
                        if m == 0xD9 {
                            info.stripped_trailing_bytes = input.len().saturating_sub(scan_pos + 2);
                            found_eoi = true;
                            break;
                        } else if m == 0x00 || (0xD0..=0xD7).contains(&m) || m == 0xFF {
                            scan_pos += 2;
                            continue;
                        } else {
                            // Another marker (e.g. progressive SOS); break back to marker loop.
                            pos = scan_pos;
                            break;
                        }
                    }
                    scan_pos += 1;
                }
                if found_eoi {
                    break;
                }
                if scan_pos + 1 >= input.len() {
                    break;
                }
            }
            _ => {}
        }
    }

    if !found_sof {
        return Err(DiamError::InvalidHeader);
    }

    Ok(info)
}

/// Inspects a JPEG stream header without decoding pixels.
pub fn inspect_jpeg(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_jpeg_internal(input, policy)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Jpeg,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
        color_space: info.color_space,
        orientation_applied: info.orientation,
        stripped_metadata_bytes: info.stripped_metadata_bytes,
        stripped_chunk_count: info.stripped_chunk_count,
        stripped_icc_bytes: info.stripped_icc_bytes,
        stripped_trailing_bytes: info.stripped_trailing_bytes,
        was_animated: false,
        peak_arena_bytes: 0,
    })
}

/// Exact integer/fixed-point 2D 8x8 IDCT (Loeffler-scaled float for precision and clarity).
fn idct_8x8(coeffs: &[i16; 64], quant: &[u16; 64], out: &mut [u8; 64]) {
    let mut deq = [0.0f32; 64];
    for (i, slot) in deq.iter_mut().enumerate() {
        let q = f32::from(quant.get(i).copied().unwrap_or(1));
        let c = f32::from(coeffs.get(i).copied().unwrap_or(0));
        *slot = c * q;
    }

    const COS_TABLE: [[f32; 8]; 8] = precompute_idct_cos();
    let mut tmp = [0.0f32; 64];

    for (y, tmp_row) in tmp.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        for (x, tmp_slot) in tmp_row.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for u in 0..8 {
                sum += s_get(&deq, y * 8 + u)
                    * COS_TABLE
                        .get(x)
                        .and_then(|r| r.get(u))
                        .copied()
                        .unwrap_or(0.0);
            }
            *tmp_slot = sum;
        }
    }

    for x in 0..8 {
        for (y, cos_row) in COS_TABLE.iter().enumerate() {
            let mut sum = 0.0f32;
            for (v, &cval) in cos_row.iter().enumerate() {
                sum += s_get(&tmp, v * 8 + x) * cval;
            }
            let val = (sum * 0.25 + 128.5).clamp(0.0, 255.0) as u8;
            if let Some(slot) = out.get_mut(y * 8 + x) {
                *slot = val;
            }
        }
    }
}

#[allow(clippy::indexing_slicing)]
const fn precompute_idct_cos() -> [[f32; 8]; 8] {
    let mut table = [[0.0f32; 8]; 8];
    let mut x = 0usize;
    while x < 8 {
        let mut u = 0usize;
        while u < 8 {
            let c: f64 = if u == 0 { 0.707_106_77 } else { 1.0 };
            let angle = ((2 * x + 1) * u) as f64 * core::f64::consts::PI / 16.0;
            table[x][u] = (c * cos_const(angle)) as f32;
            u += 1;
        }
        x += 1;
    }
    table
}

const fn cos_const(mut x: f64) -> f64 {
    const TAU: f64 = core::f64::consts::TAU;
    const PI: f64 = core::f64::consts::PI;
    if x < 0.0 {
        x = -x;
    }
    let wraps = (x / TAU) as i64;
    x -= (wraps as f64) * TAU;
    if x > PI {
        x = TAU - x;
    }
    let sign = if x > core::f64::consts::FRAC_PI_2 {
        x = PI - x;
        -1.0
    } else {
        1.0
    };
    let x2 = x * x;
    let val = 1.0
        - x2 * (1.0 / 2.0
            - x2 * (1.0 / 24.0
                - x2 * (1.0 / 720.0
                    - x2 * (1.0 / 40_320.0
                        - x2 * (1.0 / 3_628_800.0 - x2 * (1.0 / 479_001_600.0))))));
    sign * val
}

/// Decodes a Baseline (`SOF0`) or Progressive (`SOF2`) JPEG into `dst_rgba`.
pub fn decode_jpeg_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_jpeg_internal(input, policy)?;
    let required_out = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < required_out {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let mut qtables = [[16u16; 64]; 4];
    let mut dc_huff = [
        JpegHuffDec::default(),
        JpegHuffDec::default(),
        JpegHuffDec::default(),
        JpegHuffDec::default(),
    ];
    let mut ac_huff = [
        JpegHuffDec::default(),
        JpegHuffDec::default(),
        JpegHuffDec::default(),
        JpegHuffDec::default(),
    ];
    let mut comps = [JpegComponent {
        id: 0,
        h_samp: 1,
        v_samp: 1,
        qt_idx: 0,
    }; 3];
    let mut restart_interval = 0u16;

    // First scan pass: parse tables and frame components; for progressive, also decode scans.
    let mut pos = 2usize;
    let mut max_h = 1u8;
    let mut max_v = 1u8;

    // Progressive coefficient storage is allocated inside `arena` only if `info.progressive`.
    let mut prog_done = false;
    while pos < input.len() {
        while pos < input.len() && input.get(pos) != Some(&0xFF) {
            pos += 1;
        }
        while pos < input.len() && input.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let Some(&marker) = input.get(pos) else {
            break;
        };
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }

        let seg_len = usize::from(be_u16_at(input, pos)?);
        if seg_len < 2 {
            return Err(DiamError::CorruptBitstream);
        }
        let payload = input
            .get(pos + 2..pos + seg_len)
            .ok_or(DiamError::UnexpectedEof)?;
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut r = ByteReader::new(payload);
                while r.remaining() > 0 {
                    let pq_tq = r.read_u8()?;
                    let pq = pq_tq >> 4;
                    let tq = usize::from(pq_tq & 0x0f);
                    if tq >= 4 {
                        return Err(DiamError::CorruptBitstream);
                    }
                    let qt = qtables.get_mut(tq).ok_or(DiamError::CorruptBitstream)?;
                    for &zz in &ZIGZAG {
                        let val = if pq == 0 {
                            u16::from(r.read_u8()?)
                        } else if pq == 1 {
                            r.read_u16_be()?
                        } else {
                            return Err(DiamError::CorruptBitstream);
                        };
                        if let Some(slot) = qt.get_mut(zz) {
                            *slot = val.max(1);
                        }
                    }
                }
            }
            0xC4 => {
                // DHT
                let mut r = ByteReader::new(payload);
                while r.remaining() > 0 {
                    let tc_th = r.read_u8()?;
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0f);
                    if th >= 4 || tc > 1 {
                        return Err(DiamError::CorruptBitstream);
                    }
                    let bits_slice = r.read_bytes(16)?;
                    let bits = <[u8; 16]>::try_from(bits_slice)
                        .map_err(|_| DiamError::CorruptBitstream)?;
                    let total: usize = bits.iter().map(|&b| usize::from(b)).sum();
                    let vals = r.read_bytes(total)?;
                    if tc == 0 {
                        dc_huff
                            .get_mut(th)
                            .ok_or(DiamError::CorruptBitstream)?
                            .build(&bits, vals)?;
                    } else {
                        ac_huff
                            .get_mut(th)
                            .ok_or(DiamError::CorruptBitstream)?
                            .build(&bits, vals)?;
                    }
                }
            }
            0xDD => {
                if payload.len() != 2 {
                    return Err(DiamError::CorruptBitstream);
                }
                restart_interval = be_u16_at(payload, 0)?;
            }
            0xC0..=0xC2 => {
                let ncomp = s_at(payload, 5)?;
                let mut off = 6usize;
                for i in 0..usize::from(ncomp) {
                    let cid = *payload.get(off).ok_or(DiamError::CorruptBitstream)?;
                    let hv = *payload.get(off + 1).ok_or(DiamError::CorruptBitstream)?;
                    let qt = *payload.get(off + 2).ok_or(DiamError::CorruptBitstream)?;
                    let hs = hv >> 4;
                    let vs = hv & 0x0f;
                    if !matches!(hs, 1 | 2) || !matches!(vs, 1 | 2) || qt >= 4 {
                        return Err(DiamError::UnsupportedFormat);
                    }
                    max_h = max_h.max(hs);
                    max_v = max_v.max(vs);
                    if let Some(c) = comps.get_mut(i) {
                        *c = JpegComponent {
                            id: cid,
                            h_samp: hs,
                            v_samp: vs,
                            qt_idx: qt,
                        };
                    }
                    off += 3;
                }
            }
            0xDA => {
                if !info.progressive {
                    decode_baseline_scan(
                        payload,
                        input.get(pos..).ok_or(DiamError::UnexpectedEof)?,
                        &info,
                        &comps,
                        max_h,
                        max_v,
                        restart_interval,
                        &qtables,
                        &dc_huff,
                        &ac_huff,
                        dst_rgba,
                    )?;
                    prog_done = true;
                    break;
                } else {
                    // Progressive JPEG: decode all scans starting from this first SOS.
                    let scan_start = pos - seg_len - 2;
                    decode_progressive_jpeg(
                        input.get(scan_start..).ok_or(DiamError::UnexpectedEof)?,
                        &info,
                        &mut comps,
                        max_h,
                        max_v,
                        restart_interval,
                        &mut qtables,
                        &mut dc_huff,
                        &mut ac_huff,
                        arena,
                        dst_rgba,
                    )?;
                    prog_done = true;
                    break;
                }
            }
            _ => {}
        }
    }

    if !prog_done {
        return Err(DiamError::CorruptBitstream);
    }

    Ok(ImageMetadataReport {
        input_format: ImageFormat::Jpeg,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
        color_space: info.color_space,
        orientation_applied: info.orientation,
        stripped_metadata_bytes: info.stripped_metadata_bytes,
        stripped_chunk_count: info.stripped_chunk_count,
        stripped_icc_bytes: info.stripped_icc_bytes,
        stripped_trailing_bytes: info.stripped_trailing_bytes,
        was_animated: false,
        peak_arena_bytes: arena.peak(),
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_baseline_scan(
    sos_payload: &[u8],
    entropy_data: &[u8],
    info: &JpegHeaderInfo,
    comps: &[JpegComponent; 3],
    max_h: u8,
    max_v: u8,
    restart_interval: u16,
    qtables: &[[u16; 64]; 4],
    dc_huff: &[JpegHuffDec; 4],
    ac_huff: &[JpegHuffDec; 4],
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    if sos_payload.is_empty() {
        return Err(DiamError::CorruptBitstream);
    }
    let ns = usize::from(s_at(sos_payload, 0)?);
    if ns != usize::from(info.num_components) || sos_payload.len() < 1 + ns * 2 + 3 {
        return Err(DiamError::CorruptBitstream);
    }

    let mut dc_tbl_idx = [0usize; 3];
    let mut ac_tbl_idx = [0usize; 3];
    let comp_slice = comps.get(..ns).ok_or(DiamError::CorruptBitstream)?;
    for i in 0..ns {
        let cid = s_at(sos_payload, 1 + i * 2)?;
        let td_ta = s_at(sos_payload, 2 + i * 2)?;
        let comp_idx = comp_slice
            .iter()
            .position(|c| c.id == cid)
            .ok_or(DiamError::CorruptBitstream)?;
        s_set(&mut dc_tbl_idx, comp_idx, usize::from(td_ta >> 4).min(3));
        s_set(&mut ac_tbl_idx, comp_idx, usize::from(td_ta & 0x0f).min(3));
    }

    let mcu_w = usize::from(max_h) * 8;
    let mcu_h = usize::from(max_v) * 8;
    let mcus_x = (info.width as usize).div_ceil(mcu_w);
    let mcus_y = (info.height as usize).div_ceil(mcu_h);

    let mut br = JpegBitReader::new(entropy_data);
    let mut prev_dc = [0i16; 3];
    let mut mcu_counter = 0usize;

    let mut y_blocks = [[0u8; 64]; 4];
    let mut cb_blocks = [[128u8; 64]; 4];
    let mut cr_blocks = [[128u8; 64]; 4];

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if restart_interval > 0
                && mcu_counter > 0
                && mcu_counter.is_multiple_of(usize::from(restart_interval))
            {
                br.reset_for_restart();
                prev_dc = [0i16; 3];
            }
            mcu_counter += 1;

            for c_idx in 0..ns {
                let comp = *comps.get(c_idx).ok_or(DiamError::CorruptBitstream)?;
                let qt = qtables
                    .get(usize::from(comp.qt_idx))
                    .ok_or(DiamError::CorruptBitstream)?;
                let dc_dec = dc_huff
                    .get(s_get(&dc_tbl_idx, c_idx))
                    .ok_or(DiamError::CorruptBitstream)?;
                let ac_dec = ac_huff
                    .get(s_get(&ac_tbl_idx, c_idx))
                    .ok_or(DiamError::CorruptBitstream)?;

                let blocks_count = usize::from(comp.h_samp) * usize::from(comp.v_samp);
                for b in 0..blocks_count {
                    let mut coeffs = [0i16; 64];
                    let s = dc_dec.decode(&mut br)?;
                    let diff = br.receive_extend(s)?;
                    let new_dc = s_get(&prev_dc, c_idx).wrapping_add(diff);
                    s_set(&mut prev_dc, c_idx, new_dc);
                    s_set(&mut coeffs, 0, new_dc);

                    let mut k = 1usize;
                    while k < 64 {
                        let rs = ac_dec.decode(&mut br)?;
                        if rs == 0 {
                            break;
                        }
                        let r = usize::from(rs >> 4);
                        let s_ac = rs & 0x0f;
                        if s_ac == 0 {
                            if rs == 0xF0 {
                                k += 16;
                                continue;
                            }
                            break;
                        }
                        k += r;
                        if k >= 64 {
                            return Err(DiamError::CorruptBitstream);
                        }
                        let val = br.receive_extend(s_ac)?;
                        let zz = s_get(&ZIGZAG, k);
                        s_set(&mut coeffs, zz, val);
                        k += 1;
                    }

                    let target = match c_idx {
                        0 => y_blocks.get_mut(b).ok_or(DiamError::CorruptBitstream)?,
                        1 => cb_blocks.get_mut(b).ok_or(DiamError::CorruptBitstream)?,
                        _ => cr_blocks.get_mut(b).ok_or(DiamError::CorruptBitstream)?,
                    };
                    idct_8x8(&coeffs, qt, target);
                }
            }

            write_mcu_to_rgba(
                mx,
                my,
                mcu_w,
                mcu_h,
                info.width as usize,
                info.height as usize,
                ns,
                comps,
                max_h,
                max_v,
                &y_blocks,
                &cb_blocks,
                &cr_blocks,
                dst_rgba,
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_mcu_to_rgba(
    mx: usize,
    my: usize,
    mcu_w: usize,
    mcu_h: usize,
    img_w: usize,
    img_h: usize,
    ns: usize,
    comps: &[JpegComponent; 3],
    max_h: u8,
    max_v: u8,
    y_blocks: &[[u8; 64]; 4],
    cb_blocks: &[[u8; 64]; 4],
    cr_blocks: &[[u8; 64]; 4],
    dst_rgba: &mut [u8],
) {
    let base_x = mx * mcu_w;
    let base_y = my * mcu_h;

    for ly in 0..mcu_h {
        let py = base_y + ly;
        if py >= img_h {
            break;
        }
        for lx in 0..mcu_w {
            let px = base_x + lx;
            if px >= img_w {
                break;
            }

            let y_val = sample_mcu_plane(y_blocks, s_get(comps, 0), max_h, max_v, lx, ly);
            let (r, g, b) = if ns == 1 {
                (y_val, y_val, y_val)
            } else {
                let cb_val = sample_mcu_plane(cb_blocks, s_get(comps, 1), max_h, max_v, lx, ly);
                let cr_val = sample_mcu_plane(cr_blocks, s_get(comps, 2), max_h, max_v, lx, ly);
                ycbcr_to_rgb(y_val, cb_val, cr_val)
            };

            let off = (py * img_w + px) * 4;
            if let Some(dst) = dst_rgba.get_mut(off..off + 4) {
                dst.copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
}

#[inline]
fn sample_mcu_plane(
    blocks: &[[u8; 64]; 4],
    comp: JpegComponent,
    max_h: u8,
    max_v: u8,
    lx: usize,
    ly: usize,
) -> u8 {
    let sx = (lx * usize::from(comp.h_samp)) / usize::from(max_h);
    let sy = (ly * usize::from(comp.v_samp)) / usize::from(max_v);
    let bx = sx / 8;
    let by = sy / 8;
    let b_idx = by * usize::from(comp.h_samp) + bx;
    let idx = (sy % 8) * 8 + (sx % 8);
    blocks
        .get(b_idx)
        .and_then(|blk| blk.get(idx))
        .copied()
        .unwrap_or(128)
}

#[inline]
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let yf = i32::from(y);
    let cbf = i32::from(cb) - 128;
    let crf = i32::from(cr) - 128;
    let r = (yf + ((91_881 * crf + 32_768) >> 16)).clamp(0, 255) as u8;
    let g = (yf - ((22_554 * cbf + 46_802 * crf + 32_768) >> 16)).clamp(0, 255) as u8;
    let b = (yf + ((116_130 * cbf + 32_768) >> 16)).clamp(0, 255) as u8;
    (r, g, b)
}

#[inline]
fn rgb_to_ycbcr(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rf = f32::from(r);
    let gf = f32::from(g);
    let bf = f32::from(b);
    let y = (0.299 * rf + 0.587 * gf + 0.114 * bf).clamp(0.0, 255.0) as u8;
    let cb = (-0.168736 * rf - 0.331264 * gf + 0.5 * bf + 128.0).clamp(0.0, 255.0) as u8;
    let cr = (0.5 * rf - 0.418688 * gf - 0.081312 * bf + 128.0).clamp(0.0, 255.0) as u8;
    (y, cb, cr)
}

/// Decodes a Progressive (`SOF2`) JPEG inside `arena` (rejecting with `ProgressiveTooLarge`
/// if quantized coefficient storage exceeds arena capacity).
#[allow(clippy::too_many_arguments)]
fn decode_progressive_jpeg(
    scans_slice: &[u8],
    info: &JpegHeaderInfo,
    comps: &mut [JpegComponent; 3],
    max_h: u8,
    max_v: u8,
    mut restart_interval: u16,
    qtables: &mut [[u16; 64]; 4],
    dc_huff: &mut [JpegHuffDec; 4],
    ac_huff: &mut [JpegHuffDec; 4],
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let ns_frame = usize::from(info.num_components);
    let mcu_w = usize::from(max_h) * 8;
    let mcu_h = usize::from(max_v) * 8;
    let mcus_x = (info.width as usize).div_ceil(mcu_w);
    let mcus_y = (info.height as usize).div_ceil(mcu_h);

    let mut comp_offsets = [0usize; 3];
    let mut total_blocks = 0usize;
    for i in 0..ns_frame {
        s_set(&mut comp_offsets, i, total_blocks);
        let c = comps.get(i).ok_or(DiamError::CorruptBitstream)?;
        let blocks = mcus_x
            .checked_mul(mcus_y)
            .and_then(|m| m.checked_mul(usize::from(c.h_samp)))
            .and_then(|m| m.checked_mul(usize::from(c.v_samp)))
            .ok_or(DiamError::DimensionOverflow)?;
        total_blocks = total_blocks
            .checked_add(blocks)
            .ok_or(DiamError::DimensionOverflow)?;
    }

    let coeff_bytes = total_blocks
        .checked_mul(128)
        .ok_or(DiamError::DimensionOverflow)?;
    if coeff_bytes > arena.remaining() {
        return Err(DiamError::ProgressiveTooLarge);
    }

    arena.with_alloc(coeff_bytes, |coeff_mem, _| {
        let mut pos = 0usize;
        while pos < scans_slice.len() {
            while pos < scans_slice.len() && scans_slice.get(pos) != Some(&0xFF) {
                pos += 1;
            }
            while pos < scans_slice.len() && scans_slice.get(pos) == Some(&0xFF) {
                pos += 1;
            }
            let Some(&marker) = scans_slice.get(pos) else {
                break;
            };
            pos += 1;
            if marker == 0xD9 {
                break;
            }
            if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            let seg_len = usize::from(be_u16_at(scans_slice, pos)?);
            if seg_len < 2 {
                return Err(DiamError::CorruptBitstream);
            }
            let payload = scans_slice
                .get(pos + 2..pos + seg_len)
                .ok_or(DiamError::UnexpectedEof)?;
            pos += seg_len;

            match marker {
                0xC4 => {
                    let mut r = ByteReader::new(payload);
                    while r.remaining() > 0 {
                        let tc_th = r.read_u8()?;
                        let tc = tc_th >> 4;
                        let th = usize::from(tc_th & 0x0f);
                        if th >= 4 || tc > 1 {
                            return Err(DiamError::CorruptBitstream);
                        }
                        let bits_slice = r.read_bytes(16)?;
                        let bits = <[u8; 16]>::try_from(bits_slice)
                            .map_err(|_| DiamError::CorruptBitstream)?;
                        let total: usize = bits.iter().map(|&b| usize::from(b)).sum();
                        let vals = r.read_bytes(total)?;
                        if tc == 0 {
                            dc_huff
                                .get_mut(th)
                                .ok_or(DiamError::CorruptBitstream)?
                                .build(&bits, vals)?;
                        } else {
                            ac_huff
                                .get_mut(th)
                                .ok_or(DiamError::CorruptBitstream)?
                                .build(&bits, vals)?;
                        }
                    }
                }
                0xDD => {
                    if payload.len() == 2 {
                        restart_interval = be_u16_at(payload, 0)?;
                    }
                }
                0xDB => {
                    let mut r = ByteReader::new(payload);
                    while r.remaining() > 0 {
                        let pq_tq = r.read_u8()?;
                        let pq = pq_tq >> 4;
                        let tq = usize::from(pq_tq & 0x0f).min(3);
                        let qt = qtables.get_mut(tq).ok_or(DiamError::CorruptBitstream)?;
                        for &zz in &ZIGZAG {
                            let v = if pq == 0 {
                                u16::from(r.read_u8()?)
                            } else {
                                r.read_u16_be()?
                            };
                            s_set(qt, zz, v.max(1));
                        }
                    }
                }
                0xDA => {
                    let ns = usize::from(*payload.first().ok_or(DiamError::CorruptBitstream)?);
                    if ns == 0 || ns > ns_frame || payload.len() < 1 + ns * 2 + 3 {
                        return Err(DiamError::CorruptBitstream);
                    }
                    let ss = usize::from(s_at(payload, 1 + ns * 2)?);
                    let se = usize::from(s_at(payload, 2 + ns * 2)?);
                    let ah_al = s_at(payload, 3 + ns * 2)?;
                    let ah = ah_al >> 4;
                    let al = ah_al & 0x0f;
                    if ss > se || se > 63 || ah > 13 || al > 13 {
                        return Err(DiamError::CorruptBitstream);
                    }

                    let mut scan_comps = [0usize; 3];
                    let mut dc_idx = [0usize; 3];
                    let mut ac_idx = [0usize; 3];
                    let frame_comps = comps.get(..ns_frame).ok_or(DiamError::CorruptBitstream)?;
                    for i in 0..ns {
                        let cid = s_at(payload, 1 + i * 2)?;
                        let td_ta = s_at(payload, 2 + i * 2)?;
                        let sc = frame_comps
                            .iter()
                            .position(|c| c.id == cid)
                            .ok_or(DiamError::CorruptBitstream)?;
                        s_set(&mut scan_comps, i, sc);
                        s_set(&mut dc_idx, i, usize::from(td_ta >> 4).min(3));
                        s_set(&mut ac_idx, i, usize::from(td_ta & 0x0f).min(3));
                    }

                    let entropy = scans_slice.get(pos..).ok_or(DiamError::UnexpectedEof)?;
                    let mut br = JpegBitReader::new(entropy);

                    if ss == 0 {
                        // DC scan (first or refinement)
                        let mut prev_dc = [0i16; 3];
                        let mut mcu_ctr = 0usize;
                        for my in 0..mcus_y {
                            for mx in 0..mcus_x {
                                if restart_interval > 0
                                    && mcu_ctr > 0
                                    && mcu_ctr.is_multiple_of(usize::from(restart_interval))
                                {
                                    br.reset_for_restart();
                                    prev_dc = [0i16; 3];
                                }
                                mcu_ctr += 1;
                                for s_i in 0..ns {
                                    let ci = s_get(&scan_comps, s_i);
                                    let comp = *comps.get(ci).ok_or(DiamError::CorruptBitstream)?;
                                    let h_s = usize::from(comp.h_samp);
                                    let v_s = usize::from(comp.v_samp);
                                    let blocks_w = mcus_x * h_s;
                                    let dc_dec = dc_huff
                                        .get(s_get(&dc_idx, s_i))
                                        .ok_or(DiamError::CorruptBitstream)?;
                                    for by in 0..v_s {
                                        for bx in 0..h_s {
                                            let block_idx = s_get(&comp_offsets, ci)
                                                + (my * v_s + by) * blocks_w
                                                + (mx * h_s + bx);
                                            let c_off = block_idx * 128;
                                            if ah == 0 {
                                                let s = dc_dec.decode(&mut br)?;
                                                let diff = br.receive_extend(s)?;
                                                let new_dc = s_get(&prev_dc, ci).wrapping_add(diff);
                                                s_set(&mut prev_dc, ci, new_dc);
                                                let v = new_dc << al;
                                                write_i16_le(coeff_mem, c_off, v);
                                            } else {
                                                let bit = br.read_bit()? as i16;
                                                let cur = read_i16_le(coeff_mem, c_off);
                                                write_i16_le(coeff_mem, c_off, cur | (bit << al));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // AC scan (single component)
                        let ci = s_get(&scan_comps, 0);
                        let comp = *comps.get(ci).ok_or(DiamError::CorruptBitstream)?;
                        let h_s = usize::from(comp.h_samp);
                        let v_s = usize::from(comp.v_samp);
                        let blocks_x =
                            ((info.width as usize) * h_s).div_ceil(usize::from(max_h) * 8);
                        let blocks_y =
                            ((info.height as usize) * v_s).div_ceil(usize::from(max_v) * 8);
                        let blocks_w = mcus_x * h_s;
                        let ac_dec = ac_huff
                            .get(s_get(&ac_idx, 0))
                            .ok_or(DiamError::CorruptBitstream)?;
                        let mut eobrun = 0usize;
                        let mut blk_ctr = 0usize;

                        for by in 0..blocks_y {
                            for bx in 0..blocks_x {
                                if restart_interval > 0
                                    && blk_ctr > 0
                                    && blk_ctr.is_multiple_of(usize::from(restart_interval))
                                {
                                    br.reset_for_restart();
                                    eobrun = 0;
                                }
                                blk_ctr += 1;
                                let block_idx = s_get(&comp_offsets, ci) + by * blocks_w + bx;
                                let c_off = block_idx * 128;

                                if ah == 0 {
                                    if eobrun > 0 {
                                        eobrun -= 1;
                                        continue;
                                    }
                                    let mut k = ss;
                                    while k <= se {
                                        let rs = ac_dec.decode(&mut br)?;
                                        let r = usize::from(rs >> 4);
                                        let s = rs & 0x0f;
                                        if s == 0 {
                                            if r == 15 {
                                                k += 16;
                                            } else {
                                                let extra = br.read_bits(r as u8)? as usize;
                                                eobrun = (1usize << r) + extra - 1;
                                                break;
                                            }
                                        } else {
                                            k += r;
                                            if k > se || k >= 64 {
                                                return Err(DiamError::CorruptBitstream);
                                            }
                                            let val = br.receive_extend(s)? << al;
                                            let zz = s_get(&ZIGZAG, k);
                                            write_i16_le(coeff_mem, c_off + zz * 2, val);
                                            k += 1;
                                        }
                                    }
                                } else {
                                    // Successive approximation AC refinement
                                    let p1 = 1i16 << al;
                                    let m1 = (-1i16) << al;
                                    let mut k = ss;
                                    while k <= se {
                                        if eobrun > 0 {
                                            while k <= se {
                                                let off = c_off + s_get(&ZIGZAG, k) * 2;
                                                let cur = read_i16_le(coeff_mem, off);
                                                if cur != 0 && br.read_bit()? == 1 {
                                                    let adj = if cur >= 0 { p1 } else { m1 };
                                                    write_i16_le(coeff_mem, off, cur + adj);
                                                }
                                                k += 1;
                                            }
                                            eobrun -= 1;
                                            break;
                                        }
                                        let rs = ac_dec.decode(&mut br)?;
                                        let mut r = usize::from(rs >> 4);
                                        let s = rs & 0x0f;
                                        let mut new_val = 0i16;
                                        if s == 0 {
                                            if r != 15 {
                                                let extra = br.read_bits(r as u8)? as usize;
                                                eobrun = (1usize << r) + extra;
                                                continue;
                                            }
                                        } else if s == 1 {
                                            new_val = if br.read_bit()? == 1 { p1 } else { m1 };
                                        } else {
                                            return Err(DiamError::CorruptBitstream);
                                        }

                                        while k <= se {
                                            let off = c_off + s_get(&ZIGZAG, k) * 2;
                                            let cur = read_i16_le(coeff_mem, off);
                                            if cur != 0 {
                                                if br.read_bit()? == 1 {
                                                    let adj = if cur >= 0 { p1 } else { m1 };
                                                    write_i16_le(coeff_mem, off, cur + adj);
                                                }
                                            } else if r == 0 {
                                                if new_val != 0 {
                                                    write_i16_le(coeff_mem, off, new_val);
                                                }
                                                k += 1;
                                                break;
                                            } else {
                                                r -= 1;
                                            }
                                            k += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Advance past scan entropy bytes up to next marker.
                    pos += br
                        .pos
                        .saturating_sub(if br.saw_marker.is_some() { 2 } else { 0 });
                }
                _ => {}
            }
        }

        // Reconstruct RGBA from decoded progressive coefficient blocks MCU by MCU.
        let mut y_blocks = [[0u8; 64]; 4];
        let mut cb_blocks = [[128u8; 64]; 4];
        let mut cr_blocks = [[128u8; 64]; 4];
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                for ci in 0..ns_frame {
                    let comp = *comps.get(ci).ok_or(DiamError::CorruptBitstream)?;
                    let h_s = usize::from(comp.h_samp);
                    let v_s = usize::from(comp.v_samp);
                    let blocks_w = mcus_x * h_s;
                    let qt = qtables
                        .get(usize::from(comp.qt_idx))
                        .ok_or(DiamError::CorruptBitstream)?;
                    for by in 0..v_s {
                        for bx in 0..h_s {
                            let block_idx = s_get(&comp_offsets, ci)
                                + (my * v_s + by) * blocks_w
                                + (mx * h_s + bx);
                            let mut coeffs = [0i16; 64];
                            for (i, slot) in coeffs.iter_mut().enumerate() {
                                *slot = read_i16_le(coeff_mem, block_idx * 128 + i * 2);
                            }
                            let b = by * h_s + bx;
                            let target = match ci {
                                0 => y_blocks.get_mut(b).ok_or(DiamError::CorruptBitstream)?,
                                1 => cb_blocks.get_mut(b).ok_or(DiamError::CorruptBitstream)?,
                                _ => cr_blocks.get_mut(b).ok_or(DiamError::CorruptBitstream)?,
                            };
                            idct_8x8(&coeffs, qt, target);
                        }
                    }
                }
                write_mcu_to_rgba(
                    mx,
                    my,
                    mcu_w,
                    mcu_h,
                    info.width as usize,
                    info.height as usize,
                    ns_frame,
                    comps,
                    max_h,
                    max_v,
                    &y_blocks,
                    &cb_blocks,
                    &cr_blocks,
                    dst_rgba,
                );
            }
        }

        Ok(())
    })
}

#[inline]
fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    buf.get(off..off + 2)
        .and_then(|s| <[u8; 2]>::try_from(s).ok())
        .map(i16::from_le_bytes)
        .unwrap_or(0)
}

#[inline]
fn write_i16_le(buf: &mut [u8], off: usize, v: i16) {
    if let Some(dst) = buf.get_mut(off..off + 2) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

struct JpegHuffEnc {
    codes: [u16; 256],
    sizes: [u8; 256],
}

impl JpegHuffEnc {
    fn from_spec(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut codes = [0u16; 256];
        let mut sizes = [0u8; 256];
        let mut code = 0u32;
        let mut val_idx = 0usize;
        for (len_m1, &count) in bits.iter().enumerate() {
            let bit_len = (len_m1 + 1) as u8;
            for _ in 0..count {
                if let Some(&sym) = vals.get(val_idx) {
                    let idx = usize::from(sym);
                    if let (Some(c_slot), Some(s_slot)) = (codes.get_mut(idx), sizes.get_mut(idx)) {
                        *c_slot = code as u16;
                        *s_slot = bit_len;
                    }
                }
                code += 1;
                val_idx += 1;
            }
            code <<= 1;
        }
        Self { codes, sizes }
    }
}

struct JpegBitWriter<'a> {
    writer: SliceWriter<'a>,
    bit_buf: u32,
    bit_cnt: u8,
}

impl<'a> JpegBitWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            writer: SliceWriter::new(buf),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn write_bits(&mut self, bits: u16, n: u8) -> Result<(), DiamError> {
        if n > 16 {
            return Err(DiamError::CorruptBitstream);
        }
        let mask = (1u32 << n) - 1;
        self.bit_buf = (self.bit_buf << n) | (u32::from(bits) & mask);
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.bit_cnt -= 8;
            let byte = ((self.bit_buf >> self.bit_cnt) & 0xff) as u8;
            self.writer.write_u8(byte)?;
            if byte == 0xff {
                self.writer.write_u8(0x00)?;
            }
        }
        Ok(())
    }

    fn flush_stuffed(&mut self) -> Result<(), DiamError> {
        if self.bit_cnt > 0 {
            let pad = 8 - self.bit_cnt;
            self.write_bits((1u16 << pad) - 1, pad)?;
        }
        Ok(())
    }
}

fn scale_qtable(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    let mut out = [1u8; 64];
    for (slot, &b) in out.iter_mut().zip(base.iter()) {
        let v = ((u32::from(b) * scale + 50) / 100).clamp(1, 255);
        *slot = v as u8;
    }
    out
}

fn fdct_quantize(block: &[u8; 64], qtable: &[u8; 64], out: &mut [i16; 64]) {
    const COS_TABLE: [[f32; 8]; 8] = precompute_idct_cos();
    let mut tmp = [0.0f32; 64];

    for (y, tmp_row) in tmp.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        for (x, tmp_slot) in tmp_row.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for u in 0..8 {
                let px = f32::from(s_get(block, y * 8 + u)) - 128.0;
                let c = COS_TABLE
                    .get(u)
                    .and_then(|r| r.get(x))
                    .copied()
                    .unwrap_or(0.0);
                sum += px * c;
            }
            *tmp_slot = sum;
        }
    }

    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0f32;
            for y in 0..8 {
                let c = COS_TABLE
                    .get(y)
                    .and_then(|r| r.get(v))
                    .copied()
                    .unwrap_or(0.0);
                sum += s_get(&tmp, y * 8 + u) * c;
            }
            let coeff = sum * 0.25;
            let q = f32::from(s_get(qtable, v * 8 + u).max(1));
            let div = coeff / q;
            let rounded = if div >= 0.0 { div + 0.5 } else { div - 0.5 };
            let q_val = rounded.clamp(-2047.0, 2047.0) as i16;
            s_set(out, v * 8 + u, q_val);
        }
    }
}

fn bit_category(v: i16) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let bits = (16 - abs_v.leading_zeros()) as u8;
    let encoded = if v > 0 {
        abs_v
    } else {
        abs_v ^ ((1u16 << bits) - 1)
    };
    (bits, encoded)
}

fn encode_block(
    bw: &mut JpegBitWriter<'_>,
    coeffs: &[i16; 64],
    prev_dc: &mut i16,
    dc_enc: &JpegHuffEnc,
    ac_enc: &JpegHuffEnc,
) -> Result<(), DiamError> {
    let dc_val = s_get(coeffs, 0);
    let diff = dc_val.wrapping_sub(*prev_dc);
    *prev_dc = dc_val;
    let (dc_cat, dc_bits) = bit_category(diff);
    let dc_idx = usize::from(dc_cat);
    bw.write_bits(s_get(&dc_enc.codes, dc_idx), s_get(&dc_enc.sizes, dc_idx))?;
    if dc_cat > 0 {
        bw.write_bits(dc_bits, dc_cat)?;
    }

    let mut zero_run = 0u8;
    for &zz in ZIGZAG.iter().skip(1) {
        let c = s_get(coeffs, zz);
        if c == 0 {
            zero_run += 1;
        } else {
            while zero_run >= 16 {
                bw.write_bits(s_get(&ac_enc.codes, 0xF0), s_get(&ac_enc.sizes, 0xF0))?;
                zero_run -= 16;
            }
            let (ac_cat, ac_bits) = bit_category(c);
            let sym = usize::from((zero_run << 4) | ac_cat);
            bw.write_bits(s_get(&ac_enc.codes, sym), s_get(&ac_enc.sizes, sym))?;
            bw.write_bits(ac_bits, ac_cat)?;
            zero_run = 0;
        }
    }
    if zero_run > 0 {
        bw.write_bits(s_get(&ac_enc.codes, 0x00), s_get(&ac_enc.sizes, 0x00))?;
    }
    Ok(())
}

/// Encodes an RGBA8 image into a canonical, metadata-free Baseline JFIF JPEG stream.
pub fn encode_jpeg_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let expected = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < expected {
        return Err(DiamError::UnexpectedEof);
    }
    let w16 = u16::try_from(width).map_err(|_| DiamError::DimensionOverflow)?;
    let h16 = u16::try_from(height).map_err(|_| DiamError::DimensionOverflow)?;

    let q_luma = scale_qtable(&STD_LUMA_Q, quality);
    let q_chroma = scale_qtable(&STD_CHROMA_Q, quality);
    let dc_luma_enc = JpegHuffEnc::from_spec(&DC_LUMA_BITS, &DC_LUMA_VALS);
    let dc_chroma_enc = JpegHuffEnc::from_spec(&DC_CHROMA_BITS, &DC_CHROMA_VALS);
    let ac_luma_enc = JpegHuffEnc::from_spec(&AC_LUMA_BITS, &AC_LUMA_VALS);
    let ac_chroma_enc = JpegHuffEnc::from_spec(&AC_CHROMA_BITS, &AC_CHROMA_VALS);

    let mut bw = JpegBitWriter::new(out_buf);
    // SOI
    bw.writer.write_bytes(&[0xFF, 0xD8])?;
    // APP0 JFIF 1.01
    bw.writer.write_bytes(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ])?;

    // DQT Luma (0) & Chroma (1)
    bw.writer.write_bytes(&[0xFF, 0xDB, 0x00, 67, 0x00])?;
    for &zz in &ZIGZAG {
        bw.writer.write_u8(s_get(&q_luma, zz))?;
    }
    bw.writer.write_bytes(&[0xFF, 0xDB, 0x00, 67, 0x01])?;
    for &zz in &ZIGZAG {
        bw.writer.write_u8(s_get(&q_chroma, zz))?;
    }

    // SOF0 (4:4:4 when quality >= 92 for high edge fidelity, 4:2:0 otherwise)
    let subsampled = quality < 92;
    let samp_y = if subsampled { 0x22 } else { 0x11 };
    bw.writer.write_bytes(&[0xFF, 0xC0, 0x00, 17, 8])?;
    bw.writer.write_u16_be(h16)?;
    bw.writer.write_u16_be(w16)?;
    bw.writer
        .write_bytes(&[3, 1, samp_y, 0, 2, 0x11, 1, 3, 0x11, 1])?;

    // DHT helper
    let write_dht = |w: &mut SliceWriter<'_>,
                     tc_th: u8,
                     bits: &[u8; 16],
                     vals: &[u8]|
     -> Result<(), DiamError> {
        let len =
            u16::try_from(2 + 1 + 16 + vals.len()).map_err(|_| DiamError::DimensionOverflow)?;
        w.write_bytes(&[0xFF, 0xC4])?;
        w.write_u16_be(len)?;
        w.write_u8(tc_th)?;
        w.write_bytes(bits)?;
        w.write_bytes(vals)
    };
    write_dht(&mut bw.writer, 0x00, &DC_LUMA_BITS, &DC_LUMA_VALS)?;
    write_dht(&mut bw.writer, 0x10, &AC_LUMA_BITS, &AC_LUMA_VALS)?;
    write_dht(&mut bw.writer, 0x01, &DC_CHROMA_BITS, &DC_CHROMA_VALS)?;
    write_dht(&mut bw.writer, 0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS)?;

    // SOS
    bw.writer.write_bytes(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 63, 0x00,
    ])?;

    let w_us = width as usize;
    let h_us = height as usize;
    let mut prev_dc = [0i16; 3];

    if !subsampled {
        let mcus_x = w_us.div_ceil(8);
        let mcus_y = h_us.div_ceil(8);
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                let mut yb = [0u8; 64];
                let mut cbb = [128u8; 64];
                let mut crb = [128u8; 64];
                for ly in 0..8 {
                    let py = (my * 8 + ly).min(h_us - 1);
                    for lx in 0..8 {
                        let px = (mx * 8 + lx).min(w_us - 1);
                        let off = (py * w_us + px) * 4;
                        let p = rgba.get(off..off + 4).unwrap_or(&[0, 0, 0, 255]);
                        let (yv, cbv, crv) = rgb_to_ycbcr(s_get(p, 0), s_get(p, 1), s_get(p, 2));
                        s_set(&mut yb, ly * 8 + lx, yv);
                        s_set(&mut cbb, ly * 8 + lx, cbv);
                        s_set(&mut crb, ly * 8 + lx, crv);
                    }
                }
                let mut coeffs = [0i16; 64];
                fdct_quantize(&yb, &q_luma, &mut coeffs);
                let mut dc0 = s_get(&prev_dc, 0);
                encode_block(&mut bw, &coeffs, &mut dc0, &dc_luma_enc, &ac_luma_enc)?;
                s_set(&mut prev_dc, 0, dc0);
                fdct_quantize(&cbb, &q_chroma, &mut coeffs);
                let mut dc1 = s_get(&prev_dc, 1);
                encode_block(&mut bw, &coeffs, &mut dc1, &dc_chroma_enc, &ac_chroma_enc)?;
                s_set(&mut prev_dc, 1, dc1);
                fdct_quantize(&crb, &q_chroma, &mut coeffs);
                let mut dc2 = s_get(&prev_dc, 2);
                encode_block(&mut bw, &coeffs, &mut dc2, &dc_chroma_enc, &ac_chroma_enc)?;
                s_set(&mut prev_dc, 2, dc2);
            }
        }
    } else {
        let mcus_x = w_us.div_ceil(16);
        let mcus_y = h_us.div_ceil(16);
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                for by in 0..2 {
                    for bx in 0..2 {
                        let mut yb = [0u8; 64];
                        for ly in 0..8 {
                            let py = (my * 16 + by * 8 + ly).min(h_us - 1);
                            for lx in 0..8 {
                                let px = (mx * 16 + bx * 8 + lx).min(w_us - 1);
                                let off = (py * w_us + px) * 4;
                                let p = rgba.get(off..off + 4).unwrap_or(&[0, 0, 0, 255]);
                                let (yv, _, _) =
                                    rgb_to_ycbcr(s_get(p, 0), s_get(p, 1), s_get(p, 2));
                                s_set(&mut yb, ly * 8 + lx, yv);
                            }
                        }
                        let mut coeffs = [0i16; 64];
                        fdct_quantize(&yb, &q_luma, &mut coeffs);
                        let mut dc0 = s_get(&prev_dc, 0);
                        encode_block(&mut bw, &coeffs, &mut dc0, &dc_luma_enc, &ac_luma_enc)?;
                        s_set(&mut prev_dc, 0, dc0);
                    }
                }

                let mut cbb = [128u8; 64];
                let mut crb = [128u8; 64];
                for ly in 0..8 {
                    for lx in 0..8 {
                        let mut cb_sum = 0u32;
                        let mut cr_sum = 0u32;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let py = (my * 16 + ly * 2 + dy).min(h_us - 1);
                                let px = (mx * 16 + lx * 2 + dx).min(w_us - 1);
                                let off = (py * w_us + px) * 4;
                                let p = rgba.get(off..off + 4).unwrap_or(&[0, 0, 0, 255]);
                                let (_, cbv, crv) =
                                    rgb_to_ycbcr(s_get(p, 0), s_get(p, 1), s_get(p, 2));
                                cb_sum += u32::from(cbv);
                                cr_sum += u32::from(crv);
                            }
                        }
                        s_set(&mut cbb, ly * 8 + lx, ((cb_sum + 2) / 4) as u8);
                        s_set(&mut crb, ly * 8 + lx, ((cr_sum + 2) / 4) as u8);
                    }
                }
                let mut coeffs = [0i16; 64];
                fdct_quantize(&cbb, &q_chroma, &mut coeffs);
                let mut dc1 = s_get(&prev_dc, 1);
                encode_block(&mut bw, &coeffs, &mut dc1, &dc_chroma_enc, &ac_chroma_enc)?;
                s_set(&mut prev_dc, 1, dc1);
                fdct_quantize(&crb, &q_chroma, &mut coeffs);
                let mut dc2 = s_get(&prev_dc, 2);
                encode_block(&mut bw, &coeffs, &mut dc2, &dc_chroma_enc, &ac_chroma_enc)?;
                s_set(&mut prev_dc, 2, dc2);
            }
        }
    }

    bw.flush_stuffed()?;
    bw.writer.write_bytes(&[0xFF, 0xD9])?;
    Ok(bw.writer.written())
}