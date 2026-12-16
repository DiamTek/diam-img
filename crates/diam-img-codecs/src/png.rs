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

//! Pure-Rust `#![no_std]` PNG decoder and canonical metadata-free encoder.

use diam_img_core::{
    AnimatedPolicy, Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport,
    Orientation, SecurityPolicy, checked_rgba_bytes, identify_icc_profile,
};

use crate::bitstream::{ByteReader, SliceWriter};
use crate::deflate::{StreamingZlibWriter, zlib_decompress, zlib_decompress_streaming};

const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Computes ISO 3309 / PNG CRC-32 over `chunk_type` concatenated with `data`.
#[must_use]
pub fn png_crc32(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(*b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[derive(Debug, Clone, Copy)]
struct PngHeaderInfo {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
    has_actl: bool,
    color_space: CanonicalColorSpace,
    stripped_metadata_bytes: usize,
    stripped_chunk_count: u32,
    stripped_icc_bytes: usize,
    stripped_trailing_bytes: usize,
    idat_count: usize,
    total_idat_bytes: usize,
}

fn validate_ihdr_params(
    bit_depth: u8,
    color_type: u8,
    comp: u8,
    filt: u8,
    interlace: u8,
) -> Result<(), DiamError> {
    if comp != 0 || filt != 0 || (interlace != 0 && interlace != 1) {
        return Err(DiamError::InvalidHeader);
    }
    let valid = match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
        2 | 4 | 6 => matches!(bit_depth, 8 | 16),
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        _ => false,
    };
    if !valid {
        return Err(DiamError::InvalidHeader);
    }
    Ok(())
}

fn parse_png_structure(input: &[u8], policy: &SecurityPolicy) -> Result<PngHeaderInfo, DiamError> {
    if !input.starts_with(&PNG_SIG) {
        return Err(DiamError::InvalidHeader);
    }

    let mut r = ByteReader::new(input.get(8..).ok_or(DiamError::UnexpectedEof)?);
    let first_len = usize::try_from(r.read_u32_be()?).map_err(|_| DiamError::DimensionOverflow)?;
    let first_type_bytes = r.read_bytes(4)?;
    if first_type_bytes != b"IHDR" || first_len != 13 {
        return Err(DiamError::InvalidHeader);
    }
    let ihdr_data = r.read_bytes(13)?;
    let ihdr_crc = r.read_u32_be()?;
    if png_crc32(*b"IHDR", ihdr_data) != ihdr_crc {
        return Err(DiamError::CorruptBitstream);
    }

    let mut ir = ByteReader::new(ihdr_data);
    let width = ir.read_u32_be()?;
    let height = ir.read_u32_be()?;
    let bit_depth = ir.read_u8()?;
    let color_type = ir.read_u8()?;
    let comp = ir.read_u8()?;
    let filt = ir.read_u8()?;
    let interlace = ir.read_u8()?;

    validate_ihdr_params(bit_depth, color_type, comp, filt, interlace)?;
    if interlace == 1 {
        policy.validate_progressive_dimensions(width, height)?;
    } else {
        policy.validate_dimensions(width, height)?;
    }

    let mut info = PngHeaderInfo {
        width,
        height,
        bit_depth,
        color_type,
        interlace,
        has_actl: false,
        color_space: if color_type == 0 || color_type == 4 {
            CanonicalColorSpace::Gray
        } else {
            CanonicalColorSpace::Srgb
        },
        stripped_metadata_bytes: 0,
        stripped_chunk_count: 0,
        stripped_icc_bytes: 0,
        stripped_trailing_bytes: 0,
        idat_count: 0,
        total_idat_bytes: 0,
    };

    let mut saw_iend = false;
    let mut chunk_guard = 0usize;
    while r.remaining() > 0 {
        chunk_guard += 1;
        if chunk_guard > 65_536 {
            return Err(DiamError::CorruptBitstream);
        }
        let chunk_len =
            usize::try_from(r.read_u32_be()?).map_err(|_| DiamError::DimensionOverflow)?;
        if chunk_len > policy.max_input_bytes {
            return Err(DiamError::DecompressionBomb);
        }
        let ctype_slice = r.read_bytes(4)?;
        let ctype = <[u8; 4]>::try_from(ctype_slice).map_err(|_| DiamError::CorruptBitstream)?;
        let data = r.read_bytes(chunk_len)?;
        let crc = r.read_u32_be()?;
        if png_crc32(ctype, data) != crc {
            return Err(DiamError::CorruptBitstream);
        }

        match &ctype {
            b"IDAT" => {
                info.idat_count += 1;
                info.total_idat_bytes = info
                    .total_idat_bytes
                    .checked_add(chunk_len)
                    .ok_or(DiamError::DimensionOverflow)?;
            }
            b"acTL" => {
                info.has_actl = true;
                if policy.animated == AnimatedPolicy::Reject {
                    return Err(DiamError::AnimationRejected);
                }
                info.stripped_metadata_bytes += chunk_len;
                info.stripped_chunk_count += 1;
            }
            b"iCCP" => {
                // PNG iCCP layout: profile_name (1..=79 bytes) + 0x00 + compression_method (0) + zlib_profile
                if let Some(nul_idx) = data.iter().position(|&b| b == 0)
                    && let Some(compressed) = data.get(nul_idx + 2..)
                {
                    let mut tmp = [0u8; 4096];
                    let cap = tmp.len();
                    if let Ok(len) = zlib_decompress(compressed, &mut tmp, cap)
                        && let Some(icc_slice) = tmp.get(..len)
                        && let Some(matched) = identify_icc_profile(icc_slice)
                    {
                        info.color_space = matched;
                    }
                }
                info.stripped_icc_bytes += chunk_len;
                info.stripped_chunk_count += 1;
            }
            b"tEXt" | b"zTXt" | b"iTXt" | b"eXIf" | b"tIME" | b"pHYs" | b"cHRM" | b"gAMA"
            | b"sBIT" | b"bKGD" | b"hIST" | b"sPLT" | b"fcTL" | b"fdAT" => {
                info.stripped_metadata_bytes += chunk_len;
                info.stripped_chunk_count += 1;
            }
            b"IEND" => {
                saw_iend = true;
                info.stripped_trailing_bytes = r.remaining();
                break;
            }
            _ => {
                // Unknown ancillary chunk: ignore safely and count as stripped.
                if (ctype.first().copied().unwrap_or(0) & 0x20) != 0 {
                    info.stripped_metadata_bytes += chunk_len;
                    info.stripped_chunk_count += 1;
                }
            }
        }
    }

    if !saw_iend || info.idat_count == 0 {
        return Err(DiamError::CorruptBitstream);
    }
    Ok(info)
}

/// Inspects a PNG stream header and metadata without allocating pixel buffers.
pub fn inspect_png(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    let info = parse_png_structure(input, policy)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Png,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
        color_space: info.color_space,
        orientation_applied: Orientation::Normal,
        stripped_metadata_bytes: info.stripped_metadata_bytes,
        stripped_chunk_count: info.stripped_chunk_count,
        stripped_icc_bytes: info.stripped_icc_bytes,
        stripped_trailing_bytes: info.stripped_trailing_bytes,
        was_animated: info.has_actl,
        peak_arena_bytes: 0,
    })
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = i32::from(a);
    let bi = i32::from(b);
    let ci = i32::from(c);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn unfilter_scanline(
    filter_type: u8,
    raw: &[u8],
    prev: &[u8],
    out: &mut [u8],
    bpp: usize,
) -> Result<(), DiamError> {
    if raw.len() != out.len() || prev.len() != out.len() {
        return Err(DiamError::CorruptBitstream);
    }
    match filter_type {
        0 => out.copy_from_slice(raw),
        1 => {
            for i in 0..raw.len() {
                let left = if i >= bpp {
                    out.get(i - bpp).copied().unwrap_or(0)
                } else {
                    0
                };
                let r = raw.get(i).copied().unwrap_or(0);
                if let Some(d) = out.get_mut(i) {
                    *d = r.wrapping_add(left);
                }
            }
        }
        2 => {
            for i in 0..raw.len() {
                let up = prev.get(i).copied().unwrap_or(0);
                let r = raw.get(i).copied().unwrap_or(0);
                if let Some(d) = out.get_mut(i) {
                    *d = r.wrapping_add(up);
                }
            }
        }
        3 => {
            for i in 0..raw.len() {
                let left = if i >= bpp {
                    u16::from(out.get(i - bpp).copied().unwrap_or(0))
                } else {
                    0
                };
                let up = u16::from(prev.get(i).copied().unwrap_or(0));
                let r = raw.get(i).copied().unwrap_or(0);
                if let Some(d) = out.get_mut(i) {
                    *d = r.wrapping_add(((left + up) / 2) as u8);
                }
            }
        }
        4 => {
            for i in 0..raw.len() {
                let left = if i >= bpp {
                    out.get(i - bpp).copied().unwrap_or(0)
                } else {
                    0
                };
                let up = prev.get(i).copied().unwrap_or(0);
                let up_left = if i >= bpp {
                    prev.get(i - bpp).copied().unwrap_or(0)
                } else {
                    0
                };
                let r = raw.get(i).copied().unwrap_or(0);
                if let Some(d) = out.get_mut(i) {
                    *d = r.wrapping_add(paeth_predictor(left, up, up_left));
                }
            }
        }
        _ => return Err(DiamError::CorruptBitstream),
    }
    Ok(())
}

fn channels_for_color(color_type: u8) -> usize {
    match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 0,
    }
}

fn scanline_bytes(width: u32, color_type: u8, bit_depth: u8) -> Result<usize, DiamError> {
    let ch = channels_for_color(color_type);
    let bits_per_px = ch
        .checked_mul(usize::from(bit_depth))
        .ok_or(DiamError::DimensionOverflow)?;
    let w = usize::try_from(width).map_err(|_| DiamError::DimensionOverflow)?;
    let total_bits = w
        .checked_mul(bits_per_px)
        .ok_or(DiamError::DimensionOverflow)?;
    Ok(total_bits.div_ceil(8))
}

#[allow(clippy::too_many_arguments)]
fn scanline_to_rgba8(
    scan: &[u8],
    width: u32,
    color_type: u8,
    bit_depth: u8,
    palette: &[[u8; 4]],
    palette_len: usize,
    trns_gray: Option<u16>,
    trns_rgb: Option<[u16; 3]>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let w = usize::try_from(width).map_err(|_| DiamError::DimensionOverflow)?;
    if dst_rgba.len() < w * 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }

    match (color_type, bit_depth) {
        (0, 1 | 2 | 4) => {
            let max_v = (1u16 << bit_depth) - 1;
            let mask = (1u8 << bit_depth) - 1;
            let ppb = 8 / usize::from(bit_depth);
            for x in 0..w {
                let byte = *scan.get(x / ppb).ok_or(DiamError::CorruptBitstream)?;
                let shift = (ppb - 1 - (x % ppb)) * usize::from(bit_depth);
                let sample = (byte >> shift) & mask;
                let g = ((u16::from(sample) * 255) / max_v) as u8;
                let a = if trns_gray == Some(u16::from(sample)) {
                    0
                } else {
                    255
                };
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[g, g, g, a]);
                }
            }
        }
        (0, 8) => {
            for x in 0..w {
                let g = *scan.get(x).ok_or(DiamError::CorruptBitstream)?;
                let a = if trns_gray == Some(u16::from(g)) {
                    0
                } else {
                    255
                };
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[g, g, g, a]);
                }
            }
        }
        (0, 16) => {
            for x in 0..w {
                let hi = *scan.get(x * 2).ok_or(DiamError::CorruptBitstream)?;
                let lo = *scan.get(x * 2 + 1).ok_or(DiamError::CorruptBitstream)?;
                let v16 = u16::from_be_bytes([hi, lo]);
                let a = if trns_gray == Some(v16) { 0 } else { 255 };
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[hi, hi, hi, a]);
                }
            }
        }
        (2, 8) => {
            for x in 0..w {
                let r = *scan.get(x * 3).ok_or(DiamError::CorruptBitstream)?;
                let g = *scan.get(x * 3 + 1).ok_or(DiamError::CorruptBitstream)?;
                let b = *scan.get(x * 3 + 2).ok_or(DiamError::CorruptBitstream)?;
                let a = if trns_rgb == Some([u16::from(r), u16::from(g), u16::from(b)]) {
                    0
                } else {
                    255
                };
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[r, g, b, a]);
                }
            }
        }
        (2, 16) => {
            for x in 0..w {
                let base = x * 6;
                let r16 = u16::from_be_bytes([
                    *scan.get(base).ok_or(DiamError::CorruptBitstream)?,
                    *scan.get(base + 1).ok_or(DiamError::CorruptBitstream)?,
                ]);
                let g16 = u16::from_be_bytes([
                    *scan.get(base + 2).ok_or(DiamError::CorruptBitstream)?,
                    *scan.get(base + 3).ok_or(DiamError::CorruptBitstream)?,
                ]);
                let b16 = u16::from_be_bytes([
                    *scan.get(base + 4).ok_or(DiamError::CorruptBitstream)?,
                    *scan.get(base + 5).ok_or(DiamError::CorruptBitstream)?,
                ]);
                let a = if trns_rgb == Some([r16, g16, b16]) {
                    0
                } else {
                    255
                };
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[(r16 >> 8) as u8, (g16 >> 8) as u8, (b16 >> 8) as u8, a]);
                }
            }
        }
        (3, 1 | 2 | 4 | 8) => {
            let mask = if bit_depth == 8 {
                0xff
            } else {
                (1u8 << bit_depth) - 1
            };
            let ppb = 8 / usize::from(bit_depth);
            for x in 0..w {
                let byte = *scan.get(x / ppb).ok_or(DiamError::CorruptBitstream)?;
                let shift = (ppb - 1 - (x % ppb)) * usize::from(bit_depth);
                let idx = usize::from((byte >> shift) & mask);
                if idx >= palette_len {
                    return Err(DiamError::CorruptBitstream);
                }
                let pal = palette.get(idx).copied().unwrap_or([0, 0, 0, 255]);
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&pal);
                }
            }
        }
        (4, 8) => {
            for x in 0..w {
                let g = *scan.get(x * 2).ok_or(DiamError::CorruptBitstream)?;
                let a = *scan.get(x * 2 + 1).ok_or(DiamError::CorruptBitstream)?;
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[g, g, g, a]);
                }
            }
        }
        (4, 16) => {
            for x in 0..w {
                let g = *scan.get(x * 4).ok_or(DiamError::CorruptBitstream)?;
                let a = *scan.get(x * 4 + 2).ok_or(DiamError::CorruptBitstream)?;
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[g, g, g, a]);
                }
            }
        }
        (6, 8) => {
            if let (Some(d), Some(s)) = (dst_rgba.get_mut(..w * 4), scan.get(..w * 4)) {
                d.copy_from_slice(s);
            }
        }
        (6, 16) => {
            for x in 0..w {
                let base = x * 8;
                let r = *scan.get(base).ok_or(DiamError::CorruptBitstream)?;
                let g = *scan.get(base + 2).ok_or(DiamError::CorruptBitstream)?;
                let b = *scan.get(base + 4).ok_or(DiamError::CorruptBitstream)?;
                let a = *scan.get(base + 6).ok_or(DiamError::CorruptBitstream)?;
                if let Some(px) = dst_rgba.get_mut(x * 4..x * 4 + 4) {
                    px.copy_from_slice(&[r, g, b, a]);
                }
            }
        }
        _ => return Err(DiamError::UnsupportedFormat),
    }

    Ok(())
}

/// Decodes a PNG stream into `dst_rgba` using `arena` for zlib window and scanline unfiltering,
/// enforcing strict inflation-ratio limits and returning a full [`ImageMetadataReport`].
pub fn decode_png_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let info = parse_png_structure(input, policy)?;
    let required_out = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < required_out {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let mut palette = [[0u8; 4]; 256];
    for p in &mut palette {
        p[3] = 255;
    }
    let mut palette_len = 0usize;
    let mut trns_gray: Option<u16> = None;
    let mut trns_rgb: Option<[u16; 3]> = None;

    // Locate single IDAT slice directly, or assemble multi-IDAT into arena.
    let mut single_idat: Option<&[u8]> = None;
    let mut r = ByteReader::new(input.get(8..).ok_or(DiamError::UnexpectedEof)?);
    while r.remaining() > 0 {
        let len = usize::try_from(r.read_u32_be()?).map_err(|_| DiamError::DimensionOverflow)?;
        let ctype = r.read_bytes(4)?;
        let data = r.read_bytes(len)?;
        let _crc = r.read_u32_be()?;

        match ctype {
            b"PLTE" => {
                if len == 0 || len % 3 != 0 || len / 3 > 256 {
                    return Err(DiamError::CorruptBitstream);
                }
                palette_len = len / 3;
                for i in 0..palette_len {
                    if let (Some(slot), Some(&[r, g, b])) =
                        (palette.get_mut(i), data.get(i * 3..i * 3 + 3))
                    {
                        *slot = [r, g, b, 255];
                    }
                }
            }
            b"tRNS" => match info.color_type {
                0 => {
                    if len != 2 {
                        return Err(DiamError::CorruptBitstream);
                    }
                    let arr = <[u8; 2]>::try_from(data).map_err(|_| DiamError::CorruptBitstream)?;
                    trns_gray = Some(u16::from_be_bytes(arr));
                }
                2 => {
                    if len != 6 {
                        return Err(DiamError::CorruptBitstream);
                    }
                    let [r0, r1, g0, g1, b0, b1] = *data else {
                        return Err(DiamError::CorruptBitstream);
                    };
                    let r16 = u16::from_be_bytes([r0, r1]);
                    let g16 = u16::from_be_bytes([g0, g1]);
                    let b16 = u16::from_be_bytes([b0, b1]);
                    trns_rgb = Some([r16, g16, b16]);
                }
                3 => {
                    if len > palette_len {
                        return Err(DiamError::CorruptBitstream);
                    }
                    for (i, &alpha) in data.iter().enumerate() {
                        if let Some([_, _, _, a_slot]) = palette.get_mut(i) {
                            *a_slot = alpha;
                        }
                    }
                }
                _ => return Err(DiamError::CorruptBitstream),
            },
            b"IDAT" => {
                if info.idat_count == 1 {
                    single_idat = Some(data);
                }
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if info.color_type == 3 && palette_len == 0 {
        return Err(DiamError::CorruptBitstream);
    }

    let bpp = (channels_for_color(info.color_type) * usize::from(info.bit_depth)).div_ceil(8);
    let expected_raw_bytes = compute_expected_inflated_bytes(&info)?;
    let max_inflated_bytes = expected_raw_bytes;

    if info.idat_count == 1 {
        let idat = single_idat.ok_or(DiamError::CorruptBitstream)?;
        decode_png_idat_stream(
            idat,
            &info,
            bpp,
            expected_raw_bytes,
            max_inflated_bytes,
            &palette,
            palette_len,
            trns_gray,
            trns_rgb,
            arena,
            dst_rgba,
        )?;
    } else {
        arena.with_alloc(info.total_idat_bytes, |joined, sub_arena| {
            let mut off = 0usize;
            let mut r2 = ByteReader::new(input.get(8..).ok_or(DiamError::UnexpectedEof)?);
            while r2.remaining() > 0 {
                let len =
                    usize::try_from(r2.read_u32_be()?).map_err(|_| DiamError::DimensionOverflow)?;
                let ctype = r2.read_bytes(4)?;
                let data = r2.read_bytes(len)?;
                let _crc = r2.read_u32_be()?;
                if ctype == b"IDAT" {
                    let dst = joined
                        .get_mut(off..off + len)
                        .ok_or(DiamError::ArenaExhausted)?;
                    dst.copy_from_slice(data);
                    off += len;
                } else if ctype == b"IEND" {
                    break;
                }
            }
            decode_png_idat_stream(
                joined,
                &info,
                bpp,
                expected_raw_bytes,
                max_inflated_bytes,
                &palette,
                palette_len,
                trns_gray,
                trns_rgb,
                sub_arena,
                dst_rgba,
            )
        })?;
    }

    Ok(ImageMetadataReport {
        input_format: ImageFormat::Png,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
        color_space: info.color_space,
        orientation_applied: Orientation::Normal,
        stripped_metadata_bytes: info.stripped_metadata_bytes,
        stripped_chunk_count: info.stripped_chunk_count,
        stripped_icc_bytes: info.stripped_icc_bytes,
        stripped_trailing_bytes: info.stripped_trailing_bytes,
        was_animated: info.has_actl,
        peak_arena_bytes: arena.peak(),
    })
}

fn compute_expected_inflated_bytes(info: &PngHeaderInfo) -> Result<usize, DiamError> {
    if info.interlace == 0 {
        let row_bytes = scanline_bytes(info.width, info.color_type, info.bit_depth)?
            .checked_add(1)
            .ok_or(DiamError::DimensionOverflow)?;
        let h = usize::try_from(info.height).map_err(|_| DiamError::DimensionOverflow)?;
        row_bytes.checked_mul(h).ok_or(DiamError::DimensionOverflow)
    } else {
        const X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
        const Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
        const X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
        const Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

        let mut total = 0usize;
        for ((&xs, &ys), (&xstep, &ystep)) in X_START
            .iter()
            .zip(Y_START.iter())
            .zip(X_STEP.iter().zip(Y_STEP.iter()))
        {
            if info.width > xs && info.height > ys {
                let pw = (info.width - xs).div_ceil(xstep);
                let ph = (info.height - ys).div_ceil(ystep);
                let row_bytes = scanline_bytes(pw, info.color_type, info.bit_depth)?
                    .checked_add(1)
                    .ok_or(DiamError::DimensionOverflow)?;
                let pass_bytes = row_bytes
                    .checked_mul(usize::try_from(ph).map_err(|_| DiamError::DimensionOverflow)?)
                    .ok_or(DiamError::DimensionOverflow)?;
                total = total
                    .checked_add(pass_bytes)
                    .ok_or(DiamError::DimensionOverflow)?;
            }
        }
        Ok(total)
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_png_idat_stream(
    idat: &[u8],
    info: &PngHeaderInfo,
    bpp: usize,
    expected_raw_bytes: usize,
    max_inflated_bytes: usize,
    palette: &[[u8; 4]],
    palette_len: usize,
    trns_gray: Option<u16>,
    trns_rgb: Option<[u16; 3]>,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let max_row_bytes = scanline_bytes(info.width, info.color_type, info.bit_depth)?;
    let scratch_len = max_row_bytes
        .checked_mul(3)
        .and_then(|v| v.checked_add(1))
        .ok_or(DiamError::DimensionOverflow)?;

    if info.interlace == 0 {
        let row_len_with_filter = max_row_bytes + 1;
        arena.with_alloc(scratch_len, |scratch, sub_arena| {
            let (raw_row, rest) = scratch
                .split_at_mut_checked(row_len_with_filter)
                .ok_or(DiamError::ArenaExhausted)?;
            let (prev_row, cur_row) = rest
                .split_at_mut_checked(max_row_bytes)
                .ok_or(DiamError::ArenaExhausted)?;

            let mut row_pos = 0usize;
            let mut y = 0u32;
            let mut total_bytes = 0usize;
            let mut row_rgba_tmp = [0u8; 4];

            let actual = zlib_decompress_streaming(idat, max_inflated_bytes, sub_arena, |chunk| {
                for &b in chunk {
                    total_bytes += 1;
                    if let Some(slot) = raw_row.get_mut(row_pos) {
                        *slot = b;
                    }
                    row_pos += 1;
                    if row_pos == row_len_with_filter {
                        if y >= info.height {
                            return Err(DiamError::CorruptBitstream);
                        }
                        let filt = *raw_row.first().ok_or(DiamError::CorruptBitstream)?;
                        let payload = raw_row
                            .get(1..row_len_with_filter)
                            .ok_or(DiamError::CorruptBitstream)?;
                        unfilter_scanline(filt, payload, prev_row, cur_row, bpp)?;
                        let out_stride = (info.width as usize) * 4;
                        let out_off = (y as usize) * out_stride;
                        let out_slice = dst_rgba
                            .get_mut(out_off..out_off + out_stride)
                            .ok_or(DiamError::OutputBufferTooSmall)?;
                        scanline_to_rgba8(
                            cur_row,
                            info.width,
                            info.color_type,
                            info.bit_depth,
                            palette,
                            palette_len,
                            trns_gray,
                            trns_rgb,
                            out_slice,
                        )?;
                        let _ = &mut row_rgba_tmp;
                        prev_row.copy_from_slice(cur_row);
                        row_pos = 0;
                        y += 1;
                    }
                }
                Ok(())
            })?;

            if actual < expected_raw_bytes || y != info.height || total_bytes != actual {
                return Err(DiamError::UnexpectedEof);
            }
            Ok(())
        })
    } else {
        // Adam7 interlaced PNG: bounded by `policy.max_progressive_pixels`.
        arena.with_alloc(expected_raw_bytes, |inflated, sub_arena| {
            let actual = zlib_decompress(idat, inflated, max_inflated_bytes)?;
            if actual < expected_raw_bytes {
                return Err(DiamError::UnexpectedEof);
            }
            const X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
            const Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
            const X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
            const Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

            sub_arena.with_alloc(scratch_len, |scratch, _| {
                let (prev_row, rest) = scratch
                    .split_at_mut_checked(max_row_bytes)
                    .ok_or(DiamError::ArenaExhausted)?;
                let (cur_row, _) = rest
                    .split_at_mut_checked(max_row_bytes)
                    .ok_or(DiamError::ArenaExhausted)?;

                let mut in_off = 0usize;
                for ((&xs, &ys), (&xstep, &ystep)) in X_START
                    .iter()
                    .zip(Y_START.iter())
                    .zip(X_STEP.iter().zip(Y_STEP.iter()))
                {
                    if info.width <= xs || info.height <= ys {
                        continue;
                    }
                    let pw = (info.width - xs).div_ceil(xstep);
                    let ph = (info.height - ys).div_ceil(ystep);
                    let p_row_bytes = scanline_bytes(pw, info.color_type, info.bit_depth)?;

                    prev_row.fill(0);
                    for py in 0..ph {
                        let filt = *inflated.get(in_off).ok_or(DiamError::UnexpectedEof)?;
                        in_off += 1;
                        let raw = inflated
                            .get(in_off..in_off + p_row_bytes)
                            .ok_or(DiamError::UnexpectedEof)?;
                        in_off += p_row_bytes;

                        let p_prev = prev_row
                            .get(..p_row_bytes)
                            .ok_or(DiamError::ArenaExhausted)?;
                        let p_cur = cur_row
                            .get_mut(..p_row_bytes)
                            .ok_or(DiamError::ArenaExhausted)?;
                        unfilter_scanline(filt, raw, p_prev, p_cur, bpp)?;
                        if let Some(dst_prev) = prev_row.get_mut(..p_row_bytes) {
                            dst_prev.copy_from_slice(p_cur);
                        }

                        let dst_y = ys + py * ystep;
                        let mut px_buf = [0u8; 4];
                        for px in 0..pw {
                            let dst_x = xs + px * xstep;
                            let mut one_px_scan = [0u8; 8];
                            extract_single_pixel(
                                p_cur,
                                px as usize,
                                info.color_type,
                                info.bit_depth,
                                &mut one_px_scan,
                            );
                            let slice_len = bpp.max(1);
                            let one_slice = if info.bit_depth < 8 {
                                // Scale sub-byte sample directly for 1px conversion
                                let ppb = 8 / usize::from(info.bit_depth);
                                let byte = *p_cur
                                    .get((px as usize) / ppb)
                                    .ok_or(DiamError::CorruptBitstream)?;
                                let shift =
                                    (ppb - 1 - ((px as usize) % ppb)) * usize::from(info.bit_depth);
                                let mask = (1u8 << info.bit_depth) - 1;
                                let sample = (byte >> shift) & mask;
                                one_px_scan[0] = sample << (8 - info.bit_depth);
                                &one_px_scan[..1]
                            } else {
                                one_px_scan.get(..slice_len).unwrap_or(&[])
                            };
                            scanline_to_rgba8(
                                one_slice,
                                1,
                                info.color_type,
                                info.bit_depth,
                                palette,
                                palette_len,
                                trns_gray,
                                trns_rgb,
                                &mut px_buf,
                            )?;
                            let d_idx =
                                ((dst_y as usize) * (info.width as usize) + (dst_x as usize)) * 4;
                            if let Some(dst_px) = dst_rgba.get_mut(d_idx..d_idx + 4) {
                                dst_px.copy_from_slice(&px_buf);
                            }
                        }
                    }
                }
                Ok(())
            })
        })
    }
}

fn extract_single_pixel(scan: &[u8], px: usize, color_type: u8, bit_depth: u8, out: &mut [u8; 8]) {
    if bit_depth < 8 {
        return;
    }
    let bpp = (channels_for_color(color_type) * usize::from(bit_depth)) / 8;
    let start = px * bpp;
    if let (Some(dst), Some(src)) = (out.get_mut(..bpp), scan.get(start..start + bpp)) {
        dst.copy_from_slice(src);
    }
}

fn write_png_chunk(
    writer: &mut SliceWriter<'_>,
    ctype: [u8; 4],
    data: &[u8],
) -> Result<(), DiamError> {
    let len_u32 = u32::try_from(data.len()).map_err(|_| DiamError::DimensionOverflow)?;
    writer.write_u32_be(len_u32)?;
    writer.write_bytes(&ctype)?;
    writer.write_bytes(data)?;
    writer.write_u32_be(png_crc32(ctype, data))?;
    Ok(())
}

/// Encodes an RGBA8 image (`width x height`) into a canonical, metadata-free PNG stream in `out_buf`.
pub fn encode_png_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let expected = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < expected {
        return Err(DiamError::UnexpectedEof);
    }
    if width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }

    let has_alpha = rgba
        .get(..expected)
        .unwrap_or(&[])
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[3] != 255);
    let color_type: u8 = if has_alpha { 6 } else { 2 };
    let bpp = if has_alpha { 4usize } else { 3usize };
    let row_bytes = (width as usize)
        .checked_mul(bpp)
        .ok_or(DiamError::DimensionOverflow)?;
    let _raw_len = (row_bytes + 1)
        .checked_mul(height as usize)
        .ok_or(DiamError::DimensionOverflow)?;

    let idat_payload_start = {
        let mut writer = SliceWriter::new(out_buf);
        writer.write_bytes(&PNG_SIG)?;

        let mut ihdr = [0u8; 13];
        if let Some(w_slot) = ihdr.get_mut(0..4) {
            w_slot.copy_from_slice(&width.to_be_bytes());
        }
        if let Some(h_slot) = ihdr.get_mut(4..8) {
            h_slot.copy_from_slice(&height.to_be_bytes());
        }
        if let Some(bd_slot) = ihdr.get_mut(8) {
            *bd_slot = 8;
        }
        if let Some(ct_slot) = ihdr.get_mut(9) {
            *ct_slot = color_type;
        }
        write_png_chunk(&mut writer, *b"IHDR", &ihdr)?;

        // Write IDAT header placeholder (length patched after streaming zlib blocks).
        writer.write_u32_be(0)?;
        writer.write_bytes(b"IDAT")?;
        writer.written()
    };
    let idat_len_pos = idat_payload_start - 8;

    let row_len = row_bytes + 1;
    let max_stripe_bytes = 65_536usize.max(row_len);
    let rows_per_stripe = (max_stripe_bytes / row_len).max(1).min(height as usize);
    let stripe_buf_len = rows_per_stripe * row_len;

    let idat_payload_end = arena.with_alloc(stripe_buf_len, |stripe_buf, sub_arena| {
        let mut zwriter = StreamingZlibWriter::start(out_buf, idat_payload_start)?;
        let mut y = 0usize;
        let h_usize = height as usize;
        let w_usize = width as usize;

        while y < h_usize {
            let chunk_rows = (h_usize - y).min(rows_per_stripe);
            let used_bytes = chunk_rows * row_len;
            for r in 0..chunk_rows {
                let dst_off = r * row_len;
                let dst_row = stripe_buf
                    .get_mut(dst_off..dst_off + row_len)
                    .ok_or(DiamError::ArenaExhausted)?;
                let src_off = (y + r) * w_usize * 4;
                let src_row = rgba
                    .get(src_off..src_off + w_usize * 4)
                    .ok_or(DiamError::UnexpectedEof)?;
                let up_row = if y + r > 0 {
                    rgba.get(src_off - w_usize * 4..src_off)
                } else {
                    None
                };

                let mut sad_none = 0u64;
                let mut sad_sub = 0u64;
                let mut sad_up = 0u64;
                let mut prev_px = [0u8; 4];
                for (x, px) in src_row.as_chunks::<4>().0.iter().enumerate() {
                    let up_px = up_row.and_then(|u| u.get(x * 4..x * 4 + 4));
                    for c in 0..bpp {
                        let cur = px.get(c).copied().unwrap_or(0);
                        let left = prev_px.get(c).copied().unwrap_or(0);
                        let up = up_px.and_then(|u| u.get(c).copied()).unwrap_or(0);
                        sad_none += u64::from((cur as i8).unsigned_abs());
                        sad_sub += u64::from((cur.wrapping_sub(left) as i8).unsigned_abs());
                        sad_up += u64::from((cur.wrapping_sub(up) as i8).unsigned_abs());
                        if let Some(p_slot) = prev_px.get_mut(c) {
                            *p_slot = cur;
                        }
                    }
                }

                let best_filter = if up_row.is_some() && sad_up < sad_sub && sad_up < sad_none {
                    2u8
                } else if sad_sub <= sad_none {
                    1u8
                } else {
                    0u8
                };
                if let Some(filt_slot) = dst_row.first_mut() {
                    *filt_slot = best_filter;
                }

                prev_px = [0u8; 4];
                for (x, px) in src_row.as_chunks::<4>().0.iter().enumerate() {
                    let up_px = up_row.and_then(|u| u.get(x * 4..x * 4 + 4));
                    for c in 0..bpp {
                        let cur = px.get(c).copied().unwrap_or(0);
                        let left = prev_px.get(c).copied().unwrap_or(0);
                        let up = up_px.and_then(|u| u.get(c).copied()).unwrap_or(0);
                        let val = match best_filter {
                            0 => cur,
                            1 => cur.wrapping_sub(left),
                            _ => cur.wrapping_sub(up),
                        };
                        if let Some(d) = dst_row.get_mut(1 + x * bpp + c) {
                            *d = val;
                        }
                        if let Some(p_slot) = prev_px.get_mut(c) {
                            *p_slot = cur;
                        }
                    }
                }
            }

            let is_final = y + chunk_rows == h_usize;
            let stripe_slice = stripe_buf
                .get(..used_bytes)
                .ok_or(DiamError::ArenaExhausted)?;
            zwriter.write_block(out_buf, stripe_slice, is_final, sub_arena)?;
            y += chunk_rows;
        }

        zwriter.finish(out_buf)
    })?;

    let idat_payload_len = idat_payload_end
        .checked_sub(idat_payload_start)
        .ok_or(DiamError::CorruptBitstream)?;
    let idat_len_u32 = u32::try_from(idat_payload_len).map_err(|_| DiamError::DimensionOverflow)?;

    let payload_slice = out_buf
        .get(idat_payload_start..idat_payload_end)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    let idat_crc = png_crc32(*b"IDAT", payload_slice);

    if let Some(len_dst) = out_buf.get_mut(idat_len_pos..idat_len_pos + 4) {
        len_dst.copy_from_slice(&idat_len_u32.to_be_bytes());
    }
    if let Some(crc_dst) = out_buf.get_mut(idat_payload_end..idat_payload_end + 4) {
        crc_dst.copy_from_slice(&idat_crc.to_be_bytes());
    } else {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let iend_start = idat_payload_end + 4;
    let tail = out_buf
        .get_mut(iend_start..)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    let mut end_writer = SliceWriter::new(tail);
    write_png_chunk(&mut end_writer, *b"IEND", &[])?;
    Ok(iend_start + end_writer.written())
}
