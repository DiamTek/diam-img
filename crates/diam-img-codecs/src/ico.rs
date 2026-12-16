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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` Windows Icon (`.ico`) container decoder.

use diam_img_core::{
    Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport, Orientation,
    SecurityPolicy,
};

use crate::png::{decode_png_rgba, inspect_png};

fn le_u16(b: &[u8], off: usize) -> Result<u16, DiamError> {
    let s = b.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 2]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u16::from_le_bytes(arr))
}

fn le_u32(b: &[u8], off: usize) -> Result<u32, DiamError> {
    let s = b.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u32::from_le_bytes(arr))
}

fn find_largest_entry(input: &[u8]) -> Result<(u32, u32, &[u8]), DiamError> {
    if input.len() < 6 || le_u16(input, 0)? != 0 || le_u16(input, 2)? != 1 {
        return Err(DiamError::InvalidHeader);
    }
    let count = usize::from(le_u16(input, 4)?);
    if count == 0 || count > 64 {
        return Err(DiamError::InvalidHeader);
    }
    let mut best_area = 0u32;
    let mut best: Option<(u32, u32, &[u8])> = None;
    for i in 0..count {
        let off = 6 + i * 16;
        if off + 16 > input.len() {
            return Err(DiamError::UnexpectedEof);
        }
        let w = match input.get(off).copied().unwrap_or(0) {
            0 => 256u32,
            v => u32::from(v),
        };
        let h = match input.get(off + 1).copied().unwrap_or(0) {
            0 => 256u32,
            v => u32::from(v),
        };
        let size = le_u32(input, off + 8)? as usize;
        let img_off = le_u32(input, off + 12)? as usize;
        let end = img_off
            .checked_add(size)
            .ok_or(DiamError::DimensionOverflow)?;
        let payload = input.get(img_off..end).ok_or(DiamError::UnexpectedEof)?;
        let area = w * h;
        if area >= best_area {
            best_area = area;
            best = Some((w, h, payload));
        }
    }
    best.ok_or(DiamError::InvalidHeader)
}

/// Inspects an `.ico` container without decoding pixels.
pub fn inspect_ico(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    let (w, h, payload) = find_largest_entry(input)?;
    policy.validate_dimensions(w, h)?;
    if payload.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let mut rep = inspect_png(payload, policy)?;
        rep.input_format = ImageFormat::Ico;
        return Ok(rep);
    }
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Ico,
        output_format: policy.output_format,
        input_width: w,
        input_height: h,
        output_width: w,
        output_height: h,
        stripped_metadata_bytes: 0,
        stripped_icc_bytes: 0,
        stripped_trailing_bytes: 0,
        was_animated: false,
        orientation_applied: Orientation::Normal,
        color_space: CanonicalColorSpace::Srgb,
        stripped_chunk_count: 0,
        peak_arena_bytes: 0,
    })
}

/// Decodes the largest PNG or 24/32-bit DIB icon entry from an `.ico` container into `dst_rgba`.
pub fn decode_ico_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let (w, h, payload) = find_largest_entry(input)?;
    policy.validate_dimensions(w, h)?;
    if payload.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let mut rep = decode_png_rgba(payload, policy, arena, dst_rgba)?;
        rep.input_format = ImageFormat::Ico;
        return Ok(rep);
    }
    // Classic DIB/BMP icon entry: 40-byte BITMAPINFOHEADER (biHeight = 2 * h) + BGRA/BGR pixels.
    if payload.len() >= 40 && le_u32(payload, 0)? >= 40 {
        let bpp = le_u16(payload, 14)?;
        let comp = le_u32(payload, 16)?;
        if comp == 0 && matches!(bpp, 24 | 32) {
            let req = diam_img_core::checked_rgba_bytes(w, h, 4)?;
            if dst_rgba.len() < req {
                return Err(DiamError::OutputBufferTooSmall);
            }
            let bytes_pp = usize::from(bpp / 8);
            let padded_row = ((w as usize) * bytes_pp + 3) & !3;
            let dib_hdr = le_u32(payload, 0)? as usize;
            let wi = w as usize;
            let hi = h as usize;
            if dib_hdr + padded_row * hi <= payload.len() {
                for y in 0..hi {
                    let src_y = hi - 1 - y;
                    let row_off = dib_hdr + src_y * padded_row;
                    for x in 0..wi {
                        let si = row_off + x * bytes_pp;
                        let di = (y * wi + x) * 4;
                        let b = payload.get(si).copied().unwrap_or(0);
                        let g = payload.get(si + 1).copied().unwrap_or(0);
                        let r = payload.get(si + 2).copied().unwrap_or(0);
                        let a = if bytes_pp == 4 {
                            payload.get(si + 3).copied().unwrap_or(255)
                        } else {
                            255
                        };
                        if let Some(d) = dst_rgba.get_mut(di..di + 4) {
                            d.copy_from_slice(&[r, g, b, a]);
                        }
                    }
                }
                return inspect_ico(input, policy);
            }
        }
    }
    Err(DiamError::UnsupportedFormat)
}

/// Encodes RGBA8 pixels into a single-entry PNG-backed `.ico` container.
pub fn encode_ico_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    if width == 0 || height == 0 || width > 256 || height > 256 {
        return Err(DiamError::DimensionOverflow);
    }
    let header_len = 22usize;
    let tail = out_buf
        .get_mut(header_len..)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    let png_len = crate::png::encode_png_rgba(rgba, width, height, arena, tail)?;
    let png_len_u32 = u32::try_from(png_len).map_err(|_| DiamError::DimensionOverflow)?;
    let mut w = crate::bitstream::SliceWriter::new(out_buf);
    w.write_u16_le(0)?;
    w.write_u16_le(1)?;
    w.write_u16_le(1)?;
    w.write_u8(if width == 256 { 0 } else { width as u8 })?;
    w.write_u8(if height == 256 { 0 } else { height as u8 })?;
    w.write_u8(0)?;
    w.write_u8(0)?;
    w.write_u16_le(1)?;
    w.write_u16_le(32)?;
    w.write_u32_le(png_len_u32)?;
    w.write_u32_le(22)?;
    Ok(header_len + png_len)
}

/// Encodes RGBA8 pixels into a multi-size (`16`, `32`, `48`, `256` up to input size) PNG-backed `.ico`.
pub fn encode_ico_multi_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    if width == 0 || height == 0 {
        return Err(DiamError::DimensionOverflow);
    }
    let max_dim = width.min(height).min(256);
    let mut sizes = [0u32; 4];
    let mut count = 0usize;
    for s in [16u32, 32, 48, 256] {
        if s <= max_dim
            && let Some(slot) = sizes.get_mut(count)
        {
            *slot = s;
            count += 1;
        }
    }
    if count == 0 {
        return encode_ico_rgba(rgba, width.min(256), height.min(256), arena, out_buf);
    }

    let dir_size = 6 + count * 16;
    let mut data_off = dir_size;
    let mut entries = [(0u32, 0u32, 0u32); 4]; // (size, offset, len)

    for (idx, &sz) in sizes.iter().take(count).enumerate() {
        let tail = out_buf
            .get_mut(data_off..)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        let png_len = if sz == width && sz == height {
            crate::png::encode_png_rgba(rgba, sz, sz, arena, tail)?
        } else {
            let dst_bytes = diam_img_core::checked_rgba_bytes(sz, sz, 4)?;
            arena.with_alloc(dst_bytes, |resized, sub_arena| {
                diam_img_core::simd::resize_rgba_in_arena(
                    rgba,
                    width,
                    height,
                    sz,
                    sz,
                    diam_img_core::ResizeFilter::Lanczos3,
                    sub_arena,
                    resized,
                )?;
                crate::png::encode_png_rgba(resized, sz, sz, sub_arena, tail)
            })?
        };
        if let Some(slot) = entries.get_mut(idx) {
            *slot = (sz, data_off as u32, png_len as u32);
        }
        data_off += png_len;
    }

    let mut w = crate::bitstream::SliceWriter::new(out_buf);
    w.write_u16_le(0)?;
    w.write_u16_le(1)?;
    w.write_u16_le(count as u16)?;
    for &(sz, off, len) in entries.iter().take(count) {
        let b = if sz == 256 { 0 } else { sz as u8 };
        w.write_u8(b)?;
        w.write_u8(b)?;
        w.write_u8(0)?;
        w.write_u8(0)?;
        w.write_u16_le(1)?;
        w.write_u16_le(32)?;
        w.write_u32_le(len)?;
        w.write_u32_le(off)?;
    }
    Ok(data_off)
}