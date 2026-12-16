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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` BMP (24/32-bit uncompressed) decoder and encoder.

use diam_img_core::{
    Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport, Orientation,
    SecurityPolicy, checked_rgba_bytes,
};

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

fn le_i32(b: &[u8], off: usize) -> Result<i32, DiamError> {
    let s = b.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(i32::from_le_bytes(arr))
}

struct BmpInfo {
    width: u32,
    height: u32,
    top_down: bool,
    bpp: u16,
    compression: u32,
    pixel_offset: usize,
    trailing_bytes: usize,
}

fn inspect_bmp_internal(input: &[u8], policy: &SecurityPolicy) -> Result<BmpInfo, DiamError> {
    if input.len() < 54 || input.get(..2) != Some(b"BM") {
        return Err(DiamError::InvalidHeader);
    }
    let declared_size = le_u32(input, 2)? as usize;
    let pixel_offset = le_u32(input, 10)? as usize;
    let dib_size = le_u32(input, 14)?;
    if dib_size < 40 || pixel_offset < 14 + dib_size as usize || pixel_offset > input.len() {
        return Err(DiamError::InvalidHeader);
    }
    let w_raw = le_i32(input, 18)?;
    let h_raw = le_i32(input, 22)?;
    if w_raw <= 0 || h_raw == 0 || h_raw == i32::MIN {
        return Err(DiamError::InvalidHeader);
    }
    let width = w_raw as u32;
    let top_down = h_raw < 0;
    let height = h_raw.unsigned_abs();
    policy.validate_dimensions(width, height)?;

    let planes = le_u16(input, 26)?;
    let bpp = le_u16(input, 28)?;
    let compression = le_u32(input, 30)?;
    let valid_fmt = (compression == 0 && matches!(bpp, 1 | 4 | 8 | 16 | 24 | 32))
        || (compression == 1 && bpp == 8)
        || (compression == 2 && bpp == 4);
    if planes != 1 || !valid_fmt {
        return Err(DiamError::UnsupportedFormat);
    }

    let end = if compression == 0 {
        let row_bits = (width as usize)
            .checked_mul(usize::from(bpp))
            .ok_or(DiamError::DimensionOverflow)?;
        let padded_row = row_bits.div_ceil(32) * 4;
        let pixel_bytes = padded_row
            .checked_mul(height as usize)
            .ok_or(DiamError::DimensionOverflow)?;
        let e = pixel_offset
            .checked_add(pixel_bytes)
            .ok_or(DiamError::DimensionOverflow)?;
        if e > input.len() {
            return Err(DiamError::UnexpectedEof);
        }
        e
    } else {
        input.len()
    };
    let trailing_bytes = input.len().saturating_sub(declared_size.max(end));
    Ok(BmpInfo {
        width,
        height,
        top_down,
        bpp,
        compression,
        pixel_offset,
        trailing_bytes,
    })
}

/// Inspects a BMP header without decoding pixels.
pub fn inspect_bmp(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_bmp_internal(input, policy)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Bmp,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
        stripped_metadata_bytes: 0,
        stripped_icc_bytes: 0,
        stripped_trailing_bytes: info.trailing_bytes,
        was_animated: false,
        orientation_applied: Orientation::Normal,
        color_space: CanonicalColorSpace::Srgb,
        stripped_chunk_count: 0,
        peak_arena_bytes: 0,
    })
}

/// Decodes an uncompressed 24/32-bit BMP into `dst_rgba`.
pub fn decode_bmp_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    _arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_bmp_internal(input, policy)?;
    let req = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let dib_size = le_u32(input, 14)? as usize;
    let pal_off = 14 + dib_size;
    let wi = info.width as usize;
    let hi = info.height as usize;

    if info.compression != 0 {
        // RLE8 (1) / RLE4 (2)
        let mut x = 0usize;
        let mut y = 0usize;
        let mut pos = info.pixel_offset;
        let put_idx = |px_x: usize, px_y: usize, idx: u8, dst: &mut [u8]| {
            if px_x < wi && px_y < hi {
                let out_y = if info.top_down { px_y } else { hi - 1 - px_y };
                let pi = pal_off + usize::from(idx) * 4;
                let di = (out_y * wi + px_x) * 4;
                if let Some(d) = dst.get_mut(di..di + 4) {
                    d.copy_from_slice(&[
                        input.get(pi + 2).copied().unwrap_or(0),
                        input.get(pi + 1).copied().unwrap_or(0),
                        input.get(pi).copied().unwrap_or(0),
                        255,
                    ]);
                }
            }
        };
        while pos + 1 < input.len() && y < hi {
            let cnt = input.get(pos).copied().unwrap_or(0);
            let val = input.get(pos + 1).copied().unwrap_or(0);
            pos += 2;
            if cnt > 0 {
                for k in 0..usize::from(cnt) {
                    let idx = if info.compression == 1 {
                        val
                    } else if k % 2 == 0 {
                        val >> 4
                    } else {
                        val & 0x0F
                    };
                    put_idx(x, y, idx, dst_rgba);
                    x += 1;
                }
            } else {
                match val {
                    0 => {
                        x = 0;
                        y += 1;
                    }
                    1 => break,
                    2 => {
                        let dx = usize::from(input.get(pos).copied().unwrap_or(0));
                        let dy = usize::from(input.get(pos + 1).copied().unwrap_or(0));
                        pos += 2;
                        x += dx;
                        y += dy;
                    }
                    n => {
                        let n_us = usize::from(n);
                        let bytes = if info.compression == 1 {
                            n_us
                        } else {
                            n_us.div_ceil(2)
                        };
                        for k in 0..n_us {
                            let idx = if info.compression == 1 {
                                input.get(pos + k).copied().unwrap_or(0)
                            } else {
                                let b = input.get(pos + k / 2).copied().unwrap_or(0);
                                if k % 2 == 0 { b >> 4 } else { b & 0x0F }
                            };
                            put_idx(x, y, idx, dst_rgba);
                            x += 1;
                        }
                        pos += bytes + (bytes % 2);
                    }
                }
            }
        }
        return inspect_bmp(input, policy);
    }

    let row_bits = (info.width as usize) * usize::from(info.bpp);
    let padded_row = row_bits.div_ceil(32) * 4;

    for y in 0..hi {
        let src_row_idx = if info.top_down { y } else { hi - 1 - y };
        let row_off = info.pixel_offset + src_row_idx * padded_row;
        for x in 0..wi {
            let (r, g, b, a) = match info.bpp {
                1 | 4 | 8 => {
                    let bit_idx = x * usize::from(info.bpp);
                    let byte = input.get(row_off + bit_idx / 8).copied().unwrap_or(0);
                    let idx = match info.bpp {
                        1 => (byte >> (7 - (bit_idx % 8))) & 1,
                        4 => (byte >> (4 - (bit_idx % 8))) & 0x0F,
                        _ => byte,
                    };
                    let pi = pal_off + usize::from(idx) * 4;
                    (
                        input.get(pi + 2).copied().unwrap_or(0),
                        input.get(pi + 1).copied().unwrap_or(0),
                        input.get(pi).copied().unwrap_or(0),
                        255,
                    )
                }
                16 => {
                    let v = le_u16(input, row_off + x * 2).unwrap_or(0);
                    let r = (((v >> 10) & 0x1F) * 255 / 31) as u8;
                    let g = (((v >> 5) & 0x1F) * 255 / 31) as u8;
                    let b = ((v & 0x1F) * 255 / 31) as u8;
                    (r, g, b, 255)
                }
                _ => {
                    let bytes_pp = usize::from(info.bpp / 8);
                    let si = row_off + x * bytes_pp;
                    let b = input.get(si).copied().unwrap_or(0);
                    let g = input.get(si + 1).copied().unwrap_or(0);
                    let r = input.get(si + 2).copied().unwrap_or(0);
                    let a = if bytes_pp == 4 {
                        input.get(si + 3).copied().unwrap_or(255)
                    } else {
                        255
                    };
                    (r, g, b, a)
                }
            };
            let di = (y * wi + x) * 4;
            if let Some(d) = dst_rgba.get_mut(di..di + 4) {
                d.copy_from_slice(&[r, g, b, a]);
            }
        }
    }

    let report = inspect_bmp(input, policy)?;
    Ok(report)
}

/// Encodes RGBA8 pixels into a canonical 32-bit uncompressed BMP.
pub fn encode_bmp_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req {
        return Err(DiamError::UnexpectedEof);
    }
    let total = 54usize
        .checked_add(req)
        .ok_or(DiamError::DimensionOverflow)?;
    if out_buf.len() < total {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let total_u32 = u32::try_from(total).map_err(|_| DiamError::DimensionOverflow)?;
    let req_u32 = u32::try_from(req).map_err(|_| DiamError::DimensionOverflow)?;
    let mut w = crate::bitstream::SliceWriter::new(out_buf);
    w.write_bytes(b"BM")?;
    w.write_u32_le(total_u32)?;
    w.write_u32_le(0)?;
    w.write_u32_le(54)?;
    w.write_u32_le(40)?;
    w.write_u32_le(width)?;
    w.write_u32_le(height)?;
    w.write_u16_le(1)?;
    w.write_u16_le(32)?;
    w.write_u32_le(0)?;
    w.write_u32_le(req_u32)?;
    w.write_bytes(&[0u8; 16])?;
    let wi = width as usize;
    let hi = height as usize;
    for y in 0..hi {
        let src_y = hi - 1 - y;
        for x in 0..wi {
            let si = (src_y * wi + x) * 4;
            let di = 54 + (y * wi + x) * 4;
            if let (Some(s), Some(d)) = (rgba.get(si..si + 4), out_buf.get_mut(di..di + 4)) {
                let r = s.first().copied().unwrap_or(0);
                let g = s.get(1).copied().unwrap_or(0);
                let b = s.get(2).copied().unwrap_or(0);
                let a = s.get(3).copied().unwrap_or(255);
                d.copy_from_slice(&[b, g, r, a]);
            }
        }
    }
    Ok(total)
}