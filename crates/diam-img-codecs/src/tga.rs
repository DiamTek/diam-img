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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` Truevision TGA (uncompressed 24/32-bit) decoder.

use diam_img_core::{
    Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport, Orientation,
    SecurityPolicy, checked_rgba_bytes,
};

fn le_u16(b: &[u8], off: usize) -> Result<u16, DiamError> {
    let s = b.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 2]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u16::from_le_bytes(arr))
}

/// Inspects an uncompressed TGA header without decoding pixels.
pub fn inspect_tga(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    if input.len() < 18 {
        return Err(DiamError::InvalidHeader);
    }
    let img_type = input.get(2).copied().unwrap_or(0);
    let bpp = input.get(16).copied().unwrap_or(0);
    if !matches!(img_type, 2 | 10) || !matches!(bpp, 24 | 32) {
        return Err(DiamError::UnsupportedFormat);
    }
    let w = u32::from(le_u16(input, 12)?);
    let h = u32::from(le_u16(input, 14)?);
    policy.validate_dimensions(w, h)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Tga,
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

/// Decodes an uncompressed 24/32-bit TGA into `dst_rgba`.
pub fn decode_tga_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    _arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let rep = inspect_tga(input, policy)?;
    let req = checked_rgba_bytes(rep.input_width, rep.input_height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let id_len = usize::from(input.first().copied().unwrap_or(0));
    let bpp = usize::from(input.get(16).copied().unwrap_or(0) / 8);
    let desc = input.get(17).copied().unwrap_or(0);
    let top_down = (desc & 0x20) != 0;
    let img_type = input.get(2).copied().unwrap_or(0);
    let pix_off = 18usize
        .checked_add(id_len)
        .ok_or(DiamError::DimensionOverflow)?;
    let wi = rep.input_width as usize;
    let hi = rep.input_height as usize;

    if img_type == 10 {
        let mut pos = pix_off;
        let mut out_px = 0usize;
        let total_px = wi * hi;
        while out_px < total_px {
            let hdr = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
            pos += 1;
            let count = usize::from(hdr & 0x7F) + 1;
            if (hdr & 0x80) != 0 {
                let b = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                let g = input
                    .get(pos + 1)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?;
                let r = input
                    .get(pos + 2)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?;
                let a = if bpp == 4 {
                    input
                        .get(pos + 3)
                        .copied()
                        .ok_or(DiamError::UnexpectedEof)?
                } else {
                    255
                };
                pos += bpp;
                for _ in 0..count {
                    if out_px >= total_px {
                        break;
                    }
                    let y = if top_down {
                        out_px / wi
                    } else {
                        hi - 1 - (out_px / wi)
                    };
                    let x = out_px % wi;
                    if let Some(d) = dst_rgba.get_mut((y * wi + x) * 4..(y * wi + x) * 4 + 4) {
                        d.copy_from_slice(&[r, g, b, a]);
                    }
                    out_px += 1;
                }
            } else {
                for _ in 0..count {
                    if out_px >= total_px {
                        break;
                    }
                    let b = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                    let g = input
                        .get(pos + 1)
                        .copied()
                        .ok_or(DiamError::UnexpectedEof)?;
                    let r = input
                        .get(pos + 2)
                        .copied()
                        .ok_or(DiamError::UnexpectedEof)?;
                    let a = if bpp == 4 {
                        input
                            .get(pos + 3)
                            .copied()
                            .ok_or(DiamError::UnexpectedEof)?
                    } else {
                        255
                    };
                    pos += bpp;
                    let y = if top_down {
                        out_px / wi
                    } else {
                        hi - 1 - (out_px / wi)
                    };
                    let x = out_px % wi;
                    if let Some(d) = dst_rgba.get_mut((y * wi + x) * 4..(y * wi + x) * 4 + 4) {
                        d.copy_from_slice(&[r, g, b, a]);
                    }
                    out_px += 1;
                }
            }
        }
        return Ok(rep);
    }
    let need = pix_off
        .checked_add(wi * hi * bpp)
        .ok_or(DiamError::DimensionOverflow)?;
    if input.len() < need {
        return Err(DiamError::UnexpectedEof);
    }
    for y in 0..hi {
        let src_y = if top_down { y } else { hi - 1 - y };
        for x in 0..wi {
            let si = pix_off + (src_y * wi + x) * bpp;
            let di = (y * wi + x) * 4;
            let b = input.get(si).copied().unwrap_or(0);
            let g = input.get(si + 1).copied().unwrap_or(0);
            let r = input.get(si + 2).copied().unwrap_or(0);
            let a = if bpp == 4 {
                input.get(si + 3).copied().unwrap_or(255)
            } else {
                255
            };
            if let Some(d) = dst_rgba.get_mut(di..di + 4) {
                d.copy_from_slice(&[r, g, b, a]);
            }
        }
    }
    Ok(rep)
}

/// Encodes RGBA8 pixels into an uncompressed 32-bit top-down TGA stream.
pub fn encode_tga_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req {
        return Err(DiamError::UnexpectedEof);
    }
    let w16 = u16::try_from(width).map_err(|_| DiamError::DimensionOverflow)?;
    let h16 = u16::try_from(height).map_err(|_| DiamError::DimensionOverflow)?;
    let mut w = crate::bitstream::SliceWriter::new(out_buf);
    w.write_bytes(&[0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0])?;
    w.write_u16_le(w16)?;
    w.write_u16_le(h16)?;
    w.write_u8(32)?;
    w.write_u8(0x28)?; // top-down + 8-bit alpha
    for px in rgba.get(..req).unwrap_or(&[]).as_chunks::<4>().0 {
        w.write_u8(px.get(2).copied().unwrap_or(0))?;
        w.write_u8(px.get(1).copied().unwrap_or(0))?;
        w.write_u8(px.first().copied().unwrap_or(0))?;
        w.write_u8(px.get(3).copied().unwrap_or(255))?;
    }
    Ok(w.written())
}