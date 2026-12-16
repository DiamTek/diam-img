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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` QOI (Quite OK Image) decoder and encoder.

use diam_img_core::{
    Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport, Orientation,
    SecurityPolicy, checked_rgba_bytes,
};

fn be_u32(b: &[u8], off: usize) -> Result<u32, DiamError> {
    let s = b.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u32::from_be_bytes(arr))
}

/// Inspects a QOI header without decoding pixels.
pub fn inspect_qoi(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    if input.len() < 22 || input.get(..4) != Some(b"qoif") {
        return Err(DiamError::InvalidHeader);
    }
    let w = be_u32(input, 4)?;
    let h = be_u32(input, 8)?;
    let channels = input.get(12).copied().unwrap_or(0);
    if !matches!(channels, 3 | 4) {
        return Err(DiamError::InvalidHeader);
    }
    policy.validate_dimensions(w, h)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Qoi,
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

/// Decodes a QOI stream into `dst_rgba`.
pub fn decode_qoi_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    _arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let rep = inspect_qoi(input, policy)?;
    let req = checked_rgba_bytes(rep.input_width, rep.input_height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let mut index = [[0u8; 4]; 64];
    let mut px = [0u8, 0u8, 0u8, 255u8];
    let mut pos = 14usize;
    let end = input.len().saturating_sub(8);
    let mut out_px = 0usize;
    let total_px = (rep.input_width as usize) * (rep.input_height as usize);
    let mut run = 0usize;

    while out_px < total_px {
        if run > 0 {
            run -= 1;
        } else if pos < end {
            let b1 = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
            pos += 1;
            if b1 == 0xFE {
                px[0] = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                px[1] = input
                    .get(pos + 1)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?;
                px[2] = input
                    .get(pos + 2)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?;
                pos += 3;
            } else if b1 == 0xFF {
                px[0] = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                px[1] = input
                    .get(pos + 1)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?;
                px[2] = input
                    .get(pos + 2)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?;
                px[3] = input
                    .get(pos + 3)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?;
                pos += 4;
            } else {
                match b1 & 0xC0 {
                    0x00 => {
                        if let Some(entry) = index.get(usize::from(b1)) {
                            px = *entry;
                        }
                    }
                    0x40 => {
                        px[0] = px[0].wrapping_add(((b1 >> 4) & 0x03).wrapping_sub(2));
                        px[1] = px[1].wrapping_add(((b1 >> 2) & 0x03).wrapping_sub(2));
                        px[2] = px[2].wrapping_add((b1 & 0x03).wrapping_sub(2));
                    }
                    0x80 => {
                        let b2 = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                        pos += 1;
                        let vg = (b1 & 0x3F).wrapping_sub(32);
                        px[0] =
                            px[0].wrapping_add(vg.wrapping_sub(8).wrapping_add((b2 >> 4) & 0x0F));
                        px[1] = px[1].wrapping_add(vg);
                        px[2] = px[2].wrapping_add(vg.wrapping_sub(8).wrapping_add(b2 & 0x0F));
                    }
                    _ => {
                        run = usize::from(b1 & 0x3F);
                    }
                }
            }
            let hash = (usize::from(px[0]) * 3
                + usize::from(px[1]) * 5
                + usize::from(px[2]) * 7
                + usize::from(px[3]) * 11)
                & 63;
            if let Some(slot) = index.get_mut(hash) {
                *slot = px;
            }
        } else {
            return Err(DiamError::UnexpectedEof);
        }
        if let Some(d) = dst_rgba.get_mut(out_px * 4..out_px * 4 + 4) {
            d.copy_from_slice(&px);
        }
        out_px += 1;
    }
    Ok(rep)
}

/// Encodes RGBA8 pixels into a canonical QOI stream.
pub fn encode_qoi_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req {
        return Err(DiamError::UnexpectedEof);
    }
    let mut w = crate::bitstream::SliceWriter::new(out_buf);
    w.write_bytes(b"qoif")?;
    w.write_u32_be(width)?;
    w.write_u32_be(height)?;
    w.write_u8(4)?;
    w.write_u8(0)?;

    let mut index = [[0u8; 4]; 64];
    let mut prev = [0u8, 0u8, 0u8, 255u8];
    let mut run = 0u8;
    let pixels = rgba.get(..req).unwrap_or(&[]).as_chunks::<4>().0;
    for (idx, px_ref) in pixels.iter().enumerate() {
        let px = *px_ref;
        if px == prev {
            run += 1;
            if run == 62 || idx + 1 == pixels.len() {
                w.write_u8(0xC0 | (run - 1))?;
                run = 0;
            }
            continue;
        }
        if run > 0 {
            w.write_u8(0xC0 | (run - 1))?;
            run = 0;
        }
        let hash = (usize::from(px[0]) * 3
            + usize::from(px[1]) * 5
            + usize::from(px[2]) * 7
            + usize::from(px[3]) * 11)
            & 63;
        if index.get(hash) == Some(&px) {
            w.write_u8(hash as u8)?;
        } else {
            if let Some(slot) = index.get_mut(hash) {
                *slot = px;
            }
            if px[3] == prev[3] {
                w.write_u8(0xFE)?;
                w.write_u8(px[0])?;
                w.write_u8(px[1])?;
                w.write_u8(px[2])?;
            } else {
                w.write_u8(0xFF)?;
                w.write_bytes(&px)?;
            }
        }
        prev = px;
    }
    w.write_bytes(&[0, 0, 0, 0, 0, 0, 0, 1])?;
    Ok(w.written())
}