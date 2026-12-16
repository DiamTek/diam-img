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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` GIF (87a/89a) LZW decoder.

use diam_img_core::{
    AnimatedPolicy, Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport,
    Orientation, SecurityPolicy, checked_rgba_bytes,
};

fn le_u16(b: &[u8], off: usize) -> Result<u16, DiamError> {
    let s = b.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 2]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u16::from_le_bytes(arr))
}

struct GifInfo {
    width: u32,
    height: u32,
    gct_offset: Option<usize>,
    gct_len: usize,
    first_block_pos: usize,
}

fn inspect_gif_internal(input: &[u8], policy: &SecurityPolicy) -> Result<GifInfo, DiamError> {
    if input.len() < 13 {
        return Err(DiamError::InvalidHeader);
    }
    let sig = input.get(..6).unwrap_or(&[]);
    if sig != b"GIF87a" && sig != b"GIF89a" {
        return Err(DiamError::InvalidHeader);
    }
    let width = u32::from(le_u16(input, 6)?);
    let height = u32::from(le_u16(input, 8)?);
    policy.validate_dimensions(width, height)?;

    let packed = input.get(10).copied().unwrap_or(0);
    let has_gct = (packed & 0x80) != 0;
    let gct_len = if has_gct {
        3usize * (1usize << usize::from((packed & 0x07) + 1))
    } else {
        0
    };
    let pos = 13usize;
    let gct_offset = if has_gct {
        if pos + gct_len > input.len() {
            return Err(DiamError::UnexpectedEof);
        }
        Some(pos)
    } else {
        None
    };

    Ok(GifInfo {
        width,
        height,
        gct_offset,
        gct_len,
        first_block_pos: pos + gct_len,
    })
}

/// Inspects a GIF header without decoding LZW pixel streams.
pub fn inspect_gif(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_gif_internal(input, policy)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Gif,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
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

/// Decodes the first frame of a GIF87a/89a stream into `dst_rgba`.
pub fn decode_gif_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_gif_internal(input, policy)?;
    let req = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let mut pos = info.first_block_pos;
    let mut transparent_idx: Option<u8> = None;
    let mut frame_count = 0usize;

    while pos < input.len() {
        let block = input.get(pos).copied().unwrap_or(0x3B);
        pos += 1;
        match block {
            0x3B => break, // Trailer
            0x21 => {
                // Extension
                let label = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                pos += 1;
                if label == 0xF9 && pos + 5 <= input.len() {
                    let bsize = input.get(pos).copied().unwrap_or(0);
                    if bsize == 4 {
                        let flags = input.get(pos + 1).copied().unwrap_or(0);
                        if (flags & 0x01) != 0 {
                            transparent_idx = input.get(pos + 4).copied();
                        }
                    }
                }
                while pos < input.len() {
                    let sub_len = usize::from(input.get(pos).copied().unwrap_or(0));
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    pos = pos.checked_add(sub_len).ok_or(DiamError::UnexpectedEof)?;
                }
            }
            0x2C => {
                // Image Descriptor
                if frame_count > 0 {
                    if policy.animated == AnimatedPolicy::Reject {
                        return Err(DiamError::AnimationRejected);
                    }
                    break;
                }
                frame_count += 1;
                if pos + 9 > input.len() {
                    return Err(DiamError::UnexpectedEof);
                }
                let img_w = u32::from(le_u16(input, pos + 4)?);
                let img_h = u32::from(le_u16(input, pos + 6)?);
                let packed = input.get(pos + 8).copied().unwrap_or(0);
                pos += 9;

                let interlaced = (packed & 0x40) != 0;
                if img_w == 0 || img_h == 0 {
                    return Err(DiamError::UnsupportedFormat);
                }

                let has_lct = (packed & 0x80) != 0;
                let lct_len = if has_lct {
                    3usize * (1usize << usize::from((packed & 0x07) + 1))
                } else {
                    0
                };
                let palette = if has_lct {
                    let s = input
                        .get(pos..pos + lct_len)
                        .ok_or(DiamError::UnexpectedEof)?;
                    pos += lct_len;
                    s
                } else if let Some(g_off) = info.gct_offset {
                    input
                        .get(g_off..g_off + info.gct_len)
                        .ok_or(DiamError::UnexpectedEof)?
                } else {
                    return Err(DiamError::InvalidHeader);
                };

                let min_code_size = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                pos += 1;
                if !(2..=8).contains(&min_code_size) {
                    return Err(DiamError::CorruptBitstream);
                }

                // Decode LZW sub-blocks into RGBA.
                let px_total = (info.width as usize) * (info.height as usize);
                decode_lzw(
                    input.get(pos..).ok_or(DiamError::UnexpectedEof)?,
                    min_code_size,
                    palette,
                    transparent_idx,
                    px_total,
                    arena,
                    dst_rgba,
                )?;
                if interlaced {
                    let w_us = info.width as usize;
                    let h_us = info.height as usize;
                    let row_bytes = w_us * 4;
                    arena.with_alloc(px_total * 4, |tmp, _| {
                        if let Some(src) = dst_rgba.get(..px_total * 4) {
                            tmp.copy_from_slice(src);
                        }
                        let mut src_row = 0usize;
                        for (start, step) in [(0usize, 8usize), (4, 8), (2, 4), (1, 2)] {
                            let mut y = start;
                            while y < h_us {
                                if let (Some(s), Some(d)) = (
                                    tmp.get(src_row * row_bytes..(src_row + 1) * row_bytes),
                                    dst_rgba.get_mut(y * row_bytes..(y + 1) * row_bytes),
                                ) {
                                    d.copy_from_slice(s);
                                }
                                src_row += 1;
                                y += step;
                            }
                        }
                        Ok(())
                    })?;
                }
                break;
            }
            _ => return Err(DiamError::CorruptBitstream),
        }
    }

    if frame_count == 0 {
        return Err(DiamError::CorruptBitstream);
    }

    let mut report = inspect_gif(input, policy)?;
    report.peak_arena_bytes = arena.peak();
    Ok(report)
}

/// Encodes RGBA8 pixels into a canonical single-frame GIF89a stream using a 216-color web-safe palette.
pub fn encode_gif_rgba(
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
    w.write_bytes(b"GIF89a")?;
    w.write_u16_le(w16)?;
    w.write_u16_le(h16)?;
    w.write_u8(0xF7)?; // GCT flag=1, 8-bit color, 256 entries
    w.write_u8(0)?;
    w.write_u8(0)?;
    // 216-color 6x6x6 cube + 40 zero entries
    for r in 0..6u8 {
        for g in 0..6u8 {
            for b in 0..6u8 {
                w.write_u8(r * 51)?;
                w.write_u8(g * 51)?;
                w.write_u8(b * 51)?;
            }
        }
    }
    w.write_bytes(&[0u8; 40 * 3])?;
    // Image Descriptor
    w.write_u8(0x2C)?;
    w.write_u16_le(0)?;
    w.write_u16_le(0)?;
    w.write_u16_le(w16)?;
    w.write_u16_le(h16)?;
    w.write_u8(0)?;
    // LZW minimum code size = 8 (9-bit codes: clear=256, eoi=257)
    w.write_u8(8)?;

    let mut sub = [0u8; 255];
    let mut sub_len = 0usize;
    let mut bit_buf = 0u32;
    let mut bit_cnt = 0u8;

    let mut emit_9 =
        |code: u16, wr: &mut crate::bitstream::SliceWriter<'_>| -> Result<(), DiamError> {
            bit_buf |= u32::from(code) << bit_cnt;
            bit_cnt += 9;
            while bit_cnt >= 8 {
                if let Some(slot) = sub.get_mut(sub_len) {
                    *slot = (bit_buf & 0xFF) as u8;
                }
                sub_len += 1;
                bit_buf >>= 8;
                bit_cnt -= 8;
                if sub_len == 255 {
                    wr.write_u8(255)?;
                    wr.write_bytes(&sub)?;
                    sub_len = 0;
                }
            }
            Ok(())
        };

    emit_9(256, &mut w)?; // Clear code
    let mut since_clear = 0u16;
    for px in rgba.get(..req).unwrap_or(&[]).as_chunks::<4>().0 {
        let r = (u16::from(px.first().copied().unwrap_or(0)) * 5 + 127) / 255;
        let g = (u16::from(px.get(1).copied().unwrap_or(0)) * 5 + 127) / 255;
        let b = (u16::from(px.get(2).copied().unwrap_or(0)) * 5 + 127) / 255;
        let idx = r * 36 + g * 6 + b;
        emit_9(idx, &mut w)?;
        since_clear += 1;
        if since_clear == 200 {
            emit_9(256, &mut w)?;
            since_clear = 0;
        }
    }
    emit_9(257, &mut w)?; // EOI
    if bit_cnt > 0 {
        if let Some(slot) = sub.get_mut(sub_len) {
            *slot = (bit_buf & 0xFF) as u8;
        }
        sub_len += 1;
    }
    if sub_len > 0 {
        w.write_u8(sub_len as u8)?;
        w.write_bytes(sub.get(..sub_len).unwrap_or(&[]))?;
    }
    w.write_u8(0)?; // Block terminator
    w.write_u8(0x3B)?; // GIF Trailer
    Ok(w.written())
}

fn decode_lzw(
    mut data: &[u8],
    min_code_size: u8,
    palette: &[u8],
    transparent_idx: Option<u8>,
    px_total: usize,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let clear_code = 1u16 << min_code_size;
    let eoi_code = clear_code + 1;
    let mut code_size = min_code_size + 1;
    let mut next_code = eoi_code + 1;

    // Fixed 4096-entry LZW dictionary inside arena: prefix (u16) + suffix (u8) + stack (u8).
    arena.with_alloc(4096 * 4, |dict_buf, _| {
        let (prefixes_b, rest) = dict_buf.split_at_mut(4096 * 2);
        let (suffixes, stack) = rest.split_at_mut(4096);

        let mut bit_buf = 0u32;
        let mut bit_cnt = 0u8;
        let mut sub_rem = 0usize;
        let mut prev_code: Option<u16> = None;
        let mut first_char = 0u8;
        let mut out_px = 0usize;

        let mut next_byte = || -> Result<Option<u8>, DiamError> {
            while sub_rem == 0 {
                let len = usize::from(data.first().copied().ok_or(DiamError::UnexpectedEof)?);
                data = data.get(1..).ok_or(DiamError::UnexpectedEof)?;
                if len == 0 {
                    return Ok(None);
                }
                sub_rem = len;
            }
            let b = data.first().copied().ok_or(DiamError::UnexpectedEof)?;
            data = data.get(1..).ok_or(DiamError::UnexpectedEof)?;
            sub_rem -= 1;
            Ok(Some(b))
        };

        while out_px < px_total {
            while bit_cnt < code_size {
                let Some(b) = next_byte()? else {
                    break;
                };
                bit_buf |= u32::from(b) << bit_cnt;
                bit_cnt += 8;
            }
            if bit_cnt < code_size {
                break;
            }
            let code = (bit_buf & ((1u32 << code_size) - 1)) as u16;
            bit_buf >>= code_size;
            bit_cnt -= code_size;

            if code == clear_code {
                code_size = min_code_size + 1;
                next_code = eoi_code + 1;
                prev_code = None;
                continue;
            }
            if code == eoi_code {
                break;
            }

            let mut cur = code;
            let mut sp = 0usize;
            if cur >= next_code {
                if cur > next_code || prev_code.is_none() {
                    return Err(DiamError::CorruptBitstream);
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = first_char;
                }
                sp += 1;
                cur = prev_code.unwrap_or(0);
            }
            while cur >= clear_code {
                if sp >= 4096 {
                    return Err(DiamError::CorruptBitstream);
                }
                let suf = suffixes.get(usize::from(cur)).copied().unwrap_or(0);
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = suf;
                }
                sp += 1;
                let p_off = usize::from(cur) * 2;
                let lo = prefixes_b.get(p_off).copied().unwrap_or(0);
                let hi = prefixes_b.get(p_off + 1).copied().unwrap_or(0);
                cur = u16::from_le_bytes([lo, hi]);
            }
            first_char = cur as u8;
            if let Some(slot) = stack.get_mut(sp) {
                *slot = first_char;
            }
            sp += 1;

            for k in (0..sp).rev() {
                if out_px >= px_total {
                    break;
                }
                let idx = stack.get(k).copied().unwrap_or(0);
                let pi = usize::from(idx) * 3;
                let r = palette.get(pi).copied().unwrap_or(0);
                let g = palette.get(pi + 1).copied().unwrap_or(0);
                let b = palette.get(pi + 2).copied().unwrap_or(0);
                let a = if transparent_idx == Some(idx) { 0 } else { 255 };
                if let Some(d) = dst_rgba.get_mut(out_px * 4..out_px * 4 + 4) {
                    d.copy_from_slice(&[r, g, b, a]);
                }
                out_px += 1;
            }

            if let Some(p) = prev_code
                && next_code < 4096
            {
                let p_off = usize::from(next_code) * 2;
                if let Some(ps) = prefixes_b.get_mut(p_off..p_off + 2) {
                    ps.copy_from_slice(&p.to_le_bytes());
                }
                if let Some(ss) = suffixes.get_mut(usize::from(next_code)) {
                    *ss = first_char;
                }
                next_code += 1;
                if next_code == (1u16 << code_size) && code_size < 12 {
                    code_size += 1;
                }
            }
            prev_code = Some(code);
        }
        Ok(())
    })
}