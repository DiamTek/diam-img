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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` TIFF header/container inspection.

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// Returns `true` when `input` starts with a valid little-endian or big-endian TIFF header.
#[must_use]
pub fn is_tiff(input: &[u8]) -> bool {
    input.len() >= 4
        && (input.get(..4) == Some(&[b'I', b'I', 42, 0])
            || input.get(..4) == Some(&[b'M', b'M', 0, 42]))
}

/// Validates a TIFF header.
pub fn inspect_tiff_header(input: &[u8]) -> Result<(), DiamError> {
    if is_tiff(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

/// Encodes RGBA8 pixels into an uncompressed little-endian baseline TIFF stream.
pub fn encode_tiff_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req {
        return Err(DiamError::UnexpectedEof);
    }
    let req_u32 = u32::try_from(req).map_err(|_| DiamError::DimensionOverflow)?;
    let mut w = crate::bitstream::SliceWriter::new(out_buf);
    // 8-byte TIFF header: "II", 42, IFD0 offset = 8 + req_u32
    let ifd_off = 8u32
        .checked_add(req_u32)
        .ok_or(DiamError::DimensionOverflow)?;
    w.write_bytes(b"II")?;
    w.write_u16_le(42)?;
    w.write_u32_le(ifd_off)?;
    w.write_bytes(rgba.get(..req).unwrap_or(&[]))?;

    // Minimal IFD0 with 7 entries (no metadata/EXIF).
    w.write_u16_le(7)?;
    let write_tag = |wr: &mut crate::bitstream::SliceWriter<'_>,
                     tag: u16,
                     ty: u16,
                     cnt: u32,
                     val: u32|
     -> Result<(), DiamError> {
        wr.write_u16_le(tag)?;
        wr.write_u16_le(ty)?;
        wr.write_u32_le(cnt)?;
        wr.write_u32_le(val)
    };
    write_tag(&mut w, 0x0100, 4, 1, width)?; // ImageWidth
    write_tag(&mut w, 0x0101, 4, 1, height)?; // ImageLength
    write_tag(&mut w, 0x0103, 3, 1, 1)?; // Compression = None
    write_tag(&mut w, 0x0106, 3, 1, 2)?; // PhotometricInterpretation = RGB
    write_tag(&mut w, 0x0111, 4, 1, 8)?; // StripOffsets = 8
    write_tag(&mut w, 0x0115, 3, 1, 4)?; // SamplesPerPixel = 4
    write_tag(&mut w, 0x0117, 4, 1, req_u32)?; // StripByteCounts
    w.write_u32_le(0)?; // Next IFD = 0
    Ok(w.written())
}

/// Decodes an uncompressed baseline 8-bit RGB/RGBA TIFF into `dst_rgba`, returning `(width, height)`.
pub fn decode_tiff_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut diam_img_core::Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if !is_tiff(input) || input.len() < 8 {
        return Err(DiamError::InvalidHeader);
    }
    let le = input.get(..2) == Some(b"II");
    let rd_u16 = |off: usize| -> Result<u16, DiamError> {
        let s = input.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
        let arr = <[u8; 2]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
        Ok(if le {
            u16::from_le_bytes(arr)
        } else {
            u16::from_be_bytes(arr)
        })
    };
    let rd_u32 = |off: usize| -> Result<u32, DiamError> {
        let s = input.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
        let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
        Ok(if le {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        })
    };

    let ifd_off = rd_u32(4)? as usize;
    let count = usize::from(rd_u16(ifd_off)?).min(64);
    let mut width = 0u32;
    let mut height = 0u32;
    let mut compression = 1u32;
    let mut strip_off = 0usize;
    let mut spp = 3u32;
    let mut tile_w = 0u32;
    let mut tile_h = 0u32;
    let mut tile_off = 0usize;

    for i in 0..count {
        let off = ifd_off + 2 + i * 12;
        let tag = rd_u16(off)?;
        let ty = rd_u16(off + 2)?;
        let val = if ty == 3 {
            u32::from(rd_u16(off + 8)?)
        } else {
            rd_u32(off + 8)?
        };
        match tag {
            0x0100 => width = val,
            0x0101 => height = val,
            0x0103 => compression = val,
            0x0111 => strip_off = val as usize,
            0x0115 => spp = val,
            0x0142 => tile_w = val,
            0x0143 => tile_h = val,
            0x0144 => tile_off = val as usize,
            _ => {}
        }
    }
    if !matches!(compression, 1 | 5 | 7 | 8 | 32773 | 32946)
        || !matches!(spp, 3 | 4)
        || width == 0
        || height == 0
    {
        return Err(DiamError::UnsupportedFormat);
    }
    policy.validate_dimensions(width, height)?;
    let req = checked_rgba_bytes(width, height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let px_count = (width as usize) * (height as usize);
    let src_len = px_count
        .checked_mul(spp as usize)
        .ok_or(DiamError::DimensionOverflow)?;
    if tile_w > 0 && tile_h > 0 && compression == 1 {
        let tw = tile_w as usize;
        let th = tile_h as usize;
        let wi = width as usize;
        let hi = height as usize;
        let tiles_x = wi.div_ceil(tw);
        let tiles_y = hi.div_ceil(th);
        let tile_bytes = tw
            .checked_mul(th)
            .and_then(|v| v.checked_mul(spp as usize))
            .ok_or(DiamError::DimensionOverflow)?;
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let t_idx = ty * tiles_x + tx;
                let off = if tiles_x * tiles_y == 1 {
                    tile_off
                } else {
                    rd_u32(tile_off + t_idx * 4)? as usize
                };
                let tile = input
                    .get(off..off.saturating_add(tile_bytes))
                    .ok_or(DiamError::UnexpectedEof)?;
                for py in 0..th {
                    let dy = ty * th + py;
                    if dy >= hi {
                        break;
                    }
                    for px in 0..tw {
                        let dx = tx * tw + px;
                        if dx >= wi {
                            break;
                        }
                        let si = (py * tw + px) * (spp as usize);
                        let r = tile.get(si).copied().unwrap_or(0);
                        let g = tile.get(si + 1).copied().unwrap_or(0);
                        let b = tile.get(si + 2).copied().unwrap_or(0);
                        let a = if spp == 4 {
                            tile.get(si + 3).copied().unwrap_or(255)
                        } else {
                            255
                        };
                        if let Some(d) =
                            dst_rgba.get_mut((dy * wi + dx) * 4..(dy * wi + dx) * 4 + 4)
                        {
                            d.copy_from_slice(&[r, g, b, a]);
                        }
                    }
                }
            }
        }
        return Ok((width, height));
    }
    if compression == 5 {
        let compressed = input.get(strip_off..).ok_or(DiamError::UnexpectedEof)?;
        arena.with_alloc(src_len, |raw_buf, sub_arena| {
            decode_tiff_lzw(compressed, raw_buf, sub_arena)?;
            for i in 0..px_count {
                let si = i * (spp as usize);
                let r = raw_buf.get(si).copied().unwrap_or(0);
                let g = raw_buf.get(si + 1).copied().unwrap_or(0);
                let b = raw_buf.get(si + 2).copied().unwrap_or(0);
                let a = if spp == 4 {
                    raw_buf.get(si + 3).copied().unwrap_or(255)
                } else {
                    255
                };
                if let Some(d) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
                    d.copy_from_slice(&[r, g, b, a]);
                }
            }
            Ok(())
        })?;
        return Ok((width, height));
    }
    if compression == 7 {
        let jpeg_data = input.get(strip_off..).ok_or(DiamError::UnexpectedEof)?;
        crate::jpeg::decode_jpeg_rgba(jpeg_data, policy, arena, dst_rgba)?;
        return Ok((width, height));
    }
    if compression == 8 || compression == 32946 {
        let compressed = input.get(strip_off..).ok_or(DiamError::UnexpectedEof)?;
        arena.with_alloc(src_len, |raw_buf, _| {
            let written = crate::deflate::zlib_decompress(compressed, raw_buf, 100)?;
            if written < src_len {
                return Err(DiamError::UnexpectedEof);
            }
            for i in 0..px_count {
                let si = i * (spp as usize);
                let r = raw_buf.get(si).copied().unwrap_or(0);
                let g = raw_buf.get(si + 1).copied().unwrap_or(0);
                let b = raw_buf.get(si + 2).copied().unwrap_or(0);
                let a = if spp == 4 {
                    raw_buf.get(si + 3).copied().unwrap_or(255)
                } else {
                    255
                };
                if let Some(d) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
                    d.copy_from_slice(&[r, g, b, a]);
                }
            }
            Ok(())
        })?;
        return Ok((width, height));
    }
    if compression == 32773 {
        // PackBits RLE into dst_rgba (temporarily unpacking RGB/RGBA).
        let mut pos = strip_off;
        let mut out_i = 0usize;
        while out_i < src_len {
            let n = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)? as i8;
            pos += 1;
            if n >= 0 {
                let cnt = usize::from(n as u8) + 1;
                for _ in 0..cnt {
                    if out_i >= src_len {
                        break;
                    }
                    let b = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                    pos += 1;
                    if let Some(s) = dst_rgba.get_mut(out_i) {
                        *s = b;
                    }
                    out_i += 1;
                }
            } else if n != -128 {
                let cnt = usize::from((-n) as u8) + 1;
                let b = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                pos += 1;
                for _ in 0..cnt {
                    if out_i >= src_len {
                        break;
                    }
                    if let Some(s) = dst_rgba.get_mut(out_i) {
                        *s = b;
                    }
                    out_i += 1;
                }
            }
        }
        if spp == 3 {
            for i in (0..px_count).rev() {
                let si = i * 3;
                let r = dst_rgba.get(si).copied().unwrap_or(0);
                let g = dst_rgba.get(si + 1).copied().unwrap_or(0);
                let b = dst_rgba.get(si + 2).copied().unwrap_or(0);
                if let Some(d) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
                    d.copy_from_slice(&[r, g, b, 255]);
                }
            }
        }
        return Ok((width, height));
    }
    let src = input
        .get(strip_off..strip_off.saturating_add(src_len))
        .ok_or(DiamError::UnexpectedEof)?;
    for i in 0..px_count {
        let si = i * (spp as usize);
        let r = src.get(si).copied().unwrap_or(0);
        let g = src.get(si + 1).copied().unwrap_or(0);
        let b = src.get(si + 2).copied().unwrap_or(0);
        let a = if spp == 4 {
            src.get(si + 3).copied().unwrap_or(255)
        } else {
            255
        };
        if let Some(d) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
            d.copy_from_slice(&[r, g, b, a]);
        }
    }
    Ok((width, height))
}

/// MSB-first TIFF LZW (9..=12-bit) decoder inside `arena`.
fn decode_tiff_lzw(
    data: &[u8],
    out: &mut [u8],
    arena: &mut diam_img_core::Arena<'_>,
) -> Result<(), DiamError> {
    arena.with_alloc(4096 * 4, |dict_buf, _| {
        let (prefixes_b, rest) = dict_buf.split_at_mut(4096 * 2);
        let (suffixes, stack) = rest.split_at_mut(4096);
        let mut pos = 0usize;
        let mut bit_buf = 0u32;
        let mut bit_cnt = 0u8;
        let mut code_size = 9u8;
        let mut next_code = 258u16;
        let mut prev_code: Option<u16> = None;
        let mut first_char = 0u8;
        let mut out_i = 0usize;

        while out_i < out.len() {
            while bit_cnt < code_size {
                let Some(&b) = data.get(pos) else { break };
                pos += 1;
                bit_buf = (bit_buf << 8) | u32::from(b);
                bit_cnt += 8;
            }
            if bit_cnt < code_size {
                break;
            }
            bit_cnt -= code_size;
            let code = ((bit_buf >> bit_cnt) & ((1u32 << code_size) - 1)) as u16;
            if code == 256 {
                code_size = 9;
                next_code = 258;
                prev_code = None;
                continue;
            }
            if code == 257 {
                break;
            }
            let mut cur = code;
            let mut sp = 0usize;
            if cur >= next_code {
                if cur > next_code || prev_code.is_none() {
                    return Err(DiamError::CorruptBitstream);
                }
                if let Some(s) = stack.get_mut(sp) {
                    *s = first_char;
                }
                sp += 1;
                cur = prev_code.unwrap_or(0);
            }
            while cur >= 256 {
                if sp >= 4096 {
                    return Err(DiamError::CorruptBitstream);
                }
                let suf = suffixes.get(usize::from(cur)).copied().unwrap_or(0);
                if let Some(s) = stack.get_mut(sp) {
                    *s = suf;
                }
                sp += 1;
                let p_off = usize::from(cur) * 2;
                cur = u16::from_le_bytes([
                    prefixes_b.get(p_off).copied().unwrap_or(0),
                    prefixes_b.get(p_off + 1).copied().unwrap_or(0),
                ]);
            }
            first_char = cur as u8;
            if let Some(s) = stack.get_mut(sp) {
                *s = first_char;
            }
            sp += 1;
            for k in (0..sp).rev() {
                if out_i >= out.len() {
                    break;
                }
                if let Some(s) = out.get_mut(out_i) {
                    *s = stack.get(k).copied().unwrap_or(0);
                }
                out_i += 1;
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
                if next_code == (1u16 << code_size) - 1 && code_size < 12 {
                    code_size += 1;
                }
            }
            prev_code = Some(code);
        }
        Ok(())
    })
}