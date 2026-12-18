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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` OpenEXR (`.exr`) header inspection and decoder.

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// Returns `true` when `input` starts with the OpenEXR magic number (`76 2F 31 01`).
#[must_use]
pub fn is_exr(input: &[u8]) -> bool {
    input.len() >= 8 && input.get(..4) == Some(&[0x76, 0x2F, 0x31, 0x01])
}

/// Validates an OpenEXR `.exr` header.
pub fn inspect_exr_header(input: &[u8]) -> Result<(), DiamError> {
    if is_exr(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExrPixelType {
    Uint,
    Half,
    Float,
}

impl ExrPixelType {
    fn from_i32(v: i32) -> Result<Self, DiamError> {
        match v {
            0 => Ok(Self::Uint),
            1 => Ok(Self::Half),
            2 => Ok(Self::Float),
            _ => Err(DiamError::UnsupportedFormat),
        }
    }

    const fn byte_size(self) -> usize {
        match self {
            Self::Uint | Self::Float => 4,
            Self::Half => 2,
        }
    }
}

#[derive(Clone, Copy)]
struct ExrChannel {
    role: ChannelRole,
    pixel_type: ExrPixelType,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChannelRole {
    R,
    G,
    B,
    A,
    Y,
    Other,
}

fn read_cstr<'a>(input: &'a [u8], pos: &mut usize) -> Result<&'a [u8], DiamError> {
    let rest = input.get(*pos..).ok_or(DiamError::UnexpectedEof)?;
    let nul = rest
        .iter()
        .position(|&b| b == 0)
        .ok_or(DiamError::InvalidHeader)?;
    let s = rest.get(..nul).ok_or(DiamError::InvalidHeader)?;
    *pos += nul + 1;
    Ok(s)
}

fn read_u32_le(input: &[u8], pos: &mut usize) -> Result<u32, DiamError> {
    let b = input.get(*pos..*pos + 4).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
    *pos += 4;
    Ok(u32::from_le_bytes(arr))
}

fn read_i32_le(input: &[u8], pos: &mut usize) -> Result<i32, DiamError> {
    Ok(read_u32_le(input, pos)? as i32)
}

fn read_u64_le(input: &[u8], pos: &mut usize) -> Result<u64, DiamError> {
    let b = input.get(*pos..*pos + 8).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 8]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
    *pos += 8;
    Ok(u64::from_le_bytes(arr))
}

fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

fn tone_map_u8(v: f32) -> u8 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let mapped = v / (1.0 + v);
    let scaled = (mapped * 255.0 + 0.5).clamp(0.0, 255.0);
    scaled as u8
}

fn alpha_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 255;
    }
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn undo_predictor_and_interleave(buf: &mut [u8], out: &mut [u8]) {
    for i in 1..buf.len() {
        let prev = buf.get(i - 1).copied().unwrap_or(0);
        if let Some(cur) = buf.get_mut(i) {
            *cur = cur.wrapping_add(prev).wrapping_sub(128);
        }
    }
    let len = buf.len();
    let half = len.div_ceil(2);
    let mut t1 = 0usize;
    let mut t2 = half;
    let mut i = 0usize;
    while i < len {
        if let Some(d) = out.get_mut(i) {
            *d = buf.get(t1).copied().unwrap_or(0);
        }
        t1 += 1;
        i += 1;
        if i < len {
            if let Some(d) = out.get_mut(i) {
                *d = buf.get(t2).copied().unwrap_or(0);
            }
            t2 += 1;
            i += 1;
        }
    }
    if let Some(out_slice) = out.get(..len) {
        buf.copy_from_slice(out_slice);
    }
}

fn rle_decompress(
    src: &[u8],
    out: &mut [u8],
    tmp: &mut [u8],
    expected_len: usize,
) -> Result<(), DiamError> {
    let mut i = 0usize;
    let mut out_len = 0usize;
    while i < src.len() && out_len < expected_len {
        let count = src.get(i).copied().ok_or(DiamError::UnexpectedEof)? as i8;
        i += 1;
        if count < 0 {
            let n = (-i16::from(count)) as usize;
            let slice = src.get(i..i + n).ok_or(DiamError::UnexpectedEof)?;
            let dst = out
                .get_mut(out_len..out_len + n)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            dst.copy_from_slice(slice);
            out_len += n;
            i += n;
        } else {
            let n = usize::from(count as u8) + 1;
            let val = src.get(i).copied().ok_or(DiamError::UnexpectedEof)?;
            i += 1;
            for _ in 0..n {
                if out_len >= expected_len {
                    break;
                }
                if let Some(d) = out.get_mut(out_len) {
                    *d = val;
                }
                out_len += 1;
            }
        }
    }
    if out_len != expected_len {
        return Err(DiamError::InvalidHeader);
    }
    if let Some(buf) = out.get_mut(..expected_len) {
        undo_predictor_and_interleave(buf, tmp);
    }
    Ok(())
}

/// Decodes an OpenEXR (`.exr`) scanline image (uncompressed) into RGBA8 `dst_rgba`.
/// For RLE/ZIPS/ZIP compressed EXR images, use [`decode_exr_rgba_with_scratch`].
pub fn decode_exr_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    decode_exr_rgba_with_scratch(input, policy, dst_rgba, &mut [])
}

/// Decodes an OpenEXR (`.exr`) scanline image (uncompressed, RLE, ZIPS, or ZIP) into RGBA8 `dst_rgba`
/// using caller-provided `scratch` memory (at least `2 * expected_chunk_bytes` for compressed chunks).
pub fn decode_exr_rgba_with_scratch(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
    scratch: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if !is_exr(input) {
        return Err(DiamError::InvalidHeader);
    }
    let mut pos = 4usize;
    let ver_flags = read_u32_le(input, &mut pos)?;
    let version = ver_flags & 0xFF;
    if version != 2 {
        return Err(DiamError::UnsupportedFormat);
    }
    let is_tiled = (ver_flags & 0x200) != 0;
    let is_deep = (ver_flags & 0x800) != 0;
    let is_multipart = (ver_flags & 0x1000) != 0;
    if is_deep || is_multipart {
        return Err(DiamError::UnsupportedFormat);
    }

    let mut channels = [ExrChannel {
        role: ChannelRole::Other,
        pixel_type: ExrPixelType::Half,
    }; 16];
    let mut num_channels = 0usize;
    let mut compression: Option<u8> = None;
    let mut data_window: Option<(i32, i32, i32, i32)> = None;
    let mut tile_desc: Option<(u32, u32)> = None;

    loop {
        let name = read_cstr(input, &mut pos)?;
        if name.is_empty() {
            break;
        }
        let _attr_type = read_cstr(input, &mut pos)?;
        let attr_size = read_u32_le(input, &mut pos)? as usize;
        let attr_end = pos.checked_add(attr_size).ok_or(DiamError::InvalidHeader)?;
        let attr_data = input.get(pos..attr_end).ok_or(DiamError::UnexpectedEof)?;

        match name {
            b"channels" => {
                let mut cp = 0usize;
                while cp < attr_data.len() {
                    let ch_name = read_cstr(attr_data, &mut cp)?;
                    if ch_name.is_empty() {
                        break;
                    }
                    let pt = ExrPixelType::from_i32(read_i32_le(attr_data, &mut cp)?)?;
                    // Skip pLinear (1), reserved (3), xSampling (4), ySampling (4).
                    cp = cp.checked_add(12).ok_or(DiamError::InvalidHeader)?;
                    if cp > attr_data.len() {
                        return Err(DiamError::InvalidHeader);
                    }
                    let role = match ch_name {
                        b"R" => ChannelRole::R,
                        b"G" => ChannelRole::G,
                        b"B" => ChannelRole::B,
                        b"A" => ChannelRole::A,
                        b"Y" => ChannelRole::Y,
                        _ => ChannelRole::Other,
                    };
                    if num_channels < channels.len() {
                        if let Some(slot) = channels.get_mut(num_channels) {
                            *slot = ExrChannel {
                                role,
                                pixel_type: pt,
                            };
                        }
                        num_channels += 1;
                    }
                }
            }
            b"compression" => {
                compression = attr_data.first().copied();
            }
            b"dataWindow" => {
                if attr_data.len() < 16 {
                    return Err(DiamError::InvalidHeader);
                }
                let mut dp = 0usize;
                let x_min = read_i32_le(attr_data, &mut dp)?;
                let y_min = read_i32_le(attr_data, &mut dp)?;
                let x_max = read_i32_le(attr_data, &mut dp)?;
                let y_max = read_i32_le(attr_data, &mut dp)?;
                data_window = Some((x_min, y_min, x_max, y_max));
            }
            b"tiles" => {
                if attr_data.len() < 9 {
                    return Err(DiamError::InvalidHeader);
                }
                let mut tp = 0usize;
                let tx = read_u32_le(attr_data, &mut tp)?;
                let ty = read_u32_le(attr_data, &mut tp)?;
                if tx == 0 || ty == 0 {
                    return Err(DiamError::InvalidHeader);
                }
                tile_desc = Some((tx, ty));
            }
            _ => {}
        }
        pos = attr_end;
    }

    let (x_min, y_min, x_max, y_max) = data_window.ok_or(DiamError::InvalidHeader)?;
    let w_i64 = i64::from(x_max) - i64::from(x_min) + 1;
    let h_i64 = i64::from(y_max) - i64::from(y_min) + 1;
    if w_i64 <= 0 || h_i64 <= 0 || w_i64 > i64::from(u32::MAX) || h_i64 > i64::from(u32::MAX) {
        return Err(DiamError::InvalidHeader);
    }
    let w = w_i64 as u32;
    let h = h_i64 as u32;
    policy.validate_dimensions(w, h)?;
    let needed = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < needed || num_channels == 0 {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let comp = compression.ok_or(DiamError::InvalidHeader)?;
    let lines_per_chunk: u32 = match comp {
        0..=2 => 1,
        3 => 16,
        _ => return Err(DiamError::UnsupportedFormat),
    };

    let num_chunks = if is_tiled {
        let (tx, ty) = tile_desc.ok_or(DiamError::InvalidHeader)?;
        (w.div_ceil(tx) as usize)
            .checked_mul(h.div_ceil(ty) as usize)
            .ok_or(DiamError::InvalidHeader)?
    } else {
        h.div_ceil(lines_per_chunk) as usize
    };
    let offset_table_pos = pos;
    pos = offset_table_pos
        .checked_add(num_chunks.checked_mul(8).ok_or(DiamError::InvalidHeader)?)
        .ok_or(DiamError::InvalidHeader)?;
    if pos > input.len() {
        return Err(DiamError::UnexpectedEof);
    }

    let active_channels = channels.get(..num_channels).unwrap_or(&[]);

    for chunk_idx in 0..num_chunks {
        let mut off_pos = offset_table_pos + chunk_idx * 8;
        let chunk_off = read_u64_le(input, &mut off_pos)? as usize;
        let mut cp = chunk_off;
        let (col_start, row_start, tile_w, rows_in_chunk) = if is_tiled {
            let (tx, ty) = tile_desc.ok_or(DiamError::InvalidHeader)?;
            let tile_x = read_i32_le(input, &mut cp)? as usize;
            let tile_y = read_i32_le(input, &mut cp)? as usize;
            let _level_x = read_i32_le(input, &mut cp)?;
            let _level_y = read_i32_le(input, &mut cp)?;
            let cs = tile_x.saturating_mul(tx as usize);
            let rs = tile_y.saturating_mul(ty as usize);
            let tw = (w as usize).saturating_sub(cs).min(tx as usize);
            let th = (h as usize).saturating_sub(rs).min(ty as usize);
            (cs, rs, tw, th)
        } else {
            let chunk_y = read_i32_le(input, &mut cp)?;
            let rs = (i64::from(chunk_y) - i64::from(y_min)) as usize;
            let th = (h as usize)
                .saturating_sub(rs)
                .min(lines_per_chunk as usize);
            (0usize, rs, w as usize, th)
        };
        let packed_size = read_u32_le(input, &mut cp)? as usize;
        let packed_end = cp
            .checked_add(packed_size)
            .ok_or(DiamError::UnexpectedEof)?;
        let packed = input.get(cp..packed_end).ok_or(DiamError::UnexpectedEof)?;

        let row_bytes_chunk: usize = active_channels
            .iter()
            .map(|c| c.pixel_type.byte_size() * tile_w)
            .sum();
        let expected_raw = rows_in_chunk
            .checked_mul(row_bytes_chunk)
            .ok_or(DiamError::InvalidHeader)?;

        let raw: &[u8] = match comp {
            0 => {
                if packed.len() < expected_raw {
                    return Err(DiamError::UnexpectedEof);
                }
                packed
            }
            1 => {
                let needed_scratch = expected_raw
                    .checked_mul(2)
                    .ok_or(DiamError::OutputBufferTooSmall)?;
                if scratch.len() < needed_scratch {
                    return Err(DiamError::OutputBufferTooSmall);
                }
                let (out_buf, tmp_buf) = scratch.split_at_mut(expected_raw);
                rle_decompress(packed, out_buf, tmp_buf, expected_raw)?;
                out_buf
                    .get(..expected_raw)
                    .ok_or(DiamError::InvalidHeader)?
            }
            2 | 3 => {
                let needed_scratch = expected_raw
                    .checked_mul(2)
                    .ok_or(DiamError::OutputBufferTooSmall)?;
                if scratch.len() < needed_scratch {
                    return Err(DiamError::OutputBufferTooSmall);
                }
                let (out_buf, tmp_buf) = scratch.split_at_mut(expected_raw);
                let out_len = crate::deflate::zlib_decompress(packed, out_buf, expected_raw)?;
                if out_len != expected_raw {
                    return Err(DiamError::InvalidHeader);
                }
                if let Some(buf) = out_buf.get_mut(..expected_raw) {
                    undo_predictor_and_interleave(buf, tmp_buf);
                }
                out_buf
                    .get(..expected_raw)
                    .ok_or(DiamError::InvalidHeader)?
            }
            _ => return Err(DiamError::UnsupportedFormat),
        };

        for r in 0..rows_in_chunk {
            let y = row_start + r;
            let row_slice = raw
                .get(r * row_bytes_chunk..(r + 1) * row_bytes_chunk)
                .ok_or(DiamError::UnexpectedEof)?;

            // Initialize RGBA row segment with opaque black.
            let dst_row_off = y * (w as usize) * 4 + col_start * 4;
            for x in 0..tile_w {
                let o = dst_row_off + x * 4;
                if let Some([r, g, b, a]) = dst_rgba.get_mut(o..o + 4) {
                    *r = 0;
                    *g = 0;
                    *b = 0;
                    *a = 255;
                }
            }

            let mut ch_off = 0usize;
            for ch in active_channels {
                let ch_bytes = ch.pixel_type.byte_size() * tile_w;
                let ch_data = row_slice
                    .get(ch_off..ch_off + ch_bytes)
                    .ok_or(DiamError::UnexpectedEof)?;
                ch_off += ch_bytes;

                if ch.role == ChannelRole::Other {
                    continue;
                }

                for x in 0..tile_w {
                    let val: f32 = match ch.pixel_type {
                        ExrPixelType::Half => {
                            let b = ch_data
                                .get(x * 2..x * 2 + 2)
                                .and_then(|s| <[u8; 2]>::try_from(s).ok())
                                .unwrap_or([0, 0]);
                            half_to_f32(u16::from_le_bytes(b))
                        }
                        ExrPixelType::Float => {
                            let b = ch_data
                                .get(x * 4..x * 4 + 4)
                                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                                .unwrap_or([0; 4]);
                            f32::from_le_bytes(b)
                        }
                        ExrPixelType::Uint => {
                            let b = ch_data
                                .get(x * 4..x * 4 + 4)
                                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                                .unwrap_or([0; 4]);
                            u32::from_le_bytes(b) as f32 / (u32::MAX as f32)
                        }
                    };
                    let o = dst_row_off + x * 4;
                    if let Some([r, g, b, a]) = dst_rgba.get_mut(o..o + 4) {
                        match ch.role {
                            ChannelRole::R => *r = tone_map_u8(val),
                            ChannelRole::G => *g = tone_map_u8(val),
                            ChannelRole::B => *b = tone_map_u8(val),
                            ChannelRole::A => *a = alpha_to_u8(val),
                            ChannelRole::Y => {
                                let gray = tone_map_u8(val);
                                *r = gray;
                                *g = gray;
                                *b = gray;
                            }
                            ChannelRole::Other => {}
                        }
                    }
                }
            }
        }
    }

    Ok((w, h))
}

fn u8_to_half(v: u8) -> u16 {
    if v == 0 {
        return 0;
    }
    if v == 255 {
        return 0x3C00; // 1.0
    }
    let f = f32::from(v) / 255.0;
    let bits = f.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3FF;
    if exp <= 0 {
        0
    } else if exp >= 31 {
        0x7C00
    } else {
        ((exp as u16) << 10) | (mant as u16)
    }
}

fn push_bytes(out_buf: &mut [u8], pos: &mut usize, bytes: &[u8]) -> Result<(), DiamError> {
    let end = pos
        .checked_add(bytes.len())
        .ok_or(DiamError::OutputBufferTooSmall)?;
    let dst = out_buf
        .get_mut(*pos..end)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    dst.copy_from_slice(bytes);
    *pos = end;
    Ok(())
}

/// Encodes RGBA8 pixels into an uncompressed `HALF` RGBA OpenEXR (`.exr`) file.
pub fn encode_exr_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }

    let mut pos = 0usize;
    push_bytes(out_buf, &mut pos, &[0x76, 0x2F, 0x31, 0x01])?;
    push_bytes(out_buf, &mut pos, &2u32.to_le_bytes())?;

    // channels attribute: 4 channels * 18 bytes + 1 nul = 73 bytes
    push_bytes(out_buf, &mut pos, b"channels\0chlist\0")?;
    push_bytes(out_buf, &mut pos, &73u32.to_le_bytes())?;
    for name in [b"A\0", b"B\0", b"G\0", b"R\0"] {
        push_bytes(out_buf, &mut pos, name)?;
        push_bytes(out_buf, &mut pos, &1i32.to_le_bytes())?; // HALF
        push_bytes(out_buf, &mut pos, &[0u8; 4])?; // pLinear + reserved
        push_bytes(out_buf, &mut pos, &1i32.to_le_bytes())?;
        push_bytes(out_buf, &mut pos, &1i32.to_le_bytes())?;
    }
    push_bytes(out_buf, &mut pos, &[0u8])?;

    // compression attribute: 0 = NO_COMPRESSION
    push_bytes(out_buf, &mut pos, b"compression\0compression\0")?;
    push_bytes(out_buf, &mut pos, &1u32.to_le_bytes())?;
    push_bytes(out_buf, &mut pos, &[0u8])?;

    // dataWindow attribute
    push_bytes(out_buf, &mut pos, b"dataWindow\0box2i\0")?;
    push_bytes(out_buf, &mut pos, &16u32.to_le_bytes())?;
    push_bytes(out_buf, &mut pos, &0i32.to_le_bytes())?;
    push_bytes(out_buf, &mut pos, &0i32.to_le_bytes())?;
    push_bytes(out_buf, &mut pos, &((width - 1) as i32).to_le_bytes())?;
    push_bytes(out_buf, &mut pos, &((height - 1) as i32).to_le_bytes())?;
    push_bytes(out_buf, &mut pos, &[0u8])?; // end of header

    let wi = width as usize;
    let hi = height as usize;
    let chunk_data_bytes = wi * 4 * 2;
    let offset_table_pos = pos;
    let data_start = offset_table_pos
        .checked_add(hi * 8)
        .ok_or(DiamError::OutputBufferTooSmall)?;

    if out_buf.len() < data_start {
        return Err(DiamError::OutputBufferTooSmall);
    }
    pos = data_start;

    for y in 0..hi {
        let chunk_off = pos as u64;
        let ot_off = offset_table_pos + y * 8;
        if let Some(ot) = out_buf.get_mut(ot_off..ot_off + 8) {
            ot.copy_from_slice(&chunk_off.to_le_bytes());
        }
        push_bytes(out_buf, &mut pos, &(y as i32).to_le_bytes())?;
        push_bytes(out_buf, &mut pos, &(chunk_data_bytes as u32).to_le_bytes())?;

        // Write channels in alphabetical order: A, B, G, R
        for ch_idx in [3usize, 2, 1, 0] {
            for x in 0..wi {
                let px_off = (y * wi + x) * 4 + ch_idx;
                let v = rgba.get(px_off).copied().unwrap_or(0);
                push_bytes(out_buf, &mut pos, &u8_to_half(v).to_le_bytes())?;
            }
        }
    }

    Ok(pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_uncompressed_half_rgba() {
        let mut exr = [0u8; 256];
        let mut p = 0usize;
        let push = |exr: &mut [u8], p: &mut usize, s: &[u8]| {
            exr[*p..*p + s.len()].copy_from_slice(s);
            *p += s.len();
        };
        // Magic + version 2 scanline
        push(&mut exr, &mut p, &[0x76, 0x2F, 0x31, 0x01]);
        push(&mut exr, &mut p, &2u32.to_le_bytes());

        // Attribute: channels (chlist) - 4 channels * 18 bytes + 1 nul = 73 bytes
        push(&mut exr, &mut p, b"channels\0chlist\0");
        push(&mut exr, &mut p, &73u32.to_le_bytes());
        for name in [b"A\0", b"B\0", b"G\0", b"R\0"] {
            push(&mut exr, &mut p, name);
            push(&mut exr, &mut p, &1i32.to_le_bytes()); // HALF
            push(&mut exr, &mut p, &[0u8; 4]); // pLinear + reserved
            push(&mut exr, &mut p, &1i32.to_le_bytes()); // xSampling
            push(&mut exr, &mut p, &1i32.to_le_bytes()); // ySampling
        }
        push(&mut exr, &mut p, &[0u8]); // end of chlist

        // Attribute: compression (0 = NO_COMPRESSION)
        push(&mut exr, &mut p, b"compression\0compression\0");
        push(&mut exr, &mut p, &1u32.to_le_bytes());
        push(&mut exr, &mut p, &[0u8]);

        // Attribute: dataWindow (0, 0, 1, 0) -> 2x1
        push(&mut exr, &mut p, b"dataWindow\0box2i\0");
        push(&mut exr, &mut p, &16u32.to_le_bytes());
        push(&mut exr, &mut p, &0i32.to_le_bytes());
        push(&mut exr, &mut p, &0i32.to_le_bytes());
        push(&mut exr, &mut p, &1i32.to_le_bytes());
        push(&mut exr, &mut p, &0i32.to_le_bytes());

        // End of header
        push(&mut exr, &mut p, &[0u8]);

        // Offset table (1 chunk)
        let chunk_offset = p + 8;
        push(&mut exr, &mut p, &(chunk_offset as u64).to_le_bytes());

        // Chunk 0: y=0, packed_size = 2 * 4 * 2 = 16
        push(&mut exr, &mut p, &0i32.to_le_bytes());
        push(&mut exr, &mut p, &16u32.to_le_bytes());
        let one_half = 0x3C00u16.to_le_bytes(); // 1.0 in f16
        let zero_half = 0x0000u16.to_le_bytes(); // 0.0 in f16
        // A: [1.0, 1.0]
        push(&mut exr, &mut p, &one_half);
        push(&mut exr, &mut p, &one_half);
        // B: [0.0, 1.0]
        push(&mut exr, &mut p, &zero_half);
        push(&mut exr, &mut p, &one_half);
        // G: [0.0, 0.0]
        push(&mut exr, &mut p, &zero_half);
        push(&mut exr, &mut p, &zero_half);
        // R: [1.0, 0.0]
        push(&mut exr, &mut p, &one_half);
        push(&mut exr, &mut p, &zero_half);

        let mut dst = [0u8; 8];
        let (w, h) = decode_exr_rgba(&exr[..p], &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(dst, [128, 0, 0, 255, 0, 0, 128, 255]);
    }
}