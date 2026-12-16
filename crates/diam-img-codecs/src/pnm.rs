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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` Netpbm (`P5` PGM / `P6` PPM) decoder and encoder.

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

fn next_token<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8], DiamError> {
    while *pos < data.len() {
        let b = data.get(*pos).copied().unwrap_or(0);
        if b.is_ascii_whitespace() {
            *pos += 1;
        } else if b == b'#' {
            while *pos < data.len() && data.get(*pos).copied() != Some(b'\n') {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < data.len() {
        let b = data.get(*pos).copied().unwrap_or(0);
        if b.is_ascii_whitespace() || b == b'#' {
            break;
        }
        *pos += 1;
    }
    if *pos == start {
        return Err(DiamError::InvalidHeader);
    }
    data.get(start..*pos).ok_or(DiamError::UnexpectedEof)
}

fn parse_u32_ascii(tok: &[u8]) -> Result<u32, DiamError> {
    let s = core::str::from_utf8(tok).map_err(|_| DiamError::InvalidHeader)?;
    s.parse::<u32>().map_err(|_| DiamError::InvalidHeader)
}

/// Decodes binary Netpbm (`P5` PGM or `P6` PPM) into `dst_rgba`, returning `(width, height)`.
pub fn decode_pnm_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let mut pos = 0usize;
    let magic = next_token(input, &mut pos)?;
    let (channels, is_ascii, has_maxval) = match magic {
        b"P1" => (1usize, true, false),
        b"P2" => (1usize, true, true),
        b"P3" => (3usize, true, true),
        b"P5" => (1usize, false, true),
        b"P6" => (3usize, false, true),
        _ => return Err(DiamError::UnsupportedFormat),
    };
    let w = parse_u32_ascii(next_token(input, &mut pos)?)?;
    let h = parse_u32_ascii(next_token(input, &mut pos)?)?;
    if has_maxval {
        let maxval = parse_u32_ascii(next_token(input, &mut pos)?)?;
        if maxval == 0 || maxval > 255 {
            return Err(DiamError::UnsupportedFormat);
        }
    }
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let px_count = (w as usize) * (h as usize);
    if is_ascii {
        for i in 0..px_count {
            let (r, g, b) = if !has_maxval {
                let v = if parse_u32_ascii(next_token(input, &mut pos)?)? == 0 {
                    255u8
                } else {
                    0u8
                };
                (v, v, v)
            } else if channels == 1 {
                let v = parse_u32_ascii(next_token(input, &mut pos)?)?.min(255) as u8;
                (v, v, v)
            } else {
                let r = parse_u32_ascii(next_token(input, &mut pos)?)?.min(255) as u8;
                let g = parse_u32_ascii(next_token(input, &mut pos)?)?.min(255) as u8;
                let b = parse_u32_ascii(next_token(input, &mut pos)?)?.min(255) as u8;
                (r, g, b)
            };
            if let Some(d) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
                d.copy_from_slice(&[r, g, b, 255]);
            }
        }
        return Ok((w, h));
    }
    if pos >= input.len() || !input.get(pos).copied().unwrap_or(0).is_ascii_whitespace() {
        return Err(DiamError::InvalidHeader);
    }
    pos += 1;
    let need = px_count
        .checked_mul(channels)
        .ok_or(DiamError::DimensionOverflow)?;
    let pix = input
        .get(pos..pos.saturating_add(need))
        .ok_or(DiamError::UnexpectedEof)?;

    for i in 0..px_count {
        let (r, g, b) = if channels == 1 {
            let v = pix.get(i).copied().unwrap_or(0);
            (v, v, v)
        } else {
            let si = i * 3;
            (
                pix.get(si).copied().unwrap_or(0),
                pix.get(si + 1).copied().unwrap_or(0),
                pix.get(si + 2).copied().unwrap_or(0),
            )
        };
        if let Some(d) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
            d.copy_from_slice(&[r, g, b, 255]);
        }
    }
    Ok((w, h))
}

/// Encodes RGBA8 pixels into a binary `P6` PPM stream.
pub fn encode_pnm_rgba(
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
    let mut hdr_buf = [0u8; 48];
    let mut len = 0usize;
    let push_bytes = |dst: &mut [u8], l: &mut usize, src: &[u8]| {
        if let Some(slot) = dst.get_mut(*l..*l + src.len()) {
            slot.copy_from_slice(src);
            *l += src.len();
        }
    };
    let push_u32 = |dst: &mut [u8], l: &mut usize, mut v: u32| {
        let mut tmp = [0u8; 10];
        let mut i = 10usize;
        if v == 0 {
            i -= 1;
            if let Some(s) = tmp.get_mut(i) {
                *s = b'0';
            }
        } else {
            while v > 0 && i > 0 {
                i -= 1;
                if let Some(s) = tmp.get_mut(i) {
                    *s = b'0' + (v % 10) as u8;
                }
                v /= 10;
            }
        }
        if let Some(s) = tmp.get(i..) {
            push_bytes(dst, l, s);
        }
    };
    push_bytes(&mut hdr_buf, &mut len, b"P6\n");
    push_u32(&mut hdr_buf, &mut len, width);
    push_bytes(&mut hdr_buf, &mut len, b" ");
    push_u32(&mut hdr_buf, &mut len, height);
    push_bytes(&mut hdr_buf, &mut len, b"\n255\n");
    w.write_bytes(hdr_buf.get(..len).unwrap_or(&[]))?;
    for px in rgba.get(..req).unwrap_or(&[]).as_chunks::<4>().0 {
        w.write_u8(px.first().copied().unwrap_or(0))?;
        w.write_u8(px.get(1).copied().unwrap_or(0))?;
        w.write_u8(px.get(2).copied().unwrap_or(0))?;
    }
    Ok(w.written())
}