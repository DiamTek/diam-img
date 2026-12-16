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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` Radiance `.hdr` (RGBE) header inspection.

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// Returns `true` when `input` starts with a Radiance RGBE `#?RADIANCE` or `#?RGBE` signature.
#[must_use]
pub fn is_hdr(input: &[u8]) -> bool {
    input.starts_with(b"#?RADIANCE") || input.starts_with(b"#?RGBE")
}

/// Validates a Radiance `.hdr` header.
pub fn inspect_hdr_header(input: &[u8]) -> Result<(), DiamError> {
    if is_hdr(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

/// Decodes a Radiance `.hdr` (RGBE) image into tone-mapped RGBA8 `dst_rgba`.
pub fn decode_hdr_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if !is_hdr(input) {
        return Err(DiamError::InvalidHeader);
    }
    let mut pos = 0usize;
    // Skip header lines until blank line.
    while pos < input.len() {
        let line_end = input
            .get(pos..)
            .and_then(|s| s.iter().position(|&b| b == b'\n'))
            .ok_or(DiamError::InvalidHeader)?;
        let line_len = line_end;
        pos += line_end + 1;
        if line_len == 0 || (line_len == 1 && input.get(pos - 2) == Some(&b'\r')) {
            break;
        }
    }
    // Parse `-Y <h> +X <w>\n`.
    let res_end = input
        .get(pos..)
        .and_then(|s| s.iter().position(|&b| b == b'\n'))
        .ok_or(DiamError::InvalidHeader)?;
    let res_line = core::str::from_utf8(input.get(pos..pos + res_end).unwrap_or(&[]))
        .map_err(|_| DiamError::InvalidHeader)?;
    pos += res_end + 1;
    let mut parts = res_line.split_whitespace();
    if parts.next() != Some("-Y") {
        return Err(DiamError::UnsupportedFormat);
    }
    let h: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or(DiamError::InvalidHeader)?;
    if parts.next() != Some("+X") {
        return Err(DiamError::UnsupportedFormat);
    }
    let w: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or(DiamError::InvalidHeader)?;
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let wi = w as usize;
    let hi = h as usize;
    let mut scanline = [0u8; 4];
    for y in 0..hi {
        for x in 0..wi {
            let rgbe = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
            scanline.copy_from_slice(rgbe);
            pos += 4;
            let e = scanline[3];
            let (r, g, b) = if e == 0 {
                (0u8, 0u8, 0u8)
            } else {
                let exp = i32::from(e) - 136 + 127;
                let scale = if exp <= 0 {
                    0.0
                } else if exp >= 255 {
                    f32::MAX
                } else {
                    f32::from_bits((exp as u32) << 23)
                };
                let tone = |c: u8| -> u8 {
                    let lin = f32::from(c) * scale;
                    diam_img_core::icc::linear_to_srgb_u8(lin / (1.0 + lin))
                };
                (tone(scanline[0]), tone(scanline[1]), tone(scanline[2]))
            };
            if let Some(d) = dst_rgba.get_mut((y * wi + x) * 4..(y * wi + x) * 4 + 4) {
                d.copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    Ok((w, h))
}

/// Encodes sRGB RGBA8 pixels into an uncompressed Radiance `.hdr` (RGBE) stream.
pub fn encode_hdr_rgba(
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
    w.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ")?;
    let mut num_buf = [0u8; 10];
    let mut write_u32_ascii =
        |wr: &mut crate::bitstream::SliceWriter<'_>, mut v: u32| -> Result<(), DiamError> {
            let mut i = 10usize;
            if v == 0 {
                i -= 1;
                if let Some(s) = num_buf.get_mut(i) {
                    *s = b'0';
                }
            } else {
                while v > 0 && i > 0 {
                    i -= 1;
                    if let Some(s) = num_buf.get_mut(i) {
                        *s = b'0' + (v % 10) as u8;
                    }
                    v /= 10;
                }
            }
            wr.write_bytes(num_buf.get(i..).unwrap_or(&[]))
        };
    write_u32_ascii(&mut w, height)?;
    w.write_bytes(b" +X ")?;
    write_u32_ascii(&mut w, width)?;
    w.write_u8(b'\n')?;

    for px in rgba.get(..req).unwrap_or(&[]).as_chunks::<4>().0 {
        let r = px.first().copied().unwrap_or(0);
        let g = px.get(1).copied().unwrap_or(0);
        let b = px.get(2).copied().unwrap_or(0);
        let max_c = r.max(g).max(b);
        if max_c == 0 {
            w.write_bytes(&[0, 0, 0, 0])?;
        } else {
            // Map 0..=255 sRGB-ish to RGBE with exponent 128 (scale = 2^-8 = 1/256).
            w.write_bytes(&[r, g, b, 128])?;
        }
    }
    Ok(w.written())
}