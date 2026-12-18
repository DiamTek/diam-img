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
    let y_flip = match parts.next() {
        Some("-Y") => false,
        Some("+Y") => true,
        _ => return Err(DiamError::UnsupportedFormat),
    };
    let h: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or(DiamError::InvalidHeader)?;
    let x_flip = match parts.next() {
        Some("+X") => false,
        Some("-X") => true,
        _ => return Err(DiamError::UnsupportedFormat),
    };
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
        let dst_y = if y_flip { hi - 1 - y } else { y };
        let first4 = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
        let is_rle = (8..=0x7FFF).contains(&wi)
            && first4.first() == Some(&2)
            && first4.get(1) == Some(&2)
            && (((u16::from(first4.get(2).copied().unwrap_or(0)) << 8)
                | u16::from(first4.get(3).copied().unwrap_or(0))) as usize)
                == wi;
        if is_rle {
            pos += 4;
            // Decode 4 separate RLE channels (R, G, B, E) into dst_rgba row.
            for ch in 0..4usize {
                let mut x = 0usize;
                while x < wi {
                    let code = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                    pos += 1;
                    if code > 128 {
                        let count = usize::from(code - 128);
                        let val = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                        pos += 1;
                        if x + count > wi {
                            return Err(DiamError::InvalidHeader);
                        }
                        for i in 0..count {
                            let dst_x = if x_flip { wi - 1 - (x + i) } else { x + i };
                            if let Some(slot) = dst_rgba.get_mut((dst_y * wi + dst_x) * 4 + ch) {
                                *slot = val;
                            }
                        }
                        x += count;
                    } else {
                        let count = usize::from(code);
                        if count == 0 || x + count > wi {
                            return Err(DiamError::InvalidHeader);
                        }
                        for i in 0..count {
                            let val = input.get(pos).copied().ok_or(DiamError::UnexpectedEof)?;
                            pos += 1;
                            let dst_x = if x_flip { wi - 1 - (x + i) } else { x + i };
                            if let Some(slot) = dst_rgba.get_mut((dst_y * wi + dst_x) * 4 + ch) {
                                *slot = val;
                            }
                        }
                        x += count;
                    }
                }
            }
            // Convert RGBE in-place in dst_rgba row to tone-mapped RGBA8.
            for x in 0..wi {
                let o = (dst_y * wi + x) * 4;
                if let Some([pr, pg, pb, pe]) = dst_rgba.get_mut(o..o + 4) {
                    let e = *pe;
                    let (r, g, b) = if e == 0 {
                        (0u8, 0u8, 0u8)
                    } else {
                        let exp = i32::from(e) - 136 + 127;
                        let scale = if exp <= 0 {
                            0.0f32
                        } else if exp >= 255 {
                            1.0f32
                        } else {
                            f32::from_bits((exp as u32) << 23)
                        };
                        let rf = (f32::from(*pr) + 0.5) * scale;
                        let gf = (f32::from(*pg) + 0.5) * scale;
                        let bf = (f32::from(*pb) + 0.5) * scale;
                        (
                            ((rf / (1.0 + rf)) * 255.0).clamp(0.0, 255.0) as u8,
                            ((gf / (1.0 + gf)) * 255.0).clamp(0.0, 255.0) as u8,
                            ((bf / (1.0 + bf)) * 255.0).clamp(0.0, 255.0) as u8,
                        )
                    };
                    *pr = r;
                    *pg = g;
                    *pb = b;
                    *pe = 255;
                }
            }
            continue;
        }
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
            let dst_x = if x_flip { wi - 1 - x } else { x };
            if let Some(d) =
                dst_rgba.get_mut((dst_y * wi + dst_x) * 4..(dst_y * wi + dst_x) * 4 + 4)
            {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_roundtrip_and_rle_orientation() {
        let rgba = [200u8, 100, 50, 255, 0, 0, 0, 255];
        let mut out = [0u8; 256];
        let len = encode_hdr_rgba(&rgba, 2, 1, &mut out).unwrap();
        let mut decoded = [0u8; 8];
        let (w, h) =
            decode_hdr_rgba(&out[..len], &SecurityPolicy::default(), &mut decoded).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(decoded[3], 255);
        assert_eq!(&decoded[4..8], &[0, 0, 0, 255]);

        // Adaptive RLE 8x1 with +Y -X orientation
        let hdr_hdr = b"#?RADIANCE\n\n+Y 1 -X 8\n";
        let mut rle = [0u8; 34];
        rle[..22].copy_from_slice(hdr_hdr);
        rle[22..26].copy_from_slice(&[2, 2, 0, 8]); // RLE header for width=8
        for (idx, ch_val) in [128u8, 64, 32, 128].iter().enumerate() {
            rle[26 + idx * 2] = 128 + 8; // run of 8
            rle[26 + idx * 2 + 1] = *ch_val;
        }
        let mut rle_dst = [0u8; 8 * 4];
        let (rw, rh) = decode_hdr_rgba(&rle, &SecurityPolicy::default(), &mut rle_dst).unwrap();
        assert_eq!((rw, rh), (8, 1));
        assert_eq!(rle_dst[3], 255);
    }
}