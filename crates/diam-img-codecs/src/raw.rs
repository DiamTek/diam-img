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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` camera RAW (DNG, CR2, NEF, ARW) detection,
//! Bayer CFA demosaicing, and TIFF-backed RAW decoding.

use diam_img_core::{Arena, DiamError, SecurityPolicy, checked_rgba_bytes};

use crate::tiff::{decode_tiff_rgba, is_tiff};

/// Detected camera RAW container family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawFormat {
    /// Canon CR2 (`II*\0` + `CR\x02\x00`).
    Cr2,
    /// TIFF-based RAW container (DNG, NEF, ARW).
    TiffRaw,
}

/// Detects Canon CR2 or TIFF-based camera RAW (DNG, NEF, ARW) headers.
pub fn detect_raw_format(input: &[u8]) -> Result<RawFormat, DiamError> {
    if !is_tiff(input) {
        return Err(DiamError::InvalidHeader);
    }
    if input.len() >= 12 && input.get(8..12) == Some(b"CR\x02\x00") {
        return Ok(RawFormat::Cr2);
    }
    Ok(RawFormat::TiffRaw)
}

/// Bilinearly demosaics an 8-bit RGGB Bayer CFA buffer into RGBA8 `dst_rgba`.
pub fn demosaic_rggb_u8(
    cfa: &[u8],
    width: u32,
    height: u32,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let req_cfa = wi.checked_mul(hi).ok_or(DiamError::InvalidHeader)?;
    let req_rgba = checked_rgba_bytes(width, height, 4)?;
    if cfa.len() < req_cfa || dst_rgba.len() < req_rgba {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let at = |x: usize, y: usize| -> u16 {
        let cx = x.min(wi.saturating_sub(1));
        let cy = y.min(hi.saturating_sub(1));
        u16::from(cfa.get(cy * wi + cx).copied().unwrap_or(0))
    };
    for y in 0..hi {
        for x in 0..wi {
            let (r, g, b) = match (y & 1, x & 1) {
                (0, 0) => (
                    at(x, y),
                    (at(x + 1, y)
                        + at(x.saturating_sub(1), y)
                        + at(x, y + 1)
                        + at(x, y.saturating_sub(1)))
                        / 4,
                    (at(x + 1, y + 1)
                        + at(x.saturating_sub(1), y + 1)
                        + at(x + 1, y.saturating_sub(1))
                        + at(x.saturating_sub(1), y.saturating_sub(1)))
                        / 4,
                ),
                (0, 1) => (
                    (at(x.saturating_sub(1), y) + at(x + 1, y)) / 2,
                    at(x, y),
                    (at(x, y.saturating_sub(1)) + at(x, y + 1)) / 2,
                ),
                (1, 0) => (
                    (at(x, y.saturating_sub(1)) + at(x, y + 1)) / 2,
                    at(x, y),
                    (at(x.saturating_sub(1), y) + at(x + 1, y)) / 2,
                ),
                _ => (
                    (at(x + 1, y + 1)
                        + at(x.saturating_sub(1), y + 1)
                        + at(x + 1, y.saturating_sub(1))
                        + at(x.saturating_sub(1), y.saturating_sub(1)))
                        / 4,
                    (at(x + 1, y)
                        + at(x.saturating_sub(1), y)
                        + at(x, y + 1)
                        + at(x, y.saturating_sub(1)))
                        / 4,
                    at(x, y),
                ),
            };
            if let Some(d) = dst_rgba.get_mut((y * wi + x) * 4..(y * wi + x) * 4 + 4) {
                d.copy_from_slice(&[r as u8, g as u8, b as u8, 255]);
            }
        }
    }
    Ok(())
}

/// Decodes a TIFF-backed camera RAW (DNG/NEF/ARW) image into RGBA8 `dst_rgba`.
pub fn decode_raw_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let _fmt = detect_raw_format(input)?;
    decode_tiff_rgba(input, policy, arena, dst_rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demosaic_rggb_2x2() {
        let cfa = [200u8, 100, 100, 50];
        let mut dst = [0u8; 16];
        demosaic_rggb_u8(&cfa, 2, 2, &mut dst).unwrap();
        assert_eq!(dst[0], 200);
        assert_eq!(dst[3], 255);
    }
}