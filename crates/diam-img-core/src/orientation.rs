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

//! Bounded EXIF orientation tag parsing and dihedral pixel transforms.

use crate::error::DiamError;
use crate::policy::checked_rgba_bytes;

/// Standard EXIF IFD0 Orientation values (`1..=8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Orientation {
    /// Normal top-left origin.
    #[default]
    Normal = 1,
    /// Horizontal mirror.
    FlipHorizontal = 2,
    /// 180-degree rotation.
    Rotate180 = 3,
    /// Vertical mirror.
    FlipVertical = 4,
    /// Transpose across main diagonal.
    Transpose = 5,
    /// 90-degree clockwise rotation.
    Rotate90 = 6,
    /// Transverse across anti-diagonal.
    Transverse = 7,
    /// 270-degree clockwise (90-degree counter-clockwise) rotation.
    Rotate270 = 8,
}

impl Orientation {
    /// Converts a raw EXIF orientation integer into [`Orientation`], defaulting unknown
    /// values to [`Orientation::Normal`].
    #[must_use]
    pub const fn from_u16(val: u16) -> Self {
        match val {
            2 => Self::FlipHorizontal,
            3 => Self::Rotate180,
            4 => Self::FlipVertical,
            5 => Self::Transpose,
            6 => Self::Rotate90,
            7 => Self::Transverse,
            8 => Self::Rotate270,
            _ => Self::Normal,
        }
    }

    /// Returns `true` when applying this orientation swaps image width and height.
    #[must_use]
    pub const fn swaps_dimensions(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rotate90 | Self::Transverse | Self::Rotate270
        )
    }

    /// Returns output `(width, height)` after applying this orientation to `(w, h)`.
    #[must_use]
    pub const fn output_dimensions(self, w: u32, h: u32) -> (u32, u32) {
        if self.swaps_dimensions() {
            (h, w)
        } else {
            (w, h)
        }
    }
}

/// Safely reads ONLY the 12-byte IFD0 orientation entry from an EXIF `APP1` payload without
/// following pointer chains, IFD1 thumbnails, MakerNotes, or GPS sub-IFDs.
///
/// Bounded strictly to at most 64 IFD0 directory entries so cyclic or oversized IFDs cannot
/// trigger unbounded iteration.
#[must_use]
pub fn parse_exif_orientation(app1: &[u8]) -> Orientation {
    let tiff = if app1.starts_with(b"Exif\0\0") {
        app1.get(6..).unwrap_or(&[])
    } else {
        app1
    };

    if tiff.len() < 8 {
        return Orientation::Normal;
    }

    let little_endian = match (tiff.first().copied(), tiff.get(1).copied()) {
        (Some(b'I'), Some(b'I')) => true,
        (Some(b'M'), Some(b'M')) => false,
        _ => return Orientation::Normal,
    };

    let read_u16 = |slice: &[u8], off: usize| -> Option<u16> {
        let bytes = slice.get(off..off + 2)?;
        let arr = <[u8; 2]>::try_from(bytes).ok()?;
        Some(if little_endian {
            u16::from_le_bytes(arr)
        } else {
            u16::from_be_bytes(arr)
        })
    };

    let read_u32 = |slice: &[u8], off: usize| -> Option<u32> {
        let bytes = slice.get(off..off + 4)?;
        let arr = <[u8; 4]>::try_from(bytes).ok()?;
        Some(if little_endian {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        })
    };

    if read_u16(tiff, 2) != Some(42) {
        return Orientation::Normal;
    }

    let Some(ifd0_off_u32) = read_u32(tiff, 4) else {
        return Orientation::Normal;
    };
    let Ok(ifd0_off) = usize::try_from(ifd0_off_u32) else {
        return Orientation::Normal;
    };
    if ifd0_off < 8 || ifd0_off >= tiff.len() {
        return Orientation::Normal;
    }

    let Some(entry_count) = read_u16(tiff, ifd0_off) else {
        return Orientation::Normal;
    };
    let capped_count = usize::from(entry_count.min(64));

    for idx in 0..capped_count {
        let Some(entry_off) = ifd0_off.checked_add(2 + idx * 12) else {
            return Orientation::Normal;
        };
        if entry_off.saturating_add(12) > tiff.len() {
            break;
        }
        let tag = read_u16(tiff, entry_off);
        let field_type = read_u16(tiff, entry_off + 2);
        let count = read_u32(tiff, entry_off + 4);
        if tag == Some(0x0112) && count == Some(1) {
            if field_type == Some(3) {
                if let Some(val) = read_u16(tiff, entry_off + 8) {
                    return Orientation::from_u16(val);
                }
            } else if field_type == Some(4)
                && let Some(val) = read_u32(tiff, entry_off + 8)
            {
                return Orientation::from_u16(u16::try_from(val).unwrap_or(1));
            }
            break;
        }
    }

    Orientation::Normal
}

/// Applies `orientation` from `src` (`w x h` RGBA8) into `dst`, returning the resulting `(out_w, out_h)`.
pub fn apply_orientation(
    src: &[u8],
    w: u32,
    h: u32,
    orientation: Orientation,
    dst: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if w == 0 || h == 0 {
        return Err(DiamError::DimensionOverflow);
    }
    let required = checked_rgba_bytes(w, h, 4)?;
    if src.len() < required {
        return Err(DiamError::UnexpectedEof);
    }
    if dst.len() < required {
        return Err(DiamError::OutputBufferTooSmall);
    }
    if orientation == Orientation::Normal {
        if let (Some(d), Some(s)) = (dst.get_mut(..required), src.get(..required)) {
            d.copy_from_slice(s);
        }
        return Ok((w, h));
    }

    let (ow, oh) = orientation.output_dimensions(w, h);
    let w_usize = usize::try_from(w).map_err(|_| DiamError::DimensionOverflow)?;
    let ow_usize = usize::try_from(ow).map_err(|_| DiamError::DimensionOverflow)?;

    for y in 0..h {
        let y_us = usize::try_from(y).map_err(|_| DiamError::DimensionOverflow)?;
        for x in 0..w {
            let x_us = usize::try_from(x).map_err(|_| DiamError::DimensionOverflow)?;
            let (nx, ny) = match orientation {
                Orientation::Normal => (x, y),
                Orientation::FlipHorizontal => (w - 1 - x, y),
                Orientation::Rotate180 => (w - 1 - x, h - 1 - y),
                Orientation::FlipVertical => (x, h - 1 - y),
                Orientation::Transpose => (y, x),
                Orientation::Rotate90 => (h - 1 - y, x),
                Orientation::Transverse => (h - 1 - y, w - 1 - x),
                Orientation::Rotate270 => (y, w - 1 - x),
            };
            let nx_us = usize::try_from(nx).map_err(|_| DiamError::DimensionOverflow)?;
            let ny_us = usize::try_from(ny).map_err(|_| DiamError::DimensionOverflow)?;
            let src_idx = (y_us * w_usize + x_us) * 4;
            let dst_idx = (ny_us * ow_usize + nx_us) * 4;
            if let (Some(s), Some(d)) = (
                src.get(src_idx..src_idx + 4),
                dst.get_mut(dst_idx..dst_idx + 4),
            ) {
                d.copy_from_slice(s);
            }
        }
    }

    Ok((ow, oh))
}
