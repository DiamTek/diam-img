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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` HEIC/HEIF ISOBMFF header inspection.

use diam_img_core::DiamError;

/// Returns `true` when `input` starts with an ISOBMFF `ftyp` box for HEIC/HEIF.
#[must_use]
pub fn is_heic(input: &[u8]) -> bool {
    if input.len() < 12 || input.get(4..8) != Some(b"ftyp") {
        return false;
    }
    let brand = input.get(8..12).unwrap_or(&[]);
    matches!(brand, b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1")
}

/// Validates a HEIC/HEIF `ftyp` header.
pub fn inspect_heic_header(input: &[u8]) -> Result<(), DiamError> {
    if is_heic(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}