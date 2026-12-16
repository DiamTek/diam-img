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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` camera RAW (DNG, CR2, NEF, ARW) header detection.

use diam_img_core::DiamError;

use crate::tiff::is_tiff;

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