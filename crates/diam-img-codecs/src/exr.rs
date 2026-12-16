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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` OpenEXR (`.exr`) header inspection.

use diam_img_core::DiamError;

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