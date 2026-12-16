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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` JPEG XL (JXL) header inspection.

use diam_img_core::DiamError;

/// Returns `true` when `input` is a bare JXL codestream (`FF 0A`) or ISOBMFF JXL container.
#[must_use]
pub fn is_jxl(input: &[u8]) -> bool {
    (input.len() >= 2 && input.get(..2) == Some(&[0xFF, 0x0A]))
        || (input.len() >= 12
            && input.get(..12)
                == Some(&[
                    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
                ]))
}

/// Validates a JPEG XL (JXL) header.
pub fn inspect_jxl_header(input: &[u8]) -> Result<(), DiamError> {
    if is_jxl(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}