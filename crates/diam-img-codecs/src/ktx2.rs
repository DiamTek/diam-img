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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` Khronos Texture 2 (`.ktx2`) header inspection.

use diam_img_core::DiamError;

const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Returns `true` when `input` starts with the 12-byte KTX2 identifier.
#[must_use]
pub fn is_ktx2(input: &[u8]) -> bool {
    input.len() >= 80 && input.get(..12) == Some(&KTX2_MAGIC)
}

/// Validates a `.ktx2` header.
pub fn inspect_ktx2_header(input: &[u8]) -> Result<(), DiamError> {
    if is_ktx2(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}