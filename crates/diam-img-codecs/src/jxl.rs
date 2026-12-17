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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` JPEG XL (JXL) container & `SizeHeader` parser.

use diam_img_core::{DiamError, SecurityPolicy};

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

/// Parsed metadata from a JPEG XL codestream or ISOBMFF container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlInfo {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// `true` if wrapped in an ISOBMFF container.
    pub is_container: bool,
    /// Byte offset of the bare `FF 0A` codestream.
    pub codestream_offset: usize,
}

struct LsbBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> LsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, n: usize) -> Result<u32, DiamError> {
        let mut val = 0u32;
        for i in 0..n {
            let bp = self.bit_pos + i;
            let byte = self
                .data
                .get(bp >> 3)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            let bit = u32::from((byte >> (bp & 7)) & 1);
            val |= bit << i;
        }
        self.bit_pos += n;
        Ok(val)
    }

    fn read_u32_var(&mut self, bits: [usize; 4], offsets: [u32; 4]) -> Result<u32, DiamError> {
        let sel = self.read_bits(2)? as usize;
        let b = bits.get(sel).copied().unwrap_or(0);
        let off = offsets.get(sel).copied().unwrap_or(0);
        let v = if b > 0 { self.read_bits(b)? } else { 0 };
        off.checked_add(v).ok_or(DiamError::InvalidHeader)
    }
}

/// Parses a JPEG XL codestream `SizeHeader` (unwrapping ISOBMFF `jxlc` if needed) and validates dimensions.
pub fn parse_jxl_info(input: &[u8], policy: &SecurityPolicy) -> Result<JxlInfo, DiamError> {
    if !is_jxl(input) {
        return Err(DiamError::InvalidHeader);
    }
    let (is_container, cs_offset) = if input.get(..2) == Some(&[0xFF, 0x0A]) {
        (false, 0usize)
    } else {
        // Scan ISOBMFF boxes for `jxlc`.
        let mut pos = 12usize;
        let mut found = None;
        while pos + 8 <= input.len() {
            let s = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
            let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
            let size = u32::from_be_bytes(arr) as usize;
            if size < 8 {
                return Err(DiamError::InvalidHeader);
            }
            let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
            if end > input.len() {
                return Err(DiamError::UnexpectedEof);
            }
            if input.get(pos + 4..pos + 8) == Some(b"jxlc") {
                found = Some(pos + 8);
                break;
            }
            pos = end;
        }
        (true, found.ok_or(DiamError::InvalidHeader)?)
    };

    let cs = input.get(cs_offset..).ok_or(DiamError::UnexpectedEof)?;
    if cs.get(..2) != Some(&[0xFF, 0x0A]) {
        return Err(DiamError::InvalidHeader);
    }
    let mut br = LsbBitReader::new(cs.get(2..).ok_or(DiamError::UnexpectedEof)?);
    let div8 = br.read_bits(1)?;
    let height = if div8 == 1 {
        8 * (1 + br.read_bits(5)?)
    } else {
        1 + br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
    };
    let ratio = br.read_bits(3)?;
    let width = match ratio {
        0 => {
            if div8 == 1 {
                8 * (1 + br.read_bits(5)?)
            } else {
                1 + br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
            }
        }
        1 => height,
        2 => (height * 12) / 10,
        3 => (height * 4) / 3,
        4 => (height * 3) / 2,
        5 => (height * 16) / 9,
        6 => (height * 5) / 4,
        _ => height * 2,
    };
    policy.validate_dimensions(width, height)?;
    Ok(JxlInfo {
        width,
        height,
        is_container,
        codestream_offset: cs_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bare_jxl_size_header() {
        // FF 0A + div8=1 (bit 0 = 1), y_div8-1 = 1 (bits 1..6 = 1 -> h=16), ratio=1 (bits 6..9 = 1 -> 1:1, w=16)
        // bits: 1 | (00001 << 1) | (001 << 6) = 1 + 2 + 64 = 67 = 0x43, 0x00
        let jxl = [0xFF, 0x0A, 0x43, 0x00];
        let info = parse_jxl_info(&jxl, &SecurityPolicy::default()).unwrap();
        assert_eq!(info.width, 16);
        assert_eq!(info.height, 16);
        assert!(!info.is_container);
    }
}