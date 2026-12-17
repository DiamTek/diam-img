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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` HEIC/HEIF ISOBMFF container & HEVC NAL inspection.

use diam_img_core::{DiamError, SecurityPolicy};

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

/// Parsed metadata from an ISOBMFF HEIC/HEIF container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeicContainerInfo {
    /// Image width from `ispe` box (0 if absent).
    pub width: u32,
    /// Image height from `ispe` box (0 if absent).
    pub height: u32,
    /// Byte offset of the `mdat` payload in the input buffer.
    pub mdat_offset: usize,
    /// Byte length of the `mdat` payload.
    pub mdat_len: usize,
    /// `lengthSizeMinusOne + 1` from `hvcC` (typically 4).
    pub nal_length_size: u8,
}

fn rd_u32_be(input: &[u8], off: usize) -> Result<u32, DiamError> {
    let s = input.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u32::from_be_bytes(arr))
}

/// Parses top-level ISOBMFF boxes (`ftyp`, `meta`, `mdat`) and `ispe`/`hvcC` properties.
pub fn parse_heic_container(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<HeicContainerInfo, DiamError> {
    if !is_heic(input) {
        return Err(DiamError::InvalidHeader);
    }
    let mut info = HeicContainerInfo {
        width: 0,
        height: 0,
        mdat_offset: 0,
        mdat_len: 0,
        nal_length_size: 4,
    };
    let mut pos = 0usize;
    while pos + 8 <= input.len() {
        let size = rd_u32_be(input, pos)? as usize;
        if size < 8 {
            return Err(DiamError::InvalidHeader);
        }
        let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
        if end > input.len() {
            return Err(DiamError::UnexpectedEof);
        }
        let box_type = input.get(pos + 4..pos + 8).unwrap_or(&[]);
        if box_type == b"mdat" {
            info.mdat_offset = pos + 8;
            info.mdat_len = size - 8;
        } else if box_type == b"meta" && size >= 12 {
            // Scan sub-boxes inside `meta` (skipping 4-byte FullBox version/flags).
            let mut mpos = pos + 12;
            while mpos + 8 <= end {
                let msize = rd_u32_be(input, mpos)? as usize;
                if msize < 8 {
                    break;
                }
                let mend = mpos.checked_add(msize).ok_or(DiamError::InvalidHeader)?;
                if mend > end {
                    break;
                }
                let mtype = input.get(mpos + 4..mpos + 8).unwrap_or(&[]);
                if mtype == b"ispe" && msize >= 20 {
                    info.width = rd_u32_be(input, mpos + 12)?;
                    info.height = rd_u32_be(input, mpos + 16)?;
                    policy.validate_dimensions(info.width, info.height)?;
                } else if mtype == b"hvcC" && msize >= 30 {
                    let len_minus_one = input.get(mpos + 29).copied().unwrap_or(3) & 0x03;
                    info.nal_length_size = len_minus_one + 1;
                }
                mpos = mend;
            }
        }
        pos = end;
    }
    Ok(info)
}

/// A parsed HEVC NAL unit slice from an `mdat` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HevcNalUnit<'a> {
    /// 6-bit `nal_unit_type` (e.g., 32=VPS, 33=SPS, 34=PPS, 19/20=IDR).
    pub nal_type: u8,
    /// Raw NAL unit bytes (including the 2-byte NAL header).
    pub data: &'a [u8],
}

/// Splits length-prefixed HEVC NAL units from `mdat` into `out_nals`, returning the count parsed.
pub fn parse_hevc_nal_units<'a>(
    mdat: &'a [u8],
    nal_length_size: u8,
    out_nals: &mut [HevcNalUnit<'a>],
) -> Result<usize, DiamError> {
    let len_sz = usize::from(nal_length_size);
    if !(1..=4).contains(&len_sz) {
        return Err(DiamError::InvalidHeader);
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos + len_sz <= mdat.len() && count < out_nals.len() {
        let mut nal_len = 0usize;
        for i in 0..len_sz {
            nal_len = (nal_len << 8) | usize::from(mdat.get(pos + i).copied().unwrap_or(0));
        }
        pos += len_sz;
        let end = pos.checked_add(nal_len).ok_or(DiamError::InvalidHeader)?;
        let nal_data = mdat.get(pos..end).ok_or(DiamError::UnexpectedEof)?;
        let nal_type = (nal_data.first().copied().unwrap_or(0) >> 1) & 0x3F;
        if let Some(slot) = out_nals.get_mut(count) {
            *slot = HevcNalUnit {
                nal_type,
                data: nal_data,
            };
        }
        count += 1;
        pos = end;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_minimal_heic_container() {
        let mut heic = [0u8; 48];
        // ftyp (16 bytes)
        heic[0..4].copy_from_slice(&16u32.to_be_bytes());
        heic[4..8].copy_from_slice(b"ftyp");
        heic[8..12].copy_from_slice(b"heic");
        // mdat (32 bytes)
        heic[16..20].copy_from_slice(&32u32.to_be_bytes());
        heic[20..24].copy_from_slice(b"mdat");

        let info = parse_heic_container(&heic, &SecurityPolicy::default()).unwrap();
        assert_eq!(info.mdat_offset, 24);
        assert_eq!(info.mdat_len, 24);
        assert_eq!(info.nal_length_size, 4);
    }

    #[test]
    fn parse_hevc_nal_units_from_mdat() {
        // 4-byte length = 3, NAL header 0x40 0x01 (type = 32 = VPS), payload 0xAA
        let mdat = [0, 0, 0, 3, 0x40, 0x01, 0xAA];
        let mut nals = [HevcNalUnit {
            nal_type: 0,
            data: &[],
        }; 4];
        let n = parse_hevc_nal_units(&mdat, 4, &mut nals).unwrap();
        assert_eq!(n, 1);
        assert_eq!(nals[0].nal_type, 32);
        assert_eq!(nals[0].data, &[0x40, 0x01, 0xAA]);
    }
}