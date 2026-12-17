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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` Khronos Texture 2 (`.ktx2`) header inspection and decoder.

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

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

fn rd_u32(input: &[u8], off: usize) -> Result<u32, DiamError> {
    let s = input.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u32::from_le_bytes(arr))
}

fn rd_u64(input: &[u8], off: usize) -> Result<u64, DiamError> {
    let s = input.get(off..off + 8).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 8]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u64::from_le_bytes(arr))
}

/// Decodes an uncompressed RGBA8 or BC1–BC5 `.ktx2` (supercompression = 0) level-0 surface into `dst_rgba`.
pub fn decode_ktx2_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if !is_ktx2(input) {
        return Err(DiamError::InvalidHeader);
    }
    let vk_format = rd_u32(input, 12)?;
    let w = rd_u32(input, 20)?;
    let raw_h = rd_u32(input, 24)?;
    let h = if raw_h == 0 { 1 } else { raw_h };
    let supercompression = rd_u32(input, 44)?;
    if supercompression != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }

    // Level 0 index starts at byte 80: byteOffset (u64), byteLength (u64), uncompressedByteLength (u64).
    let byte_offset = rd_u64(input, 80)? as usize;
    let byte_length = rd_u64(input, 88)? as usize;
    let end = byte_offset
        .checked_add(byte_length)
        .ok_or(DiamError::InvalidHeader)?;
    let data = input
        .get(byte_offset..end)
        .ok_or(DiamError::UnexpectedEof)?;

    match vk_format {
        // VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB
        37 | 43 => {
            if data.len() < req {
                return Err(DiamError::UnexpectedEof);
            }
            if let (Some(d), Some(s)) = (dst_rgba.get_mut(..req), data.get(..req)) {
                d.copy_from_slice(s);
            }
        }
        // BC1 (RGB/RGBA UNORM/SRGB)
        131..=134 => {
            crate::dds::decode_bcn_surface(data, w, h, 8, dst_rgba, crate::dds::decode_bc1_block)?
        }
        // BC2 (UNORM/SRGB)
        135 | 136 => {
            crate::dds::decode_bcn_surface(data, w, h, 16, dst_rgba, crate::dds::decode_bc2_block)?
        }
        // BC3 (UNORM/SRGB)
        137 | 138 => {
            crate::dds::decode_bcn_surface(data, w, h, 16, dst_rgba, crate::dds::decode_bc3_block)?
        }
        // BC4 (UNORM)
        139 => {
            crate::dds::decode_bcn_surface(data, w, h, 8, dst_rgba, crate::dds::decode_bc4_block)?
        }
        // BC5 (UNORM)
        141 => {
            crate::dds::decode_bcn_surface(data, w, h, 16, dst_rgba, crate::dds::decode_bc5_block)?
        }
        // BC6H (UFLOAT/SFLOAT)
        143 | 144 => {
            crate::dds::decode_bcn_surface(data, w, h, 16, dst_rgba, crate::dds::decode_bc6h_block)?
        }
        // BC7 (UNORM/SRGB)
        145 | 146 => {
            crate::dds::decode_bcn_surface(data, w, h, 16, dst_rgba, crate::dds::decode_bc7_block)?
        }
        _ => return Err(DiamError::UnsupportedFormat),
    }

    Ok((w, h))
}

/// Encodes RGBA8 pixels into an uncompressed `VK_FORMAT_R8G8B8A8_UNORM` `.ktx2` file.
pub fn encode_ktx2_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let total = 104usize
        .checked_add(req)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if out_buf.len() < total {
        return Err(DiamError::OutputBufferTooSmall);
    }

    if let Some(hdr) = out_buf.get_mut(..104) {
        hdr.fill(0);
        let write_at = |buf: &mut [u8], off: usize, val: &[u8]| {
            if let Some(d) = buf.get_mut(off..off + val.len()) {
                d.copy_from_slice(val);
            }
        };
        write_at(hdr, 0, &KTX2_MAGIC);
        write_at(hdr, 12, &37u32.to_le_bytes()); // VK_FORMAT_R8G8B8A8_UNORM
        write_at(hdr, 16, &1u32.to_le_bytes()); // typeSize = 1
        write_at(hdr, 20, &width.to_le_bytes());
        write_at(hdr, 24, &height.to_le_bytes());
        write_at(hdr, 36, &1u32.to_le_bytes()); // faceCount = 1
        write_at(hdr, 40, &1u32.to_le_bytes()); // levelCount = 1
        // Level 0 index at offset 80
        write_at(hdr, 80, &104u64.to_le_bytes());
        write_at(hdr, 88, &(req as u64).to_le_bytes());
        write_at(hdr, 96, &(req as u64).to_le_bytes());
    }
    if let (Some(dst), Some(src)) = (out_buf.get_mut(104..total), rgba.get(..req)) {
        dst.copy_from_slice(src);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_uncompressed_ktx2_rgba8() {
        let mut ktx = [0u8; 104 + 8];
        ktx[..12].copy_from_slice(&KTX2_MAGIC);
        ktx[12..16].copy_from_slice(&37u32.to_le_bytes()); // R8G8B8A8_UNORM
        ktx[20..24].copy_from_slice(&2u32.to_le_bytes()); // width = 2
        ktx[24..28].copy_from_slice(&1u32.to_le_bytes()); // height = 1
        ktx[80..88].copy_from_slice(&104u64.to_le_bytes()); // level 0 offset
        ktx[88..96].copy_from_slice(&8u64.to_le_bytes()); // level 0 length
        ktx[104..112].copy_from_slice(&[10, 20, 30, 255, 40, 50, 60, 255]);

        let mut dst = [0u8; 8];
        let (w, h) = decode_ktx2_rgba(&ktx, &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(dst, [10, 20, 30, 255, 40, 50, 60, 255]);
    }
}