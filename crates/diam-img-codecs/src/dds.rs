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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` DirectDraw Surface (`.dds`) header inspection.

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// Returns `true` when `input` starts with a valid `DDS ` header (`dwSize == 124`).
#[must_use]
pub fn is_dds(input: &[u8]) -> bool {
    input.len() >= 128
        && input.get(..4) == Some(b"DDS ")
        && input.get(4..8) == Some(&[124, 0, 0, 0])
}

/// Validates a `.dds` header.
pub fn inspect_dds_header(input: &[u8]) -> Result<(), DiamError> {
    if is_dds(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

/// Decodes an uncompressed 32-bit RGBA `.dds` surface into `dst_rgba`, returning `(width, height)`.
pub fn decode_dds_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if !is_dds(input) {
        return Err(DiamError::InvalidHeader);
    }
    let rd_u32 = |off: usize| -> Result<u32, DiamError> {
        let s = input.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
        let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
        Ok(u32::from_le_bytes(arr))
    };
    let h = rd_u32(12)?;
    let w = rd_u32(16)?;
    let pf_flags = rd_u32(80)?;
    let bpp = rd_u32(88)?;
    if (pf_flags & 0x40) == 0 || bpp != 32 {
        return Err(DiamError::UnsupportedFormat);
    }
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let pix = input
        .get(128..128usize.saturating_add(req))
        .ok_or(DiamError::UnexpectedEof)?;
    if let Some(d) = dst_rgba.get_mut(..req) {
        d.copy_from_slice(pix);
    }
    Ok((w, h))
}

/// Encodes RGBA8 pixels into an uncompressed 32-bit RGBA `.dds` file.
pub fn encode_dds_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req {
        return Err(DiamError::UnexpectedEof);
    }
    let mut w = crate::bitstream::SliceWriter::new(out_buf);
    w.write_bytes(b"DDS ")?;
    w.write_u32_le(124)?; // dwSize
    w.write_u32_le(0x1007)?; // CAPS | HEIGHT | WIDTH | PIXELFORMAT
    w.write_u32_le(height)?;
    w.write_u32_le(width)?;
    w.write_u32_le(width.saturating_mul(4))?; // pitch
    w.write_u32_le(0)?; // depth
    w.write_u32_le(1)?; // mipMapCount
    w.write_bytes(&[0u8; 44])?; // dwReserved1[11]
    // DDS_PIXELFORMAT (32 bytes)
    w.write_u32_le(32)?; // pf.dwSize
    w.write_u32_le(0x41)?; // DDPF_RGB | DDPF_ALPHAPIXELS
    w.write_u32_le(0)?; // fourCC
    w.write_u32_le(32)?; // RGBBitCount
    w.write_u32_le(0x0000_00FF)?; // RMask
    w.write_u32_le(0x0000_FF00)?; // GMask
    w.write_u32_le(0x00FF_0000)?; // BMask
    w.write_u32_le(0xFF00_0000)?; // AMask
    w.write_u32_le(0x1000)?; // DDSCAPS_TEXTURE
    w.write_bytes(&[0u8; 16])?; // dwCaps2..dwReserved2
    w.write_bytes(rgba.get(..req).unwrap_or(&[]))?;
    Ok(w.written())
}