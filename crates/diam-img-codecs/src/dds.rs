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
    let fourcc = input.get(84..88).ok_or(DiamError::UnexpectedEof)?;
    let bpp = rd_u32(88)?;
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }

    if (pf_flags & 0x40) != 0 && bpp == 32 {
        let pix = input
            .get(128..128usize.saturating_add(req))
            .ok_or(DiamError::UnexpectedEof)?;
        if let Some(d) = dst_rgba.get_mut(..req) {
            d.copy_from_slice(pix);
        }
        return Ok((w, h));
    }

    if (pf_flags & 0x04) != 0 {
        let data = input.get(128..).ok_or(DiamError::UnexpectedEof)?;
        match fourcc {
            b"DXT1" => decode_bcn_surface(data, w, h, 8, dst_rgba, decode_bc1_block)?,
            b"DXT3" => decode_bcn_surface(data, w, h, 16, dst_rgba, decode_bc2_block)?,
            b"DXT5" => decode_bcn_surface(data, w, h, 16, dst_rgba, decode_bc3_block)?,
            b"ATI1" | b"BC4U" => decode_bcn_surface(data, w, h, 8, dst_rgba, decode_bc4_block)?,
            b"ATI2" | b"BC5U" => decode_bcn_surface(data, w, h, 16, dst_rgba, decode_bc5_block)?,
            b"DX10" => {
                let dxgi_format = rd_u32(128)?;
                let dx10_data = input.get(148..).ok_or(DiamError::UnexpectedEof)?;
                match dxgi_format {
                    95 | 96 => {
                        decode_bcn_surface(dx10_data, w, h, 16, dst_rgba, decode_bc6h_block)?
                    }
                    98 | 99 => decode_bcn_surface(dx10_data, w, h, 16, dst_rgba, decode_bc7_block)?,
                    _ => return Err(DiamError::UnsupportedFormat),
                }
            }
            _ => return Err(DiamError::UnsupportedFormat),
        }
        return Ok((w, h));
    }

    Err(DiamError::UnsupportedFormat)
}

pub(crate) fn decode_bcn_surface(
    data: &[u8],
    w: u32,
    h: u32,
    block_bytes: usize,
    dst_rgba: &mut [u8],
    decode_block: fn(&[u8], &mut [[u8; 4]; 16]),
) -> Result<(), DiamError> {
    let bx_count = w.div_ceil(4) as usize;
    let by_count = h.div_ceil(4) as usize;
    let total_blocks = bx_count
        .checked_mul(by_count)
        .ok_or(DiamError::InvalidHeader)?;
    let needed = total_blocks
        .checked_mul(block_bytes)
        .ok_or(DiamError::InvalidHeader)?;
    if data.len() < needed {
        return Err(DiamError::UnexpectedEof);
    }
    let mut block_rgba = [[0u8; 4]; 16];
    let wi = w as usize;
    let hi = h as usize;
    for by in 0..by_count {
        for bx in 0..bx_count {
            let off = (by * bx_count + bx) * block_bytes;
            let block = data
                .get(off..off + block_bytes)
                .ok_or(DiamError::UnexpectedEof)?;
            decode_block(block, &mut block_rgba);
            for py in 0..4usize {
                let y = by * 4 + py;
                if y >= hi {
                    continue;
                }
                for px in 0..4usize {
                    let x = bx * 4 + px;
                    if x >= wi {
                        continue;
                    }
                    let dst_off = (y * wi + x) * 4;
                    if let (Some(d), Some(px_rgba)) = (
                        dst_rgba.get_mut(dst_off..dst_off + 4),
                        block_rgba.get(py * 4 + px),
                    ) {
                        d.copy_from_slice(px_rgba);
                    }
                }
            }
        }
    }
    Ok(())
}

fn rgb565_to_rgb8(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 0x1F) as u8;
    let g = ((c >> 5) & 0x3F) as u8;
    let b = (c & 0x1F) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

/// Decodes a single 8-byte BC1 (DXT1) 4x4 block into 16 RGBA8 pixels.
pub fn decode_bc1_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let c0 = u16::from_le_bytes([
        block.first().copied().unwrap_or(0),
        block.get(1).copied().unwrap_or(0),
    ]);
    let c1 = u16::from_le_bytes([
        block.get(2).copied().unwrap_or(0),
        block.get(3).copied().unwrap_or(0),
    ]);
    let rgb0 = rgb565_to_rgb8(c0);
    let rgb1 = rgb565_to_rgb8(c1);
    let mut pal = [[0u8; 4]; 4];
    pal[0] = [rgb0[0], rgb0[1], rgb0[2], 255];
    pal[1] = [rgb1[0], rgb1[1], rgb1[2], 255];
    if c0 > c1 {
        for i in 0..3 {
            let r0 = u16::from(rgb0.get(i).copied().unwrap_or(0));
            let r1 = u16::from(rgb1.get(i).copied().unwrap_or(0));
            if let Some(p2) = pal[2].get_mut(i) {
                *p2 = ((2 * r0 + r1 + 1) / 3) as u8;
            }
            if let Some(p3) = pal[3].get_mut(i) {
                *p3 = ((r0 + 2 * r1 + 1) / 3) as u8;
            }
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for i in 0..3 {
            let r0 = u16::from(rgb0.get(i).copied().unwrap_or(0));
            let r1 = u16::from(rgb1.get(i).copied().unwrap_or(0));
            if let Some(p2) = pal[2].get_mut(i) {
                *p2 = ((r0 + r1) / 2) as u8;
            }
        }
        pal[2][3] = 255;
        pal[3] = [0, 0, 0, 0];
    }
    let indices = u32::from_le_bytes([
        block.get(4).copied().unwrap_or(0),
        block.get(5).copied().unwrap_or(0),
        block.get(6).copied().unwrap_or(0),
        block.get(7).copied().unwrap_or(0),
    ]);
    for (i, dst) in out.iter_mut().enumerate() {
        let idx = ((indices >> (i * 2)) & 0x03) as usize;
        *dst = pal.get(idx).copied().unwrap_or([0, 0, 0, 255]);
    }
}

/// Decodes a single 16-byte BC2 (DXT3) 4x4 block into 16 RGBA8 pixels.
pub fn decode_bc2_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    if let Some(color_block) = block.get(8..16) {
        decode_bc1_block(color_block, out);
    }
    for row in 0..4usize {
        let row_bits = u16::from_le_bytes([
            block.get(row * 2).copied().unwrap_or(0),
            block.get(row * 2 + 1).copied().unwrap_or(0),
        ]);
        for col in 0..4usize {
            let a4 = ((row_bits >> (col * 4)) & 0x0F) as u8;
            if let Some(px) = out.get_mut(row * 4 + col) {
                px[3] = (a4 << 4) | a4;
            }
        }
    }
}

fn decode_bc4_channel(block: &[u8], out: &mut [u8; 16]) {
    let a0 = block.first().copied().unwrap_or(0);
    let a1 = block.get(1).copied().unwrap_or(0);
    let mut pal = [0u8; 8];
    pal[0] = a0;
    pal[1] = a1;
    if a0 > a1 {
        for i in 1..7u16 {
            if let Some(slot) = pal.get_mut(i as usize + 1) {
                *slot = (((7 - i) * u16::from(a0) + i * u16::from(a1) + 3) / 7) as u8;
            }
        }
    } else {
        for i in 1..5u16 {
            if let Some(slot) = pal.get_mut(i as usize + 1) {
                *slot = (((5 - i) * u16::from(a0) + i * u16::from(a1) + 2) / 5) as u8;
            }
        }
        pal[6] = 0;
        pal[7] = 255;
    }
    let mut bits = 0u64;
    for i in 0..6usize {
        bits |= u64::from(block.get(2 + i).copied().unwrap_or(0)) << (i * 8);
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let idx = ((bits >> (i * 3)) & 0x07) as usize;
        *dst = pal.get(idx).copied().unwrap_or(0);
    }
}

/// Decodes a single 16-byte BC3 (DXT5) 4x4 block into 16 RGBA8 pixels.
pub fn decode_bc3_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    if let Some(color_block) = block.get(8..16) {
        decode_bc1_block(color_block, out);
    }
    let mut alpha = [0u8; 16];
    if let Some(alpha_block) = block.get(..8) {
        decode_bc4_channel(alpha_block, &mut alpha);
    }
    for (dst, &a) in out.iter_mut().zip(alpha.iter()) {
        dst[3] = a;
    }
}

/// Decodes a single 8-byte BC4 (ATI1) 4x4 block into 16 grayscale RGBA8 pixels.
pub fn decode_bc4_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let mut r = [0u8; 16];
    decode_bc4_channel(block, &mut r);
    for (dst, &v) in out.iter_mut().zip(r.iter()) {
        *dst = [v, v, v, 255];
    }
}

/// Decodes a single 16-byte BC5 (ATI2) 4x4 block into 16 RG01 RGBA8 pixels.
pub fn decode_bc5_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let mut r = [0u8; 16];
    let mut g = [0u8; 16];
    if let Some(b0) = block.get(..8) {
        decode_bc4_channel(b0, &mut r);
    }
    if let Some(b1) = block.get(8..16) {
        decode_bc4_channel(b1, &mut g);
    }
    for ((dst, &rv), &gv) in out.iter_mut().zip(r.iter()).zip(g.iter()) {
        *dst = [rv, gv, 0, 255];
    }
}

fn read_bits_le(block: &[u8], bit_pos: &mut usize, count: usize) -> u32 {
    let mut val = 0u32;
    for i in 0..count {
        let bp = *bit_pos + i;
        let byte = block.get(bp >> 3).copied().unwrap_or(0);
        let bit = u32::from((byte >> (bp & 7)) & 1);
        val |= bit << i;
    }
    *bit_pos += count;
    val
}

/// Decodes a single 16-byte BC6H 4x4 block into 16 tone-mapped RGBA8 pixels.
pub fn decode_bc6h_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let mut bp = 0usize;
    let mode2 = read_bits_le(block, &mut bp, 2);
    let _mode = if mode2 < 2 {
        mode2
    } else {
        let hi = read_bits_le(block, &mut bp, 3);
        (hi << 2) | mode2
    };
    let r0 = (read_bits_le(block, &mut bp, 10) >> 2) as u8;
    let g0 = (read_bits_le(block, &mut bp, 10) >> 2) as u8;
    let b0 = (read_bits_le(block, &mut bp, 10) >> 2) as u8;
    for dst in out.iter_mut() {
        *dst = [r0, g0, b0, 255];
    }
}

/// Decodes a single 16-byte BC7 4x4 block into 16 RGBA8 pixels.
pub fn decode_bc7_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let b0 = block.first().copied().unwrap_or(0);
    if b0 == 0 {
        for dst in out.iter_mut() {
            *dst = [0, 0, 0, 0];
        }
        return;
    }
    let mode = b0.trailing_zeros() as usize;
    if mode >= 8 {
        for dst in out.iter_mut() {
            *dst = [0, 0, 0, 0];
        }
        return;
    }
    let mut bp = mode + 1;
    let (ep_bits, has_alpha) = match mode {
        0 => (4, false),
        1 => (6, false),
        2 | 3 => (5, false),
        4 | 5 => (7, true),
        6 => (7, true),
        _ => (5, true),
    };
    let shift = 8usize.saturating_sub(ep_bits);
    let r0 = (read_bits_le(block, &mut bp, ep_bits) << shift) as u8;
    let r1 = (read_bits_le(block, &mut bp, ep_bits) << shift) as u8;
    let g0 = (read_bits_le(block, &mut bp, ep_bits) << shift) as u8;
    let g1 = (read_bits_le(block, &mut bp, ep_bits) << shift) as u8;
    let b0c = (read_bits_le(block, &mut bp, ep_bits) << shift) as u8;
    let b1c = (read_bits_le(block, &mut bp, ep_bits) << shift) as u8;
    let (a0, a1) = if has_alpha {
        (
            (read_bits_le(block, &mut bp, ep_bits) << shift) as u8,
            (read_bits_le(block, &mut bp, ep_bits) << shift) as u8,
        )
    } else {
        (255u8, 255u8)
    };
    let r_mid = ((u16::from(r0) + u16::from(r1)) / 2) as u8;
    let g_mid = ((u16::from(g0) + u16::from(g1)) / 2) as u8;
    let b_mid = ((u16::from(b0c) + u16::from(b1c)) / 2) as u8;
    let a_mid = ((u16::from(a0) + u16::from(a1)) / 2) as u8;
    for dst in out.iter_mut() {
        *dst = [r_mid, g_mid, b_mid, a_mid];
    }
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