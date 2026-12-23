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

//! Pure-Rust `#![no_std]` image manipulation primitives (crop, alpha-composite, box blur).

use crate::error::DiamError;
use crate::policy::checked_rgba_bytes;

/// Crops a `(crop_w x crop_h)` rectangle starting at `(x, y)` from `src` (`src_w x src_h` RGBA8)
/// into `dst`.
#[allow(clippy::too_many_arguments)]
pub fn crop_rgba(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    x: u32,
    y: u32,
    crop_w: u32,
    crop_h: u32,
    dst: &mut [u8],
) -> Result<(), DiamError> {
    if crop_w == 0 || crop_h == 0 {
        return Err(DiamError::DimensionOverflow);
    }
    let end_x = x.checked_add(crop_w).ok_or(DiamError::DimensionOverflow)?;
    let end_y = y.checked_add(crop_h).ok_or(DiamError::DimensionOverflow)?;
    if end_x > src_w || end_y > src_h {
        return Err(DiamError::DimensionOverflow);
    }
    let src_req = checked_rgba_bytes(src_w, src_h, 4)?;
    let dst_req = checked_rgba_bytes(crop_w, crop_h, 4)?;
    if src.len() < src_req {
        return Err(DiamError::UnexpectedEof);
    }
    if dst.len() < dst_req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let src_stride = (src_w as usize) * 4;
    let dst_stride = (crop_w as usize) * 4;
    let x_off = (x as usize) * 4;
    for row in 0..(crop_h as usize) {
        let sy = (y as usize) + row;
        let s_start = sy * src_stride + x_off;
        let d_start = row * dst_stride;
        if let (Some(s), Some(d)) = (
            src.get(s_start..s_start + dst_stride),
            dst.get_mut(d_start..d_start + dst_stride),
        ) {
            d.copy_from_slice(s);
        }
    }
    Ok(())
}

/// Alpha-composites `fg` (`fg_w x fg_h` RGBA8) over `bg` (`bg_w x bg_h` RGBA8) at `(x, y)` in-place.
#[allow(clippy::too_many_arguments)]
pub fn alpha_composite_rgba(
    bg: &mut [u8],
    bg_w: u32,
    bg_h: u32,
    fg: &[u8],
    fg_w: u32,
    fg_h: u32,
    x: u32,
    y: u32,
) -> Result<(), DiamError> {
    let bg_req = checked_rgba_bytes(bg_w, bg_h, 4)?;
    let fg_req = checked_rgba_bytes(fg_w, fg_h, 4)?;
    if bg.len() < bg_req || fg.len() < fg_req {
        return Err(DiamError::UnexpectedEof);
    }
    for fy in 0..fg_h {
        let Some(by) = y.checked_add(fy) else {
            continue;
        };
        if by >= bg_h {
            break;
        }
        for fx in 0..fg_w {
            let Some(bx) = x.checked_add(fx) else {
                continue;
            };
            if bx >= bg_w {
                break;
            }
            let fi = ((fy as usize) * (fg_w as usize) + (fx as usize)) * 4;
            let bi = ((by as usize) * (bg_w as usize) + (bx as usize)) * 4;
            let Some(fpx) = fg.get(fi..fi + 4) else {
                continue;
            };
            let Some(bpx) = bg.get_mut(bi..bi + 4) else {
                continue;
            };
            let fa = u16::from(fpx.get(3).copied().unwrap_or(0));
            if fa == 0 {
                continue;
            }
            if fa == 255 {
                bpx.copy_from_slice(fpx);
                continue;
            }
            let inv = 255 - fa;
            for (bc, fc) in bpx.iter_mut().take(3).zip(fpx.iter().take(3)) {
                let blended = (u16::from(*fc) * fa + u16::from(*bc) * inv + 127) / 255;
                *bc = blended as u8;
            }
            if let Some(ba) = bpx.get_mut(3) {
                let out_a = fa + (u16::from(*ba) * inv + 127) / 255;
                *ba = out_a.min(255) as u8;
            }
        }
    }
    Ok(())
}

/// Applies a 3x3 box blur to `src` (`w x h` RGBA8) into `dst`.
pub fn box_blur_rgba(src: &[u8], w: u32, h: u32, dst: &mut [u8]) -> Result<(), DiamError> {
    let req = checked_rgba_bytes(w, h, 4)?;
    if src.len() < req {
        return Err(DiamError::UnexpectedEof);
    }
    if dst.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let wi = w as usize;
    let hi = h as usize;
    for y in 0..hi {
        for x in 0..wi {
            let mut acc = [0u32; 4];
            let mut cnt = 0u32;
            for dy in y.saturating_sub(1)..=(y + 1).min(hi - 1) {
                for dx in x.saturating_sub(1)..=(x + 1).min(wi - 1) {
                    let idx = (dy * wi + dx) * 4;
                    if let Some(px) = src.get(idx..idx + 4) {
                        for (a, p) in acc.iter_mut().zip(px.iter()) {
                            *a += u32::from(*p);
                        }
                        cnt += 1;
                    }
                }
            }
            let out_idx = (y * wi + x) * 4;
            if let Some(dpx) = dst.get_mut(out_idx..out_idx + 4) {
                for (d, a) in dpx.iter_mut().zip(acc.iter()) {
                    *d = (*a / cnt.max(1)) as u8;
                }
            }
        }
    }
    Ok(())
}

/// Flips an RGBA8 image horizontally in place.
pub fn flip_horizontal_rgba(buf: &mut [u8], width: u32, height: u32) -> Result<(), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let req = wi
        .checked_mul(hi)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if buf.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for y in 0..hi {
        for x in 0..(wi / 2) {
            let l = (y * wi + x) * 4;
            let r = (y * wi + (wi - 1 - x)) * 4;
            for c in 0..4usize {
                buf.swap(l + c, r + c);
            }
        }
    }
    Ok(())
}

/// Flips an RGBA8 image vertically in place.
pub fn flip_vertical_rgba(buf: &mut [u8], width: u32, height: u32) -> Result<(), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let row_bytes = wi.checked_mul(4).ok_or(DiamError::OutputBufferTooSmall)?;
    let req = row_bytes
        .checked_mul(hi)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if buf.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for y in 0..(hi / 2) {
        let top = y * row_bytes;
        let bot = (hi - 1 - y) * row_bytes;
        for c in 0..row_bytes {
            buf.swap(top + c, bot + c);
        }
    }
    Ok(())
}

/// Rotates an RGBA8 image 90 degrees clockwise from `src` (`width x height`) into `dst` (`height x width`).
pub fn rotate_90_rgba(
    src: &[u8],
    width: u32,
    height: u32,
    dst: &mut [u8],
) -> Result<(), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let req = wi
        .checked_mul(hi)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if src.len() < req || dst.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for y in 0..hi {
        for x in 0..wi {
            let si = (y * wi + x) * 4;
            let di = (x * hi + (hi - 1 - y)) * 4;
            if let (Some(sp), Some(dp)) = (src.get(si..si + 4), dst.get_mut(di..di + 4)) {
                dp.copy_from_slice(sp);
            }
        }
    }
    Ok(())
}

/// Rotates an RGBA8 image 180 degrees in place.
pub fn rotate_180_rgba(buf: &mut [u8], width: u32, height: u32) -> Result<(), DiamError> {
    flip_horizontal_rgba(buf, width, height)?;
    flip_vertical_rgba(buf, width, height)
}

/// Rotates an RGBA8 image 270 degrees clockwise (90 degrees counter-clockwise) from `src` into `dst`.
pub fn rotate_270_rgba(
    src: &[u8],
    width: u32,
    height: u32,
    dst: &mut [u8],
) -> Result<(), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let req = wi
        .checked_mul(hi)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if src.len() < req || dst.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for y in 0..hi {
        for x in 0..wi {
            let si = (y * wi + x) * 4;
            let di = ((wi - 1 - x) * hi + y) * 4;
            if let (Some(sp), Some(dp)) = (src.get(si..si + 4), dst.get_mut(di..di + 4)) {
                dp.copy_from_slice(sp);
            }
        }
    }
    Ok(())
}

/// Converts an RGBA8 buffer to BT.601 luma grayscale in place, preserving alpha.
pub fn grayscale_rgba(buf: &mut [u8], width: u32, height: u32) -> Result<(), DiamError> {
    let req = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if buf.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for [r, g, b, _a] in buf.get_mut(..req).unwrap_or(&mut []).as_chunks_mut::<4>().0 {
        let y = ((66 * u32::from(*r) + 129 * u32::from(*g) + 25 * u32::from(*b) + 128) >> 8)
            .saturating_add(16)
            .min(255) as u8;
        *r = y;
        *g = y;
        *b = y;
    }
    Ok(())
}

/// Inverts RGB channels of an RGBA8 buffer in place, preserving alpha.
pub fn invert_rgba(buf: &mut [u8], width: u32, height: u32) -> Result<(), DiamError> {
    let req = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if buf.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for [r, g, b, _a] in buf.get_mut(..req).unwrap_or(&mut []).as_chunks_mut::<4>().0 {
        *r = 255 - *r;
        *g = 255 - *g;
        *b = 255 - *b;
    }
    Ok(())
}

/// Premultiplies RGB channels by alpha in place (`c = (c * a + 127) / 255`).
pub fn premultiply_alpha_rgba(buf: &mut [u8], width: u32, height: u32) -> Result<(), DiamError> {
    let req = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if buf.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for [r, g, b, a] in buf.get_mut(..req).unwrap_or(&mut []).as_chunks_mut::<4>().0 {
        let av = u16::from(*a);
        *r = ((u16::from(*r) * av + 127) / 255) as u8;
        *g = ((u16::from(*g) * av + 127) / 255) as u8;
        *b = ((u16::from(*b) * av + 127) / 255) as u8;
    }
    Ok(())
}

/// Unpremultiplies RGB channels by alpha in place (`c = min(255, (c * 255 + a / 2) / a)`).
pub fn unpremultiply_alpha_rgba(buf: &mut [u8], width: u32, height: u32) -> Result<(), DiamError> {
    let req = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if buf.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for [r, g, b, a] in buf.get_mut(..req).unwrap_or(&mut []).as_chunks_mut::<4>().0 {
        let av = u16::from(*a);
        if let Some(r_un) = (u16::from(*r) * 255 + av / 2).checked_div(av) {
            *r = r_un.min(255) as u8;
            *g = ((u16::from(*g) * 255 + av / 2) / av).min(255) as u8;
            *b = ((u16::from(*b) * 255 + av / 2) / av).min(255) as u8;
        } else {
            *r = 0;
            *g = 0;
            *b = 0;
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    missing_docs
)]
mod tests {
    use super::*;

    #[test]
    fn ops_flip_rotate_color_and_premul() {
        let mut buf = [
            10, 20, 30, 255, // (0,0)
            40, 50, 60, 255, // (1,0)
            70, 80, 90, 255, // (0,1)
            100, 110, 120, 255, // (1,1)
        ];
        flip_horizontal_rgba(&mut buf, 2, 2).unwrap();
        assert_eq!(&buf[0..4], &[40, 50, 60, 255]);
        flip_vertical_rgba(&mut buf, 2, 2).unwrap();
        assert_eq!(&buf[0..4], &[100, 110, 120, 255]);

        let mut rot = [0u8; 16];
        rotate_90_rgba(&buf, 2, 2, &mut rot).unwrap();
        let mut rot2 = [0u8; 16];
        rotate_270_rgba(&rot, 2, 2, &mut rot2).unwrap();
        assert_eq!(rot2, buf);

        rotate_180_rgba(&mut rot2, 2, 2).unwrap();
        invert_rgba(&mut rot2, 2, 2).unwrap();
        grayscale_rgba(&mut rot2, 2, 2).unwrap();

        let mut pm = [200u8, 100, 50, 128];
        premultiply_alpha_rgba(&mut pm, 1, 1).unwrap();
        assert_eq!(pm[0], 100);
        unpremultiply_alpha_rgba(&mut pm, 1, 1).unwrap();
        assert!((i16::from(pm[0]) - 200).abs() <= 2);
    }
}