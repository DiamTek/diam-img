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

//! Separable FIR upsampling (`ISO/IEC 18181-1` Clause 11.2) for color frames (`upsampling = 2, 4, 8`)
//! and subsampled extra channels (`ec_upsampling = 2, 4, 8`).

#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use diam_img_core::DiamError;

/// Pure-`core` floor for finite `f32` values.
#[cfg(feature = "alloc")]
#[inline]
fn floor_f32(x: f32) -> f32 {
    let i = x as i32;
    if (i as f32) > x {
        (i - 1) as f32
    } else {
        i as f32
    }
}

/// Mirror-clamped index into `0..len`.
#[cfg(feature = "alloc")]
#[inline]
fn mirror_clamp(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let max = (len - 1) as isize;
    if idx < 0 {
        (-idx).min(max) as usize
    } else if idx > max {
        (2 * max - idx).max(0) as usize
    } else {
        idx as usize
    }
}

/// 1D cubic Catmull-Rom / ISO-style separable FIR weight for phase `t in [0, 1)`.
#[cfg(feature = "alloc")]
#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let w0 = -0.5 * t + t2 - 0.5 * t3;
    let w1 = 1.0 - 2.5 * t2 + 1.5 * t3;
    let w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3;
    let w3 = -0.5 * t2 + 0.5 * t3;
    [w0, w1, w2, w3]
}

/// Upsamples a single-channel `u8` plane of dimensions `src_w x src_h` by `factor` (`1`, `2`, `4`, or `8`)
/// into `dst` (sized for `dst_w x dst_h`) using a separable 4-tap FIR filter.
#[cfg(feature = "alloc")]
pub(super) fn fir_upsample_plane_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    factor: u8,
) -> Result<(), DiamError> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let need_src = src_w.checked_mul(src_h).ok_or(DiamError::InvalidHeader)?;
    let need_dst = dst_w.checked_mul(dst_h).ok_or(DiamError::InvalidHeader)?;
    if src.len() < need_src || dst.len() < need_dst {
        return Err(DiamError::OutputBufferTooSmall);
    }
    if factor <= 1 {
        for y in 0..dst_h {
            let sy = y.min(src_h - 1);
            for x in 0..dst_w {
                let sx = x.min(src_w - 1);
                let val = src.get(sy * src_w + sx).copied().unwrap_or(0);
                if let Some(d) = dst.get_mut(y * dst_w + x) {
                    *d = val;
                }
            }
        }
        return Ok(());
    }
    let f = f32::from(factor);
    // Horizontal pass into temporary float buffer.
    let mut horiz = alloc::vec![0.0_f32; dst_w.checked_mul(src_h).ok_or(DiamError::InvalidHeader)?];
    for sy in 0..src_h {
        let srow = sy * src_w;
        let hrow = sy * dst_w;
        for dx in 0..dst_w {
            let pos = (dx as f32 + 0.5) / f - 0.5;
            let fl = floor_f32(pos);
            let base = fl as isize;
            let w = cubic_weights(pos - fl);
            let mut acc = 0.0_f32;
            for (k, &wk) in w.iter().enumerate() {
                let sx = mirror_clamp(base + k as isize - 1, src_w);
                acc += wk * f32::from(src.get(srow + sx).copied().unwrap_or(0));
            }
            if let Some(h) = horiz.get_mut(hrow + dx) {
                *h = acc;
            }
        }
    }
    // Vertical pass into destination u8 buffer.
    for dy in 0..dst_h {
        let pos = (dy as f32 + 0.5) / f - 0.5;
        let fl = floor_f32(pos);
        let base = fl as isize;
        let w = cubic_weights(pos - fl);
        let drow = dy * dst_w;
        for dx in 0..dst_w {
            let mut acc = 0.0_f32;
            for (k, &wk) in w.iter().enumerate() {
                let sy = mirror_clamp(base + k as isize - 1, src_h);
                acc += wk * horiz.get(sy * dst_w + dx).copied().unwrap_or(0.0);
            }
            if let Some(d) = dst.get_mut(drow + dx) {
                *d = acc.clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(())
}

/// Upsamples an interleaved RGBA8 frame of dimensions `src_w x src_h` by `factor` (`2`, `4`, or `8`)
/// into `dst_rgba` (dimensions `dst_w x dst_h`).
#[cfg(feature = "alloc")]
pub(super) fn fir_upsample_rgba(
    src_rgba: &[u8],
    src_w: usize,
    src_h: usize,
    dst_rgba: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    factor: u8,
) -> Result<(), DiamError> {
    if factor <= 1 {
        let need = dst_w
            .checked_mul(dst_h)
            .and_then(|v| v.checked_mul(4))
            .ok_or(DiamError::InvalidHeader)?;
        if src_rgba.len() >= need && dst_rgba.len() >= need {
            if let (Some(d), Some(s)) = (dst_rgba.get_mut(..need), src_rgba.get(..need)) {
                d.copy_from_slice(s);
            }
            return Ok(());
        }
        return Err(DiamError::OutputBufferTooSmall);
    }
    let src_px = src_w.checked_mul(src_h).ok_or(DiamError::InvalidHeader)?;
    let dst_px = dst_w.checked_mul(dst_h).ok_or(DiamError::InvalidHeader)?;
    let mut src_plane = Vec::with_capacity(src_px);
    let mut dst_plane = alloc::vec![0u8; dst_px];
    for ch in 0..4usize {
        src_plane.clear();
        for i in 0..src_px {
            src_plane.push(src_rgba.get(i * 4 + ch).copied().unwrap_or(if ch == 3 {
                255
            } else {
                0
            }));
        }
        fir_upsample_plane_u8(
            &src_plane,
            src_w,
            src_h,
            &mut dst_plane,
            dst_w,
            dst_h,
            factor,
        )?;
        for (i, &val) in dst_plane.iter().enumerate() {
            if let Some(d) = dst_rgba.get_mut(i * 4 + ch) {
                *d = val;
            }
        }
    }
    Ok(())
}

/// Applies per-channel FIR upsampling for 2×, 4×, and 8× extra channels (`ec_upsampling`).
#[cfg(feature = "alloc")]
#[allow(dead_code)]
pub(super) fn fir_upsample_2x(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) -> Result<(), DiamError> {
    fir_upsample_plane_u8(src, src_w, src_h, dst, dst_w, dst_h, 2)
}

/// Applies 4× separable FIR upsampling to a single `u8` plane.
#[cfg(feature = "alloc")]
#[allow(dead_code)]
pub(super) fn fir_upsample_4x(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) -> Result<(), DiamError> {
    fir_upsample_plane_u8(src, src_w, src_h, dst, dst_w, dst_h, 4)
}

/// Applies 8× separable FIR upsampling to a single `u8` plane.
#[cfg(feature = "alloc")]
#[allow(dead_code)]
pub(super) fn fir_upsample_8x(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) -> Result<(), DiamError> {
    fir_upsample_plane_u8(src, src_w, src_h, dst, dst_w, dst_h, 8)
}