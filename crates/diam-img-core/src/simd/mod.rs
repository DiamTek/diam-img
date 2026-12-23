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

//! Separable horizontal-first SIMD image resampling operating inside a fixed arena.
//!
//! Each decoded input scanline (`src_w` RGBA8 pixels) is immediately resampled horizontally
//! to `dst_w` linear premultiplied RGBA pixels before entering the vertical ring buffer.
//! This cuts vertical ring-buffer memory by `src_w / dst_w` (8x-16x for typical downscales),
//! allowing 100+ MP images to stream through a 4 MiB arena.

#[forbid(unsafe_code)]
pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod x86_64;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;

use crate::arena::Arena;
use crate::error::DiamError;
use crate::icc::{linear_to_srgb_u8, srgb_u8_to_linear};
use crate::policy::{ResizeFilter, checked_rgba_bytes};
use crate::zeroize::{volatile_zero, volatile_zero_f32};

/// Maximum vertical support rows stored simultaneously in the ring buffer.
const MAX_RING_ROWS: usize = 32;

#[inline]
const fn floor_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) > x { t - 1 } else { t }
}

#[inline]
const fn ceil_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) < x { t + 1 } else { t }
}

#[inline]
const fn round_i32(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

/// Dispatches `dst[i] += src[i] * weight` to AVX2, NEON, or safe scalar fallback.
pub fn accumulate_weighted_row(dst: &mut [f32], src: &[f32], weight: f32) {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `std::is_x86_feature_detected!("avx2")` verified CPU support at runtime.
            #[allow(unsafe_code)]
            unsafe {
                x86_64::accumulate_weighted_row_avx2(dst, src, weight);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "std"), target_feature = "avx2"))]
    {
        // SAFETY: `target_feature = "avx2"` is enabled statically at compile time.
        #[allow(unsafe_code)]
        unsafe {
            x86_64::accumulate_weighted_row_avx2(dst, src, weight);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: ARMv8 AArch64 baseline guarantees NEON when `target_feature = "neon"` is set.
        #[allow(unsafe_code)]
        unsafe {
            aarch64::accumulate_weighted_row_neon(dst, src, weight);
        }
        return;
    }
    #[allow(unreachable_code)]
    scalar::accumulate_weighted_row_scalar(dst, src, weight);
}

/// Computes `(support_radius, inv_scale)` for a 1D axis transform `src_len -> dst_len`.
#[must_use]
fn axis_kernel_params(src_len: u32, dst_len: u32, filter: ResizeFilter) -> (f32, f32) {
    let base_r = scalar::filter_radius(filter);
    let ratio = src_len as f32 / dst_len as f32;
    if ratio > 1.0 {
        let clamped_ratio = ratio.min(12.0);
        (base_r * clamped_ratio, 1.0 / clamped_ratio)
    } else {
        (base_r, 1.0)
    }
}

/// Resamples a single RGBA8 scanline (`src_w` pixels) horizontally to `dst_row` (`dst_w * 4` floats)
/// in premultiplied linear sRGB space.
pub fn resample_row_horizontal(
    src_rgba: &[u8],
    src_w: u32,
    dst_w: u32,
    filter: ResizeFilter,
    dst_row: &mut [f32],
) -> Result<(), DiamError> {
    let expected_src = checked_rgba_bytes(src_w, 1, 4)?;
    let expected_dst = checked_rgba_bytes(dst_w, 1, 4)?;
    if src_rgba.len() < expected_src {
        return Err(DiamError::UnexpectedEof);
    }
    if dst_row.len() < expected_dst {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let (radius, inv_scale) = axis_kernel_params(src_w, dst_w, filter);
    let scale = src_w as f32 / dst_w as f32;
    let src_w_i = src_w as i32;

    for dx in 0..dst_w {
        let center = (dx as f32 + 0.5) * scale - 0.5;
        let start = ceil_i32(center - radius);
        let end = floor_i32(center + radius);
        let step = if (end - start) > 64 {
            ((end - start) / 64).max(1)
        } else {
            1
        };

        let mut acc = [0.0f32; 4];
        let mut w_sum = 0.0f32;

        let mut sx = start;
        while sx <= end {
            let clamped = sx.clamp(0, src_w_i - 1) as usize;
            let w = scalar::eval_filter(filter, (sx as f32 - center) * inv_scale);
            if w != 0.0 {
                let off = clamped * 4;
                if let Some(&[r0, g0, b0, a0]) = src_rgba.get(off..off + 4) {
                    let a = f32::from(a0) / 255.0;
                    let r = srgb_u8_to_linear(r0) * a;
                    let g = srgb_u8_to_linear(g0) * a;
                    let b = srgb_u8_to_linear(b0) * a;
                    acc[0] += r * w;
                    acc[1] += g * w;
                    acc[2] += b * w;
                    acc[3] += a * w;
                    w_sum += w;
                }
            }
            sx += step;
        }

        let d_off = (dx as usize) * 4;
        if let Some([d0, d1, d2, d3]) = dst_row.get_mut(d_off..d_off + 4) {
            if w_sum.abs() > 1e-6 {
                let inv = 1.0 / w_sum;
                *d0 = acc[0] * inv;
                *d1 = acc[1] * inv;
                *d2 = acc[2] * inv;
                *d3 = acc[3] * inv;
            } else {
                let nearest = round_i32(center).clamp(0, src_w_i - 1) as usize;
                let off = nearest * 4;
                if let Some(&[r0, g0, b0, a0]) = src_rgba.get(off..off + 4) {
                    let a = f32::from(a0) / 255.0;
                    *d0 = srgb_u8_to_linear(r0) * a;
                    *d1 = srgb_u8_to_linear(g0) * a;
                    *d2 = srgb_u8_to_linear(b0) * a;
                    *d3 = a;
                }
            }
        }
    }

    Ok(())
}

/// Converts a premultiplied linear `f32` RGBA scanline (`dst_w * 4` floats) back into unpremultiplied
/// `u8` sRGB RGBA (`dst_w * 4` bytes).
pub fn linear_premul_to_srgb_row(src_row: &[f32], dst_rgba: &mut [u8]) {
    for ([sr, sg, sb, sa], [dr, dg, db, da]) in src_row
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst_rgba.as_chunks_mut::<4>().0.iter_mut())
    {
        let a = sa.clamp(0.0, 1.0);
        let a_u8 = (a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        if a_u8 == 0 || a <= 1e-5 {
            *dr = 0;
            *dg = 0;
            *db = 0;
            *da = 0;
        } else {
            let inv_a = 1.0 / a;
            *dr = linear_to_srgb_u8((*sr * inv_a).clamp(0.0, 1.0));
            *dg = linear_to_srgb_u8((*sg * inv_a).clamp(0.0, 1.0));
            *db = linear_to_srgb_u8((*sb * inv_a).clamp(0.0, 1.0));
            *da = a_u8;
        }
    }
}

/// Computes the vertical ring-buffer row count needed for `src_h -> dst_h` using `filter`.
#[must_use]
pub fn required_ring_rows(src_h: u32, dst_h: u32, filter: ResizeFilter) -> usize {
    let (radius, _) = axis_kernel_params(src_h, dst_h, filter);
    let span = ceil_i32(radius * 2.0).max(0) as usize + 2;
    span.clamp(2, MAX_RING_ROWS)
}

/// Resizes an RGBA8 image (`src_w x src_h`) into `dst_rgba` (`dst_w x dst_h`) using separable
/// horizontal-first SIMD resampling entirely inside `arena`.
#[allow(clippy::too_many_arguments)]
pub fn resize_rgba_in_arena(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    filter: ResizeFilter,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let expected_src = checked_rgba_bytes(src_w, src_h, 4)?;
    let expected_dst = checked_rgba_bytes(dst_w, dst_h, 4)?;
    if src_rgba.len() < expected_src {
        return Err(DiamError::UnexpectedEof);
    }
    if dst_rgba.len() < expected_dst {
        return Err(DiamError::OutputBufferTooSmall);
    }
    if src_w == dst_w && src_h == dst_h {
        if let (Some(d), Some(s)) = (
            dst_rgba.get_mut(..expected_dst),
            src_rgba.get(..expected_src),
        ) {
            d.copy_from_slice(s);
        }
        return Ok(());
    }

    let row_floats = checked_rgba_bytes(dst_w, 1, 4)?;
    let row_bytes = row_floats
        .checked_mul(4)
        .ok_or(DiamError::DimensionOverflow)?;
    let src_row_bytes = checked_rgba_bytes(src_w, 1, 4)?;

    let ring_rows = required_ring_rows(src_h, dst_h, filter);
    let ring_bytes = ring_rows
        .checked_mul(row_bytes)
        .ok_or(DiamError::DimensionOverflow)?;

    // Allocate ring buffer + 1 accumulation row inside the arena; auto-scrubbed on exit.
    let total_scratch = ring_bytes
        .checked_add(row_bytes)
        .ok_or(DiamError::DimensionOverflow)?;

    arena.with_alloc(total_scratch, |scratch, _sub| {
        resize_with_byte_ring(
            src_rgba,
            src_w,
            src_h,
            dst_w,
            dst_h,
            filter,
            src_row_bytes,
            row_floats,
            ring_rows,
            scratch,
            dst_rgba,
        )
    })
}

/// Reads `f32` values from a `u8` byte slice (`len * 4` bytes) into `out_f32`.
fn read_f32_row(bytes: &[u8], out_f32: &mut [f32]) {
    for (&arr, f) in bytes.as_chunks::<4>().0.iter().zip(out_f32.iter_mut()) {
        *f = f32::from_ne_bytes(arr);
    }
}

/// Writes `f32` values from `in_f32` into a `u8` byte slice (`len * 4` bytes).
fn write_f32_row(in_f32: &[f32], bytes: &mut [u8]) {
    for (&f, b) in in_f32.iter().zip(bytes.as_chunks_mut::<4>().0.iter_mut()) {
        *b = f.to_ne_bytes();
    }
}

/// Stack-capped horizontal-first streaming vertical combiner over `scratch` (`(ring_rows + 1) * row_floats * 4` bytes).
#[allow(clippy::too_many_arguments)]
fn resize_with_byte_ring(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    filter: ResizeFilter,
    src_row_bytes: usize,
    row_floats: usize,
    ring_rows: usize,
    scratch: &mut [u8],
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let row_bytes = row_floats * 4;
    let ring_bytes = ring_rows * row_bytes;
    let (ring_mem, acc_mem) = scratch
        .split_at_mut_checked(ring_bytes)
        .ok_or(DiamError::ArenaExhausted)?;
    if acc_mem.len() < row_bytes {
        return Err(DiamError::ArenaExhausted);
    }

    // Stream horizontal rows through fixed-size stack tiles; wider rows are processed in
    // `CHUNK_FLOATS` strips so no heap allocation is needed.
    const CHUNK_FLOATS: usize = 4096;
    let mut row_f32_tile = [0.0f32; CHUNK_FLOATS];
    let mut acc_f32_tile = [0.0f32; CHUNK_FLOATS];

    let (radius, inv_scale) = axis_kernel_params(src_h, dst_h, filter);
    let scale_y = src_h as f32 / dst_h as f32;
    let src_h_i = src_h as i32;

    // Cache which source row index is currently stored in each ring slot.
    let mut slot_src_y = [-1i32; MAX_RING_ROWS];
    let mut next_decode_y = 0i32;

    for dy in 0..dst_h {
        let center_y = (dy as f32 + 0.5) * scale_y - 0.5;
        let start_y = ceil_i32(center_y - radius);
        let end_y = floor_i32(center_y + radius);
        let step_y = if (end_y - start_y) >= ring_rows as i32 {
            ((end_y - start_y) / (ring_rows as i32 - 1)).max(1)
        } else {
            1
        };

        let clamped_end = end_y.clamp(0, src_h_i - 1);
        while next_decode_y <= clamped_end {
            let slot = (next_decode_y as usize) % ring_rows;
            let src_off = (next_decode_y as usize) * src_row_bytes;
            let src_row = src_rgba
                .get(src_off..src_off + src_row_bytes)
                .ok_or(DiamError::UnexpectedEof)?;

            let slot_off = slot * row_bytes;
            let dst_slot_bytes = ring_mem
                .get_mut(slot_off..slot_off + row_bytes)
                .ok_or(DiamError::ArenaExhausted)?;

            if row_floats <= CHUNK_FLOATS {
                if let Some(tile) = row_f32_tile.get_mut(..row_floats) {
                    resample_row_horizontal(src_row, src_w, dst_w, filter, tile)?;
                    write_f32_row(tile, dst_slot_bytes);
                }
            } else {
                // Process wide output rows (>1024px) directly by splitting `resample_row_horizontal` range.
                resample_row_horizontal_into_bytes(
                    src_row,
                    src_w,
                    dst_w,
                    filter,
                    dst_slot_bytes,
                    &mut row_f32_tile,
                )?;
            }

            if let Some(tag) = slot_src_y.get_mut(slot) {
                *tag = next_decode_y;
            }
            next_decode_y += 1;
        }

        // Accumulate vertical taps in `CHUNK_FLOATS` stripes so SIMD AVX2/NEON runs on stack tiles.
        // Normalize only over taps whose source row is still resident in the ring so that
        // wide windows (large downscale factors) never lose alpha or luminance.
        let mut w_sum = 0.0f32;
        let mut sy = start_y;
        while sy <= end_y {
            let clamped = sy.clamp(0, src_h_i - 1);
            let slot = (clamped as usize) % ring_rows;
            if slot_src_y.get(slot).copied() == Some(clamped) {
                let w = scalar::eval_filter(filter, (sy as f32 - center_y) * inv_scale);
                if w != 0.0 {
                    w_sum += w;
                }
            }
            sy += step_y;
        }
        let inv_w = if w_sum.abs() > 1e-6 { 1.0 / w_sum } else { 1.0 };

        let dst_row_off = (dy as usize) * row_floats;
        let dst_out = dst_rgba
            .get_mut(dst_row_off..dst_row_off + row_floats)
            .ok_or(DiamError::OutputBufferTooSmall)?;

        let mut float_off = 0usize;
        while float_off < row_floats {
            let chunk = (row_floats - float_off).min(CHUNK_FLOATS);
            if let Some(acc_slice) = acc_f32_tile.get_mut(..chunk) {
                acc_slice.fill(0.0);

                let mut sy_loop = start_y;
                while sy_loop <= end_y {
                    let clamped = sy_loop.clamp(0, src_h_i - 1);
                    let w = scalar::eval_filter(filter, (sy_loop as f32 - center_y) * inv_scale);
                    if w != 0.0 {
                        let slot = (clamped as usize) % ring_rows;
                        if slot_src_y.get(slot).copied() == Some(clamped) {
                            let byte_start = slot * row_bytes + float_off * 4;
                            let byte_end = byte_start + chunk * 4;
                            if let (Some(src_bytes), Some(tmp_tile)) = (
                                ring_mem.get(byte_start..byte_end),
                                row_f32_tile.get_mut(..chunk),
                            ) {
                                read_f32_row(src_bytes, tmp_tile);
                                accumulate_weighted_row(acc_slice, tmp_tile, w * inv_w);
                            }
                        }
                    }
                    sy_loop += step_y;
                }

                if let Some(out_slice) = dst_out.get_mut(float_off..float_off + chunk) {
                    linear_premul_to_srgb_row(acc_slice, out_slice);
                }
            }
            float_off += chunk;
        }
    }

    // Scrub stack tiles containing linear pixel samples.
    volatile_zero_f32(&mut row_f32_tile);
    volatile_zero_f32(&mut acc_f32_tile);
    volatile_zero(scratch);
    Ok(())
}

/// Resamples a wide scanline (`dst_w > 1024`) into a `u8` byte buffer without heap allocation.
fn resample_row_horizontal_into_bytes(
    src_rgba: &[u8],
    src_w: u32,
    dst_w: u32,
    filter: ResizeFilter,
    dst_bytes: &mut [u8],
    tile_buf: &mut [f32; 4096],
) -> Result<(), DiamError> {
    let (radius, inv_scale) = axis_kernel_params(src_w, dst_w, filter);
    let scale = src_w as f32 / dst_w as f32;
    let src_w_i = src_w as i32;

    let mut dx_start = 0u32;
    while dx_start < dst_w {
        let count = (dst_w - dx_start).min(1024);
        for local_x in 0..count {
            let dx = dx_start + local_x;
            let center = (dx as f32 + 0.5) * scale - 0.5;
            let start = ceil_i32(center - radius);
            let end = floor_i32(center + radius);
            let step = if (end - start) > 64 {
                ((end - start) / 64).max(1)
            } else {
                1
            };

            let mut acc = [0.0f32; 4];
            let mut w_sum = 0.0f32;
            let mut sx = start;
            while sx <= end {
                let clamped = sx.clamp(0, src_w_i - 1) as usize;
                let w = scalar::eval_filter(filter, (sx as f32 - center) * inv_scale);
                if w != 0.0
                    && let Some(&[r0, g0, b0, a0]) = src_rgba.get(clamped * 4..clamped * 4 + 4)
                {
                    let a = f32::from(a0) / 255.0;
                    acc[0] += srgb_u8_to_linear(r0) * a * w;
                    acc[1] += srgb_u8_to_linear(g0) * a * w;
                    acc[2] += srgb_u8_to_linear(b0) * a * w;
                    acc[3] += a * w;
                    w_sum += w;
                }
                sx += step;
            }

            let off = (local_x as usize) * 4;
            if let Some([d0, d1, d2, d3]) = tile_buf.get_mut(off..off + 4) {
                if w_sum.abs() > 1e-6 {
                    let inv = 1.0 / w_sum;
                    *d0 = acc[0] * inv;
                    *d1 = acc[1] * inv;
                    *d2 = acc[2] * inv;
                    *d3 = acc[3] * inv;
                } else {
                    let nearest = round_i32(center).clamp(0, src_w_i - 1) as usize;
                    if let Some(&[r0, g0, b0, a0]) = src_rgba.get(nearest * 4..nearest * 4 + 4) {
                        let a = f32::from(a0) / 255.0;
                        *d0 = srgb_u8_to_linear(r0) * a;
                        *d1 = srgb_u8_to_linear(g0) * a;
                        *d2 = srgb_u8_to_linear(b0) * a;
                        *d3 = a;
                    }
                }
            }
        }

        let byte_start = (dx_start as usize) * 16;
        let byte_len = (count as usize) * 16;
        if let (Some(dst_slice), Some(src_tile)) = (
            dst_bytes.get_mut(byte_start..byte_start + byte_len),
            tile_buf.get(..(count as usize) * 4),
        ) {
            write_f32_row(src_tile, dst_slice);
        }
        dx_start += count;
    }

    Ok(())
}

#[cfg(all(test, feature = "std"))]
mod ring_alpha_tests {
    use super::*;
    use crate::arena::OwnedArena;

    #[test]
    fn opaque_large_downscale_stays_opaque() {
        let (sw, sh, dw, dh) = (200u32, 200u32, 10u32, 10u32);
        let src = std::vec![255u8; (sw * sh * 4) as usize];
        let mut dst = std::vec![0u8; (dw * dh * 4) as usize];
        let mut owned = OwnedArena::new(4 * 1024 * 1024);
        let mut arena = owned.as_arena();
        let r = resize_rgba_in_arena(
            &src,
            sw,
            sh,
            dw,
            dh,
            ResizeFilter::Lanczos3,
            &mut arena,
            &mut dst,
        );
        assert!(r.is_ok());
        assert!(
            dst.chunks(4)
                .all(|px| px.get(3).copied().unwrap_or(0) >= 254)
        );
    }
}