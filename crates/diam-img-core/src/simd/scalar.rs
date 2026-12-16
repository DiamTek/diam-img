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

//! Scalar `#![no_std]` Lanczos-3 and Mitchell-Netravali resampling kernels.

use crate::policy::ResizeFilter;

const PI: f64 = core::f64::consts::PI;

/// Pure `#![no_std]` `sin(x)` using range reduction and a 7-term Taylor polynomial.
#[must_use]
pub fn sin_approx(x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut r = x % two_pi;
    if r > PI {
        r -= two_pi;
    } else if r < -PI {
        r += two_pi;
    }
    if r > PI * 0.5 {
        r = PI - r;
    } else if r < -PI * 0.5 {
        r = -PI - r;
    }
    let r2 = r * r;
    r * (1.0
        - r2 * (1.0 / 6.0
            - r2 * (1.0 / 120.0
                - r2 * (1.0 / 5_040.0 - r2 * (1.0 / 362_880.0 - r2 * (1.0 / 39_916_800.0))))))
}

/// Evaluates the Lanczos-3 kernel (`|x| < 3.0`).
#[must_use]
pub fn lanczos3(x: f32) -> f32 {
    let ax = f64::from(x.abs());
    if ax < 1e-7 {
        return 1.0;
    }
    if ax >= 3.0 {
        return 0.0;
    }
    let pix = PI * ax;
    let pix3 = pix / 3.0;
    ((sin_approx(pix) * sin_approx(pix3)) / (pix * pix3)) as f32
}

/// Evaluates the Mitchell-Netravali cubic kernel (`B = 1/3, C = 1/3`, `|x| < 2.0`).
#[must_use]
pub fn mitchell(x: f32) -> f32 {
    let ax = x.abs();
    if ax >= 2.0 {
        return 0.0;
    }
    const B: f32 = 1.0 / 3.0;
    const C: f32 = 1.0 / 3.0;
    let ax2 = ax * ax;
    let ax3 = ax2 * ax;
    if ax < 1.0 {
        ((12.0 - 9.0 * B - 6.0 * C) * ax3 + (-18.0 + 12.0 * B + 6.0 * C) * ax2 + (6.0 - 2.0 * B))
            / 6.0
    } else {
        ((-B - 6.0 * C) * ax3
            + (6.0 * B + 30.0 * C) * ax2
            + (-12.0 * B - 48.0 * C) * ax
            + (8.0 * B + 24.0 * C))
            / 6.0
    }
}

/// Evaluates the selected [`ResizeFilter`] kernel at offset `x`.
#[must_use]
pub fn eval_filter(filter: ResizeFilter, x: f32) -> f32 {
    match filter {
        ResizeFilter::Lanczos3 => lanczos3(x),
        ResizeFilter::Mitchell => mitchell(x),
    }
}

/// Returns the base radius (`3.0` for Lanczos-3, `2.0` for Mitchell).
#[must_use]
pub const fn filter_radius(filter: ResizeFilter) -> f32 {
    match filter {
        ResizeFilter::Lanczos3 => 3.0,
        ResizeFilter::Mitchell => 2.0,
    }
}

/// Scalar `dst[i] += src[i] * weight` accumulation over `f32` slices.
pub fn accumulate_weighted_row_scalar(dst: &mut [f32], src: &[f32], weight: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s * weight;
    }
}
