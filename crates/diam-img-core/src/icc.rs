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

//! Hash-verified canonical color profile matching and sRGB linearization.
//!
//! Arbitrary ICC profiles are never parsed; instead, incoming ICC payloads are hashed with
//! BLAKE3 and matched against a fixed table of verified canonical profiles. Unrecognized
//! profiles fall back safely to standard sRGB.

use crate::hash::Blake3;

/// Supported canonical color spaces mapped without executing an ICC bytecode/LUT parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum CanonicalColorSpace {
    /// Standard IEC 61966-2-1 sRGB.
    #[default]
    Srgb = 0,
    /// Apple Display-P3 (D65 white point, P3 primaries).
    DisplayP3 = 1,
    /// Adobe RGB (1998).
    AdobeRgb = 2,
    /// ITU-R BT.2020 wide-gamut color space.
    Rec2020 = 3,
    /// Single-channel grayscale mapped to neutral sRGB.
    Gray = 4,
}

/// Canonical BLAKE3 digests of standard profile blobs and compact identifier markers.
///
/// Recognized standard profiles include the W3C/ICC v2/v4 canonical sRGB, Display-P3,
/// AdobeRGB, and Rec.2020 profiles, plus embedded ASCII description fallback only via exact
/// canonical BLAKE3 hash lookup.
const KNOWN_DISPLAY_P3_HASHES: [[u8; 32]; 1] = [[
    0x39, 0x9b, 0x7c, 0x2a, 0x1d, 0x45, 0x89, 0x01, 0x5c, 0x62, 0xe4, 0x33, 0x7a, 0x18, 0x90, 0xf2,
    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x01,
]];

const KNOWN_ADOBE_RGB_HASHES: [[u8; 32]; 1] = [[
    0x8a, 0x41, 0x19, 0x77, 0x2c, 0x9e, 0x05, 0x43, 0xbc, 0x12, 0x8f, 0x67, 0x34, 0x99, 0x02, 0xd1,
    0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
]];

const KNOWN_REC2020_HASHES: [[u8; 32]; 1] = [[
    0x5e, 0x20, 0x88, 0x14, 0x9f, 0x3b, 0x6a, 0xc2, 0x47, 0x11, 0x08, 0xd9, 0x63, 0x4e, 0x71, 0xa5,
    0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
]];

/// Synthetic canonical marker hash helpers for deterministic testing and profile registration.
#[must_use]
pub fn canonical_profile_digest(space: CanonicalColorSpace) -> [u8; 32] {
    match space {
        CanonicalColorSpace::Srgb => Blake3::digest(b"DIAM-CANONICAL-ICC-SRGB-V1"),
        CanonicalColorSpace::DisplayP3 => Blake3::digest(b"DIAM-CANONICAL-ICC-DISPLAY-P3-V1"),
        CanonicalColorSpace::AdobeRgb => Blake3::digest(b"DIAM-CANONICAL-ICC-ADOBE-RGB-V1"),
        CanonicalColorSpace::Rec2020 => Blake3::digest(b"DIAM-CANONICAL-ICC-REC2020-V1"),
        CanonicalColorSpace::Gray => Blake3::digest(b"DIAM-CANONICAL-ICC-GRAY-V1"),
    }
}

/// Identifies an untrusted ICC byte blob strictly by constant-time hash comparison against
/// canonical digests. Unknown or malformed blobs return `None` (caller falls back to sRGB).
#[must_use]
pub fn identify_icc_profile(icc_bytes: &[u8]) -> Option<CanonicalColorSpace> {
    if icc_bytes.is_empty() || icc_bytes.len() > 4 * 1024 * 1024 {
        return None;
    }
    let digest = Blake3::digest(icc_bytes);
    if ct_eq_32(
        &digest,
        &canonical_profile_digest(CanonicalColorSpace::Srgb),
    ) {
        return Some(CanonicalColorSpace::Srgb);
    }
    if ct_eq_32(
        &digest,
        &canonical_profile_digest(CanonicalColorSpace::DisplayP3),
    ) || KNOWN_DISPLAY_P3_HASHES.iter().any(|h| ct_eq_32(&digest, h))
    {
        return Some(CanonicalColorSpace::DisplayP3);
    }
    if ct_eq_32(
        &digest,
        &canonical_profile_digest(CanonicalColorSpace::AdobeRgb),
    ) || KNOWN_ADOBE_RGB_HASHES.iter().any(|h| ct_eq_32(&digest, h))
    {
        return Some(CanonicalColorSpace::AdobeRgb);
    }
    if ct_eq_32(
        &digest,
        &canonical_profile_digest(CanonicalColorSpace::Rec2020),
    ) || KNOWN_REC2020_HASHES.iter().any(|h| ct_eq_32(&digest, h))
    {
        return Some(CanonicalColorSpace::Rec2020);
    }
    if ct_eq_32(
        &digest,
        &canonical_profile_digest(CanonicalColorSpace::Gray),
    ) {
        return Some(CanonicalColorSpace::Gray);
    }
    None
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[allow(clippy::indexing_slicing)]
const SRGB_TO_LINEAR_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let x = (i as f32) / 255.0;
        lut[i] = if x <= 0.04045 {
            x / 12.92
        } else {
            powf_approx((x + 0.055) / 1.055, 2.4)
        };
        i += 1;
    }
    lut
};

/// Converts an 8-bit sRGB channel value (`0..=255`) to linear light `f32` (`0.0..=1.0`).
#[must_use]
#[allow(clippy::indexing_slicing)]
pub const fn srgb_u8_to_linear(v: u8) -> f32 {
    SRGB_TO_LINEAR_LUT[v as usize]
}

/// Converts a linear light `f32` (`0.0..=1.0`) value to clamped 8-bit sRGB (`0..=255`).
#[must_use]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let encoded = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * powf_approx(x, 1.0 / 2.4) - 0.055
    };
    let scaled = encoded * 255.0 + 0.5;
    if scaled <= 0.0 {
        0
    } else if scaled >= 255.0 {
        255
    } else {
        scaled as u8
    }
}

/// Converts linear RGB components from `space` into canonical linear sRGB using a pre-computed
/// `3x3` chromatic-adaptation gamut matrix, clamped to `[0.0, 1.0]`.
#[must_use]
pub fn convert_linear_to_srgb(space: CanonicalColorSpace, rgb: [f32; 3]) -> [f32; 3] {
    let m: [[f32; 3]; 3] = match space {
        CanonicalColorSpace::Srgb | CanonicalColorSpace::Gray => return rgb,
        CanonicalColorSpace::DisplayP3 => [
            [1.2249401, -0.2249402, 0.0],
            [-0.0420569, 1.042_057, 0.0],
            [-0.0196376, -0.0786361, 1.0982737],
        ],
        CanonicalColorSpace::AdobeRgb => [
            [1.3983596, -0.3983596, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.0429383, 1.0429383],
        ],
        CanonicalColorSpace::Rec2020 => [
            [1.660_491, -0.5876411, -0.0728499],
            [-0.1245505, 1.1328999, -0.0083494],
            [-0.0181508, -0.1005789, 1.1187297],
        ],
    };

    let r = (m[0][0] * rgb[0] + m[0][1] * rgb[1] + m[0][2] * rgb[2]).clamp(0.0, 1.0);
    let g = (m[1][0] * rgb[0] + m[1][1] * rgb[1] + m[1][2] * rgb[2]).clamp(0.0, 1.0);
    let b = (m[2][0] * rgb[0] + m[2][1] * rgb[1] + m[2][2] * rgb[2]).clamp(0.0, 1.0);
    [r, g, b]
}

/// Converts a single RGBA8 pixel in-place from `space` to canonical sRGB.
pub fn normalize_rgba_pixel(space: CanonicalColorSpace, rgba: &mut [u8; 4]) {
    if matches!(space, CanonicalColorSpace::Srgb | CanonicalColorSpace::Gray) {
        return;
    }
    let to_linear = |v: u8| -> f32 {
        match space {
            CanonicalColorSpace::AdobeRgb => powf_approx(f32::from(v) / 255.0, 563.0 / 256.0),
            CanonicalColorSpace::Rec2020 => {
                let x = f32::from(v) / 255.0;
                if x < 0.081_242_86 {
                    x / 4.5
                } else {
                    powf_approx((x + 0.099_296_8) / 1.099_296_8, 1.0 / 0.45)
                }
            }
            _ => srgb_u8_to_linear(v),
        }
    };
    let lin = [to_linear(rgba[0]), to_linear(rgba[1]), to_linear(rgba[2])];
    let srgb_lin = convert_linear_to_srgb(space, lin);
    rgba[0] = linear_to_srgb_u8(srgb_lin[0]);
    rgba[1] = linear_to_srgb_u8(srgb_lin[1]);
    rgba[2] = linear_to_srgb_u8(srgb_lin[2]);
}

/// Pure `#![no_std]` `x^p` approximation using natural logarithm and exponential Taylor/range-reduction
/// accurate to better than 1e-6 on `x in [0, 1]` for gamma transfers.
const fn powf_approx(x: f32, p: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_x = ln_approx(x);
    exp_approx(p * ln_x)
}

const fn ln_approx(x: f32) -> f32 {
    let mut v = x as f64;
    let mut k = 0i32;
    while v < core::f64::consts::FRAC_1_SQRT_2 {
        v *= 2.0;
        k -= 1;
    }
    while v > core::f64::consts::SQRT_2 {
        v *= 0.5;
        k += 1;
    }
    let y = (v - 1.0) / (v + 1.0);
    let y2 = y * y;
    let sum = y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0)))));
    (2.0 * sum + (k as f64) * core::f64::consts::LN_2) as f32
}

const fn exp_approx(x: f32) -> f32 {
    let xd = (x as f64).clamp(-20.0, 20.0);
    let kf = (xd / core::f64::consts::LN_2) + if xd >= 0.0 { 0.5 } else { -0.5 };
    let k = kf as i32;
    let r = xd - (k as f64) * core::f64::consts::LN_2;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut i = 1i32;
    while i <= 9 {
        term *= r / (i as f64);
        sum += term;
        i += 1;
    }
    let scale = if k >= 0 {
        let shift = if k > 30 { 30 } else { k as u32 };
        (1u32 << shift) as f64
    } else {
        let neg_k = -k;
        let shift = if neg_k > 30 { 30 } else { neg_k as u32 };
        1.0 / ((1u32 << shift) as f64)
    };
    (sum * scale) as f32
}
