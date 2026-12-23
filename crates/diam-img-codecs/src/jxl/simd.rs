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

//! Safe `#![no_std]` auto-vectorizable 8-lane batch kernels for JPEG XL
//! (`ISO/IEC 18181-1`) VarDCT and Modular hot loops.
//!
//! All functions use fixed-width `[f32; 8]` and `[i32; 8]` arrays with
//! straight-line destructuring and iterator-free/panic-free lane ops so LLVM
//! can emit AVX2, NEON, or WASM128 vector instructions while preserving
//! `#![forbid(unsafe_code)]` and `clippy::indexing_slicing`.

/// Opsin bias constant from `ISO/IEC 18181-1` Annex C.
const OPSIN_BIAS: f32 = -0.003_793_073_4;
/// Cube root of `OPSIN_BIAS` (`-(-OPSIN_BIAS)^(1/3)`).
const CBRT_OPSIN_BIAS: f32 = -0.155_954_2;

/// `0.5 / cos((i + 0.5) * pi / 8)` for `i = 0..4`.
const SEC_HALF_8: [f32; 4] = [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_6];

/// `0.5 / cos((i + 0.5) * pi / 4)` for `i = 0..2`.
const SEC_HALF_4: [f32; 2] = [0.541_196_1, 1.306_563];

/// Exact 1D 4-point forward DCT butterfly matching `jxl_dct4_1d(..., true)`.
#[inline]
fn dct4_fwd(io: [f32; 4]) -> [f32; 4] {
    let [x0, x1, x2, x3] = io;
    let [s0, s1] = SEC_HALF_4;
    let a0 = (x0 + x3) * 0.5;
    let a1 = (x1 + x2) * 0.5;
    let b0 = (x0 - x3) * 0.5 * s0;
    let b1 = (x1 - x2) * 0.5 * s1;

    let e0 = (a0 + a1) * 0.5;
    let e1 = (a0 - a1) * 0.5;
    let o0 = (b0 + b1) * 0.5 * core::f32::consts::SQRT_2;
    let o1 = (b0 - b1) * 0.5;
    [e0, o0 + o1, e1, o1]
}

/// Exact 1D 4-point inverse DCT butterfly matching `jxl_dct4_inv_f32`.
#[inline]
fn dct4_inv(io: [f32; 4]) -> [f32; 4] {
    let [x0, x1, x2, x3] = io;
    let [sec0, sec1] = SEC_HALF_4;
    let t0 = x0 + x2;
    let t1 = x0 - x2;
    let t2 = x1 * core::f32::consts::SQRT_2;
    let t3 = x3 + x1;
    let a0 = (t2 + t3) * sec0;
    let a1 = (t2 - t3) * sec1;
    [t0 + a0, t1 + a1, t1 - a1, t0 - a0]
}

/// 1D 8-point forward DCT butterfly matching `jxl_dct_1d` for `n == 8`.
#[inline]
#[must_use]
pub(crate) fn dct8_row8(io: [f32; 8]) -> [f32; 8] {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = io;
    let [sec0, sec1, sec2, sec3] = SEC_HALF_8;

    let s0 = (x0 + x7) * 0.5;
    let s1 = (x1 + x6) * 0.5;
    let s2 = (x2 + x5) * 0.5;
    let s3 = (x3 + x4) * 0.5;

    let d0 = (x0 - x7) * 0.5 * sec0;
    let d1 = (x1 - x6) * 0.5 * sec1;
    let d2 = (x2 - x5) * 0.5 * sec2;
    let d3 = (x3 - x4) * 0.5 * sec3;

    let [e0, e1, e2, e3] = dct4_fwd([s0, s1, s2, s3]);
    let [o0_raw, o1, o2, o3] = dct4_fwd([d0, d1, d2, d3]);
    let o0 = o0_raw * core::f32::consts::SQRT_2;

    [e0, o0 + o1, e1, o1 + o2, e2, o2 + o3, e3, o3]
}

/// 1D 8-point inverse DCT butterfly matching `jxl_dct8_inv_1d_f32`.
#[inline]
#[must_use]
pub(crate) fn idct8_row8(io: [f32; 8]) -> [f32; 8] {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = io;
    let [sec0, sec1, sec2, sec3] = SEC_HALF_8;

    let [e0, e1, e2, e3] = dct4_inv([x0, x2, x4, x6]);
    let [o0, o1, o2, o3] = dct4_inv([x1 * core::f32::consts::SQRT_2, x3 + x1, x5 + x3, x7 + x5]);

    let r0 = o0 * sec0;
    let r1 = o1 * sec1;
    let r2 = o2 * sec2;
    let r3 = o3 * sec3;

    [
        e0 + r0,
        e1 + r1,
        e2 + r2,
        e3 + r3,
        e3 - r3,
        e2 - r2,
        e1 - r1,
        e0 - r0,
    ]
}

/// Fast `log2(x)` for positive finite `x` matching `jxl_log2_f32`.
#[inline]
fn log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let ln_m = 2.0 * t * (1.0 + t2 * (0.333_333_34 + t2 * (0.2 + t2 * 0.142_857_15)));
    exp as f32 + ln_m * core::f32::consts::LOG2_E
}

/// Fast `exp2(x)` matching `jxl_exp2_f32`.
#[inline]
fn exp2_f32(x: f32) -> f32 {
    let xc = x.clamp(-126.0, 126.0);
    let xi = if xc >= 0.0 {
        xc as i32
    } else {
        xc as i32 - i32::from(xc != (xc as i32) as f32)
    };
    let xf = xc - xi as f32;
    let u = xf * core::f32::consts::LN_2;
    let p =
        1.0 + u * (1.0 + u * (0.5 + u * (0.166_666_67 + u * (0.041_666_668 + u * 0.008_333_334))));
    let pow2i = f32::from_bits(((xi + 127) as u32) << 23);
    pow2i * p
}

/// Cube root for non-negative `f32` matching `jxl_vardct_enc::f32_cbrt`.
#[cfg(any(feature = "alloc", test))]
#[inline]
fn cbrt_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut g = f32::from_bits(x.to_bits() / 3 + 0x2a51_37a0);
    for _ in 0..4usize {
        let g2 = g * g;
        if g2 == 0.0 {
            return 0.0;
        }
        g = (2.0 * g + x / g2) * (1.0 / 3.0);
    }
    g
}

/// Linear `[0, 1]` to sRGB `u8` matching `jxl_linear_to_srgb_u8`.
#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let vc = v.clamp(0.0, 1.0);
    let srgb = if vc <= 0.003_130_8 {
        12.92 * vc
    } else {
        1.055 * exp2_f32(log2_f32(vc) * (1.0 / 2.4)) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// sRGB `u8` to linear `[0, 1]` matching `jxl_vardct_enc::srgb_u8_to_linear`.
#[cfg(any(feature = "alloc", test))]
#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) * (1.0 / 255.0);
    if s <= 0.040_45 {
        s * (1.0 / 12.92)
    } else {
        let base = (s + 0.055) * (1.0 / 1.055);
        exp2_f32(2.4 * log2_f32(base))
    }
}

/// Converts a single JXL `XYB` sample triplet to `RGBA8` (`alpha = 255`).
#[inline]
fn xyb_to_srgb_rgba8_one(x: f32, y: f32, b: f32) -> [u8; 4] {
    let g_l = (y + x) - CBRT_OPSIN_BIAS;
    let g_m = (y - x) - CBRT_OPSIN_BIAS;
    let g_s = b - CBRT_OPSIN_BIAS;
    let l = g_l * g_l * g_l + OPSIN_BIAS;
    let m = g_m * g_m * g_m + OPSIN_BIAS;
    let s = g_s * g_s * g_s + OPSIN_BIAS;
    let r_lin = 11.031_567 * l - 9.866_944 * m - 0.164_623 * s;
    let g_lin = -3.254_147_3 * l + 4.418_770_3 * m - 0.164_623 * s;
    let b_lin = -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s;
    [
        linear_to_srgb_u8(r_lin),
        linear_to_srgb_u8(g_lin),
        linear_to_srgb_u8(b_lin),
        255,
    ]
}

/// Converts an 8-pixel batch of JXL `XYB` values to `RGBA8` (`alpha = 255`).
///
/// Structured as fixed 8-lane ops for LLVM auto-vectorization.
#[inline]
#[must_use]
pub(crate) fn xyb_to_srgb_rgba8_x8(x: [f32; 8], y: [f32; 8], b: [f32; 8]) -> [[u8; 4]; 8] {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
    let [y0, y1, y2, y3, y4, y5, y6, y7] = y;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = b;
    [
        xyb_to_srgb_rgba8_one(x0, y0, b0),
        xyb_to_srgb_rgba8_one(x1, y1, b1),
        xyb_to_srgb_rgba8_one(x2, y2, b2),
        xyb_to_srgb_rgba8_one(x3, y3, b3),
        xyb_to_srgb_rgba8_one(x4, y4, b4),
        xyb_to_srgb_rgba8_one(x5, y5, b5),
        xyb_to_srgb_rgba8_one(x6, y6, b6),
        xyb_to_srgb_rgba8_one(x7, y7, b7),
    ]
}

/// Converts a single sRGB `RGBA8` pixel into JXL `XYB`.
#[cfg(any(feature = "alloc", test))]
#[inline]
fn srgb_rgba8_to_xyb_one(px: [u8; 4]) -> (f32, f32, f32) {
    let rl = srgb_u8_to_linear(px[0]);
    let gl = srgb_u8_to_linear(px[1]);
    let bl = srgb_u8_to_linear(px[2]);
    let l = (0.3 * rl + 0.622 * gl + 0.078 * bl - OPSIN_BIAS).max(0.0);
    let m = (0.23 * rl + 0.692 * gl + 0.078 * bl - OPSIN_BIAS).max(0.0);
    let s = (0.243_422_7 * rl + 0.204_767_45 * gl + 0.551_809_85 * bl - OPSIN_BIAS).max(0.0);
    let g_l = cbrt_f32(l) + CBRT_OPSIN_BIAS;
    let g_m = cbrt_f32(m) + CBRT_OPSIN_BIAS;
    let g_s = cbrt_f32(s) + CBRT_OPSIN_BIAS;
    (0.5 * (g_l - g_m), 0.5 * (g_l + g_m), g_s)
}

/// Converts an 8-pixel batch of sRGB `RGBA8` pixels into JXL `XYB` planes.
///
/// Alpha channel is ignored. Structured as fixed 8-lane ops for LLVM auto-vectorization.
#[cfg(any(feature = "alloc", test))]
#[inline]
#[must_use]
pub(crate) fn srgb_rgba8_to_xyb_x8(rgba: [[u8; 4]; 8]) -> ([f32; 8], [f32; 8], [f32; 8]) {
    let [p0, p1, p2, p3, p4, p5, p6, p7] = rgba;
    let (x0, y0, b0) = srgb_rgba8_to_xyb_one(p0);
    let (x1, y1, b1) = srgb_rgba8_to_xyb_one(p1);
    let (x2, y2, b2) = srgb_rgba8_to_xyb_one(p2);
    let (x3, y3, b3) = srgb_rgba8_to_xyb_one(p3);
    let (x4, y4, b4) = srgb_rgba8_to_xyb_one(p4);
    let (x5, y5, b5) = srgb_rgba8_to_xyb_one(p5);
    let (x6, y6, b6) = srgb_rgba8_to_xyb_one(p6);
    let (x7, y7, b7) = srgb_rgba8_to_xyb_one(p7);
    (
        [x0, x1, x2, x3, x4, x5, x6, x7],
        [y0, y1, y2, y3, y4, y5, y6, y7],
        [b0, b1, b2, b3, b4, b5, b6, b7],
    )
}

/// 8-pixel batch inverse `YCoCg` Reversible Color Transform matching
/// `iso_mod_inverse_rct` (`ty == 6`, `perm == 0`).
#[inline]
#[must_use]
pub(crate) fn ycocg_to_rgb_x8(
    y: [i32; 8],
    co: [i32; 8],
    cg: [i32; 8],
) -> ([i32; 8], [i32; 8], [i32; 8]) {
    let mut r = [0_i32; 8];
    let mut g = [0_i32; 8];
    let mut b = [0_i32; 8];
    for (((((yv, cov), cgv), rd), gr), bl) in y
        .into_iter()
        .zip(co)
        .zip(cg)
        .zip(r.iter_mut())
        .zip(g.iter_mut())
        .zip(b.iter_mut())
    {
        let tmp = yv.wrapping_sub(cgv >> 1);
        let gv = cgv.wrapping_add(tmp);
        let bv = tmp.wrapping_sub(cov >> 1);
        let rv = bv.wrapping_add(cov);
        *rd = rv;
        *gr = gv;
        *bl = bv;
    }
    (r, g, b)
}

/// 8-pixel batch forward `YCoCg` Reversible Color Transform matching
/// `iso_mod_forward_ycocg`.
#[inline]
#[must_use]
pub(crate) fn rgb_to_ycocg_x8(
    r: [i32; 8],
    g: [i32; 8],
    b: [i32; 8],
) -> ([i32; 8], [i32; 8], [i32; 8]) {
    let mut y = [0_i32; 8];
    let mut co = [0_i32; 8];
    let mut cg = [0_i32; 8];
    for (((((rv, gv), bv), yd), cod), cgd) in r
        .into_iter()
        .zip(g)
        .zip(b)
        .zip(y.iter_mut())
        .zip(co.iter_mut())
        .zip(cg.iter_mut())
    {
        let co_v = rv.wrapping_sub(bv);
        let tmp = bv.wrapping_add(co_v >> 1);
        let cg_v = gv.wrapping_sub(tmp);
        let y_v = tmp.wrapping_add(cg_v >> 1);
        *yd = y_v;
        *cod = co_v;
        *cgd = cg_v;
    }
    (y, co, cg)
}

/// 8-lane Edge-Preserving Filter (EPF) weight computation and weighted accumulation.
///
/// Computes `w[i] = (1.0 + sad[i] * neg_inv_sigma[i]).max(0.0)` and accumulates
/// `sum_w[i] += w[i]` and `acc[p][i] += w[i] * neighbor[p][i]` for each plane `p`.
#[inline]
pub(crate) fn epf_step_x8(
    neighbor: [[f32; 8]; 3],
    sad: [f32; 8],
    neg_inv_sigma: [f32; 8],
    sum_w: &mut [f32; 8],
    acc: &mut [[f32; 8]; 3],
) {
    let mut w = [0.0_f32; 8];
    for (((s, n), wd), sw) in sad
        .into_iter()
        .zip(neg_inv_sigma)
        .zip(w.iter_mut())
        .zip(sum_w.iter_mut())
    {
        let wt = (1.0 + s * n).max(0.0);
        *wd = wt;
        *sw += wt;
    }
    for (nb_plane, acc_plane) in neighbor.into_iter().zip(acc.iter_mut()) {
        for ((nb, ac), wt) in nb_plane.into_iter().zip(acc_plane.iter_mut()).zip(w) {
            *ac += wt * nb;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct8_and_idct8_roundtrip_and_edge_values() {
        let cases: [[f32; 8]; 4] = [
            [0.0; 8],
            [1.0; 8],
            [128.0, -128.0, 255.0, 0.0, -64.5, 64.5, 19.25, -255.0],
            [
                1.0e-3, -2.0e-3, 3.0e-3, -4.0e-3, 5.0e-3, -6.0e-3, 7.0e-3, -8.0e-3,
            ],
        ];
        for input in cases {
            let fwd = dct8_row8(input);
            let inv = idct8_row8(fwd);
            for i in 0..8 {
                let err = (inv[i] - input[i]).abs();
                assert!(
                    err < 1.0e-3,
                    "roundtrip mismatch at {i}: input={} got={} err={err}",
                    input[i],
                    inv[i]
                );
            }
        }
    }

    #[test]
    fn xyb_to_srgb_rgba8_x8_edge_values() {
        let x = [0.0, 0.0, 0.0, -0.5, 0.5, 0.0, 0.0, 0.0];
        let y = [0.0, 0.5, 1.0, 0.5, 0.5, 10.0, -10.0, 0.25];
        let b = [0.0, 0.5, 1.0, 0.0, 1.0, 10.0, -10.0, 0.75];
        let out = xyb_to_srgb_rgba8_x8(x, y, b);
        for px in out {
            assert_eq!(px[3], 255);
        }
        // Extreme positive should clamp to white, extreme negative to black.
        assert_eq!(out[5], [255, 255, 255, 255]);
        assert_eq!(out[6], [0, 0, 0, 255]);
    }

    #[test]
    fn srgb_rgba8_to_xyb_x8_roundtrip() {
        let rgba: [[u8; 4]; 8] = [
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [128, 128, 128, 255],
            [12, 180, 240, 255],
            [200, 64, 32, 255],
        ];
        let (x, y, b) = srgb_rgba8_to_xyb_x8(rgba);
        let back = xyb_to_srgb_rgba8_x8(x, y, b);
        for i in 0..8 {
            for c in 0..3 {
                let diff = i32::from(back[i][c]).abs_diff(i32::from(rgba[i][c]));
                assert!(
                    diff <= 2,
                    "XYB roundtrip mismatch at pixel {i} ch {c}: src={} dst={}",
                    rgba[i][c],
                    back[i][c]
                );
            }
            assert_eq!(back[i][3], 255);
        }
    }

    #[test]
    fn ycocg_x8_bit_exact_roundtrip() {
        let r = [0, 128, 255, 10, 240, 64, 192, -5];
        let g = [0, 128, 255, 200, 30, 128, 64, 12];
        let b = [0, 128, 255, 100, 150, 255, 0, -20];
        let (y, co, cg) = rgb_to_ycocg_x8(r, g, b);
        let (rr, gg, bb) = ycocg_to_rgb_x8(y, co, cg);
        assert_eq!(rr, r);
        assert_eq!(gg, g);
        assert_eq!(bb, b);
    }

    #[test]
    fn epf_step_x8_matches_scalar_reference() {
        let neighbor = [
            [0.1, 0.2, 0.3, 0.4, -0.5, 0.6, 0.7, 0.8],
            [0.8, 0.7, 0.6, 0.5, 0.4, -0.3, 0.2, 0.1],
            [0.0, 0.5, 1.0, -1.0, 0.25, 0.75, -0.25, 0.0],
        ];
        let sad = [0.0, 0.5, 1.0, 2.0, 10.0, 0.1, 0.0, 5.0];
        let neg_inv_sigma = [-1.0, -0.5, -2.0, -0.25, -1.0, -0.1, -0.0, -0.3];
        let mut sum_w = [1.0; 8];
        let mut acc = [[0.0; 8]; 3];
        epf_step_x8(neighbor, sad, neg_inv_sigma, &mut sum_w, &mut acc);
        for i in 0..8 {
            let expected_w = (1.0 + sad[i] * neg_inv_sigma[i]).max(0.0);
            assert!((sum_w[i] - (1.0 + expected_w)).abs() < 1.0e-6);
            for p in 0..3 {
                let expected_acc = expected_w * neighbor[p][i];
                assert!((acc[p][i] - expected_acc).abs() < 1.0e-6);
            }
        }
    }
}