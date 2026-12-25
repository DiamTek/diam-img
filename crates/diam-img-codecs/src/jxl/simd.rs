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

/// 8-lane unrolled 2D `8×8` inverse DCT using `[f32; 8]` row/column butterfly passes.
///
/// Matches two-pass `idct8_row8` (rows then columns) while exposing straight-line
/// 8-lane arithmetic for LLVM SLP vectorization with zero `unsafe`.
#[inline]
pub(crate) fn idct8x8_simd(block: &mut [f32; 64]) {
    let mut rows = [[0.0_f32; 8]; 8];
    for (row, &r_in) in rows.iter_mut().zip(block.as_chunks::<8>().0.iter()) {
        *row = idct8_row8(r_in);
    }
    let [r0_in, r1_in, r2_in, r3_in, r4_in, r5_in, r6_in, r7_in] = rows;
    let [sec0, sec1, sec2, sec3] = SEC_HALF_8;
    let [s4_0, s4_1] = SEC_HALF_4;
    let sqrt2 = core::f32::consts::SQRT_2;
    let mut out = [[0.0_f32; 8]; 8];
    for x in 0..8usize {
        let x0 = r0_in.get(x).copied().unwrap_or(0.0);
        let x1 = r1_in.get(x).copied().unwrap_or(0.0);
        let x2 = r2_in.get(x).copied().unwrap_or(0.0);
        let x3 = r3_in.get(x).copied().unwrap_or(0.0);
        let x4 = r4_in.get(x).copied().unwrap_or(0.0);
        let x5 = r5_in.get(x).copied().unwrap_or(0.0);
        let x6 = r6_in.get(x).copied().unwrap_or(0.0);
        let x7 = r7_in.get(x).copied().unwrap_or(0.0);

        // Even 4-point inverse DCT on [x0, x2, x4, x6].
        let et0 = x0 + x4;
        let et1 = x0 - x4;
        let et2 = x2 * sqrt2;
        let et3 = x6 + x2;
        let ea0 = (et2 + et3) * s4_0;
        let ea1 = (et2 - et3) * s4_1;
        let e0 = et0 + ea0;
        let e1 = et1 + ea1;
        let e2 = et1 - ea1;
        let e3 = et0 - ea0;

        // Odd 4-point inverse DCT on [x1*sqrt2, x3+x1, x5+x3, x7+x5].
        let ox0 = x1 * sqrt2;
        let ox1 = x3 + x1;
        let ox2 = x5 + x3;
        let ox3 = x7 + x5;
        let ot0 = ox0 + ox2;
        let ot1 = ox0 - ox2;
        let ot2 = ox1 * sqrt2;
        let ot3 = ox3 + ox1;
        let oa0 = (ot2 + ot3) * s4_0;
        let oa1 = (ot2 - ot3) * s4_1;
        let c0 = (ot0 + oa0) * sec0;
        let c1 = (ot1 + oa1) * sec1;
        let c2 = (ot1 - oa1) * sec2;
        let c3 = (ot0 - oa0) * sec3;

        let vals = [
            e0 + c0,
            e1 + c1,
            e2 + c2,
            e3 + c3,
            e3 - c3,
            e2 - c2,
            e1 - c1,
            e0 - c0,
        ];
        for (row, val) in out.iter_mut().zip(vals) {
            if let Some(slot) = row.get_mut(x) {
                *slot = val;
            }
        }
    }
    for (dst_chunk, &row) in block.as_chunks_mut::<8>().0.iter_mut().zip(out.iter()) {
        *dst_chunk = row;
    }
}

/// Processes an interior EPF row span (`x_start >= 3`, `x_end + 3 <= wi`) in 8-pixel batches
/// with branchless absolute-difference weighting and `[f32; 8]` accumulators.
#[cfg(any(feature = "alloc", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn epf_step_row(
    src: &[&[f32]; 3],
    pw: usize,
    y: usize,
    x_start: usize,
    x_end: usize,
    bw: usize,
    epf_sigma: &[f32],
    channel_scale: [f32; 3],
    kernel_offsets: &[(isize, isize)],
    dist_offsets: &[(isize, isize)],
    neg_inv_sigma_scale: f32,
    step_multiplier: f32,
    border_sad_mul: f32,
    dst: &mut [&mut [f32]; 3],
) {
    epf_step_row_at(
        src,
        pw,
        y,
        x_start,
        x_end,
        bw,
        epf_sigma,
        channel_scale,
        kernel_offsets,
        dist_offsets,
        neg_inv_sigma_scale,
        step_multiplier,
        border_sad_mul,
        y * pw,
        dst,
    );
}

#[cfg(any(feature = "alloc", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn epf_step_row_at(
    src: &[&[f32]; 3],
    pw: usize,
    y: usize,
    x_start: usize,
    x_end: usize,
    bw: usize,
    epf_sigma: &[f32],
    channel_scale: [f32; 3],
    kernel_offsets: &[(isize, isize)],
    dist_offsets: &[(isize, isize)],
    neg_inv_sigma_scale: f32,
    step_multiplier: f32,
    border_sad_mul: f32,
    dst_row_offset: usize,
    dst: &mut [&mut [f32]; 3],
) {
    let is_y_border = (y + 1) & 0b110 == 0;
    let by = y / 8;
    let mut x = x_start;
    while x + 8 <= x_end {
        let mut neg_inv_sigma = [0.0_f32; 8];
        let mut skip_mask = [false; 8];
        let mut acc = [[0.0_f32; 8]; 3];
        let mut sum_w = [1.0_f32; 8];
        let mut all_skip = true;
        let base_row = y * pw + x;
        for (acc_p, &src_p) in acc.iter_mut().zip(src.iter()) {
            if let Some(s) = src_p.get(base_row..base_row + 8) {
                acc_p.copy_from_slice(s);
            }
        }
        for lane in 0..8usize {
            let xl = x + lane;
            let bi = by * bw + (xl / 8);
            let sigma_val = epf_sigma.get(bi).copied().unwrap_or(0.0);
            if sigma_val < 0.3_f32 {
                if let Some(sm) = skip_mask.get_mut(lane) {
                    *sm = true;
                }
            } else {
                all_skip = false;
                let border = is_y_border || xl & 7 == 0 || xl & 7 == 7;
                let sm = if border {
                    step_multiplier * border_sad_mul
                } else {
                    step_multiplier
                };
                if let Some(nis) = neg_inv_sigma.get_mut(lane) {
                    *nis = neg_inv_sigma_scale / sigma_val * sm;
                }
            }
        }
        if !all_skip {
            for &(kx, ky) in kernel_offsets {
                let mut dist = [0.0_f32; 8];
                for (&plane, &scale) in src.iter().zip(channel_scale.iter()) {
                    let mut sad = [0.0_f32; 8];
                    for &(ix, iy) in dist_offsets {
                        let kny = (y as isize + ky + iy) as usize;
                        let bny = (y as isize + iy) as usize;
                        let off_k = kny * pw + (x as isize + kx + ix) as usize;
                        let off_b = bny * pw + (x as isize + ix) as usize;
                        if let (Some(k8), Some(b8)) =
                            (plane.get(off_k..off_k + 8), plane.get(off_b..off_b + 8))
                        {
                            for (s_slot, (&c0, &c1)) in sad.iter_mut().zip(k8.iter().zip(b8.iter()))
                            {
                                *s_slot += (c0 - c1).abs();
                            }
                        }
                    }
                    for (d_slot, &s_val) in dist.iter_mut().zip(sad.iter()) {
                        *d_slot += scale * s_val;
                    }
                }
                let ny = (y as isize + ky) as usize;
                let off_n = ny * pw + (x as isize + kx) as usize;
                let mut wt_arr = [0.0_f32; 8];
                for (((wt_slot, sw), (&d, &nis)), &skip) in wt_arr
                    .iter_mut()
                    .zip(sum_w.iter_mut())
                    .zip(dist.iter().zip(neg_inv_sigma.iter()))
                    .zip(skip_mask.iter())
                {
                    let wt = if skip {
                        0.0_f32
                    } else {
                        (1.0_f32 + d * nis).max(0.0_f32)
                    };
                    *wt_slot = wt;
                    *sw += wt;
                }
                for (acc_p, &src_p) in acc.iter_mut().zip(src.iter()) {
                    if let Some(n8) = src_p.get(off_n..off_n + 8) {
                        for (a, (&wt, &n)) in acc_p.iter_mut().zip(wt_arr.iter().zip(n8.iter())) {
                            *a += wt * n;
                        }
                    }
                }
            }
        }
        let mut inv_w = [1.0_f32; 8];
        for (iw, (&skip, &sw)) in inv_w.iter_mut().zip(skip_mask.iter().zip(sum_w.iter())) {
            *iw = if skip { 1.0_f32 } else { 1.0_f32 / sw };
        }
        let dst_start = dst_row_offset + x;
        for (dst_p, acc_p) in dst.iter_mut().zip(acc.iter()) {
            if let Some(d8) = dst_p.get_mut(dst_start..dst_start + 8) {
                for (d, (&a, &iw)) in d8.iter_mut().zip(acc_p.iter().zip(inv_w.iter())) {
                    *d = a * iw;
                }
            }
        }
        x += 8;
    }
    // Tail pixels (< 8).
    while x < x_end {
        let bi = by * bw + (x / 8);
        let sigma_val = epf_sigma.get(bi).copied().unwrap_or(0.0);
        let base_idx = y * pw + x;
        let dst_idx = dst_row_offset + x;
        if sigma_val < 0.3_f32 {
            for (dst_p, &src_p) in dst.iter_mut().zip(src.iter()) {
                let v = src_p.get(base_idx).copied().unwrap_or(0.0);
                if let Some(d) = dst_p.get_mut(dst_idx) {
                    *d = v;
                }
            }
            x += 1;
            continue;
        }
        let border = is_y_border || x & 7 == 0 || x & 7 == 7;
        let sm = if border {
            step_multiplier * border_sad_mul
        } else {
            step_multiplier
        };
        let neg_inv_sigma = neg_inv_sigma_scale / sigma_val * sm;
        let mut sum_w = 1.0_f32;
        let mut acc = [
            src[0].get(base_idx).copied().unwrap_or(0.0),
            src[1].get(base_idx).copied().unwrap_or(0.0),
            src[2].get(base_idx).copied().unwrap_or(0.0),
        ];
        for &(kx, ky) in kernel_offsets {
            let mut dist = 0.0_f32;
            for (&plane, &scale) in src.iter().zip(channel_scale.iter()) {
                let mut sad = 0.0_f32;
                for &(ix, iy) in dist_offsets {
                    let kny = (y as isize + ky + iy) as usize;
                    let knx = (x as isize + kx + ix) as usize;
                    let bny = (y as isize + iy) as usize;
                    let bnx = (x as isize + ix) as usize;
                    let c0 = plane.get(kny * pw + knx).copied().unwrap_or(0.0);
                    let c1 = plane.get(bny * pw + bnx).copied().unwrap_or(0.0);
                    sad += (c0 - c1).abs();
                }
                dist += scale * sad;
            }
            let wt = (1.0_f32 + dist * neg_inv_sigma).max(0.0_f32);
            sum_w += wt;
            let ny = (y as isize + ky) as usize;
            let nx = (x as isize + kx) as usize;
            let nidx = ny * pw + nx;
            for (acc_p, &src_p) in acc.iter_mut().zip(src.iter()) {
                *acc_p += wt * src_p.get(nidx).copied().unwrap_or(0.0);
            }
        }
        let inv_w = 1.0_f32 / sum_w;
        for (dst_p, &acc_p) in dst.iter_mut().zip(acc.iter()) {
            if let Some(d) = dst_p.get_mut(dst_idx) {
                *d = acc_p * inv_w;
            }
        }
        x += 1;
    }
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

/// `1.0 / (2.0 * cos((2*k + 1) * pi / 32.0))` for `k = 0..8`.
const SEC_HALF_16: [f32; 8] = [
    0.502_419_3,
    0.522_498_6,
    0.566_944_06,
    0.646_821_8,
    0.788_154_6,
    1.060_677_6,
    1.722_447_2,
    5.101_148_6,
];

/// `1.0 / (2.0 * cos((2*k + 1) * pi / 64.0))` for `k = 0..16`.
const SEC_HALF_32: [f32; 16] = [
    0.500_603,
    0.505_470_93,
    0.515_447_3,
    0.531_042_6,
    0.553_103_9,
    0.582_935,
    0.622_504_1,
    0.674_808_3,
    0.744_536_3,
    0.839_349_6,
    0.972_568_2,
    1.169_439_9,
    1.484_164_6,
    2.057_781,
    3.407_608_5,
    10.190_008,
];

/// 1D 16-point inverse DCT butterfly matching ISO/IEC 18181-1 Annex G (`#![no_std]`, safe).
#[inline]
#[must_use]
pub(crate) fn idct16_row8(io: [f32; 16]) -> [f32; 16] {
    let [
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
    ] = io;
    let [e0, e1, e2, e3, e4, e5, e6, e7] = idct8_row8([x0, x2, x4, x6, x8, x10, x12, x14]);
    let [o0, o1, o2, o3, o4, o5, o6, o7] = idct8_row8([
        x1 * core::f32::consts::SQRT_2,
        x3 + x1,
        x5 + x3,
        x7 + x5,
        x9 + x7,
        x11 + x9,
        x13 + x11,
        x15 + x13,
    ]);
    let [s0, s1, s2, s3, s4, s5, s6, s7] = SEC_HALF_16;
    let r0 = o0 * s0;
    let r1 = o1 * s1;
    let r2 = o2 * s2;
    let r3 = o3 * s3;
    let r4 = o4 * s4;
    let r5 = o5 * s5;
    let r6 = o6 * s6;
    let r7 = o7 * s7;
    [
        e0 + r0,
        e1 + r1,
        e2 + r2,
        e3 + r3,
        e4 + r4,
        e5 + r5,
        e6 + r6,
        e7 + r7,
        e7 - r7,
        e6 - r6,
        e5 - r5,
        e4 - r4,
        e3 - r3,
        e2 - r2,
        e1 - r1,
        e0 - r0,
    ]
}

/// 1D 32-point inverse DCT butterfly matching ISO/IEC 18181-1 Annex G (`#![no_std]`, safe).
#[inline]
#[must_use]
pub(crate) fn idct32_row8(io: [f32; 32]) -> [f32; 32] {
    let [
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
        x16,
        x17,
        x18,
        x19,
        x20,
        x21,
        x22,
        x23,
        x24,
        x25,
        x26,
        x27,
        x28,
        x29,
        x30,
        x31,
    ] = io;
    let [
        e0,
        e1,
        e2,
        e3,
        e4,
        e5,
        e6,
        e7,
        e8,
        e9,
        e10,
        e11,
        e12,
        e13,
        e14,
        e15,
    ] = idct16_row8([
        x0, x2, x4, x6, x8, x10, x12, x14, x16, x18, x20, x22, x24, x26, x28, x30,
    ]);
    let [
        o0,
        o1,
        o2,
        o3,
        o4,
        o5,
        o6,
        o7,
        o8,
        o9,
        o10,
        o11,
        o12,
        o13,
        o14,
        o15,
    ] = idct16_row8([
        x1 * core::f32::consts::SQRT_2,
        x3 + x1,
        x5 + x3,
        x7 + x5,
        x9 + x7,
        x11 + x9,
        x13 + x11,
        x15 + x13,
        x17 + x15,
        x19 + x17,
        x21 + x19,
        x23 + x21,
        x25 + x23,
        x27 + x25,
        x29 + x27,
        x31 + x29,
    ]);
    let [
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        s12,
        s13,
        s14,
        s15,
    ] = SEC_HALF_32;
    let r0 = o0 * s0;
    let r1 = o1 * s1;
    let r2 = o2 * s2;
    let r3 = o3 * s3;
    let r4 = o4 * s4;
    let r5 = o5 * s5;
    let r6 = o6 * s6;
    let r7 = o7 * s7;
    let r8 = o8 * s8;
    let r9 = o9 * s9;
    let r10 = o10 * s10;
    let r11 = o11 * s11;
    let r12 = o12 * s12;
    let r13 = o13 * s13;
    let r14 = o14 * s14;
    let r15 = o15 * s15;
    [
        e0 + r0,
        e1 + r1,
        e2 + r2,
        e3 + r3,
        e4 + r4,
        e5 + r5,
        e6 + r6,
        e7 + r7,
        e8 + r8,
        e9 + r9,
        e10 + r10,
        e11 + r11,
        e12 + r12,
        e13 + r13,
        e14 + r14,
        e15 + r15,
        e15 - r15,
        e14 - r14,
        e13 - r13,
        e12 - r12,
        e11 - r11,
        e10 - r10,
        e9 - r9,
        e8 - r8,
        e7 - r7,
        e6 - r6,
        e5 - r5,
        e4 - r4,
        e3 - r3,
        e2 - r2,
        e1 - r1,
        e0 - r0,
    ]
}

/// Fast `log2(x)` for positive finite `x` matching `jxl_log2_f32`.
#[inline]
const fn log2_f32(x: f32) -> f32 {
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
const fn exp2_f32(x: f32) -> f32 {
    let xc = if x < -126.0 {
        -126.0
    } else if x > 126.0 {
        126.0
    } else {
        x
    };
    let xi = if xc >= 0.0 {
        xc as i32
    } else {
        xc as i32 - if xc != (xc as i32) as f32 { 1 } else { 0 }
    };
    let xf = xc - xi as f32;
    let u = xf * core::f32::consts::LN_2;
    let p =
        1.0 + u * (1.0 + u * (0.5 + u * (0.166_666_67 + u * (0.041_666_668 + u * 0.008_333_334))));
    let pow2i = f32::from_bits(((xi + 127) as u32) << 23);
    pow2i * p
}

/// Compile-time 4096-entry linear `[0, 1]` to sRGB `u8` OETF lookup table.
const LINEAR_TO_SRGB_LUT: [u8; 4096] = build_linear_to_srgb_lut();

/// Builds the 4096-entry linear-to-sRGB OETF table at compile time (`#![no_std]`).
const fn build_linear_to_srgb_lut() -> [u8; 4096] {
    let mut lut = [0u8; 4096];
    let mut i = 0usize;
    while i < 4096 {
        let vc = i as f32 / 4095.0;
        let srgb = if vc <= 0.003_130_8 {
            12.92 * vc
        } else {
            1.055 * exp2_f32(log2_f32(vc) * (1.0 / 2.4)) - 0.055
        };
        let clamped = if srgb < 0.0 {
            0.0
        } else if srgb > 1.0 {
            1.0
        } else {
            srgb
        };
        #[allow(clippy::indexing_slicing)]
        {
            lut[i] = (clamped * 255.0 + 0.5) as u8;
        }
        i += 1;
    }
    lut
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

/// Linear `[0, 1]` to sRGB `u8` via 4096-entry compile-time LUT.
#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let idx = (v.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize;
    LINEAR_TO_SRGB_LUT.get(idx).copied().unwrap_or(255)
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
#[cfg(test)]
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
        let wt_raw = 1.0 + s * n;
        let wt = if wt_raw.is_finite() {
            wt_raw.max(0.0)
        } else {
            0.0
        };
        *wd = wt;
        *sw += wt;
    }
    for (nb_plane, acc_plane) in neighbor.into_iter().zip(acc.iter_mut()) {
        for ((nb, ac), wt) in nb_plane.into_iter().zip(acc_plane.iter_mut()).zip(w) {
            let nb_f = if nb.is_finite() { nb } else { 0.0 };
            *ac += wt * nb_f;
        }
    }
}

/// Converts a row of tightly packed `RGBA8` pixels into planar `XYB` `f32` slices in 8-pixel batches.
#[cfg(feature = "alloc")]
pub(crate) fn srgb_rgba8_to_xyb_row(
    rgba: &[u8],
    out_x: &mut [f32],
    out_y: &mut [f32],
    out_b: &mut [f32],
) {
    let n = (rgba.len() / 4)
        .min(out_x.len())
        .min(out_y.len())
        .min(out_b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let mut batch = [[0u8; 4]; 8];
        for (k, slot) in batch.iter_mut().enumerate() {
            let si = (i + k) * 4;
            *slot = [
                rgba.get(si).copied().unwrap_or(0),
                rgba.get(si + 1).copied().unwrap_or(0),
                rgba.get(si + 2).copied().unwrap_or(0),
                rgba.get(si + 3).copied().unwrap_or(255),
            ];
        }
        let (x8, y8, b8) = srgb_rgba8_to_xyb_x8(batch);
        if let (Some(dx), Some(dy), Some(db)) = (
            out_x.get_mut(i..i + 8),
            out_y.get_mut(i..i + 8),
            out_b.get_mut(i..i + 8),
        ) {
            dx.copy_from_slice(&x8);
            dy.copy_from_slice(&y8);
            db.copy_from_slice(&b8);
        }
        i += 8;
    }
    if i < n {
        let mut batch = [[0u8; 4]; 8];
        for (k, slot) in batch.iter_mut().take(n - i).enumerate() {
            let si = (i + k) * 4;
            *slot = [
                rgba.get(si).copied().unwrap_or(0),
                rgba.get(si + 1).copied().unwrap_or(0),
                rgba.get(si + 2).copied().unwrap_or(0),
                rgba.get(si + 3).copied().unwrap_or(255),
            ];
        }
        let (x8, y8, b8) = srgb_rgba8_to_xyb_x8(batch);
        let rem = n - i;
        if let (Some(dx), Some(dy), Some(db), Some(sx), Some(sy), Some(sb)) = (
            out_x.get_mut(i..n),
            out_y.get_mut(i..n),
            out_b.get_mut(i..n),
            x8.get(..rem),
            y8.get(..rem),
            b8.get(..rem),
        ) {
            dx.copy_from_slice(sx);
            dy.copy_from_slice(sy);
            db.copy_from_slice(sb);
        }
    }
}

/// Converts a row of planar `XYB` `f32` slices into tightly packed `RGBA8` pixels in 8-pixel batches.
#[cfg(feature = "alloc")]
pub(crate) fn xyb_to_srgb_rgba8_row(px: &[f32], py: &[f32], pb: &[f32], out_rgba: &mut [u8]) {
    let n = px.len().min(py.len()).min(pb.len()).min(out_rgba.len() / 4);
    let Some(px) = px.get(..n) else { return };
    let Some(py) = py.get(..n) else { return };
    let Some(pb) = pb.get(..n) else { return };
    let Some(out_rgba) = out_rgba.get_mut(..n * 4) else {
        return;
    };

    let (x_chunks, x_rem) = px.as_chunks::<8>();
    let (y_chunks, y_rem) = py.as_chunks::<8>();
    let (b_chunks, b_rem) = pb.as_chunks::<8>();
    let (out_chunks, out_rem) = out_rgba.as_chunks_mut::<32>();

    for (((&x8, &y8), &b8), dst32) in x_chunks
        .iter()
        .zip(y_chunks.iter())
        .zip(b_chunks.iter())
        .zip(out_chunks.iter_mut())
    {
        let rgba8 = xyb_to_srgb_rgba8_x8(x8, y8, b8);
        for (dst4, &px4) in dst32.as_chunks_mut::<4>().0.iter_mut().zip(rgba8.iter()) {
            *dst4 = px4;
        }
    }

    for (((&xv, &yv), &bv), dst4) in x_rem
        .iter()
        .zip(y_rem.iter())
        .zip(b_rem.iter())
        .zip(out_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        *dst4 = xyb_to_srgb_rgba8_one(xv, yv, bv);
    }
}

/// Computes `base^exp` for non-negative finite `base` using `#![no_std]` `log2_f32`/`exp2_f32`.
#[inline]
const fn pow_f32_const(base: f32, exp: f32) -> f32 {
    if base <= 0.0 {
        0.0
    } else if exp == 0.0 {
        1.0
    } else {
        exp2_f32(log2_f32(base) * exp)
    }
}

/// SMPTE ST 2084 (Rec. 2100 PQ) EOTF: electrical `[0, 1]` -> linear light `[0, 1]` (`1.0` = 10,000 nits).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn pq_eotf(v: f32) -> f32 {
    const M1_INV: f32 = 16_384.0 / 2610.0;
    const M2_INV: f32 = 32.0 / 2523.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 128.0;
    const C3: f32 = 2392.0 / 128.0;
    let vc = if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    };
    let vp = pow_f32_const(vc, M2_INV);
    let num = if vp > C1 { vp - C1 } else { 0.0 };
    let den = C2 - C3 * vp;
    if den <= 0.0 {
        0.0
    } else {
        pow_f32_const(num / den, M1_INV)
    }
}

/// SMPTE ST 2084 (Rec. 2100 PQ) inverse EOTF / OETF: linear light `[0, 1]` (`1.0` = 10,000 nits) -> electrical `[0, 1]`.
#[inline]
#[must_use]
pub(crate) const fn pq_oetf(l: f32) -> f32 {
    const M1: f32 = 2610.0 / 16_384.0;
    const M2: f32 = 2523.0 / 32.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 128.0;
    const C3: f32 = 2392.0 / 128.0;
    let lc = if l < 0.0 {
        0.0
    } else if l > 1.0 {
        1.0
    } else {
        l
    };
    let lm = pow_f32_const(lc, M1);
    let v = pow_f32_const((C1 + C2 * lm) / (1.0 + C3 * lm), M2);
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// Rec. 2100 HLG (ARIB STD-B67) inverse OETF: electrical `[0, 1]` -> scene-referred linear `[0, 1]`.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn hlg_eotf(v: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    let vc = if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    };
    if vc <= 0.5 {
        (vc * vc) * (1.0 / 3.0)
    } else {
        (exp2_f32(((vc - C) / A) * core::f32::consts::LOG2_E) + B) * (1.0 / 12.0)
    }
}

/// Rec. 2100 HLG (ARIB STD-B67) OETF: scene-referred linear `[0, 1]` -> electrical `[0, 1]`.
#[inline]
#[must_use]
pub(crate) const fn hlg_oetf(l: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    let lc = if l < 0.0 {
        0.0
    } else if l > 1.0 {
        1.0
    } else {
        l
    };
    let v = if lc <= (1.0 / 12.0) {
        pow_f32_const(3.0 * lc, 0.5)
    } else {
        A * (log2_f32(12.0 * lc - B) * core::f32::consts::LN_2) + C
    };
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// Linear `[0, 1]` to sRGB `f32` OETF using `#![no_std]` `log2_f32`/`exp2_f32`.
#[inline]
#[must_use]
pub(crate) const fn linear_to_srgb_f32(v: f32) -> f32 {
    let vc = if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    };
    let srgb = if vc <= 0.003_130_8 {
        12.92 * vc
    } else {
        1.055 * exp2_f32(log2_f32(vc) * (1.0 / 2.4)) - 0.055
    };
    if srgb < 0.0 {
        0.0
    } else if srgb > 1.0 {
        1.0
    } else {
        srgb
    }
}

/// Applies the target `JxlTransferFunction` OETF to a linear-light sample `v`.
#[inline]
#[must_use]
pub(crate) fn apply_transfer_f32(
    v: f32,
    tf: crate::jxl::icc::JxlTransferFunction,
    intensity_target: f32,
) -> f32 {
    use crate::jxl::icc::JxlTransferFunction;
    match tf {
        JxlTransferFunction::Linear => v,
        JxlTransferFunction::Srgb | JxlTransferFunction::Unknown => linear_to_srgb_f32(v),
        JxlTransferFunction::Pq => pq_oetf(v.max(0.0) * (intensity_target.max(1.0) / 10_000.0)),
        JxlTransferFunction::Hlg => hlg_oetf(v),
        JxlTransferFunction::Gamma(g) => {
            if g > 0.0 && g.is_finite() {
                pow_f32_const(v.max(0.0), g)
            } else {
                linear_to_srgb_f32(v)
            }
        }
        JxlTransferFunction::Bt709 => {
            let vc = v.clamp(0.0, 1.0);
            if vc < 0.018_053_968 {
                4.5 * vc
            } else {
                (1.099_296_8 * pow_f32_const(vc, 0.45) - 0.099_296_8).clamp(0.0, 1.0)
            }
        }
        JxlTransferFunction::Dci => pow_f32_const(v.max(0.0), 1.0 / 2.6),
    }
}

/// Linear sRGB (D65) -> Display P3 (D65) 3x3 conversion matrix.
pub(crate) const LINEAR_SRGB_TO_P3: [[f32; 3]; 3] = [
    [0.822_462_1, 0.177_538, 0.0],
    [0.033_194_2, 0.966_805_8, 0.0],
    [0.017_082_6, 0.072_397_4, 0.910_52],
];

/// Linear sRGB (D65) -> Rec. 2020 / Rec. 2100 (D65) 3x3 conversion matrix.
pub(crate) const LINEAR_SRGB_TO_REC2020: [[f32; 3]; 3] = [
    [0.627_404, 0.329_282, 0.043_313_6],
    [0.069_097_0, 0.919_54, 0.011_361_2],
    [0.016_391_6, 0.088_013_2, 0.895_595],
];

/// Returns the 3x3 matrix mapping Linear sRGB (D65) into `primaries`.
#[inline]
#[must_use]
pub(crate) fn linear_srgb_to_primaries_matrix(
    primaries: crate::jxl::icc::JxlPrimaries,
) -> [[f32; 3]; 3] {
    use crate::jxl::icc::JxlPrimaries;
    match primaries {
        JxlPrimaries::P3 => LINEAR_SRGB_TO_P3,
        JxlPrimaries::Rec2100 => LINEAR_SRGB_TO_REC2020,
        JxlPrimaries::Srgb | JxlPrimaries::Custom { .. } => {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        }
    }
}

/// Converts a single JXL `XYB` triplet directly into `RGBA` `f32` in the target `encoding`.
#[inline]
fn xyb_to_color_rgba_f32_one(
    x: f32,
    y: f32,
    b: f32,
    mat: &[[f32; 3]; 3],
    tf: crate::jxl::icc::JxlTransferFunction,
    intensity_target: f32,
) -> [f32; 4] {
    let g_l = (y + x) - CBRT_OPSIN_BIAS;
    let g_m = (y - x) - CBRT_OPSIN_BIAS;
    let g_s = b - CBRT_OPSIN_BIAS;
    let l = g_l * g_l * g_l + OPSIN_BIAS;
    let m = g_m * g_m * g_m + OPSIN_BIAS;
    let s = g_s * g_s * g_s + OPSIN_BIAS;
    let r_lin = 11.031_567 * l - 9.866_944 * m - 0.164_623 * s;
    let g_lin = -3.254_147_3 * l + 4.418_770_3 * m - 0.164_623 * s;
    let b_lin = -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s;
    let rgb = crate::jxl::icc::mat3_mul_vec(mat, [r_lin, g_lin, b_lin]);
    [
        apply_transfer_f32(rgb[0], tf, intensity_target),
        apply_transfer_f32(rgb[1], tf, intensity_target),
        apply_transfer_f32(rgb[2], tf, intensity_target),
        1.0,
    ]
}

/// Converts a row of planar `XYB` `f32` slices directly into packed `RGBA` `f32` pixels
/// in the target `JxlColourEncoding` without 8-bit intermediate quantization.
pub(crate) fn xyb_to_color_rgba_f32_row(
    rx: &[f32],
    ry: &[f32],
    rb: &[f32],
    encoding: &crate::jxl::icc::JxlColourEncoding,
    dst: &mut [f32],
) {
    let n = rx.len().min(ry.len()).min(rb.len()).min(dst.len() / 4);
    let (Some(rx), Some(ry), Some(rb), Some(dst)) =
        (rx.get(..n), ry.get(..n), rb.get(..n), dst.get_mut(..n * 4))
    else {
        return;
    };
    let mat = linear_srgb_to_primaries_matrix(encoding.primaries);
    let tf = encoding.transfer_function;
    let target = encoding.intensity_target;
    for (((&xv, &yv), &bv), out4) in rx
        .iter()
        .zip(ry.iter())
        .zip(rb.iter())
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        *out4 = xyb_to_color_rgba_f32_one(xv, yv, bv, &mat, tf, target);
    }
}

/// Converts a row of planar `XYB` `f32` slices directly into packed `RGBA16` (`0..=65535`) pixels
/// in the target `JxlColourEncoding` without 8-bit intermediate quantization.
pub(crate) fn xyb_to_color_rgba16_row(
    rx: &[f32],
    ry: &[f32],
    rb: &[f32],
    encoding: &crate::jxl::icc::JxlColourEncoding,
    dst: &mut [u16],
) {
    let n = rx.len().min(ry.len()).min(rb.len()).min(dst.len() / 4);
    let (Some(rx), Some(ry), Some(rb), Some(dst)) =
        (rx.get(..n), ry.get(..n), rb.get(..n), dst.get_mut(..n * 4))
    else {
        return;
    };
    let mat = linear_srgb_to_primaries_matrix(encoding.primaries);
    let tf = encoding.transfer_function;
    let target = encoding.intensity_target;
    for (((&xv, &yv), &bv), out4) in rx
        .iter()
        .zip(ry.iter())
        .zip(rb.iter())
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        let px = xyb_to_color_rgba_f32_one(xv, yv, bv, &mat, tf, target);
        *out4 = [
            (px[0].clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16,
            (px[1].clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16,
            (px[2].clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16,
            65_535,
        ];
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

    #[test]
    fn idct8x8_simd_matches_scalar_reference() {
        let mut src = [0.0_f32; 64];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.37 - 5.0) * if i % 3 == 0 { -0.5 } else { 0.8 };
        }
        let mut simd_out = src;
        idct8x8_simd(&mut simd_out);

        let mut rows = [0.0_f32; 64];
        for y in 0..8usize {
            let r_out = idct8_row8([
                src[y * 8],
                src[y * 8 + 1],
                src[y * 8 + 2],
                src[y * 8 + 3],
                src[y * 8 + 4],
                src[y * 8 + 5],
                src[y * 8 + 6],
                src[y * 8 + 7],
            ]);
            rows[y * 8..y * 8 + 8].copy_from_slice(&r_out);
        }
        let mut ref_out = [0.0_f32; 64];
        for x in 0..8usize {
            let c_out = idct8_row8([
                rows[x],
                rows[8 + x],
                rows[16 + x],
                rows[24 + x],
                rows[32 + x],
                rows[40 + x],
                rows[48 + x],
                rows[56 + x],
            ]);
            for y in 0..8usize {
                ref_out[y * 8 + x] = c_out[y];
            }
        }
        for i in 0..64usize {
            assert!(
                (simd_out[i] - ref_out[i]).abs() < 1.0e-4,
                "idct8x8_simd mismatch at {i}: simd={} ref={}",
                simd_out[i],
                ref_out[i]
            );
        }
    }

    #[test]
    fn epf_step_row_matches_scalar_reference() {
        let w = 24usize;
        let h = 16usize;
        let bw = w / 8;
        let mut p0 = [0.0_f32; 24 * 16];
        let mut p1 = [0.0_f32; 24 * 16];
        let mut p2 = [0.0_f32; 24 * 16];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                p0[idx] = ((x * 3 + y * 5) % 17) as f32 * 0.05;
                p1[idx] = ((x * 7 + y * 2) % 13) as f32 * 0.07;
                p2[idx] = ((x ^ y) % 11) as f32 * 0.09;
            }
        }
        let sigma = [1.2_f32; 3 * 2];
        let kernel = [(0, -1), (0, 1), (-1, 0), (1, 0)];
        let dist = [(0, -1), (0, 0), (0, 1), (-1, 0), (1, 0)];
        let cscale = [40.0_f32, 5.0_f32, 3.5_f32];
        let neg_scale = 6.6 * (core::f32::consts::FRAC_1_SQRT_2 - 1.0);
        let mut d0 = [0.0_f32; 24 * 16];
        let mut d1 = [0.0_f32; 24 * 16];
        let mut d2 = [0.0_f32; 24 * 16];
        epf_step_row(
            &[&p0, &p1, &p2],
            w,
            5,
            3,
            w - 3,
            bw,
            &sigma,
            cscale,
            &kernel,
            &dist,
            neg_scale,
            1.0,
            0.84,
            &mut [&mut d0, &mut d1, &mut d2],
        );
        let src = [&p0[..], &p1[..], &p2[..]];
        let dst = [&d0[..], &d1[..], &d2[..]];
        for x in 3..(w - 3) {
            let border = ((5 + 1) & 0b110 == 0) || x & 7 == 0 || x & 7 == 7;
            let sm = if border { 0.84 } else { 1.0 };
            let neg_inv_sigma = neg_scale / 1.2 * sm;
            let mut sum_w = 1.0_f32;
            let mut acc = [src[0][5 * w + x], src[1][5 * w + x], src[2][5 * w + x]];
            for &(kx, ky) in &kernel {
                let mut d = 0.0_f32;
                for (p, &scale) in cscale.iter().enumerate() {
                    let mut sad = 0.0_f32;
                    for &(ix, iy) in &dist {
                        let c0 = src[p]
                            [((5 + ky + iy) as usize) * w + ((x as isize + kx + ix) as usize)];
                        let c1 = src[p][((5 + iy) as usize) * w + ((x as isize + ix) as usize)];
                        sad += (c0 - c1).abs();
                    }
                    d += scale * sad;
                }
                let wt = (1.0_f32 + d * neg_inv_sigma).max(0.0_f32);
                sum_w += wt;
                let nidx = ((5 + ky) as usize) * w + ((x as isize + kx) as usize);
                for p in 0..3 {
                    acc[p] += wt * src[p][nidx];
                }
            }
            for p in 0..3 {
                let expected = acc[p] / sum_w;
                assert!(
                    (dst[p][5 * w + x] - expected).abs() < 1.0e-5,
                    "epf_step_row mismatch at x={x} p={p}"
                );
            }
        }
    }
}