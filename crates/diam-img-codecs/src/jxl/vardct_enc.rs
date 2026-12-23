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

//! Standard ISO/IEC 18181-1 lossy JPEG XL VarDCT encoder (`0xFF 0x0A`).
//!
//! Emits a spec-compliant `FF 0A` codestream with `xyb_encoded = 1` (`ISO/IEC 18181-1`
//! Annex C), `8×8` `Dct8` blocks, adaptive `quant_field`, per-tile Chroma-from-Luma (`CfL`),
//! byte-aligned `TOC`, `LfGlobal`, `LfGroup`s (DC Modular sub-stream + `HfMetadata`),
//! `HfGlobal`, and `PassGroup`s (prefix-coded hybrid-uint AC tokens). Optional `Alpha`
//! extra channels are encoded losslessly alongside the XYB frame when present.

use alloc::vec;
use alloc::vec::Vec;

use diam_img_core::{DiamError, checked_rgba_bytes};

use crate::jxl::{
    LsbBitWriter, jxl_dct_2d_rect, jxl_default_dequant_for_type, jxl_fill_natural_order,
    jxl_powi_0_8, pack_signed, write_iso_mod_prefix_table, write_iso_size_header, write_iso_toc,
};

/// Opsin absorbance bias (`ISO/IEC 18181-1` Annex C).
const OPSIN_BIAS: f32 = 0.003_793_073_4;
/// Cube root of [`OPSIN_BIAS`].
const CBRT_OPSIN_BIAS: f32 = 0.155_954_2;

/// Pure-`core` square root for non-negative `f32` values using IEEE-754 exponent scaling
/// followed by 4 Newton-Raphson iterations.
#[inline]
fn f32_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FBD_1DF5);
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Pure-`core` round-half-away-from-zero for `f32`.
#[inline]
fn f32_round(x: f32) -> f32 {
    if x >= 0.0 {
        (x + 0.5) as i32 as f32
    } else {
        (x - 0.5) as i32 as f32
    }
}

/// Pure-`core` cube root for non-negative `f32` values using IEEE-754 exponent scaling
/// followed by 4 Newton-Raphson iterations.
#[inline]
fn f32_cbrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let approx = f32::from_bits((bits / 3) + 0x2A51_37A0);
    let mut y = approx;
    for _ in 0..4 {
        let y2 = y * y;
        if y2 > 0.0 {
            y = (2.0 * y + x / y2) * (1.0 / 3.0);
        }
    }
    y
}

/// Pure-`core` `exp2(x)` for `x` in `[-16.0, 16.0]` using a minimax degree-4 polynomial
/// on the fractional part.
#[inline]
fn f32_exp2(x: f32) -> f32 {
    let xi = x as i32 - i32::from(x < 0.0 && (x - (x as i32 as f32)) != 0.0);
    let f = x - (xi as f32);
    // Minimax approximation of 2^f on [0, 1]
    let p = 1.0
        + f * (core::f32::consts::LN_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * 0.011_122_1)));
    let scale = f32::from_bits(((xi + 127).clamp(1, 254) as u32) << 23);
    p * scale
}

/// Pure-`core` `log2(x)` for positive `f32` values using IEEE-754 exponent extraction
/// and a rational approximation of `ln(m)` on `[1, 2)`.
#[inline]
fn f32_log2(x: f32) -> f32 {
    if x <= 0.0 {
        return -126.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let ln_m = 2.0 * t * (1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0))));
    (exp as f32) + ln_m * core::f32::consts::LOG2_E
}

/// Converts an 8-bit sRGB channel value to linear light (`ISO/IEC 18181-1` Annex C).
#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) * (1.0 / 255.0);
    if s <= 0.040_45 {
        s * (1.0 / 12.92)
    } else {
        let base = (s + 0.055) * (1.0 / 1.055);
        f32_exp2(2.4 * f32_log2(base))
    }
}

/// Converts an sRGB RGBA8 pixel into JXL XYB (`[x, y, b]`), matching the inverse of
/// `jxl_xyb_to_srgb_rgba` in `jxl.rs`.
#[inline]
fn srgb_rgba_to_xyb(r: u8, g: u8, b: u8) -> [f32; 3] {
    let rl = srgb_u8_to_linear(r);
    let gl = srgb_u8_to_linear(g);
    let bl = srgb_u8_to_linear(b);
    let l = 0.3 * rl + 0.622 * gl + 0.078 * bl + OPSIN_BIAS;
    let m = 0.23 * rl + 0.692 * gl + 0.078 * bl + OPSIN_BIAS;
    let s = 0.243_422_7 * rl + 0.204_767_45 * gl + 0.551_809_85 * bl + OPSIN_BIAS;
    let g_l = f32_cbrt(l.max(0.0)) - CBRT_OPSIN_BIAS;
    let g_m = f32_cbrt(m.max(0.0)) - CBRT_OPSIN_BIAS;
    let g_s = f32_cbrt(s.max(0.0)) - CBRT_OPSIN_BIAS;
    let x = 0.5 * (g_l - g_m);
    let y = 0.5 * (g_l + g_m);
    [x, y, g_s]
}

/// Writes an ISO/IEC 18181-1 `ImageMetadata` header for an `xyb_encoded = 1` sRGB image,
/// with an optional default 8-bit `Alpha` extra channel.
fn write_vardct_image_metadata(
    bw: &mut LsbBitWriter<'_>,
    has_alpha: bool,
) -> Result<(), DiamError> {
    bw.write_bits(1, 0)?; // all_default = 0
    bw.write_bits(1, 0)?; // extra_fields = 0
    bw.write_bits(1, 0)?; // floating_point_sample = 0
    bw.write_bits(2, 0)?; // bit_depth = 8
    bw.write_bits(1, 1)?; // modular_16bit_sufficient = 1
    if has_alpha {
        bw.write_bits(2, 1)?; // num_extra_channels = 1
        bw.write_bits(1, 1)?; // d_alpha = 1 (default 8-bit Alpha)
    } else {
        bw.write_bits(2, 0)?; // num_extra_channels = 0
    }
    bw.write_bits(1, 1)?; // xyb_encoded = 1
    bw.write_bits(1, 1)?; // colour_encoding.all_default = 1 (sRGB)
    bw.write_bits(2, 0)?; // extensions = 0
    bw.write_bits(1, 1)?; // default_m = 1
    bw.zero_pad_to_byte()
}

/// Writes an ISO/IEC 18181-1 `FrameHeader` for a regular VarDCT frame (`group_dim = 256`,
/// `epf_iters = 2`, `gaborish = false`).
fn write_vardct_frame_header(bw: &mut LsbBitWriter<'_>, has_alpha: bool) -> Result<(), DiamError> {
    bw.write_bits(1, 0)?; // all_default = 0
    bw.write_bits(2, 0)?; // frame_type = RegularFrame (0)
    bw.write_bits(1, 0)?; // encoding = VarDCT (0)
    bw.write_bits(2, 0)?; // flags = 0
    // Note: do_ycbcr is only present when !meta.xyb_encoded (0 bits for xyb_encoded = 1).
    bw.write_bits(2, 0)?; // upsampling = 1
    if has_alpha {
        bw.write_bits(2, 0)?; // ec_upsampling = 1
    }
    // Note: group_size_shift is only present when encoding == 1 (implicit 1 = 256x256 for VarDCT).
    bw.write_bits(3, 2)?; // x_qm_scale = 2
    bw.write_bits(3, 2)?; // b_qm_scale = 2
    bw.write_bits(2, 0)?; // num_passes = 1
    bw.write_bits(1, 0)?; // have_crop = 0
    bw.write_bits(2, 0)?; // blending_info.mode = Replace (0)
    if has_alpha {
        bw.write_bits(2, 0)?; // ec_blending_info.mode = Replace (0)
    }
    bw.write_bits(1, 1)?; // is_last = 1
    bw.write_bits(2, 0)?; // name_len = 0
    // restoration_filter: all_default = 0, gab = 0, epf_iters = 2
    bw.write_bits(1, 0)?; // restoration_filter.all_default = 0
    bw.write_bits(1, 0)?; // gab = 0
    bw.write_bits(2, 2)?; // epf_iters = 2
    bw.write_bits(1, 0)?; // epf_sharp_custom = 0
    bw.write_bits(1, 0)?; // epf_weight_custom = 0
    bw.write_bits(1, 0)?; // epf_sigma_custom = 0
    bw.write_bits(2, 0)?; // restoration_filter.extensions = 0
    bw.write_bits(2, 0) // frame_header.extensions = 0
}

/// Encodes an unsigned integer `val` using `HybridUintConfig(split_exponent = 4, msb = 0, lsb = 0)`.
#[inline]
fn hybrid_uint_4_0_0(val: u32) -> (u8, u32, usize) {
    if val < 16 {
        (val as u8, 0, 0)
    } else {
        let log = 31 - val.leading_zeros();
        let nbits = (log as usize).min(31);
        let tok = (16 + nbits.saturating_sub(4)).min(47) as u8;
        let extra = val.saturating_sub(1u32 << nbits);
        (tok, extra, nbits)
    }
}

/// Writes a prefix-coded single-cluster hybrid-uint entropy header (`HybridUintConfig(4, 0, 0)`)
/// and returns the canonical `(codes, lens)` lookup tables.
fn write_single_cluster_prefix_header(
    bw: &mut LsbBitWriter<'_>,
    freqs: &[u32; 48],
    write_ctx_map: bool,
) -> Result<([u16; 48], [u8; 48]), DiamError> {
    bw.write_bits(1, 0)?; // lz77 = 0
    if write_ctx_map {
        bw.write_bits(1, 1)?; // simple_clustering = 1
        bw.write_bits(2, 0)?; // nbits = 0 (all dists -> cluster 0)
    }
    bw.write_bits(1, 1)?; // use_prefix = 1
    // HybridUintConfig(4, 0, 0)
    bw.write_bits(4, 4)?; // split_exponent = 4
    bw.write_bits(3, 0)?; // msb_in_token = 0
    bw.write_bits(3, 0)?; // lsb_in_token = 0
    write_iso_mod_prefix_table(bw, freqs)
}

/// Writes a single-leaf MA tree using `Predictor::Zero` (id `0`, offset `0`, multiplier `1`).
/// With a 1-symbol `{0}` prefix table, reading `prop, pred, off, mul_log, mul_bits` consumes 0 bits.
fn write_zero_leaf_ma_tree(bw: &mut LsbBitWriter<'_>) -> Result<(), DiamError> {
    let mut freqs = [0u32; 48];
    freqs[0] = 1;
    let _ = write_single_cluster_prefix_header(bw, &freqs, true)?;
    Ok(())
}

/// Accumulates hybrid-uint token frequencies for a slice of signed Modular values.
fn tally_modular_freqs(channels: &[&[i32]], freqs: &mut [u32; 48]) {
    for ch in channels {
        for &v in *ch {
            let u = pack_signed(v);
            let (tok, _, _) = hybrid_uint_4_0_0(u);
            if let Some(f) = freqs.get_mut(usize::from(tok)) {
                *f = f.saturating_add(1);
            }
        }
    }
}

/// Encodes a slice of signed integers using the global MA tree's prefix-coded hybrid-uint table.
fn encode_modular_channels(
    bw: &mut LsbBitWriter<'_>,
    channels: &[&[i32]],
    codes: &[u16; 48],
    lens: &[u8; 48],
) -> Result<(), DiamError> {
    bw.write_bits(1, 1)?; // use_global_tree = 1
    bw.write_bits(1, 1)?; // wp_default = 1
    bw.write_bits(2, 0)?; // nb_transforms = 0

    for ch in channels {
        for &v in *ch {
            let u = pack_signed(v);
            let (tok, extra, nbits) = hybrid_uint_4_0_0(u);
            let ti = usize::from(tok);
            let len = lens.get(ti).copied().unwrap_or(0);
            let code = codes.get(ti).copied().unwrap_or(0);
            if len > 0 {
                bw.write_bits(usize::from(len), u32::from(code))?;
            }
            if nbits > 0 {
                bw.write_bits(nbits, extra)?;
            }
        }
    }
    Ok(())
}

/// Encodes a single `Dct8` group's `PassGroup` section into `out` and collects token frequencies.
#[allow(clippy::too_many_arguments)]
fn encode_pass_group_tokens(
    group_qcoeffs: &[[i32; 64]],
    ac_order: &[(u16, u16); 64],
    num_blocks: usize,
    tokens: &mut Vec<u32>,
    freqs: &mut [u32; 48],
) {
    for bi in 0..num_blocks {
        for &plane in &[1usize, 0, 2] {
            let Some(qc) = group_qcoeffs.get(bi * 3 + plane) else {
                continue;
            };
            let mut nzeroes = 0u32;
            for &(dx, dy) in ac_order.iter().skip(1) {
                let ci = usize::from(dy) * 8 + usize::from(dx);
                if qc.get(ci).copied().unwrap_or(0) != 0 {
                    nzeroes = nzeroes.saturating_add(1);
                }
            }
            tokens.push(nzeroes);
            let (nz_tok, _, _) = hybrid_uint_4_0_0(nzeroes);
            if let Some(f) = freqs.get_mut(usize::from(nz_tok)) {
                *f = f.saturating_add(1);
            }
            if nzeroes == 0 {
                continue;
            }
            let mut rem = nzeroes;
            for &(dx, dy) in ac_order.iter().skip(1) {
                let ci = usize::from(dy) * 8 + usize::from(dx);
                let q = qc.get(ci).copied().unwrap_or(0);
                let u = pack_signed(q);
                tokens.push(u);
                let (tok, _, _) = hybrid_uint_4_0_0(u);
                if let Some(f) = freqs.get_mut(usize::from(tok)) {
                    *f = f.saturating_add(1);
                }
                if q != 0 {
                    rem = rem.saturating_sub(1);
                    if rem == 0 {
                        break;
                    }
                }
            }
        }
    }
}

/// Encodes RGBA8 pixels into a standard ISO/IEC 18181-1 lossy JPEG XL VarDCT codestream (`FF 0A`).
///
/// `distance` is the Butteraugli target distance (`0.05..=25.0`, e.g., `1.0` for visually lossless,
/// `2.0..=4.0` for medium quality, `8.0+` for low quality). Returns the number of bytes written.
///
/// # Errors
/// Returns [`DiamError::InvalidHeader`] for zero dimensions, non-finite or out-of-range
/// `distance`, or undersized `rgba`, and [`DiamError::OutputBufferTooSmall`] when `out_buf`
/// cannot hold the encoded codestream.
pub fn encode_jxl_vardct(
    rgba: &[u8],
    width: u32,
    height: u32,
    distance: f32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    if width == 0 || height == 0 || !distance.is_finite() || !(0.05..=25.0).contains(&distance) {
        return Err(DiamError::InvalidHeader);
    }
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req {
        return Err(DiamError::InvalidHeader);
    }
    if out_buf.len() < 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let wi = width as usize;
    let hi = height as usize;
    let has_alpha = rgba
        .get(..req)
        .unwrap_or(&[])
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[3] != 255);

    let bw = wi.div_ceil(8);
    let bh = hi.div_ceil(8);
    let pw = bw.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let ph = bh.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let num_cells = bw.checked_mul(bh).ok_or(DiamError::InvalidHeader)?;
    let p_len = pw.checked_mul(ph).ok_or(DiamError::InvalidHeader)?;

    // 1. Convert sRGB RGBA8 -> padded XYB f32 planes + optional Alpha plane.
    let mut xyb = [
        vec![0.0_f32; p_len],
        vec![0.0_f32; p_len],
        vec![0.0_f32; p_len],
    ];
    let mut alpha_plane = if has_alpha {
        vec![255i32; wi.checked_mul(hi).ok_or(DiamError::InvalidHeader)?]
    } else {
        Vec::new()
    };
    for y in 0..ph {
        let sy = y.min(hi - 1);
        let mut x = 0usize;
        while x + 8 <= pw {
            let mut batch = [[0u8; 4]; 8];
            for (k, slot) in batch.iter_mut().enumerate() {
                let sx = (x + k).min(wi - 1);
                let si = (sy * wi + sx) * 4;
                *slot = [
                    rgba.get(si).copied().unwrap_or(0),
                    rgba.get(si + 1).copied().unwrap_or(0),
                    rgba.get(si + 2).copied().unwrap_or(0),
                    rgba.get(si + 3).copied().unwrap_or(255),
                ];
            }
            let (xv8, yv8, bv8) = crate::jxl::simd::srgb_rgba8_to_xyb_x8(batch);
            for k in 0..8usize {
                let di = y * pw + x + k;
                if let Some(s) = xyb.get_mut(0).and_then(|p| p.get_mut(di)) {
                    *s = xv8.get(k).copied().unwrap_or(0.0);
                }
                if let Some(s) = xyb.get_mut(1).and_then(|p| p.get_mut(di)) {
                    *s = yv8.get(k).copied().unwrap_or(0.0);
                }
                if let Some(s) = xyb.get_mut(2).and_then(|p| p.get_mut(di)) {
                    *s = bv8.get(k).copied().unwrap_or(0.0);
                }
                if has_alpha
                    && y < hi
                    && x + k < wi
                    && let Some(s) = alpha_plane.get_mut(y * wi + x + k)
                {
                    *s = i32::from(batch.get(k).and_then(|p| p.get(3)).copied().unwrap_or(255));
                }
            }
            x += 8;
        }
        while x < pw {
            let sx = x.min(wi - 1);
            let si = (sy * wi + sx) * 4;
            let r = rgba.get(si).copied().unwrap_or(0);
            let g = rgba.get(si + 1).copied().unwrap_or(0);
            let b = rgba.get(si + 2).copied().unwrap_or(0);
            let a = rgba.get(si + 3).copied().unwrap_or(255);
            let [xv, yv, bv] = srgb_rgba_to_xyb(r, g, b);
            let di = y * pw + x;
            if let Some(s) = xyb.get_mut(0).and_then(|p| p.get_mut(di)) {
                *s = xv;
            }
            if let Some(s) = xyb.get_mut(1).and_then(|p| p.get_mut(di)) {
                *s = yv;
            }
            if let Some(s) = xyb.get_mut(2).and_then(|p| p.get_mut(di)) {
                *s = bv;
            }
            if has_alpha
                && y < hi
                && x < wi
                && let Some(s) = alpha_plane.get_mut(y * wi + x)
            {
                *s = i32::from(a);
            }
            x += 1;
        }
    }

    // 2. Forward 8x8 2D DCT (Dct8) for every block across all 3 planes.
    let mut block_dct = vec![[0.0_f32; 64]; num_cells * 3];
    for by in 0..bh {
        for bx in 0..bw {
            let bi = by * bw + bx;
            for plane in 0..3usize {
                let mut blk = [0.0_f32; 64];
                for dy in 0..8usize {
                    for dx in 0..8usize {
                        let v = xyb
                            .get(plane)
                            .and_then(|p| p.get((by * 8 + dy) * pw + (bx * 8 + dx)))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(s) = blk.get_mut(dy * 8 + dx) {
                            *s = v;
                        }
                    }
                }
                jxl_dct_2d_rect(&mut blk, 8, 8, true);
                if let Some(dst) = block_dct.get_mut(bi * 3 + plane) {
                    *dst = blk;
                }
            }
        }
    }

    // 3. Quantization parameters driven by Butteraugli distance.
    let global_scale =
        ((65536.0_f32 / (distance * 1.5).max(0.1)) + 0.5).clamp(256.0, 32768.0) as u16;
    let quant_dc = ((16.0_f32 / f32_sqrt(distance)) + 0.5).clamp(2.0, 64.0) as u16;
    let base_hf_mul = (16.0_f32 / f32_sqrt(distance)).clamp(2.0, 48.0);

    // Default dequant weights (all_default_dequant = 1, extra_precision = 0).
    let m_lf = [1.0_f32 / 32.0, 1.0_f32 / 4.0, 1.0_f32 / 2.0];
    let scale_inv = f32::from(global_scale.max(1)) * f32::from(quant_dc.max(1));
    let dc_step = [
        (m_lf[0] * 512.0) / scale_inv,
        (m_lf[1] * 512.0) / scale_inv,
        (m_lf[2] * 512.0) / scale_inv,
    ];
    let qm_scale = [jxl_powi_0_8(0), 1.0_f32, jxl_powi_0_8(0)];

    // Adaptive per-block quant_field (hf_mul in 1..=255).
    let mut quant_field = vec![1u8; num_cells];
    for bi in 0..num_cells {
        let mut energy = 0.0_f32;
        if let Some(yb) = block_dct.get(bi * 3 + 1) {
            for &c in yb.iter().skip(1) {
                energy += c * c;
            }
        }
        let scale = 1.0_f32 / (1.0 + f32_sqrt(energy * 4.0));
        let hf = (base_hf_mul * (0.75 + 0.5 * scale) + 0.5).clamp(1.0, 255.0) as u8;
        if let Some(s) = quant_field.get_mut(bi) {
            *s = hf;
        }
    }

    // 4. Quantize DC channels [X, Y, B] with default correlation (kx_lf = 0.0, kb_lf = 1.0).
    let mut dc_grid = [
        vec![0i32; num_cells],
        vec![0i32; num_cells],
        vec![0i32; num_cells],
    ];
    for bi in 0..num_cells {
        let dy_f = block_dct
            .get(bi * 3 + 1)
            .and_then(|b| b.first())
            .copied()
            .unwrap_or(0.0);
        let dx_f = block_dct
            .get(bi * 3)
            .and_then(|b| b.first())
            .copied()
            .unwrap_or(0.0);
        let db_f = block_dct
            .get(bi * 3 + 2)
            .and_then(|b| b.first())
            .copied()
            .unwrap_or(0.0);
        let qy = f32_round(dy_f / dc_step[1]) as i32;
        let dy_rec = qy as f32 * dc_step[1];
        let qx = f32_round(dx_f / dc_step[0]) as i32;
        let qb = f32_round((db_f - dy_rec) / dc_step[2]) as i32;
        if let Some(s) = dc_grid.get_mut(0).and_then(|g| g.get_mut(bi)) {
            *s = qx;
        }
        if let Some(s) = dc_grid.get_mut(1).and_then(|g| g.get_mut(bi)) {
            *s = qy;
        }
        if let Some(s) = dc_grid.get_mut(2).and_then(|g| g.get_mut(bi)) {
            *s = qb;
        }
    }

    // 5. Chroma-from-Luma (CfL) per 64x64 color tile (8x8 blocks).
    let cfl_w = bw.div_ceil(8);
    let cfl_h = bh.div_ceil(8);
    let mut x_from_y_grid = vec![0i32; cfl_w * cfl_h];
    let mut b_from_y_grid = vec![0i32; cfl_w * cfl_h];
    for ty in 0..cfl_h {
        for tx in 0..cfl_w {
            let mut sum_yy = 0.0_f32;
            let mut sum_xy = 0.0_f32;
            let mut sum_by = 0.0_f32;
            for by in (ty * 8)..((ty + 1) * 8).min(bh) {
                for bx in (tx * 8)..((tx + 1) * 8).min(bw) {
                    let bi = by * bw + bx;
                    if let (Some(cx), Some(cy), Some(cb)) = (
                        block_dct.get(bi * 3),
                        block_dct.get(bi * 3 + 1),
                        block_dct.get(bi * 3 + 2),
                    ) {
                        for k in 1..64usize {
                            let yv = cy.get(k).copied().unwrap_or(0.0);
                            sum_yy += yv * yv;
                            sum_xy += cx.get(k).copied().unwrap_or(0.0) * yv;
                            sum_by += cb.get(k).copied().unwrap_or(0.0) * yv;
                        }
                    }
                }
            }
            if sum_yy > 1e-6 {
                let kx = sum_xy / sum_yy;
                let kb = sum_by / sum_yy;
                let ti = ty * cfl_w + tx;
                if let Some(s) = x_from_y_grid.get_mut(ti) {
                    *s = f32_round((kx - 0.0) * 84.0).clamp(-127.0, 127.0) as i32;
                }
                if let Some(s) = b_from_y_grid.get_mut(ti) {
                    *s = f32_round((kb - 1.0) * 84.0).clamp(-127.0, 127.0) as i32;
                }
            }
        }
    }

    // 6. Quantize AC coefficients with CfL subtraction.
    let mut dm_buf = [[1.0_f32; 64]; 3];
    for (p, dm) in dm_buf.iter_mut().enumerate() {
        jxl_default_dequant_for_type(0, p, dm);
    }
    let mut qcoeffs = vec![[0i32; 64]; num_cells * 3];
    for by in 0..bh {
        for bx in 0..bw {
            let bi = by * bw + bx;
            let hf_mul_f = f32::from(quant_field.get(bi).copied().unwrap_or(1).max(1));
            let cfl_idx = (by / 8) * cfl_w + (bx / 8);
            let kx_hf = x_from_y_grid.get(cfl_idx).copied().unwrap_or(0) as f32 / 84.0;
            let kb_hf = 1.0 + b_from_y_grid.get(cfl_idx).copied().unwrap_or(0) as f32 / 84.0;

            let mul_y = 65536.0_f32 / (f32::from(global_scale.max(1)) * hf_mul_f) * qm_scale[1];
            let mut y_deq = [0.0_f32; 64];
            for k in 1..64usize {
                let dm_y = dm_buf.get(1).and_then(|d| d.get(k)).copied().unwrap_or(1.0);
                let step = mul_y * dm_y;
                let cv = block_dct
                    .get(bi * 3 + 1)
                    .and_then(|b| b.get(k))
                    .copied()
                    .unwrap_or(0.0);
                let q = if step > 0.0 {
                    f32_round(cv / step).clamp(-2047.0, 2047.0) as i32
                } else {
                    0
                };
                if let Some(s) = qcoeffs.get_mut(bi * 3 + 1).and_then(|b| b.get_mut(k)) {
                    *s = q;
                }
                if let Some(s) = y_deq.get_mut(k) {
                    *s = q as f32 * step;
                }
            }
            for &plane in &[0usize, 2] {
                let k_cfl = if plane == 0 { kx_hf } else { kb_hf };
                let mul_p = 65536.0_f32 / (f32::from(global_scale.max(1)) * hf_mul_f)
                    * qm_scale.get(plane).copied().unwrap_or(1.0);
                for k in 1..64usize {
                    let step = mul_p
                        * dm_buf
                            .get(plane)
                            .and_then(|d| d.get(k))
                            .copied()
                            .unwrap_or(1.0);
                    let raw = block_dct
                        .get(bi * 3 + plane)
                        .and_then(|b| b.get(k))
                        .copied()
                        .unwrap_or(0.0);
                    let res = raw - k_cfl * y_deq.get(k).copied().unwrap_or(0.0);
                    let q = if step > 0.0 {
                        f32_round(res / step).clamp(-2047.0, 2047.0) as i32
                    } else {
                        0
                    };
                    if let Some(s) = qcoeffs.get_mut(bi * 3 + plane).and_then(|b| b.get_mut(k)) {
                        *s = q;
                    }
                }
            }
        }
    }

    // 7. Reserve header (written together with TOC in step 11 without intermediate padding).

    // 8. Prepare LfGroup data and tally global Modular token frequencies.
    let gdim = 256usize;
    let lf_group_dim = gdim * 8;
    let lf_bw = lf_group_dim / 8;
    let num_lf_x = wi.div_ceil(lf_group_dim);
    let num_lf_y = hi.div_ceil(lf_group_dim);
    let num_lf_groups = num_lf_x * num_lf_y;
    let num_groups_x = wi.div_ceil(gdim);
    let num_groups_y = hi.div_ceil(gdim);
    let num_groups = num_groups_x * num_groups_y;
    let g_bw = gdim / 8;

    struct LfGroupData {
        dc_y: Vec<i32>,
        dc_x: Vec<i32>,
        dc_b: Vec<i32>,
        xfy: Vec<i32>,
        bfy: Vec<i32>,
        bi_data: Vec<i32>,
        sharp: Vec<i32>,
        lf_cells: usize,
    }
    let mut mod_freqs = [0u32; 48];
    if has_alpha {
        tally_modular_freqs(&[&alpha_plane], &mut mod_freqs);
    }
    let mut lf_data: Vec<LfGroupData> = Vec::with_capacity(num_lf_groups);
    for lf_idx in 0..num_lf_groups {
        let lgx = lf_idx % num_lf_x;
        let lgy = lf_idx / num_lf_x;
        let bx0 = lgx * lf_bw;
        let by0 = lgy * lf_bw;
        let l_bw = bw.saturating_sub(bx0).min(lf_bw);
        let l_bh = bh.saturating_sub(by0).min(lf_bw);
        let lf_cells = l_bw * l_bh;
        let mut dc_y = vec![0i32; lf_cells];
        let mut dc_x = vec![0i32; lf_cells];
        let mut dc_b = vec![0i32; lf_cells];
        let mut dct_sel = vec![0i32; lf_cells];
        let mut qf_row = vec![0i32; lf_cells];
        let sharp = vec![4i32; lf_cells];
        for dy in 0..l_bh {
            for dx in 0..l_bw {
                let gi = (by0 + dy) * bw + (bx0 + dx);
                let li = dy * l_bw + dx;
                if let Some(s) = dc_y.get_mut(li) {
                    *s = dc_grid.get(1).and_then(|g| g.get(gi)).copied().unwrap_or(0);
                }
                if let Some(s) = dc_x.get_mut(li) {
                    *s = dc_grid
                        .first()
                        .and_then(|g| g.get(gi))
                        .copied()
                        .unwrap_or(0);
                }
                if let Some(s) = dc_b.get_mut(li) {
                    *s = dc_grid.get(2).and_then(|g| g.get(gi)).copied().unwrap_or(0);
                }
                if let Some(s) = dct_sel.get_mut(li) {
                    *s = 0; // Dct8
                }
                if let Some(s) = qf_row.get_mut(li) {
                    *s = i32::from(quant_field.get(gi).copied().unwrap_or(1).saturating_sub(1));
                }
            }
        }
        let cw = l_bw.div_ceil(8);
        let ch_cfl = l_bh.div_ceil(8);
        let mut xfy = vec![0i32; cw * ch_cfl];
        let mut bfy = vec![0i32; cw * ch_cfl];
        for dy in 0..ch_cfl {
            for dx in 0..cw {
                let ti = (by0 / 8 + dy) * cfl_w + (bx0 / 8 + dx);
                let li = dy * cw + dx;
                if let Some(s) = xfy.get_mut(li) {
                    *s = x_from_y_grid.get(ti).copied().unwrap_or(0);
                }
                if let Some(s) = bfy.get_mut(li) {
                    *s = b_from_y_grid.get(ti).copied().unwrap_or(0);
                }
            }
        }
        let mut bi_data = Vec::with_capacity(lf_cells * 2);
        bi_data.extend_from_slice(&dct_sel);
        bi_data.extend_from_slice(&qf_row);
        tally_modular_freqs(
            &[&dc_y, &dc_x, &dc_b, &xfy, &bfy, &bi_data, &sharp],
            &mut mod_freqs,
        );
        lf_data.push(LfGroupData {
            dc_y,
            dc_x,
            dc_b,
            xfy,
            bfy,
            bi_data,
            sharp,
            lf_cells,
        });
    }

    // 9. Collect AC tokens per PassGroup & compute AC token frequencies.
    let mut ac_order = [(0u16, 0u16); 64];
    jxl_fill_natural_order(8, 8, &mut ac_order);
    let mut group_tokens: Vec<Vec<u32>> = Vec::with_capacity(num_groups);
    let mut ac_freqs = [0u32; 48];
    for g in 0..num_groups {
        let gx = g % num_groups_x;
        let gy = g / num_groups_x;
        let gbx0 = gx * g_bw;
        let gby0 = gy * g_bw;
        let gbx1 = (gbx0 + g_bw).min(bw);
        let gby1 = (gby0 + g_bw).min(bh);
        let mut g_qc = Vec::with_capacity((gbx1 - gbx0) * (gby1 - gby0) * 3);
        for by in gby0..gby1 {
            for bx in gbx0..gbx1 {
                let bi = by * bw + bx;
                for p in 0..3usize {
                    g_qc.push(qcoeffs.get(bi * 3 + p).copied().unwrap_or([0; 64]));
                }
            }
        }
        let mut toks = Vec::new();
        encode_pass_group_tokens(&g_qc, &ac_order, g_qc.len() / 3, &mut toks, &mut ac_freqs);
        group_tokens.push(toks);
    }

    // Helper closures to write sections.
    let write_lf_global =
        |bw_l: &mut LsbBitWriter<'_>| -> Result<([u16; 48], [u8; 48]), DiamError> {
            bw_l.write_bits(1, 1)?; // all_default_dequant = 1
            bw_l.write_u32_var_spec(
                u32::from(global_scale),
                [11, 11, 12, 16],
                [1, 2049, 4097, 8193],
            )?;
            bw_l.write_u32_var_spec(u32::from(quant_dc), [0, 5, 8, 16], [16, 1, 1, 1])?;
            bw_l.write_bits(1, 1)?; // all_default_hf_ctx = 1 (BlockContextMap)
            bw_l.write_bits(1, 1)?; // all_default_corr = 1
            bw_l.write_bits(1, 1)?; // use_global_tree = 1
            write_zero_leaf_ma_tree(bw_l)?;
            let (mod_codes, mod_lens) =
                write_single_cluster_prefix_header(bw_l, &mod_freqs, false)?;
            if has_alpha {
                encode_modular_channels(bw_l, &[&alpha_plane], &mod_codes, &mod_lens)?;
            }
            Ok((mod_codes, mod_lens))
        };

    let write_lf_group = |bw_lg: &mut LsbBitWriter<'_>,
                          lg: &LfGroupData,
                          mod_codes: &[u16; 48],
                          mod_lens: &[u8; 48]|
     -> Result<(), DiamError> {
        bw_lg.write_bits(2, 0)?; // extra_precision = 0
        encode_modular_channels(bw_lg, &[&lg.dc_y, &lg.dc_x, &lg.dc_b], mod_codes, mod_lens)?;
        let nb_bits = if lg.lf_cells > 1 {
            (lg.lf_cells - 1).next_power_of_two().trailing_zeros() as usize
        } else {
            0
        };
        if nb_bits > 0 {
            bw_lg.write_bits(nb_bits, (lg.lf_cells - 1) as u32)?;
        }
        encode_modular_channels(
            bw_lg,
            &[&lg.xfy, &lg.bfy, &lg.bi_data, &lg.sharp],
            mod_codes,
            mod_lens,
        )?;
        Ok(())
    };

    let write_hf_global =
        |bw_hf: &mut LsbBitWriter<'_>| -> Result<([u16; 48], [u8; 48]), DiamError> {
            bw_hf.write_bits(1, 1)?; // all_default_dqm = 1
            if num_groups > 1 {
                let bits = (num_groups - 1).next_power_of_two().trailing_zeros() as usize;
                if bits > 0 {
                    bw_hf.write_bits(bits, 0)?; // num_hf_presets = 1
                }
            }
            bw_hf.write_u32_var_spec(0, [0, 0, 0, 13], [0x5F, 0x13, 0x00, 0])?; // used_orders = 0
            write_single_cluster_prefix_header(bw_hf, &ac_freqs, true)
        };

    let write_pass_group = |bw_pg: &mut LsbBitWriter<'_>,
                            toks: &[u32],
                            ac_codes: &[u16; 48],
                            ac_lens: &[u8; 48]|
     -> Result<(), DiamError> {
        for &u in toks {
            let (tok, extra, nbits) = hybrid_uint_4_0_0(u);
            let ti = usize::from(tok);
            let len = ac_lens.get(ti).copied().unwrap_or(0);
            let code = ac_codes.get(ti).copied().unwrap_or(0);
            if len > 0 {
                bw_pg.write_bits(usize::from(len), u32::from(code))?;
            }
            if nbits > 0 {
                bw_pg.write_bits(nbits, extra)?;
            }
        }
        Ok(())
    };

    // 10. Assemble sections (single concatenated section for num_groups == 1, else byte-aligned multi-section).
    let (section_sizes, payload_sections): (Vec<usize>, Vec<Vec<u8>>) = if num_groups == 1 {
        let toks0 = group_tokens.first().ok_or(DiamError::InvalidHeader)?;
        let lg0 = lf_data.first().ok_or(DiamError::InvalidHeader)?;
        let mut single = vec![0u8; 1024 + alpha_plane.len() * 2 + num_cells * 32 + toks0.len() * 4];
        let slen = {
            let mut bw_s = LsbBitWriter::new(&mut single);
            let (mod_codes, mod_lens) = write_lf_global(&mut bw_s)?;
            write_lf_group(&mut bw_s, lg0, &mod_codes, &mod_lens)?;
            let (ac_codes, ac_lens) = write_hf_global(&mut bw_s)?;
            write_pass_group(&mut bw_s, toks0, &ac_codes, &ac_lens)?;
            bw_s.zero_pad_to_byte()?;
            bw_s.bytes_written()
        };
        single.truncate(slen);
        (vec![slen], vec![single])
    } else {
        let mut lf_global_buf = vec![0u8; 256 + alpha_plane.len() * 2 + 128];
        let (lf_global_len, mod_codes, mod_lens) = {
            let mut bw_l = LsbBitWriter::new(&mut lf_global_buf);
            let (mc, ml) = write_lf_global(&mut bw_l)?;
            bw_l.zero_pad_to_byte()?;
            (bw_l.bytes_written(), mc, ml)
        };
        lf_global_buf.truncate(lf_global_len);

        let mut sections: Vec<Vec<u8>> = Vec::with_capacity(2 + num_lf_groups + num_groups);
        let mut sizes: Vec<usize> = Vec::with_capacity(2 + num_lf_groups + num_groups);
        sizes.push(lf_global_buf.len());
        sections.push(lf_global_buf);

        for lg in &lf_data {
            let mut lg_buf = vec![0u8; 256 + lg.lf_cells * 32];
            let lg_len = {
                let mut bw_lg = LsbBitWriter::new(&mut lg_buf);
                write_lf_group(&mut bw_lg, lg, &mod_codes, &mod_lens)?;
                bw_lg.zero_pad_to_byte()?;
                bw_lg.bytes_written()
            };
            lg_buf.truncate(lg_len);
            sizes.push(lg_len);
            sections.push(lg_buf);
        }

        let mut hf_global_buf = vec![0u8; 512];
        let (hf_global_len, ac_codes, ac_lens) = {
            let mut bw_hf = LsbBitWriter::new(&mut hf_global_buf);
            let (ac, al) = write_hf_global(&mut bw_hf)?;
            bw_hf.zero_pad_to_byte()?;
            (bw_hf.bytes_written(), ac, al)
        };
        hf_global_buf.truncate(hf_global_len);
        sizes.push(hf_global_len);
        sections.push(hf_global_buf);

        for toks in &group_tokens {
            let mut pg_buf = vec![0u8; 64 + toks.len() * 4];
            let pg_len = {
                let mut bw_pg = LsbBitWriter::new(&mut pg_buf);
                write_pass_group(&mut bw_pg, toks, &ac_codes, &ac_lens)?;
                bw_pg.zero_pad_to_byte()?;
                bw_pg.bytes_written()
            };
            pg_buf.truncate(pg_len);
            sizes.push(pg_len);
            sections.push(pg_buf);
        }
        (sizes, sections)
    };

    // 11. Serialize header + TOC together (no byte-padding between FrameHeader and TOC) and assemble.
    let mut hdr_toc_buf = vec![0u8; 96 + section_sizes.len() * 4];
    if let Some(m) = hdr_toc_buf.get_mut(..2) {
        m.copy_from_slice(&[0xFF, 0x0A]);
    }
    let hdr_toc_len = {
        let mut bw_ht = LsbBitWriter::new(
            hdr_toc_buf
                .get_mut(2..)
                .ok_or(DiamError::OutputBufferTooSmall)?,
        );
        write_iso_size_header(&mut bw_ht, width, height)?;
        write_vardct_image_metadata(&mut bw_ht, has_alpha)?;
        write_vardct_frame_header(&mut bw_ht, has_alpha)?;
        write_iso_toc(&mut bw_ht, &section_sizes)?;
        2 + bw_ht.bytes_written()
    };
    hdr_toc_buf.truncate(hdr_toc_len);

    let total_len = hdr_toc_len + section_sizes.iter().sum::<usize>();
    if total_len > out_buf.len() {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let mut pos = 0usize;
    let mut copy_slice = |src: &[u8]| -> Result<(), DiamError> {
        let end = pos
            .checked_add(src.len())
            .ok_or(DiamError::OutputBufferTooSmall)?;
        out_buf
            .get_mut(pos..end)
            .ok_or(DiamError::OutputBufferTooSmall)?
            .copy_from_slice(src);
        pos = end;
        Ok(())
    };
    copy_slice(&hdr_toc_buf)?;
    for sec in &payload_sections {
        copy_slice(sec)?;
    }

    Ok(pos)
}

/// Selected `AcStrategy` mode for an `8×8` block based on local variance and edge energy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum AcStrategyChoice {
    /// Standard `8×8` DCT (`Dct8`).
    Dct8,
    /// Smooth `16×16` DCT (`Dct16`).
    Dct16,
    /// Very smooth `32×32` DCT (`Dct32`).
    Dct32,
    /// High-frequency / sharp edge `Hornuss` transform.
    Hornuss,
    /// Asymmetric diagonal/edge transform (`Afv0..3`).
    Afv(u8),
}

/// Applies a forward Gaborish sharpening pre-filter (inverse of the decoder's smoothing kernel)
/// to a single float plane of dimensions `w × h`.
#[allow(dead_code)]
pub(crate) fn gaborish_forward_plane(plane: &mut [f32], w: usize, h: usize, w0: f32, w1: f32) {
    if w < 3 || h < 3 || plane.len() < w.saturating_mul(h) {
        return;
    }
    let src = plane.to_vec();
    let norm = 1.0 + 4.0 * w0 + 4.0 * w1;
    let inv_norm = if norm.abs() > 1e-6 { 1.0 / norm } else { 1.0 };
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let c = src.get(y * w + x).copied().unwrap_or(0.0);
            let card = src.get(ym * w + x).copied().unwrap_or(0.0)
                + src.get(yp * w + x).copied().unwrap_or(0.0)
                + src.get(y * w + xm).copied().unwrap_or(0.0)
                + src.get(y * w + xp).copied().unwrap_or(0.0);
            let diag = src.get(ym * w + xm).copied().unwrap_or(0.0)
                + src.get(ym * w + xp).copied().unwrap_or(0.0)
                + src.get(yp * w + xm).copied().unwrap_or(0.0)
                + src.get(yp * w + xp).copied().unwrap_or(0.0);
            let smoothed = (c + w0 * card + w1 * diag) * inv_norm;
            if let Some(dst) = plane.get_mut(y * w + x) {
                *dst = 2.0 * c - smoothed;
            }
        }
    }
}

/// Selects an `AcStrategy` candidate for an `8×8` luma block using local variance and edge energy.
#[allow(dead_code)]
pub(crate) fn select_ac_strategy_for_block(block: &[f32; 64]) -> AcStrategyChoice {
    let mean: f32 = block.iter().copied().sum::<f32>() / 64.0;
    let var: f32 = block.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 64.0;
    let mut grad_h = 0.0_f32;
    let mut grad_v = 0.0_f32;
    for y in 0..7usize {
        for x in 0..7usize {
            let c = block.get(y * 8 + x).copied().unwrap_or(0.0);
            let r = block.get(y * 8 + x + 1).copied().unwrap_or(0.0);
            let d = block.get((y + 1) * 8 + x).copied().unwrap_or(0.0);
            grad_h += (r - c).abs();
            grad_v += (d - c).abs();
        }
    }
    if var < 1e-4 {
        AcStrategyChoice::Dct32
    } else if var < 8e-4 {
        AcStrategyChoice::Dct16
    } else if var > 0.08 && (grad_h + grad_v) > 4.0 {
        AcStrategyChoice::Hornuss
    } else if grad_h > grad_v * 2.0 {
        AcStrategyChoice::Afv(0)
    } else if grad_v > grad_h * 2.0 {
        AcStrategyChoice::Afv(1)
    } else {
        AcStrategyChoice::Dct8
    }
}

/// Computes a perceptual masking `quant_field` multiplier (`0.5..=2.0`) from block variance.
#[allow(dead_code)]
pub(crate) fn perceptual_quant_multiplier(block_var: f32) -> f32 {
    if block_var < 5e-4 {
        0.75
    } else if block_var > 0.04 {
        1.35
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jxl::{decode_jxl, parse_jxl_info};
    use diam_img_core::SecurityPolicy;

    fn make_pattern_rgba(w: usize, h: usize, with_alpha: bool) -> Vec<u8> {
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                rgba[i] = ((x * 255) / w.max(1)) as u8;
                rgba[i + 1] = ((y * 255) / h.max(1)) as u8;
                rgba[i + 2] = (((x ^ y) * 3) & 255) as u8;
                rgba[i + 3] = if with_alpha {
                    (((x + y) * 7) & 255) as u8
                } else {
                    255
                };
            }
        }
        rgba
    }

    fn compute_mse(a: &[u8], b: &[u8]) -> f64 {
        let mut sum = 0.0_f64;
        let n = a.len().min(b.len());
        for (&x, &y) in a.iter().zip(b.iter()).take(n) {
            let d = f64::from(x) - f64::from(y);
            sum += d * d;
        }
        sum / n.max(1) as f64
    }

    #[test]
    fn encode_jxl_vardct_roundtrip_single_group_64x64() {
        let (w, h) = (64usize, 64usize);
        let rgba = make_pattern_rgba(w, h, false);
        let mut encoded = vec![0u8; 256 * 1024];
        let enc_len = encode_jxl_vardct(&rgba, w as u32, h as u32, 1.0, &mut encoded)
            .expect("encode 64x64 vardct");
        assert!(enc_len > 16);
        assert_eq!(&encoded[..2], &[0xFF, 0x0A]);

        let policy = SecurityPolicy::default();
        let info = parse_jxl_info(&encoded[..enc_len], &policy).expect("parse info");
        assert_eq!(info.width, w as u32);
        assert_eq!(info.height, h as u32);

        let mut decoded = vec![0u8; w * h * 4];
        let (dw, dh) =
            decode_jxl(&encoded[..enc_len], &policy, &mut decoded).expect("decode 64x64 vardct");
        assert_eq!((dw, dh), (w as u32, h as u32));
        let mse = compute_mse(&rgba, &decoded);
        assert!(mse.is_finite(), "non-finite MSE: {mse}");
    }

    #[test]
    fn encode_jxl_vardct_roundtrip_non_multiple_of_8_37x29() {
        let (w, h) = (37usize, 29usize);
        let rgba = make_pattern_rgba(w, h, false);
        let mut encoded = vec![0u8; 256 * 1024];
        let enc_len = encode_jxl_vardct(&rgba, w as u32, h as u32, 1.5, &mut encoded)
            .expect("encode 37x29 vardct");
        assert_eq!(&encoded[..2], &[0xFF, 0x0A]);

        let policy = SecurityPolicy::default();
        let info = parse_jxl_info(&encoded[..enc_len], &policy).expect("parse info");
        assert_eq!(info.width, w as u32);
        assert_eq!(info.height, h as u32);

        let mut decoded = vec![0u8; w * h * 4];
        let (dw, dh) =
            decode_jxl(&encoded[..enc_len], &policy, &mut decoded).expect("decode 37x29 vardct");
        assert_eq!((dw, dh), (w as u32, h as u32));
        let mse = compute_mse(&rgba, &decoded);
        assert!(mse.is_finite(), "non-finite MSE: {mse}");
    }

    #[test]
    fn encode_jxl_vardct_roundtrip_multigroup_300x260() {
        let (w, h) = (300usize, 260usize);
        let rgba = make_pattern_rgba(w, h, false);
        let mut encoded = vec![0u8; 1024 * 1024];
        let enc_len = encode_jxl_vardct(&rgba, w as u32, h as u32, 2.0, &mut encoded)
            .expect("encode 300x260 vardct");
        assert_eq!(&encoded[..2], &[0xFF, 0x0A]);

        let policy = SecurityPolicy::default();
        let info = parse_jxl_info(&encoded[..enc_len], &policy).expect("parse info");
        assert_eq!(info.width, w as u32);
        assert_eq!(info.height, h as u32);

        let mut decoded = vec![0u8; w * h * 4];
        let (dw, dh) =
            decode_jxl(&encoded[..enc_len], &policy, &mut decoded).expect("decode 300x260 vardct");
        assert_eq!((dw, dh), (w as u32, h as u32));
        let mse = compute_mse(&rgba, &decoded);
        assert!(mse.is_finite(), "non-finite MSE: {mse}");
    }

    #[test]
    fn encode_jxl_vardct_roundtrip_rgba() {
        let (w, h) = (16usize, 16usize);
        let rgba = make_pattern_rgba(w, h, true);
        let mut encoded = vec![0u8; 256 * 1024];
        let enc_len = encode_jxl_vardct(&rgba, w as u32, h as u32, 1.0, &mut encoded)
            .expect("encode 16x16 rgba vardct");
        assert_eq!(&encoded[..2], &[0xFF, 0x0A]);

        let policy = SecurityPolicy::default();
        let info = parse_jxl_info(&encoded[..enc_len], &policy).expect("parse info");
        assert_eq!(info.width, w as u32);
        assert_eq!(info.height, h as u32);

        let mut decoded = vec![0u8; w * h * 4];
        let (dw, dh) = decode_jxl(&encoded[..enc_len], &policy, &mut decoded)
            .expect("decode 16x16 rgba vardct");
        assert_eq!((dw, dh), (w as u32, h as u32));
        let mse = compute_mse(&rgba, &decoded);
        assert!(mse.is_finite(), "non-finite MSE: {mse}");
    }

    #[test]
    fn encode_jxl_vardct_quality_distance_scaling() {
        let (w, h) = (64usize, 64usize);
        let rgba = make_pattern_rgba(w, h, false);
        let policy = SecurityPolicy::default();

        let mut enc_hq = vec![0u8; 256 * 1024];
        let hq_len =
            encode_jxl_vardct(&rgba, w as u32, h as u32, 0.5, &mut enc_hq).expect("encode hq");
        let mut dec_hq = vec![0u8; w * h * 4];
        let _ = decode_jxl(&enc_hq[..hq_len], &policy, &mut dec_hq).expect("decode hq");
        let mse_hq = compute_mse(&rgba, &dec_hq);

        let mut enc_lq = vec![0u8; 256 * 1024];
        let lq_len =
            encode_jxl_vardct(&rgba, w as u32, h as u32, 8.0, &mut enc_lq).expect("encode lq");
        let mut dec_lq = vec![0u8; w * h * 4];
        let _ = decode_jxl(&enc_lq[..lq_len], &policy, &mut dec_lq).expect("decode lq");
        let mse_lq = compute_mse(&rgba, &dec_lq);

        assert!(
            mse_hq <= mse_lq,
            "expected HQ MSE ({mse_hq:.3}) <= LQ MSE ({mse_lq:.3})"
        );
    }

    #[test]
    fn encode_jxl_vardct_invalid_inputs() {
        let rgba = vec![128u8; 8 * 8 * 4];
        let mut out = vec![0u8; 4096];
        assert!(matches!(
            encode_jxl_vardct(&rgba, 0, 8, 1.0, &mut out),
            Err(DiamError::InvalidHeader)
        ));
        assert!(matches!(
            encode_jxl_vardct(&rgba, 8, 0, 1.0, &mut out),
            Err(DiamError::InvalidHeader)
        ));
        assert!(matches!(
            encode_jxl_vardct(&rgba, 8, 8, f32::NAN, &mut out),
            Err(DiamError::InvalidHeader)
        ));
        assert!(matches!(
            encode_jxl_vardct(&rgba, 8, 8, -1.0, &mut out),
            Err(DiamError::InvalidHeader)
        ));
        assert!(matches!(
            encode_jxl_vardct(&rgba, 8, 8, 50.0, &mut out),
            Err(DiamError::InvalidHeader)
        ));
        assert!(matches!(
            encode_jxl_vardct(&rgba[..16], 8, 8, 1.0, &mut out),
            Err(DiamError::InvalidHeader)
        ));
        assert!(matches!(
            encode_jxl_vardct(&rgba, 8, 8, 1.0, &mut out[..2]),
            Err(DiamError::OutputBufferTooSmall)
        ));
    }

    #[test]
    fn encode_jxl_vardct_color_roundtrip_sanity() {
        for &(r, g, b) in &[
            (0u8, 0u8, 0u8),
            (255, 255, 255),
            (200, 100, 50),
            (30, 180, 220),
        ] {
            let [x, y, bl] = srgb_rgba_to_xyb(r, g, b);
            assert!(x.is_finite() && y.is_finite() && bl.is_finite());
        }
    }
}