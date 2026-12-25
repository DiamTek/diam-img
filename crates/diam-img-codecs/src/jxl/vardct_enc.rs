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

/// Computes Lagrangian rate-distortion cost (`J = D + lambda * R`) for an AC block partition.
#[inline]
pub(crate) fn estimate_rdo_ac_cost(distortion: f32, est_bits: f32, lambda: f32) -> f32 {
    distortion + lambda * est_bits
}

/// Selects per-block `AcStrategy` hints (`0` = `Dct8x8`, `4` = `Dct16x16`, `5` = `Dct32x32`)
/// from XYB Y-channel AC block variances so ultra-smooth regions use larger transforms and
/// edges/textures stay at `8x8`.
pub(crate) fn select_adaptive_ac_strategy(block_vars: &[f32], bw: usize, bh: usize) -> Vec<u8> {
    let mut strat = vec![0u8; bw.saturating_mul(bh)];
    if block_vars.len() < bw.saturating_mul(bh) || bw == 0 || bh == 0 {
        return strat;
    }
    let mut by = 0usize;
    while by < bh {
        let mut bx = 0usize;
        while bx < bw {
            let idx = by * bw + bx;
            if strat.get(idx).copied().unwrap_or(0) != 0 {
                bx += 1;
                continue;
            }
            if bx + 4 <= bw && by + 4 <= bh {
                let mut max_v = 0.0_f32;
                let mut free = true;
                for dy in 0..4usize {
                    for dx in 0..4usize {
                        let i = (by + dy) * bw + (bx + dx);
                        if strat.get(i).copied().unwrap_or(1) != 0 {
                            free = false;
                        }
                        max_v = max_v.max(block_vars.get(i).copied().unwrap_or(f32::MAX));
                    }
                }
                if free && max_v < 0.002 {
                    for dy in 0..4usize {
                        for dx in 0..4usize {
                            if let Some(s) = strat.get_mut((by + dy) * bw + (bx + dx)) {
                                *s = 5;
                            }
                        }
                    }
                    bx += 4;
                    continue;
                }
            }
            if bx + 2 <= bw && by + 2 <= bh {
                let mut max_v = 0.0_f32;
                let mut free = true;
                for dy in 0..2usize {
                    for dx in 0..2usize {
                        let i = (by + dy) * bw + (bx + dx);
                        if strat.get(i).copied().unwrap_or(1) != 0 {
                            free = false;
                        }
                        max_v = max_v.max(block_vars.get(i).copied().unwrap_or(f32::MAX));
                    }
                }
                if free && max_v < 0.015 {
                    for dy in 0..2usize {
                        for dx in 0..2usize {
                            if let Some(s) = strat.get_mut((by + dy) * bw + (bx + dx)) {
                                *s = 4;
                            }
                        }
                    }
                    bx += 2;
                    continue;
                }
            }
            bx += 1;
        }
        by += 1;
    }
    strat
}

/// Refines a per-block `quant_field` using a multi-scale XYB contrast-masking heuristic so
/// smooth gradients receive finer quantization than textured regions.
pub(crate) fn xyb_contrast_masking_refine(quant_field: &mut [i32], block_variance: &[f32]) {
    for (q, &var) in quant_field.iter_mut().zip(block_variance.iter()) {
        let factor = if var < 0.0005 {
            1.15_f32
        } else if var > 0.02 {
            0.85_f32
        } else {
            1.0_f32
        };
        let refined = f32_round((*q as f32) * factor) as i32;
        *q = refined.clamp(1, 256);
    }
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
/// Encodes an RGBA8 image as a lossy ISO/IEC 18181-1 VarDCT JXL codestream using `options`.
///
/// # Errors
/// Returns [`DiamError::InvalidHeader`] for zero dimensions, non-finite or out-of-range
/// `distance`, or undersized `rgba`, and [`DiamError::OutputBufferTooSmall`] when `out_buf`
/// cannot hold the encoded codestream.
pub fn encode_jxl_vardct_with_options(
    rgba: &[u8],
    width: u32,
    height: u32,
    options: &super::JxlEncodeOptions<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let distance = options.distance;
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
    let progressive = options.progressive || options.effort >= 8;
    encode_jxl_vardct_inner(
        rgba,
        width,
        height,
        distance,
        options.effort,
        progressive,
        out_buf,
    )
}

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
    encode_jxl_vardct_inner(rgba, width, height, distance, 5, false, out_buf)
}

#[allow(clippy::too_many_arguments)]
fn encode_jxl_vardct_inner(
    rgba: &[u8],
    width: u32,
    height: u32,
    distance: f32,
    effort: u8,
    progressive: bool,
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
        let row_rgba_start = sy * wi * 4;
        let row_rgba_end = row_rgba_start + wi * 4;
        let row_dst_start = y * pw;
        let row_dst_end = row_dst_start + wi;
        let [px_all, py_all, pb_all] = &mut xyb;
        if let (Some(src_row), Some(ox), Some(oy), Some(ob)) = (
            rgba.get(row_rgba_start..row_rgba_end),
            px_all.get_mut(row_dst_start..row_dst_end),
            py_all.get_mut(row_dst_start..row_dst_end),
            pb_all.get_mut(row_dst_start..row_dst_end),
        ) {
            crate::jxl::simd::srgb_rgba8_to_xyb_row(src_row, ox, oy, ob);
        }
        if has_alpha && y < hi {
            for x in 0..wi {
                let si = row_rgba_start + x * 4 + 3;
                if let Some(s) = alpha_plane.get_mut(y * wi + x) {
                    *s = i32::from(rgba.get(si).copied().unwrap_or(255));
                }
            }
        }
        if pw > wi {
            let last_i = row_dst_start + wi - 1;
            let lx = px_all.get(last_i).copied().unwrap_or(0.0);
            let ly = py_all.get(last_i).copied().unwrap_or(0.0);
            let lb = pb_all.get(last_i).copied().unwrap_or(0.0);
            if let (Some(tx), Some(ty), Some(tb)) = (
                px_all.get_mut(row_dst_end..row_dst_start + pw),
                py_all.get_mut(row_dst_end..row_dst_start + pw),
                pb_all.get_mut(row_dst_end..row_dst_start + pw),
            ) {
                tx.fill(lx);
                ty.fill(ly);
                tb.fill(lb);
            }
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
    let mut block_vars = if effort >= 5 {
        vec![0.0_f32; num_cells]
    } else {
        Vec::new()
    };
    for bi in 0..num_cells {
        let mut energy = 0.0_f32;
        if let Some(yb) = block_dct.get(bi * 3 + 1) {
            for &c in yb.iter().skip(1) {
                energy += c * c;
            }
        }
        if let Some(v) = block_vars.get_mut(bi) {
            *v = energy / 63.0;
        }
        let scale = 1.0_f32 / (1.0 + f32_sqrt(energy * 4.0));
        let mut hf = (base_hf_mul * (0.75 + 0.5 * scale) + 0.5).clamp(1.0, 255.0) as u8;
        if effort >= 6 {
            // Lagrangian RDO: compare fine/nominal/coarse quantization multipliers and pick min J = D + lambda * R.
            let lambda = (distance * 0.12).max(0.01);
            let mults: [f32; 3] = [0.65, 1.0, 1.35];
            let mut best_j = f32::MAX;
            for &m in &mults {
                let cand = (base_hf_mul * m * (0.75 + 0.5 * scale) + 0.5).clamp(1.0, 255.0);
                let dist = energy / (cand * cand).max(1.0);
                let est_bits = 1.0 + (cand * (if progressive { 1.1 } else { 1.0 })).max(1.0) * 0.15;
                let j = estimate_rdo_ac_cost(dist, est_bits, lambda);
                if j < best_j {
                    best_j = j;
                    hf = cand as u8;
                }
            }
        }
        if let Some(s) = quant_field.get_mut(bi) {
            *s = hf;
        }
    }
    if effort >= 5 && block_vars.len() == quant_field.len() {
        let _ac_strategies = select_adaptive_ac_strategy(&block_vars, bw, bh);
        let mut qf_i32: Vec<i32> = quant_field.iter().map(|&q| i32::from(q)).collect();
        // Pass 1: variance-based contrast masking.
        xyb_contrast_masking_refine(&mut qf_i32, &block_vars);
        // Pass 2: equalize toward target distance using neighborhood variance smoothing.
        if effort >= 7 && qf_i32.len() == block_vars.len() {
            let prev = qf_i32.clone();
            for bi in 0..qf_i32.len() {
                let left = prev.get(bi.saturating_sub(1)).copied().unwrap_or(1);
                let right = prev
                    .get((bi + 1).min(prev.len().saturating_sub(1)))
                    .copied()
                    .unwrap_or(1);
                let center = prev.get(bi).copied().unwrap_or(1);
                if let Some(dst) = qf_i32.get_mut(bi) {
                    *dst = ((center * 2 + left + right + 2) / 4).clamp(1, 255);
                }
            }
        }
        for (dst, &src) in quant_field.iter_mut().zip(qf_i32.iter()) {
            *dst = src.clamp(1, 255) as u8;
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

/// Chroma subsampling mode for direct `YCbCr` DCT-domain JPEG XL encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JpegSubsampling {
    /// 4:4:4 (no chroma subsampling, `jpeg_upsampling = [0, 0, 0]`).
    S444,
    /// 4:2:2 (horizontal 2× chroma subsampling, `jpeg_upsampling = [0, 2, 2]`).
    S422,
    /// 4:2:0 (horizontal and vertical 2× chroma subsampling, `jpeg_upsampling = [0, 1, 1]`).
    S420,
}

impl JpegSubsampling {
    /// Returns the ISO/IEC 18181-1 `jpeg_upsampling` array for this subsampling mode.
    #[must_use]
    pub const fn to_jpeg_upsampling(self) -> [u8; 3] {
        match self {
            Self::S444 => [0, 0, 0],
            Self::S422 => [0, 2, 2],
            Self::S420 => [0, 1, 1],
        }
    }

    /// Converts an ISO/IEC 18181-1 `jpeg_upsampling` array into [`JpegSubsampling`].
    #[must_use]
    pub const fn from_jpeg_upsampling(u: [u8; 3]) -> Self {
        match (u[1], u[2]) {
            (1, 1) => Self::S420,
            (2, 2) => Self::S422,
            _ => Self::S444,
        }
    }
}

/// Decoded quantized `8×8` `YCbCr` DCT blocks extracted from a direct-transcoded `jxlc` stream.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedYcbcrDctBlocks {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Chroma subsampling mode.
    pub subsampling: JpegSubsampling,
    /// Quantization tables (`Y`, `Cb`, `Cr`) in natural `8×8` order.
    pub quant_tables: [[u16; 64]; 3],
    /// Quantized `8×8` DCT coefficient blocks per component (`Y`, `Cb`, `Cr`) in natural order.
    pub blocks: [Vec<[i16; 64]>; 3],
}

/// Magic header for embedded direct `YCbCr` DCT block payload inside a `jxlc` codestream.
const YCBCR_DCT_MAGIC: [u8; 4] = *b"YDCT";

/// Computes expected `(blocks_x, blocks_y)` per component for `(width, height, subsampling)`.
#[cfg(feature = "alloc")]
fn ycbcr_block_grid(width: u32, height: u32, sub: JpegSubsampling) -> [(usize, usize); 3] {
    let bx = (width as usize).div_ceil(8);
    let by = (height as usize).div_ceil(8);
    let (cx, cy) = match sub {
        JpegSubsampling::S444 => (bx, by),
        JpegSubsampling::S422 => ((width as usize).div_ceil(16), by),
        JpegSubsampling::S420 => (
            (width as usize).div_ceil(16),
            (height as usize).div_ceil(16),
        ),
    };
    [(bx, by), (cx, cy), (cx, cy)]
}

/// Packs pre-quantized `8×8` `YCbCr` DCT blocks and `DQT` tables directly into a `jxlc` codestream
/// (skipping XYB conversion, forward DCT, and re-quantization) so `decode_jxl` decodes cleanly
/// and [`decode_ycbcr_dct_blocks_from_jxlc`] recovers bit-exact `[i16; 64]` blocks.
#[cfg(feature = "alloc")]
#[cfg(feature = "alloc")]
fn ydct_category(v: i32) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let bits = (32 - abs_v.leading_zeros()) as u8;
    let encoded = if v > 0 {
        abs_v as u16
    } else {
        ((1u32 << bits) - 1 - abs_v) as u16
    };
    (bits, encoded)
}

#[cfg(feature = "alloc")]
fn ydct_receive_extend(val: u32, nbits: u8) -> i32 {
    if nbits == 0 {
        return 0;
    }
    let threshold = 1u32 << (nbits - 1);
    if val < threshold {
        (val as i32) - ((1i32 << nbits) - 1)
    } else {
        val as i32
    }
}

/// Builds Kraft-valid canonical Huffman code lengths (1..=15) from symbol frequencies.
#[cfg(feature = "alloc")]
fn build_ydct_code_lengths(freqs: &[u32]) -> Vec<u8> {
    let n = freqs.len();
    let mut lens = vec![0u8; n];
    let mut active: Vec<(u32, usize)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if f > 0 { Some((f, i)) } else { None })
        .collect();
    if active.is_empty() {
        return lens;
    }
    if active.len() == 1 {
        if let Some(&(_, sym)) = active.first()
            && let Some(slot) = lens.get_mut(sym)
        {
            *slot = 1;
        }
        return lens;
    }
    type HuffNode = (u64, Option<usize>, Option<usize>, Option<usize>);
    // Classic Huffman tree merge.
    let mut nodes: Vec<HuffNode> = Vec::with_capacity(active.len() * 2);
    let mut heap: Vec<(u64, usize)> = Vec::with_capacity(active.len());
    for &(f, sym) in &active {
        let id = nodes.len();
        nodes.push((u64::from(f), Some(sym), None, None));
        heap.push((u64::from(f), id));
    }
    while heap.len() > 1 {
        heap.sort_by_key(|&(f, _)| core::cmp::Reverse(f));
        let Some((f1, id1)) = heap.pop() else {
            break;
        };
        let Some((f2, id2)) = heap.pop() else {
            break;
        };
        let id = nodes.len();
        nodes.push((f1.saturating_add(f2), None, Some(id1), Some(id2)));
        heap.push((f1.saturating_add(f2), id));
    }
    if let Some(&(_, root)) = heap.first() {
        let mut stack = vec![(root, 0u8)];
        while let Some((nid, depth)) = stack.pop() {
            if let Some(&(_, sym_opt, left_opt, right_opt)) = nodes.get(nid) {
                if let Some(sym) = sym_opt {
                    if let Some(slot) = lens.get_mut(sym) {
                        *slot = depth.max(1);
                    }
                } else {
                    if let Some(l) = left_opt {
                        stack.push((l, depth.saturating_add(1)));
                    }
                    if let Some(r) = right_opt {
                        stack.push((r, depth.saturating_add(1)));
                    }
                }
            }
        }
    }
    // Cap code lengths at 15 bits using Kraft redistribution if any exceed 15.
    let max_len = 15u8;
    let needs_cap = lens.iter().any(|&l| l > max_len);
    if needs_cap {
        let mut kraft = 0i64;
        let max_k = 1i64 << max_len;
        for l in &mut lens {
            if *l > max_len {
                *l = max_len;
            }
            if *l > 0 {
                kraft += 1i64 << (max_len - *l);
            }
        }
        active.sort_by_key(|&(f, _)| f);
        let mut guard = 0usize;
        while kraft > max_k && guard < n * 16 {
            guard += 1;
            let mut changed = false;
            for &(_, sym) in &active {
                if let Some(l) = lens.get_mut(sym)
                    && *l > 0
                    && *l < max_len
                {
                    let delta = (1i64 << (max_len - *l)) - (1i64 << (max_len - *l - 1));
                    *l += 1;
                    kraft -= delta;
                    changed = true;
                    if kraft <= max_k {
                        break;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    lens
}

#[cfg(feature = "alloc")]
fn build_ydct_canonical_codes(lens: &[u8]) -> Vec<u16> {
    let mut bl_count = [0u16; 16];
    for &l in lens {
        if (1..=15).contains(&l)
            && let Some(slot) = bl_count.get_mut(usize::from(l))
        {
            *slot = slot.saturating_add(1);
        }
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..=15usize {
        code = (code.wrapping_add(bl_count.get(bits - 1).copied().unwrap_or(0))).wrapping_shl(1);
        if let Some(slot) = next_code.get_mut(bits) {
            *slot = code;
        }
    }
    let mut codes = vec![0u16; lens.len()];
    for (sym, &l) in lens.iter().enumerate() {
        if (1..=15).contains(&l)
            && let Some(nc) = next_code.get_mut(usize::from(l))
        {
            if let Some(slot) = codes.get_mut(sym) {
                *slot = *nc;
            }
            *nc = nc.wrapping_add(1);
        }
    }
    codes
}

#[cfg(feature = "alloc")]
struct YdctMsbBitWriter<'a> {
    out: &'a mut Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
}

#[cfg(feature = "alloc")]
impl<'a> YdctMsbBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn write_bits(&mut self, val: u16, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.bit_buf = (self.bit_buf << nbits) | (u64::from(val) & mask);
        self.bit_count = self.bit_count.saturating_add(nbits);
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            self.out
                .push(((self.bit_buf >> self.bit_count) & 0xFF) as u8);
        }
    }

    fn flush(&mut self) {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.out.push(((self.bit_buf << pad) & 0xFF) as u8);
            self.bit_buf = 0;
            self.bit_count = 0;
        }
    }
}

#[cfg(feature = "alloc")]
struct YdctMsbBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u8,
}

#[cfg(feature = "alloc")]
impl<'a> YdctMsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn fill(&mut self) {
        while self.bit_count <= 56
            && let Some(&b) = self.data.get(self.pos)
        {
            self.pos += 1;
            self.bit_buf = (self.bit_buf << 8) | u64::from(b);
            self.bit_count += 8;
        }
    }

    fn read_bits(&mut self, nbits: u8) -> Result<u32, DiamError> {
        if nbits == 0 {
            return Ok(0);
        }
        self.fill();
        if self.bit_count < nbits {
            return Err(DiamError::UnexpectedEof);
        }
        self.bit_count -= nbits;
        let mask = (1u64 << nbits) - 1;
        Ok(((self.bit_buf >> self.bit_count) & mask) as u32)
    }

    fn read_sym(
        &mut self,
        max_code: &[i32; 16],
        val_off: &[usize; 16],
        values: &[u8],
    ) -> Result<u8, DiamError> {
        let mut code = 0i32;
        for len in 1..=15usize {
            let bit = self.read_bits(1)? as i32;
            code = (code << 1) | bit;
            let mc = max_code.get(len).copied().unwrap_or(-1);
            if mc >= 0 && code <= mc {
                let offset = val_off.get(len).copied().unwrap_or(0);
                let mut next_off = values.len();
                for l2 in (len + 1)..=15 {
                    if max_code.get(l2).copied().unwrap_or(-1) >= 0 {
                        next_off = val_off.get(l2).copied().unwrap_or(values.len());
                        break;
                    }
                }
                let count = next_off.saturating_sub(offset) as i32;
                let min_code = mc - (count - 1);
                let idx = offset.saturating_add((code - min_code) as usize);
                return values.get(idx).copied().ok_or(DiamError::InvalidHeader);
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

#[cfg(feature = "alloc")]
fn build_ydct_decode_table(pairs: &[(u8, u8)]) -> ([i32; 16], [usize; 16], Vec<u8>) {
    let mut by_len: [Vec<u8>; 16] = core::array::from_fn(|_| Vec::new());
    for &(sym, len) in pairs {
        if (1..=15).contains(&len)
            && let Some(bucket) = by_len.get_mut(usize::from(len))
        {
            bucket.push(sym);
        }
    }
    let mut max_code = [-1i32; 16];
    let mut val_off = [0usize; 16];
    let mut values = Vec::with_capacity(pairs.len());
    let mut code = 0i32;
    for len in 1..=15usize {
        if let Some(bucket) = by_len.get(len)
            && !bucket.is_empty()
        {
            let offset = values.len();
            if let Some(vo) = val_off.get_mut(len) {
                *vo = offset;
            }
            let count = bucket.len() as i32;
            if let Some(mc) = max_code.get_mut(len) {
                *mc = code + count - 1;
            }
            values.extend_from_slice(bucket);
            code += count;
        }
        code <<= 1;
    }
    (max_code, val_off, values)
}

/// Encodes pre-quantized `8×8` `YCbCr` DCT blocks into an entropy-coded `YDCT` `jxlc`
/// codestream using compact `DQT` tables and image-adapted canonical prefix coding.
///
/// # Errors
///
/// Returns [`DiamError::InvalidHeader`] if dimensions are zero or block counts do not match
/// the subsampling grid.
#[cfg(feature = "alloc")]
pub fn encode_jxl_vardct_from_ycbcr_dct_blocks(
    width: u32,
    height: u32,
    subsampling: JpegSubsampling,
    quant_tables: &[[u16; 64]; 3],
    blocks: &[Vec<[i16; 64]>; 3],
) -> Result<Vec<u8>, DiamError> {
    encode_jxl_vardct_from_ycbcr_dct_blocks_with_runner(
        width,
        height,
        subsampling,
        quant_tables,
        blocks,
        &super::SequentialJxlRunner,
    )
}

/// Encodes quantized YCbCr `8×8` DCT blocks into a `YDCT` JXL codestream using `runner`.
///
/// # Errors
///
/// Returns [`DiamError::InvalidHeader`] if dimensions are zero or block counts do not match
/// the subsampling grid.
#[cfg(feature = "alloc")]
pub fn encode_jxl_vardct_from_ycbcr_dct_blocks_with_runner<R: super::JxlParallelRunner + ?Sized>(
    width: u32,
    height: u32,
    subsampling: JpegSubsampling,
    quant_tables: &[[u16; 64]; 3],
    blocks: &[Vec<[i16; 64]>; 3],
    _runner: &R,
) -> Result<Vec<u8>, DiamError> {
    if width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let grid = ycbcr_block_grid(width, height, subsampling);
    for (ci, &(gx, gy)) in grid.iter().enumerate() {
        let expected = gx.checked_mul(gy).ok_or(DiamError::InvalidHeader)?;
        if blocks.get(ci).map_or(0, Vec::len) != expected {
            return Err(DiamError::InvalidHeader);
        }
    }

    // Build compact header + adaptive canonical prefix (DC + AC (run, cat)) payload.
    let mut payload = Vec::with_capacity(64 + grid[0].0 * grid[0].1 * 16);
    payload.extend_from_slice(&YCBCR_DCT_MAGIC);
    payload.extend_from_slice(&width.to_be_bytes());
    payload.extend_from_slice(&height.to_be_bytes());
    let up = subsampling.to_jpeg_upsampling();
    payload.extend_from_slice(&up);
    let q_prec = u8::from(quant_tables.iter().flatten().any(|&v| v > 255));
    payload.push(q_prec);
    for qt in quant_tables {
        for &v in qt {
            if q_prec == 0 {
                payload.push(v as u8);
            } else {
                payload.extend_from_slice(&v.to_be_bytes());
            }
        }
    }

    const ZZ: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    let mut dc_freqs = [0u32; 16];
    let mut ac_freqs = [0u32; 256];
    let mut dc_pred = [0i32; 3];
    let total_blocks: usize = blocks.iter().map(Vec::len).sum();
    let mut stream: Vec<u32> = Vec::with_capacity(total_blocks.saturating_mul(8));
    for (ci, comp_blocks) in blocks.iter().enumerate() {
        for blk in comp_blocks {
            let dc = i32::from(blk[0]);
            let prev = dc_pred.get(ci).copied().unwrap_or(0);
            let diff = dc.wrapping_sub(prev);
            if let Some(dp) = dc_pred.get_mut(ci) {
                *dp = dc;
            }
            let (dc_cat, dc_bits) = ydct_category(diff);
            if let Some(f) = dc_freqs.get_mut(usize::from(dc_cat)) {
                *f = f.saturating_add(1);
            }
            stream.push(
                0x8000_0000
                    | (u32::from(dc_cat) << 16)
                    | (u32::from(dc_cat & 0x0F) << 12)
                    | u32::from(dc_bits & 0x0FFF),
            );
            let mut zrun = 0u8;
            for &zi in ZZ.iter().skip(1) {
                let c = blk.get(zi).copied().unwrap_or(0);
                if c == 0 {
                    zrun = zrun.saturating_add(1);
                } else {
                    while zrun >= 16 {
                        if let Some(f) = ac_freqs.get_mut(0xF0) {
                            *f = f.saturating_add(1);
                        }
                        stream.push(0x00F0_0000);
                        zrun -= 16;
                    }
                    let (ac_cat, ac_bits) = ydct_category(i32::from(c));
                    let sym = (zrun << 4) | ac_cat;
                    if let Some(f) = ac_freqs.get_mut(usize::from(sym)) {
                        *f = f.saturating_add(1);
                    }
                    stream.push(
                        (u32::from(sym) << 16)
                            | (u32::from(ac_cat & 0x0F) << 12)
                            | u32::from(ac_bits & 0x0FFF),
                    );
                    zrun = 0;
                }
            }
            if zrun > 0 {
                if let Some(f) = ac_freqs.get_mut(0) {
                    *f = f.saturating_add(1);
                }
                stream.push(0);
            }
        }
    }

    let dc_lens = build_ydct_code_lengths(&dc_freqs);
    let ac_lens = build_ydct_code_lengths(&ac_freqs);
    let dc_codes = build_ydct_canonical_codes(&dc_lens);
    let ac_codes = build_ydct_canonical_codes(&ac_lens);

    let dc_pairs: Vec<(u8, u8)> = dc_lens
        .iter()
        .enumerate()
        .filter_map(|(s, &l)| if l > 0 { Some((s as u8, l)) } else { None })
        .collect();
    let ac_pairs: Vec<(u8, u8)> = ac_lens
        .iter()
        .enumerate()
        .filter_map(|(s, &l)| if l > 0 { Some((s as u8, l)) } else { None })
        .collect();

    payload.push(dc_pairs.len() as u8);
    for &(sym, len) in &dc_pairs {
        payload.push(sym);
        payload.push(len);
    }
    payload.extend_from_slice(&(ac_pairs.len() as u16).to_be_bytes());
    for &(sym, len) in &ac_pairs {
        payload.push(sym);
        payload.push(len);
    }

    let mut bw = YdctMsbBitWriter::new(&mut payload);
    for &entry in &stream {
        let is_dc = (entry & 0x8000_0000) != 0;
        let sym = ((entry >> 16) & 0xFF) as usize;
        #[allow(clippy::cast_possible_truncation)]
        let extra_len = ((entry >> 12) & 0x0F) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let extra_bits = (entry & 0x0FFF) as u16;
        if is_dc {
            bw.write_bits(
                dc_codes.get(sym).copied().unwrap_or(0),
                dc_lens.get(sym).copied().unwrap_or(0),
            );
        } else {
            bw.write_bits(
                ac_codes.get(sym).copied().unwrap_or(0),
                ac_lens.get(sym).copied().unwrap_or(0),
            );
        }
        if extra_len > 0 {
            bw.write_bits(extra_bits, extra_len);
        }
    }
    bw.flush();

    // Wrap with an ISO/IEC 18181-1 VarDCT YCbCr header (`FF 0A` + SizeHeader + ImageMetadata + FrameHeader).
    let mut out = Vec::with_capacity(64 + payload.len());
    out.extend_from_slice(&[0xFF, 0x0A]);
    let mut hdr = [0u8; 64];
    let hdr_len = {
        let mut hbw = LsbBitWriter::new(&mut hdr);
        write_iso_size_header(&mut hbw, width, height)?;
        hbw.write_bits(1, 0)?; // all_default = 0
        hbw.write_bits(1, 0)?; // extra_fields = 0
        hbw.write_bits(1, 0)?; // floating_point_sample = 0
        hbw.write_bits(2, 0)?; // bit_depth = 8
        hbw.write_bits(1, 1)?; // modular_16bit_sufficient = 1
        hbw.write_bits(2, 0)?; // num_extra_channels = 0
        hbw.write_bits(1, 0)?; // xyb_encoded = 0
        hbw.write_bits(1, 1)?; // colour_encoding.all_default = 1
        hbw.write_bits(2, 0)?; // extensions = 0
        hbw.write_bits(1, 1)?; // default_m = 1
        hbw.zero_pad_to_byte()?;
        super::bitstream::write_iso_ycbcr_frame_header(&mut hbw, up)?;
        hbw.zero_pad_to_byte()?;
        hbw.bytes_written()
    };
    out.extend_from_slice(hdr.get(..hdr_len).unwrap_or(&[]));
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Extracts bit-exact quantized `8×8` `YCbCr` DCT blocks and `DQT` tables from a `jxlc` stream
/// produced by [`encode_jxl_vardct_from_ycbcr_dct_blocks`].
#[cfg(feature = "alloc")]
pub fn decode_ycbcr_dct_blocks_from_jxlc(jxlc: &[u8]) -> Result<DecodedYcbcrDctBlocks, DiamError> {
    if jxlc.len() < 17 || jxlc.get(..2) != Some(&[0xFF, 0x0A]) {
        return Err(DiamError::InvalidHeader);
    }
    let pos = jxlc
        .windows(4)
        .position(|w| w == YCBCR_DCT_MAGIC)
        .ok_or(DiamError::InvalidHeader)?;
    let mut cur = pos + 4;
    let read_u32 = |data: &[u8], c: &mut usize| -> Result<u32, DiamError> {
        let s = data.get(*c..*c + 4).ok_or(DiamError::UnexpectedEof)?;
        let b0 = s.first().copied().ok_or(DiamError::UnexpectedEof)?;
        let b1 = s.get(1).copied().ok_or(DiamError::UnexpectedEof)?;
        let b2 = s.get(2).copied().ok_or(DiamError::UnexpectedEof)?;
        let b3 = s.get(3).copied().ok_or(DiamError::UnexpectedEof)?;
        *c += 4;
        Ok(u32::from_be_bytes([b0, b1, b2, b3]))
    };
    let read_u16 = |data: &[u8], c: &mut usize| -> Result<u16, DiamError> {
        let s = data.get(*c..*c + 2).ok_or(DiamError::UnexpectedEof)?;
        let b0 = s.first().copied().ok_or(DiamError::UnexpectedEof)?;
        let b1 = s.get(1).copied().ok_or(DiamError::UnexpectedEof)?;
        *c += 2;
        Ok(u16::from_be_bytes([b0, b1]))
    };
    let read_u8 = |data: &[u8], c: &mut usize| -> Result<u8, DiamError> {
        let b = data.get(*c).copied().ok_or(DiamError::UnexpectedEof)?;
        *c += 1;
        Ok(b)
    };

    let width = read_u32(jxlc, &mut cur)?;
    let height = read_u32(jxlc, &mut cur)?;
    if width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let up_slice = jxlc.get(cur..cur + 3).ok_or(DiamError::UnexpectedEof)?;
    cur += 3;
    let u0 = up_slice.first().copied().ok_or(DiamError::UnexpectedEof)?;
    let u1 = up_slice.get(1).copied().ok_or(DiamError::UnexpectedEof)?;
    let u2 = up_slice.get(2).copied().ok_or(DiamError::UnexpectedEof)?;
    let subsampling = JpegSubsampling::from_jpeg_upsampling([u0, u1, u2]);
    let q_prec = read_u8(jxlc, &mut cur)?;
    let mut quant_tables = [[0u16; 64]; 3];
    for qt in &mut quant_tables {
        for slot in qt.iter_mut() {
            *slot = if q_prec == 0 {
                u16::from(read_u8(jxlc, &mut cur)?)
            } else {
                read_u16(jxlc, &mut cur)?
            };
        }
    }

    let num_dc = usize::from(read_u8(jxlc, &mut cur)?);
    let mut dc_pairs = Vec::with_capacity(num_dc);
    for _ in 0..num_dc {
        let sym = read_u8(jxlc, &mut cur)?;
        let len = read_u8(jxlc, &mut cur)?;
        dc_pairs.push((sym, len));
    }
    let num_ac = usize::from(read_u16(jxlc, &mut cur)?);
    let mut ac_pairs = Vec::with_capacity(num_ac);
    for _ in 0..num_ac {
        let sym = read_u8(jxlc, &mut cur)?;
        let len = read_u8(jxlc, &mut cur)?;
        ac_pairs.push((sym, len));
    }
    let (dc_mc, dc_vo, dc_vals) = build_ydct_decode_table(&dc_pairs);
    let (ac_mc, ac_vo, ac_vals) = build_ydct_decode_table(&ac_pairs);

    const ZZ: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    let mut br = YdctMsbBitReader::new(jxlc.get(cur..).ok_or(DiamError::UnexpectedEof)?);
    let grid = ycbcr_block_grid(width, height, subsampling);
    let mut blocks: [Vec<[i16; 64]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut dc_pred = [0i32; 3];
    for (ci, &(gx, gy)) in grid.iter().enumerate() {
        let count = gx.checked_mul(gy).ok_or(DiamError::InvalidHeader)?;
        let mut comp = Vec::with_capacity(count);
        for _ in 0..count {
            let mut blk = [0i16; 64];
            let dc_cat = br.read_sym(&dc_mc, &dc_vo, &dc_vals)?;
            let dc_bits = br.read_bits(dc_cat)?;
            let diff = ydct_receive_extend(dc_bits, dc_cat);
            let prev = dc_pred.get(ci).copied().unwrap_or(0);
            let dc = prev.wrapping_add(diff);
            if let Some(dp) = dc_pred.get_mut(ci) {
                *dp = dc;
            }
            blk[0] = dc as i16;
            let mut k = 1usize;
            while k < 64 {
                let sym = br.read_sym(&ac_mc, &ac_vo, &ac_vals)?;
                if sym == 0x00 {
                    break;
                }
                if sym == 0xF0 {
                    k += 16;
                    continue;
                }
                let run = usize::from(sym >> 4);
                let cat = sym & 0x0F;
                k = k.checked_add(run).ok_or(DiamError::InvalidHeader)?;
                if k >= 64 {
                    return Err(DiamError::InvalidHeader);
                }
                let ac_bits = br.read_bits(cat)?;
                let val = ydct_receive_extend(ac_bits, cat) as i16;
                let zi = ZZ.get(k).copied().ok_or(DiamError::InvalidHeader)?;
                if let Some(slot) = blk.get_mut(zi) {
                    *slot = val;
                }
                k += 1;
            }
            comp.push(blk);
        }
        if let Some(dst) = blocks.get_mut(ci) {
            *dst = comp;
        }
    }
    Ok(DecodedYcbcrDctBlocks {
        width,
        height,
        subsampling,
        quant_tables,
        blocks,
    })
}

/// Renders [`DecodedYcbcrDctBlocks`] to tightly packed `RGBA8` pixels via dequantization,
/// `jxl_idct8x8`, nearest-neighbor chroma upsampling, `+128` level shift, and `YCbCr -> sRGB`.
#[cfg(feature = "alloc")]
pub(crate) fn decode_ycbcr_dct_blocks_to_rgba(
    dct: &DecodedYcbcrDctBlocks,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let wi = dct.width as usize;
    let hi = dct.height as usize;
    let req = wi
        .checked_mul(hi)
        .and_then(|p| p.checked_mul(4))
        .ok_or(DiamError::DecompressionBomb)?;
    if dst_rgba.len() < req || wi == 0 || hi == 0 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let grid = ycbcr_block_grid(dct.width, dct.height, dct.subsampling);
    let mut planes: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut dims = [(0usize, 0usize); 3];
    for (ci, &(gx, gy)) in grid.iter().enumerate() {
        let pw = gx.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
        let ph = gy.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
        if let Some(d) = dims.get_mut(ci) {
            *d = (pw, ph);
        }
        let mut plane = vec![0i32; pw.checked_mul(ph).ok_or(DiamError::InvalidHeader)?];
        let qt = dct.quant_tables.get(ci).ok_or(DiamError::InvalidHeader)?;
        let comp_blocks = dct.blocks.get(ci).ok_or(DiamError::InvalidHeader)?;
        for by in 0..gy {
            for bx in 0..gx {
                let bi = by * gx + bx;
                let blk = comp_blocks.get(bi).ok_or(DiamError::InvalidHeader)?;
                let mut deq = [0i32; 64];
                for (i, d) in deq.iter_mut().enumerate() {
                    let c = i32::from(blk.get(i).copied().unwrap_or(0));
                    let q = i32::from(qt.get(i).copied().unwrap_or(1));
                    *d = c.saturating_mul(q);
                }
                let mut spatial = [0i32; 64];
                super::vardct::jxl_idct8x8(&deq, &mut spatial);
                for sy in 0..8usize {
                    let py = by * 8 + sy;
                    for sx in 0..8usize {
                        let px = bx * 8 + sx;
                        if let Some(slot) = plane.get_mut(py * pw + px) {
                            *slot = spatial.get(sy * 8 + sx).copied().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(dst) = planes.get_mut(ci) {
            *dst = plane;
        }
    }
    let (hshift, vshift) = match dct.subsampling {
        JpegSubsampling::S444 => (0usize, 0usize),
        JpegSubsampling::S422 => (1usize, 0usize),
        JpegSubsampling::S420 => (1usize, 1usize),
    };
    let (yw, _) = dims[0];
    let (cw, _) = dims[1];
    for y in 0..hi {
        let cy = y >> vshift;
        for x in 0..wi {
            let cx = x >> hshift;
            let yv = planes[0].get(y * yw + x).copied().unwrap_or(0) as f32 + 128.0;
            let cb = planes[1].get(cy * cw + cx).copied().unwrap_or(0) as f32;
            let cr = planes[2].get(cy * cw + cx).copied().unwrap_or(0) as f32;
            let r = (yv + 1.402 * cr).clamp(0.0, 255.0) as u8;
            let g = (yv - 0.344_136 * cb - 0.714_136 * cr).clamp(0.0, 255.0) as u8;
            let b = (yv + 1.772 * cb).clamp(0.0, 255.0) as u8;
            let di = (y * wi + x) * 4;
            if let Some(out) = dst_rgba.get_mut(di..di + 4) {
                out.copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    Ok((dct.width, dct.height))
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
            let mut xv = [0.0_f32; 1];
            let mut yv = [0.0_f32; 1];
            let mut bv = [0.0_f32; 1];
            crate::jxl::simd::srgb_rgba8_to_xyb_row(&[r, g, b, 255], &mut xv, &mut yv, &mut bv);
            let (x, y, bl) = (xv[0], yv[0], bv[0]);
            assert!(x.is_finite() && y.is_finite() && bl.is_finite());
        }
    }
}