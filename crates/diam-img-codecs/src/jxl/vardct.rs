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

//! JPEG XL VarDCT decoding (`LfGlobal`, `LfGroup`, `HfGlobal`, `PassGroup`, transforms, CfL, Gaborish, EPF, XYB -> sRGB, patches, splines, noise).

#[allow(clippy::wildcard_imports)]
use super::bitstream::*;
#[allow(clippy::wildcard_imports)]
use super::entropy::*;
#[allow(clippy::wildcard_imports)]
use super::modular::*;
use diam_img_core::DiamError;

/// Converts a JXL `XYB` triplet into clamped sRGB `RGBA8` (`alpha = 255`).
#[must_use]
pub fn xyb_to_rgba(x: f32, y: f32, b: f32) -> [u8; 4] {
    let r = (y + x).clamp(0.0, 1.0);
    let g = (y - x).clamp(0.0, 1.0);
    let bl = b.clamp(0.0, 1.0);
    [
        (r * 255.0) as u8,
        (g * 255.0) as u8,
        (bl * 255.0) as u8,
        255,
    ]
}

/// Fixed-point 8×8 inverse DCT for JXL VarDCT block reconstruction.
pub fn jxl_idct8x8(coeffs: &[i32; 64], out: &mut [i32; 64]) {
    const C: [[i32; 8]; 8] = [
        [256, 256, 256, 256, 256, 256, 256, 256],
        [355, 301, 201, 71, -71, -201, -301, -355],
        [334, 138, -138, -334, -334, -138, 138, 334],
        [301, -71, -355, -201, 201, 355, 71, -301],
        [256, -256, -256, 256, 256, -256, -256, 256],
        [201, -355, 71, 301, -301, -71, 355, -201],
        [138, -334, 334, -138, -138, 334, -334, 138],
        [71, -201, 301, -355, 355, -301, 201, -71],
    ];
    let mut tmp = [0i32; 64];
    for y in 0..8usize {
        for x in 0..8usize {
            let mut sum = 0i32;
            for u in 0..8usize {
                let cv = coeffs.get(y * 8 + u).copied().unwrap_or(0);
                let w = C.get(u).and_then(|r| r.get(x)).copied().unwrap_or(0);
                sum = sum.saturating_add(cv.saturating_mul(w));
            }
            if let Some(t) = tmp.get_mut(y * 8 + x) {
                *t = sum >> 8;
            }
        }
    }
    for x in 0..8usize {
        for y in 0..8usize {
            let mut sum = 0i32;
            for v in 0..8usize {
                let tv = tmp.get(v * 8 + x).copied().unwrap_or(0);
                let w = C.get(v).and_then(|r| r.get(y)).copied().unwrap_or(0);
                sum = sum.saturating_add(tv.saturating_mul(w));
            }
            if let Some(o) = out.get_mut(y * 8 + x) {
                *o = sum >> 11;
            }
        }
    }
}

/// Parsed ISO/IEC 18181-1 VarDCT `LfGlobal` section header.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(not(feature = "alloc"), derive(Copy))]
pub struct IsoJxlLfGlobal {
    /// Global scale / quantizer selector flag.
    pub all_default_quant: bool,
    /// `true` when `LfChannelDequantization` uses default weights.
    pub all_default_dequant: bool,
    /// Unscaled LF dequantization weights `[m_x_lf, m_y_lf, m_b_lf] / 128.0`.
    pub m_lf_unscaled: [f32; 3],
    /// Parsed `global_scale` (`1..=65536`).
    pub global_scale: u16,
    /// Parsed `quant_lf` (`1..=65536`).
    pub quant_dc: u16,
    /// CfL `colour_factor` divisor.
    pub colour_factor: u32,
    /// Decoded IEEE 754 `f16` `base_correlation_x` (`Y -> X` CfL factor).
    pub ytox: f32,
    /// Decoded IEEE 754 `f16` `base_correlation_b` (`Y -> B` CfL factor).
    pub ytob: f32,
    /// LF CfL X offset (`x_factor_lf - 128`).
    pub x_factor_lf: u8,
    /// LF CfL B offset (`b_factor_lf - 128`).
    pub b_factor_lf: u8,
    /// Number of block clusters from `HfBlockContext`.
    pub num_block_clusters: u32,
    /// `true` when `GlobalModular` carries a global `MaConfig`.
    pub use_global_tree: bool,
    /// Number of distributions in the global `MaConfig` (`0` if absent).
    pub global_ma_num_dists: usize,
    /// Parsed global `MaConfig` tree and payload decoder.
    pub(super) global_ma_config: Option<IsoJxlMaConfig>,
    /// Byte offset after `LfGlobal` parsing.
    pub next_byte_offset: usize,
}

/// Parses ISO/IEC 18181-1 `LfGlobal` (`LfChannelDequantization`, `Quantizer`, `HfBlockContext`,
/// `LfChannelCorrelation`, and `GlobalModular` `MaConfig`) with checked bounds.
pub(super) fn parse_iso_jxl_lf_global(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlLfGlobal, DiamError> {
    let all_default_dequant = br.read_bits(1)? == 1;
    let (m_x_lf, m_y_lf, m_b_lf) = if !all_default_dequant {
        let mx = f16_bits_to_f32(br.read_bits(16)? as u16);
        let my = f16_bits_to_f32(br.read_bits(16)? as u16);
        let mb = f16_bits_to_f32(br.read_bits(16)? as u16);
        (mx, my, mb)
    } else {
        (1.0_f32 / 32.0, 1.0_f32 / 4.0, 1.0_f32 / 2.0)
    };
    let global_scale = br.read_u32_var([11, 11, 12, 16], [1, 2049, 4097, 8193])? as u16;
    let quant_dc = br.read_u32_var([0, 5, 8, 16], [16, 1, 1, 1])? as u16;
    if global_scale == 0 || quant_dc == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let all_default_hf_ctx = br.read_bits(1)? == 1;
    let num_block_clusters = if all_default_hf_ctx {
        15u32
    } else {
        return Err(DiamError::UnsupportedFormat);
    };
    let all_default_corr = br.read_bits(1)? == 1;
    let (colour_factor, ytox, ytob, x_factor_lf, b_factor_lf) = if !all_default_corr {
        let cf = br.read_u32_var([0, 0, 8, 16], [84, 256, 2, 258])?;
        let base_correlation_x = br.read_bits(16)? as u16;
        let base_correlation_b = br.read_bits(16)? as u16;
        let xf = br.read_bits(8)? as u8;
        let bf = br.read_bits(8)? as u8;
        (
            cf.max(1),
            f16_bits_to_f32(base_correlation_x),
            f16_bits_to_f32(base_correlation_b),
            xf,
            bf,
        )
    } else {
        (84, 0.0, 1.0, 128, 128)
    };
    let use_global_tree = br.read_bits(1)? == 1;
    let global_ma_config = if use_global_tree {
        Some(parse_iso_jxl_ma_config(br)?)
    } else {
        None
    };
    let global_ma_num_dists = global_ma_config.as_ref().map_or(0, |m| m.num_dists);
    Ok(IsoJxlLfGlobal {
        all_default_quant: false,
        all_default_dequant,
        m_lf_unscaled: [m_x_lf / 128.0, m_y_lf / 128.0, m_b_lf / 128.0],
        global_scale,
        quant_dc,
        colour_factor,
        ytox,
        ytob,
        x_factor_lf,
        b_factor_lf,
        num_block_clusters,
        use_global_tree,
        global_ma_num_dists,
        global_ma_config,
        next_byte_offset: br.bit_pos / 8,
    })
}

#[cfg(feature = "alloc")]
pub(super) const ISO_JXL_DEFAULT_BLOCK_CTX_MAP: [u8; 39] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, // Y (13 order buckets)
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // X
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // B
];

#[cfg(feature = "alloc")]
pub(super) struct IsoJxlBlockContextMap {
    pub(super) lf_thresholds: [[i32; 16]; 3],
    pub(super) lf_thresh_len: [usize; 3],
    pub(super) qf_thresholds: [u32; 16],
    pub(super) qf_thresh_len: usize,
    pub(super) ctx_map: IsoModBuffer<u8, 64>,
    pub(super) num_block_clusters: usize,
}

#[cfg(feature = "alloc")]
impl IsoJxlBlockContextMap {
    pub(super) fn parse(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        let all_default = br.read_bits(1)? == 1;
        if all_default {
            let mut ctx_map = IsoModBuffer::<u8, 64>::new(39)?;
            for (i, &v) in ISO_JXL_DEFAULT_BLOCK_CTX_MAP.iter().enumerate() {
                if let Some(s) = ctx_map.get_mut(i) {
                    *s = v;
                }
            }
            return Ok(Self {
                lf_thresholds: [[0; 16]; 3],
                lf_thresh_len: [0; 3],
                qf_thresholds: [0; 16],
                qf_thresh_len: 0,
                ctx_map,
                num_block_clusters: 15,
            });
        }
        let mut lf_thresholds = [[0i32; 16]; 3];
        let mut lf_thresh_len = [0usize; 3];
        for c in 0..3usize {
            let len = br.read_bits(4)? as usize;
            if len > 15 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(ls) = lf_thresh_len.get_mut(c) {
                *ls = len;
            }
            for i in 0..len {
                let raw = br.read_u32_var([4, 8, 16, 32], [0, 0, 0, 0])?;
                if let Some(slot) = lf_thresholds.get_mut(c).and_then(|r| r.get_mut(i)) {
                    *slot = unpack_signed(raw);
                }
            }
        }
        let qf_thresh_len = br.read_bits(4)? as usize;
        if qf_thresh_len > 15 {
            return Err(DiamError::InvalidHeader);
        }
        let mut qf_thresholds = [0u32; 16];
        for i in 0..qf_thresh_len {
            let v = 1u32.saturating_add(br.read_u32_var([2, 3, 5, 8], [0, 4, 12, 44])?);
            if let Some(slot) = qf_thresholds.get_mut(i) {
                *slot = v;
            }
        }
        let bsize = 39usize
            .checked_mul(qf_thresh_len + 1)
            .and_then(|v| v.checked_mul(lf_thresh_len[0] + 1))
            .and_then(|v| v.checked_mul(lf_thresh_len[1] + 1))
            .and_then(|v| v.checked_mul(lf_thresh_len[2] + 1))
            .ok_or(DiamError::InvalidHeader)?;
        if bsize > 65536 {
            return Err(DiamError::UnsupportedFormat);
        }
        let mut ctx_map = IsoModBuffer::<u8, 64>::new(bsize)?;
        let num_block_clusters = if br.read_bits(1)? == 1 {
            // Simple context map.
            let nbits = br.read_bits(2)? as usize;
            let mut max_c = 0usize;
            for i in 0..bsize {
                let c = if nbits > 0 {
                    br.read_bits(nbits)? as usize
                } else {
                    0
                };
                if c > max_c {
                    max_c = c;
                }
                if let Some(s) = ctx_map.get_mut(i) {
                    *s = c as u8;
                }
            }
            max_c + 1
        } else {
            let use_mtf = br.read_bits(1)? == 1;
            let mut dec = IsoModDecoder::parse(br, 1)?;
            dec.begin(br)?;
            let mut max_c = 0usize;
            for i in 0..bsize {
                let c = dec.read_varint(br, 0)?;
                if c > 255 {
                    return Err(DiamError::InvalidHeader);
                }
                if usize::from(c as u8) > max_c {
                    max_c = usize::from(c as u8);
                }
                if let Some(s) = ctx_map.get_mut(i) {
                    *s = c as u8;
                }
            }
            dec.finalize()?;
            if use_mtf && let Some(slice) = ctx_map.get_mut(..bsize) {
                inverse_mtf_u8(slice);
            }
            max_c + 1
        };
        Ok(Self {
            lf_thresholds,
            lf_thresh_len,
            qf_thresholds,
            qf_thresh_len,
            ctx_map,
            num_block_clusters: num_block_clusters.max(1),
        })
    }

    pub(super) fn block_ctx(
        &self,
        order_id: usize,
        plane: usize,
        qf: u8,
        lf_dc: [i32; 3],
    ) -> usize {
        let mut lf_idx = 0usize;
        let mut lf_idx_mul = 1usize;
        for c in [0usize, 2, 1] {
            let len = self.lf_thresh_len.get(c).copied().unwrap_or(0);
            let val = lf_dc.get(c).copied().unwrap_or(0);
            let mut bucket = 0usize;
            for i in 0..len {
                if val
                    > self
                        .lf_thresholds
                        .get(c)
                        .and_then(|r| r.get(i))
                        .copied()
                        .unwrap_or(0)
                {
                    bucket += 1;
                }
            }
            lf_idx = lf_idx * (len + 1) + bucket;
            lf_idx_mul *= len + 1;
        }
        let mut qf_bucket = 0usize;
        for i in 0..self.qf_thresh_len {
            if u32::from(qf) > self.qf_thresholds.get(i).copied().unwrap_or(0) {
                qf_bucket += 1;
            }
        }
        let ch_idx = plane.min(2) * 13 + order_id.min(12);
        let hf_idx_mul = self.qf_thresh_len + 1;
        let idx = (ch_idx * hf_idx_mul + qf_bucket) * lf_idx_mul + lf_idx;
        usize::from(self.ctx_map.get(idx).copied().unwrap_or(0))
            .min(self.num_block_clusters.saturating_sub(1))
    }

    #[inline]
    pub(super) fn nonzero_ctx(
        nzeros_pred: u32,
        block_ctx: usize,
        num_block_clusters: usize,
    ) -> usize {
        let v = nzeros_pred.min(64) as usize;
        let bucket = if v < 8 { v } else { 4 + v / 2 };
        bucket * num_block_clusters + block_ctx
    }

    #[inline]
    pub(super) fn coeff_ctx(
        nzeros_rem: u32,
        ac_idx: usize,
        num_llf: usize,
        prev_nz: bool,
        block_ctx: usize,
        num_block_clusters: usize,
    ) -> usize {
        const COEFF_FREQ_CTX: [usize; 64] = [
            0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18,
            19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26,
            26, 26, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
        ];
        const COEFF_NUM_NONZERO_CTX: [usize; 64] = [
            0, 0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123, 152, 152, 152, 152, 152, 152,
            152, 152, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206,
            206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
            206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
        ];
        let log2_nb = num_llf.max(1).trailing_zeros() as usize;
        let k_s = ((num_llf + ac_idx) >> log2_nb).min(63);
        let nz_s =
            (((nzeros_rem as usize).saturating_add(num_llf.saturating_sub(1))) >> log2_nb).min(63);
        let freq = COEFF_FREQ_CTX.get(k_s).copied().unwrap_or(30);
        let nzb = COEFF_NUM_NONZERO_CTX.get(nz_s).copied().unwrap_or(206);
        let zd_ctx = ((nzb + freq) * 2 + usize::from(prev_nz)).min(457);
        37 * num_block_clusters + block_ctx * 458 + zd_ctx
    }
}

#[cfg(test)]
pub(super) const JXL_NAT8_ORDER: [(u8, u8); 64] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (0, 2),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
    (0, 4),
    (1, 3),
    (2, 2),
    (3, 1),
    (4, 0),
    (5, 0),
    (4, 1),
    (3, 2),
    (2, 3),
    (1, 4),
    (0, 5),
    (0, 6),
    (1, 5),
    (2, 4),
    (3, 3),
    (4, 2),
    (5, 1),
    (6, 0),
    (7, 0),
    (6, 1),
    (5, 2),
    (4, 3),
    (3, 4),
    (2, 5),
    (1, 6),
    (0, 7),
    (1, 7),
    (2, 6),
    (3, 5),
    (4, 4),
    (5, 3),
    (6, 2),
    (7, 1),
    (7, 2),
    (6, 3),
    (5, 4),
    (4, 5),
    (3, 6),
    (2, 7),
    (3, 7),
    (4, 6),
    (5, 5),
    (6, 4),
    (7, 3),
    (7, 4),
    (6, 5),
    (5, 6),
    (4, 7),
    (5, 7),
    (6, 6),
    (7, 5),
    (7, 6),
    (6, 7),
    (7, 7),
];

#[cfg(test)]
pub(super) fn decode_iso_jxl_ans_hf_group(
    br: &mut LsbBitReader<'_>,
    hist: &JxlAnsHistogram,
    cfg: HybridUintConfig,
    blocks: &mut [[[i32; 64]; 3]; 4],
) -> Result<u32, DiamError> {
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let mut state = br.read_bits(32)?;
    for bi in 0..4usize {
        for &c in &[1usize, 0usize, 2usize] {
            let nz_tok = hist.read_symbol(br, &mut state)?;
            let mut rem = cfg.decode_spec(nz_tok, br)?;
            if rem == 0 {
                continue;
            }
            for &(x, y) in JXL_NAT8_ORDER.iter().skip(1) {
                let u_tok = hist.read_symbol(br, &mut state)?;
                let u = cfg.decode_spec(u_tok, br)?;
                if u != 0 {
                    if let Some(slot) = blocks
                        .get_mut(bi)
                        .and_then(|b| b.get_mut(c))
                        .and_then(|pl| pl.get_mut(usize::from(y) * 8 + usize::from(x)))
                    {
                        *slot = unpack_signed(u);
                    }
                    rem -= 1;
                    if rem == 0 {
                        break;
                    }
                }
            }
        }
    }
    if state != 0x130000 {
        return Err(DiamError::InvalidHeader);
    }
    Ok(state)
}

pub(super) fn jxl_no_std_powf(base: f32, exp: f32) -> f32 {
    if base <= 0.0 || !base.is_finite() {
        return 0.0;
    }
    let bits = base.to_bits();
    let e = ((bits >> 23) as i32) - 127;
    let mant = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let y = (mant - 1.0) / (mant + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 / 7.0)));
    let z = (ln_m + (e as f32) * core::f32::consts::LN_2) * exp;
    let scaled = z * core::f32::consts::LOG2_E;
    let kf = (scaled + if scaled >= 0.0 { 0.5 } else { -0.5 }) as i32 as f32;
    let k = kf as i32;
    let r = z - kf * core::f32::consts::LN_2;
    let er = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r / 120.0))));
    er * f32::from_bits(((k + 127).clamp(1, 254) as u32) << 23)
}

#[cfg(test)]
pub(super) fn jxl_dct8_dequant_matrix(params: &[f32; 6]) -> [f32; 64] {
    let mult = |x: f32| if x > 0.0 { 1.0 + x } else { 1.0 / (1.0 - x) };
    let mut bands = [0.0_f32; 6];
    if let (Some(b0), Some(&p0)) = (bands.first_mut(), params.first()) {
        *b0 = p0;
    }
    for i in 1..6usize {
        let prev = bands.get(i - 1).copied().unwrap_or(1.0);
        let p = params.get(i).copied().unwrap_or(0.0);
        if let Some(slot) = bands.get_mut(i) {
            *slot = prev * mult(p);
        }
    }
    let mut out = [1.0_f32; 64];
    for y in 0..8usize {
        for x in 0..8usize {
            let dx = x as f32 / 7.0;
            let dy = y as f32 / 7.0;
            let mut g = dx * dx + dy * dy;
            if g > 0.0 {
                let mut r = f32::from_bits(0x1fbd_1df5 + (g.to_bits() >> 1));
                r = 0.5 * (r + g / r);
                r = 0.5 * (r + g / r);
                g = r;
            }
            let sp = g * 5.0 / (core::f32::consts::SQRT_2 + 1e-6);
            let si = (sp as usize).min(4);
            let fi = (sp - si as f32).clamp(0.0, 1.0);
            let a = bands.get(si).copied().unwrap_or(1.0);
            let b = bands.get(si + 1).copied().unwrap_or(a);
            let w = a * jxl_no_std_powf(b / a, fi);
            if let Some(slot) = out.get_mut(y * 8 + x) {
                *slot = if w > 0.0 { 1.0 / w } else { 1.0 };
            }
        }
    }
    out
}

pub(super) fn jxl_dct2_dequant_matrix(params: &[f32; 6]) -> [f32; 64] {
    let mut ret = [1.0_f32; 64];
    for (idx, &val) in params.iter().enumerate() {
        let dim = 1usize << (idx / 2);
        if idx % 2 == 0 {
            for y in 0..dim {
                for x in dim..(dim * 2) {
                    if let Some(s) = ret.get_mut(y * 8 + x) {
                        *s = val;
                    }
                    if let Some(s) = ret.get_mut(x * 8 + y) {
                        *s = val;
                    }
                }
            }
        } else {
            for y in dim..(dim * 2) {
                for x in dim..(dim * 2) {
                    if let Some(s) = ret.get_mut(y * 8 + x) {
                        *s = val;
                    }
                }
            }
        }
    }
    for v in &mut ret {
        *v = if *v > 0.0 { 1.0 / *v } else { 1.0 };
    }
    ret
}

pub(super) fn jxl_aux_idct2_f32(c: &mut [f32; 64], size: usize) {
    let h = size / 2;
    let mut s = [0.0_f32; 64];
    for y in 0..h {
        for x in 0..h {
            let c00 = c.get(y * 8 + x).copied().unwrap_or(0.0);
            let c01 = c.get(y * 8 + x + h).copied().unwrap_or(0.0);
            let c10 = c.get((y + h) * 8 + x).copied().unwrap_or(0.0);
            let c11 = c.get((y + h) * 8 + x + h).copied().unwrap_or(0.0);
            if let Some(d) = s.get_mut((2 * y) * 8 + (2 * x)) {
                *d = c00 + c01 + c10 + c11;
            }
            if let Some(d) = s.get_mut((2 * y) * 8 + (2 * x + 1)) {
                *d = c00 + c01 - c10 - c11;
            }
            if let Some(d) = s.get_mut((2 * y + 1) * 8 + (2 * x)) {
                *d = c00 - c01 + c10 - c11;
            }
            if let Some(d) = s.get_mut((2 * y + 1) * 8 + (2 * x + 1)) {
                *d = c00 - c01 - c10 + c11;
            }
        }
    }
    for y in 0..size {
        for x in 0..size {
            if let (Some(&sv), Some(dv)) = (s.get(y * 8 + x), c.get_mut(y * 8 + x)) {
                *dv = sv;
            }
        }
    }
}

pub(super) fn jxl_transform_dct2_f32(coeffs: &[f32; 64], out: &mut [f32; 64]) {
    *out = *coeffs;
    jxl_aux_idct2_f32(out, 2);
    jxl_aux_idct2_f32(out, 4);
    jxl_aux_idct2_f32(out, 8);
}

#[cfg(test)]
pub(super) fn jxl_dct8_inv_1d_f32(io: [f32; 8]) -> [f32; 8] {
    crate::jxl::simd::idct8_row8(io)
}

#[cfg(test)]
pub(super) fn jxl_idct8_f32(coeffs: &[f32; 64], out: &mut [f32; 64]) {
    let mut rows = [0.0_f32; 64];
    for y in 0..8usize {
        let r_in = [
            coeffs.get(y * 8).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 1).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 2).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 3).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 4).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 5).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 6).copied().unwrap_or(0.0),
            coeffs.get(y * 8 + 7).copied().unwrap_or(0.0),
        ];
        let r_out = jxl_dct8_inv_1d_f32(r_in);
        for (x, &v) in r_out.iter().enumerate() {
            if let Some(d) = rows.get_mut(y * 8 + x) {
                *d = v;
            }
        }
    }
    for x in 0..8usize {
        let c_in = [
            rows.get(x).copied().unwrap_or(0.0),
            rows.get(8 + x).copied().unwrap_or(0.0),
            rows.get(16 + x).copied().unwrap_or(0.0),
            rows.get(24 + x).copied().unwrap_or(0.0),
            rows.get(32 + x).copied().unwrap_or(0.0),
            rows.get(40 + x).copied().unwrap_or(0.0),
            rows.get(48 + x).copied().unwrap_or(0.0),
            rows.get(56 + x).copied().unwrap_or(0.0),
        ];
        let c_out = jxl_dct8_inv_1d_f32(c_in);
        for (y, &v) in c_out.iter().enumerate() {
            if let Some(d) = out.get_mut(y * 8 + x) {
                *d = v;
            }
        }
    }
}

/// Parsed ISO/IEC 18181-1 `HfGlobal` header subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoJxlHfGlobal {
    /// `true` when default dequantization matrices are used.
    pub all_default_dequant_matrices: bool,
    /// `true` when global order uses default scan order.
    pub default_global_order: bool,
    /// `true` when ANS coding is selected (`false` = prefix coding).
    pub use_ans: bool,
    /// Context map assigning each XYB plane to an ANS histogram cluster.
    pub ctx_map: [u8; 3],
    /// Number of decoded ANS histogram clusters (`1..=3`).
    pub num_histograms: usize,
    /// Per-cluster `HybridUintConfig` parameters.
    pub hybrid_cfgs: [HybridUintConfig; 3],
    /// Per-cluster ANS alias tables.
    pub tables: [[JxlAnsAliasEntry; 16]; 3],
    /// Full 256-entry ANS histogram parsed for single-cluster `HfPass`.
    pub(super) ans_hist: Option<JxlAnsHistogram>,
    /// Per-cluster canonical prefix-code tables (used when `!use_ans`).
    pub prefix_tables: [JxlPrefixTable; 3],
    /// Byte offset after `HfGlobal` header parsing.
    pub next_byte_offset: usize,
}

/// Parses `HfGlobal` (`stream_id = 2`, global order, and entropy coding mode flag).
pub(super) fn parse_iso_jxl_hf_global(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlHfGlobal, DiamError> {
    let start_bit = br.bit_pos;
    // Fast-path single-cluster HfGlobal (`ad_dqm=1, used_ord=0, lz=0, simp=1, nb=0`):
    // supports both 18-bit solid-probe prefix code and full ANS histogram (`log_alpha = 5 + u(2)`).
    if br.bit_pos + 13 <= br.data.len().saturating_mul(8) {
        let ad_dqm = br.read_bits(1)?;
        let used_ord = br.read_u32_var([0, 0, 0, 13], [0x5F, 0x13, 0x00, 0])?;
        let lz77 = br.read_bits(1)?;
        let simp = br.read_bits(1)?;
        let nbits = br.read_bits(2)?;
        let use_pref = br.read_bits(1)?;
        if ad_dqm == 1 && used_ord == 0 && lz77 == 0 && simp == 1 && nbits == 0 {
            if use_pref == 1 {
                let cfg = parse_jxl_integer_config(br, 15)?;
                let has_cnt = br.read_bits(1)?;
                if has_cnt == 0 {
                    return Ok(IsoJxlHfGlobal {
                        all_default_dequant_matrices: true,
                        default_global_order: true,
                        use_ans: false,
                        ctx_map: [0, 0, 0],
                        num_histograms: 1,
                        hybrid_cfgs: [cfg; 3],
                        tables: [[JxlAnsAliasEntry {
                            symbol: 0,
                            freq: 0,
                            offset: 0,
                        }; 16]; 3],
                        ans_hist: None,
                        prefix_tables: [JxlPrefixTable::constant_zero(); 3],
                        next_byte_offset: br.bit_pos / 8,
                    });
                }
                br.bit_pos -= 1;
                let ptable = read_iso_jxl_prefix_code(br)?;
                return Ok(IsoJxlHfGlobal {
                    all_default_dequant_matrices: true,
                    default_global_order: true,
                    use_ans: false,
                    ctx_map: [0, 0, 0],
                    num_histograms: 1,
                    hybrid_cfgs: [cfg; 3],
                    tables: [[JxlAnsAliasEntry {
                        symbol: 0,
                        freq: 0,
                        offset: 0,
                    }; 16]; 3],
                    ans_hist: None,
                    prefix_tables: [
                        ptable,
                        JxlPrefixTable::constant_zero(),
                        JxlPrefixTable::constant_zero(),
                    ],
                    next_byte_offset: br.bit_pos / 8,
                });
            } else {
                let log_alpha = 5 + br.read_bits(2)?;
                let cfg = parse_jxl_integer_config(br, log_alpha)?;
                let hist = JxlAnsHistogram::parse(br, log_alpha)?;
                return Ok(IsoJxlHfGlobal {
                    all_default_dequant_matrices: true,
                    default_global_order: true,
                    use_ans: true,
                    ctx_map: [0, 0, 0],
                    num_histograms: 1,
                    hybrid_cfgs: [cfg; 3],
                    tables: [[JxlAnsAliasEntry {
                        symbol: 0,
                        freq: 0,
                        offset: 0,
                    }; 16]; 3],
                    ans_hist: Some(hist),
                    prefix_tables: [JxlPrefixTable::constant_zero(); 3],
                    next_byte_offset: br.bit_pos / 8,
                });
            }
        }
    }
    br.bit_pos = start_bit;
    let all_default_dequant_matrices = br.read_bits(1)? == 1;
    let default_global_order = br.read_bits(1)? == 1;
    let use_ans = br.read_bits(1)? == 1;
    // ISO/IEC 18181-1 Section G.2: num_hf_presets selector, hf_pass used_orders,
    // context_map, per-cluster HybridUintConfig, and ANS or prefix histogram header.
    let _num_hf_presets = br.read_bits(2)? + 1;
    if !default_global_order {
        let _used_orders = br.read_bits(2)?;
    }
    let mut ctx_map = [0u8; 3];
    let n_hist = decode_iso_jxl_context_map(br, 3, &mut ctx_map)?.clamp(1, 3);
    for slot in &mut ctx_map {
        *slot = (*slot as usize).min(n_hist - 1) as u8;
    }
    let mut hybrid_cfgs = [HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    }; 3];
    let mut tables = [[JxlAnsAliasEntry {
        symbol: 0,
        freq: 0,
        offset: 0,
    }; 16]; 3];
    let mut prefix_tables = [JxlPrefixTable::constant_zero(); 3];
    if !use_ans {
        for i in 0..n_hist {
            let ptable = read_iso_jxl_prefix_code(br)?;
            if let Some(p_slot) = prefix_tables.get_mut(i) {
                *p_slot = ptable;
            }
            let mut freqs = [0u16; 16];
            let active = ptable.count.clamp(1, 16);
            let base = (4096 / active) as u16;
            let rem = 4096 % active;
            for j in 0..active {
                let sym = usize::from(ptable.symbols.get(j).copied().unwrap_or(0)).min(15);
                if let Some(slot) = freqs.get_mut(sym) {
                    *slot = slot.saturating_add(base + u16::from(j < rem));
                }
            }
            if let Some(tbl_slot) = tables.get_mut(i) {
                build_ans_alias_table(&freqs, tbl_slot)?;
            }
        }
        return Ok(IsoJxlHfGlobal {
            all_default_dequant_matrices,
            default_global_order,
            use_ans,
            ctx_map,
            num_histograms: n_hist,
            hybrid_cfgs,
            tables,
            ans_hist: None,
            prefix_tables,
            next_byte_offset: br.bit_pos / 8,
        });
    }
    // Dynamic alphabet_size via ISO/IEC 18181-1 VarUint (bounded to 2..=256).
    let alphabet_size = if br.read_bits(1)? == 0 {
        16usize
    } else {
        let log2_n = br.read_bits(3)? as usize + 1;
        ((1usize << log2_n) + (br.read_bits(log2_n)? as usize)).clamp(2, 256)
    };
    let log_alpha_size = ceil_log2_u32(alphabet_size as u32);
    let split_bits = ceil_log2_u32(log_alpha_size as u32 + 1).max(1);
    for i in 0..n_hist {
        let split_exp = br.read_bits(split_bits)? as u8;
        let msb_in_token = (br.read_bits(2)? as u8).min(split_exp);
        let lsb_in_token = (br.read_bits(2)? as u8).min(split_exp.saturating_sub(msb_in_token));
        if let Some(cfg_slot) = hybrid_cfgs.get_mut(i) {
            *cfg_slot = HybridUintConfig {
                split_exponent: split_exp.clamp(1, 8),
                msb_in_token,
                lsb_in_token,
            };
        }
        let mut dtbl = JxlAns4096Table::new();
        read_iso_jxl_histogram_dynamic(br, alphabet_size, &mut dtbl)?;
        let mut freqs = [0u16; 16];
        for &sym in &dtbl.symbols {
            if let Some(slot) = freqs.get_mut(usize::from(sym)) {
                *slot = slot.saturating_add(1);
            }
        }
        if let Some(tbl_slot) = tables.get_mut(i) {
            build_ans_alias_table(&freqs, tbl_slot)?;
        }
    }
    Ok(IsoJxlHfGlobal {
        all_default_dequant_matrices,
        default_global_order,
        use_ans,
        ctx_map,
        num_histograms: n_hist,
        hybrid_cfgs,
        tables,
        ans_hist: None,
        prefix_tables,
        next_byte_offset: br.bit_pos / 8,
    })
}

/// ISO/IEC 18181-1 `HybridUintConfig` token encoding parameters.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoJxlLfGroup {
    /// Decoded DC token count hint.
    pub dc_token: u32,
    /// `extra_precision` exponent (`0..=3`).
    pub extra_precision: u8,
    /// Number of varblocks in `HfMetadata`.
    pub nb_blocks: u8,
    /// Decoded `2×2×3` DC grid (`[plane][block_idx]`, planes `[X, Y, B]`).
    pub dc_grid: [[i32; 4]; 3],
    /// Decoded `2×2` `dct_select` transform types from `HfMetadata`.
    pub dct_select: [u8; 4],
    /// Decoded `2×2` `QuantField` values.
    pub quant_field: [u8; 4],
    /// Decoded HF CfL `x_from_y` tile correlation value.
    pub x_from_y: i32,
    /// Decoded HF CfL `b_from_y` tile correlation value.
    pub b_from_y: i32,
    /// Decoded `2×2` EPF sharpness values (`0..=7`).
    pub epf_sharpness: [u8; 4],
    /// Byte offset after `LfGroup` parsing.
    pub next_byte_offset: usize,
}

#[cfg(test)]
pub(super) fn parse_iso_jxl_lf_group(
    br: &mut LsbBitReader<'_>,
    lf: &IsoJxlLfGlobal,
) -> Result<IsoJxlLfGroup, DiamError> {
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let ma = lf
        .global_ma_config
        .as_ref()
        .ok_or(DiamError::UnsupportedFormat)?;
    let extra_precision = br.read_bits(2)? as u8;
    let lf_use_global = br.read_bits(1)? == 1;
    if !lf_use_global {
        return Err(DiamError::UnsupportedFormat);
    }
    let _lf_wp_default = br.read_bits(1)? == 1;
    let _lf_nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let mut dc_grid = [[0i32; 4]; 3];
    let mut dc_token = 0u32;
    // Channel order [1, 0, 2] corresponds to [Y, X, B].
    for (ch_idx, &plane_idx) in [1usize, 0usize, 2usize].iter().enumerate() {
        let (ctx, pred_id, offset, multiplier) = ma.eval(&[ch_idx as i32, 1, 0, 0]);
        let mut wp = JxlWpPredictor::new(2);
        let mut buf = [0i32; 4];
        for y in 0..2usize {
            for x in 0..2usize {
                let bi = y * 2 + x;
                let raw_v = ma.decoder.read_varint(br, usize::from(ctx))?;
                dc_token = dc_token.saturating_add(raw_v);
                let res = unpack_signed(raw_v)
                    .saturating_mul(multiplier as i32)
                    .saturating_add(offset);
                let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&buf, 2, x, y, pred_id, &wp);
                let val = res.saturating_add(pred);
                if let Some((p, sp)) = sc {
                    wp.record(p, sp, val);
                }
                if let Some(s) = buf.get_mut(bi) {
                    *s = val;
                }
                if let Some(slot) = dc_grid.get_mut(plane_idx).and_then(|r| r.get_mut(bi)) {
                    *slot = val;
                }
            }
        }
    }
    // HfMetadata (stream_id = 3), no trailing ZeroPadToByte.
    let nb_blocks = (1u32.saturating_add(br.read_bits(2)?)) as usize;
    let hm_use_global = br.read_bits(1)? == 1;
    if !hm_use_global {
        return Err(DiamError::UnsupportedFormat);
    }
    let _hm_wp_default = br.read_bits(1)? == 1;
    let _hm_nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    // ch 0: x_from_y (1x1), ch 1: b_from_y (1x1)
    let (xf_ctx, _, xf_off, xf_mul) = ma.eval(&[0, 3, 0, 0]);
    let x_from_y = unpack_signed(ma.decoder.read_varint(br, usize::from(xf_ctx))?)
        .saturating_mul(xf_mul as i32)
        .saturating_add(xf_off);
    let (bf_ctx, _, bf_off, bf_mul) = ma.eval(&[1, 3, 0, 0]);
    let b_from_y = unpack_signed(ma.decoder.read_varint(br, usize::from(bf_ctx))?)
        .saturating_mul(bf_mul as i32)
        .saturating_add(bf_off);
    // ch 2: block_info_raw (nb_blocks x 2)
    let (bi_ctx, bi_pred_id, bi_off, bi_mul) = ma.eval(&[2, 3, 0, 0]);
    let mut raw_bi = [0i32; 8];
    let mut dct_select = [0u8; 4];
    let mut quant_field = [1u8; 4];
    let mut bi_wp = JxlWpPredictor::new(nb_blocks);
    for y in 0..2usize {
        for x in 0..nb_blocks {
            let raw_v = ma.decoder.read_varint(br, usize::from(bi_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(bi_mul as i32)
                .saturating_add(bi_off);
            let (pred, sc) =
                jxl_modular_predict_2x2_to_4x2(&raw_bi, nb_blocks, x, y, bi_pred_id, &bi_wp);
            let val = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                bi_wp.record(p, sp, val);
            }
            if let Some(slot) = raw_bi.get_mut(y * nb_blocks + x) {
                *slot = val;
            }
            if y == 0
                && let Some(slot) = dct_select.get_mut(x)
            {
                *slot = val.clamp(0, 26) as u8;
            }
            if y == 1
                && let Some(slot) = quant_field.get_mut(x)
            {
                *slot = val.saturating_add(1).clamp(1, 255) as u8;
            }
        }
    }
    // ch 3: sharpness (2x2)
    let (sh_ctx, sh_pred_id, sh_off, sh_mul) = ma.eval(&[3, 3, 0, 0]);
    let mut sh_grid = [0i32; 4];
    let mut epf_sharpness = [0u8; 4];
    let mut sh_wp = JxlWpPredictor::new(2);
    for y in 0..2usize {
        for x in 0..2usize {
            let bi = y * 2 + x;
            let raw_v = ma.decoder.read_varint(br, usize::from(sh_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(sh_mul as i32)
                .saturating_add(sh_off);
            let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&sh_grid, 2, x, y, sh_pred_id, &sh_wp);
            let v = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                sh_wp.record(p, sp, v);
            }
            if let Some(s) = sh_grid.get_mut(bi) {
                *s = v;
            }
            if let Some(s) = epf_sharpness.get_mut(bi) {
                *s = v.clamp(0, 7) as u8;
            }
        }
    }
    Ok(IsoJxlLfGroup {
        dc_token,
        extra_precision,
        nb_blocks: nb_blocks as u8,
        dc_grid,
        dct_select,
        quant_field,
        x_from_y,
        b_from_y,
        epf_sharpness,
        next_byte_offset: br.bit_pos / 8,
    })
}

/// Parsed ISO/IEC 18181-1 `HfGroup` pass prefix range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoJxlHfGroup {
    /// Decoded AC token count hint.
    pub ac_token: u32,
    /// Byte offset after `HfGroup` prefix parsing.
    pub next_byte_offset: usize,
}

/// Parses a checked ISO/IEC 18181-1 `HfGroup` pass prefix using `HybridUintConfig`
/// and `build_ans_alias_table`.
#[cfg(test)]
pub(super) fn parse_iso_jxl_hf_group(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlHfGroup, DiamError> {
    let raw_tok = br.read_bits(4)?;
    let cfg = HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    };
    let ac_token = cfg.decode(raw_tok, br)?;
    let mut table = [JxlAnsAliasEntry {
        symbol: 0,
        freq: 0,
        offset: 0,
    }; 16];
    build_ans_alias_table(&[256u16; 16], &mut table)?;
    br.bit_pos = br.bit_pos.next_multiple_of(8);
    Ok(IsoJxlHfGroup {
        ac_token,
        next_byte_offset: br.bit_pos / 8,
    })
}

#[cfg(test)]
pub(super) fn decode_iso_jxl_block_coeffs(
    br: &mut LsbBitReader<'_>,
    dc_dequant: [i32; 3],
    hf_dequant: [i32; 3],
    out_coeffs: &mut [[i32; 64]; 3],
) -> Result<(), DiamError> {
    if dc_dequant.iter().any(|&d| d <= 0) || hf_dequant.iter().any(|&d| d <= 0) {
        return Err(DiamError::InvalidHeader);
    }
    let mut ctx_map = [0u8; 3];
    let _n_hist = decode_iso_jxl_context_map(br, 3, &mut ctx_map)?;
    let mut freqs = [0u16; 16];
    read_iso_jxl_histogram(br, &mut freqs)?;
    let mut table = [JxlAnsAliasEntry {
        symbol: 0,
        freq: 0,
        offset: 0,
    }; 16];
    build_ans_alias_table(&freqs, &mut table)?;
    let cfg = HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    };
    let mut state = br.read_bits(12)? as usize;
    for (p, plane) in out_coeffs.iter_mut().enumerate() {
        let dc_scale = dc_dequant.get(p).copied().unwrap_or(1);
        let hf_scale = hf_dequant.get(p).copied().unwrap_or(1);
        for (k, slot) in plane.iter_mut().enumerate() {
            let entry = table.get(state & 15).ok_or(DiamError::InvalidHeader)?;
            let sym = u32::from(entry.symbol);
            let mag = cfg.decode(sym, br)? as i32;
            let sign = br.read_bits(1)?;
            let val = if sign == 1 { mag.saturating_neg() } else { mag };
            let scale = if k == 0 { dc_scale } else { hf_scale };
            *slot = val.saturating_mul(scale);
            state = state
                .wrapping_mul(usize::from(entry.freq).max(1))
                .wrapping_add(usize::from(entry.offset));
        }
    }
    Ok(())
}

/// ISO/IEC 18181-1 natural/zigzag scan order for an `8×8` DCT block.
#[cfg(test)]
pub(super) const JXL_ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// ISO/IEC 18181-1 Section 9.3 frequency context mapping for the 63 AC coefficients.
#[cfg(test)]
pub(super) const JXL_COEFF_FREQ_CONTEXT: [u16; 63] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20,
    20, 21, 21, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27,
    27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
];

/// ISO/IEC 18181-1 Section 9.3 remaining-nonzero context mapping for the 63 AC coefficients.
#[cfg(test)]
pub(super) const JXL_COEFF_NUM_NONZERO_CONTEXT: [u16; 63] = [
    0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123, 152, 152, 152, 152, 152, 152, 152, 152, 180,
    180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206,
];

/// ISO/IEC 18181-1 Section 9.3 default 39-entry `HfBlockContext` map (15 clusters).
#[cfg(test)]
pub(super) const JXL_DEFAULT_BLOCK_CTX_MAP: [u8; 39] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, 7, 8, 9,
    9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
];

/// Decodes a `2×2` group of `8×8` VarDCT blocks sharing one context map, ANS histogram,
/// alias table, and initial 12-bit ANS state across all 4 blocks.
#[cfg(test)]
pub(super) fn decode_iso_jxl_group_coeffs(
    br: &mut LsbBitReader<'_>,
    hf: &IsoJxlHfGlobal,
    dc_dequant: [i32; 3],
    hf_dequant: [i32; 3],
    out_blocks: &mut [[[i32; 64]; 3]; 4],
) -> Result<(), DiamError> {
    if dc_dequant.iter().any(|&d| d <= 0) || hf_dequant.iter().any(|&d| d <= 0) {
        return Err(DiamError::InvalidHeader);
    }
    let n_hist = hf.num_histograms.clamp(1, 3);
    let mut tbl4096 = JxlAns4096Table::new();
    let total_bits = br.data.len().saturating_mul(8);
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let read_u16_be = |r: &mut LsbBitReader<'_>| -> Option<u16> {
        let byte_pos = r.bit_pos.div_ceil(8);
        let b0 = *r.data.get(byte_pos)?;
        let b1 = *r.data.get(byte_pos + 1)?;
        r.bit_pos = (byte_pos + 2) * 8;
        Some(u16::from_be_bytes([b0, b1]))
    };
    // DC coefficients are populated from `IsoJxlLfGroup::dc_grid` prior to AC decoding.
    // Prefix-coded (`!hf.use_ans`) streams do not carry a 32-bit rANS initial state.
    let mut state = if hf.use_ans {
        br.bit_pos = br.bit_pos.next_multiple_of(8);
        let ac_byte = br.bit_pos / 8;
        if let Some(&[a0, a1, a2, a3]) = br.data.get(ac_byte..ac_byte + 4) {
            br.bit_pos = (ac_byte + 4) * 8;
            u32::from_be_bytes([a0, a1, a2, a3])
        } else {
            0u32
        }
    } else {
        0u32
    };
    let mut nnz_grid = [[0usize; 4]; 3];
    'blocks: for (bi, block) in out_blocks.iter_mut().enumerate() {
        let bx = bi & 1;
        let by = bi >> 1;
        // ISO/IEC 18181-1 VarDCT channel order: Y (1), X (0), B (2).
        for &p in &[1usize, 0usize, 2usize] {
            let pred_nnz = match (bx, by) {
                (0, 0) => 0usize,
                (1, 0) => nnz_grid
                    .get(p)
                    .and_then(|r| r.first())
                    .copied()
                    .unwrap_or(0),
                (0, 1) => nnz_grid
                    .get(p)
                    .and_then(|r| r.first())
                    .copied()
                    .unwrap_or(0),
                _ => {
                    let left = nnz_grid.get(p).and_then(|r| r.get(2)).copied().unwrap_or(0);
                    let top = nnz_grid.get(p).and_then(|r| r.get(1)).copied().unwrap_or(0);
                    (top + left + 1) >> 1
                }
            };
            let ctx = (hf.ctx_map.get(p).copied().unwrap_or(0) as usize + (pred_nnz > 0) as usize)
                % n_hist;
            let table = hf.tables.get(ctx).ok_or(DiamError::InvalidHeader)?;
            let mut freqs16 = [0u16; 16];
            for (dst_f, entry) in freqs16.iter_mut().zip(table.iter()) {
                *dst_f = entry.freq;
            }
            tbl4096.build(&freqs16)?;
            let cfg = hf
                .hybrid_cfgs
                .get(ctx)
                .copied()
                .ok_or(DiamError::InvalidHeader)?;
            let plane = block.get_mut(p).ok_or(DiamError::InvalidHeader)?;
            // Zero-initialize the 63 AC entries before decoding num_nonzeros.
            if let Some(ac_slice) = plane.get_mut(1..) {
                ac_slice.fill(0);
            }
            if br.bit_pos >= total_bits {
                break 'blocks;
            }
            if hf.use_ans
                && state < (1u32 << 16)
                && let Some(refill) = read_u16_be(br)
            {
                state = (state << 16) | u32::from(refill);
            }
            let sym_nnz = if !hf.use_ans {
                let ptable = hf.prefix_tables.get(ctx).ok_or(DiamError::InvalidHeader)?;
                match ptable.decode_sym(br) {
                    Ok(v) => v,
                    Err(DiamError::UnexpectedEof) => break 'blocks,
                    Err(e) => return Err(e),
                }
            } else {
                let s_nnz = (state & 0x0FFF) as usize;
                let sym = u32::from(tbl4096.symbols.get(s_nnz).copied().unwrap_or(0)) & 15;
                let f_nnz = u32::from(tbl4096.freqs.get(s_nnz).copied().unwrap_or(1).max(1));
                let d_nnz = u32::from(tbl4096.offsets.get(s_nnz).copied().unwrap_or(0));
                state = (state >> 12).wrapping_mul(f_nnz).wrapping_add(d_nnz);
                sym
            };
            let num_nonzeros = (match cfg.decode(sym_nnz, br) {
                Ok(v) => v as usize,
                Err(DiamError::UnexpectedEof) => break 'blocks,
                Err(e) => return Err(e),
            })
            .min(63);
            if let Some(nnz_slot) = nnz_grid.get_mut(p).and_then(|r| r.get_mut(bi)) {
                *nnz_slot = num_nonzeros;
            }
            let hf_scale = hf_dequant.get(p).copied().unwrap_or(1);
            let block_ctx = usize::from(
                JXL_DEFAULT_BLOCK_CTX_MAP
                    .get((p * 13).min(38))
                    .copied()
                    .unwrap_or(0),
            );
            for k in 1..=num_nonzeros {
                let zz = JXL_ZIGZAG_8X8.get(k).copied().unwrap_or(k);
                let Some(slot) = plane.get_mut(zz) else {
                    break 'blocks;
                };
                if br.bit_pos >= total_bits {
                    break 'blocks;
                }
                let rem_nz = num_nonzeros.saturating_sub(k);
                let freq_ctx = usize::from(
                    JXL_COEFF_FREQ_CONTEXT
                        .get(k.saturating_sub(1))
                        .copied()
                        .unwrap_or(0),
                );
                let nz_ctx = usize::from(
                    JXL_COEFF_NUM_NONZERO_CONTEXT
                        .get(rem_nz)
                        .copied()
                        .unwrap_or(0),
                );
                let ac_ctx = (block_ctx + freq_ctx + nz_ctx) % n_hist;
                let sym = if !hf.use_ans {
                    let ptable = hf
                        .prefix_tables
                        .get(ac_ctx)
                        .ok_or(DiamError::InvalidHeader)?;
                    match ptable.decode_sym(br) {
                        Ok(v) => v,
                        Err(DiamError::UnexpectedEof) => break 'blocks,
                        Err(e) => return Err(e),
                    }
                } else {
                    if state < (1u32 << 16)
                        && let Some(refill) = read_u16_be(br)
                    {
                        state = (state << 16) | u32::from(refill);
                    }
                    let s = (state & 0x0FFF) as usize;
                    let sym_b = tbl4096.symbols.get(s).copied().unwrap_or(0);
                    let freq = u32::from(tbl4096.freqs.get(s).copied().unwrap_or(1).max(1));
                    let delta = u32::from(tbl4096.offsets.get(s).copied().unwrap_or(0));
                    state = (state >> 12).wrapping_mul(freq).wrapping_add(delta);
                    u32::from(sym_b) & 15
                };
                if sym == 0 {
                    *slot = 0;
                    continue;
                }
                if br.bit_pos >= total_bits {
                    break 'blocks;
                }
                let raw_v = match cfg.decode(sym, br) {
                    Ok(v) => v,
                    Err(DiamError::UnexpectedEof) => break 'blocks,
                    Err(e) => return Err(e),
                };
                let val = unpack_signed(raw_v);
                *slot = val.saturating_mul(hf_scale);
            }
        }
    }
    Ok(())
}

/// Applies checked Q8 Chroma-from-Luma (`XfromY` / `BfromY`) scaling to one `8×8` XYB block.
#[cfg(test)]
pub(super) fn apply_iso_jxl_cfl_8x8(
    coeffs: &mut [[i32; 64]; 3],
    x_from_y_q8: i32,
    b_from_y_q8: i32,
) {
    let mut y_vals = [0i32; 64];
    if let Some(y_plane) = coeffs.get(1) {
        y_vals = *y_plane;
    }
    if let Some(x_plane) = coeffs.get_mut(0) {
        for (dst, &y) in x_plane.iter_mut().zip(y_vals.iter()) {
            let delta = (i64::from(y).saturating_mul(i64::from(x_from_y_q8)) >> 8)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            *dst = dst.saturating_add(delta);
        }
    }
    if let Some(b_plane) = coeffs.get_mut(2) {
        for (dst, &y) in b_plane.iter_mut().zip(y_vals.iter()) {
            let delta = (i64::from(y).saturating_mul(i64::from(b_from_y_q8)) >> 8)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            *dst = dst.saturating_add(delta);
        }
    }
}

/// Applies CfL and `jxl_idct8x8` across a `2×2` grid of `8×8` blocks to reconstruct
/// a `16×16` XYB image.
#[cfg(test)]
pub(super) fn reconstruct_iso_jxl_16x16_xyb(
    blocks: &mut [[[i32; 64]; 3]; 4],
    x_from_y_q8: i32,
    b_from_y_q8: i32,
    out_xyb: &mut [[i32; 256]; 3],
) -> Result<(), DiamError> {
    for (bi, block) in blocks.iter_mut().enumerate() {
        apply_iso_jxl_cfl_8x8(block, x_from_y_q8, b_from_y_q8);
        let bx = (bi & 1) * 8;
        let by = (bi >> 1) * 8;
        for (p, plane_coeffs) in block.iter().enumerate() {
            let mut spatial = [0i32; 64];
            jxl_idct8x8(plane_coeffs, &mut spatial);
            let out_plane = out_xyb.get_mut(p).ok_or(DiamError::InvalidHeader)?;
            for row in 0..8usize {
                for col in 0..8usize {
                    let src_idx = row * 8 + col;
                    let dst_idx = (by + row) * 16 + (bx + col);
                    let v = spatial.get(src_idx).copied().unwrap_or(0);
                    let slot = out_plane.get_mut(dst_idx).ok_or(DiamError::InvalidHeader)?;
                    *slot = v;
                }
            }
        }
    }
    Ok(())
}

/// Converts a `16×16` floating-point XYB image into clamped `RGBA8` bytes using
/// checked opsin-inverse and `#![no_std]` sRGB transfer-curve arithmetic.
pub(crate) fn jxl_powi_0_8(exp: i32) -> f32 {
    let mut r = 1.0_f32;
    let base = if exp >= 0 { 0.8_f32 } else { 1.0_f32 / 0.8_f32 };
    for _ in 0..exp.unsigned_abs() {
        r *= base;
    }
    r
}

pub(super) fn jxl_mirror(mut offset: isize, len: usize) -> usize {
    loop {
        if offset < 0 {
            offset = -(offset + 1);
        } else if (offset as usize) >= len {
            offset = (-(offset + 1)).wrapping_add_unsigned(len * 2);
        } else {
            return offset as usize;
        }
    }
}

#[cfg(test)]
pub(super) fn jxl_apply_gabor_16x16(xyb: &mut [[f32; 256]; 3], weights: [[f32; 2]; 3]) {
    let get_px = |plane: &[f32; 256], x: usize, y: usize| -> f32 {
        plane.get(y * 16 + x).copied().unwrap_or(0.0)
    };
    for c in 0..3usize {
        let Some(plane) = xyb.get(c) else { continue };
        let [w0, w1] = weights.get(c).copied().unwrap_or([0.0, 0.0]);
        let global_weight = (1.0_f32 + w0 * 4.0 + w1 * 4.0).recip();
        let mut out = [0.0_f32; 256];
        for y in 0..16usize {
            let yt = if y == 0 { 0 } else { y - 1 };
            let yb = if y == 15 { 15 } else { y + 1 };
            for x in 0..16usize {
                let xl = if x == 0 { 0 } else { x - 1 };
                let xr = if x == 15 { 15 } else { x + 1 };
                let c1 = get_px(plane, x, y);
                let val = if y == 0 || y == 15 {
                    let ya = if y == 0 { 1 } else { 14 };
                    let a1 = get_px(plane, x, ya);
                    if x == 0 || x == 15 {
                        let xo = if x == 0 { 1 } else { 14 };
                        let a0 = get_px(plane, xo, ya);
                        let c0 = get_px(plane, xo, y);
                        (c1 * (1.0 + 2.0 * w0 + w1) + (a1 + c0) * (w0 + w1) + a0 * w1)
                            * global_weight
                    } else {
                        let a0 = get_px(plane, x - 1, ya);
                        let a2 = get_px(plane, x + 1, ya);
                        let c0 = get_px(plane, x - 1, y);
                        let c2 = get_px(plane, x + 1, y);
                        (c1 + (a1 + c0 + c1 + c2) * w0 + (a0 + a2 + c0 + c2) * w1) * global_weight
                    }
                } else {
                    let t1 = get_px(plane, x, yt);
                    let b1 = get_px(plane, x, yb);
                    let c0 = get_px(plane, xl, y);
                    let c2 = get_px(plane, xr, y);
                    let t0 = get_px(plane, xl, yt);
                    let t2 = get_px(plane, xr, yt);
                    let b0 = get_px(plane, xl, yb);
                    let b2 = get_px(plane, xr, yb);
                    let sum_side = t1 + c0 + c2 + b1;
                    let sum_diag = t0 + t2 + b0 + b2;
                    (c1 + sum_side * w0 + sum_diag * w1) * global_weight
                };
                if let Some(d) = out.get_mut(y * 16 + x) {
                    *d = val;
                }
            }
        }
        if let Some(dst) = xyb.get_mut(c) {
            *dst = out;
        }
    }
}

#[cfg(test)]
pub(super) fn jxl_epf_step_16x16(
    src: &[[f32; 256]; 3],
    dst: &mut [[f32; 256]; 3],
    epf_sigma: &[f32; 4],
    fh: &IsoJxlFrameHeader,
    step: usize,
) {
    const K1: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    const K2: [(isize, isize); 12] = [
        (0, -2),
        (-1, -1),
        (0, -1),
        (1, -1),
        (-2, 0),
        (-1, 0),
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (0, 2),
    ];
    const D0: [(isize, isize); 5] = [(0, -1), (1, 0), (0, 0), (-1, 0), (0, 1)];
    const D1: [(isize, isize); 5] = [(0, -1), (0, 0), (0, 1), (-1, 0), (1, 0)];
    const D2: [(isize, isize); 1] = [(0, 0)];
    let kernel: &[(isize, isize)] = if step == 0 { &K2 } else { &K1 };
    let dist_offsets: &[(isize, isize)] = match step {
        0 => &D0,
        1 => &D1,
        _ => &D2,
    };
    let step_mul = match step {
        0 => fh.epf_sigma_pass0_scale,
        2 => fh.epf_sigma_pass2_scale,
        _ => 1.0_f32,
    };
    let border_sad_mul = fh.epf_sigma_border_sad_mul;
    let channel_scale = fh.epf_channel_scale;
    let k_neg = 6.6_f32 * (core::f32::consts::FRAC_1_SQRT_2 - 1.0_f32);
    let get_m = |c: usize, x: isize, y: isize| -> f32 {
        let mx = jxl_mirror(x, 16);
        let my = jxl_mirror(y, 16);
        src.get(c)
            .and_then(|p| p.get(my * 16 + mx))
            .copied()
            .unwrap_or(0.0)
    };
    for y in 0..16usize {
        let is_y_border = (y + 1) & 0b110 == 0;
        for x in 0..16usize {
            let bi = (y / 8) * 2 + (x / 8);
            let sigma_val = epf_sigma.get(bi).copied().unwrap_or(0.0);
            if sigma_val < 0.3_f32 {
                for c in 0..3usize {
                    let v = src
                        .get(c)
                        .and_then(|p| p.get(y * 16 + x))
                        .copied()
                        .unwrap_or(0.0);
                    if let Some(d) = dst.get_mut(c).and_then(|p| p.get_mut(y * 16 + x)) {
                        *d = v;
                    }
                }
                continue;
            }
            let xm = x & 7;
            let sm = if is_y_border || xm == 0 || xm == 7 {
                step_mul * border_sad_mul
            } else {
                step_mul
            };
            let neg_inv_sigma = k_neg / sigma_val * sm;
            let mut sum_w = 1.0_f32;
            let mut sum_c = [
                src.first()
                    .and_then(|p| p.get(y * 16 + x))
                    .copied()
                    .unwrap_or(0.0),
                src.get(1)
                    .and_then(|p| p.get(y * 16 + x))
                    .copied()
                    .unwrap_or(0.0),
                src.get(2)
                    .and_then(|p| p.get(y * 16 + x))
                    .copied()
                    .unwrap_or(0.0),
            ];
            for &(kx, ky) in kernel {
                let mut dist = 0.0_f32;
                for c in 0..3usize {
                    let scale = channel_scale.get(c).copied().unwrap_or(0.0);
                    let mut acc = 0.0_f32;
                    for &(ix, iy) in dist_offsets {
                        let a = get_m(c, x as isize + kx + ix, y as isize + ky + iy);
                        let b = get_m(c, x as isize + ix, y as isize + iy);
                        acc += (a - b).abs();
                    }
                    dist += scale * acc;
                }
                let mut sum_w_v = [sum_w; 8];
                let mut acc_v = [[sum_c[0]; 8], [sum_c[1]; 8], [sum_c[2]; 8]];
                let mut nb_v = [[0.0_f32; 8]; 3];
                for c in 0..3usize {
                    if let Some(plane) = nb_v.get_mut(c) {
                        *plane = [get_m(c, x as isize + kx, y as isize + ky); 8];
                    }
                }
                crate::jxl::simd::epf_step_x8(
                    nb_v,
                    [dist; 8],
                    [neg_inv_sigma; 8],
                    &mut sum_w_v,
                    &mut acc_v,
                );
                sum_w = sum_w_v[0];
                sum_c = [acc_v[0][0], acc_v[1][0], acc_v[2][0]];
            }
            for (c, &s) in sum_c.iter().enumerate() {
                if let Some(d) = dst.get_mut(c).and_then(|p| p.get_mut(y * 16 + x)) {
                    *d = s / sum_w;
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) fn jxl_apply_epf_16x16(
    xyb: &mut [[f32; 256]; 3],
    epf_sigma: &[f32; 4],
    fh: &IsoJxlFrameHeader,
) {
    let mut scratch = [[0.0_f32; 256]; 3];
    if fh.epf_iters == 3 {
        jxl_epf_step_16x16(xyb, &mut scratch, epf_sigma, fh, 0);
        *xyb = scratch;
    }
    jxl_epf_step_16x16(xyb, &mut scratch, epf_sigma, fh, 1);
    *xyb = scratch;
    if fh.epf_iters >= 2 {
        jxl_epf_step_16x16(xyb, &mut scratch, epf_sigma, fh, 2);
        *xyb = scratch;
    }
}

pub(super) fn iso_jxl_xyb_f32_to_rgba8(
    xyb: &[[f32; 256]; 3],
    dst: &mut [u8],
) -> Result<(), DiamError> {
    if dst.len() < 16 * 16 * 4 {
        return Err(DiamError::InvalidHeader);
    }
    let (Some(px), Some(py), Some(pb)) = (xyb.first(), xyb.get(1), xyb.get(2)) else {
        return Err(DiamError::InvalidHeader);
    };
    let mut i = 0usize;
    while i + 8 <= 256 {
        let mut x8 = [0.0_f32; 8];
        let mut y8 = [0.0_f32; 8];
        let mut b8 = [0.0_f32; 8];
        for k in 0..8usize {
            if let Some(v) = x8.get_mut(k) {
                *v = px.get(i + k).copied().unwrap_or(0.0);
            }
            if let Some(v) = y8.get_mut(k) {
                *v = py.get(i + k).copied().unwrap_or(0.0);
            }
            if let Some(v) = b8.get_mut(k) {
                *v = pb.get(i + k).copied().unwrap_or(0.0);
            }
        }
        let rgba8 = crate::jxl::simd::xyb_to_srgb_rgba8_x8(x8, y8, b8);
        for (k, px4) in rgba8.iter().enumerate() {
            let off = (i + k) * 4;
            let out = dst.get_mut(off..off + 4).ok_or(DiamError::InvalidHeader)?;
            if let [o0, o1, o2, o3] = out {
                *o0 = px4[0];
                *o1 = px4[1];
                *o2 = px4[2];
                *o3 = px4[3];
            }
        }
        i += 8;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn iso_jxl_xyb_to_rgba8(xyb: &[[i32; 256]; 3], dst: &mut [u8]) -> Result<(), DiamError> {
    let mut xyb_f = [[0.0_f32; 256]; 3];
    for p in 0..3usize {
        if let (Some(src), Some(out)) = (xyb.get(p), xyb_f.get_mut(p)) {
            for (d, &s) in out.iter_mut().zip(src.iter()) {
                *d = s as f32 / 1024.0;
            }
        }
    }
    iso_jxl_xyb_f32_to_rgba8(&xyb_f, dst)
}

pub(super) fn decode_iso_jxl_vardct_with_alpha(
    br: &mut LsbBitReader<'_>,
    width: u32,
    height: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    dst: &mut super::JxlPixelDst<'_>,
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    if wi == 0 || hi == 0 || wi > ISO_MAX_DIM || hi > ISO_MAX_DIM {
        return Err(DiamError::UnsupportedFormat);
    }
    let all_default_dequant = br.read_bits(1)? == 1;
    let (m_x_lf, m_y_lf, m_b_lf) = if !all_default_dequant {
        (
            f16_bits_to_f32(br.read_bits(16)? as u16),
            f16_bits_to_f32(br.read_bits(16)? as u16),
            f16_bits_to_f32(br.read_bits(16)? as u16),
        )
    } else {
        (1.0_f32 / 32.0, 1.0_f32 / 4.0, 1.0_f32 / 2.0)
    };
    let global_scale = br.read_u32_var([11, 11, 12, 16], [1, 2049, 4097, 8193])? as u16;
    let quant_dc = br.read_u32_var([0, 5, 8, 16], [16, 1, 1, 1])? as u16;
    if global_scale == 0 || quant_dc == 0 {
        return Err(DiamError::InvalidHeader);
    }
    if br.read_bits(1)? != 1 {
        return Err(DiamError::UnsupportedFormat);
    }
    let all_default_corr = br.read_bits(1)? == 1;
    let (colour_factor, ytox, ytob, x_factor_lf, b_factor_lf) = if !all_default_corr {
        let cf = br.read_u32_var([0, 0, 8, 16], [84, 256, 2, 258])?;
        let bx = br.read_bits(16)? as u16;
        let bb = br.read_bits(16)? as u16;
        let xf = br.read_bits(8)? as u8;
        let bf = br.read_bits(8)? as u8;
        (cf.max(1), f16_bits_to_f32(bx), f16_bits_to_f32(bb), xf, bf)
    } else {
        (84, 0.0, 1.0, 128, 128)
    };
    let use_global_tree = br.read_bits(1)? == 1;
    let mut global_ma = if use_global_tree {
        Some(IsoModMaConfig::parse(br)?)
    } else {
        None
    };
    // Decode extra channels stored in GlobalModular.
    let mut dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
    for i in 0..meta.num_extra {
        let shift = meta.ec_dim_shift.get(i).copied().unwrap_or(0);
        let ew = (wi + (1usize << shift) - 1) >> shift;
        let eh = (hi + (1usize << shift) - 1) >> shift;
        if let Some(d) = dims.get_mut(i) {
            *d = (ew, eh);
        }
    }
    let mut arena = IsoModArena::new();
    let (mod_chs, mod_num_ch) = {
        let mut local_ma: Option<IsoModMaConfig>;
        let use_g = br.read_bits(1)? == 1;
        let wp_params = parse_iso_wp_params(br)?;
        let nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])? as usize;
        if nb_transforms > 0 {
            return Err(DiamError::UnsupportedFormat);
        }
        let ma = if use_g {
            global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        } else {
            local_ma = Some(IsoModMaConfig::parse(br)?);
            local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        };
        let mut chs = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
        for i in 0..meta.num_extra {
            let (ew, eh) = dims.get(i).copied().unwrap_or((wi, hi));
            let off = arena.alloc(ew.checked_mul(eh).ok_or(DiamError::InvalidHeader)?)?;
            if let Some(s) = chs.get_mut(i) {
                *s = IsoModChannelInfo {
                    width: ew,
                    height: eh,
                    hshift: 0,
                    vshift: 0,
                    offset: off,
                };
            }
        }
        ma.decoder.begin(br)?;
        let ch_slice = chs.get(..meta.num_extra).ok_or(DiamError::InvalidHeader)?;
        for i in 0..meta.num_extra {
            decode_iso_mod_channel(br, ma, &mut arena, ch_slice, i, 0, wp_params)?;
        }
        ma.decoder.finalize()?;
        (chs, meta.num_extra)
    };
    let mut saved_alpha = [255u8; ISO_MAX_DIM * ISO_MAX_DIM];
    if let Some(ai) = meta.alpha_index
        && ai < mod_num_ch
        && let Some(ac) = mod_chs.get(ai).copied()
    {
        let alpha_bps = meta.ec_bits_per_sample.get(ai).copied().unwrap_or(8);
        for y in 0..hi {
            for x in 0..wi {
                let ax = x.min(ac.width.saturating_sub(1));
                let ay = y.min(ac.height.saturating_sub(1));
                let av = mod_sample_to_u8(
                    arena
                        .data
                        .get(ac.offset + ay * ac.width + ax)
                        .copied()
                        .unwrap_or(0),
                    alpha_bps,
                );
                if let Some(s) = saved_alpha.get_mut(y * wi + x) {
                    *s = av;
                }
            }
        }
    }
    let bw = wi.div_ceil(8);
    let bh = hi.div_ceil(8);
    let num_blocks = bw * bh;
    if num_blocks > 4 || wi != 16 || hi != 16 {
        return Err(DiamError::UnsupportedFormat);
    }
    let extra_precision = br.read_bits(2)? as u8;
    let lf_use_global = br.read_bits(1)? == 1;
    let mut lf_local_ma: Option<IsoModMaConfig>;
    let _lf_wp = parse_iso_wp_params(br)?;
    let _lf_nb_tr = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let mut dc_grid = [[0i32; 4]; 3];
    {
        let ma = if lf_use_global {
            global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        } else {
            lf_local_ma = Some(IsoModMaConfig::parse(br)?);
            lf_local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
        };
        let mut dc_chs = [IsoModChannelInfo::default(); 3];
        for (i, ch) in dc_chs.iter_mut().enumerate() {
            *ch = IsoModChannelInfo {
                width: 2,
                height: 2,
                hshift: 0,
                vshift: 0,
                offset: i * 4,
            };
        }
        arena.used = 0;
        let _ = arena.alloc(12)?;
        ma.decoder.begin(br)?;
        for (ch_idx, &plane_idx) in [1usize, 0, 2].iter().enumerate() {
            decode_iso_mod_channel(
                br,
                ma,
                &mut arena,
                &dc_chs,
                ch_idx,
                1,
                IsoWpParams::default(),
            )?;
            for bi in 0..4usize {
                if let Some(s) = dc_grid.get_mut(plane_idx).and_then(|r| r.get_mut(bi)) {
                    *s = arena.data.get(ch_idx * 4 + bi).copied().unwrap_or(0);
                }
            }
        }
        ma.decoder.finalize()?;
    }
    let precision_scale = 1i32 << (9 - extra_precision.min(3));
    let scale_inv = u64::from(global_scale.max(1)) * u64::from(quant_dc.max(1));
    let dc_step = [
        ((m_x_lf * 128.0 / 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_y_lf * 128.0 / 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_b_lf * 128.0 / 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
    ];
    let kx_lf = ytox + ((i32::from(x_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    let kb_lf = ytob + ((i32::from(b_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    let mut xyb_f = [[0.0_f32; 256]; 3];
    for bi in 0..4usize {
        let dy = dc_grid.get(1).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[1];
        let dx = dc_grid
            .first()
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0) as f32
            * dc_step[0]
            + kx_lf * dy;
        let db = dc_grid.get(2).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[2]
            + kb_lf * dy;
        let bx = (bi & 1) * 8;
        let by = (bi >> 1) * 8;
        for row in 0..8usize {
            for col in 0..8usize {
                let dst_idx = (by + row) * 16 + (bx + col);
                if let Some(s) = xyb_f.get_mut(0).and_then(|p| p.get_mut(dst_idx)) {
                    *s = dx;
                }
                if let Some(s) = xyb_f.get_mut(1).and_then(|p| p.get_mut(dst_idx)) {
                    *s = dy;
                }
                if let Some(s) = xyb_f.get_mut(2).and_then(|p| p.get_mut(dst_idx)) {
                    *s = db;
                }
            }
        }
    }
    let _ = fh;
    match dst {
        super::JxlPixelDst::Rgba8(dst_rgba) => {
            iso_jxl_xyb_f32_to_rgba8(&xyb_f, dst_rgba)?;
            if meta.alpha_index.is_some() {
                for i in 0..(wi * hi) {
                    if let Some(dst_a) = dst_rgba.get_mut(i * 4 + 3) {
                        *dst_a = saved_alpha.get(i).copied().unwrap_or(255);
                    }
                }
            }
        }
        super::JxlPixelDst::Rgba16(dst_rgba16) => {
            for y in 0..hi {
                let row_start = y * 16;
                let row_end = row_start + wi;
                let dst_start = y * wi * 4;
                let dst_end = dst_start + wi * 4;
                if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                    xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                    dst_rgba16.get_mut(dst_start..dst_end),
                ) {
                    crate::jxl::simd::xyb_to_color_rgba16_row(
                        rx,
                        ry,
                        rb,
                        &meta.colour_encoding,
                        dst_row,
                    );
                }
            }
            if meta.alpha_index.is_some() {
                for i in 0..(wi * hi) {
                    if let Some(dst_a) = dst_rgba16.get_mut(i * 4 + 3) {
                        let a8 = saved_alpha.get(i).copied().unwrap_or(255);
                        *dst_a = u16::from(a8) * 257;
                    }
                }
            }
        }
        super::JxlPixelDst::RgbaF32(dst_f32) => {
            for y in 0..hi {
                let row_start = y * 16;
                let row_end = row_start + wi;
                let dst_start = y * wi * 4;
                let dst_end = dst_start + wi * 4;
                if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                    xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                    dst_f32.get_mut(dst_start..dst_end),
                ) {
                    crate::jxl::simd::xyb_to_color_rgba_f32_row(
                        rx,
                        ry,
                        rb,
                        &meta.colour_encoding,
                        dst_row,
                    );
                }
            }
            if meta.alpha_index.is_some() {
                for i in 0..(wi * hi) {
                    if let Some(dst_a) = dst_f32.get_mut(i * 4 + 3) {
                        let a8 = saved_alpha.get(i).copied().unwrap_or(255);
                        *dst_a = f32::from(a8) * (1.0 / 255.0);
                    }
                }
            }
        }
    }
    Ok((width, height))
}

pub(super) const JXL_SEC_HALF_4: [f32; 2] = [0.541_196_1, 1.306_563];
pub(super) const JXL_SEC_HALF_8: [f32; 4] = [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_6];
pub(super) const JXL_SEC_HALF_16: [f32; 8] = [
    0.502_419_3,
    0.522_498_6,
    0.566_944_06,
    0.646_821_8,
    0.788_154_6,
    1.060_677_6,
    1.722_447_1,
    5.101_148_6,
];
pub(super) const JXL_SEC_HALF_32: [f32; 16] = [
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
pub(super) const JXL_SEC_HALF_64: [f32; 32] = [
    0.500_150_6,
    0.501_358_5,
    0.503_788_7,
    0.507_471_2,
    0.512_451_5,
    0.518_792_7,
    0.526_577_3,
    0.535_909_8,
    0.546_920_4,
    0.559_769_8,
    0.574_655_2,
    0.591_818_5,
    0.611_557_3,
    0.634_238_9,
    0.660_319_8,
    0.690_372_1,
    0.725_120_5,
    0.765_494_2,
    0.812_702_1,
    0.868_344_7,
    0.934_583_6,
    1.014_408,
    1.112_072,
    1.233_833,
    1.389_294,
    1.593_972,
    1.874_676,
    2.282_05,
    2.924_628,
    4.084_611,
    6.796_751,
    20.373_88,
];
pub(super) const JXL_SEC_HALF_128: [f32; 64] = [
    0.500_037_7,
    0.500_339,
    0.500_942_7,
    0.501_850_5,
    0.503_065_2,
    0.504_590_4,
    0.506_431,
    0.508_592_4,
    0.511_081_6,
    0.513_906_3,
    0.517_075_7,
    0.520_599_9,
    0.524_490_5,
    0.528_760_7,
    0.533_424_9,
    0.538_499_4,
    0.544_002_2,
    0.549_953_4,
    0.556_375,
    0.563_291_7,
    0.570_730_6,
    0.578_721_9,
    0.587_298_9,
    0.596_498_8,
    0.606_362_5,
    0.616_935_7,
    0.628_269_4,
    0.640_420_3,
    0.653_451_9,
    0.667_435_2,
    0.682_450_1,
    0.698_586_7,
    0.715_946_5,
    0.734_644_8,
    0.754_812_9,
    0.776_600_7,
    0.800_179_9,
    0.825_748_8,
    0.853_536_8,
    0.883_811,
    0.916_884_4,
    0.953_125_9,
    0.992_973,
    1.036_949,
    1.085_685,
    1.139_949,
    1.200_683,
    1.269_061,
    1.346_558,
    1.435_055,
    1.536_994,
    1.655_597,
    1.795_205,
    1.961_818,
    2.163_958,
    2.414_16,
    2.731_645,
    3.147_462,
    3.715_243,
    4.536_291,
    5.827_688,
    8.153_849,
    13.584_29,
    40.744_69,
];
pub(super) const JXL_SEC_HALF_256: [f32; 128] = [
    0.500_009_4,
    0.500_084_7,
    0.500_235_4,
    0.500_461_6,
    0.500_763_4,
    0.501_141_1,
    0.501_594_9,
    0.502_125_3,
    0.502_732_6,
    0.503_417_2,
    0.504_179_8,
    0.505_020_8,
    0.505_941,
    0.506_941,
    0.508_021_6,
    0.509_183_7,
    0.510_428_2,
    0.511_756,
    0.513_168_2,
    0.514_666,
    0.516_250_5,
    0.517_923,
    0.519_684_9,
    0.521_537_7,
    0.523_482_8,
    0.525_522,
    0.527_656_8,
    0.529_889_2,
    0.532_221_1,
    0.534_654_4,
    0.537_191_4,
    0.539_834_2,
    0.542_585_3,
    0.545_447_2,
    0.548_422_4,
    0.551_513_8,
    0.554_724_2,
    0.558_056_7,
    0.561_514_6,
    0.565_101_3,
    0.568_820_3,
    0.572_675_4,
    0.576_670_5,
    0.580_809_9,
    0.585_097_8,
    0.589_539,
    0.594_138_2,
    0.598_900_7,
    0.603_831_9,
    0.608_937_4,
    0.614_223_2,
    0.619_695_8,
    0.625_361_7,
    0.631_228_2,
    0.637_302_7,
    0.643_593,
    0.650_107_7,
    0.656_855_5,
    0.663_845_9,
    0.671_088_9,
    0.678_594_9,
    0.686_375_3,
    0.694_442,
    0.702_807_7,
    0.711_485_8,
    0.720_490_7,
    0.729_837_9,
    0.739_543_6,
    0.749_625_3,
    0.760_101_7,
    0.770_992_9,
    0.782_320_3,
    0.794_106_8,
    0.806_377_2,
    0.819_158_1,
    0.832_478,
    0.846_367_8,
    0.860_860_9,
    0.875_993_1,
    0.891_803_6,
    0.908_334_6,
    0.925_632,
    0.943_745_9,
    0.962_730_8,
    0.982_646_2,
    1.003_557,
    1.025_536,
    1.048_659,
    1.073_015,
    1.098_699,
    1.125_816,
    1.154_484,
    1.184_833,
    1.217_009,
    1.251_175,
    1.287_515,
    1.326_234,
    1.367_566,
    1.411_777,
    1.459_169,
    1.510_089,
    1.564_935,
    1.624_17,
    1.688_329,
    1.758_041,
    1.834_046,
    1.917_221,
    2.008_616,
    2.109_495,
    2.221_394,
    2.346_203,
    2.486_268,
    2.644_542,
    2.824_791,
    3.031_899,
    3.272_312,
    3.554_715,
    3.891_108,
    4.298_538,
    4.802_076,
    5.440_166,
    6.274_908,
    7.413_567,
    9.058_751,
    11.644_63,
    16.300_02,
    27.163_98,
    81.487_84,
];

pub(super) const JXL_SCALE_F: [f32; 32] = [
    1.0,
    0.999_604_7,
    0.998_419_46,
    0.996_445_83,
    0.993_686_6,
    0.990_145_6,
    0.985_827_8,
    0.980_739_2,
    0.974_886_83,
    0.968_278_8,
    0.960_924_4,
    0.952_833_8,
    0.944_018_1,
    0.934_489_67,
    0.924_261_6,
    0.913_348_1,
    0.901_764_2,
    0.889_525_9,
    0.876_650_1,
    0.863_154_4,
    0.849_057_5,
    0.834_378_6,
    0.819_137_9,
    0.803_356_2,
    0.787_054_9,
    0.770_256_4,
    0.752_983_4,
    0.735_259_3,
    0.717_108_13,
    0.698_554_34,
    0.679_622_8,
    0.660_339_1,
];

pub(super) fn jxl_no_std_sqrt(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut y = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1));
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

pub(super) fn jxl_dct4_1d(io: [f32; 4], forward: bool) -> [f32; 4] {
    let sec0 = JXL_SEC_HALF_4[0];
    let sec1 = JXL_SEC_HALF_4[1];
    if forward {
        let sum03 = io[0] + io[3];
        let sum12 = io[1] + io[2];
        let tmp0 = (io[0] - io[3]) * sec0;
        let tmp1 = (io[1] - io[2]) * sec1;
        let out0 = (tmp0 + tmp1) * 0.25;
        let out1 = (tmp0 - tmp1) * 0.25;
        [
            (sum03 + sum12) * 0.25,
            out0 * core::f32::consts::SQRT_2 + out1,
            (sum03 - sum12) * 0.25,
            out1,
        ]
    } else {
        let tmp0 = io[1] * core::f32::consts::SQRT_2;
        let tmp1 = io[1] + io[3];
        let out0 = (tmp0 + tmp1) * sec0;
        let out1 = (tmp0 - tmp1) * sec1;
        let sum02 = io[0] + io[2];
        let sub02 = io[0] - io[2];
        [sum02 + out0, sub02 + out1, sub02 - out1, sum02 - out0]
    }
}

pub(super) fn jxl_dct_1d(io: &mut [f32], scratch: &mut [f32], forward: bool) {
    let n = io.len();
    if n <= 1 {
        return;
    }
    if n == 2 {
        let a = io.first().copied().unwrap_or(0.0);
        let b = io.get(1).copied().unwrap_or(0.0);
        let mul = if forward { 0.5 } else { 1.0 };
        if let Some(s) = io.first_mut() {
            *s = (a + b) * mul;
        }
        if let Some(s) = io.get_mut(1) {
            *s = (a - b) * mul;
        }
        return;
    }
    if n == 4 {
        let out = jxl_dct4_1d(
            [
                io.first().copied().unwrap_or(0.0),
                io.get(1).copied().unwrap_or(0.0),
                io.get(2).copied().unwrap_or(0.0),
                io.get(3).copied().unwrap_or(0.0),
            ],
            forward,
        );
        for (i, &v) in out.iter().enumerate() {
            if let Some(s) = io.get_mut(i) {
                *s = v;
            }
        }
        return;
    }
    if n == 8 {
        let v = [
            io.first().copied().unwrap_or(0.0),
            io.get(1).copied().unwrap_or(0.0),
            io.get(2).copied().unwrap_or(0.0),
            io.get(3).copied().unwrap_or(0.0),
            io.get(4).copied().unwrap_or(0.0),
            io.get(5).copied().unwrap_or(0.0),
            io.get(6).copied().unwrap_or(0.0),
            io.get(7).copied().unwrap_or(0.0),
        ];
        let out = if forward {
            crate::jxl::simd::dct8_row8(v)
        } else {
            crate::jxl::simd::idct8_row8(v)
        };
        for (i, &val) in out.iter().enumerate() {
            if let Some(s) = io.get_mut(i) {
                *s = val;
            }
        }
        return;
    }
    let half = n / 2;
    let sec: &[f32] = match n {
        8 => &JXL_SEC_HALF_8,
        16 => &JXL_SEC_HALF_16,
        32 => &JXL_SEC_HALF_32,
        64 => &JXL_SEC_HALF_64,
        128 => &JXL_SEC_HALF_128,
        256 => &JXL_SEC_HALF_256,
        _ => return,
    };
    if forward {
        for i in 0..half {
            let a = io.get(i).copied().unwrap_or(0.0);
            let b = io.get(n - 1 - i).copied().unwrap_or(0.0);
            let sv = sec.get(i).copied().unwrap_or(0.5);
            if let Some(s) = scratch.get_mut(i) {
                *s = (a + b) * 0.5;
            }
            if let Some(s) = scratch.get_mut(half + i) {
                *s = (a - b) * 0.5 * sv;
            }
        }
        let (sc0, sc1) = scratch.split_at_mut(half);
        let (o0, o1) = io.split_at_mut(half);
        if let (Some(sc0), Some(sc1), Some(o0), Some(o1)) = (
            sc0.get_mut(..half),
            sc1.get_mut(..half),
            o0.get_mut(..half),
            o1.get_mut(..half),
        ) {
            jxl_dct_1d(sc0, o0, true);
            jxl_dct_1d(sc1, o1, true);
        }
        if let Some(s) = scratch.get_mut(half) {
            *s *= core::f32::consts::SQRT_2;
        }
        for i in 0..(half - 1) {
            let nxt = scratch.get(half + i + 1).copied().unwrap_or(0.0);
            if let Some(s) = scratch.get_mut(half + i) {
                *s += nxt;
            }
        }
        for i in 0..half {
            if let Some(s) = io.get_mut(i * 2) {
                *s = scratch.get(i).copied().unwrap_or(0.0);
            }
            if let Some(s) = io.get_mut(i * 2 + 1) {
                *s = scratch.get(half + i).copied().unwrap_or(0.0);
            }
        }
    } else {
        for i in 0..half {
            if let Some(s) = scratch.get_mut(i) {
                *s = io.get(i * 2).copied().unwrap_or(0.0);
            }
            if let Some(s) = scratch.get_mut(half + i) {
                *s = io.get(i * 2 + 1).copied().unwrap_or(0.0);
            }
        }
        for i in 1..half {
            let idx = n - i;
            let prev = scratch.get(idx - 1).copied().unwrap_or(0.0);
            if let Some(s) = scratch.get_mut(idx) {
                *s += prev;
            }
        }
        if let Some(s) = scratch.get_mut(half) {
            *s *= core::f32::consts::SQRT_2;
        }
        let (sc0, sc1) = scratch.split_at_mut(half);
        let (o0, o1) = io.split_at_mut(half);
        if let (Some(sc0), Some(sc1), Some(o0), Some(o1)) = (
            sc0.get_mut(..half),
            sc1.get_mut(..half),
            o0.get_mut(..half),
            o1.get_mut(..half),
        ) {
            jxl_dct_1d(sc0, o0, false);
            jxl_dct_1d(sc1, o1, false);
        }
        for i in 0..half {
            let a = scratch.get(i).copied().unwrap_or(0.0);
            let b =
                scratch.get(half + i).copied().unwrap_or(0.0) * sec.get(i).copied().unwrap_or(0.5);
            if let Some(s) = io.get_mut(i) {
                *s = a + b;
            }
            if let Some(s) = io.get_mut(n - 1 - i) {
                *s = a - b;
            }
        }
    }
}

/// Cache-resident sliding ring buffer of row strips for fused VarDCT `IDCT -> CfL -> Gaborish ->
/// EPF -> RGB` reconstruction (`#![no_std]`, zero `unsafe`).
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub struct RingStripBuffer {
    stride: usize,
    ring_rows: usize,
    data: alloc::vec::Vec<f32>,
}

#[cfg(feature = "alloc")]
impl RingStripBuffer {
    /// Allocates a ring buffer holding `ring_rows` rows of `stride` `f32` samples.
    pub fn new(stride: usize, ring_rows: usize) -> Result<Self, DiamError> {
        let len = stride
            .checked_mul(ring_rows.max(1))
            .ok_or(DiamError::DecompressionBomb)?;
        Ok(Self {
            stride,
            ring_rows: ring_rows.max(1),
            data: alloc::vec![0.0_f32; len],
        })
    }

    /// Returns a mutable slice for image row `y` mapped modulo `ring_rows`.
    pub fn row_mut(&mut self, y: usize) -> Option<&mut [f32]> {
        let slot = y % self.ring_rows;
        let start = slot.checked_mul(self.stride)?;
        let end = start.checked_add(self.stride)?;
        self.data.get_mut(start..end)
    }

    /// Returns an immutable slice for image row `y` clamped to `[0, max_y]`.
    pub fn row_clamped(&self, y: isize, max_y: usize) -> Option<&[f32]> {
        let cy = y.clamp(0, max_y as isize) as usize;
        let slot = cy % self.ring_rows;
        let start = slot.checked_mul(self.stride)?;
        let end = start.checked_add(self.stride)?;
        self.data.get(start..end)
    }
}

fn jxl_dct_2d_rect_with_scratch(
    buf: &mut [f32],
    w: usize,
    h: usize,
    forward: bool,
    row: &mut [f32],
    scratch: &mut [f32],
) {
    if w > 1 {
        for y in 0..h {
            if let (Some(r), Some(sc)) = (buf.get_mut(y * w..y * w + w), scratch.get_mut(..w)) {
                if !forward && w == 16 {
                    if let Ok(arr) = <[f32; 16]>::try_from(&*r) {
                        r.copy_from_slice(&super::simd::idct16_row8(arr));
                    }
                } else if !forward && w == 32 {
                    if let Ok(arr) = <[f32; 32]>::try_from(&*r) {
                        r.copy_from_slice(&super::simd::idct32_row8(arr));
                    }
                } else {
                    jxl_dct_1d(r, sc, forward);
                }
            }
        }
    }
    if h > 1 {
        for x in 0..w {
            for y in 0..h {
                if let Some(d) = row.get_mut(y) {
                    *d = buf.get(y * w + x).copied().unwrap_or(0.0);
                }
            }
            if let (Some(r), Some(sc)) = (row.get_mut(..h), scratch.get_mut(..h)) {
                if !forward && h == 16 {
                    if let Ok(arr) = <[f32; 16]>::try_from(&*r) {
                        r.copy_from_slice(&super::simd::idct16_row8(arr));
                    }
                } else if !forward && h == 32 {
                    if let Ok(arr) = <[f32; 32]>::try_from(&*r) {
                        r.copy_from_slice(&super::simd::idct32_row8(arr));
                    }
                } else {
                    jxl_dct_1d(r, sc, forward);
                }
            }
            for y in 0..h {
                if let Some(d) = buf.get_mut(y * w + x) {
                    *d = row.get(y).copied().unwrap_or(0.0);
                }
            }
        }
    }
}

pub(crate) fn jxl_dct_2d_rect(buf: &mut [f32], w: usize, h: usize, forward: bool) {
    if w == 0 || h == 0 || w > 256 || h > 256 || buf.len() < w.saturating_mul(h) {
        return;
    }
    if !forward
        && w == 8
        && h == 8
        && let Ok(arr) = <&mut [f32; 64]>::try_from(&mut *buf)
    {
        super::simd::idct8x8_simd(arr);
        return;
    }
    if w <= 32 && h <= 32 {
        let mut row = [0.0_f32; 32];
        let mut scratch = [0.0_f32; 32];
        jxl_dct_2d_rect_with_scratch(buf, w, h, forward, &mut row, &mut scratch);
        return;
    }
    #[cfg(feature = "alloc")]
    {
        let max_dim = w.max(h);
        let mut row = alloc::vec![0.0_f32; max_dim];
        let mut scratch = alloc::vec![0.0_f32; max_dim];
        jxl_dct_2d_rect_with_scratch(buf, w, h, forward, &mut row, &mut scratch);
    }
}

#[inline]
#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_scale_f(c: usize, logb: usize) -> f32 {
    const SCALE_F: [f32; 32] = [
        1.000_000_0,
        0.999_604_7,
        0.998_419_47,
        0.996_445_83,
        0.993_686_6,
        0.990_145_6,
        0.985_827_8,
        0.980_739_2,
        0.974_886_83,
        0.968_278_8,
        0.960_924_4,
        0.952_833_8,
        0.944_018_1,
        0.934_489_67,
        0.924_261_57,
        0.913_348_1,
        0.901_764_2,
        0.889_525_9,
        0.876_650_1,
        0.863_154_4,
        0.849_057_5,
        0.834_378_6,
        0.819_137_9,
        0.803_356_2,
        0.787_054_9,
        0.770_256_4,
        0.752_983_4,
        0.735_259_3,
        0.717_108_13,
        0.698_554_34,
        0.679_622_8,
        0.660_339_1,
    ];
    let idx = c.checked_shl(logb as u32).unwrap_or(31).min(31);
    SCALE_F.get(idx).copied().unwrap_or(1.0)
}

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) const JXL_AFV_BASIS: [[f32; 16]; 16] = [
    [0.25; 16],
    [
        0.876_902_94,
        0.220_651_8,
        -0.101_400_5,
        -0.101_400_5,
        0.220_651_8,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
        -0.101_400_5,
    ],
    [
        0.0,
        0.0,
        0.406_700_76,
        0.444_448_17,
        0.0,
        0.0,
        0.195_744,
        0.292_91,
        -0.406_700_76,
        -0.195_744,
        0.0,
        0.113_790_74,
        -0.444_448_17,
        -0.292_91,
        -0.113_790_74,
        0.0,
    ],
    [
        0.0,
        0.0,
        -0.212_557_48,
        0.308_549_7,
        0.0,
        0.470_670_22,
        -0.162_120_52,
        0.0,
        -0.212_557_48,
        -0.162_120_52,
        -0.470_670_22,
        -0.146_429_2,
        0.308_549_7,
        0.0,
        -0.146_429_2,
        0.425_114_96,
    ],
    [
        0.0,
        -core::f32::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        core::f32::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        -0.410_537_75,
        0.623_548_5,
        -0.064_350_72,
        -0.064_350_72,
        0.623_548_5,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
        -0.064_350_72,
    ],
    [
        0.0,
        0.0,
        -0.451_755_67,
        0.158_545_03,
        0.0,
        -0.040_385_15,
        0.007_418_226,
        0.393_510_34,
        -0.451_755_67,
        0.007_418_226,
        0.110_741_66,
        0.082_981_63,
        0.158_545_03,
        0.393_510_34,
        0.082_981_63,
        -0.451_755_67,
    ],
    [
        0.0,
        0.0,
        -0.304_684_76,
        0.511_261_6,
        0.0,
        0.0,
        -0.290_480_14,
        -0.065_787_02,
        0.304_684_76,
        0.290_480_14,
        0.0,
        -0.238_897_74,
        -0.511_261_6,
        0.065_787_02,
        0.238_897_74,
        0.0,
    ],
    [
        0.0,
        0.0,
        0.301_792_95,
        0.257_923_63,
        0.0,
        0.162_723_4,
        0.095_200_23,
        0.0,
        0.301_792_95,
        0.095_200_23,
        -0.162_723_4,
        -0.353_123_84,
        0.257_923_63,
        0.0,
        -0.353_123_84,
        -0.603_585_9,
    ],
    [
        0.0,
        0.0,
        0.408_248_3,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.408_248_3,
        -0.408_248_3,
        0.0,
        0.0,
        -0.408_248_3,
        0.0,
        0.408_248_3,
        0.408_248_3,
        0.0,
    ],
    [
        0.0,
        0.0,
        0.174_786_7,
        0.081_261_12,
        0.0,
        0.0,
        -0.367_539_8,
        -0.307_882_22,
        -0.174_786_7,
        0.367_539_8,
        0.0,
        0.482_668_9,
        -0.081_261_12,
        0.307_882_22,
        -0.482_668_9,
        0.0,
    ],
    [
        0.0,
        0.0,
        -0.211_056,
        0.185_671_8,
        0.0,
        0.0,
        0.492_158_6,
        -0.385_250_15,
        0.211_056,
        -0.492_158_6,
        0.0,
        0.174_194_13,
        -0.185_671_8,
        0.385_250_15,
        -0.174_194_13,
        0.0,
    ],
    [
        0.0,
        0.0,
        -0.142_660_84,
        -0.341_644_67,
        0.0,
        0.736_749_77,
        0.246_271_07,
        -0.085_740_19,
        -0.142_660_84,
        0.246_271_07,
        0.148_833_99,
        -0.047_686_805,
        -0.341_644_67,
        -0.085_740_19,
        -0.047_686_805,
        -0.142_660_84,
    ],
    [
        0.0,
        0.0,
        -0.138_135_4,
        0.330_228_27,
        0.0,
        0.087_551_15,
        -0.079_467_06,
        -0.461_337_5,
        -0.138_135_4,
        -0.079_467_06,
        0.497_246_47,
        0.125_380_6,
        0.330_228_27,
        -0.461_337_5,
        0.125_380_6,
        -0.138_135_4,
    ],
    [
        0.0,
        0.0,
        -0.174_376_03,
        0.070_279_07,
        0.0,
        -0.292_102_66,
        0.362_381_73,
        0.0,
        -0.174_376_03,
        0.362_381_73,
        0.292_102_66,
        -0.432_660_8,
        0.070_279_07,
        0.0,
        -0.432_660_8,
        0.348_752_05,
    ],
    [
        0.0,
        0.0,
        0.113_549_87,
        -0.074_175_05,
        0.0,
        0.194_028_93,
        -0.435_190_5,
        0.219_186_85,
        0.113_549_87,
        -0.435_190_5,
        0.555_044_4,
        -0.254_682_78,
        -0.074_175_05,
        0.219_186_85,
        -0.254_682_78,
        0.113_549_87,
    ],
];

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_aux_idct2_in_place(buf: &mut [f32], stride: usize, size: usize) {
    let half = size / 2;
    let mut scratch = [0.0_f32; 64];
    for y in 0..half {
        for x in 0..half {
            let c00 = buf.get(y * stride + x).copied().unwrap_or(0.0);
            let c01 = buf.get(y * stride + x + half).copied().unwrap_or(0.0);
            let c10 = buf.get((y + half) * stride + x).copied().unwrap_or(0.0);
            let c11 = buf
                .get((y + half) * stride + x + half)
                .copied()
                .unwrap_or(0.0);
            if let Some(s) = scratch.get_mut((2 * y) * size + 2 * x) {
                *s = c00 + c01 + c10 + c11;
            }
            if let Some(s) = scratch.get_mut((2 * y) * size + 2 * x + 1) {
                *s = c00 + c01 - c10 - c11;
            }
            if let Some(s) = scratch.get_mut((2 * y + 1) * size + 2 * x) {
                *s = c00 - c01 + c10 - c11;
            }
            if let Some(s) = scratch.get_mut((2 * y + 1) * size + 2 * x + 1) {
                *s = c00 - c01 - c10 + c11;
            }
        }
    }
    for y in 0..size {
        for x in 0..size {
            let v = scratch.get(y * size + x).copied().unwrap_or(0.0);
            if let Some(d) = buf.get_mut(y * stride + x) {
                *d = v;
            }
        }
    }
}

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_transform_dct2(buf: &mut [f32]) {
    jxl_aux_idct2_in_place(buf, 8, 2);
    jxl_aux_idct2_in_place(buf, 8, 4);
    jxl_aux_idct2_in_place(buf, 8, 8);
}

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_transform_dct4(buf: &mut [f32]) {
    jxl_aux_idct2_in_place(buf, 8, 2);
    let mut scratch = [0.0_f32; 64];
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            if let Some(sub) = scratch.get_mut(base..base + 16) {
                for iy in 0..4usize {
                    for ix in 0..4usize {
                        let v = buf
                            .get((y + iy * 2) * 8 + (x + ix * 2))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = sub.get_mut(ix * 4 + iy) {
                            *d = v;
                        }
                    }
                }
                jxl_dct_2d_rect(sub, 4, 4, false);
            }
        }
    }
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            for iy in 0..4usize {
                for ix in 0..4usize {
                    let v = scratch.get(base + iy * 4 + ix).copied().unwrap_or(0.0);
                    if let Some(d) = buf.get_mut((y * 4 + iy) * 8 + (x * 4 + ix)) {
                        *d = v;
                    }
                }
            }
        }
    }
}

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_transform_hornuss(buf: &mut [f32]) {
    jxl_aux_idct2_in_place(buf, 8, 2);
    let mut scratch = [0.0_f32; 64];
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            if let Some(sub) = scratch.get_mut(base..base + 16) {
                for iy in 0..4usize {
                    for ix in 0..4usize {
                        let v = buf
                            .get((y + iy * 2) * 8 + (x + ix * 2))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = sub.get_mut(iy * 4 + ix) {
                            *d = v;
                        }
                    }
                }
                let residual_sum: f32 =
                    sub.get(1..).map(|r| r.iter().copied().sum()).unwrap_or(0.0);
                let s0 = sub.first().copied().unwrap_or(0.0);
                let s5 = sub.get(5).copied().unwrap_or(0.0);
                let avg = s0 - residual_sum / 16.0;
                if let Some(d) = sub.first_mut() {
                    *d = s5;
                }
                if let Some(d) = sub.get_mut(5) {
                    *d = 0.0;
                }
                for s in sub.iter_mut() {
                    *s += avg;
                }
            }
        }
    }
    for y in 0..2usize {
        for x in 0..2usize {
            let base = (y * 2 + x) * 16;
            for iy in 0..4usize {
                for ix in 0..4usize {
                    let v = scratch.get(base + iy * 4 + ix).copied().unwrap_or(0.0);
                    if let Some(d) = buf.get_mut((y * 4 + iy) * 8 + (x * 4 + ix)) {
                        *d = v;
                    }
                }
            }
        }
    }
}

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_transform_dct4x8(buf: &mut [f32], tr: bool) {
    let c0 = buf.first().copied().unwrap_or(0.0);
    let c1 = buf.get(8).copied().unwrap_or(0.0);
    if let Some(d) = buf.first_mut() {
        *d = c0 + c1;
    }
    if let Some(d) = buf.get_mut(8) {
        *d = c0 - c1;
    }
    let mut scratch = [0.0_f32; 64];
    for idx in 0..2usize {
        let base = idx * 32;
        if let Some(sub) = scratch.get_mut(base..base + 32) {
            for iy in 0..4usize {
                for ix in 0..8usize {
                    let v = buf.get((iy * 2 + idx) * 8 + ix).copied().unwrap_or(0.0);
                    if let Some(d) = sub.get_mut(iy * 8 + ix) {
                        *d = v;
                    }
                }
            }
            jxl_dct_2d_rect(sub, 8, 4, false);
        }
    }
    if tr {
        for y in 0..8usize {
            for x in 0..8usize {
                let v = scratch.get(y * 8 + x).copied().unwrap_or(0.0);
                if let Some(d) = buf.get_mut(x * 8 + y) {
                    *d = v;
                }
            }
        }
    } else if let Some(dst) = buf.get_mut(..64) {
        dst.copy_from_slice(&scratch);
    }
}

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_transform_afv(buf: &mut [f32], n: usize) {
    let flip_x = n % 2;
    let flip_y = n / 2;
    let c00 = buf.first().copied().unwrap_or(0.0);
    let c10 = buf.get(1).copied().unwrap_or(0.0);
    let c01 = buf.get(8).copied().unwrap_or(0.0);
    let mut coeff_afv = [0.0_f32; 16];
    if let Some(d) = coeff_afv.first_mut() {
        *d = (c00 + c10 + c01) * 4.0;
    }
    for idx in 1..16usize {
        let iy = idx / 4;
        let ix = idx % 4;
        let v = buf.get((2 * iy) * 8 + (2 * ix)).copied().unwrap_or(0.0);
        if let Some(d) = coeff_afv.get_mut(idx) {
            *d = v;
        }
    }
    let mut samples_afv = [0.0_f32; 16];
    for (ci, basis) in JXL_AFV_BASIS.iter().enumerate() {
        let coeff = coeff_afv.get(ci).copied().unwrap_or(0.0);
        for (si, b) in basis.iter().enumerate() {
            if let Some(d) = samples_afv.get_mut(si) {
                *d += coeff * *b;
            }
        }
    }
    let mut scratch_4x4 = [0.0_f32; 16];
    if let Some(d) = scratch_4x4.first_mut() {
        *d = c00 - c10 + c01;
    }
    for iy in 0..4usize {
        for ix in 0..4usize {
            if (ix | iy) == 0 {
                continue;
            }
            let v = buf.get((2 * iy) * 8 + (2 * ix + 1)).copied().unwrap_or(0.0);
            if let Some(d) = scratch_4x4.get_mut(ix * 4 + iy) {
                *d = v;
            }
        }
    }
    jxl_dct_2d_rect(&mut scratch_4x4, 4, 4, false);

    let mut scratch_4x8 = [0.0_f32; 32];
    if let Some(d) = scratch_4x8.first_mut() {
        *d = c00 - c01;
    }
    for iy in 0..4usize {
        for ix in 0..8usize {
            if (ix | iy) == 0 {
                continue;
            }
            let v = buf.get((2 * iy + 1) * 8 + ix).copied().unwrap_or(0.0);
            if let Some(d) = scratch_4x8.get_mut(iy * 8 + ix) {
                *d = v;
            }
        }
    }
    jxl_dct_2d_rect(&mut scratch_4x8, 8, 4, false);

    for iy in 0..4usize {
        let afv_y = if flip_y == 0 { iy } else { 3 - iy };
        for ix in 0..4usize {
            let afv_x = if flip_x == 0 { ix } else { 3 - ix };
            let v = samples_afv.get(afv_y * 4 + afv_x).copied().unwrap_or(0.0);
            if let Some(d) = buf.get_mut((flip_y * 4 + iy) * 8 + (flip_x * 4 + ix)) {
                *d = v;
            }
        }
    }
    for iy in 0..4usize {
        let y = flip_y * 4 + iy;
        for ix in 0..4usize {
            let x = (1 - flip_x) * 4 + ix;
            let v = scratch_4x4.get(iy * 4 + ix).copied().unwrap_or(0.0);
            if let Some(d) = buf.get_mut(y * 8 + x) {
                *d = v;
            }
        }
    }
    for iy in 0..4usize {
        let y = (1 - flip_y) * 4 + iy;
        if let (Some(dst), Some(src)) = (
            buf.get_mut(y * 8..y * 8 + 8),
            scratch_4x8.get(iy * 8..iy * 8 + 8),
        ) {
            dst.copy_from_slice(src);
        }
    }
}

#[cfg(any(feature = "alloc", test))]
#[cfg(feature = "alloc")]
pub(super) fn jxl_transform_varblock(buf: &mut [f32], vw: usize, vh: usize, dct_select: u8) {
    match dct_select {
        1 => jxl_transform_hornuss(buf),
        2 => jxl_transform_dct2(buf),
        3 => jxl_transform_dct4(buf),
        12 => jxl_transform_dct4x8(buf, false),
        13 => jxl_transform_dct4x8(buf, true),
        14 => jxl_transform_afv(buf, 0),
        15 => jxl_transform_afv(buf, 1),
        16 => jxl_transform_afv(buf, 2),
        17 => jxl_transform_afv(buf, 3),
        _ => jxl_dct_2d_rect(buf, vw, vh, false),
    }
}

pub(super) fn jxl_varblock_dims(dct_select: u8) -> Result<(usize, usize), DiamError> {
    Ok(match dct_select {
        0..=3 | 12..=17 => (1, 1),
        4 => (2, 2),
        5 => (4, 4),
        6 => (1, 2),
        7 => (2, 1),
        8 => (1, 4),
        9 => (4, 1),
        10 => (2, 4),
        11 => (4, 2),
        18 => (8, 8),
        19 => (4, 8),
        20 => (8, 4),
        21 => (16, 16),
        22 => (8, 16),
        23 => (16, 8),
        24 => (32, 32),
        25 => (16, 32),
        26 => (32, 16),
        _ => return Err(DiamError::UnsupportedFormat),
    })
}

pub(super) fn jxl_varblock_need_transpose(dct_select: u8) -> bool {
    if matches!(dct_select, 1..=3 | 12..=17) {
        false
    } else if let Ok((w, h)) = jxl_varblock_dims(dct_select) {
        h >= w
    } else {
        false
    }
}

pub(crate) fn jxl_fill_natural_order(bw: usize, bh: usize, out: &mut [(u16, u16)]) {
    let (lw, lh) = if bw >= bh { (bw, bh) } else { (bh, bw) };
    let y_scale = lw / lh.max(1);
    let lbw = lw / 8;
    let lbh = lh / 8;
    let mut idx = 0usize;
    while idx < lbw * lbh {
        if let Some(s) = out.get_mut(idx) {
            *s = ((idx % lbw) as u16, (idx / lbw) as u16);
        }
        idx += 1;
    }
    for dist in 1..(2 * lw) {
        let margin = dist.saturating_sub(lw);
        for order in margin..(dist - margin) {
            let (x, y) = if (dist & 1) == 1 {
                (order, dist - 1 - order)
            } else {
                (dist - 1 - order, order)
            };
            if x < lbw && y < lbw {
                continue;
            }
            if !y.is_multiple_of(y_scale) {
                continue;
            }
            if let Some(s) = out.get_mut(idx) {
                *s = (x as u16, (y / y_scale) as u16);
            }
            idx += 1;
        }
    }
}

pub(super) fn jxl_build_dct_dequant(params: &[f32], w: usize, h: usize, out: &mut [f32]) {
    let mut bands = [1.0_f32; 8];
    let n = params.len().min(8);
    if n == 0 || w < 2 || h < 2 {
        return;
    }
    let mut last = params.first().copied().unwrap_or(1.0);
    if let Some(b0) = bands.first_mut() {
        *b0 = last;
    }
    for i in 1..n {
        let x = params.get(i).copied().unwrap_or(0.0);
        let mult = if x > 0.0 { 1.0 + x } else { 1.0 / (1.0 - x) };
        last *= mult;
        if let Some(bi) = bands.get_mut(i) {
            *bi = last;
        }
    }
    let max_d = core::f32::consts::SQRT_2 + 1e-6;
    for y in 0..h {
        let dy = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let dx = x as f32 / (w - 1) as f32;
            let dist = jxl_no_std_sqrt(dx * dx + dy * dy);
            let scaled = (dist * (n - 1) as f32 / max_d).clamp(0.0, (n - 1) as f32 - 1e-6);
            let si = (scaled as usize).min(n.saturating_sub(2));
            let frac = scaled - si as f32;
            let a = bands.get(si).copied().unwrap_or(1.0);
            let b = bands.get(si + 1).copied().unwrap_or(a);
            let weight = a * jxl_no_std_powf(b / a, frac);
            if let Some(d) = out.get_mut(y * w + x) {
                *d = 1.0 / weight.max(1e-8);
            }
        }
    }
}

pub(crate) fn jxl_default_dequant_for_type(dct_select: u8, plane: usize, out: &mut [f32]) {
    let (w8, h8) = jxl_varblock_dims(dct_select).unwrap_or((1, 1));
    let (dw, dh) = (w8 * 8, h8 * 8);
    let (mw, mh) = (dw.max(dh), dw.min(dh));
    match dct_select {
        0 => {
            let p: &[f32] = match plane {
                0 => &[3150.0, 0.0, -0.4, -0.4, -0.4, -2.0],
                1 => &[560.0, 0.0, -0.3, -0.3, -0.3, -0.3],
                _ => &[512.0, -2.0, -1.0, 0.0, -1.0, -2.0],
            };
            jxl_build_dct_dequant(p, 8, 8, out);
        }
        1 => {
            let p: [f32; 3] = match plane {
                0 => [280.0, 3_160.0, 3_160.0],
                1 => [60.0, 864.0, 864.0],
                _ => [18.0, 200.0, 200.0],
            };
            let inv0 = 1.0 / p[0];
            for d in out.iter_mut().take(64) {
                *d = inv0;
            }
            if let Some(d) = out.first_mut() {
                *d = 1.0;
            }
            if let Some(d) = out.get_mut(1) {
                *d = 1.0 / p[1];
            }
            if let Some(d) = out.get_mut(8) {
                *d = 1.0 / p[1];
            }
            if let Some(d) = out.get_mut(9) {
                *d = 1.0 / p[2];
            }
        }
        2 => {
            let dm = match plane {
                0 => jxl_dct2_dequant_matrix(&[3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0]),
                1 => jxl_dct2_dequant_matrix(&[960.0, 640.0, 320.0, 180.0, 140.0, 120.0]),
                _ => jxl_dct2_dequant_matrix(&[640.0, 320.0, 128.0, 64.0, 32.0, 16.0]),
            };
            for (d, &s) in out.iter_mut().take(64).zip(dm.iter()) {
                *d = s;
            }
        }
        3 => {
            let p: &[f32] = match plane {
                0 => &[2_200.0, 0.0, 0.0, 0.0],
                1 => &[392.0, 0.0, 0.0, 0.0],
                _ => &[112.0, -0.25, -0.25, -0.5],
            };
            let mut m4 = [1.0_f32; 16];
            jxl_build_dct_dequant(p, 4, 4, &mut m4);
            for y in 0..4usize {
                for x in 0..4usize {
                    let v = m4.get(y * 4 + x).copied().unwrap_or(1.0);
                    if let Some(d) = out.get_mut(y * 16 + x * 2) {
                        *d = v;
                    }
                    if let Some(d) = out.get_mut(y * 16 + x * 2 + 1) {
                        *d = v;
                    }
                    if let Some(d) = out.get_mut((y * 2 + 1) * 8 + x * 2) {
                        *d = v;
                    }
                    if let Some(d) = out.get_mut((y * 2 + 1) * 8 + x * 2 + 1) {
                        *d = v;
                    }
                }
            }
        }
        4 => {
            let p: &[f32] = match plane {
                0 => &[
                    8_996.873,
                    -1.300_077_8,
                    -0.494_245_3,
                    -0.439_093_77,
                    -0.635_010_2,
                    -0.901_772_6,
                    -1.616_209_9,
                ],
                1 => &[
                    3_191.483_6,
                    -0.674_245_83,
                    -0.807_458_16,
                    -0.449_258_4,
                    -0.358_654_4,
                    -0.313_223_9,
                    -0.376_150_25,
                ],
                _ => &[
                    1_157.504,
                    -2.053_142_3,
                    -1.4,
                    -0.506_871_3,
                    -0.427_087_3,
                    -1.485_683_4,
                    -4.920_914,
                ],
            };
            jxl_build_dct_dequant(p, 16, 16, out);
        }
        5 => {
            let p: &[f32] = match plane {
                0 => &[
                    15_718.408,
                    -1.025,
                    -0.98,
                    -0.901_2,
                    -0.4,
                    -0.488_193_96,
                    -0.421_064,
                    -0.27,
                ],
                1 => &[
                    7_305.763_7,
                    -0.804_195_8,
                    -0.763_303_64,
                    -0.556_603_8,
                    -0.497_853_04,
                    -0.436_995_92,
                    -0.401_808_68,
                    -0.273_216_84,
                ],
                _ => &[
                    3_803.531_7,
                    -3.060_733_6,
                    -2.041_327,
                    -2.023_565,
                    -0.549_538_97,
                    -0.4,
                    -0.4,
                    -0.3,
                ],
            };
            jxl_build_dct_dequant(p, 32, 32, out);
        }
        6 | 7 => {
            let p: &[f32] = match plane {
                0 => &[7_240.773_4, -0.7, -0.7, -0.2, -0.2, -0.2, -0.5],
                1 => &[1_448.154_7, -0.5, -0.5, -0.5, -0.2, -0.2, -0.2],
                _ => &[506.854_13, -1.4, -0.2, -0.5, -0.5, -1.5, -3.6],
            };
            jxl_build_dct_dequant(p, mw, mh, out);
        }
        8 | 9 => {
            let p: &[f32] = match plane {
                0 => &[
                    16_283.249,
                    -1.781_284_6,
                    -1.630_905_9,
                    -1.038_217_9,
                    -0.85,
                    -0.7,
                    -0.9,
                    -1.236_063_8,
                ],
                1 => &[
                    5_089.157_7,
                    -0.320_049_4,
                    -0.353_628_5,
                    -0.303_4,
                    -0.61,
                    -0.5,
                    -0.5,
                    -0.6,
                ],
                _ => &[
                    3_397.776_1,
                    -0.321_327_36,
                    -0.345_076_2,
                    -0.703_4,
                    -0.9,
                    -1.0,
                    -1.0,
                    -1.175_460_6,
                ],
            };
            jxl_build_dct_dequant(p, mw, mh, out);
        }
        10 | 11 => {
            let p: &[f32] = match plane {
                0 => &[
                    13_844.971, -0.971_138, -0.658, -0.420_26, -0.227_12, -0.220_6, -0.226, -0.6,
                ],
                1 => &[
                    4_798.964,
                    -0.611_253_1,
                    -0.837_707_9,
                    -0.790_148_6,
                    -0.269_272_74,
                    -0.382_727_68,
                    -0.229_242_22,
                    -0.207_190_99,
                ],
                _ => &[1_807.236_9, -1.2, -1.2, -0.7, -0.7, -0.7, -0.4, -0.5],
            };
            jxl_build_dct_dequant(p, mw, mh, out);
        }
        12 | 13 => {
            let p: &[f32] = match plane {
                0 => &[2_198.050_5, -0.962_696_25, -0.761_942_5, -0.655_114_05],
                1 => &[764.365_54, -0.926_302, -0.967_523, -0.278_452_9],
                _ => &[527.107_54, -1.459_438_6, -1.450_082_1, -1.584_372_3],
            };
            let mut m48 = [1.0_f32; 32];
            jxl_build_dct_dequant(p, 8, 4, &mut m48);
            for y in 0..4usize {
                if let Some(src) = m48.get(y * 8..y * 8 + 8) {
                    if let Some(dst) = out.get_mut((2 * y) * 8..(2 * y) * 8 + 8) {
                        dst.copy_from_slice(src);
                    }
                    if let Some(dst) = out.get_mut((2 * y + 1) * 8..(2 * y + 1) * 8 + 8) {
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
        14..=17 => {
            const FREQS: [f32; 16] = [
                0.0,
                0.0,
                0.851_777_9,
                5.377_784_3,
                0.0,
                0.0,
                4.734_748,
                5.449_245_5,
                1.659_827,
                4.0,
                7.275_749,
                10.423_227,
                2.662_932_4,
                7.630_657_7,
                8.962_389,
                12.971_662,
            ];
            let freq_lo = FREQS[2];
            let freq_hi = FREQS[15];
            let p48: &[f32] = match plane {
                0 => &[2_198.050_5, -0.962_696_25, -0.761_942_5, -0.655_114_05],
                1 => &[764.365_54, -0.926_302, -0.967_523, -0.278_452_9],
                _ => &[527.107_54, -1.459_438_6, -1.450_082_1, -1.584_372_3],
            };
            let p4: &[f32] = match plane {
                0 => &[2_200.0, 0.0, 0.0, 0.0],
                1 => &[392.0, 0.0, 0.0, 0.0],
                _ => &[112.0, -0.25, -0.25, -0.5],
            };
            let params: [f32; 9] = match plane {
                0 => [3_072.0, 3_072.0, 256.0, 256.0, 256.0, 414.0, 0.0, 0.0, 0.0],
                1 => [1_024.0, 1_024.0, 50.0, 50.0, 50.0, 58.0, 0.0, 0.0, 0.0],
                _ => [384.0, 384.0, 12.0, 12.0, 12.0, 22.0, -0.25, -0.25, -0.25],
            };
            let mut m48 = [1.0_f32; 32];
            jxl_build_dct_dequant(p48, 8, 4, &mut m48);
            let mut m4 = [1.0_f32; 16];
            jxl_build_dct_dequant(p4, 4, 4, &mut m4);
            let mut bands = [params[5], 0.0, 0.0, 0.0];
            let mut prev = params[5];
            for i in 0..3usize {
                let x = params.get(6 + i).copied().unwrap_or(0.0);
                let mult = if x > 0.0 { 1.0 + x } else { 1.0 / (1.0 - x) };
                prev *= mult;
                if let Some(b) = bands.get_mut(1 + i) {
                    *b = prev;
                }
            }
            for y in 0..4usize {
                for x in 0..4usize {
                    let v = match (x, y) {
                        (0, 0) => 1.0,
                        (0, 1) => 1.0 / params[2],
                        (1, 0) => 1.0 / params[3],
                        (1, 1) => 1.0 / params[4],
                        _ => {
                            let f = FREQS.get(y * 4 + x).copied().unwrap_or(freq_lo);
                            let pos = (f - freq_lo).max(0.0);
                            let max_d = freq_hi - freq_lo + 1e-6;
                            let scaled = (pos * 3.0 / max_d).clamp(0.0, 3.0 - 1e-6);
                            let si = (scaled as usize).min(2);
                            let frac = scaled - si as f32;
                            let a = bands.get(si).copied().unwrap_or(1.0);
                            let b = bands.get(si + 1).copied().unwrap_or(a);
                            let w = a * jxl_no_std_powf(b / a, frac);
                            1.0 / w.max(1e-8)
                        }
                    };
                    if let Some(d) = out.get_mut(16 * y + 2 * x) {
                        *d = v;
                    }
                    let v4 = if x == 0 && y == 0 {
                        1.0 / params[1]
                    } else {
                        m4.get(y * 4 + x).copied().unwrap_or(1.0)
                    };
                    if let Some(d) = out.get_mut(16 * y + 2 * x + 1) {
                        *d = v4;
                    }
                }
            }
            for y in 0..4usize {
                for x in 0..8usize {
                    let v8 = if x == 0 && y == 0 {
                        1.0 / params[0]
                    } else {
                        m48.get(y * 8 + x).copied().unwrap_or(1.0)
                    };
                    if let Some(d) = out.get_mut((2 * y + 1) * 8 + x) {
                        *d = v8;
                    }
                }
            }
        }
        18..=26 => {
            let (base0, base1, base2) = match dct_select {
                18 => (23_966.166, 8_380.191, 4_493.024),
                19 | 20 => (15_358.898, 5_597.360_4, 2_919.961_7),
                21 => (47_932.332, 16_760.383, 8_986.048),
                22 | 23 => (30_717.797, 11_194.721, 5_839.923_3),
                24 => (95_864.664, 33_520.766, 17_972.096),
                _ => (61_435.594, 24_209.441, 12_979.847),
            };
            let p: [f32; 8] = match plane {
                0 => [
                    base0,
                    -1.025,
                    -0.78,
                    -0.650_12,
                    -0.190_415_74,
                    -0.208_193_96,
                    -0.421_064,
                    -0.327_338_46,
                ],
                1 => [
                    base1,
                    -0.304_195_82,
                    -0.363_303_63,
                    -0.356_603_8,
                    -0.344_307_45,
                    -0.336_995_93,
                    -0.301_808_66,
                    -0.273_216_84,
                ],
                _ => [base2, -1.2, -1.2, -0.8, -0.7, -0.7, -0.4, -0.5],
            };
            jxl_build_dct_dequant(&p, mw, mh, out);
        }
        _ => {
            for d in out.iter_mut() {
                *d = 1.0;
            }
        }
    }
}

#[cfg(feature = "alloc")]
pub(super) fn jxl_apply_gabor_slice(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    pw: usize,
    wi: usize,
    hi: usize,
    weights: [[f32; 2]; 3],
) {
    if wi == 0 || hi == 0 {
        return;
    }
    let Ok(mut ring) = RingStripBuffer::new(wi, 3) else {
        return;
    };
    for p in 0..3usize {
        let w = weights.get(p).copied().unwrap_or([0.0, 0.0]);
        let norm = 1.0_f32 / (1.0_f32 + 4.0_f32 * (w[0] + w[1]));
        let Some(plane) = xyb.get_mut(p) else {
            continue;
        };
        for y in 0..hi {
            let ym = jxl_mirror(y as isize - 1, hi);
            let yp = jxl_mirror(y as isize + 1, hi);
            if let Some(out_row) = ring.row_mut(y) {
                for x in 0..wi {
                    let xm = jxl_mirror(x as isize - 1, wi);
                    let xp = jxl_mirror(x as isize + 1, wi);
                    let c = plane.get(y * pw + x).copied().unwrap_or(0.0);
                    let cross = plane.get(ym * pw + x).copied().unwrap_or(0.0)
                        + plane.get(yp * pw + x).copied().unwrap_or(0.0)
                        + plane.get(y * pw + xm).copied().unwrap_or(0.0)
                        + plane.get(y * pw + xp).copied().unwrap_or(0.0);
                    let diag = plane.get(ym * pw + xm).copied().unwrap_or(0.0)
                        + plane.get(ym * pw + xp).copied().unwrap_or(0.0)
                        + plane.get(yp * pw + xm).copied().unwrap_or(0.0)
                        + plane.get(yp * pw + xp).copied().unwrap_or(0.0);
                    if let Some(d) = out_row.get_mut(x) {
                        *d = (c + w[0] * cross + w[1] * diag) * norm;
                    }
                }
            }
            if y >= 2 {
                let commit_y = y - 2;
                let start = commit_y * pw;
                if let (Some(dst), Some(src)) = (
                    plane.get_mut(start..start + wi),
                    ring.row_clamped(commit_y as isize, hi.saturating_sub(1)),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
        let tail_start = hi.saturating_sub(2);
        for commit_y in tail_start..hi {
            let start = commit_y * pw;
            if let (Some(dst), Some(src)) = (
                plane.get_mut(start..start + wi),
                ring.row_clamped(commit_y as isize, hi.saturating_sub(1)),
            ) {
                dst.copy_from_slice(src);
            }
        }
    }
}

#[cfg(feature = "alloc")]
fn jxl_apply_gabor_par<R: super::JxlParallelRunner + ?Sized>(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    pw: usize,
    wi: usize,
    hi: usize,
    weights: [[f32; 2]; 3],
    runner: &R,
) {
    if wi == 0 || hi == 0 {
        return;
    }
    const STRIP_HEIGHT: usize = 64;
    let num_strips = hi.div_ceil(STRIP_HEIGHT);
    let strips = runner.run_map(num_strips, &|s| {
        let y0 = s * STRIP_HEIGHT;
        let y1 = (y0 + STRIP_HEIGHT).min(hi);
        let strip_rows = y1 - y0;
        let mut out = [
            alloc::vec![0.0_f32; strip_rows * wi],
            alloc::vec![0.0_f32; strip_rows * wi],
            alloc::vec![0.0_f32; strip_rows * wi],
        ];
        for p in 0..3usize {
            let w = weights.get(p).copied().unwrap_or([0.0, 0.0]);
            let norm = 1.0_f32 / (1.0_f32 + 4.0_f32 * (w[0] + w[1]));
            let (Some(plane), Some(dst_plane)) = (xyb.get(p), out.get_mut(p)) else {
                continue;
            };
            for y in y0..y1 {
                let ym = jxl_mirror(y as isize - 1, hi);
                let yp = jxl_mirror(y as isize + 1, hi);
                let out_off = (y - y0) * wi;
                if let (Some(out_row), Some(row_m), Some(row_c), Some(row_p)) = (
                    dst_plane.get_mut(out_off..out_off + wi),
                    plane.get(ym * pw..ym * pw + wi),
                    plane.get(y * pw..y * pw + wi),
                    plane.get(yp * pw..yp * pw + wi),
                ) {
                    if wi >= 3
                        && let (Some(dst_in), Some(rm_w), Some(rc_w), Some(rp_w)) = (
                            out_row.get_mut(1..wi - 1),
                            Some(row_m.windows(3)),
                            Some(row_c.windows(3)),
                            Some(row_p.windows(3)),
                        )
                    {
                        for (((d, m3), c3), p3) in dst_in.iter_mut().zip(rm_w).zip(rc_w).zip(rp_w) {
                            if let ([m0, m1, m2], [c0, c1, c2], [p0, p1, p2]) = (m3, c3, p3) {
                                let cross = m1 + p1 + c0 + c2;
                                let diag = m0 + m2 + p0 + p2;
                                *d = (c1 + w[0] * cross + w[1] * diag) * norm;
                            }
                        }
                    }
                    for x in if wi >= 3 { [0, wi - 1] } else { [0, 0] } {
                        if x >= wi {
                            continue;
                        }
                        let xm = jxl_mirror(x as isize - 1, wi);
                        let xp = jxl_mirror(x as isize + 1, wi);
                        let c = row_c.get(x).copied().unwrap_or(0.0);
                        let cross = row_m.get(x).copied().unwrap_or(0.0)
                            + row_p.get(x).copied().unwrap_or(0.0)
                            + row_c.get(xm).copied().unwrap_or(0.0)
                            + row_c.get(xp).copied().unwrap_or(0.0);
                        let diag = row_m.get(xm).copied().unwrap_or(0.0)
                            + row_m.get(xp).copied().unwrap_or(0.0)
                            + row_p.get(xm).copied().unwrap_or(0.0)
                            + row_p.get(xp).copied().unwrap_or(0.0);
                        if let Some(d) = out_row.get_mut(x) {
                            *d = (c + w[0] * cross + w[1] * diag) * norm;
                        }
                    }
                    if wi == 2 {
                        let c = row_c.get(1).copied().unwrap_or(0.0);
                        let cross = row_m.get(1).copied().unwrap_or(0.0)
                            + row_p.get(1).copied().unwrap_or(0.0)
                            + row_c.first().copied().unwrap_or(0.0)
                            + row_c.get(1).copied().unwrap_or(0.0);
                        let diag = row_m.first().copied().unwrap_or(0.0)
                            + row_m.get(1).copied().unwrap_or(0.0)
                            + row_p.first().copied().unwrap_or(0.0)
                            + row_p.get(1).copied().unwrap_or(0.0);
                        if let Some(d) = out_row.get_mut(1) {
                            *d = (c + w[0] * cross + w[1] * diag) * norm;
                        }
                    }
                }
            }
        }
        out
    });
    for (s, strip) in strips.into_iter().enumerate() {
        let y0 = s * STRIP_HEIGHT;
        let y1 = (y0 + STRIP_HEIGHT).min(hi);
        for p in 0..3usize {
            let (Some(src_p), Some(dst_p)) = (strip.get(p), xyb.get_mut(p)) else {
                continue;
            };
            for y in y0..y1 {
                let src_off = (y - y0) * wi;
                let dst_off = y * pw;
                if let (Some(src_row), Some(dst_row)) = (
                    src_p.get(src_off..src_off + wi),
                    dst_p.get_mut(dst_off..dst_off + wi),
                ) {
                    dst_row.copy_from_slice(src_row);
                }
            }
        }
    }
}

#[cfg(feature = "alloc")]
pub(super) fn jxl_apply_epf_slice(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    pw: usize,
    wi: usize,
    hi: usize,
    bw: usize,
    epf_sigma: &[f32],
    fh: &IsoJxlFrameHeader,
) {
    const NEG_INV_SIGMA_SCALE: f32 = 6.6 * (core::f32::consts::FRAC_1_SQRT_2 - 1.0);
    const EPF_KERNEL_0: [(isize, isize); 12] = [
        (0, -2),
        (-1, -1),
        (0, -1),
        (1, -1),
        (-2, 0),
        (-1, 0),
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (0, 2),
    ];
    const EPF_KERNEL_12: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    const EPF_DIST_0: [(isize, isize); 5] = [(0, -1), (1, 0), (0, 0), (-1, 0), (0, 1)];
    const EPF_DIST_1: [(isize, isize); 5] = [(0, -1), (0, 0), (0, 1), (-1, 0), (1, 0)];
    const EPF_DIST_2: [(isize, isize); 1] = [(0, 0)];

    let steps: &[u8] = match fh.epf_iters {
        3 => &[0u8, 1, 2],
        2 => &[1u8, 2],
        1 => &[1u8],
        _ => return,
    };

    let mut out = [
        alloc::vec![0.0_f32; pw * hi],
        alloc::vec![0.0_f32; pw * hi],
        alloc::vec![0.0_f32; pw * hi],
    ];
    for &step in steps {
        let kernel_offsets: &[(isize, isize)] = if step == 0 {
            &EPF_KERNEL_0
        } else {
            &EPF_KERNEL_12
        };
        let dist_offsets: &[(isize, isize)] = match step {
            0 => &EPF_DIST_0,
            1 => &EPF_DIST_1,
            _ => &EPF_DIST_2,
        };
        let step_multiplier = match step {
            0 => fh.epf_sigma_pass0_scale,
            2 => fh.epf_sigma_pass2_scale,
            _ => 1.0_f32,
        };
        for y in 0..hi {
            let is_y_border = (y + 1) & 0b110 == 0;
            let use_simd_row = y >= 3 && y + 3 < hi && wi >= 14;
            if use_simd_row
                && let [src0, src1, src2] = xyb
                && let [dst0, dst1, dst2] = &mut out
            {
                crate::jxl::simd::epf_step_row(
                    &[src0.as_slice(), src1.as_slice(), src2.as_slice()],
                    pw,
                    y,
                    3,
                    wi - 3,
                    bw,
                    epf_sigma,
                    fh.epf_channel_scale,
                    kernel_offsets,
                    dist_offsets,
                    NEG_INV_SIGMA_SCALE,
                    step_multiplier,
                    fh.epf_sigma_border_sad_mul,
                    &mut [
                        dst0.as_mut_slice(),
                        dst1.as_mut_slice(),
                        dst2.as_mut_slice(),
                    ],
                );
            }
            for x in 0..wi {
                if use_simd_row && (3..(wi - 3)).contains(&x) {
                    continue;
                }
                let bi = (y / 8) * bw + (x / 8);
                let sigma_val = epf_sigma.get(bi).copied().unwrap_or(0.0);
                let base_idx = y * pw + x;
                if sigma_val < 0.3_f32 {
                    for p in 0..3usize {
                        let v = xyb
                            .get(p)
                            .and_then(|pl| pl.get(base_idx))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(base_idx)) {
                            *d = v;
                        }
                    }
                    continue;
                }
                let border = is_y_border || x & 7 == 0 || x & 7 == 7;
                let sm = if border {
                    step_multiplier * fh.epf_sigma_border_sad_mul
                } else {
                    step_multiplier
                };
                let neg_inv_sigma = NEG_INV_SIGMA_SCALE / sigma_val * sm;
                let mut sum_w = 1.0_f32;
                let mut acc = [
                    xyb.first()
                        .and_then(|pl| pl.get(base_idx))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(1)
                        .and_then(|pl| pl.get(base_idx))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(2)
                        .and_then(|pl| pl.get(base_idx))
                        .copied()
                        .unwrap_or(0.0),
                ];
                for &(kx, ky) in kernel_offsets {
                    let mut dist = 0.0_f32;
                    for p in 0..3usize {
                        let scale = fh.epf_channel_scale.get(p).copied().unwrap_or(1.0);
                        let mut sad = 0.0_f32;
                        for &(ix, iy) in dist_offsets {
                            let kny = jxl_mirror(y as isize + ky + iy, hi);
                            let knx = jxl_mirror(x as isize + kx + ix, wi);
                            let bny = jxl_mirror(y as isize + iy, hi);
                            let bnx = jxl_mirror(x as isize + ix, wi);
                            let c0 = xyb
                                .get(p)
                                .and_then(|pl| pl.get(kny * pw + knx))
                                .copied()
                                .unwrap_or(0.0);
                            let c1 = xyb
                                .get(p)
                                .and_then(|pl| pl.get(bny * pw + bnx))
                                .copied()
                                .unwrap_or(0.0);
                            sad += (c0 - c1).abs();
                        }
                        dist += scale * sad;
                    }
                    let wt = (1.0_f32 + dist * neg_inv_sigma).max(0.0_f32);
                    sum_w += wt;
                    let ny = jxl_mirror(y as isize + ky, hi);
                    let nx = jxl_mirror(x as isize + kx, wi);
                    let nidx = ny * pw + nx;
                    for (p, acc_p) in acc.iter_mut().enumerate() {
                        *acc_p += wt
                            * xyb
                                .get(p)
                                .and_then(|pl| pl.get(nidx))
                                .copied()
                                .unwrap_or(0.0);
                    }
                }
                let inv_w = 1.0_f32 / sum_w;
                for (p, &acc_p) in acc.iter().enumerate() {
                    if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(base_idx)) {
                        *d = acc_p * inv_w;
                    }
                }
            }
        }
        for p in 0..3usize {
            if let (Some(dst), Some(src)) = (xyb.get_mut(p), out.get(p)) {
                for y in 0..hi {
                    let start = y * pw;
                    if let (Some(d), Some(s)) =
                        (dst.get_mut(start..start + wi), src.get(start..start + wi))
                    {
                        d.copy_from_slice(s);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn jxl_apply_epf_par<R: super::JxlParallelRunner + ?Sized>(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    pw: usize,
    wi: usize,
    hi: usize,
    bw: usize,
    epf_sigma: &[f32],
    fh: &IsoJxlFrameHeader,
    runner: &R,
) {
    const NEG_INV_SIGMA_SCALE: f32 = 6.6 * (core::f32::consts::FRAC_1_SQRT_2 - 1.0);
    const EPF_KERNEL_0: [(isize, isize); 12] = [
        (0, -2),
        (-1, -1),
        (0, -1),
        (1, -1),
        (-2, 0),
        (-1, 0),
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (0, 2),
    ];
    const EPF_KERNEL_12: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    const EPF_DIST_0: [(isize, isize); 5] = [(0, -1), (1, 0), (0, 0), (-1, 0), (0, 1)];
    const EPF_DIST_1: [(isize, isize); 5] = [(0, -1), (0, 0), (0, 1), (-1, 0), (1, 0)];
    const EPF_DIST_2: [(isize, isize); 1] = [(0, 0)];
    const STRIP_HEIGHT: usize = 64;

    let steps: &[u8] = match fh.epf_iters {
        3 => &[0u8, 1, 2],
        2 => &[1u8, 2],
        1 => &[1u8],
        _ => return,
    };

    let num_strips = hi.div_ceil(STRIP_HEIGHT);
    for &step in steps {
        let kernel_offsets: &[(isize, isize)] = if step == 0 {
            &EPF_KERNEL_0
        } else {
            &EPF_KERNEL_12
        };
        let dist_offsets: &[(isize, isize)] = match step {
            0 => &EPF_DIST_0,
            1 => &EPF_DIST_1,
            _ => &EPF_DIST_2,
        };
        let step_multiplier = match step {
            0 => fh.epf_sigma_pass0_scale,
            2 => fh.epf_sigma_pass2_scale,
            _ => 1.0_f32,
        };

        let xyb_ref: &[alloc::vec::Vec<f32>; 3] = xyb;
        let strips = runner.run_map(num_strips, &|s| {
            let y0 = s * STRIP_HEIGHT;
            let y1 = (y0 + STRIP_HEIGHT).min(hi);
            let strip_rows = y1 - y0;
            let mut out = [
                alloc::vec![0.0_f32; strip_rows * wi],
                alloc::vec![0.0_f32; strip_rows * wi],
                alloc::vec![0.0_f32; strip_rows * wi],
            ];
            for y in y0..y1 {
                let is_y_border = (y + 1) & 0b110 == 0;
                let use_simd_row = y >= 3 && y + 3 < hi && wi >= 14;
                if use_simd_row
                    && let [src0, src1, src2] = xyb_ref
                    && let [dst0, dst1, dst2] = &mut out
                {
                    crate::jxl::simd::epf_step_row_at(
                        &[src0.as_slice(), src1.as_slice(), src2.as_slice()],
                        pw,
                        y,
                        3,
                        wi - 3,
                        bw,
                        epf_sigma,
                        fh.epf_channel_scale,
                        kernel_offsets,
                        dist_offsets,
                        NEG_INV_SIGMA_SCALE,
                        step_multiplier,
                        fh.epf_sigma_border_sad_mul,
                        (y - y0) * wi,
                        &mut [
                            dst0.as_mut_slice(),
                            dst1.as_mut_slice(),
                            dst2.as_mut_slice(),
                        ],
                    );
                }
                for x in 0..wi {
                    if use_simd_row && (3..(wi - 3)).contains(&x) {
                        continue;
                    }
                    let bi = (y / 8) * bw + (x / 8);
                    let sigma_val = epf_sigma.get(bi).copied().unwrap_or(0.0);
                    let base_idx = y * pw + x;
                    let out_idx = (y - y0) * wi + x;
                    if sigma_val < 0.3_f32 {
                        for p in 0..3usize {
                            let v = xyb
                                .get(p)
                                .and_then(|pl| pl.get(base_idx))
                                .copied()
                                .unwrap_or(0.0);
                            if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(out_idx)) {
                                *d = v;
                            }
                        }
                        continue;
                    }
                    let border = is_y_border || x & 7 == 0 || x & 7 == 7;
                    let sm = if border {
                        step_multiplier * fh.epf_sigma_border_sad_mul
                    } else {
                        step_multiplier
                    };
                    let neg_inv_sigma = NEG_INV_SIGMA_SCALE / sigma_val * sm;
                    let mut sum_w = 1.0_f32;
                    let mut acc = [
                        xyb.first()
                            .and_then(|pl| pl.get(base_idx))
                            .copied()
                            .unwrap_or(0.0),
                        xyb.get(1)
                            .and_then(|pl| pl.get(base_idx))
                            .copied()
                            .unwrap_or(0.0),
                        xyb.get(2)
                            .and_then(|pl| pl.get(base_idx))
                            .copied()
                            .unwrap_or(0.0),
                    ];
                    for &(kx, ky) in kernel_offsets {
                        let mut dist = 0.0_f32;
                        for p in 0..3usize {
                            let scale = fh.epf_channel_scale.get(p).copied().unwrap_or(1.0);
                            let mut sad = 0.0_f32;
                            for &(ix, iy) in dist_offsets {
                                let kny = jxl_mirror(y as isize + ky + iy, hi);
                                let knx = jxl_mirror(x as isize + kx + ix, wi);
                                let bny = jxl_mirror(y as isize + iy, hi);
                                let bnx = jxl_mirror(x as isize + ix, wi);
                                let c0 = xyb
                                    .get(p)
                                    .and_then(|pl| pl.get(kny * pw + knx))
                                    .copied()
                                    .unwrap_or(0.0);
                                let c1 = xyb
                                    .get(p)
                                    .and_then(|pl| pl.get(bny * pw + bnx))
                                    .copied()
                                    .unwrap_or(0.0);
                                sad += (c0 - c1).abs();
                            }
                            dist += scale * sad;
                        }
                        let wt = (1.0_f32 + dist * neg_inv_sigma).max(0.0_f32);
                        sum_w += wt;
                        let ny = jxl_mirror(y as isize + ky, hi);
                        let nx = jxl_mirror(x as isize + kx, wi);
                        let nidx = ny * pw + nx;
                        for (p, acc_p) in acc.iter_mut().enumerate() {
                            *acc_p += wt
                                * xyb
                                    .get(p)
                                    .and_then(|pl| pl.get(nidx))
                                    .copied()
                                    .unwrap_or(0.0);
                        }
                    }
                    let inv_w = 1.0_f32 / sum_w;
                    for (p, &acc_p) in acc.iter().enumerate() {
                        if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(out_idx)) {
                            *d = acc_p * inv_w;
                        }
                    }
                }
            }
            out
        });

        for (s, strip) in strips.into_iter().enumerate() {
            let y0 = s * STRIP_HEIGHT;
            let y1 = (y0 + STRIP_HEIGHT).min(hi);
            for p in 0..3usize {
                if let (Some(dst), Some(src)) = (xyb.get_mut(p), strip.get(p)) {
                    for y in y0..y1 {
                        let src_start = (y - y0) * wi;
                        let dst_start = y * pw;
                        if let (Some(d), Some(s_row)) = (
                            dst.get_mut(dst_start..dst_start + wi),
                            src.get(src_start..src_start + wi),
                        ) {
                            d.copy_from_slice(s_row);
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn jxl_apply_gabor_grid(
    xyb: &mut [[f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3],
    pw: usize,
    ph: usize,
    weights: [[f32; 2]; 3],
) {
    let mut tmp = [0.0_f32; ISO_MAX_DIM * ISO_MAX_DIM];
    for p in 0..3usize {
        let w = weights.get(p).copied().unwrap_or([0.0, 0.0]);
        let norm = 1.0_f32 / (1.0_f32 + 4.0_f32 * (w[0] + w[1]));
        let Some(plane) = xyb.get(p) else {
            continue;
        };
        for y in 0..ph {
            let ym = jxl_mirror(y as isize - 1, ph);
            let yp = jxl_mirror(y as isize + 1, ph);
            for x in 0..pw {
                let xm = jxl_mirror(x as isize - 1, pw);
                let xp = jxl_mirror(x as isize + 1, pw);
                let c = plane.get(y * pw + x).copied().unwrap_or(0.0);
                let cross = plane.get(ym * pw + x).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + x).copied().unwrap_or(0.0)
                    + plane.get(y * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(y * pw + xp).copied().unwrap_or(0.0);
                let diag = plane.get(ym * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(ym * pw + xp).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + xm).copied().unwrap_or(0.0)
                    + plane.get(yp * pw + xp).copied().unwrap_or(0.0);
                if let Some(d) = tmp.get_mut(y * pw + x) {
                    *d = (c + w[0] * cross + w[1] * diag) * norm;
                }
            }
        }
        if let Some(dst) = xyb.get_mut(p)
            && let (Some(d), Some(s)) = (dst.get_mut(..pw * ph), tmp.get(..pw * ph))
        {
            d.copy_from_slice(s);
        }
    }
}

pub(super) fn jxl_apply_epf_grid(
    xyb: &mut [[f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3],
    pw: usize,
    ph: usize,
    bw: usize,
    epf_sigma: &[f32; 64],
    fh: &IsoJxlFrameHeader,
) {
    const INV_LN2: f32 = -1.171_572_9_f32;
    let mut out = [[0.0_f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3];
    for step in 0..fh.epf_iters {
        let sigma_mul = match (fh.epf_iters, step) {
            (3, 0) => fh.epf_sigma_pass0_scale,
            (_, s) if s + 1 == fh.epf_iters => fh.epf_sigma_pass2_scale,
            _ => 1.0_f32,
        };
        for y in 0..ph {
            for x in 0..pw {
                let bi = (y / 8) * bw + (x / 8);
                let sig = epf_sigma.get(bi).copied().unwrap_or(0.0) * sigma_mul;
                let border = x % 8 == 0 || x % 8 == 7 || y % 8 == 0 || y % 8 == 7;
                let sig_eff = if border {
                    sig * fh.epf_sigma_border_sad_mul
                } else {
                    sig
                };
                if sig_eff < 1e-4 {
                    for p in 0..3usize {
                        let v = xyb
                            .get(p)
                            .and_then(|pl| pl.get(y * pw + x))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(y * pw + x)) {
                            *d = v;
                        }
                    }
                    continue;
                }
                let inv_sigma = INV_LN2 / sig_eff;
                let mut sum_w = 1.0_f32;
                let mut acc = [
                    xyb.first()
                        .and_then(|pl| pl.get(y * pw + x))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(1)
                        .and_then(|pl| pl.get(y * pw + x))
                        .copied()
                        .unwrap_or(0.0),
                    xyb.get(2)
                        .and_then(|pl| pl.get(y * pw + x))
                        .copied()
                        .unwrap_or(0.0),
                ];
                for &(dx, dy) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = jxl_mirror(x as isize + dx, pw);
                    let ny = jxl_mirror(y as isize + dy, ph);
                    let mut sad = 0.0_f32;
                    for p in 0..3usize {
                        let sc = fh.epf_channel_scale.get(p).copied().unwrap_or(1.0);
                        let c0 = xyb
                            .get(p)
                            .and_then(|pl| pl.get(y * pw + x))
                            .copied()
                            .unwrap_or(0.0);
                        let c1 = xyb
                            .get(p)
                            .and_then(|pl| pl.get(ny * pw + nx))
                            .copied()
                            .unwrap_or(0.0);
                        sad += (c0 - c1).abs() * sc;
                    }
                    let wt = (1.0_f32 + sad * inv_sigma).max(0.0);
                    sum_w += wt;
                    for (p, acc_p) in acc.iter_mut().enumerate() {
                        *acc_p += wt
                            * xyb
                                .get(p)
                                .and_then(|pl| pl.get(ny * pw + nx))
                                .copied()
                                .unwrap_or(0.0);
                    }
                }
                let inv_w = 1.0_f32 / sum_w;
                for (p, &acc_p) in acc.iter().enumerate() {
                    if let Some(d) = out.get_mut(p).and_then(|pl| pl.get_mut(y * pw + x)) {
                        *d = acc_p * inv_w;
                    }
                }
            }
        }
        *xyb = out;
    }
}

pub(super) fn iso_jxl_xyb_f32_to_rgba8_crop(
    xyb: &[[f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3],
    pw: usize,
    out_w: usize,
    out_h: usize,
    dst: &mut [u8],
) -> Result<(), DiamError> {
    if dst.len() < out_w * out_h * 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let (Some(px), Some(py), Some(pb)) = (xyb.first(), xyb.get(1), xyb.get(2)) else {
        return Err(DiamError::InvalidHeader);
    };
    const SRGB_POWTABLE_UPPER: [u8; 16] = [
        0x00, 0x0a, 0x19, 0x26, 0x32, 0x41, 0x4d, 0x5c, 0x68, 0x75, 0x83, 0x8f, 0xa0, 0xaa, 0xb9,
        0xc6,
    ];
    const SRGB_POWTABLE_LOWER: [u8; 16] = [
        0x00, 0xb7, 0x04, 0x0d, 0xcb, 0xe7, 0x41, 0x68, 0x51, 0xd1, 0xeb, 0xf2, 0x00, 0xb7, 0x04,
        0x0d,
    ];
    let opsin_inv = |v: f32| -> f32 {
        let s = if v.is_finite() { v } else { 0.0 };
        let t = s + 0.155_954_2_f32;
        t * t * t - 0.003_793_073_3_f32
    };
    let linear_to_u8 = |c: f32| -> u8 {
        if !c.is_finite() || c <= 0.0 {
            return 0;
        }
        let s = c.min(1.0);
        let v = s.to_bits() & 0x7fff_ffff;
        let v_adj = f32::from_bits((v | 0x3e80_0000) & 0x3eff_ffff);
        let pow = ((0.059_914_046_f32 * v_adj - 0.108_894_56) * v_adj + 0.107_963_754) * v_adj
            + 0.018_092_343;
        let idx = (v >> 23).wrapping_sub(118) as usize & 0xf;
        let upper = SRGB_POWTABLE_UPPER.get(idx).copied().unwrap_or(0);
        let lower = SRGB_POWTABLE_LOWER.get(idx).copied().unwrap_or(0);
        let mul = 0x4000_0000 | (u32::from(upper) << 18) | (u32::from(lower) << 10);
        let vf = f32::from_bits(v);
        let srgb = (if vf <= 0.003_130_8 {
            vf * 12.92
        } else {
            pow * f32::from_bits(mul) - 0.055
        })
        .clamp(0.0, 1.0);
        let scaled = srgb * 255.0;
        let floor = scaled as u32;
        (floor + u32::from(scaled - floor as f32 >= 0.5)).min(255) as u8
    };
    for y in 0..out_h {
        for x in 0..out_w {
            let si = y * pw + x;
            let xv = px.get(si).copied().unwrap_or(0.0);
            let yv = py.get(si).copied().unwrap_or(0.0);
            let bv = pb.get(si).copied().unwrap_or(0.0);
            let l = opsin_inv(yv + xv);
            let m = opsin_inv(yv - xv);
            let s = opsin_inv(bv);
            let r = 11.031_567_f32 * l - 9.866_944_f32 * m - 0.164_623_f32 * s;
            let g = -3.254_147_5_f32 * l + 4.418_770_3_f32 * m - 0.164_623_f32 * s;
            let bl = -3.658_851_4_f32 * l + 2.712_923_f32 * m + 1.945_928_2_f32 * s;
            let off = (y * out_w + x) * 4;
            if let Some(out) = dst.get_mut(off..off + 4)
                && let [o0, o1, o2, o3] = out
            {
                *o0 = linear_to_u8(r);
                *o1 = linear_to_u8(g);
                *o2 = linear_to_u8(bl);
                *o3 = 255;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct IsoVarblockEntry {
    pub(super) bx: usize,
    pub(super) by: usize,
    pub(super) dct_select: u8,
    pub(super) hf_mul: u8,
}

pub(super) fn decode_iso_jxl_vardct_general(
    br: &mut LsbBitReader<'_>,
    width: u32,
    height: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    dst: &mut super::JxlPixelDst<'_>,
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    if wi == 0 || hi == 0 || wi > ISO_MAX_DIM || hi > ISO_MAX_DIM {
        return Err(DiamError::UnsupportedFormat);
    }
    let bw = wi.div_ceil(8);
    let bh = hi.div_ceil(8);
    let num_cells = bw * bh;
    let pw = bw * 8;
    let ph = bh * 8;
    let lf = parse_iso_jxl_lf_global(br)?;
    let ma_orig = lf
        .global_ma_config
        .as_ref()
        .ok_or(DiamError::UnsupportedFormat)?;
    let extra_precision = br.read_bits(2)? as u8;
    if br.read_bits(1)? != 1 {
        return Err(DiamError::UnsupportedFormat);
    }
    let _lf_wp = br.read_bits(1)?;
    let _lf_nb_tr = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let mut dc_grid = [[0i32; 64]; 3];
    for (ch_idx, &plane_idx) in [1usize, 0, 2].iter().enumerate() {
        let mut wp = JxlWpPredictor::new(bw);
        let mut buf = [0i32; 64];
        for y in 0..bh {
            for x in 0..bw {
                let bi = y * bw + x;
                let (ctx, pred_id, offset, multiplier) =
                    ma_orig.eval(&[ch_idx as i32, 1, y as i32, x as i32]);
                let raw_v = ma_orig.decoder.read_varint(br, usize::from(ctx))?;
                let res = unpack_signed(raw_v)
                    .saturating_mul(multiplier as i32)
                    .saturating_add(offset);
                let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&buf, bw, x, y, pred_id, &wp);
                let val = res.saturating_add(pred);
                if let Some((p, sp)) = sc {
                    wp.record(p, sp, val);
                }
                if let Some(s) = buf.get_mut(bi) {
                    *s = val;
                }
                if let Some(s) = dc_grid.get_mut(plane_idx).and_then(|r| r.get_mut(bi)) {
                    *s = val;
                }
            }
        }
    }
    let nb_bits = num_cells.next_power_of_two().trailing_zeros() as usize;
    let nb_blocks = 1usize
        + (if nb_bits > 0 {
            br.read_bits(nb_bits)? as usize
        } else {
            0
        });
    if nb_blocks > num_cells {
        return Err(DiamError::InvalidHeader);
    }
    if br.read_bits(1)? != 1 {
        return Err(DiamError::UnsupportedFormat);
    }
    let _hm_wp = br.read_bits(1)?;
    let _hm_nb_tr = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])?;
    let (xf_ctx, _, xf_off, xf_mul) = ma_orig.eval(&[0, 3, 0, 0]);
    let x_from_y = unpack_signed(ma_orig.decoder.read_varint(br, usize::from(xf_ctx))?)
        .saturating_mul(xf_mul as i32)
        .saturating_add(xf_off);
    let (bf_ctx, _, bf_off, bf_mul) = ma_orig.eval(&[1, 3, 0, 0]);
    let b_from_y = unpack_signed(ma_orig.decoder.read_varint(br, usize::from(bf_ctx))?)
        .saturating_mul(bf_mul as i32)
        .saturating_add(bf_off);
    let mut raw_bi = [0i32; 128];
    let mut bi_wp = JxlWpPredictor::new(nb_blocks);
    for y in 0..2usize {
        for x in 0..nb_blocks {
            let (bi_ctx, bi_pred_id, bi_off, bi_mul) = ma_orig.eval(&[2, 3, y as i32, x as i32]);
            let raw_v = ma_orig.decoder.read_varint(br, usize::from(bi_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(bi_mul as i32)
                .saturating_add(bi_off);
            let (pred, sc) =
                jxl_modular_predict_2x2_to_4x2(&raw_bi, nb_blocks, x, y, bi_pred_id, &bi_wp);
            let val = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                bi_wp.record(p, sp, val);
            }
            if let Some(s) = raw_bi.get_mut(y * nb_blocks + x) {
                *s = val;
            }
        }
    }
    let mut occupied = [false; 64];
    let mut varblocks = [IsoVarblockEntry {
        bx: 0,
        by: 0,
        dct_select: 0,
        hf_mul: 1,
    }; 64];
    let mut num_vb = 0usize;
    let mut quant_field = [1u8; 64];
    let mut data_idx = 0usize;
    for y in 0..bh {
        for x in 0..bw {
            if occupied.get(y * bw + x).copied().unwrap_or(true) {
                continue;
            }
            let dsel = raw_bi.get(data_idx).copied().unwrap_or(0).clamp(0, 26) as u8;
            let hf_mul = raw_bi
                .get(nb_blocks + data_idx)
                .copied()
                .unwrap_or(0)
                .saturating_add(1)
                .clamp(1, 255) as u8;
            data_idx += 1;
            let (dw, dh) = jxl_varblock_dims(dsel)?;
            if x + dw > bw || y + dh > bh {
                return Err(DiamError::InvalidHeader);
            }
            for dy in 0..dh {
                for dx in 0..dw {
                    let ci = (y + dy) * bw + (x + dx);
                    if let Some(o) = occupied.get_mut(ci) {
                        *o = true;
                    }
                    if let Some(q) = quant_field.get_mut(ci) {
                        *q = hf_mul;
                    }
                }
            }
            if let Some(vb) = varblocks.get_mut(num_vb) {
                *vb = IsoVarblockEntry {
                    bx: x,
                    by: y,
                    dct_select: dsel,
                    hf_mul,
                };
            }
            num_vb += 1;
        }
    }
    let mut epf_sharpness = [0u8; 64];
    let mut sh_grid = [0i32; 64];
    let mut sh_wp = JxlWpPredictor::new(bw);
    for y in 0..bh {
        for x in 0..bw {
            let bi = y * bw + x;
            let (sh_ctx, sh_pred_id, sh_off, sh_mul) = ma_orig.eval(&[3, 3, y as i32, x as i32]);
            let raw_v = ma_orig.decoder.read_varint(br, usize::from(sh_ctx))?;
            let res = unpack_signed(raw_v)
                .saturating_mul(sh_mul as i32)
                .saturating_add(sh_off);
            let (pred, sc) = jxl_modular_predict_2x2_to_4x2(&sh_grid, bw, x, y, sh_pred_id, &sh_wp);
            let v = res.saturating_add(pred);
            if let Some((p, sp)) = sc {
                sh_wp.record(p, sp, v);
            }
            if let Some(s) = sh_grid.get_mut(bi) {
                *s = v;
            }
            if let Some(s) = epf_sharpness.get_mut(bi) {
                *s = v.clamp(0, 7) as u8;
            }
        }
    }
    let hf = parse_iso_jxl_hf_global(br)?;
    let precision_scale = 1i32 << (9 - extra_precision.min(3));
    let scale_inv = u64::from(lf.global_scale.max(1)) * u64::from(lf.quant_dc.max(1));
    let dc_step = [
        ((lf.m_lf_unscaled[0] * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64)
            as f32,
        ((lf.m_lf_unscaled[1] * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64)
            as f32,
        ((lf.m_lf_unscaled[2] * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64)
            as f32,
    ];
    let kx_lf =
        lf.ytox + ((i32::from(lf.x_factor_lf) - 128) as f32 / lf.colour_factor.max(1) as f32);
    let kb_lf =
        lf.ytob + ((i32::from(lf.b_factor_lf) - 128) as f32 / lf.colour_factor.max(1) as f32);
    let mut lf_xyb = [[0.0_f32; 64]; 3];
    for bi in 0..num_cells {
        let dy = dc_grid.get(1).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[1];
        let dx = dc_grid
            .first()
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0) as f32
            * dc_step[0]
            + kx_lf * dy;
        let db = dc_grid.get(2).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[2]
            + kb_lf * dy;
        if let Some(s) = lf_xyb.get_mut(0).and_then(|r| r.get_mut(bi)) {
            *s = dx;
        }
        if let Some(s) = lf_xyb.get_mut(1).and_then(|r| r.get_mut(bi)) {
            *s = dy;
        }
        if let Some(s) = lf_xyb.get_mut(2).and_then(|r| r.get_mut(bi)) {
            *s = db;
        }
    }
    let is_zero_ac = !hf.use_ans
        && hf.all_default_dequant_matrices
        && hf.num_histograms == 1
        && hf.prefix_tables.first().is_some_and(|t| t.count <= 1);
    let mut xyb_f = [[0.0_f32; ISO_MAX_DIM * ISO_MAX_DIM]; 3];
    const QUANT_BIAS: [f32; 3] = [1.0 - 0.054_650_072, 1.0 - 0.070_054_5, 1.0 - 0.049_935_102];
    let qm_scale = [
        jxl_powi_0_8(i32::from(fh.x_qm_scale) - 2),
        1.0_f32,
        jxl_powi_0_8(i32::from(fh.b_qm_scale) - 2),
    ];
    let kx_hf = if fh.do_ycbcr {
        0.0
    } else {
        lf.ytox + (x_from_y as f32 / lf.colour_factor.max(1) as f32)
    };
    let kb_hf = if fh.do_ycbcr {
        0.0
    } else {
        lf.ytob + (b_from_y as f32 / lf.colour_factor.max(1) as f32)
    };
    let mut ac_order = [(0u16, 0u16); 1024];
    let mut block_c = [[0.0_f32; 1024]; 3];
    let mut dm_buf = [1.0_f32; 1024];
    let mut ans_state = if !is_zero_ac && hf.ans_hist.is_some() {
        br.read_bits(32)?
    } else {
        0
    };
    let ans_cfg = hf.hybrid_cfgs.first().copied().unwrap_or(HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 2,
        lsb_in_token: 0,
    });
    for vbi in 0..num_vb {
        let Some(vb) = varblocks.get(vbi).copied() else {
            continue;
        };
        let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
        let (vw, vh) = (w8 * 8, h8 * 8);
        let total = vw * vh;
        let num_llf = w8 * h8;
        let tr = jxl_varblock_need_transpose(vb.dct_select);
        for c in &mut block_c {
            if let Some(s) = c.get_mut(..total) {
                s.fill(0.0);
            }
        }
        if !is_zero_ac {
            jxl_fill_natural_order(
                vw,
                vh,
                ac_order.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
            );
            let hf_mul_f = f32::from(vb.hf_mul.max(1));
            for &plane in &[1usize, 0, 2] {
                let nz_tok = if let Some(ah) = hf.ans_hist.as_ref() {
                    ah.read_symbol(br, &mut ans_state)?
                } else {
                    hf.prefix_tables
                        .first()
                        .ok_or(DiamError::InvalidHeader)?
                        .decode_sym(br)?
                };
                let mut rem = ans_cfg.decode_spec(nz_tok, br)?;
                if rem == 0 {
                    continue;
                }
                jxl_default_dequant_for_type(
                    vb.dct_select,
                    plane,
                    dm_buf.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                );
                let mul = 65536.0_f32 / (f32::from(lf.global_scale.max(1)) * hf_mul_f)
                    * qm_scale.get(plane).copied().unwrap_or(1.0);
                let qb = QUANT_BIAS.get(plane).copied().unwrap_or(1.0);
                for &(mut dx, mut dy) in ac_order.iter().take(total).skip(num_llf) {
                    let u_tok = if let Some(ah) = hf.ans_hist.as_ref() {
                        ah.read_symbol(br, &mut ans_state)?
                    } else {
                        hf.prefix_tables
                            .first()
                            .ok_or(DiamError::InvalidHeader)?
                            .decode_sym(br)?
                    };
                    let u = ans_cfg.decode_spec(u_tok, br)?;
                    if u != 0 {
                        let q = unpack_signed(u) as f32;
                        let q_adj = if q.abs() <= 1.0 {
                            q * qb
                        } else {
                            q - 0.145_f32 / q
                        };
                        let (dm_w, dm_h) = (vw.max(vh), vw.min(vh));
                        let m_idx = usize::from(dy) * dm_w + usize::from(dx);
                        let _ = dm_h;
                        let m = dm_buf.get(m_idx).copied().unwrap_or(1.0);
                        if tr {
                            core::mem::swap(&mut dx, &mut dy);
                        }
                        if let Some(s) = block_c
                            .get_mut(plane)
                            .and_then(|pl| pl.get_mut(usize::from(dy) * vw + usize::from(dx)))
                        {
                            *s = q_adj * m * mul;
                        }
                        rem -= 1;
                        if rem == 0 {
                            break;
                        }
                    }
                }
            }
            for k in 0..total {
                let cy = block_c
                    .get(1)
                    .and_then(|pl| pl.get(k))
                    .copied()
                    .unwrap_or(0.0);
                if let Some(cx) = block_c.first_mut().and_then(|pl| pl.get_mut(k)) {
                    *cx += kx_hf * cy;
                }
                if let Some(cb) = block_c.get_mut(2).and_then(|pl| pl.get_mut(k)) {
                    *cb += kb_hf * cy;
                }
            }
        }
        let log_w8 = w8.trailing_zeros() as usize;
        let log_h8 = h8.trailing_zeros() as usize;
        let mut llf = [0.0_f32; 16];
        for p in 0..3usize {
            if num_llf == 1 {
                let dc = lf_xyb
                    .get(p)
                    .and_then(|r| r.get(vb.by * bw + vb.bx))
                    .copied()
                    .unwrap_or(0.0);
                if let Some(s) = block_c.get_mut(p).and_then(|pl| pl.first_mut()) {
                    *s = dc;
                }
            } else {
                for dy in 0..h8 {
                    for dx in 0..w8 {
                        let v = lf_xyb
                            .get(p)
                            .and_then(|r| r.get((vb.by + dy) * bw + (vb.bx + dx)))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(s) = llf.get_mut(dy * w8 + dx) {
                            *s = v;
                        }
                    }
                }
                if let Some(ls) = llf.get_mut(..num_llf) {
                    jxl_dct_2d_rect(ls, w8, h8, true);
                }
                for dy in 0..h8 {
                    for dx in 0..w8 {
                        let sy = JXL_SCALE_F.get(dy << (5 - log_h8)).copied().unwrap_or(1.0);
                        let sx = JXL_SCALE_F.get(dx << (5 - log_w8)).copied().unwrap_or(1.0);
                        let v = llf.get(dy * w8 + dx).copied().unwrap_or(0.0) / (sy * sx);
                        if let Some(s) = block_c.get_mut(p).and_then(|pl| pl.get_mut(dy * vw + dx))
                        {
                            *s = v;
                        }
                    }
                }
            }
            if vb.dct_select == 2 {
                let mut c64 = [0.0_f32; 64];
                let mut o64 = [0.0_f32; 64];
                if let Some(src) = block_c.get(p).and_then(|pl| pl.get(..64)) {
                    c64.copy_from_slice(src);
                }
                jxl_transform_dct2_f32(&c64, &mut o64);
                if let Some(dst) = block_c.get_mut(p).and_then(|pl| pl.get_mut(..64)) {
                    dst.copy_from_slice(&o64);
                }
            } else if let Some(pl) = block_c.get_mut(p).and_then(|pl| pl.get_mut(..total)) {
                jxl_dct_2d_rect(pl, vw, vh, false);
            }
        }
        for dy in 0..vh {
            for dx in 0..vw {
                let dst_idx = (vb.by * 8 + dy) * pw + (vb.bx * 8 + dx);
                let src_idx = dy * vw + dx;
                for p in 0..3usize {
                    let v = block_c
                        .get(p)
                        .and_then(|pl| pl.get(src_idx))
                        .copied()
                        .unwrap_or(0.0);
                    if let Some(d) = xyb_f.get_mut(p).and_then(|pl| pl.get_mut(dst_idx)) {
                        *d = v;
                    }
                }
            }
        }
    }
    if !is_zero_ac && hf.ans_hist.is_some() && ans_state != 0x130000 {
        return Err(DiamError::InvalidHeader);
    }
    if fh.gab {
        jxl_apply_gabor_grid(&mut xyb_f, pw, ph, fh.gab_weights);
    }
    if fh.epf_iters > 0 {
        let mut epf_sigma = [0.0_f32; 64];
        let base = fh.epf_sigma_quant_mul * 65536.0_f32 / f32::from(lf.global_scale.max(1));
        for bi in 0..num_cells {
            let hf_mul = f32::from(quant_field.get(bi).copied().unwrap_or(1).max(1));
            let sh = usize::from(epf_sharpness.get(bi).copied().unwrap_or(0).min(7));
            let lut = fh.epf_sharp_lut.get(sh).copied().unwrap_or(0.0);
            if let Some(s) = epf_sigma.get_mut(bi) {
                *s = (base / hf_mul) * lut;
            }
        }
        jxl_apply_epf_grid(&mut xyb_f, pw, ph, bw, &epf_sigma, fh);
    }
    match dst {
        super::JxlPixelDst::Rgba8(dst_rgba) => {
            if fh.do_ycbcr {
                jxl_ycbcr_f32_to_rgba8_crop(&xyb_f, pw, wi, hi, fh.jpeg_upsampling, dst_rgba)?;
            } else {
                iso_jxl_xyb_f32_to_rgba8_crop(&xyb_f, pw, wi, hi, dst_rgba)?;
            }
        }
        super::JxlPixelDst::Rgba16(dst_rgba16) => {
            for y in 0..hi {
                let row_start = y * pw;
                let row_end = row_start + wi;
                let dst_start = y * wi * 4;
                let dst_end = dst_start + wi * 4;
                if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                    xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                    dst_rgba16.get_mut(dst_start..dst_end),
                ) {
                    crate::jxl::simd::xyb_to_color_rgba16_row(
                        rx,
                        ry,
                        rb,
                        &meta.colour_encoding,
                        dst_row,
                    );
                }
            }
        }
        super::JxlPixelDst::RgbaF32(dst_f32) => {
            for y in 0..hi {
                let row_start = y * pw;
                let row_end = row_start + wi;
                let dst_start = y * wi * 4;
                let dst_end = dst_start + wi * 4;
                if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                    xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                    dst_f32.get_mut(dst_start..dst_end),
                ) {
                    crate::jxl::simd::xyb_to_color_rgba_f32_row(
                        rx,
                        ry,
                        rb,
                        &meta.colour_encoding,
                        dst_row,
                    );
                }
            }
        }
    }
    Ok((width, height))
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments, clippy::large_unopt_stack_frames)]
#[cfg(feature = "alloc")]
pub(super) fn decode_iso_jxl_vardct_multigroup<R: super::JxlParallelRunner + ?Sized>(
    toc: &IsoJxlToc,
    fh_slice: &[u8],
    width: u32,
    height: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    group_dim: u32,
    dst: &mut super::JxlPixelDst<'_>,
    runner: &R,
    ref_frames: &[Option<IsoJxlReferenceFrame>; 4],
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let gdim = usize::try_from(group_dim).map_err(|_| DiamError::UnsupportedFormat)?;
    if wi == 0 || hi == 0 || gdim == 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let bw = wi.div_ceil(8);
    let bh = hi.div_ceil(8);
    let pw = bw.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let ph = bh.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let num_cells = bw.checked_mul(bh).ok_or(DiamError::InvalidHeader)?;
    let required = wi
        .checked_mul(hi)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DiamError::InvalidHeader)?;
    match dst {
        super::JxlPixelDst::Rgba8(b) if b.len() < required => {
            return Err(DiamError::OutputBufferTooSmall);
        }
        super::JxlPixelDst::Rgba16(b) if b.len() < required => {
            return Err(DiamError::OutputBufferTooSmall);
        }
        super::JxlPixelDst::RgbaF32(b) if b.len() < required => {
            return Err(DiamError::OutputBufferTooSmall);
        }
        _ => {}
    }

    // 1. LfGlobal
    let mut lf_br = LsbBitReader::new(toc.lf_global(fh_slice)?);
    let all_default_dequant = lf_br.read_bits(1)? == 1;
    let (m_x_lf, m_y_lf, m_b_lf) = if !all_default_dequant {
        (
            f16_bits_to_f32(lf_br.read_bits(16)? as u16),
            f16_bits_to_f32(lf_br.read_bits(16)? as u16),
            f16_bits_to_f32(lf_br.read_bits(16)? as u16),
        )
    } else {
        (1.0_f32 / 32.0, 1.0_f32 / 4.0, 1.0_f32 / 2.0)
    };
    let global_scale = lf_br.read_u32_var([11, 11, 12, 16], [1, 2049, 4097, 8193])? as u16;
    let quant_dc = lf_br.read_u32_var([0, 5, 8, 16], [16, 1, 1, 1])? as u16;
    if global_scale == 0 || quant_dc == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let bcm = IsoJxlBlockContextMap::parse(&mut lf_br)?;
    let all_default_corr = lf_br.read_bits(1)? == 1;
    let (colour_factor, ytox, ytob, x_factor_lf, b_factor_lf) = if !all_default_corr {
        let cf = lf_br.read_u32_var([0, 0, 8, 16], [84, 256, 2, 258])?;
        let base_x = lf_br.read_bits(16)? as u16;
        let base_b = lf_br.read_bits(16)? as u16;
        let xf = lf_br.read_bits(8)? as u8;
        let bf = lf_br.read_bits(8)? as u8;
        (
            cf.max(1),
            f16_bits_to_f32(base_x),
            f16_bits_to_f32(base_b),
            xf,
            bf,
        )
    } else {
        (84, 0.0, 1.0, 128, 128)
    };
    let global_ma_present = lf_br.read_bits(1)? == 1;
    let mut global_ma = if global_ma_present {
        Some(IsoModMaConfig::parse(&mut lf_br)?)
    } else {
        None
    };
    let patches_dict = if fh.has_patches() {
        Some(parse_iso_jxl_patches_dictionary(&mut lf_br)?)
    } else {
        None
    };
    let splines_bundle = if fh.has_splines() {
        Some(parse_iso_jxl_splines_bundle(&mut lf_br)?)
    } else {
        None
    };
    let noise_params = if fh.has_noise() {
        Some(parse_iso_jxl_noise_params(&mut lf_br)?)
    } else {
        None
    };

    // 2. LfGroups (DC + HfMetadata)
    let lf_group_dim = gdim.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let lf_bw = lf_group_dim / 8;
    let num_lf_x = wi.div_ceil(lf_group_dim);
    let mut dc_grid = [
        alloc::vec![0i32; num_cells],
        alloc::vec![0i32; num_cells],
        alloc::vec![0i32; num_cells],
    ];
    let mut extra_prec = alloc::vec![0u8; toc.num_lf_groups.max(1)];
    let mut quant_field = alloc::vec![1u8; num_cells];
    let mut epf_sharpness = alloc::vec![0u8; num_cells];
    let cfl_w = bw.div_ceil(8);
    let cfl_h = bh.div_ceil(8);
    let mut x_from_y_grid = alloc::vec![0i32; cfl_w * cfl_h];
    let mut b_from_y_grid = alloc::vec![0i32; cfl_w * cfl_h];
    let mut varblocks = alloc::vec::Vec::<IsoVarblockEntry>::new();

    for lf_idx in 0..toc.num_lf_groups {
        let lgx = lf_idx % num_lf_x;
        let lgy = lf_idx / num_lf_x;
        let bx0 = lgx.saturating_mul(lf_bw);
        let by0 = lgy.saturating_mul(lf_bw);
        let l_bw = bw.saturating_sub(bx0).min(lf_bw);
        let l_bh = bh.saturating_sub(by0).min(lf_bw);
        if l_bw == 0 || l_bh == 0 {
            continue;
        }
        let mut lg_br = LsbBitReader::new(toc.lf_group(fh_slice, lf_idx)?);
        let ep = lg_br.read_bits(2)? as u8;
        if let Some(s) = extra_prec.get_mut(lf_idx) {
            *s = ep;
        }
        // DC channels: [Y, X, B]
        let mut dc_arena = IsoModArena::new();
        let (dc_chs, dc_n) = decode_iso_jxl_modular_substream(
            &mut lg_br,
            global_ma.as_mut(),
            &[(l_bw, l_bh), (l_bw, l_bh), (l_bw, l_bh)],
            meta.bits_per_sample,
            i32::try_from(1 + lf_idx).map_err(|_| DiamError::InvalidHeader)?,
            &mut dc_arena,
        )?;
        if dc_n < 3 {
            return Err(DiamError::InvalidHeader);
        }
        for (ch_i, &plane_i) in [1usize, 0, 2].iter().enumerate() {
            let ch = dc_chs.get(ch_i).copied().unwrap_or_default();
            for dy in 0..l_bh {
                for dx in 0..l_bw {
                    let v = dc_arena
                        .data
                        .get(ch.offset + dy * ch.width + dx)
                        .copied()
                        .unwrap_or(0);
                    if let Some(slot) = dc_grid
                        .get_mut(plane_i)
                        .and_then(|g| g.get_mut((by0 + dy) * bw + (bx0 + dx)))
                    {
                        *slot = v;
                    }
                }
            }
        }
        // HfMetadata
        let lf_cells = l_bw * l_bh;
        let nb_bits = if lf_cells > 1 {
            (lf_cells - 1).next_power_of_two().trailing_zeros() as usize
        } else {
            0
        };
        let nb_blocks = 1usize
            + (if nb_bits > 0 {
                lg_br.read_bits(nb_bits)? as usize
            } else {
                0
            });
        let cw = l_bw.div_ceil(8);
        let ch_cfl = l_bh.div_ceil(8);
        let mut hf_meta_arena = IsoModArena::new();
        let (hm_chs, hm_n) = match decode_iso_jxl_modular_substream(
            &mut lg_br,
            global_ma.as_mut(),
            &[(cw, ch_cfl), (cw, ch_cfl), (nb_blocks, 2), (l_bw, l_bh)],
            meta.bits_per_sample,
            i32::try_from(1 + 2 * toc.num_lf_groups + lf_idx)
                .map_err(|_| DiamError::InvalidHeader)?,
            &mut hf_meta_arena,
        ) {
            Ok(v) => v,
            Err(e) => {
                return Err(e);
            }
        };
        if hm_n < 4 {
            return Err(DiamError::InvalidHeader);
        }
        let xf_ch = hm_chs.first().copied().unwrap_or_default();
        let bf_ch = hm_chs.get(1).copied().unwrap_or_default();
        let bi_ch = hm_chs.get(2).copied().unwrap_or_default();
        let sh_ch = hm_chs.get(3).copied().unwrap_or_default();
        for dy in 0..ch_cfl {
            for dx in 0..cw {
                let dst = (by0 / 8 + dy) * cfl_w + (bx0 / 8 + dx);
                if let Some(s) = x_from_y_grid.get_mut(dst) {
                    *s = hf_meta_arena
                        .data
                        .get(xf_ch.offset + dy * xf_ch.width + dx)
                        .copied()
                        .unwrap_or(0);
                }
                if let Some(s) = b_from_y_grid.get_mut(dst) {
                    *s = hf_meta_arena
                        .data
                        .get(bf_ch.offset + dy * bf_ch.width + dx)
                        .copied()
                        .unwrap_or(0);
                }
            }
        }
        for dy in 0..l_bh {
            for dx in 0..l_bw {
                let sh_v = hf_meta_arena
                    .data
                    .get(sh_ch.offset + dy * sh_ch.width + dx)
                    .copied()
                    .unwrap_or(0)
                    .clamp(0, 7) as u8;
                if let Some(s) = epf_sharpness.get_mut((by0 + dy) * bw + (bx0 + dx)) {
                    *s = sh_v;
                }
            }
        }
        let mut occupied = alloc::vec![false; lf_cells];
        let mut data_idx = 0usize;
        for dy in 0..l_bh {
            for dx in 0..l_bw {
                if occupied.get(dy * l_bw + dx).copied().unwrap_or(true) {
                    continue;
                }
                let dsel = hf_meta_arena
                    .data
                    .get(bi_ch.offset + data_idx)
                    .copied()
                    .unwrap_or(0)
                    .clamp(0, 26) as u8;
                let hf_mul = hf_meta_arena
                    .data
                    .get(bi_ch.offset + bi_ch.width + data_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(1)
                    .clamp(1, 255) as u8;
                data_idx += 1;
                let (dw, dh) = jxl_varblock_dims(dsel)?;
                if dx + dw > l_bw || dy + dh > l_bh {
                    return Err(DiamError::InvalidHeader);
                }
                for y2 in 0..dh {
                    for x2 in 0..dw {
                        if let Some(o) = occupied.get_mut((dy + y2) * l_bw + (dx + x2)) {
                            *o = true;
                        }
                        if let Some(q) = quant_field.get_mut((by0 + dy + y2) * bw + (bx0 + dx + x2))
                        {
                            *q = hf_mul;
                        }
                    }
                }
                varblocks.push(IsoVarblockEntry {
                    bx: bx0 + dx,
                    by: by0 + dy,
                    dct_select: dsel,
                    hf_mul,
                });
            }
        }
    }

    // 3. HfGlobal
    let mut hf_br = LsbBitReader::new(toc.hf_global(fh_slice)?);
    let all_default_dqm = hf_br.read_bits(1)? == 1;
    if !all_default_dqm {
        return Err(DiamError::UnsupportedFormat);
    }
    let num_hf_presets = if toc.num_groups > 1 {
        let bits = (toc.num_groups - 1).next_power_of_two().trailing_zeros() as usize;
        1usize
            + (if bits > 0 {
                hf_br.read_bits(bits)? as usize
            } else {
                0
            })
    } else {
        1usize
    };
    let num_hf_dists = num_hf_presets
        .checked_mul(495)
        .and_then(|v| v.checked_mul(bcm.num_block_clusters))
        .ok_or(DiamError::InvalidHeader)?;
    #[allow(clippy::type_complexity)]
    let mut hf_passes: alloc::vec::Vec<(
        [[Option<alloc::vec::Vec<usize>>; 3]; 13],
        IsoModDecoder,
    )> = alloc::vec::Vec::with_capacity(toc.num_passes);
    for _pass_idx in 0..toc.num_passes {
        let used_orders = hf_br.read_u32_var([0, 0, 0, 13], [0x5F, 0x13, 0x00, 0])?;
        let mut coeff_orders: [[Option<alloc::vec::Vec<usize>>; 3]; 13] = Default::default();
        if used_orders != 0 {
            const ORDER_SIZES: [usize; 13] = [
                64, 64, 256, 1024, 128, 256, 512, 4096, 2048, 16384, 8192, 65536, 32768,
            ];
            let mut ord_dec = IsoModDecoder::parse(&mut hf_br, 8)?;
            ord_dec.begin(&mut hf_br)?;
            for (b, &n) in ORDER_SIZES.iter().enumerate() {
                if (used_orders & (1u32 << b)) == 0 {
                    continue;
                }
                let skip = n / 64;
                for plane in 0..3usize {
                    let ctx_end = iso_jxl_ceil_log2_nonzero(n as u32).min(7);
                    let end = ord_dec.read_varint(&mut hf_br, ctx_end)? as usize;
                    if end > n.saturating_sub(skip) {
                        return Err(DiamError::InvalidHeader);
                    }
                    let mut lehmer = alloc::vec![0usize; n];
                    let mut last = 0u32;
                    for i in skip..(skip + end) {
                        let ctx = iso_jxl_ceil_log2_nonzero(last).min(7);
                        let val = ord_dec.read_varint(&mut hf_br, ctx)?;
                        if (val as usize) >= n.saturating_sub(i) {
                            return Err(DiamError::InvalidHeader);
                        }
                        if let Some(s) = lehmer.get_mut(i) {
                            *s = val as usize;
                        }
                        last = val;
                    }
                    // Decode Lehmer code to permutation (only needed for n <= 1024).
                    if n <= 1024 {
                        let mut avail: alloc::vec::Vec<usize> = (0..n).collect();
                        let mut perm = alloc::vec::Vec::with_capacity(n);
                        for &l in &lehmer {
                            if l < avail.len() {
                                perm.push(avail.remove(l));
                            } else {
                                return Err(DiamError::InvalidHeader);
                            }
                        }
                        if let Some(slot) = coeff_orders.get_mut(b).and_then(|r| r.get_mut(plane)) {
                            *slot = Some(perm);
                        }
                    }
                }
            }
            ord_dec.finalize()?;
        }
        let hf_dec = IsoModDecoder::parse(&mut hf_br, num_hf_dists)?;
        hf_passes.push((coeff_orders, hf_dec));
    }

    // 4. Compute LF XYB values
    let mut lf_xyb = [
        alloc::vec![0.0_f32; num_cells],
        alloc::vec![0.0_f32; num_cells],
        alloc::vec![0.0_f32; num_cells],
    ];
    let ep0 = extra_prec.first().copied().unwrap_or(0).min(3);
    let precision_scale = 1i32 << (9 - ep0);
    let scale_inv = u64::from(global_scale.max(1)) * u64::from(quant_dc.max(1));
    let dc_step = [
        ((m_x_lf / 128.0 * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_y_lf / 128.0 * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
        ((m_b_lf / 128.0 * 128.0) as f64 * f64::from(precision_scale) / scale_inv as f64) as f32,
    ];
    for bi in 0..num_cells {
        let dy = dc_grid.get(1).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[1];
        let dx = dc_grid
            .first()
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0) as f32
            * dc_step[0];
        let db = dc_grid.get(2).and_then(|r| r.get(bi)).copied().unwrap_or(0) as f32 * dc_step[2];
        if let Some(s) = lf_xyb.get_mut(0).and_then(|r| r.get_mut(bi)) {
            *s = dx;
        }
        if let Some(s) = lf_xyb.get_mut(1).and_then(|r| r.get_mut(bi)) {
            *s = dy;
        }
        if let Some(s) = lf_xyb.get_mut(2).and_then(|r| r.get_mut(bi)) {
            *s = db;
        }
    }
    let kx_lf = ytox + ((i32::from(x_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    let kb_lf = ytob + ((i32::from(b_factor_lf) - 128) as f32 / colour_factor.max(1) as f32);
    for bi in 0..num_cells {
        let dy = lf_xyb
            .get(1)
            .and_then(|r| r.get(bi))
            .copied()
            .unwrap_or(0.0);
        if let Some(s) = lf_xyb.get_mut(0).and_then(|r| r.get_mut(bi)) {
            *s += kx_lf * dy;
        }
        if let Some(s) = lf_xyb.get_mut(2).and_then(|r| r.get_mut(bi)) {
            *s += kb_lf * dy;
        }
    }
    if bw > 2 && bh > 2 {
        const SCALE_SELF: f32 = 0.052_262_735;
        const SCALE_SIDE: f32 = 0.203_451_4;
        const SCALE_DIAG: f32 = 0.033_482_92;
        let lf_thr = [
            (512.0 * m_x_lf as f64 / scale_inv as f64) as f32,
            (512.0 * m_y_lf as f64 / scale_inv as f64) as f32,
            (512.0 * m_b_lf as f64 / scale_inv as f64) as f32,
        ];
        let orig_lf = lf_xyb.clone();
        for y in 1..(bh - 1) {
            for x in 1..(bw - 1) {
                let mut wa = [0.0_f32; 3];
                let mut self_v = [0.0_f32; 3];
                let mut gap = 0.5_f32;
                for c in 0..3usize {
                    let g = orig_lf.get(c);
                    let sv = g.and_then(|r| r.get(y * bw + x)).copied().unwrap_or(0.0);
                    let side = g
                        .and_then(|r| r.get(y * bw + x - 1))
                        .copied()
                        .unwrap_or(0.0)
                        + g.and_then(|r| r.get(y * bw + x + 1))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y - 1) * bw + x))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y + 1) * bw + x))
                            .copied()
                            .unwrap_or(0.0);
                    let diag = g
                        .and_then(|r| r.get((y - 1) * bw + x - 1))
                        .copied()
                        .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y - 1) * bw + x + 1))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y + 1) * bw + x - 1))
                            .copied()
                            .unwrap_or(0.0)
                        + g.and_then(|r| r.get((y + 1) * bw + x + 1))
                            .copied()
                            .unwrap_or(0.0);
                    let w = sv * SCALE_SELF + side * SCALE_SIDE + diag * SCALE_DIAG;
                    let thr = lf_thr.get(c).copied().unwrap_or(1.0).max(f32::EPSILON);
                    let gt = (w - sv).abs() / thr;
                    gap = gap.max(gt);
                    if let Some(d) = wa.get_mut(c) {
                        *d = w;
                    }
                    if let Some(d) = self_v.get_mut(c) {
                        *d = sv;
                    }
                }
                let gap_scale = (3.0 - 4.0 * gap).max(0.0);
                for c in 0..3usize {
                    let w = wa.get(c).copied().unwrap_or(0.0);
                    let sv = self_v.get(c).copied().unwrap_or(0.0);
                    if let Some(d) = lf_xyb.get_mut(c).and_then(|r| r.get_mut(y * bw + x)) {
                        *d = (w - sv) * gap_scale + sv;
                    }
                }
            }
        }
    }

    // 5. PassGroups (AC coefficients + IDCT)
    let mut xyb_f = [
        alloc::vec![0.0_f32; pw * ph],
        alloc::vec![0.0_f32; pw * ph],
        alloc::vec![0.0_f32; pw * ph],
    ];
    const QUANT_BIAS: [f32; 3] = [1.0 - 0.054_650_072, 1.0 - 0.070_054_5, 1.0 - 0.049_935_102];
    let qm_scale = [
        jxl_powi_0_8(i32::from(fh.x_qm_scale) - 2),
        1.0_f32,
        jxl_powi_0_8(i32::from(fh.b_qm_scale) - 2),
    ];
    type DecodedVarDctGroup = (usize, usize, usize, usize, [alloc::vec::Vec<f32>; 3]);
    let num_groups_x = wi.div_ceil(gdim);
    let g_bw = gdim / 8;
    let mut dequant_cache: alloc::vec::Vec<Option<[[f32; 1024]; 3]>> = alloc::vec![None; 27];
    for vb in &varblocks {
        let sel = usize::from(vb.dct_select);
        if let Some(entry) = dequant_cache.get_mut(sel)
            && entry.is_none()
            && let Ok((w8, h8)) = jxl_varblock_dims(vb.dct_select)
        {
            let total = (w8 * 8) * (h8 * 8);
            let mut planes = [[1.0_f32; 1024]; 3];
            for (p, plane_buf) in planes.iter_mut().enumerate() {
                if let Some(dst) = plane_buf.get_mut(..total) {
                    jxl_default_dequant_for_type(vb.dct_select, p, dst);
                }
            }
            *entry = Some(planes);
        }
    }

    let decode_one_group = |group: usize| -> Result<DecodedVarDctGroup, DiamError> {
        let gx = group % num_groups_x;
        let gy = group / num_groups_x;
        let gbx0 = gx * g_bw;
        let gby0 = gy * g_bw;
        let gbx1 = (gbx0 + g_bw).min(bw);
        let gby1 = (gby0 + g_bw).min(bh);
        let gpw = (gbx1 - gbx0) * 8;
        let gph = (gby1 - gby0) * 8;
        let mut g_xyb = [
            alloc::vec![0.0_f32; gpw * gph],
            alloc::vec![0.0_f32; gpw * gph],
            alloc::vec![0.0_f32; gpw * gph],
        ];
        let mut ac_order = [(0u16, 0u16); 1024];
        let mut cached_order_dims = (0usize, 0usize);
        let mut block_c = [[0.0_f32; 1024]; 3];
        let mut dm_buf = [1.0_f32; 1024];
        let group_vbs: alloc::vec::Vec<IsoVarblockEntry> = varblocks
            .iter()
            .copied()
            .filter(|vb| vb.bx >= gbx0 && vb.bx < gbx1 && vb.by >= gby0 && vb.by < gby1)
            .collect();
        let lg_bw = gbx1 - gbx0;
        if toc.num_passes == 1 {
            let (coeff_orders, hf_dec_tables) =
                hf_passes.first().ok_or(DiamError::InvalidHeader)?;
            let mut hf_dec = hf_dec_tables.cursor();
            let mut pg_br = LsbBitReader::new(toc.pass_group(fh_slice, 0, group)?);
            let preset_idx = if num_hf_presets > 1 {
                let bits = (num_hf_presets - 1).next_power_of_two().trailing_zeros() as usize;
                if bits > 0 {
                    pg_br.read_bits(bits)? as usize
                } else {
                    0
                }
            } else {
                0
            };
            let preset_base = preset_idx * 495 * bcm.num_block_clusters;
            let mut nz_grid = [
                alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
                alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
                alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
            ];
            let pass_shift = u32::from(fh.pass_shifts.first().copied().unwrap_or(0));
            let base_mul = 65536.0_f32 / f32::from(global_scale.max(1));
            hf_dec.begin(&mut pg_br)?;
            for vb in &group_vbs {
                let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
                let (vw, vh) = (w8 * 8, h8 * 8);
                let (mw, mh) = (vw.max(vh), vw.min(vh));
                let total = vw * vh;
                let num_llf = w8 * h8;
                let tr = jxl_varblock_need_transpose(vb.dct_select);
                let hf_mul_f = f32::from(vb.hf_mul.max(1));
                let lbx = vb.bx - gbx0;
                let lby = vb.by - gby0;
                let cell_idx = vb.by * bw + vb.bx;
                let lf_dc = [
                    dc_grid
                        .first()
                        .and_then(|g| g.get(cell_idx))
                        .copied()
                        .unwrap_or(0),
                    dc_grid
                        .get(1)
                        .and_then(|g| g.get(cell_idx))
                        .copied()
                        .unwrap_or(0),
                    dc_grid
                        .get(2)
                        .and_then(|g| g.get(cell_idx))
                        .copied()
                        .unwrap_or(0),
                ];
                let order_id = match vb.dct_select {
                    0 => 0,
                    1..=3 | 12..=17 => 1,
                    4 => 2,
                    5 => 3,
                    6 | 7 => 4,
                    8 | 9 => 5,
                    10 | 11 => 6,
                    18 => 7,
                    19 | 20 => 8,
                    21 => 9,
                    22 | 23 => 10,
                    24 => 11,
                    _ => 12,
                };
                if (mw, mh) != cached_order_dims {
                    jxl_fill_natural_order(
                        mw,
                        mh,
                        ac_order.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                    );
                    cached_order_dims = (mw, mh);
                }
                for plane_buf in &mut block_c {
                    if let Some(s) = plane_buf.get_mut(..total) {
                        s.fill(0.0);
                    }
                }
                for &plane in &[1usize, 0, 2] {
                    let p_nz = nz_grid.get(plane);
                    let nz_pred = if lbx > 0 && lby > 0 {
                        (p_nz
                            .and_then(|g| g.get((lby - 1) * lg_bw + lbx))
                            .copied()
                            .unwrap_or(0)
                            + p_nz
                                .and_then(|g| g.get(lby * lg_bw + (lbx - 1)))
                                .copied()
                                .unwrap_or(0))
                        .div_ceil(2)
                    } else if lby > 0 {
                        p_nz.and_then(|g| g.get((lby - 1) * lg_bw + lbx))
                            .copied()
                            .unwrap_or(0)
                    } else if lbx > 0 {
                        p_nz.and_then(|g| g.get(lby * lg_bw + (lbx - 1)))
                            .copied()
                            .unwrap_or(0)
                    } else {
                        32
                    };
                    let ctx_plane = match plane {
                        1 => 0,
                        0 => 1,
                        _ => 2,
                    };
                    let bctx = bcm.block_ctx(order_id, ctx_plane, vb.hf_mul, lf_dc);
                    let nz_ctx = preset_base
                        + IsoJxlBlockContextMap::nonzero_ctx(nz_pred, bctx, bcm.num_block_clusters);
                    let mut rem = hf_dec.read_varint(&mut pg_br, nz_ctx)?;
                    let nz_store = (rem + num_llf as u32 - 1) / (num_llf as u32).max(1);
                    if let Some(pg) = nz_grid.get_mut(plane) {
                        for dy in 0..h8 {
                            for dx in 0..w8 {
                                if let Some(s) = pg.get_mut((lby + dy) * lg_bw + (lbx + dx)) {
                                    *s = nz_store;
                                }
                            }
                        }
                    }
                    if rem == 0 {
                        continue;
                    }
                    let dm_slice: &[f32] = if let Some(cached) = dequant_cache
                        .get(usize::from(vb.dct_select))
                        .and_then(|e| e.as_ref())
                        .and_then(|p| p.get(plane))
                        .and_then(|s| s.get(..total))
                    {
                        cached
                    } else {
                        jxl_default_dequant_for_type(
                            vb.dct_select,
                            plane,
                            dm_buf.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                        );
                        dm_buf.get(..total).ok_or(DiamError::InvalidHeader)?
                    };
                    let mul = base_mul / hf_mul_f * qm_scale.get(plane).copied().unwrap_or(1.0);
                    let qb = QUANT_BIAS.get(plane).copied().unwrap_or(1.0);
                    let perm_opt = coeff_orders
                        .get(order_id)
                        .and_then(|r| r.get(plane))
                        .and_then(|o| o.as_deref());
                    let mut prev_nz = (rem as usize) <= (total / 16);
                    for k in 0..total.saturating_sub(num_llf) {
                        let ord_idx = perm_opt
                            .and_then(|p| p.get(num_llf + k).copied())
                            .unwrap_or(num_llf + k);
                        let (mut dx, mut dy) = ac_order.get(ord_idx).copied().unwrap_or((0, 0));
                        let cctx = preset_base
                            + IsoJxlBlockContextMap::coeff_ctx(
                                rem,
                                k,
                                num_llf,
                                prev_nz,
                                bctx,
                                bcm.num_block_clusters,
                            );
                        let u = hf_dec.read_varint(&mut pg_br, cctx)?;
                        prev_nz = u != 0;
                        if u != 0 {
                            let q_int = unpack_signed(u).saturating_mul(1i32 << pass_shift.min(3));
                            let q = q_int as f32;
                            let q_adj = if q.abs() <= 1.0 {
                                q * qb
                            } else {
                                q - 0.145_f32 / q
                            };
                            let dm_idx = if tr {
                                core::mem::swap(&mut dx, &mut dy);
                                usize::from(dx) * mw + usize::from(dy)
                            } else {
                                usize::from(dy) * vw + usize::from(dx)
                            };
                            let ci = usize::from(dy) * vw + usize::from(dx);
                            let dm = dm_slice.get(dm_idx).copied().unwrap_or(1.0);
                            if let Some(slot) = block_c.get_mut(plane).and_then(|c| c.get_mut(ci)) {
                                *slot = q_adj * mul * dm;
                            }
                            rem = rem.saturating_sub(1);
                            if rem == 0 {
                                break;
                            }
                        }
                    }
                }
                let cfl_idx = (vb.by / 8) * cfl_w + (vb.bx / 8);
                let xfy = x_from_y_grid.get(cfl_idx).copied().unwrap_or(0);
                let bfy = b_from_y_grid.get(cfl_idx).copied().unwrap_or(0);
                let kx_hf = if fh.do_ycbcr {
                    0.0
                } else {
                    ytox + (xfy as f32 / colour_factor.max(1) as f32)
                };
                let kb_hf = if fh.do_ycbcr {
                    0.0
                } else {
                    ytob + (bfy as f32 / colour_factor.max(1) as f32)
                };
                if kx_hf != 0.0 || kb_hf != 0.0 {
                    for i in 0..total {
                        let yv = block_c
                            .get(1)
                            .and_then(|c| c.get(i))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(s) = block_c.get_mut(0).and_then(|c| c.get_mut(i)) {
                            *s += kx_hf * yv;
                        }
                        if let Some(s) = block_c.get_mut(2).and_then(|c| c.get_mut(i)) {
                            *s += kb_hf * yv;
                        }
                    }
                }
                let dst_x = (vb.bx - gbx0) * 8;
                let dst_y = (vb.by - gby0) * 8;
                for plane in 0..3usize {
                    if w8 == 1 && h8 == 1 {
                        if let Some(s) = block_c.get_mut(plane).and_then(|c| c.get_mut(0)) {
                            *s = lf_xyb
                                .get(plane)
                                .and_then(|g| g.get(cell_idx))
                                .copied()
                                .unwrap_or(0.0);
                        }
                    } else {
                        let mut llf = [0.0_f32; 256];
                        let llf_n = w8 * h8;
                        for ly in 0..h8 {
                            for lx in 0..w8 {
                                if let Some(dst) = llf.get_mut(ly * w8 + lx) {
                                    *dst = lf_xyb
                                        .get(plane)
                                        .and_then(|g| g.get((vb.by + ly) * bw + (vb.bx + lx)))
                                        .copied()
                                        .unwrap_or(0.0);
                                }
                            }
                        }
                        if let Some(s) = llf.get_mut(..llf_n) {
                            jxl_dct_2d_rect(s, w8, h8, true);
                        }
                        let logbw = w8.trailing_zeros() as usize;
                        let logbh = h8.trailing_zeros() as usize;
                        for ly in 0..h8 {
                            let sy = jxl_scale_f(ly, 5usize.saturating_sub(logbh));
                            for lx in 0..w8 {
                                let sx = jxl_scale_f(lx, 5usize.saturating_sub(logbw));
                                let v = llf.get(ly * w8 + lx).copied().unwrap_or(0.0) / (sy * sx);
                                if let Some(dst) =
                                    block_c.get_mut(plane).and_then(|c| c.get_mut(ly * vw + lx))
                                {
                                    *dst = v;
                                }
                            }
                        }
                    }
                    if let Some(coeffs) = block_c.get_mut(plane).and_then(|c| c.get_mut(..total)) {
                        jxl_transform_varblock(coeffs, vw, vh, vb.dct_select);
                    }
                    if let (Some(src_p), Some(dst_p)) = (block_c.get(plane), g_xyb.get_mut(plane)) {
                        for py in 0..vh {
                            let s_off = py * vw;
                            let d_off = (dst_y + py) * gpw + dst_x;
                            if let (Some(src_row), Some(dst_row)) = (
                                src_p.get(s_off..s_off + vw),
                                dst_p.get_mut(d_off..d_off + vw),
                            ) {
                                dst_row.copy_from_slice(src_row);
                            }
                        }
                    }
                }
            }
            return Ok((gbx0 * 8, gby0 * 8, gpw, gph, g_xyb));
        }
        let mut group_qcoeffs = alloc::vec![[0i32; 1024]; group_vbs.len() * 3];
        let mut group_nz: alloc::vec::Vec<alloc::vec::Vec<u16>> =
            alloc::vec![alloc::vec::Vec::new(); group_vbs.len() * 3];
        let mut group_coeffs = alloc::vec![[0.0_f32; 1024]; group_vbs.len() * 3];
        for pass in 0..toc.num_passes {
            let (coeff_orders, hf_dec_tables) =
                hf_passes.get(pass).ok_or(DiamError::InvalidHeader)?;
            let mut hf_dec = hf_dec_tables.cursor();
            let mut pg_br = LsbBitReader::new(toc.pass_group(fh_slice, pass, group)?);
            let preset_idx = if num_hf_presets > 1 {
                let bits = (num_hf_presets - 1).next_power_of_two().trailing_zeros() as usize;
                if bits > 0 {
                    pg_br.read_bits(bits)? as usize
                } else {
                    0
                }
            } else {
                0
            };
            let preset_base = preset_idx * 495 * bcm.num_block_clusters;
            let mut nz_grid = [
                alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
                alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
                alloc::vec![0u32; (gbx1 - gbx0) * (gby1 - gby0)],
            ];
            let pass_shift = u32::from(fh.pass_shifts.get(pass).copied().unwrap_or(0));
            hf_dec.begin(&mut pg_br)?;
            for (vi, vb) in group_vbs.iter().enumerate() {
                for &plane in &[1usize, 0, 2] {
                    let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
                    let (vw, vh) = (w8 * 8, h8 * 8);
                    let (mw, mh) = (vw.max(vh), vw.min(vh));
                    let total = vw * vh;
                    let num_llf = w8 * h8;
                    let tr = jxl_varblock_need_transpose(vb.dct_select);
                    jxl_fill_natural_order(
                        mw,
                        mh,
                        ac_order.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                    );
                    let lbx = vb.bx - gbx0;
                    let lby = vb.by - gby0;
                    let cell_idx = vb.by * bw + vb.bx;
                    let lf_dc = [
                        dc_grid
                            .first()
                            .and_then(|g| g.get(cell_idx))
                            .copied()
                            .unwrap_or(0),
                        dc_grid
                            .get(1)
                            .and_then(|g| g.get(cell_idx))
                            .copied()
                            .unwrap_or(0),
                        dc_grid
                            .get(2)
                            .and_then(|g| g.get(cell_idx))
                            .copied()
                            .unwrap_or(0),
                    ];
                    let order_id = match vb.dct_select {
                        0 => 0,
                        1..=3 | 12..=17 => 1,
                        4 => 2,
                        5 => 3,
                        6 | 7 => 4,
                        8 | 9 => 5,
                        10 | 11 => 6,
                        18 => 7,
                        19 | 20 => 8,
                        21 => 9,
                        22 | 23 => 10,
                        24 => 11,
                        _ => 12,
                    };
                    let p_nz = nz_grid.get(plane);
                    let nz_pred = if lbx > 0 && lby > 0 {
                        (p_nz
                            .and_then(|g| g.get((lby - 1) * lg_bw + lbx))
                            .copied()
                            .unwrap_or(0)
                            + p_nz
                                .and_then(|g| g.get(lby * lg_bw + (lbx - 1)))
                                .copied()
                                .unwrap_or(0))
                        .div_ceil(2)
                    } else if lby > 0 {
                        p_nz.and_then(|g| g.get((lby - 1) * lg_bw + lbx))
                            .copied()
                            .unwrap_or(0)
                    } else if lbx > 0 {
                        p_nz.and_then(|g| g.get(lby * lg_bw + (lbx - 1)))
                            .copied()
                            .unwrap_or(0)
                    } else {
                        32
                    };
                    let ctx_plane = match plane {
                        1 => 0,
                        0 => 1,
                        _ => 2,
                    };
                    let bctx = bcm.block_ctx(order_id, ctx_plane, vb.hf_mul, lf_dc);
                    let nz_ctx = preset_base
                        + IsoJxlBlockContextMap::nonzero_ctx(nz_pred, bctx, bcm.num_block_clusters);
                    let mut rem = hf_dec.read_varint(&mut pg_br, nz_ctx)?;
                    let nz_store = (rem + num_llf as u32 - 1) / (num_llf as u32).max(1);
                    if let Some(pg) = nz_grid.get_mut(plane) {
                        for dy in 0..h8 {
                            for dx in 0..w8 {
                                if let Some(s) = pg.get_mut((lby + dy) * lg_bw + (lbx + dx)) {
                                    *s = nz_store;
                                }
                            }
                        }
                    }
                    if rem == 0 {
                        continue;
                    }
                    let perm_opt = coeff_orders
                        .get(order_id)
                        .and_then(|r| r.get(plane))
                        .and_then(|o| o.as_deref());
                    let mut prev_nz = (rem as usize) <= (total / 16);
                    for k in 0..total.saturating_sub(num_llf) {
                        let ord_idx = perm_opt
                            .and_then(|p| p.get(num_llf + k).copied())
                            .unwrap_or(num_llf + k);
                        let (mut dx, mut dy) = ac_order.get(ord_idx).copied().unwrap_or((0, 0));
                        let cctx = preset_base
                            + IsoJxlBlockContextMap::coeff_ctx(
                                rem,
                                k,
                                num_llf,
                                prev_nz,
                                bctx,
                                bcm.num_block_clusters,
                            );
                        let u = hf_dec.read_varint(&mut pg_br, cctx)?;
                        prev_nz = u != 0;
                        if u != 0 {
                            let q_delta =
                                unpack_signed(u).saturating_mul(1i32 << pass_shift.min(3));
                            if tr {
                                core::mem::swap(&mut dx, &mut dy);
                            }
                            let ci = usize::from(dy) * vw + usize::from(dx);
                            if let Some(slot) = group_qcoeffs
                                .get_mut(vi * 3 + plane)
                                .and_then(|c| c.get_mut(ci))
                            {
                                if *slot == 0
                                    && let Some(nz_list) = group_nz.get_mut(vi * 3 + plane)
                                {
                                    nz_list.push(ci as u16);
                                }
                                *slot = slot.saturating_add(q_delta);
                            }
                            rem = rem.saturating_sub(1);
                            if rem == 0 {
                                break;
                            }
                        }
                    }
                }
            }
        }
        // Dequantize accumulated integer AC coefficients across all passes.
        for (vi, vb) in group_vbs.iter().enumerate() {
            let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
            let (vw, vh) = (w8 * 8, h8 * 8);
            let (mw, _mh) = (vw.max(vh), vw.min(vh));
            let total = vw * vh;
            let tr = jxl_varblock_need_transpose(vb.dct_select);
            let hf_mul_f = f32::from(vb.hf_mul.max(1));
            for &plane in &[1usize, 0, 2] {
                let dm_slice: &[f32] = if let Some(cached) = dequant_cache
                    .get(usize::from(vb.dct_select))
                    .and_then(|e| e.as_ref())
                    .and_then(|p| p.get(plane))
                    .and_then(|s| s.get(..total))
                {
                    cached
                } else {
                    jxl_default_dequant_for_type(
                        vb.dct_select,
                        plane,
                        dm_buf.get_mut(..total).ok_or(DiamError::InvalidHeader)?,
                    );
                    dm_buf.get(..total).ok_or(DiamError::InvalidHeader)?
                };
                let mul = 65536.0_f32 / (f32::from(global_scale.max(1)) * hf_mul_f)
                    * qm_scale.get(plane).copied().unwrap_or(1.0);
                let qb = QUANT_BIAS.get(plane).copied().unwrap_or(1.0);
                let Some(nz_list) = group_nz.get(vi * 3 + plane) else {
                    continue;
                };
                for &ci_u16 in nz_list {
                    let ci = usize::from(ci_u16);
                    let q_int = group_qcoeffs
                        .get(vi * 3 + plane)
                        .and_then(|c| c.get(ci))
                        .copied()
                        .unwrap_or(0);
                    if q_int == 0 {
                        continue;
                    }
                    let q = q_int as f32;
                    let q_adj = if q.abs() <= 1.0 {
                        q * qb
                    } else {
                        q - 0.145_f32 / q
                    };
                    let dm_idx = if tr {
                        let dy = ci / vw;
                        let dx = ci % vw;
                        dx * mw + dy
                    } else {
                        ci
                    };
                    let dm = dm_slice.get(dm_idx).copied().unwrap_or(1.0);
                    if let Some(slot) = group_coeffs
                        .get_mut(vi * 3 + plane)
                        .and_then(|c| c.get_mut(ci))
                    {
                        *slot = q_adj * mul * dm;
                    }
                }
            }
        }
        // CfL + LLF + inverse DCT into xyb_f
        for (vi, vb) in group_vbs.iter().enumerate() {
            let (w8, h8) = jxl_varblock_dims(vb.dct_select)?;
            let (vw, vh) = (w8 * 8, h8 * 8);
            let total = vw * vh;
            let cell_idx = vb.by * bw + vb.bx;
            let cfl_idx = (vb.by / 8) * cfl_w + (vb.bx / 8);
            let xfy = x_from_y_grid.get(cfl_idx).copied().unwrap_or(0);
            let bfy = b_from_y_grid.get(cfl_idx).copied().unwrap_or(0);
            let kx_hf = if fh.do_ycbcr {
                0.0
            } else {
                ytox + (xfy as f32 / colour_factor.max(1) as f32)
            };
            let kb_hf = if fh.do_ycbcr {
                0.0
            } else {
                ytob + (bfy as f32 / colour_factor.max(1) as f32)
            };
            for c in 0..3usize {
                if let (Some(dst), Some(src)) = (
                    block_c.get_mut(c).and_then(|s| s.get_mut(..total)),
                    group_coeffs.get(vi * 3 + c).and_then(|s| s.get(..total)),
                ) {
                    dst.copy_from_slice(src);
                }
            }
            for i in 0..total {
                let yv = block_c
                    .get(1)
                    .and_then(|c| c.get(i))
                    .copied()
                    .unwrap_or(0.0);
                if let Some(s) = block_c.get_mut(0).and_then(|c| c.get_mut(i)) {
                    *s += kx_hf * yv;
                }
                if let Some(s) = block_c.get_mut(2).and_then(|c| c.get_mut(i)) {
                    *s += kb_hf * yv;
                }
            }
            for plane in 0..3usize {
                if w8 == 1 && h8 == 1 {
                    if let Some(s) = block_c.get_mut(plane).and_then(|c| c.get_mut(0)) {
                        *s = lf_xyb
                            .get(plane)
                            .and_then(|g| g.get(cell_idx))
                            .copied()
                            .unwrap_or(0.0);
                    }
                } else {
                    let mut llf = [0.0_f32; 256];
                    let llf_n = w8 * h8;
                    for ly in 0..h8 {
                        for lx in 0..w8 {
                            if let Some(dst) = llf.get_mut(ly * w8 + lx) {
                                *dst = lf_xyb
                                    .get(plane)
                                    .and_then(|g| g.get((vb.by + ly) * bw + (vb.bx + lx)))
                                    .copied()
                                    .unwrap_or(0.0);
                            }
                        }
                    }
                    if let Some(s) = llf.get_mut(..llf_n) {
                        jxl_dct_2d_rect(s, w8, h8, true);
                    }
                    let logbw = w8.trailing_zeros() as usize;
                    let logbh = h8.trailing_zeros() as usize;
                    for ly in 0..h8 {
                        let sy = jxl_scale_f(ly, 5usize.saturating_sub(logbh));
                        for lx in 0..w8 {
                            let sx = jxl_scale_f(lx, 5usize.saturating_sub(logbw));
                            let v = llf.get(ly * w8 + lx).copied().unwrap_or(0.0) / (sy * sx);
                            if let Some(dst) =
                                block_c.get_mut(plane).and_then(|c| c.get_mut(ly * vw + lx))
                            {
                                *dst = v;
                            }
                        }
                    }
                }
                if let Some(coeffs) = block_c.get_mut(plane).and_then(|c| c.get_mut(..total)) {
                    jxl_transform_varblock(coeffs, vw, vh, vb.dct_select);
                }
                for py in 0..vh {
                    for px in 0..vw {
                        let val = block_c
                            .get(plane)
                            .and_then(|c| c.get(py * vw + px))
                            .copied()
                            .unwrap_or(0.0);
                        let lx_p = (vb.bx - gbx0) * 8 + px;
                        let ly_p = (vb.by - gby0) * 8 + py;
                        if let Some(dst) = g_xyb
                            .get_mut(plane)
                            .and_then(|g| g.get_mut(ly_p * gpw + lx_p))
                        {
                            *dst = val;
                        }
                    }
                }
            }
        }
        Ok((gbx0 * 8, gby0 * 8, gpw, gph, g_xyb))
    };

    let group_results: alloc::vec::Vec<Result<DecodedVarDctGroup, DiamError>> =
        if toc.num_groups > 1 {
            runner.run_map(toc.num_groups, &decode_one_group)
        } else {
            alloc::vec![decode_one_group(0)]
        };

    for res in group_results {
        let (x0, y0, gpw, gph, g_xyb) = res?;
        for plane in 0..3usize {
            let (Some(src_p), Some(dst_p)) = (g_xyb.get(plane), xyb_f.get_mut(plane)) else {
                continue;
            };
            for ly in 0..gph {
                let s_off = ly * gpw;
                let d_off = (y0 + ly) * pw + x0;
                if let (Some(src_row), Some(dst_row)) = (
                    src_p.get(s_off..s_off + gpw),
                    dst_p.get_mut(d_off..d_off + gpw),
                ) {
                    dst_row.copy_from_slice(src_row);
                }
            }
        }
    }

    // 5b. Full-frame inverse Gaborish & EPF filtering
    let use_par = runner.max_threads() > 1 && wi.saturating_mul(hi) >= 65_536;
    if fh.gab {
        if use_par {
            jxl_apply_gabor_par(&mut xyb_f, pw, wi, hi, fh.gab_weights, runner);
        } else {
            jxl_apply_gabor_slice(&mut xyb_f, pw, wi, hi, fh.gab_weights);
        }
    }
    if fh.epf_iters > 0 {
        let mut epf_sigma = alloc::vec![0.0_f32; num_cells];
        let base = fh.epf_sigma_quant_mul * 65536.0_f32 / f32::from(global_scale.max(1));
        for bi in 0..num_cells {
            let hf_mul = f32::from(quant_field.get(bi).copied().unwrap_or(1).max(1));
            let sh = usize::from(epf_sharpness.get(bi).copied().unwrap_or(0).min(7));
            let lut = fh.epf_sharp_lut.get(sh).copied().unwrap_or(0.0);
            if let Some(s) = epf_sigma.get_mut(bi) {
                *s = (base / hf_mul) * lut;
            }
        }
        if use_par {
            jxl_apply_epf_par(&mut xyb_f, pw, wi, hi, bw, &epf_sigma, fh, runner);
        } else {
            jxl_apply_epf_slice(&mut xyb_f, pw, wi, hi, bw, &epf_sigma, fh);
        }
    }

    // 5c. Auxiliary coding tools: patches, splines, procedural noise (Clauses 10.2-10.4)
    if let Some(dict) = patches_dict {
        jxl_apply_patches_xyb(&mut xyb_f, pw, wi, hi, &dict, ref_frames)?;
    }
    if let Some(bundle) = splines_bundle {
        jxl_render_splines_xyb(&mut xyb_f, pw, wi, hi, &bundle);
    }
    if let Some(noise) = noise_params {
        let [ch_x, ch_y, ch_b] = &mut xyb_f;
        let mut planes: [&mut [f32]; 3] = [
            ch_x.as_mut_slice(),
            ch_y.as_mut_slice(),
            ch_b.as_mut_slice(),
        ];
        jxl_apply_noise_xyb(&mut planes, pw, wi, hi, &noise, 0, ytox, ytob, 0.5, 0.5);
    }

    // 6. YCbCr or XYB -> output pixel format
    match dst {
        super::JxlPixelDst::Rgba8(dst_rgba) => {
            if fh.do_ycbcr {
                jxl_ycbcr_f32_to_rgba8_crop(&xyb_f, pw, wi, hi, fh.jpeg_upsampling, dst_rgba)?;
            } else if use_par {
                const STRIP_HEIGHT: usize = 64;
                let chunk_bytes = STRIP_HEIGHT * wi * 4;
                let out_bytes = hi * wi * 4;
                if let Some(dst_slice) = dst_rgba.get_mut(..out_bytes) {
                    runner.run_chunks_mut(dst_slice, chunk_bytes, &|s, strip_rgba| {
                        let y0 = s * STRIP_HEIGHT;
                        let y1 = (y0 + STRIP_HEIGHT).min(hi);
                        for y in y0..y1 {
                            let row_start = y * pw;
                            let row_end = row_start + wi;
                            let dst_start = (y - y0) * wi * 4;
                            let dst_end = dst_start + wi * 4;
                            if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                                xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                                xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                                xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                                strip_rgba.get_mut(dst_start..dst_end),
                            ) {
                                crate::jxl::simd::xyb_to_srgb_rgba8_row(rx, ry, rb, dst_row);
                            }
                        }
                        Ok(())
                    })?;
                }
            } else {
                for y in 0..hi {
                    let row_start = y * pw;
                    let row_end = row_start + wi;
                    let dst_start = y * wi * 4;
                    let dst_end = dst_start + wi * 4;
                    if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                        xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                        xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                        xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                        dst_rgba.get_mut(dst_start..dst_end),
                    ) {
                        crate::jxl::simd::xyb_to_srgb_rgba8_row(rx, ry, rb, dst_row);
                    }
                }
            }
        }
        super::JxlPixelDst::Rgba16(dst_rgba16) => {
            for y in 0..hi {
                let row_start = y * pw;
                let row_end = row_start + wi;
                let dst_start = y * wi * 4;
                let dst_end = dst_start + wi * 4;
                if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                    xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                    dst_rgba16.get_mut(dst_start..dst_end),
                ) {
                    crate::jxl::simd::xyb_to_color_rgba16_row(
                        rx,
                        ry,
                        rb,
                        &meta.colour_encoding,
                        dst_row,
                    );
                }
            }
        }
        super::JxlPixelDst::RgbaF32(dst_f32) => {
            for y in 0..hi {
                let row_start = y * pw;
                let row_end = row_start + wi;
                let dst_start = y * wi * 4;
                let dst_end = dst_start + wi * 4;
                if let (Some(rx), Some(ry), Some(rb), Some(dst_row)) = (
                    xyb_f.first().and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(1).and_then(|g| g.get(row_start..row_end)),
                    xyb_f.get(2).and_then(|g| g.get(row_start..row_end)),
                    dst_f32.get_mut(dst_start..dst_end),
                ) {
                    crate::jxl::simd::xyb_to_color_rgba_f32_row(
                        rx,
                        ry,
                        rb,
                        &meta.colour_encoding,
                        dst_row,
                    );
                }
            }
        }
    }
    Ok((width, height))
}

/// Converts a single ISO/IEC 18181-1 VarDCT `YCbCr` sample `(Cb, Y, Cr)` to sRGB `RGBA8`.
///
/// Channel order in VarDCT `YCbCr` is `[Cb, Y, Cr]`, level-shifted by `+128.0` after inverse DCT.
/// Non-finite inputs are sanitized to `0.0`.
#[must_use]
pub(super) fn jxl_ycbcr_to_srgb_rgba(cb: f32, y: f32, cr: f32) -> [u8; 4] {
    let cb = if cb.is_finite() { cb } else { 0.0 };
    let y = if y.is_finite() { y + 128.0 } else { 128.0 };
    let cr = if cr.is_finite() { cr } else { 0.0 };
    let r = (y + 1.402_f32 * cr).clamp(0.0, 255.0);
    let g = (y - 0.344_136_f32 * cb - 0.714_136_f32 * cr).clamp(0.0, 255.0);
    let b = (y + 1.772_f32 * cb).clamp(0.0, 255.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    [(r + 0.5) as u8, (g + 0.5) as u8, (b + 0.5) as u8, 255]
}

/// Upsamples a subsampled `YCbCr` plane into `out` (`width * height`) according to
/// ISO/IEC 18181-1 `jpeg_upsampling` mode (`0`=none, `1`=4:2:0, `2`=4:2:2, `3`=4:4:0).
#[cfg(test)]
pub(super) fn jxl_upsample_ycbcr_plane(
    plane: &[f32],
    stride: usize,
    width: usize,
    height: usize,
    mode: u8,
    out: &mut [f32],
) {
    let sub_w = if mode == 1 || mode == 2 {
        width.div_ceil(2)
    } else {
        width
    };
    let sub_h = if mode == 1 || mode == 3 {
        height.div_ceil(2)
    } else {
        height
    };
    let max_x = sub_w.saturating_sub(1);
    let max_y = sub_h.saturating_sub(1);
    for y in 0..height {
        let sy = if mode == 1 || mode == 3 { y / 2 } else { y }.min(max_y);
        for x in 0..width {
            let sx = if mode == 1 || mode == 2 { x / 2 } else { x }.min(max_x);
            let v = plane
                .get(sy.saturating_mul(stride).saturating_add(sx))
                .copied()
                .unwrap_or(0.0);
            if let Some(d) = out.get_mut(y.saturating_mul(width).saturating_add(x)) {
                *d = if v.is_finite() { v } else { 0.0 };
            }
        }
    }
}

/// Converts planar `YCbCr` (`[Cb, Y, Cr]`) float planes into cropped `RGBA8` output,
/// applying `jpeg_upsampling` coordinate mapping without extra heap allocation.
fn jxl_ycbcr_f32_to_rgba8_crop<P: AsRef<[f32]>>(
    planes: &[P; 3],
    stride: usize,
    width: usize,
    height: usize,
    jpeg_upsampling: [u8; 3],
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let sample = |ch: usize, x: usize, y: usize| -> f32 {
        let mode = jpeg_upsampling.get(ch).copied().unwrap_or(0);
        let sub_w = if mode == 1 || mode == 2 {
            width.div_ceil(2)
        } else {
            width
        };
        let sub_h = if mode == 1 || mode == 3 {
            height.div_ceil(2)
        } else {
            height
        };
        let sx = if mode == 1 || mode == 2 { x / 2 } else { x }.min(sub_w.saturating_sub(1));
        let sy = if mode == 1 || mode == 3 { y / 2 } else { y }.min(sub_h.saturating_sub(1));
        planes
            .get(ch)
            .and_then(|p| p.as_ref().get(sy.saturating_mul(stride).saturating_add(sx)))
            .copied()
            .unwrap_or(0.0)
    };
    let required = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DiamError::InvalidHeader)?;
    if dst_rgba.len() < required {
        return Err(DiamError::OutputBufferTooSmall);
    }
    for y in 0..height {
        for x in 0..width {
            let rgba = jxl_ycbcr_to_srgb_rgba(sample(0, x, y), sample(1, x, y), sample(2, x, y));
            let off = (y * width + x) * 4;
            if let Some(out) = dst_rgba.get_mut(off..off + 4) {
                out.copy_from_slice(&rgba);
            }
        }
    }
    Ok(())
}

/// Parsed ISO/IEC 18181-1 Clause 10.4 / Annex I procedural noise parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsoJxlNoiseParams {
    /// Raw 10-bit integer noise LUT entries (`0..=1023`).
    pub lut_u16: [u16; 8],
    /// Normalized floating-point noise LUT entries (`lut_u16[i] / 1024.0`).
    pub lut: [f32; 8],
}

/// Parses 8 × `u(10)` noise LUT entries from `LfGlobal` (Clause 10.4).
#[cfg(any(feature = "alloc", test))]
pub(super) fn parse_iso_jxl_noise_params(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlNoiseParams, DiamError> {
    let mut lut_u16 = [0u16; 8];
    let mut lut = [0.0_f32; 8];
    for (raw, norm) in lut_u16.iter_mut().zip(lut.iter_mut()) {
        let v = br.read_bits(10)? as u16;
        *raw = v;
        *norm = f32::from(v) / 1024.0;
    }
    Ok(IsoJxlNoiseParams { lut_u16, lut })
}

/// Deterministic ISO/IEC 18181-1 Xorshift128+ PRNG seeded per `128×128` noise block.
#[cfg(any(feature = "alloc", test))]
pub(super) struct IsoJxlXorshift128Plus {
    pub(super) s0: u64,
    pub(super) s1: u64,
}

#[cfg(any(feature = "alloc", test))]
impl IsoJxlXorshift128Plus {
    pub(super) const fn new(frame_seed: u64, group_x: u32, group_y: u32) -> Self {
        let seed_mix = frame_seed ^ ((group_x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut s0 = seed_mix ^ 0xA24B_AED4_963E_E407;
        let mut s1 = ((group_y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ frame_seed.rotate_left(17)
            ^ 0x9FB2_1C65_1E98_DF25;
        if s0 == 0 && s1 == 0 {
            s0 = 1;
            s1 = 2;
        }
        Self { s0, s1 }
    }

    pub(super) const fn next_u64(&mut self) -> u64 {
        let mut x = self.s0;
        let y = self.s1;
        self.s0 = y;
        x ^= x << 23;
        x ^= x >> 17;
        x ^= y ^ (y >> 26);
        self.s1 = x;
        x.wrapping_add(y)
    }

    pub(super) fn next_f32_unit(&mut self) -> f32 {
        // Use top 24 bits for uniform [0, 1) float.
        ((self.next_u64() >> 40) as f32) * (1.0_f32 / 16_777_216.0_f32)
    }
}

/// Synthesizes deterministic procedural noise onto XYB planes in `128×128` blocks (Clause 10.4).
#[allow(clippy::too_many_arguments)]
#[cfg(any(feature = "alloc", test))]
pub(super) fn jxl_apply_noise_xyb(
    xyb: &mut [&mut [f32]; 3],
    stride: usize,
    width: usize,
    height: usize,
    noise: &IsoJxlNoiseParams,
    frame_seed: u64,
    y_tox: f32,
    y_tob: f32,
    rg_corr: f32,
    bg_corr: f32,
) {
    let blocks_y = height.div_ceil(128);
    let blocks_x = width.div_ceil(128);
    for by in 0..blocks_y {
        let y0 = by.saturating_mul(128);
        let y1 = y0.saturating_add(128).min(height);
        for bx in 0..blocks_x {
            let x0 = bx.saturating_mul(128);
            let x1 = x0.saturating_add(128).min(width);
            let mut rng = IsoJxlXorshift128Plus::new(frame_seed, bx as u32, by as u32);
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = y.saturating_mul(stride).saturating_add(x);
                    let y_val = xyb.get(1).and_then(|p| p.get(idx)).copied().unwrap_or(0.0);
                    let scaled = y_val.clamp(0.0, 1.0) * 7.0;
                    let lo = (scaled as usize).min(7);
                    let hi = (lo + 1).min(7);
                    let frac = scaled - lo as f32;
                    let l0 = noise.lut.get(lo).copied().unwrap_or(0.0);
                    let l1 = noise.lut.get(hi).copied().unwrap_or(l0);
                    let strength = l0 + (l1 - l0) * frac;

                    // 4-uniform Irwin-Hall approximation to zero-mean unit-variance Gaussian.
                    let u0 = rng.next_f32_unit();
                    let u1 = rng.next_f32_unit();
                    let u2 = rng.next_f32_unit();
                    let u3 = rng.next_f32_unit();
                    let rnd_r = (u0 + u1 + u2 + u3 - 2.0) * 1.732_050_8_f32;
                    let v0 = rng.next_f32_unit();
                    let v1 = rng.next_f32_unit();
                    let v2 = rng.next_f32_unit();
                    let v3 = rng.next_f32_unit();
                    let rnd_g = (v0 + v1 + v2 + v3 - 2.0) * 1.732_050_8_f32;

                    let rg = rnd_r * strength;
                    let g = rnd_g * strength;
                    let dx = (y_tox * g) + (rg_corr * rg);
                    let dy = g;
                    let db = (y_tob * g) + (bg_corr * rg);
                    if let Some(px) = xyb.first_mut().and_then(|p| p.get_mut(idx)) {
                        *px += dx;
                    }
                    if let Some(py) = xyb.get_mut(1).and_then(|p| p.get_mut(idx)) {
                        *py += dy;
                    }
                    if let Some(pb) = xyb.get_mut(2).and_then(|p| p.get_mut(idx)) {
                        *pb += db;
                    }
                }
            }
        }
    }
}

/// Pure-Rust `#![no_std]` cosine approximation for DCT evaluation.
#[cfg(feature = "alloc")]
pub(super) fn jxl_cos_f32(mut x: f32) -> f32 {
    const TWO_PI: f32 = core::f32::consts::TAU;
    const PI: f32 = core::f32::consts::PI;
    x %= TWO_PI;
    if x > PI {
        x -= TWO_PI;
    } else if x < -PI {
        x += TWO_PI;
    }
    let x2 = x * x;
    1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40_320.0))))
}

/// Pure-Rust `#![no_std]` exponential approximation for Gaussian falloff.
#[cfg(feature = "alloc")]
pub(super) fn jxl_exp_f32(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    // Split x = k * ln(2) + r for accurate polynomial in [-ln2/2, ln2/2].
    const INV_LN2: f32 = core::f32::consts::LOG2_E;
    const LN2: f32 = core::f32::consts::LN_2;
    let kf = (xc * INV_LN2 + if xc >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let r = xc - (kf as f32) * LN2;
    let r2 = r * r;
    let poly = 1.0 + r + r2 * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0)));
    let scale = if kf >= 0 {
        f32::from_bits(((kf.clamp(0, 127) + 127) as u32) << 23)
    } else {
        let neg = (-kf).clamp(0, 126);
        1.0 / f32::from_bits(((neg + 127) as u32) << 23)
    };
    poly * scale
}

/// Single ISO/IEC 18181-1 Clause 10.3 vector spline.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct IsoJxlSpline {
    /// Ordered control points `(x, y)` in pixel coordinates.
    pub control_points: alloc::vec::Vec<(f32, f32)>,
    /// 32-coefficient DCT color curves for `[X, Y, B]`.
    pub color_dct: [[f32; 32]; 3],
    /// 32-coefficient DCT stroke width (`sigma`) curve.
    pub sigma_dct: [f32; 32],
}

/// Parsed ISO/IEC 18181-1 Clause 10.3 `SplinesBundle`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct IsoJxlSplinesBundle {
    /// Control-point quantization divisor.
    pub quant_points: i32,
    /// DCT coefficient quantization divisor.
    pub quant_dct: i32,
    /// Decoded vector splines.
    pub splines: alloc::vec::Vec<IsoJxlSpline>,
}

/// Parses an ISO/IEC 18181-1 `SplinesBundle` from `LfGlobal` (Clause 10.3).
#[cfg(feature = "alloc")]
pub(super) fn parse_iso_jxl_splines_bundle(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlSplinesBundle, DiamError> {
    let num_splines = br.read_u32_var([0, 2, 6, 10], [1, 2, 6, 70])? as usize;
    if num_splines > 1024 {
        return Err(DiamError::InvalidHeader);
    }
    let quant_points = unpack_signed(br.read_u32_var([0, 3, 6, 10], [0, 1, 9, 73])?);
    let quant_dct = br.read_u32_var([0, 3, 6, 10], [1, 2, 10, 74])? as i32;
    let q_dct_f = (quant_dct.max(1)) as f32;
    let mut splines = alloc::vec::Vec::with_capacity(num_splines);
    for _ in 0..num_splines {
        let num_cp = br.read_u32_var([0, 2, 4, 8], [2, 3, 7, 23])? as usize;
        if num_cp > 256 {
            return Err(DiamError::InvalidHeader);
        }
        let mut control_points = alloc::vec::Vec::with_capacity(num_cp);
        let x0 = unpack_signed(br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?);
        let y0 = unpack_signed(br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?);
        let mut cur_x = x0;
        let mut cur_y = y0;
        control_points.push((cur_x as f32, cur_y as f32));
        for _ in 1..num_cp {
            let dx = unpack_signed(br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?);
            let dy = unpack_signed(br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?);
            cur_x = cur_x.saturating_add(dx);
            cur_y = cur_y.saturating_add(dy);
            control_points.push((cur_x as f32, cur_y as f32));
        }
        let mut color_dct = [[0.0_f32; 32]; 3];
        for ch_dct in &mut color_dct {
            for coeff in ch_dct.iter_mut() {
                let v = unpack_signed(br.read_u32_var([0, 4, 8, 12], [0, 1, 17, 273])?);
                *coeff = (v as f32) / q_dct_f;
            }
        }
        let mut sigma_dct = [0.0_f32; 32];
        for coeff in &mut sigma_dct {
            let v = unpack_signed(br.read_u32_var([0, 4, 8, 12], [0, 1, 17, 273])?);
            *coeff = (v as f32) / q_dct_f;
        }
        splines.push(IsoJxlSpline {
            control_points,
            color_dct,
            sigma_dct,
        });
    }
    Ok(IsoJxlSplinesBundle {
        quant_points,
        quant_dct,
        splines,
    })
}

/// Evaluates a 32-coefficient DCT curve at normalized arc position `u` in `[0, 1]`.
#[cfg(feature = "alloc")]
pub(super) fn jxl_eval_spline_dct32(coeffs: &[f32; 32], u: f32) -> f32 {
    let mut sum = 0.0_f32;
    for (k, &c) in coeffs.iter().enumerate() {
        if c != 0.0 {
            let angle = core::f32::consts::PI * (k as f32) * u;
            sum += c * jxl_cos_f32(angle);
        }
    }
    sum
}

/// Evaluates a Catmull-Rom spline point at segment parameter `t` in `[0, 1]`.
#[cfg(feature = "alloc")]
pub(super) fn jxl_catmull_rom(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    t: f32,
) -> (f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    let x = 0.5
        * ((2.0 * p1.0)
            + (-p0.0 + p2.0) * t
            + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0) * t2
            + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * t3);
    let y = 0.5
        * ((2.0 * p1.1)
            + (-p0.1 + p2.1) * t
            + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1) * t2
            + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * t3);
    (x, y)
}

/// Rasterizes decoded vector splines additively onto the XYB buffer with Gaussian falloff.
#[cfg(feature = "alloc")]
pub(super) fn jxl_render_splines_xyb(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    stride: usize,
    width: usize,
    height: usize,
    bundle: &IsoJxlSplinesBundle,
) {
    if width == 0 || height == 0 {
        return;
    }
    for spline in &bundle.splines {
        let n = spline.control_points.len();
        if n < 2 {
            continue;
        }
        let num_segs = n - 1;
        let steps_per_seg = 16usize;
        let total_steps = num_segs.saturating_mul(steps_per_seg);
        for seg in 0..num_segs {
            let p0 = spline
                .control_points
                .get(seg.saturating_sub(1))
                .copied()
                .unwrap_or((0.0, 0.0));
            let p1 = spline.control_points.get(seg).copied().unwrap_or(p0);
            let p2 = spline.control_points.get(seg + 1).copied().unwrap_or(p1);
            let p3 = spline
                .control_points
                .get((seg + 2).min(n - 1))
                .copied()
                .unwrap_or(p2);
            for s in 0..=steps_per_seg {
                let t = (s as f32) / (steps_per_seg as f32);
                let (cx, cy) = jxl_catmull_rom(p0, p1, p2, p3, t);
                let u = ((seg * steps_per_seg + s) as f32) / (total_steps.max(1) as f32);
                let sigma = jxl_eval_spline_dct32(&spline.sigma_dct, u).abs().max(0.5);
                let inv_2s2 = -0.5_f32 / (sigma * sigma);
                let col_x = jxl_eval_spline_dct32(&spline.color_dct[0], u);
                let col_y = jxl_eval_spline_dct32(&spline.color_dct[1], u);
                let col_b = jxl_eval_spline_dct32(&spline.color_dct[2], u);
                let radius = (sigma * 3.0) as isize + 1;
                let y_min = ((cy as isize) - radius).max(0) as usize;
                let y_max = ((cy as isize) + radius)
                    .min(height.saturating_sub(1) as isize)
                    .max(0) as usize;
                let x_min = ((cx as isize) - radius).max(0) as usize;
                let x_max = ((cx as isize) + radius)
                    .min(width.saturating_sub(1) as isize)
                    .max(0) as usize;
                for py in y_min..=y_max {
                    let dy = (py as f32) - cy;
                    for px in x_min..=x_max {
                        let dx = (px as f32) - cx;
                        let dist_sq = dx * dx + dy * dy;
                        let w = jxl_exp_f32(dist_sq * inv_2s2);
                        if w < 1.0e-4 {
                            continue;
                        }
                        let idx = py.saturating_mul(stride).saturating_add(px);
                        if let Some(vx) = xyb.first_mut().and_then(|p| p.get_mut(idx)) {
                            *vx += col_x * w;
                        }
                        if let Some(vy) = xyb.get_mut(1).and_then(|p| p.get_mut(idx)) {
                            *vy += col_y * w;
                        }
                        if let Some(vb) = xyb.get_mut(2).and_then(|p| p.get_mut(idx)) {
                            *vb += col_b * w;
                        }
                    }
                }
            }
        }
    }
}

/// Patch blending mode for ISO/IEC 18181-1 Clause 10.2 patch dictionary compositing.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsoJxlPatchBlendMode {
    /// Additive blend (`dst + src`).
    Add = 0,
    /// Direct replacement (`src`).
    Replace = 1,
    /// Alpha-weighted additive blend (`dst + src * alpha`).
    AlphaWeightedAdd = 2,
    /// Multiplicative blend (`dst * src`).
    Mul = 3,
    /// Porter-Duff source-over (`src + dst * (1 - alpha)`).
    BlendAbove = 4,
    /// Porter-Duff destination-over (`dst + src * (1 - alpha)`).
    BlendBelow = 5,
}

/// Target placement and blending parameters for a single patch instance.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsoJxlPatchPosition {
    /// Destination X coordinate in pixels.
    pub x: u32,
    /// Destination Y coordinate in pixels.
    pub y: u32,
    /// Blending mode for compositing.
    pub blend_mode: IsoJxlPatchBlendMode,
    /// Alpha channel index used by alpha-dependent blend modes.
    pub alpha_channel: u8,
    /// Whether to clamp alpha / output values to `[0, 1]`.
    pub clamp: bool,
}

/// Source rectangle and target placements for an ISO/IEC 18181-1 patch.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsoJxlPatch {
    /// Reference frame slot (`0..=3`).
    pub ref_slot: u8,
    /// Source rectangle X origin in pixels.
    pub x0: u32,
    /// Source rectangle Y origin in pixels.
    pub y0: u32,
    /// Patch width in pixels.
    pub width: u32,
    /// Patch height in pixels.
    pub height: u32,
    /// Target placements for this patch.
    pub positions: alloc::vec::Vec<IsoJxlPatchPosition>,
}

/// Parsed ISO/IEC 18181-1 Clause 10.2 `PatchesDictionary`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsoJxlPatchesDictionary {
    /// List of patch entries.
    pub patches: alloc::vec::Vec<IsoJxlPatch>,
}

/// Saved reference frame buffer used as a source for patch compositing.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct IsoJxlReferenceFrame {
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Row stride in pixels.
    pub stride: usize,
    /// Planar XYB pixel buffers.
    pub xyb: [alloc::vec::Vec<f32>; 3],
    /// Optional alpha plane.
    pub alpha: Option<alloc::vec::Vec<f32>>,
}

/// Parses an ISO/IEC 18181-1 `PatchesDictionary` from `LfGlobal` (Clause 10.2).
#[cfg(feature = "alloc")]
pub(super) fn parse_iso_jxl_patches_dictionary(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlPatchesDictionary, DiamError> {
    let num_patches = br.read_u32_var([0, 2, 6, 10], [1, 2, 6, 70])? as usize;
    if num_patches > 1024 {
        return Err(DiamError::InvalidHeader);
    }
    let mut patches = alloc::vec::Vec::with_capacity(num_patches);
    for _ in 0..num_patches {
        let ref_slot = br.read_bits(2)? as u8;
        let x0 = br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?;
        let y0 = br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?;
        let width = br.read_u32_var([4, 8, 12, 16], [1, 17, 273, 4369])?;
        let height = br.read_u32_var([4, 8, 12, 16], [1, 17, 273, 4369])?;
        let num_positions = br.read_u32_var([0, 2, 6, 10], [1, 2, 6, 70])? as usize;
        if num_positions > 1024 {
            return Err(DiamError::InvalidHeader);
        }
        let mut positions = alloc::vec::Vec::with_capacity(num_positions);
        for _ in 0..num_positions {
            let x = br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?;
            let y = br.read_u32_var([4, 8, 12, 16], [0, 16, 272, 4368])?;
            let mode_raw = br.read_bits(3)?;
            let blend_mode = match mode_raw {
                0 => IsoJxlPatchBlendMode::Add,
                1 => IsoJxlPatchBlendMode::Replace,
                2 => IsoJxlPatchBlendMode::AlphaWeightedAdd,
                3 => IsoJxlPatchBlendMode::Mul,
                4 => IsoJxlPatchBlendMode::BlendAbove,
                5 => IsoJxlPatchBlendMode::BlendBelow,
                _ => return Err(DiamError::InvalidHeader),
            };
            let alpha_channel = br.read_bits(2)? as u8;
            let clamp = br.read_bits(1)? == 1;
            positions.push(IsoJxlPatchPosition {
                x,
                y,
                blend_mode,
                alpha_channel,
                clamp,
            });
        }
        patches.push(IsoJxlPatch {
            ref_slot,
            x0,
            y0,
            width,
            height,
            positions,
        });
    }
    Ok(IsoJxlPatchesDictionary { patches })
}

/// Composites patches from saved reference frames onto the XYB buffer with strict bounds checks.
#[cfg(feature = "alloc")]
pub(super) fn jxl_apply_patches_xyb(
    xyb: &mut [alloc::vec::Vec<f32>; 3],
    stride: usize,
    width: usize,
    height: usize,
    dict: &IsoJxlPatchesDictionary,
    refs: &[Option<IsoJxlReferenceFrame>; 4],
) -> Result<(), DiamError> {
    for patch in &dict.patches {
        let slot = usize::from(patch.ref_slot);
        let src_frame = refs
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(DiamError::InvalidHeader)?;
        let pw = patch.width as usize;
        let ph = patch.height as usize;
        if pw == 0 || ph == 0 {
            return Err(DiamError::InvalidHeader);
        }
        let sx0 = patch.x0 as usize;
        let sy0 = patch.y0 as usize;
        let sx_end = sx0.checked_add(pw).ok_or(DiamError::InvalidHeader)?;
        let sy_end = sy0.checked_add(ph).ok_or(DiamError::InvalidHeader)?;
        if sx_end > src_frame.width || sy_end > src_frame.height {
            return Err(DiamError::InvalidHeader);
        }
        for pos in &patch.positions {
            let dx0 = pos.x as usize;
            let dy0 = pos.y as usize;
            let dx_end = dx0.checked_add(pw).ok_or(DiamError::InvalidHeader)?;
            let dy_end = dy0.checked_add(ph).ok_or(DiamError::InvalidHeader)?;
            if dx_end > width || dy_end > height {
                return Err(DiamError::InvalidHeader);
            }
            for ry in 0..ph {
                for rx in 0..pw {
                    let si = (sy0 + ry)
                        .checked_mul(src_frame.stride)
                        .and_then(|v| v.checked_add(sx0 + rx))
                        .ok_or(DiamError::InvalidHeader)?;
                    let di = (dy0 + ry)
                        .checked_mul(stride)
                        .and_then(|v| v.checked_add(dx0 + rx))
                        .ok_or(DiamError::InvalidHeader)?;
                    let mut a = src_frame
                        .alpha
                        .as_ref()
                        .and_then(|ap| ap.get(si))
                        .copied()
                        .unwrap_or(1.0);
                    if pos.clamp {
                        a = a.clamp(0.0, 1.0);
                    }
                    for ch in 0..3usize {
                        let sv = src_frame
                            .xyb
                            .get(ch)
                            .and_then(|p| p.get(si))
                            .copied()
                            .unwrap_or(0.0);
                        let dst = xyb
                            .get_mut(ch)
                            .and_then(|p| p.get_mut(di))
                            .ok_or(DiamError::InvalidHeader)?;
                        let out = match pos.blend_mode {
                            IsoJxlPatchBlendMode::Add => *dst + sv,
                            IsoJxlPatchBlendMode::Replace => sv,
                            IsoJxlPatchBlendMode::AlphaWeightedAdd => *dst + sv * a,
                            IsoJxlPatchBlendMode::Mul => *dst * sv,
                            IsoJxlPatchBlendMode::BlendAbove => sv + *dst * (1.0 - a),
                            IsoJxlPatchBlendMode::BlendBelow => *dst + sv * (1.0 - a),
                        };
                        *dst = if pos.clamp { out.clamp(0.0, 1.0) } else { out };
                    }
                }
            }
        }
    }
    Ok(())
}