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

//! JPEG XL Modular sub-frame decoding and lossless encoding (RCT, Palette, Squeeze, WP, MA trees, multi-group).

#[allow(clippy::wildcard_imports)]
use super::bitstream::*;
use super::entropy;
#[allow(clippy::wildcard_imports)]
use super::entropy::*;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::ops::{Deref, DerefMut};
use diam_img_core::DiamError;

/// ZigZag-unpacks an unsigned Modular residual into a signed `i32`.
#[must_use]
#[inline]
pub const fn unpack_signed(u: u32) -> i32 {
    if (u & 1) == 0 {
        (u >> 1) as i32
    } else {
        -((u >> 1) as i32) - 1
    }
}

/// Applies JXL Reversible Color Transform (RCT) inverse (`YCoCg` / `SubGreen`) in place on RGBA8.
pub fn rct_inverse_rgba(buf: &mut [u8], rct_type: u8) {
    // rct_type % 7: 0 = noop, 1 = YCoCg, 2..=6 = SubGreen variants
    let op = rct_type % 7;
    if op == 0 {
        return;
    }
    for [r, g, b, _a] in buf.as_chunks_mut::<4>().0 {
        if op == 1 {
            // YCoCg inverse
            let y = i32::from(*r);
            let co = i32::from(*g) - 128;
            let cg = i32::from(*b) - 128;
            let tmp = y - (cg >> 1);
            let g_out = cg + tmp;
            let b_out = tmp - (co >> 1);
            let r_out = b_out + co;
            *r = r_out.clamp(0, 255) as u8;
            *g = g_out.clamp(0, 255) as u8;
            *b = b_out.clamp(0, 255) as u8;
        } else {
            // SubGreen: R += G, B += G
            *r = r.wrapping_add(*g);
            *b = b.wrapping_add(*g);
        }
    }
}

/// Performs one 1D JXL Squeeze (integer Haar) forward step on `src` into `avg` and `diff` slices.
pub fn squeeze_forward_1d(src: &[i32], avg: &mut [i32], diff: &mut [i32]) {
    let pairs = src.len() / 2;
    for i in 0..pairs {
        let x0 = src.get(i * 2).copied().unwrap_or(0);
        let x1 = src.get(i * 2 + 1).copied().unwrap_or(0);
        let d = x0 - x1;
        let a = x1 + (d >> 1);
        if let Some(ds) = diff.get_mut(i) {
            *ds = d;
        }
        if let Some(av) = avg.get_mut(i) {
            *av = a;
        }
    }
    if (src.len() & 1) == 1
        && let Some(av) = avg.get_mut(pairs)
    {
        *av = src.last().copied().unwrap_or(0);
    }
}

/// Performs one 1D JXL Squeeze (integer Haar) inverse step on `avg` and `diff` slices into `out`.
pub fn squeeze_inverse_1d(avg: &[i32], diff: &[i32], out: &mut [i32]) {
    let pairs = out.len() / 2;
    for i in 0..pairs {
        let a = avg.get(i).copied().unwrap_or(0);
        let d = diff.get(i).copied().unwrap_or(0);
        let b = a - (d >> 1);
        let x0 = b + d;
        if let Some(s0) = out.get_mut(i * 2) {
            *s0 = x0;
        }
        if let Some(s1) = out.get_mut(i * 2 + 1) {
            *s1 = b;
        }
    }
    if (out.len() & 1) == 1
        && let Some(s_last) = out.get_mut(out.len() - 1)
    {
        *s_last = avg.get(pairs).copied().unwrap_or(0);
    }
}

/// ZigZag-packs a signed Modular residual into an unsigned `u32`.
#[must_use]
pub const fn pack_signed(s: i32) -> u32 {
    if s >= 0 {
        (s as u32) << 1
    } else {
        (((-s - 1) as u32) << 1) | 1
    }
}

/// Encodes a `u32` into `(token, nbits, extra)` using `HybridUintConfig(4, 1, 0)`.
pub(super) const fn iso_hybrid_uint_410_encode(val: u32) -> (u16, usize, u32) {
    if val < 16 {
        (val as u16, 0, 0)
    } else {
        let log2 = 31 - val.leading_zeros();
        let nbits = (log2 - 1) as usize;
        let msb = (val >> nbits) & 1;
        let token = 16 + ((log2 - 4) << 1) + msb;
        let extra = val & ((1u32 << nbits) - 1);
        (token as u16, nbits, extra)
    }
}

/// Clamped gradient predictor matching `iso_mod_predict_14(5, ...)` / `Predictor::Gradient`.
pub(super) const fn iso_clamped_gradient(n: i32, w: i32, nw: i32) -> i32 {
    let nl = n as i64;
    let wl = w as i64;
    let nwl = nw as i64;
    let min_wn = if wl < nl { wl } else { nl };
    let max_wn = if wl > nl { wl } else { nl };
    let p = nl + wl - nwl;
    if p < min_wn {
        min_wn as i32
    } else if p > max_wn {
        max_wn as i32
    } else {
        p as i32
    }
}

/// Encodes a single Modular tile (`x0..x0+tw`, `y0..y0+th`) into `bw` as an ISO/IEC 18181-1
/// Modular substream.
///
/// Uses index-mapped `Palette` coding when the tile has `<= 256` unique colors (`tw * th >= 16`),
/// otherwise applies YCoCg-R `RCT` (`rct_type = 6`) for `effort >= 2` and a 3-leaf MA context tree
/// with KL-divergence histogram clustering for `effort >= 5`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn encode_iso_mod_substream(
    bw: &mut LsbBitWriter<'_>,
    rgba: &[u8],
    full_w: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    has_alpha: bool,
    effort: u8,
) -> Result<(), DiamError> {
    let num_ch = if has_alpha { 4usize } else { 3usize };
    let total_px = tw.saturating_mul(th);

    // Try true index-mapped Palette coding when the tile has <= 256 unique colors.
    if effort >= 2 && total_px >= 16 {
        let mut pal = [0u32; 256];
        let mut pal_len = 0usize;
        let mut overflow = false;
        'scan: for y in 0..th {
            for x in 0..tw {
                let off = ((y0 + y) * full_w + (x0 + x)) * 4;
                let r = u32::from(rgba.get(off).copied().unwrap_or(0));
                let g = u32::from(rgba.get(off + 1).copied().unwrap_or(0));
                let b = u32::from(rgba.get(off + 2).copied().unwrap_or(0));
                let a = if has_alpha {
                    u32::from(rgba.get(off + 3).copied().unwrap_or(255))
                } else {
                    255
                };
                let key = r | (g << 8) | (b << 16) | (a << 24);
                let mut found = false;
                for entry in pal.iter().take(pal_len) {
                    if *entry == key {
                        found = true;
                        break;
                    }
                }
                if !found {
                    if pal_len >= 256 {
                        overflow = true;
                        break 'scan;
                    }
                    if let Some(slot) = pal.get_mut(pal_len) {
                        *slot = key;
                    }
                    pal_len += 1;
                }
            }
        }
        if !overflow && (1..=256).contains(&pal_len) {
            // ModularHeader: Palette transform
            bw.write_bits(1, 0)?; // use_global = 0
            bw.write_bits(1, 1)?; // wp_params.default = 1
            bw.write_bits(2, 1)?; // nb_transforms = 1
            bw.write_bits(2, 1)?; // tr_id = 1 (Palette)
            bw.write_bits(2, 0)?; // begin_c selector 0 (3 bits)
            bw.write_bits(3, 0)?; // begin_c = 0
            if num_ch == 4 {
                bw.write_bits(2, 2)?; // num_c selector 2 -> 4
            } else {
                bw.write_bits(2, 1)?; // num_c selector 1 -> 3
            }
            if pal_len < 256 {
                bw.write_bits(2, 0)?; // nb_colours selector 0 (8 bits, +0)
                bw.write_bits(8, pal_len as u32)?;
            } else {
                bw.write_bits(2, 1)?; // nb_colours selector 1 (10 bits, +256)
                bw.write_bits(10, 0)?;
            }
            bw.write_bits(2, 0)?; // nb_deltas selector 0 -> 0
            bw.write_bits(4, 0)?; // d_pred = 0

            // 2-leaf MA tree: ch_idx > 0 -> left (idx grid, West); else right (palette, Zero).
            let tree_nodes = [
                entropy::MaTreeEncodeNode::Decision {
                    prop: 0,
                    split_val: 0,
                },
                entropy::MaTreeEncodeNode::Leaf { pred: 1 }, // ctx 0: index grid (West)
                entropy::MaTreeEncodeNode::Leaf { pred: 0 }, // ctx 1: palette table (Zero)
            ];
            entropy::write_iso_mod_ma_tree_nodes(bw, &tree_nodes)?;

            let pal_index = |x: usize, y: usize| -> i32 {
                let off = ((y0 + y) * full_w + (x0 + x)) * 4;
                let r = u32::from(rgba.get(off).copied().unwrap_or(0));
                let g = u32::from(rgba.get(off + 1).copied().unwrap_or(0));
                let b = u32::from(rgba.get(off + 2).copied().unwrap_or(0));
                let a = if has_alpha {
                    u32::from(rgba.get(off + 3).copied().unwrap_or(255))
                } else {
                    255
                };
                let key = r | (g << 8) | (b << 16) | (a << 24);
                for (idx, entry) in pal.iter().take(pal_len).enumerate() {
                    if *entry == key {
                        return idx as i32;
                    }
                }
                0
            };

            let mut freqs_idx = [0u32; 48];
            let mut freqs_pal = [0u32; 48];
            for ch in 0..num_ch {
                for i in 0..pal_len {
                    let key = pal.get(i).copied().unwrap_or(0);
                    let v = ((key >> (ch * 8)) & 0xFF) as i32;
                    let (tok, _, _) = iso_hybrid_uint_410_encode(pack_signed(v));
                    if let Some(f) = freqs_pal.get_mut(usize::from(tok)) {
                        *f = f.saturating_add(1);
                    }
                }
            }
            for y in 0..th {
                for x in 0..tw {
                    let cur = pal_index(x, y);
                    let pred = if x > 0 {
                        pal_index(x - 1, y)
                    } else if y > 0 {
                        pal_index(x, y - 1)
                    } else {
                        0
                    };
                    let diff = cur.wrapping_sub(pred);
                    let (tok, _, _) = iso_hybrid_uint_410_encode(pack_signed(diff));
                    if let Some(f) = freqs_idx.get_mut(usize::from(tok)) {
                        *f = f.saturating_add(1);
                    }
                }
            }

            // IsoModDecoder header (num_dist = 2, simple_clustering = 1, nbits = 1 -> [0, 1]):
            bw.write_bits(1, 0)?; // lz77 = 0
            bw.write_bits(1, 1)?; // simple_clustering = 1
            bw.write_bits(2, 1)?; // nbits = 1
            bw.write_bits(1, 0)?; // dist 0 -> cluster 0 (index grid)
            bw.write_bits(1, 1)?; // dist 1 -> cluster 1 (palette table)
            bw.write_bits(1, 1)?; // use_prefix = 1
            // Cluster 0 HybridUintConfig(4, 1, 0) + Cluster 1 HybridUintConfig(4, 1, 0):
            bw.write_bits(4, 4)?;
            bw.write_bits(3, 1)?;
            bw.write_bits(2, 0)?;
            bw.write_bits(4, 4)?;
            bw.write_bits(3, 1)?;
            bw.write_bits(2, 0)?;
            let (codes_idx, lens_idx) = write_iso_mod_prefix_table(bw, &freqs_idx)?;
            let (codes_pal, lens_pal) = write_iso_mod_prefix_table(bw, &freqs_pal)?;

            // Emit channel 0 (palette meta-channel: width = pal_len, height = num_ch, ctx = 1, pred = Zero).
            for ch in 0..num_ch {
                for i in 0..pal_len {
                    let key = pal.get(i).copied().unwrap_or(0);
                    let v = ((key >> (ch * 8)) & 0xFF) as i32;
                    let (tok, nbits, extra) = iso_hybrid_uint_410_encode(pack_signed(v));
                    let l = usize::from(lens_pal.get(usize::from(tok)).copied().unwrap_or(0));
                    if l > 0 {
                        let c = u32::from(codes_pal.get(usize::from(tok)).copied().unwrap_or(0));
                        bw.write_bits(l, c)?;
                    }
                    if nbits > 0 {
                        bw.write_bits(nbits, extra)?;
                    }
                }
            }
            // Emit channel 1 (index grid: width = tw, height = th, ctx = 0, pred = West).
            for y in 0..th {
                for x in 0..tw {
                    let cur = pal_index(x, y);
                    let pred = if x > 0 {
                        pal_index(x - 1, y)
                    } else if y > 0 {
                        pal_index(x, y - 1)
                    } else {
                        0
                    };
                    let diff = cur.wrapping_sub(pred);
                    let (tok, nbits, extra) = iso_hybrid_uint_410_encode(pack_signed(diff));
                    let l = usize::from(lens_idx.get(usize::from(tok)).copied().unwrap_or(0));
                    if l > 0 {
                        let c = u32::from(codes_idx.get(usize::from(tok)).copied().unwrap_or(0));
                        bw.write_bits(l, c)?;
                    }
                    if nbits > 0 {
                        bw.write_bits(nbits, extra)?;
                    }
                }
            }
            return Ok(());
        }
    }

    let use_rct = effort >= 2;
    // ModularHeader:
    bw.write_bits(1, 0)?; // use_global = 0
    bw.write_bits(1, 1)?; // wp_params.default = 1
    if use_rct {
        bw.write_bits(2, 1)?; // nb_transforms = 1
        bw.write_bits(2, 0)?; // tr_id = 0 (RCT)
        bw.write_bits(2, 0)?; // begin_c selector 0 (3 bits)
        bw.write_bits(3, 0)?; // begin_c = 0
        bw.write_bits(2, 0)?; // rct_type selector 0 -> offset 6 (YCoCg)
    } else {
        bw.write_bits(2, 0)?; // nb_transforms = 0
    }

    let pixel_val = |x: usize, y: usize, ch: usize| -> i32 {
        let off = ((y0 + y) * full_w + (x0 + x)) * 4;
        let r = rgba.get(off).copied().unwrap_or(0);
        let g = rgba.get(off + 1).copied().unwrap_or(0);
        let b = rgba.get(off + 2).copied().unwrap_or(0);
        if use_rct && ch < 3 {
            let (yv, cov, cgv) = crate::jxl::simd::rgb_to_ycocg_x8(
                [i32::from(r); 8],
                [i32::from(g); 8],
                [i32::from(b); 8],
            );
            let ycocg = [yv[0], cov[0], cgv[0]];
            ycocg.get(ch).copied().unwrap_or(0)
        } else {
            let px = [i32::from(r), i32::from(g), i32::from(b)];
            if ch < 3 {
                px.get(ch).copied().unwrap_or(0)
            } else {
                i32::from(rgba.get(off + 3).copied().unwrap_or(255))
            }
        }
    };

    let eval_pred = |pred_id: u8, n: i32, w: i32, nw: i32| -> i32 {
        match pred_id {
            0 => 0,
            1 => w,
            2 => n,
            3 => w.wrapping_add(n) / 2,
            _ => iso_clamped_gradient(n, w, nw),
        }
    };

    if effort >= 5 {
        // Select optimal smooth-luma predictor via learn_ma_leaf_predictor on up to 16x16 sample.
        #[cfg(feature = "alloc")]
        let (luma_pred, edge_pred) = {
            let sw = tw.min(16);
            let sh = th.min(16);
            let mut sample = [0i32; 256];
            for y in 0..sh {
                for x in 0..sw {
                    if let Some(slot) = sample.get_mut(y * sw + x) {
                        *slot = pixel_val(x, y, 0);
                    }
                }
            }
            let (raw_pred, _) =
                learn_ma_leaf_predictor(sample.get(..sw * sh).unwrap_or(&[]), sw, sh);
            let lp = match raw_pred {
                0 | 1 | 2 | 5 => raw_pred,
                4 => 3,
                _ => 5,
            };
            // Pick best predictor for high-gradient luma pixels (w - nw > 8).
            let mut sad_west = 0u64;
            let mut sad_luma = 0u64;
            let mut edge_cnt = 0u64;
            for y in 1..th {
                for x in 1..tw {
                    let n = pixel_val(x, y - 1, 0);
                    let w = pixel_val(x - 1, y, 0);
                    let nw = pixel_val(x - 1, y - 1, 0);
                    if w.wrapping_sub(nw) > 8 {
                        let cur = pixel_val(x, y, 0);
                        sad_west = sad_west.saturating_add(u64::from(cur.abs_diff(w)));
                        let pl = eval_pred(lp, n, w, nw);
                        sad_luma = sad_luma.saturating_add(u64::from(cur.abs_diff(pl)));
                        edge_cnt += 1;
                    }
                }
            }
            let ep = if edge_cnt > 0 && sad_west < sad_luma {
                1u8
            } else {
                lp
            };
            (lp, ep)
        };
        #[cfg(not(feature = "alloc"))]
        let (luma_pred, edge_pred) = (5u8, 5u8);

        // 4-leaf gradient-adaptive MA tree (BFS order, matching decode_iso_mod_channel props[10] = w - nw):
        //   node 0: ch_idx > 0 -> node 1 (chroma/alpha), else node 2 (luma)
        //   node 1: ch_idx > 1 -> node 3 (Cg/A, ctx 0),   else node 4 (Co, ctx 1)
        //   node 2: w - nw > 8 -> node 5 (edge, ctx 2),   else node 6 (smooth, ctx 3)
        let tree_nodes = [
            entropy::MaTreeEncodeNode::Decision {
                prop: 0,
                split_val: 0,
            },
            entropy::MaTreeEncodeNode::Decision {
                prop: 0,
                split_val: 1,
            },
            entropy::MaTreeEncodeNode::Decision {
                prop: 10,
                split_val: 8,
            },
            entropy::MaTreeEncodeNode::Leaf { pred: 5 },
            entropy::MaTreeEncodeNode::Leaf { pred: 5 },
            entropy::MaTreeEncodeNode::Leaf { pred: edge_pred },
            entropy::MaTreeEncodeNode::Leaf { pred: luma_pred },
        ];
        entropy::write_iso_mod_ma_tree_nodes(bw, &tree_nodes)?;

        let mut freqs = [[0u32; 48]; 4];
        for ch in 0..num_ch {
            for y in 0..th {
                for x in 0..tw {
                    let n = if y > 0 { pixel_val(x, y - 1, ch) } else { 0 };
                    let w = if x > 0 { pixel_val(x - 1, y, ch) } else { n };
                    let nw = if x > 0 && y > 0 {
                        pixel_val(x - 1, y - 1, ch)
                    } else {
                        n
                    };
                    let w_nw = if x > 0 && y > 0 {
                        w.wrapping_sub(nw)
                    } else {
                        0
                    };
                    let (ctx, pred_id) = match ch {
                        0 if w_nw > 8 => (2usize, edge_pred),
                        0 => (3usize, luma_pred),
                        1 => (1usize, 5u8),
                        _ => (0usize, 5u8),
                    };
                    let pred = eval_pred(pred_id, n, w, nw);
                    let diff = pixel_val(x, y, ch).wrapping_sub(pred);
                    let (tok, _, _) = iso_hybrid_uint_410_encode(pack_signed(diff));
                    if let Some(f) = freqs
                        .get_mut(ctx)
                        .and_then(|arr| arr.get_mut(usize::from(tok)))
                    {
                        *f = f.saturating_add(1);
                    }
                }
            }
        }

        // Cluster similar context histograms using symmetric KL divergence.
        let mut hists = [entropy::RansHistogram::uniform(); 4];
        for ci in 0..4usize {
            let mut c16 = [0u32; 16];
            for (i, dst) in c16.iter_mut().enumerate() {
                let s = freqs.get(ci).map_or(0, |f| {
                    f.get(i * 3).copied().unwrap_or(0)
                        + f.get(i * 3 + 1).copied().unwrap_or(0)
                        + f.get(i * 3 + 2).copied().unwrap_or(0)
                });
                *dst = s;
            }
            if let Some(dst) = hists.get_mut(ci) {
                *dst = entropy::RansHistogram::from_counts(&c16);
            }
        }
        let d01 = entropy::kl_divergence_16(&hists[0], &hists[1]);
        let d23 = entropy::kl_divergence_16(&hists[2], &hists[3]);
        let merge_threshold = 0.02_f32;
        let (num_clusters, cluster_map, cluster_freqs) = if d01 < merge_threshold {
            let _merged = entropy::merge_rans_histograms_kl(&hists[0], &hists[1]);
            let mut f01 = [0u32; 48];
            for (i, dst) in f01.iter_mut().enumerate() {
                let a = freqs[0].get(i).copied().unwrap_or(0);
                let b = freqs[1].get(i).copied().unwrap_or(0);
                *dst = a.saturating_add(b);
            }
            (
                3usize,
                [0u32, 0, 1, 2],
                [f01, freqs[2], freqs[3], [0u32; 48]],
            )
        } else if d23 < merge_threshold {
            let _merged = entropy::merge_rans_histograms_kl(&hists[2], &hists[3]);
            let mut f23 = [0u32; 48];
            for (i, dst) in f23.iter_mut().enumerate() {
                let a = freqs[2].get(i).copied().unwrap_or(0);
                let b = freqs[3].get(i).copied().unwrap_or(0);
                *dst = a.saturating_add(b);
            }
            (
                3usize,
                [0u32, 1, 2, 2],
                [freqs[0], freqs[1], f23, [0u32; 48]],
            )
        } else {
            (4usize, [0u32, 1, 2, 3], freqs)
        };

        // IsoModDecoder header (num_dist = 4, simple_clustering = 1, nbits = 2):
        bw.write_bits(1, 0)?; // lz77 = 0
        bw.write_bits(1, 1)?; // simple_clustering = 1
        bw.write_bits(2, 2)?; // nbits = 2
        for &cid in &cluster_map {
            bw.write_bits(2, cid)?;
        }
        bw.write_bits(1, 1)?; // use_prefix = 1
        for _ in 0..num_clusters {
            bw.write_bits(4, 4)?;
            bw.write_bits(3, 1)?;
            bw.write_bits(2, 0)?;
        }
        let mut codes_all = [[0u16; 48]; 4];
        let mut lens_all = [[0u8; 48]; 4];
        for ci in 0..num_clusters {
            let cf = cluster_freqs.get(ci).copied().unwrap_or([0u32; 48]);
            let (c, l) = write_iso_mod_prefix_table(bw, &cf)?;
            if let Some(dc) = codes_all.get_mut(ci) {
                *dc = c;
            }
            if let Some(dl) = lens_all.get_mut(ci) {
                *dl = l;
            }
        }

        for ch in 0..num_ch {
            for y in 0..th {
                for x in 0..tw {
                    let n = if y > 0 { pixel_val(x, y - 1, ch) } else { 0 };
                    let w = if x > 0 { pixel_val(x - 1, y, ch) } else { n };
                    let nw = if x > 0 && y > 0 {
                        pixel_val(x - 1, y - 1, ch)
                    } else {
                        n
                    };
                    let w_nw = if x > 0 && y > 0 {
                        w.wrapping_sub(nw)
                    } else {
                        0
                    };
                    let (ctx, pred_id) = match ch {
                        0 if w_nw > 8 => (2usize, edge_pred),
                        0 => (3usize, luma_pred),
                        1 => (1usize, 5u8),
                        _ => (0usize, 5u8),
                    };
                    let cid = cluster_map.get(ctx).copied().unwrap_or(0) as usize;
                    let pred = eval_pred(pred_id, n, w, nw);
                    let diff = pixel_val(x, y, ch).wrapping_sub(pred);
                    let (tok, nbits, extra) = iso_hybrid_uint_410_encode(pack_signed(diff));
                    let l = usize::from(
                        lens_all
                            .get(cid)
                            .and_then(|arr| arr.get(usize::from(tok)))
                            .copied()
                            .unwrap_or(0),
                    );
                    if l > 0 {
                        let c = u32::from(
                            codes_all
                                .get(cid)
                                .and_then(|arr| arr.get(usize::from(tok)))
                                .copied()
                                .unwrap_or(0),
                        );
                        bw.write_bits(l, c)?;
                    }
                    if nbits > 0 {
                        bw.write_bits(nbits, extra)?;
                    }
                }
            }
        }
        return Ok(());
    }

    write_iso_mod_single_leaf_ma_tree(bw)?;

    // Pass 1: gather token frequencies.
    let mut freqs = [0u32; 48];
    for ch in 0..num_ch {
        for y in 0..th {
            for x in 0..tw {
                let n = if y > 0 { pixel_val(x, y - 1, ch) } else { 0 };
                let w = if x > 0 { pixel_val(x - 1, y, ch) } else { n };
                let nw = if x > 0 && y > 0 {
                    pixel_val(x - 1, y - 1, ch)
                } else {
                    n
                };
                let pred = eval_pred(5, n, w, nw);
                let diff = pixel_val(x, y, ch).wrapping_sub(pred);
                let (tok, _, _) = iso_hybrid_uint_410_encode(pack_signed(diff));
                if let Some(f) = freqs.get_mut(usize::from(tok)) {
                    *f = f.saturating_add(1);
                }
            }
        }
    }

    // Residual IsoModDecoder header (num_dist = 1):
    bw.write_bits(1, 0)?; // lz77 = 0
    bw.write_bits(1, 1)?; // use_prefix = 1
    // HybridUintConfig(split_exponent = 4, msb_in_token = 1, lsb_in_token = 0) for log_alpha = 15:
    bw.write_bits(4, 4)?; // split_exponent = 4 (4 bits for log_alpha=15)
    bw.write_bits(3, 1)?; // msb_in_token = 1 (3 bits for split_exponent=4)
    bw.write_bits(2, 0)?; // lsb_in_token = 0 (2 bits for split_exponent-msb=3)
    let (codes, lens) = write_iso_mod_prefix_table(bw, &freqs)?;

    // Pass 2: emit prefix codes + extra bits.
    for ch in 0..num_ch {
        for y in 0..th {
            for x in 0..tw {
                let n = if y > 0 { pixel_val(x, y - 1, ch) } else { 0 };
                let w = if x > 0 { pixel_val(x - 1, y, ch) } else { n };
                let nw = if x > 0 && y > 0 {
                    pixel_val(x - 1, y - 1, ch)
                } else {
                    n
                };
                let pred = eval_pred(5, n, w, nw);
                let diff = pixel_val(x, y, ch).wrapping_sub(pred);
                let (tok, nbits, extra) = iso_hybrid_uint_410_encode(pack_signed(diff));
                let l = usize::from(lens.get(usize::from(tok)).copied().unwrap_or(0));
                if l > 0 {
                    let c = u32::from(codes.get(usize::from(tok)).copied().unwrap_or(0));
                    bw.write_bits(l, c)?;
                }
                if nbits > 0 {
                    bw.write_bits(nbits, extra)?;
                }
            }
        }
    }
    Ok(())
}

/// Encodes RGBA8 pixels into a standard ISO/IEC 18181-1 lossless JPEG XL Modular codestream (`FF 0A`).
///
/// Uses `group_dim = 256`: single-group images (`<= 256×256`) encode with zero heap allocation

#[derive(Clone, Copy)]
pub(super) struct JxlWpPredictor {
    pub(super) width: usize,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) true_err_row: [i32; 4],
    pub(super) subpred_err_row: [[u32; 4]; 4],
    pub(super) true_err_w: i32,
    pub(super) true_err_nw: i32,
    pub(super) true_err_n: i32,
    pub(super) true_err_ne: i32,
    pub(super) subpred_err_nw_ww: [u32; 4],
    pub(super) subpred_err_n_w: [u32; 4],
    pub(super) subpred_err_ne: [u32; 4],
}

impl JxlWpPredictor {
    pub(super) const fn new(width: usize) -> Self {
        Self {
            width,
            x: 0,
            y: 0,
            true_err_row: [0; 4],
            subpred_err_row: [[0; 4]; 4],
            true_err_w: 0,
            true_err_nw: 0,
            true_err_n: 0,
            true_err_ne: 0,
            subpred_err_nw_ww: [0; 4],
            subpred_err_n_w: [0; 4],
            subpred_err_ne: [0; 4],
        }
    }

    pub(super) const fn div_lookup(i: usize) -> u32 {
        if i == 0 { 0 } else { (1u32 << 24) / i as u32 }
    }

    pub(super) fn predict(&self, n: i32, nw: i32, ne: i32, w: i32) -> (i64, [i64; 4]) {
        let ew = i64::from(self.true_err_w);
        let enw = i64::from(self.true_err_nw);
        let en = i64::from(self.true_err_n);
        let ene = i64::from(self.true_err_ne);
        let n3 = i64::from(n) << 3;
        let _nw3 = i64::from(nw) << 3;
        let ne3 = i64::from(ne) << 3;
        let w3 = i64::from(w) << 3;
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((ew + en + ene) * 16) >> 5),
            w3 - (((ew + en + enw) * 10) >> 5),
            n3 - ((enw * 7 + en * 7 + ene * 7) >> 5),
        ];
        const WP_W: [u32; 4] = [13, 12, 12, 12];
        let mut weight = [0u32; 4];
        for i in 0..4usize {
            let err_sum = self
                .subpred_err_nw_ww
                .get(i)
                .copied()
                .unwrap_or(0)
                .wrapping_add(self.subpred_err_n_w.get(i).copied().unwrap_or(0))
                .wrapping_add(self.subpred_err_ne.get(i).copied().unwrap_or(0));
            let shift = ((u64::from(err_sum) + 1) >> 5).checked_ilog2().unwrap_or(0);
            let maxw = WP_W.get(i).copied().unwrap_or(12);
            let idx = ((err_sum >> shift) as usize).saturating_add(1).min(64);
            if let Some(wt) = weight.get_mut(i) {
                *wt = 4 + ((maxw * Self::div_lookup(idx)) >> shift);
            }
        }
        let sum_w: u32 = weight.iter().copied().sum();
        let log_w = (u64::from(sum_w) >> 4).ilog2();
        for wt in &mut weight {
            *wt >>= log_w;
        }
        let sum_w: u32 = weight.iter().copied().sum();
        let mut s = (i64::from(sum_w) >> 1) - 1;
        for (sp, &wt) in subpred.iter().zip(&weight) {
            s += sp * i64::from(wt);
        }
        let mut pred = (s * i64::from(Self::div_lookup((sum_w as usize).min(64)))) >> 24;
        if (en ^ ew) | (en ^ enw) <= 0 {
            pred = pred.clamp(n3.min(w3).min(ne3), n3.max(w3).max(ne3));
        }
        (pred, subpred)
    }

    pub(super) fn record(&mut self, pred: i64, subpred: [i64; 4], sample: i32) {
        let s = i64::from(sample);
        let true_err = (pred - (s << 3)) as i32;
        let mut sub_err = [0u32; 4];
        for (e, &sp) in sub_err.iter_mut().zip(&subpred) {
            *e = ((sp.abs_diff(s << 3) + 3) >> 3) as u32;
        }
        if let Some(slot) = self.true_err_row.get_mut(self.x) {
            *slot = true_err;
        }
        if let Some(slot) = self.subpred_err_row.get_mut(self.x) {
            *slot = sub_err;
        }
        self.x += 1;
        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            self.true_err_w = 0;
            self.true_err_n = self.true_err_row.first().copied().unwrap_or(0);
            self.true_err_nw = self.true_err_n;
            self.subpred_err_n_w = self.subpred_err_row.first().copied().unwrap_or([0; 4]);
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            if self.width <= 1 {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else {
                self.true_err_ne = self.true_err_row.get(1).copied().unwrap_or(0);
                self.subpred_err_ne = self.subpred_err_row.get(1).copied().unwrap_or([0; 4]);
            }
        } else {
            self.true_err_w = true_err;
            self.true_err_nw = self.true_err_n;
            self.true_err_n = self.true_err_ne;
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            self.subpred_err_n_w = self.subpred_err_ne;
            for (w0, &w1) in self.subpred_err_n_w.iter_mut().zip(&sub_err) {
                *w0 = w0.wrapping_add(w1);
            }
            if self.x + 1 >= self.width {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else if self.y != 0 {
                let x = self.x;
                self.true_err_ne = self.true_err_row.get(x + 1).copied().unwrap_or(0);
                self.subpred_err_ne = self.subpred_err_row.get(x + 1).copied().unwrap_or([0; 4]);
            }
        }
    }
}

pub(super) fn jxl_modular_predict_2x2_to_4x2(
    grid: &[i32],
    width: usize,
    x: usize,
    y: usize,
    pred_id: u8,
    wp: &JxlWpPredictor,
) -> (i32, Option<(i64, [i64; 4])>) {
    let get = |gx: usize, gy: usize| -> i32 { grid.get(gy * width + gx).copied().unwrap_or(0) };
    let n = if y > 0 {
        get(x, y - 1)
    } else if x > 0 {
        get(x - 1, 0)
    } else {
        0
    };
    let w = if x > 0 {
        get(x - 1, y)
    } else if y > 0 {
        get(0, y - 1)
    } else {
        0
    };
    let nw = if x > 0 && y > 0 { get(x - 1, y - 1) } else { w };
    let ne = if y > 0 && x + 1 < width {
        get(x + 1, y - 1)
    } else {
        n
    };
    match pred_id {
        1 => (w, None),
        5 => {
            let p = (i64::from(n) + i64::from(w) - i64::from(nw))
                .clamp(i64::from(w.min(n)), i64::from(w.max(n))) as i32;
            (p, None)
        }
        6 => {
            let (pred, sp) = wp.predict(n, nw, ne, w);
            (((pred + 3) >> 3) as i32, Some((pred, sp)))
        }
        _ => (0, None),
    }
}

pub(super) const ISO_MAX_DIM: usize = 64;
pub(super) const ISO_MAX_MA_NODES: usize = 64;
pub(super) const ISO_MAX_CLUSTERS: usize = 8;
pub(super) const ISO_MAX_MOD_CHANNELS: usize = 64;
pub(super) const ISO_MAX_MOD_TRANSFORMS: usize = 16;
pub(super) const ISO_MOD_BUF_LEN: usize = 24_576;

#[derive(Clone)]
pub(super) enum IsoModBufferStorage<T, const N: usize> {
    Small([T; N]),
    #[cfg(feature = "alloc")]
    Large(Vec<T>),
}

#[derive(Clone)]
pub(super) struct IsoModBuffer<T, const N: usize> {
    pub(super) storage: IsoModBufferStorage<T, N>,
}

impl<T: Clone + Default, const N: usize> IsoModBuffer<T, N> {
    pub(super) fn small() -> Self {
        Self {
            storage: IsoModBufferStorage::Small(core::array::from_fn(|_| T::default())),
        }
    }

    pub(super) fn new(len: usize) -> Result<Self, DiamError> {
        let mut buffer = Self::small();
        buffer.ensure_len(len)?;
        Ok(buffer)
    }

    pub(super) fn ensure_len(&mut self, len: usize) -> Result<(), DiamError> {
        if len <= self.len() {
            return Ok(());
        }

        #[cfg(feature = "alloc")]
        {
            match &mut self.storage {
                IsoModBufferStorage::Small(small) => {
                    let mut large = Vec::new();
                    large
                        .try_reserve_exact(len)
                        .map_err(|_| DiamError::UnsupportedFormat)?;
                    large.extend(small.iter().cloned());
                    large.resize(len, T::default());
                    self.storage = IsoModBufferStorage::Large(large);
                }
                IsoModBufferStorage::Large(data) => {
                    let additional = len.saturating_sub(data.len());
                    data.try_reserve_exact(additional)
                        .map_err(|_| DiamError::UnsupportedFormat)?;
                    data.resize(len, T::default());
                }
            }
            Ok(())
        }

        #[cfg(not(feature = "alloc"))]
        {
            Err(DiamError::UnsupportedFormat)
        }
    }
}

impl<T, const N: usize> Deref for IsoModBuffer<T, N> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        match &self.storage {
            IsoModBufferStorage::Small(data) => data.as_ref(),
            #[cfg(feature = "alloc")]
            IsoModBufferStorage::Large(data) => data.as_slice(),
        }
    }
}

impl<T, const N: usize> DerefMut for IsoModBuffer<T, N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.storage {
            IsoModBufferStorage::Small(data) => data.as_mut(),
            #[cfg(feature = "alloc")]
            IsoModBufferStorage::Large(data) => data.as_mut_slice(),
        }
    }
}

pub(super) const ISO_DELTA_PALETTE: [[i16; 3]; 72] = [
    [0, 0, 0],
    [4, 4, 4],
    [11, 0, 0],
    [0, 0, -13],
    [0, -12, 0],
    [-10, -10, -10],
    [-18, -18, -18],
    [-27, -27, -27],
    [-18, -18, 0],
    [0, 0, -32],
    [-32, 0, 0],
    [-37, -37, -37],
    [0, -32, -32],
    [24, 24, 45],
    [50, 50, 50],
    [-45, -24, -24],
    [-24, -45, -45],
    [0, -24, -24],
    [-34, -34, 0],
    [-24, 0, -24],
    [-45, -45, -24],
    [64, 64, 64],
    [-32, 0, -32],
    [0, -32, 0],
    [-32, 0, 32],
    [-24, -45, -24],
    [45, 24, 45],
    [24, -24, -45],
    [-45, -24, 24],
    [80, 80, 80],
    [64, 0, 0],
    [0, 0, -64],
    [0, -64, -64],
    [-24, -24, 45],
    [96, 96, 96],
    [64, 64, 0],
    [45, -24, -24],
    [34, -34, 0],
    [112, 112, 112],
    [24, -45, -45],
    [45, 45, -24],
    [0, -32, 32],
    [24, -24, 45],
    [0, 96, 96],
    [45, -24, 24],
    [24, -45, -24],
    [-24, -45, 24],
    [0, -64, 0],
    [96, 0, 0],
    [128, 128, 128],
    [64, 0, 64],
    [144, 144, 144],
    [96, 96, 0],
    [-36, -36, 36],
    [45, -24, -45],
    [45, -45, -24],
    [0, 0, -96],
    [0, 128, 128],
    [0, 96, 0],
    [45, 24, -45],
    [-128, 0, 0],
    [24, -45, 24],
    [-45, 24, -45],
    [64, 0, -64],
    [64, -64, -64],
    [96, 0, 96],
    [45, -45, 24],
    [24, 45, -45],
    [64, 64, -64],
    [128, 128, 0],
    [0, 0, -128],
    [-24, 45, -45],
];

pub(super) const ISO_WP_DIV_LOOKUP: [u32; 65] = [
    0, 16_777_216, 8_388_608, 5_592_405, 4_194_304, 3_355_443, 2_796_202, 2_396_745, 2_097_152,
    1_864_135, 1_677_721, 1_525_201, 1_398_101, 1_290_555, 1_198_372, 1_118_481, 1_048_576,
    986_895, 932_067, 883_011, 838_860, 798_915, 762_600, 729_444, 699_050, 671_088, 645_277,
    621_378, 599_186, 578_524, 559_240, 541_200, 524_288, 508_400, 493_447, 479_349, 466_033,
    453_438, 441_505, 430_185, 419_430, 409_200, 399_457, 390_167, 381_300, 372_827, 364_722,
    356_962, 349_525, 342_392, 335_544, 328_965, 322_638, 316_551, 310_689, 305_040, 299_593,
    294_337, 289_262, 284_359, 279_620, 275_036, 270_600, 266_305, 262_144,
];

#[derive(Clone, Copy, Debug)]
pub(super) struct IsoWpParams {
    pub(super) p1: u32,
    pub(super) p2: u32,
    pub(super) p3a: u32,
    pub(super) p3b: u32,
    pub(super) p3c: u32,
    pub(super) p3d: u32,
    pub(super) p3e: u32,
    pub(super) w: [u32; 4],
}

impl Default for IsoWpParams {
    fn default() -> Self {
        Self {
            p1: 16,
            p2: 10,
            p3a: 7,
            p3b: 7,
            p3c: 7,
            p3d: 0,
            p3e: 0,
            w: [13, 12, 12, 12],
        }
    }
}

pub(super) fn parse_iso_wp_params(br: &mut LsbBitReader<'_>) -> Result<IsoWpParams, DiamError> {
    if br.read_bits(1)? == 1 {
        return Ok(IsoWpParams::default());
    }
    Ok(IsoWpParams {
        p1: br.read_bits(5)?,
        p2: br.read_bits(5)?,
        p3a: br.read_bits(5)?,
        p3b: br.read_bits(5)?,
        p3c: br.read_bits(5)?,
        p3d: br.read_bits(5)?,
        p3e: br.read_bits(5)?,
        w: [
            br.read_bits(4)?,
            br.read_bits(4)?,
            br.read_bits(4)?,
            br.read_bits(4)?,
        ],
    })
}

pub(super) struct IsoWpState {
    pub(super) params: IsoWpParams,
    pub(super) width: usize,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) true_err_row: IsoModBuffer<i32, ISO_MAX_DIM>,
    pub(super) subpred_err_row: IsoModBuffer<[u32; 4], ISO_MAX_DIM>,
    pub(super) true_err_w: i32,
    pub(super) true_err_nw: i32,
    pub(super) true_err_n: i32,
    pub(super) true_err_ne: i32,
    pub(super) subpred_err_nw_ww: [u32; 4],
    pub(super) subpred_err_n_w: [u32; 4],
    pub(super) subpred_err_ne: [u32; 4],
}

impl IsoWpState {
    pub(super) fn new(width: usize, params: IsoWpParams) -> Result<Self, DiamError> {
        Ok(Self {
            params,
            width,
            x: 0,
            y: 0,
            true_err_row: IsoModBuffer::new(width)?,
            subpred_err_row: IsoModBuffer::new(width)?,
            true_err_w: 0,
            true_err_nw: 0,
            true_err_n: 0,
            true_err_ne: 0,
            subpred_err_nw_ww: [0; 4],
            subpred_err_n_w: [0; 4],
            subpred_err_ne: [0; 4],
        })
    }

    pub(super) fn predict(
        &self,
        n: i32,
        nw: i32,
        ne: i32,
        w: i32,
        nn: i32,
    ) -> (i64, i32, [i64; 4]) {
        let tew = i64::from(self.true_err_w);
        let tenw = i64::from(self.true_err_nw);
        let ten = i64::from(self.true_err_n);
        let tene = i64::from(self.true_err_ne);
        let n3 = i64::from(n) << 3;
        let nw3 = i64::from(nw) << 3;
        let ne3 = i64::from(ne) << 3;
        let w3 = i64::from(w) << 3;
        let nn3 = i64::from(nn) << 3;
        let p = &self.params;
        let subpred = [
            w3 + ne3 - n3,
            n3 - (((tew + ten + tene) * i64::from(p.p1)) >> 5),
            w3 - (((tew + ten + tenw) * i64::from(p.p2)) >> 5),
            n3 - ((tenw * i64::from(p.p3a)
                + ten * i64::from(p.p3b)
                + tene * i64::from(p.p3c)
                + (nn3 - n3) * i64::from(p.p3d)
                + (nw3 - w3) * i64::from(p.p3e))
                >> 5),
        ];
        let mut weights = [0u32; 4];
        for i in 0..4usize {
            let es = self
                .subpred_err_nw_ww
                .get(i)
                .copied()
                .unwrap_or(0)
                .wrapping_add(self.subpred_err_n_w.get(i).copied().unwrap_or(0))
                .wrapping_add(self.subpred_err_ne.get(i).copied().unwrap_or(0));
            let shift = ((u64::from(es) + 1) >> 5).checked_ilog2().unwrap_or(0);
            let idx = ((es >> shift) as usize).saturating_add(1).min(64);
            let div = ISO_WP_DIV_LOOKUP.get(idx).copied().unwrap_or(0);
            let mw = p.w.get(i).copied().unwrap_or(12);
            if let Some(slot) = weights.get_mut(i) {
                *slot = 4u32.saturating_add(mw.saturating_mul(div) >> shift);
            }
        }
        let sum0: u32 = weights.iter().copied().sum();
        let log_w = (u64::from(sum0) >> 4).checked_ilog2().unwrap_or(0);
        for wv in &mut weights {
            *wv >>= log_w;
        }
        let sum: u32 = weights.iter().copied().sum();
        let mut acc = (i64::from(sum) >> 1) - 1;
        for i in 0..4usize {
            let sp = subpred.get(i).copied().unwrap_or(0);
            let wv = weights.get(i).copied().unwrap_or(0);
            acc += sp * i64::from(wv);
        }
        let div_sum = ISO_WP_DIV_LOOKUP
            .get((sum as usize).min(64))
            .copied()
            .unwrap_or(0);
        let mut pred = (acc * i64::from(div_sum)) >> 24;
        if ((ten ^ tew) | (ten ^ tenw)) <= 0 {
            let mn = n3.min(w3).min(ne3);
            let mx = n3.max(w3).max(ne3);
            pred = pred.clamp(mn, mx);
        }
        let mut max_err = self.true_err_w;
        for e in [self.true_err_n, self.true_err_nw, self.true_err_ne] {
            if e.unsigned_abs() > max_err.unsigned_abs() {
                max_err = e;
            }
        }
        (pred, max_err, subpred)
    }

    pub(super) fn record(&mut self, pred: i64, subpred: [i64; 4], sample: i32) {
        let s8 = i64::from(sample) << 3;
        let true_err = (pred - s8) as i32;
        let mut sub_err = [0u32; 4];
        for i in 0..4usize {
            let sp = subpred.get(i).copied().unwrap_or(0);
            if let Some(slot) = sub_err.get_mut(i) {
                *slot = ((sp.abs_diff(s8) + 3) >> 3) as u32;
            }
        }
        if let Some(slot) = self.true_err_row.get_mut(self.x) {
            *slot = true_err;
        }
        if let Some(slot) = self.subpred_err_row.get_mut(self.x) {
            *slot = sub_err;
        }
        self.x += 1;
        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            self.true_err_w = 0;
            self.true_err_n = self.true_err_row.first().copied().unwrap_or(0);
            self.true_err_nw = self.true_err_n;
            self.subpred_err_n_w = self.subpred_err_row.first().copied().unwrap_or([0; 4]);
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            if self.width <= 1 {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else {
                self.true_err_ne = self.true_err_row.get(1).copied().unwrap_or(0);
                self.subpred_err_ne = self.subpred_err_row.get(1).copied().unwrap_or([0; 4]);
            }
        } else {
            self.true_err_w = true_err;
            self.true_err_nw = self.true_err_n;
            self.true_err_n = self.true_err_ne;
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            self.subpred_err_n_w = self.subpred_err_ne;
            for i in 0..4usize {
                if let Some(slot) = self.subpred_err_n_w.get_mut(i) {
                    *slot = slot.wrapping_add(sub_err.get(i).copied().unwrap_or(0));
                }
            }
            if self.x + 1 >= self.width {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else if self.y != 0 {
                self.true_err_ne = self.true_err_row.get(self.x + 1).copied().unwrap_or(0);
                self.subpred_err_ne = self
                    .subpred_err_row
                    .get(self.x + 1)
                    .copied()
                    .unwrap_or([0; 4]);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct IsoModNeighbors {
    pub(super) n: i32,
    pub(super) w: i32,
    pub(super) nw: i32,
    pub(super) ne: i32,
    pub(super) nn: i32,
    pub(super) ww: i32,
    pub(super) nee: i32,
}

pub(super) fn iso_mod_predict_14(pred_id: u8, nb: IsoModNeighbors, sc_pred: i64) -> i32 {
    match pred_id {
        0 => 0,
        1 => nb.w,
        2 => nb.n,
        3 => ((i64::from(nb.w) + i64::from(nb.n)) / 2) as i32,
        4 => {
            if nb.n.abs_diff(nb.nw) < nb.w.abs_diff(nb.nw) {
                nb.w
            } else {
                nb.n
            }
        }
        5 => {
            let nl = i64::from(nb.n);
            let wl = i64::from(nb.w);
            let nwl = i64::from(nb.nw);
            (nl + wl - nwl).clamp(wl.min(nl), wl.max(nl)) as i32
        }
        6 => ((sc_pred + 3) >> 3) as i32,
        7 => nb.ne,
        8 => nb.nw,
        9 => nb.ww,
        10 => ((i64::from(nb.w) + i64::from(nb.nw)) / 2) as i32,
        11 => ((i64::from(nb.n) + i64::from(nb.nw)) / 2) as i32,
        12 => ((i64::from(nb.n) + i64::from(nb.ne)) / 2) as i32,
        13 => {
            let s = 6 * i64::from(nb.n) - 2 * i64::from(nb.nn)
                + 7 * i64::from(nb.w)
                + i64::from(nb.ww)
                + i64::from(nb.nee)
                + 3 * i64::from(nb.ne)
                + 8;
            (s / 16) as i32
        }
        _ => 0,
    }
}

#[cfg(feature = "alloc")]
pub(super) const ISO_LZ77_WINDOW_MASK: u32 = (1 << 20) - 1;

#[cfg(feature = "alloc")]
pub(super) const ISO_LZ77_SPECIAL_DISTANCES: [[i8; 2]; 120] = [
    [0, 1],
    [1, 0],
    [1, 1],
    [-1, 1],
    [0, 2],
    [2, 0],
    [1, 2],
    [-1, 2],
    [2, 1],
    [-2, 1],
    [2, 2],
    [-2, 2],
    [0, 3],
    [3, 0],
    [1, 3],
    [-1, 3],
    [3, 1],
    [-3, 1],
    [2, 3],
    [-2, 3],
    [3, 2],
    [-3, 2],
    [0, 4],
    [4, 0],
    [1, 4],
    [-1, 4],
    [4, 1],
    [-4, 1],
    [3, 3],
    [-3, 3],
    [2, 4],
    [-2, 4],
    [4, 2],
    [-4, 2],
    [0, 5],
    [3, 4],
    [-3, 4],
    [4, 3],
    [-4, 3],
    [5, 0],
    [1, 5],
    [-1, 5],
    [5, 1],
    [-5, 1],
    [2, 5],
    [-2, 5],
    [5, 2],
    [-5, 2],
    [4, 4],
    [-4, 4],
    [3, 5],
    [-3, 5],
    [5, 3],
    [-5, 3],
    [0, 6],
    [6, 0],
    [1, 6],
    [-1, 6],
    [6, 1],
    [-6, 1],
    [2, 6],
    [-2, 6],
    [6, 2],
    [-6, 2],
    [4, 5],
    [-4, 5],
    [5, 4],
    [-5, 4],
    [3, 6],
    [-3, 6],
    [6, 3],
    [-6, 3],
    [0, 7],
    [7, 0],
    [1, 7],
    [-1, 7],
    [5, 5],
    [-5, 5],
    [7, 1],
    [-7, 1],
    [4, 6],
    [-4, 6],
    [6, 4],
    [-6, 4],
    [2, 7],
    [-2, 7],
    [7, 2],
    [-7, 2],
    [3, 7],
    [-3, 7],
    [7, 3],
    [-7, 3],
    [5, 6],
    [-5, 6],
    [6, 5],
    [-6, 5],
    [8, 0],
    [4, 7],
    [-4, 7],
    [7, 4],
    [-7, 4],
    [8, 1],
    [8, 2],
    [6, 6],
    [-6, 6],
    [8, 3],
    [5, 7],
    [-5, 7],
    [7, 5],
    [-7, 5],
    [8, 4],
    [6, 7],
    [-6, 7],
    [7, 6],
    [-7, 6],
    [8, 5],
    [7, 7],
    [-7, 7],
    [8, 6],
    [8, 7],
];

#[derive(Clone)]
pub(super) struct IsoLz77State {
    pub(super) enabled: bool,
    #[cfg(feature = "alloc")]
    pub(super) min_symbol: u32,
    #[cfg(feature = "alloc")]
    pub(super) min_length: u32,
    #[cfg(feature = "alloc")]
    pub(super) lz_len_conf: HybridUintConfig,
    #[cfg(feature = "alloc")]
    pub(super) num_to_copy: u32,
    #[cfg(feature = "alloc")]
    pub(super) copy_pos: u32,
    #[cfg(feature = "alloc")]
    pub(super) num_decoded: u32,
    #[cfg(feature = "alloc")]
    pub(super) window: Vec<u32>,
}

impl IsoLz77State {
    pub(super) fn disabled() -> Self {
        Self {
            enabled: false,
            #[cfg(feature = "alloc")]
            min_symbol: 0,
            #[cfg(feature = "alloc")]
            min_length: 0,
            #[cfg(feature = "alloc")]
            lz_len_conf: HybridUintConfig::default(),
            #[cfg(feature = "alloc")]
            num_to_copy: 0,
            #[cfg(feature = "alloc")]
            copy_pos: 0,
            #[cfg(feature = "alloc")]
            num_decoded: 0,
            #[cfg(feature = "alloc")]
            window: Vec::new(),
        }
    }

    pub(super) fn parse(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        if br.read_bits(1)? == 0 {
            return Ok(Self::disabled());
        }
        #[cfg(not(feature = "alloc"))]
        {
            Err(DiamError::UnsupportedFormat)
        }
        #[cfg(feature = "alloc")]
        {
            let min_symbol = br.read_u32_var([0, 0, 0, 15], [224, 512, 4096, 8])?;
            let min_length = br.read_u32_var([0, 0, 2, 8], [3, 4, 5, 9])?;
            let lz_len_conf = parse_jxl_integer_config(br, 8)?;
            Ok(Self {
                enabled: true,
                min_symbol,
                min_length,
                lz_len_conf,
                num_to_copy: 0,
                copy_pos: 0,
                num_decoded: 0,
                window: Vec::new(),
            })
        }
    }
}

#[cfg(feature = "alloc")]
pub(super) struct IsoModDecoderCursor<'a> {
    tables: &'a IsoModDecoder,
    ans_state: u32,
    ans_started: bool,
    lz77: IsoLz77State,
}

#[cfg(feature = "alloc")]
impl IsoModDecoderCursor<'_> {
    pub(super) fn begin(&mut self, br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
        #[cfg(feature = "alloc")]
        {
            self.lz77.num_to_copy = 0;
            self.lz77.num_decoded = 0;
            self.lz77.copy_pos = 0;
        }
        if !self.tables.use_prefix {
            self.ans_state = br.read_bits(32)?;
            self.ans_started = true;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn read_token(
        &mut self,
        br: &mut LsbBitReader<'_>,
        cluster: usize,
    ) -> Result<u32, DiamError> {
        if cluster >= self.tables.num_clusters {
            return Err(DiamError::InvalidHeader);
        }
        if self.tables.use_prefix {
            self.tables
                .prefix_tables
                .get(cluster)
                .ok_or(DiamError::InvalidHeader)?
                .decode_sym(br)
        } else {
            if !self.ans_started {
                self.begin(br)?;
            }
            let hist = self
                .tables
                .ans_hists
                .get(cluster)
                .and_then(|o| o.as_ref())
                .ok_or(DiamError::InvalidHeader)?;
            hist.read_symbol(br, &mut self.ans_state)
        }
    }

    #[inline]
    pub(super) fn read_varint(
        &mut self,
        br: &mut LsbBitReader<'_>,
        ctx: usize,
    ) -> Result<u32, DiamError> {
        self.read_varint_with_multiplier(br, ctx, 0)
    }

    #[inline]
    pub(super) fn read_varint_with_multiplier(
        &mut self,
        br: &mut LsbBitReader<'_>,
        ctx: usize,
        dist_multiplier: u32,
    ) -> Result<u32, DiamError> {
        if ctx >= self.tables.num_dists {
            return Err(DiamError::InvalidHeader);
        }
        let cluster = usize::from(self.tables.clusters.get(ctx).copied().unwrap_or(0));
        if cluster >= self.tables.num_clusters {
            return Err(DiamError::InvalidHeader);
        }
        if !self.lz77.enabled {
            let cfg = self
                .tables
                .configs
                .get(cluster)
                .copied()
                .ok_or(DiamError::InvalidHeader)?;
            let tok = self.read_token(br, cluster)?;
            return cfg.decode_spec(tok, br);
        }
        #[cfg(not(feature = "alloc"))]
        {
            let _ = dist_multiplier;
            Err(DiamError::UnsupportedFormat)
        }
        #[cfg(feature = "alloc")]
        {
            let val = if self.lz77.num_to_copy > 0 {
                let idx = (self.lz77.copy_pos & ISO_LZ77_WINDOW_MASK) as usize;
                let r = self
                    .lz77
                    .window
                    .get(idx)
                    .copied()
                    .ok_or(DiamError::InvalidHeader)?;
                self.lz77.copy_pos = self.lz77.copy_pos.wrapping_add(1);
                self.lz77.num_to_copy -= 1;
                r
            } else {
                let tok = self.read_token(br, cluster)?;
                if tok >= self.lz77.min_symbol {
                    if self.lz77.num_decoded == 0 {
                        return Err(DiamError::InvalidHeader);
                    }
                    let num_to_copy = self
                        .lz77
                        .lz_len_conf
                        .decode_spec(tok - self.lz77.min_symbol, br)?
                        .checked_add(self.lz77.min_length)
                        .ok_or(DiamError::InvalidHeader)?;
                    if num_to_copy == 0 || num_to_copy > (1 << 24) {
                        return Err(DiamError::InvalidHeader);
                    }
                    self.lz77.num_to_copy = num_to_copy;
                    let lz_dist_cluster = usize::from(
                        self.tables
                            .clusters
                            .get(self.tables.num_dists - 1)
                            .copied()
                            .unwrap_or(0),
                    );
                    let dist_tok = self.read_token(br, lz_dist_cluster)?;
                    let dist_cfg = self
                        .tables
                        .configs
                        .get(lz_dist_cluster)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    let distance = dist_cfg.decode_spec(dist_tok, br)?;
                    let distance = if dist_multiplier == 0 {
                        distance
                    } else if let Some(&[off, d]) =
                        ISO_LZ77_SPECIAL_DISTANCES.get(distance as usize)
                    {
                        let computed = i32::from(off)
                            .saturating_add((dist_multiplier as i32).saturating_mul(i32::from(d)));
                        computed.saturating_sub(1).max(0) as u32
                    } else {
                        distance.saturating_sub(120)
                    };
                    let distance =
                        (ISO_LZ77_WINDOW_MASK.min(distance) + 1).min(self.lz77.num_decoded);
                    self.lz77.copy_pos = self.lz77.num_decoded - distance;
                    let idx = (self.lz77.copy_pos & ISO_LZ77_WINDOW_MASK) as usize;
                    let r = self
                        .lz77
                        .window
                        .get(idx)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    self.lz77.copy_pos = self.lz77.copy_pos.wrapping_add(1);
                    self.lz77.num_to_copy -= 1;
                    r
                } else {
                    let cfg = self
                        .tables
                        .configs
                        .get(cluster)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    cfg.decode_spec(tok, br)?
                }
            };
            let widx = (self.lz77.num_decoded & ISO_LZ77_WINDOW_MASK) as usize;
            if let Some(slot) = self.lz77.window.get_mut(widx) {
                *slot = val;
            }
            self.lz77.num_decoded = self.lz77.num_decoded.wrapping_add(1);
            Ok(val)
        }
    }
}

#[derive(Clone)]
pub(super) struct IsoModDecoder {
    pub(super) use_prefix: bool,
    pub(super) clusters: IsoModBuffer<u8, ISO_MAX_MA_NODES>,
    pub(super) num_dists: usize,
    pub(super) num_clusters: usize,
    pub(super) configs: IsoModBuffer<HybridUintConfig, ISO_MAX_CLUSTERS>,
    pub(super) prefix_tables: IsoModBuffer<JxlBrotliPrefix, ISO_MAX_CLUSTERS>,
    pub(super) ans_hists: IsoModBuffer<Option<JxlAnsHistogram>, ISO_MAX_CLUSTERS>,
    pub(super) ans_state: u32,
    pub(super) ans_started: bool,
    pub(super) lz77: IsoLz77State,
}

impl IsoModDecoder {
    #[cfg(feature = "alloc")]
    pub(super) fn cursor(&self) -> IsoModDecoderCursor<'_> {
        IsoModDecoderCursor {
            tables: self,
            ans_state: self.ans_state,
            ans_started: self.ans_started,
            lz77: self.lz77.clone(),
        }
    }

    pub(super) fn parse(br: &mut LsbBitReader<'_>, num_dist: usize) -> Result<Self, DiamError> {
        if num_dist == 0 {
            return Err(DiamError::InvalidHeader);
        }
        let lz77 = IsoLz77State::parse(br)?;
        let eff_num_dist = if lz77.enabled {
            num_dist.checked_add(1).ok_or(DiamError::InvalidHeader)?
        } else {
            num_dist
        };
        let mut clusters = IsoModBuffer::<u8, ISO_MAX_MA_NODES>::new(eff_num_dist)?;
        let num_clusters = if eff_num_dist == 1 {
            1usize
        } else if br.read_bits(1)? == 1 {
            let nbits = br.read_bits(2)? as usize;
            let mut max_c = 0usize;
            for i in 0..eff_num_dist {
                let c = if nbits > 0 {
                    br.read_bits(nbits)? as usize
                } else {
                    0
                };
                if c > max_c {
                    max_c = c;
                }
                if let Some(s) = clusters.get_mut(i) {
                    *s = c as u8;
                }
            }
            max_c + 1
        } else {
            let use_mtf = br.read_bits(1)? == 1;
            let mut meta = Self::parse(br, 1)?;
            meta.begin(br)?;
            let mut raw = IsoModBuffer::<u8, ISO_MAX_MA_NODES>::new(eff_num_dist)?;
            for i in 0..eff_num_dist {
                let c = meta.read_varint(br, 0)?;
                if c > 255 {
                    return Err(DiamError::InvalidHeader);
                }
                if let Some(s) = raw.get_mut(i) {
                    *s = c as u8;
                }
            }
            meta.finalize()?;
            if use_mtf && let Some(slice) = raw.get_mut(..eff_num_dist) {
                inverse_mtf_u8(slice);
            }
            let mut max_c = 0usize;
            for i in 0..eff_num_dist {
                let c = raw.get(i).copied().unwrap_or(0);
                if usize::from(c) > max_c {
                    max_c = usize::from(c);
                }
                if let Some(s) = clusters.get_mut(i) {
                    *s = c;
                }
            }
            max_c + 1
        };
        if num_clusters == 0 || num_clusters > 256 {
            return Err(DiamError::UnsupportedFormat);
        }
        let use_prefix = br.read_bits(1)? == 1;
        let log_alpha = if !use_prefix { 5 + br.read_bits(2)? } else { 0 };
        let mut configs = IsoModBuffer::<HybridUintConfig, ISO_MAX_CLUSTERS>::new(num_clusters)?;
        let max_log_alpha = if use_prefix { 15 } else { log_alpha };
        for i in 0..num_clusters {
            let cfg = parse_jxl_integer_config(br, max_log_alpha)?;
            if let Some(s) = configs.get_mut(i) {
                *s = cfg;
            }
        }
        let mut prefix_tables =
            IsoModBuffer::<JxlBrotliPrefix, ISO_MAX_CLUSTERS>::new(num_clusters)?;
        let mut ans_hists =
            IsoModBuffer::<Option<JxlAnsHistogram>, ISO_MAX_CLUSTERS>::new(num_clusters)?;
        if use_prefix {
            for i in 0..num_clusters {
                let alpha = if br.read_bits(1)? == 1 {
                    let n = br.read_bits(4)? as usize;
                    1usize + (1usize << n) + (br.read_bits(n)? as usize)
                } else {
                    1usize
                };
                let tbl = read_jxl_brotli_prefix_table(br, alpha)?;
                if let Some(s) = prefix_tables.get_mut(i) {
                    *s = tbl;
                }
            }
        } else {
            for i in 0..num_clusters {
                let h = JxlAnsHistogram::parse(br, log_alpha)?;
                if let Some(s) = ans_hists.get_mut(i) {
                    *s = Some(h);
                }
            }
        }
        Ok(Self {
            use_prefix,
            clusters,
            num_dists: eff_num_dist,
            num_clusters,
            configs,
            prefix_tables,
            ans_hists,
            ans_state: 0,
            ans_started: false,
            lz77,
        })
    }

    pub(super) fn begin(&mut self, br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
        #[cfg(feature = "alloc")]
        {
            self.lz77.num_to_copy = 0;
            self.lz77.num_decoded = 0;
            self.lz77.copy_pos = 0;
        }
        if !self.use_prefix {
            self.ans_state = br.read_bits(32)?;
            self.ans_started = true;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn read_token(
        &mut self,
        br: &mut LsbBitReader<'_>,
        cluster: usize,
    ) -> Result<u32, DiamError> {
        if cluster >= self.num_clusters {
            return Err(DiamError::InvalidHeader);
        }
        if self.use_prefix {
            self.prefix_tables
                .get(cluster)
                .ok_or(DiamError::InvalidHeader)?
                .decode_sym(br)
        } else {
            if !self.ans_started {
                self.begin(br)?;
            }
            let hist = self
                .ans_hists
                .get(cluster)
                .and_then(|o| o.as_ref())
                .ok_or(DiamError::InvalidHeader)?;
            hist.read_symbol(br, &mut self.ans_state)
        }
    }

    #[inline]
    pub(super) fn read_varint(
        &mut self,
        br: &mut LsbBitReader<'_>,
        ctx: usize,
    ) -> Result<u32, DiamError> {
        self.read_varint_with_multiplier(br, ctx, 0)
    }

    #[inline]
    pub(super) fn read_varint_with_multiplier(
        &mut self,
        br: &mut LsbBitReader<'_>,
        ctx: usize,
        dist_multiplier: u32,
    ) -> Result<u32, DiamError> {
        if ctx >= self.num_dists {
            return Err(DiamError::InvalidHeader);
        }
        let cluster = usize::from(self.clusters.get(ctx).copied().unwrap_or(0));
        if cluster >= self.num_clusters {
            return Err(DiamError::InvalidHeader);
        }
        if !self.lz77.enabled {
            let cfg = self
                .configs
                .get(cluster)
                .copied()
                .ok_or(DiamError::InvalidHeader)?;
            let tok = self.read_token(br, cluster)?;
            return cfg.decode_spec(tok, br);
        }
        #[cfg(not(feature = "alloc"))]
        {
            let _ = dist_multiplier;
            Err(DiamError::UnsupportedFormat)
        }
        #[cfg(feature = "alloc")]
        {
            let val = if self.lz77.num_to_copy > 0 {
                let idx = (self.lz77.copy_pos & ISO_LZ77_WINDOW_MASK) as usize;
                let r = self
                    .lz77
                    .window
                    .get(idx)
                    .copied()
                    .ok_or(DiamError::InvalidHeader)?;
                self.lz77.copy_pos = self.lz77.copy_pos.wrapping_add(1);
                self.lz77.num_to_copy -= 1;
                r
            } else {
                let tok = self.read_token(br, cluster)?;
                if tok >= self.lz77.min_symbol {
                    if self.lz77.num_decoded == 0 {
                        return Err(DiamError::InvalidHeader);
                    }
                    let num_to_copy = self
                        .lz77
                        .lz_len_conf
                        .decode_spec(tok - self.lz77.min_symbol, br)?
                        .checked_add(self.lz77.min_length)
                        .ok_or(DiamError::InvalidHeader)?;
                    if num_to_copy == 0 || num_to_copy > (1 << 24) {
                        return Err(DiamError::InvalidHeader);
                    }
                    self.lz77.num_to_copy = num_to_copy;
                    let lz_dist_cluster =
                        usize::from(self.clusters.get(self.num_dists - 1).copied().unwrap_or(0));
                    let dist_tok = self.read_token(br, lz_dist_cluster)?;
                    let dist_cfg = self
                        .configs
                        .get(lz_dist_cluster)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    let distance = dist_cfg.decode_spec(dist_tok, br)?;
                    let distance = if dist_multiplier == 0 {
                        distance
                    } else if let Some(&[off, d]) =
                        ISO_LZ77_SPECIAL_DISTANCES.get(distance as usize)
                    {
                        let computed = i32::from(off)
                            .saturating_add((dist_multiplier as i32).saturating_mul(i32::from(d)));
                        computed.saturating_sub(1).max(0) as u32
                    } else {
                        distance.saturating_sub(120)
                    };
                    let distance =
                        (ISO_LZ77_WINDOW_MASK.min(distance) + 1).min(self.lz77.num_decoded);
                    self.lz77.copy_pos = self.lz77.num_decoded - distance;
                    let idx = (self.lz77.copy_pos & ISO_LZ77_WINDOW_MASK) as usize;
                    let r = self
                        .lz77
                        .window
                        .get(idx)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    self.lz77.copy_pos = self.lz77.copy_pos.wrapping_add(1);
                    self.lz77.num_to_copy -= 1;
                    r
                } else {
                    let cfg = self
                        .configs
                        .get(cluster)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    cfg.decode_spec(tok, br)?
                }
            };
            let offset = (self.lz77.num_decoded & ISO_LZ77_WINDOW_MASK) as usize;
            if self.lz77.window.len() <= offset {
                self.lz77
                    .window
                    .try_reserve(1)
                    .map_err(|_| DiamError::UnsupportedFormat)?;
                self.lz77.window.push(val);
            } else if let Some(slot) = self.lz77.window.get_mut(offset) {
                *slot = val;
            }
            self.lz77.num_decoded = self.lz77.num_decoded.wrapping_add(1);
            Ok(val)
        }
    }

    pub(super) fn finalize(&mut self) -> Result<(), DiamError> {
        if !self.use_prefix && self.ans_started && self.ans_state != 0x130000 {
            return Err(DiamError::InvalidHeader);
        }
        self.ans_started = false;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IsoModMaNode {
    Decision {
        property: u32,
        value: i32,
        left: u32,
        right: u32,
    },
    Leaf {
        ctx: u32,
        predictor: u8,
        offset: i32,
        multiplier: u32,
    },
}

impl Default for IsoModMaNode {
    fn default() -> Self {
        Self::Leaf {
            ctx: 0,
            predictor: 0,
            offset: 0,
            multiplier: 1,
        }
    }
}

type MaLeaf = (usize, u8, i32, i32);

#[derive(Clone)]
pub(super) struct IsoModMaConfig {
    pub(super) nodes: IsoModBuffer<IsoModMaNode, ISO_MAX_MA_NODES>,
    pub(super) decoder: IsoModDecoder,
}

impl IsoModMaConfig {
    pub(super) fn parse(br: &mut LsbBitReader<'_>) -> Result<Self, DiamError> {
        let mut tree_dec = IsoModDecoder::parse(br, 6)?;
        tree_dec.begin(br)?;
        let mut raw_prop = IsoModBuffer::<u32, ISO_MAX_MA_NODES>::small();
        let mut raw_val = IsoModBuffer::<i32, ISO_MAX_MA_NODES>::small();
        let mut raw_ctx = IsoModBuffer::<u32, ISO_MAX_MA_NODES>::small();
        let mut raw_pred = IsoModBuffer::<u8, ISO_MAX_MA_NODES>::small();
        let mut raw_off = IsoModBuffer::<i32, ISO_MAX_MA_NODES>::small();
        let mut raw_mul = IsoModBuffer::<u32, ISO_MAX_MA_NODES>::small();
        let mut is_leaf = IsoModBuffer::<bool, ISO_MAX_MA_NODES>::small();
        let mut nodes_left = 1usize;
        let mut ctx = 0usize;
        let mut len = 0usize;
        while nodes_left > 0 {
            raw_prop.ensure_len(len + 1)?;
            raw_val.ensure_len(len + 1)?;
            raw_ctx.ensure_len(len + 1)?;
            raw_pred.ensure_len(len + 1)?;
            raw_off.ensure_len(len + 1)?;
            raw_mul.ensure_len(len + 1)?;
            is_leaf.ensure_len(len + 1)?;
            nodes_left -= 1;
            let prop = tree_dec.read_varint(br, 1)?;
            if let Some(p_sub) = prop.checked_sub(1) {
                let val = unpack_signed(tree_dec.read_varint(br, 0)?);
                if let (Some(rp), Some(rv)) = (raw_prop.get_mut(len), raw_val.get_mut(len)) {
                    *rp = p_sub;
                    *rv = val;
                }
                nodes_left = nodes_left.saturating_add(2);
            } else {
                let pred = tree_dec.read_varint(br, 2)?;
                if pred > 13 {
                    return Err(DiamError::InvalidHeader);
                }
                let off = unpack_signed(tree_dec.read_varint(br, 3)?);
                let ml = tree_dec.read_varint(br, 4)?;
                if ml > 30 {
                    return Err(DiamError::InvalidHeader);
                }
                let mb = tree_dec.read_varint(br, 5)?;
                if mb > (1u32 << (31 - ml)).saturating_sub(2) {
                    return Err(DiamError::InvalidHeader);
                }
                let mul = mb.saturating_add(1) << ml;
                if let (Some(il), Some(rc), Some(rp), Some(ro), Some(rm)) = (
                    is_leaf.get_mut(len),
                    raw_ctx.get_mut(len),
                    raw_pred.get_mut(len),
                    raw_off.get_mut(len),
                    raw_mul.get_mut(len),
                ) {
                    *il = true;
                    *rc = ctx as u32;
                    *rp = pred as u8;
                    *ro = off;
                    *rm = mul;
                }
                ctx += 1;
            }
            len += 1;
        }
        tree_dec.finalize()?;
        let decoder = IsoModDecoder::parse(br, ctx)?;
        let mut nodes = IsoModBuffer::<IsoModMaNode, ISO_MAX_MA_NODES>::new(len)?;
        // ISO/IEC 18181-1 serializes MA trees in BFS order; rebuild via FIFO queue.
        let mut queue = IsoModBuffer::<usize, ISO_MAX_MA_NODES>::new(len.max(1))?;
        let q_cap = queue.len();
        let mut q_head = 0usize;
        let mut q_tail = 0usize;
        let mut q_len = 0usize;
        for i in (0..len).rev() {
            let leaf = is_leaf.get(i).copied().unwrap_or(true);
            let node = if leaf {
                IsoModMaNode::Leaf {
                    ctx: raw_ctx.get(i).copied().unwrap_or(0),
                    predictor: raw_pred.get(i).copied().unwrap_or(0),
                    offset: raw_off.get(i).copied().unwrap_or(0),
                    multiplier: raw_mul.get(i).copied().unwrap_or(1),
                }
            } else {
                if q_len < 2 {
                    return Err(DiamError::InvalidHeader);
                }
                let right = queue.get(q_head).copied().unwrap_or(0) as u32;
                q_head = (q_head + 1) % q_cap;
                let left = queue.get(q_head).copied().unwrap_or(0) as u32;
                q_head = (q_head + 1) % q_cap;
                q_len -= 2;
                IsoModMaNode::Decision {
                    property: raw_prop.get(i).copied().unwrap_or(0),
                    value: raw_val.get(i).copied().unwrap_or(0),
                    left,
                    right,
                }
            };
            if let Some(dst) = nodes.get_mut(i) {
                *dst = node;
            }
            if let Some(dst) = queue.get_mut(q_tail) {
                *dst = i;
            }
            q_tail = (q_tail + 1) % q_cap;
            q_len += 1;
        }
        Ok(Self { nodes, decoder })
    }

    pub(super) fn eval(&self, props: &[i32; 16], prev_props: &[i32]) -> (u32, u8, i32, u32) {
        let mut idx = 0usize;
        for _ in 0..self.nodes.len() {
            let Some(node) = self.nodes.get(idx) else {
                break;
            };
            match *node {
                IsoModMaNode::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    let pi = property as usize;
                    let p = if pi < 16 {
                        props.get(pi).copied().unwrap_or(0)
                    } else {
                        prev_props.get(pi - 16).copied().unwrap_or(0)
                    };
                    idx = if p > value {
                        left as usize
                    } else {
                        right as usize
                    };
                }
                IsoModMaNode::Leaf {
                    ctx,
                    predictor,
                    offset,
                    multiplier,
                } => {
                    return (ctx, predictor, offset, multiplier);
                }
            }
        }
        (0, 0, 0, 1)
    }

    /// Evaluates the MA tree when every visited node depends only on `ch_idx`
    /// (`property == 0`) or `stream_id` (`property == 1`). Returns `None` if any
    /// visited node inspects a pixel-dependent property.
    pub(super) fn eval_channel_invariant(
        &self,
        ch_idx: i32,
        stream_id: i32,
    ) -> Option<(usize, u8, i32, i32)> {
        self.eval_channel_invariant_from(0, ch_idx, stream_id)
    }

    fn eval_channel_invariant_from(
        &self,
        start_idx: usize,
        ch_idx: i32,
        stream_id: i32,
    ) -> Option<(usize, u8, i32, i32)> {
        let mut idx = start_idx;
        for _ in 0..self.nodes.len() {
            let node = self.nodes.get(idx)?;
            match *node {
                IsoModMaNode::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    let p = match property {
                        0 => ch_idx,
                        1 => stream_id,
                        _ => return None,
                    };
                    idx = if p > value {
                        left as usize
                    } else {
                        right as usize
                    };
                }
                IsoModMaNode::Leaf {
                    ctx,
                    predictor,
                    offset,
                    multiplier,
                } => {
                    return Some((ctx as usize, predictor, offset, multiplier as i32));
                }
            }
        }
        None
    }

    /// Evaluates the MA tree when the only pixel-dependent split encountered for
    /// `(ch_idx, stream_id)` is `property == 10` (`W - NW > split_val`), with both
    /// child subtrees resolving to leaves whose predictor is in `{0, 1, 2, 3, 5}`.
    pub(super) fn eval_gradient_split(
        &self,
        ch_idx: i32,
        stream_id: i32,
    ) -> Option<(i32, MaLeaf, MaLeaf)> {
        let mut idx = 0usize;
        for _ in 0..self.nodes.len() {
            let node = self.nodes.get(idx)?;
            match *node {
                IsoModMaNode::Decision {
                    property,
                    value,
                    left,
                    right,
                } => match property {
                    0 => {
                        idx = if ch_idx > value {
                            left as usize
                        } else {
                            right as usize
                        };
                    }
                    1 => {
                        idx = if stream_id > value {
                            left as usize
                        } else {
                            right as usize
                        };
                    }
                    10 => {
                        let hi =
                            self.eval_channel_invariant_from(left as usize, ch_idx, stream_id)?;
                        let lo =
                            self.eval_channel_invariant_from(right as usize, ch_idx, stream_id)?;
                        if matches!(hi.1, 0 | 1 | 2 | 3 | 5) && matches!(lo.1, 0 | 1 | 2 | 3 | 5) {
                            return Some((value, hi, lo));
                        }
                        return None;
                    }
                    _ => return None,
                },
                IsoModMaNode::Leaf { .. } => return None,
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct IsoModChannelInfo {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) hshift: i32,
    pub(super) vshift: i32,
    pub(super) offset: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct IsoModSqueezeParam {
    pub(super) horizontal: bool,
    pub(super) in_place: bool,
    pub(super) begin_c: usize,
    pub(super) num_c: usize,
}

#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)]
pub(super) enum IsoModTransform {
    Rct {
        begin_c: usize,
        rct_type: u32,
    },
    Palette {
        begin_c: usize,
        num_c: usize,
        nb_colours: usize,
        nb_deltas: usize,
        d_pred: u8,
        wp: IsoWpParams,
    },
    Squeeze {
        params: [IsoModSqueezeParam; 16],
        count: usize,
    },
}

pub(super) fn iso_mod_squeeze_tendency(a: i32, b: i32, c: i32) -> i32 {
    if a >= b && b >= c {
        let mut x = (4i64 * i64::from(a) - 3 * i64::from(c) - i64::from(b) + 6) / 12;
        if x - (x & 1) > 2 * (i64::from(a) - i64::from(b)) {
            x = 2 * (i64::from(a) - i64::from(b)) + 1;
        }
        if x + (x & 1) > 2 * (i64::from(b) - i64::from(c)) {
            x = 2 * (i64::from(b) - i64::from(c));
        }
        x as i32
    } else if a <= b && b <= c {
        let mut x = (4i64 * i64::from(a) - 3 * i64::from(c) - i64::from(b) - 6) / 12;
        if x + (x & 1) < 2 * (i64::from(a) - i64::from(b)) {
            x = 2 * (i64::from(a) - i64::from(b)) - 1;
        }
        if x - (x & 1) < 2 * (i64::from(b) - i64::from(c)) {
            x = 2 * (i64::from(b) - i64::from(c));
        }
        x as i32
    } else {
        0
    }
}

pub(super) struct IsoModArena {
    pub(super) data: IsoModBuffer<i32, ISO_MOD_BUF_LEN>,
    pub(super) used: usize,
}

impl IsoModArena {
    pub(super) fn new() -> Self {
        Self {
            data: IsoModBuffer::small(),
            used: 0,
        }
    }

    pub(super) fn alloc(&mut self, len: usize) -> Result<usize, DiamError> {
        let off = self.used;
        let end = off.checked_add(len).ok_or(DiamError::UnsupportedFormat)?;

        self.data.ensure_len(end)?;

        self.data
            .get_mut(off..end)
            .ok_or(DiamError::UnsupportedFormat)?
            .fill(0);

        self.used = end;
        Ok(off)
    }
}

pub(super) fn iso_mod_set_default_squeeze(
    channels: &[IsoModChannelInfo],
    num_ch: usize,
    nb_meta: usize,
) -> ([IsoModSqueezeParam; 16], usize) {
    let mut out = [IsoModSqueezeParam {
        horizontal: false,
        in_place: false,
        begin_c: 0,
        num_c: 0,
    }; 16];
    let mut count = 0usize;
    if nb_meta >= num_ch {
        return (out, 0);
    }
    let first = channels.get(nb_meta).copied().unwrap_or_default();
    let mut w = first.width;
    let mut h = first.height;
    if num_ch - nb_meta >= 3 {
        let next = channels.get(nb_meta + 1).copied().unwrap_or_default();
        if next.width == w && next.height == h && count + 2 <= out.len() {
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: true,
                    in_place: false,
                    begin_c: nb_meta + 1,
                    num_c: 2,
                };
            }
            count += 1;
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: false,
                    in_place: false,
                    begin_c: nb_meta + 1,
                    num_c: 2,
                };
            }
            count += 1;
        }
    }
    let rem = num_ch - nb_meta;
    if h >= w && h > 8 && count < out.len() {
        if let Some(s) = out.get_mut(count) {
            *s = IsoModSqueezeParam {
                horizontal: false,
                in_place: true,
                begin_c: nb_meta,
                num_c: rem,
            };
        }
        count += 1;
        h = h.div_ceil(2);
    }
    while (w > 8 || h > 8) && count < out.len() {
        if w > 8 {
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: true,
                    in_place: true,
                    begin_c: nb_meta,
                    num_c: rem,
                };
            }
            count += 1;
            w = w.div_ceil(2);
        }
        if h > 8 && count < out.len() {
            if let Some(s) = out.get_mut(count) {
                *s = IsoModSqueezeParam {
                    horizontal: false,
                    in_place: true,
                    begin_c: nb_meta,
                    num_c: rem,
                };
            }
            count += 1;
            h = h.div_ceil(2);
        }
    }
    (out, count)
}

pub(super) fn iso_mod_inverse_rct(
    arena: &mut IsoModArena,
    chs: [IsoModChannelInfo; 3],
    rct_type: u32,
) -> Result<(), DiamError> {
    let w = chs[0].width;
    let h = chs[0].height;
    let perm = rct_type / 7;
    let ty = rct_type % 7;
    let n = w.checked_mul(h).ok_or(DiamError::InvalidHeader)?;
    let mut start = 0usize;
    if ty == 6 && perm == 0 {
        while start + 8 <= n {
            let mut y = [0_i32; 8];
            let mut co = [0_i32; 8];
            let mut cg = [0_i32; 8];
            for (k, ((yd, cod), cgd)) in y
                .iter_mut()
                .zip(co.iter_mut())
                .zip(cg.iter_mut())
                .enumerate()
            {
                *yd = arena
                    .data
                    .get(chs[0].offset + start + k)
                    .copied()
                    .unwrap_or(0);
                *cod = arena
                    .data
                    .get(chs[1].offset + start + k)
                    .copied()
                    .unwrap_or(0);
                *cgd = arena
                    .data
                    .get(chs[2].offset + start + k)
                    .copied()
                    .unwrap_or(0);
            }
            let (r, g, b) = crate::jxl::simd::ycocg_to_rgb_x8(y, co, cg);
            for (k, ((rv, gv), bv)) in r.into_iter().zip(g).zip(b).enumerate() {
                if let Some(s) = arena.data.get_mut(chs[0].offset + start + k) {
                    *s = rv;
                }
                if let Some(s) = arena.data.get_mut(chs[1].offset + start + k) {
                    *s = gv;
                }
                if let Some(s) = arena.data.get_mut(chs[2].offset + start + k) {
                    *s = bv;
                }
            }
            start += 8;
        }
    }
    for i in start..n {
        let a = core::num::Wrapping(arena.data.get(chs[0].offset + i).copied().unwrap_or(0));
        let b = core::num::Wrapping(arena.data.get(chs[1].offset + i).copied().unwrap_or(0));
        let c = core::num::Wrapping(arena.data.get(chs[2].offset + i).copied().unwrap_or(0));
        let (d, e, f) = if ty == 6 {
            let tmp = a - (c >> 1);
            let e = c + tmp;
            let f = tmp - (b >> 1);
            let d = f + b;
            (d.0, e.0, f.0)
        } else {
            let d = a;
            let f = if (ty & 1) != 0 { c + a } else { c };
            let e = if (ty >> 1) == 1 {
                b + a
            } else if (ty >> 1) == 2 {
                b + ((a + f) >> 1)
            } else {
                b
            };
            (d.0, e.0, f.0)
        };
        let (o0, o1, o2) = match perm {
            1 => (e, f, d),
            2 => (f, d, e),
            3 => (d, f, e),
            4 => (e, d, f),
            5 => (f, e, d),
            _ => (d, e, f),
        };
        if let Some(s) = arena.data.get_mut(chs[0].offset + i) {
            *s = o0;
        }
        if let Some(s) = arena.data.get_mut(chs[1].offset + i) {
            *s = o1;
        }
        if let Some(s) = arena.data.get_mut(chs[2].offset + i) {
            *s = o2;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct IsoModPaletteParams {
    pub(super) nb_colours: usize,
    pub(super) nb_deltas: usize,
    pub(super) d_pred: u8,
    pub(super) wp: IsoWpParams,
    pub(super) bit_depth: u32,
}

pub(super) fn iso_mod_inverse_palette(
    arena: &mut IsoModArena,
    pal_ch: IsoModChannelInfo,
    target_chs: &[IsoModChannelInfo],
    params: IsoModPaletteParams,
) -> Result<(), DiamError> {
    let IsoModPaletteParams {
        nb_colours,
        nb_deltas,
        d_pred,
        wp,
        bit_depth,
    } = params;
    let w = target_chs.first().map_or(0, |c| c.width);
    let h = target_chs.first().map_or(0, |c| c.height);
    let num_c = target_chs.len();
    let nb_col = nb_colours as i32;
    let nb_del = nb_deltas as i32;
    let mut any_delta = false;
    let max_val = (1i32 << bit_depth.min(24)).saturating_sub(1);
    for y in 0..h {
        for x in 0..w {
            let idx_pos = y * w + x;
            let index = target_chs
                .first()
                .and_then(|c| arena.data.get(c.offset + idx_pos).copied())
                .unwrap_or(0);
            if index < nb_del {
                any_delta = true;
            }
            if index >= 0 && index < nb_col {
                let pi = index as usize;
                for (c, tc) in target_chs.iter().enumerate() {
                    let pv = arena
                        .data
                        .get(pal_ch.offset + c * pal_ch.width + pi)
                        .copied()
                        .unwrap_or(0);
                    if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                        *dst = pv;
                    }
                }
            } else if index >= nb_col {
                let mut rel = index - nb_col;
                if rel < 64 {
                    for (c, tc) in target_chs.iter().enumerate() {
                        let v = ((rel >> (2 * c)) % 4) * max_val / 4
                            + (1i32 << bit_depth.saturating_sub(3));
                        if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                            *dst = v;
                        }
                    }
                } else {
                    rel -= 64;
                    for tc in target_chs {
                        let v = (rel % 5) * max_val / 4;
                        rel /= 5;
                        if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                            *dst = v;
                        }
                    }
                }
            } else {
                for (c, tc) in target_chs.iter().enumerate() {
                    let v = if c >= 3 {
                        0
                    } else {
                        let neg = -(index + 1);
                        let ri = (neg % 143) as usize;
                        let mut tmp = i32::from(
                            ISO_DELTA_PALETTE
                                .get((ri + 1) >> 1)
                                .and_then(|r| r.get(c))
                                .copied()
                                .unwrap_or(0),
                        );
                        if (ri & 1) == 0 {
                            tmp = -tmp;
                        }
                        if bit_depth > 8 {
                            tmp <<= bit_depth.min(24) - 8;
                        }
                        tmp
                    };
                    if let Some(dst) = arena.data.get_mut(tc.offset + idx_pos) {
                        *dst = v;
                    }
                }
            }
        }
    }
    let _ = (any_delta, num_c, d_pred, wp);
    Ok(())
}

pub(super) fn iso_mod_inverse_palette_with_mask(
    arena: &mut IsoModArena,
    pal_ch: IsoModChannelInfo,
    target_chs: &[IsoModChannelInfo],
    params: IsoModPaletteParams,
) -> Result<(), DiamError> {
    let w = target_chs.first().map_or(0, |c| c.width);
    let h = target_chs.first().map_or(0, |c| c.height);
    let area = w.checked_mul(h).ok_or(DiamError::InvalidHeader)?;
    let mut need_delta = IsoModBuffer::<bool, { ISO_MAX_DIM * ISO_MAX_DIM }>::new(area)?;
    let nb_del = params.nb_deltas as i32;
    let mut any_delta = false;
    for i in 0..(w * h) {
        let index = target_chs
            .first()
            .and_then(|c| arena.data.get(c.offset + i).copied())
            .unwrap_or(0);
        if index < nb_del {
            if let Some(s) = need_delta.get_mut(i) {
                *s = true;
            }
            any_delta = true;
        }
    }
    iso_mod_inverse_palette(arena, pal_ch, target_chs, params)?;
    let d_pred = params.d_pred;
    let wp = params.wp;
    if !any_delta {
        return Ok(());
    }
    for tc in target_chs {
        let mut wp_state = IsoWpState::new(w, wp)?;
        let mut prev_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
        let mut curr_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
        for y in 0..h {
            for x in 0..w {
                let w_val = if x > 0 {
                    curr_row.get(x - 1).copied().unwrap_or(0)
                } else if y > 0 {
                    prev_row.first().copied().unwrap_or(0)
                } else {
                    0
                };
                let n_val = if y > 0 {
                    prev_row.get(x).copied().unwrap_or(0)
                } else {
                    w_val
                };
                let nw_val = if y > 0 && x > 0 {
                    prev_row.get(x - 1).copied().unwrap_or(0)
                } else if y > 0 {
                    n_val
                } else {
                    w_val
                };
                let ne_val = if y > 0 && x + 1 < w {
                    prev_row.get(x + 1).copied().unwrap_or(n_val)
                } else {
                    n_val
                };
                let nee_val = if y > 0 && x + 2 < w {
                    prev_row.get(x + 2).copied().unwrap_or(ne_val)
                } else {
                    ne_val
                };
                let nn_val = if y > 1 {
                    arena
                        .data
                        .get(tc.offset + (y - 2) * w + x)
                        .copied()
                        .unwrap_or(n_val)
                } else {
                    n_val
                };
                let ww_val = if x >= 2 {
                    curr_row.get(x - 2).copied().unwrap_or(w_val)
                } else {
                    w_val
                };
                let (sc_p, _, sc_sub) = if d_pred == 6 {
                    wp_state.predict(n_val, nw_val, ne_val, w_val, nn_val)
                } else {
                    (0, 0, [0; 4])
                };
                let pos = y * w + x;
                let mut sample = arena.data.get(tc.offset + pos).copied().unwrap_or(0);
                if need_delta.get(pos).copied().unwrap_or(false) {
                    let diff = iso_mod_predict_14(
                        d_pred,
                        IsoModNeighbors {
                            n: n_val,
                            w: w_val,
                            nw: nw_val,
                            ne: ne_val,
                            nn: nn_val,
                            ww: ww_val,
                            nee: nee_val,
                        },
                        sc_p,
                    );
                    sample = sample.wrapping_add(diff);
                    if let Some(dst) = arena.data.get_mut(tc.offset + pos) {
                        *dst = sample;
                    }
                }
                if d_pred == 6 {
                    wp_state.record(sc_p, sc_sub, sample);
                }
                if let Some(dst) = curr_row.get_mut(x) {
                    *dst = sample;
                }
            }
            if let (Some(dst), Some(src)) = (prev_row.get_mut(..w), curr_row.get(..w)) {
                dst.copy_from_slice(src);
            }
        }
    }
    Ok(())
}

pub(super) fn iso_mod_inverse_squeeze_h(
    arena: &mut IsoModArena,
    avg_ch: IsoModChannelInfo,
    res_ch: IsoModChannelInfo,
) -> Result<IsoModChannelInfo, DiamError> {
    let avg_w = avg_ch.width;
    let res_w = res_ch.width;
    let full_w = avg_w + res_w;
    let h = avg_ch.height;
    let out_off = arena.alloc(full_w.checked_mul(h).ok_or(DiamError::InvalidHeader)?)?;
    for y in 0..h {
        let mut avg = arena
            .data
            .get(avg_ch.offset + y * avg_w)
            .copied()
            .unwrap_or(0);
        let mut left = avg;
        for x in 0..res_w {
            let residu = arena
                .data
                .get(res_ch.offset + y * res_w + x)
                .copied()
                .unwrap_or(0);
            let next_avg = if x + 1 < avg_w {
                arena
                    .data
                    .get(avg_ch.offset + y * avg_w + x + 1)
                    .copied()
                    .unwrap_or(avg)
            } else {
                avg
            };
            let diff = residu.wrapping_add(iso_mod_squeeze_tendency(left, avg, next_avg));
            let first = avg.wrapping_add(diff / 2);
            let second = first.wrapping_sub(diff);
            if let Some(s) = arena.data.get_mut(out_off + y * full_w + 2 * x) {
                *s = first;
            }
            if let Some(s) = arena.data.get_mut(out_off + y * full_w + 2 * x + 1) {
                *s = second;
            }
            avg = next_avg;
            left = second;
        }
        if (full_w & 1) == 1 {
            let last = arena
                .data
                .get(avg_ch.offset + y * avg_w + avg_w - 1)
                .copied()
                .unwrap_or(0);
            if let Some(s) = arena.data.get_mut(out_off + y * full_w + full_w - 1) {
                *s = last;
            }
        }
    }
    Ok(IsoModChannelInfo {
        width: full_w,
        height: h,
        hshift: avg_ch.hshift,
        vshift: avg_ch.vshift,
        offset: out_off,
    })
}

pub(super) fn iso_mod_inverse_squeeze_v(
    arena: &mut IsoModArena,
    avg_ch: IsoModChannelInfo,
    res_ch: IsoModChannelInfo,
) -> Result<IsoModChannelInfo, DiamError> {
    let w = avg_ch.width;
    let avg_h = avg_ch.height;
    let res_h = res_ch.height;
    let full_h = avg_h + res_h;
    let out_off = arena.alloc(w.checked_mul(full_h).ok_or(DiamError::InvalidHeader)?)?;
    for x in 0..w {
        let mut avg = arena.data.get(avg_ch.offset + x).copied().unwrap_or(0);
        let mut top = avg;
        for y in 0..res_h {
            let residu = arena
                .data
                .get(res_ch.offset + y * w + x)
                .copied()
                .unwrap_or(0);
            let next_avg = if y + 1 < avg_h {
                arena
                    .data
                    .get(avg_ch.offset + (y + 1) * w + x)
                    .copied()
                    .unwrap_or(avg)
            } else {
                avg
            };
            let diff = residu.wrapping_add(iso_mod_squeeze_tendency(top, avg, next_avg));
            let first = avg.wrapping_add(diff / 2);
            let second = first.wrapping_sub(diff);
            if let Some(s) = arena.data.get_mut(out_off + (2 * y) * w + x) {
                *s = first;
            }
            if let Some(s) = arena.data.get_mut(out_off + (2 * y + 1) * w + x) {
                *s = second;
            }
            avg = next_avg;
            top = second;
        }
        if (full_h & 1) == 1 {
            let last = arena
                .data
                .get(avg_ch.offset + (avg_h - 1) * w + x)
                .copied()
                .unwrap_or(0);
            if let Some(s) = arena.data.get_mut(out_off + (full_h - 1) * w + x) {
                *s = last;
            }
        }
    }
    Ok(IsoModChannelInfo {
        width: w,
        height: full_h,
        hshift: avg_ch.hshift,
        vshift: avg_ch.vshift,
        offset: out_off,
    })
}

pub(super) fn decode_iso_mod_channel(
    br: &mut LsbBitReader<'_>,
    ma: &mut IsoModMaConfig,
    arena: &mut IsoModArena,
    channels: &[IsoModChannelInfo],
    ch_idx: usize,
    stream_id: i32,
    wp_params: IsoWpParams,
) -> Result<(), DiamError> {
    let ch = channels
        .get(ch_idx)
        .copied()
        .ok_or(DiamError::InvalidHeader)?;
    let w = ch.width;
    let h = ch.height;
    if w == 0 || h == 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    if let Some((ctx, pred_id, offset, multiplier)) =
        ma.eval_channel_invariant(ch_idx as i32, stream_id)
        && matches!(pred_id, 0 | 1 | 2 | 3 | 5)
    {
        let w_u32 = w as u32;
        let base_off = ch.offset;
        let total = w.checked_mul(h).ok_or(DiamError::InvalidHeader)?;
        let end_off = base_off
            .checked_add(total)
            .ok_or(DiamError::InvalidHeader)?;
        if end_off > arena.data.len() {
            return Err(DiamError::InvalidHeader);
        }
        let plane = arena
            .data
            .get_mut(base_off..end_off)
            .ok_or(DiamError::InvalidHeader)?;
        match pred_id {
            0 => {
                for dst in plane.iter_mut() {
                    let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                    *dst = unpack_signed(raw_v)
                        .wrapping_mul(multiplier)
                        .wrapping_add(offset);
                }
            }
            1 => {
                for y in 0..h {
                    let row_start = y * w;
                    let mut w_val = if y > 0 {
                        plane.get(row_start - w).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    if let Some(row) = plane.get_mut(row_start..row_start + w) {
                        for dst in row.iter_mut() {
                            let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                            let res = unpack_signed(raw_v)
                                .wrapping_mul(multiplier)
                                .wrapping_add(offset);
                            let sample = res.wrapping_add(w_val);
                            *dst = sample;
                            w_val = sample;
                        }
                    }
                }
            }
            2 => {
                // First row uses West (0 at x == 0).
                let mut w_val = 0i32;
                if let Some(row0) = plane.get_mut(..w) {
                    for dst in row0.iter_mut() {
                        let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                        let res = unpack_signed(raw_v)
                            .wrapping_mul(multiplier)
                            .wrapping_add(offset);
                        let sample = res.wrapping_add(w_val);
                        *dst = sample;
                        w_val = sample;
                    }
                }
                for y in 1..h {
                    let row_start = y * w;
                    let (prev_part, curr_part) = plane.split_at_mut(row_start);
                    if let (Some(prev_row), Some(curr_row)) =
                        (prev_part.get(row_start - w..), curr_part.get_mut(..w))
                    {
                        for (&n_val, dst) in prev_row.iter().zip(curr_row.iter_mut()) {
                            let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                            let res = unpack_signed(raw_v)
                                .wrapping_mul(multiplier)
                                .wrapping_add(offset);
                            *dst = res.wrapping_add(n_val);
                        }
                    }
                }
            }
            3 => {
                // First row uses West (0 at x == 0).
                let mut w_val = 0i32;
                if let Some(row0) = plane.get_mut(..w) {
                    for dst in row0.iter_mut() {
                        let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                        let res = unpack_signed(raw_v)
                            .wrapping_mul(multiplier)
                            .wrapping_add(offset);
                        let sample = res.wrapping_add(w_val);
                        *dst = sample;
                        w_val = sample;
                    }
                }
                for y in 1..h {
                    let row_start = y * w;
                    let (prev_part, curr_part) = plane.split_at_mut(row_start);
                    if let (Some(prev_row), Some(curr_row)) =
                        (prev_part.get(row_start - w..), curr_part.get_mut(..w))
                    {
                        let mut w_val = prev_row.first().copied().unwrap_or(0);
                        for (&n_val, dst) in prev_row.iter().zip(curr_row.iter_mut()) {
                            let pred = ((i64::from(w_val) + i64::from(n_val)) / 2) as i32;
                            let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                            let res = unpack_signed(raw_v)
                                .wrapping_mul(multiplier)
                                .wrapping_add(offset);
                            let sample = res.wrapping_add(pred);
                            *dst = sample;
                            w_val = sample;
                        }
                    }
                }
            }
            5 => {
                // First row uses West (0 at x == 0).
                let mut w_val = 0i32;
                if let Some(row0) = plane.get_mut(..w) {
                    for dst in row0.iter_mut() {
                        let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                        let res = unpack_signed(raw_v)
                            .wrapping_mul(multiplier)
                            .wrapping_add(offset);
                        let sample = res.wrapping_add(w_val);
                        *dst = sample;
                        w_val = sample;
                    }
                }
                for y in 1..h {
                    let row_start = y * w;
                    let (prev_part, curr_part) = plane.split_at_mut(row_start);
                    if let (Some(prev_row), Some(curr_row)) =
                        (prev_part.get(row_start - w..), curr_part.get_mut(..w))
                    {
                        let first_n = prev_row.first().copied().unwrap_or(0);
                        let mut w_val = first_n;
                        let mut nw_val = first_n;
                        for (&n_val, dst) in prev_row.iter().zip(curr_row.iter_mut()) {
                            let nl = i64::from(n_val);
                            let wl = i64::from(w_val);
                            let nwl = i64::from(nw_val);
                            let pred = (nl + wl - nwl).clamp(wl.min(nl), wl.max(nl)) as i32;
                            let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                            let res = unpack_signed(raw_v)
                                .wrapping_mul(multiplier)
                                .wrapping_add(offset);
                            let sample = res.wrapping_add(pred);
                            *dst = sample;
                            nw_val = n_val;
                            w_val = sample;
                        }
                    }
                }
            }
            _ => {}
        }
        return Ok(());
    }
    if let Some((split_val, hi_leaf, lo_leaf)) = ma.eval_gradient_split(ch_idx as i32, stream_id) {
        let w_u32 = w as u32;
        let base_off = ch.offset;
        let total = w.checked_mul(h).ok_or(DiamError::InvalidHeader)?;
        let end_off = base_off
            .checked_add(total)
            .ok_or(DiamError::InvalidHeader)?;
        if end_off > arena.data.len() {
            return Err(DiamError::InvalidHeader);
        }
        let plane = arena
            .data
            .get_mut(base_off..end_off)
            .ok_or(DiamError::InvalidHeader)?;
        // Row 0: w_nw is always 0, so leaf selection is constant for the entire row.
        let (ctx0, pred0, off0, mul0) = if 0 > split_val { hi_leaf } else { lo_leaf };
        let mut w_val = 0i32;
        if let Some(row0) = plane.get_mut(..w) {
            for dst in row0.iter_mut() {
                let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx0, w_u32)?;
                let res = unpack_signed(raw_v).wrapping_mul(mul0).wrapping_add(off0);
                let pred = match pred0 {
                    0 => 0,
                    _ => w_val,
                };
                let sample = res.wrapping_add(pred);
                *dst = sample;
                w_val = sample;
            }
        }
        for y in 1..h {
            let row_start = y * w;
            let (prev_part, curr_part) = plane.split_at_mut(row_start);
            if let (Some(prev_row), Some(curr_row)) =
                (prev_part.get(row_start - w..), curr_part.get_mut(..w))
            {
                let first_n = prev_row.first().copied().unwrap_or(0);
                let mut w_val = first_n;
                let mut nw_val = first_n;
                for (&n_val, dst) in prev_row.iter().zip(curr_row.iter_mut()) {
                    let w_nw = w_val.wrapping_sub(nw_val);
                    let (ctx, pred_id, offset, multiplier) =
                        if w_nw > split_val { hi_leaf } else { lo_leaf };
                    let pred = match pred_id {
                        0 => 0,
                        1 => w_val,
                        2 => n_val,
                        3 => ((i64::from(w_val) + i64::from(n_val)) / 2) as i32,
                        _ => {
                            let nl = i64::from(n_val);
                            let wl = i64::from(w_val);
                            let nwl = i64::from(nw_val);
                            (nl + wl - nwl).clamp(wl.min(nl), wl.max(nl)) as i32
                        }
                    };
                    let raw_v = ma.decoder.read_varint_with_multiplier(br, ctx, w_u32)?;
                    let res = unpack_signed(raw_v)
                        .wrapping_mul(multiplier)
                        .wrapping_add(offset);
                    let sample = res.wrapping_add(pred);
                    *dst = sample;
                    nw_val = n_val;
                    w_val = sample;
                }
            }
        }
        return Ok(());
    }
    let mut prev_same_dims = [0usize; 8];
    let mut num_prev = 0usize;
    for p in (0..ch_idx).rev() {
        let pc = channels.get(p).copied().unwrap_or_default();
        if pc.width == w && pc.height == h && num_prev < prev_same_dims.len() {
            if let Some(s) = prev_same_dims.get_mut(num_prev) {
                *s = p;
            }
            num_prev += 1;
        }
    }
    let mut wp = IsoWpState::new(w, wp_params)?;
    let mut prev_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
    let mut curr_row = IsoModBuffer::<i32, ISO_MAX_DIM>::new(w)?;
    let mut prev_grad = 0i32;
    let mut prev_props = [0i32; 32];
    for y in 0..h {
        let mut w_val = if y > 0 {
            prev_row.first().copied().unwrap_or(0)
        } else {
            0
        };
        let mut n_val = w_val;
        let mut nw_val = w_val;
        prev_grad = if y > 0 { prev_grad } else { 0 };
        for x in 0..w {
            let ne_val = if y > 0 && x + 1 < w {
                prev_row.get(x + 1).copied().unwrap_or(n_val)
            } else {
                n_val
            };
            let nee_val = if y > 0 && x + 2 < w {
                prev_row.get(x + 2).copied().unwrap_or(ne_val)
            } else {
                ne_val
            };
            let nn_val = if y > 1 {
                arena
                    .data
                    .get(ch.offset + (y - 2) * w + x)
                    .copied()
                    .unwrap_or(n_val)
            } else {
                n_val
            };
            let ww_val = if x >= 2 {
                curr_row.get(x - 2).copied().unwrap_or(w_val)
            } else {
                w_val
            };
            let (sc_pred, sc_err, sc_sub) = wp.predict(n_val, nw_val, ne_val, w_val, nn_val);
            let w_nw = w_val.wrapping_sub(nw_val);
            let local_grad = w_nw.wrapping_add(n_val);
            let props = [
                ch_idx as i32,
                stream_id,
                y as i32,
                x as i32,
                n_val.unsigned_abs() as i32,
                w_val.unsigned_abs() as i32,
                n_val,
                w_val,
                w_val.wrapping_sub(prev_grad),
                local_grad,
                w_nw,
                nw_val.wrapping_sub(n_val),
                n_val.wrapping_sub(ne_val),
                n_val.wrapping_sub(nn_val),
                w_val.wrapping_sub(ww_val),
                sc_err,
            ];
            for pi in 0..num_prev.min(8) {
                let pch = channels
                    .get(prev_same_dims.get(pi).copied().unwrap_or(0))
                    .copied()
                    .unwrap_or_default();
                let cv = arena.data.get(pch.offset + y * w + x).copied().unwrap_or(0);
                let g = match (x, y) {
                    (0, 0) => 0,
                    (0, _) => arena
                        .data
                        .get(pch.offset + (y - 1) * w)
                        .copied()
                        .unwrap_or(0),
                    (_, 0) => arena.data.get(pch.offset + x - 1).copied().unwrap_or(0),
                    _ => {
                        let pn = arena
                            .data
                            .get(pch.offset + (y - 1) * w + x)
                            .copied()
                            .unwrap_or(0);
                        let pw = arena
                            .data
                            .get(pch.offset + y * w + x - 1)
                            .copied()
                            .unwrap_or(0);
                        let pnw = arena
                            .data
                            .get(pch.offset + (y - 1) * w + x - 1)
                            .copied()
                            .unwrap_or(0);
                        (pn + pw - pnw).clamp(pw.min(pn), pw.max(pn))
                    }
                };
                let base = pi * 4;
                if let Some(s) = prev_props.get_mut(base) {
                    *s = cv.abs();
                }
                if let Some(s) = prev_props.get_mut(base + 1) {
                    *s = cv;
                }
                if let Some(s) = prev_props.get_mut(base + 2) {
                    *s = cv.abs_diff(g) as i32;
                }
                if let Some(s) = prev_props.get_mut(base + 3) {
                    *s = cv.wrapping_sub(g);
                }
            }
            let (ctx, pred_id, offset, multiplier) = ma.eval(&props, &prev_props);
            let raw_v = ma
                .decoder
                .read_varint_with_multiplier(br, ctx as usize, w as u32)?;
            let res = unpack_signed(raw_v)
                .wrapping_mul(multiplier as i32)
                .wrapping_add(offset);
            let pred = iso_mod_predict_14(
                pred_id,
                IsoModNeighbors {
                    n: n_val,
                    w: w_val,
                    nw: nw_val,
                    ne: ne_val,
                    nn: nn_val,
                    ww: ww_val,
                    nee: nee_val,
                },
                sc_pred,
            );
            let sample = res.wrapping_add(pred);
            if let Some(dst) = arena.data.get_mut(ch.offset + y * w + x) {
                *dst = sample;
            }
            if let Some(dst) = curr_row.get_mut(x) {
                *dst = sample;
            }
            wp.record(sc_pred, sc_sub, sample);
            prev_grad = local_grad;
            w_val = sample;
            if y == 0 {
                nw_val = sample;
                n_val = sample;
            } else if x + 1 < w {
                nw_val = n_val;
                n_val = prev_row.get(x + 1).copied().unwrap_or(sample);
            }
        }
        if let (Some(dst), Some(src)) = (prev_row.get_mut(..w), curr_row.get(..w)) {
            dst.copy_from_slice(src);
        }
        prev_grad = 0;
    }
    Ok(())
}

pub(super) struct IsoModHeader {
    pub(super) use_global: bool,
    pub(super) wp_params: IsoWpParams,
    pub(super) transforms: [IsoModTransform; ISO_MAX_MOD_TRANSFORMS],
    pub(super) nb_transforms: usize,
    pub(super) channels: [IsoModChannelInfo; ISO_MAX_MOD_CHANNELS],
    pub(super) num_ch: usize,
    #[cfg(feature = "alloc")]
    pub(super) nb_meta: usize,
}

pub(super) fn parse_iso_mod_header(
    br: &mut LsbBitReader<'_>,
    initial_dims: &[(usize, usize)],
) -> Result<IsoModHeader, DiamError> {
    let use_global = br.read_bits(1)? == 1;
    let wp_params = parse_iso_wp_params(br)?;
    let nb_transforms = br.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18])? as usize;
    if nb_transforms > ISO_MAX_MOD_TRANSFORMS {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut transforms = [IsoModTransform::Rct {
        begin_c: 0,
        rct_type: 0,
    }; ISO_MAX_MOD_TRANSFORMS];
    let mut channels = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
    let mut num_ch = initial_dims.len();
    if num_ch > ISO_MAX_MOD_CHANNELS {
        return Err(DiamError::UnsupportedFormat);
    }
    for (i, &(w, h)) in initial_dims.iter().enumerate() {
        if let Some(s) = channels.get_mut(i) {
            *s = IsoModChannelInfo {
                width: w,
                height: h,
                hshift: 0,
                vshift: 0,
                offset: 0,
            };
        }
    }
    let mut nb_meta = 0usize;
    for t_idx in 0..nb_transforms {
        let tr_id = br.read_bits(2)?;
        let tr = match tr_id {
            0 => {
                let begin_c = br.read_u32_var([3, 6, 10, 13], [0, 8, 72, 1096])? as usize;
                let rct_type = br.read_u32_var([0, 2, 4, 6], [6, 0, 2, 10])?;
                if begin_c + 3 > num_ch {
                    return Err(DiamError::InvalidHeader);
                }
                IsoModTransform::Rct { begin_c, rct_type }
            }
            1 => {
                let begin_c = br.read_u32_var([3, 6, 10, 13], [0, 8, 72, 1096])? as usize;
                let num_c = br.read_u32_var([0, 0, 0, 13], [1, 3, 4, 1])? as usize;
                let nb_colours = br.read_u32_var([8, 10, 12, 16], [0, 256, 1280, 5376])? as usize;
                let nb_deltas = br.read_u32_var([0, 8, 10, 16], [0, 1, 257, 1281])? as usize;
                let d_pred = br.read_bits(4)? as u8;
                if d_pred > 13 || begin_c + num_c > num_ch || nb_colours == 0 {
                    return Err(DiamError::InvalidHeader);
                }
                if begin_c < nb_meta {
                    if begin_c + num_c > nb_meta {
                        return Err(DiamError::InvalidHeader);
                    }
                    nb_meta = nb_meta + 2 - num_c;
                } else {
                    nb_meta += 1;
                }
                // Collapse target channels into index channel + prepend palette meta-channel.
                for i in (begin_c + 1)..(num_ch - num_c + 1) {
                    let src = channels.get(i + num_c - 1).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i) {
                        *dst = src;
                    }
                }
                num_ch = num_ch - num_c + 1;
                if num_ch + 1 > ISO_MAX_MOD_CHANNELS {
                    return Err(DiamError::UnsupportedFormat);
                }
                for i in (1..=num_ch).rev() {
                    let src = channels.get(i - 1).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i) {
                        *dst = src;
                    }
                }
                if let Some(first) = channels.first_mut() {
                    *first = IsoModChannelInfo {
                        width: nb_colours,
                        height: num_c,
                        hshift: -1,
                        vshift: -1,
                        offset: 0,
                    };
                }
                num_ch += 1;
                IsoModTransform::Palette {
                    begin_c,
                    num_c,
                    nb_colours,
                    nb_deltas,
                    d_pred,
                    wp: wp_params,
                }
            }
            2 => {
                let num_sq = br.read_u32_var([0, 4, 6, 8], [0, 1, 9, 41])? as usize;
                if num_sq > 16 {
                    return Err(DiamError::UnsupportedFormat);
                }
                let (mut params, mut count) = if num_sq == 0 {
                    iso_mod_set_default_squeeze(&channels, num_ch, nb_meta)
                } else {
                    (
                        [IsoModSqueezeParam {
                            horizontal: false,
                            in_place: false,
                            begin_c: 0,
                            num_c: 0,
                        }; 16],
                        num_sq,
                    )
                };
                if num_sq > 0 {
                    for s in params.iter_mut().take(num_sq) {
                        let horizontal = br.read_bits(1)? == 1;
                        let in_place = br.read_bits(1)? == 1;
                        let begin_c = br.read_u32_var([3, 6, 10, 13], [0, 8, 72, 1096])? as usize;
                        let num_c = br.read_u32_var([0, 0, 0, 4], [1, 2, 3, 4])? as usize;
                        *s = IsoModSqueezeParam {
                            horizontal,
                            in_place,
                            begin_c,
                            num_c,
                        };
                    }
                }
                for si in 0..count {
                    let sp = params.get(si).copied().unwrap_or(IsoModSqueezeParam {
                        horizontal: false,
                        in_place: false,
                        begin_c: 0,
                        num_c: 0,
                    });
                    let end = sp.begin_c + sp.num_c;
                    if end > num_ch || num_ch + sp.num_c > ISO_MAX_MOD_CHANNELS {
                        return Err(DiamError::UnsupportedFormat);
                    }
                    if sp.begin_c < nb_meta {
                        if !sp.in_place || end > nb_meta {
                            return Err(DiamError::InvalidHeader);
                        }
                        nb_meta += sp.num_c;
                    }
                    let mut res_buf = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
                    for k in 0..sp.num_c {
                        let ci = sp.begin_c + k;
                        let mut ch = channels.get(ci).copied().unwrap_or_default();
                        let mut res = ch;
                        if sp.horizontal {
                            let len = ch.width;
                            ch.width = len.div_ceil(2);
                            res.width = len / 2;
                            if ch.hshift >= 0 {
                                ch.hshift += 1;
                            }
                            if res.hshift >= 0 {
                                res.hshift += 1;
                            }
                        } else {
                            let len = ch.height;
                            ch.height = len.div_ceil(2);
                            res.height = len / 2;
                            if ch.vshift >= 0 {
                                ch.vshift += 1;
                            }
                            if res.vshift >= 0 {
                                res.vshift += 1;
                            }
                        }
                        if let Some(dst) = channels.get_mut(ci) {
                            *dst = ch;
                        }
                        if let Some(dst) = res_buf.get_mut(k) {
                            *dst = res;
                        }
                    }
                    if sp.in_place {
                        let shift = num_ch - end;
                        for k in (0..shift).rev() {
                            let src = channels.get(end + k).copied().unwrap_or_default();
                            if let Some(dst) = channels.get_mut(end + sp.num_c + k) {
                                *dst = src;
                            }
                        }
                        for k in 0..sp.num_c {
                            if let Some(dst) = channels.get_mut(end + k) {
                                *dst = res_buf.get(k).copied().unwrap_or_default();
                            }
                        }
                    } else {
                        for k in 0..sp.num_c {
                            if let Some(dst) = channels.get_mut(num_ch + k) {
                                *dst = res_buf.get(k).copied().unwrap_or_default();
                            }
                        }
                    }
                    num_ch += sp.num_c;
                }
                if count == 0 {
                    count = 0;
                }
                IsoModTransform::Squeeze { params, count }
            }
            _ => return Err(DiamError::InvalidHeader),
        };
        if let Some(dst) = transforms.get_mut(t_idx) {
            *dst = tr;
        }
    }
    Ok(IsoModHeader {
        use_global,
        wp_params,
        transforms,
        nb_transforms,
        channels,
        num_ch,
        #[cfg(any(feature = "alloc", test))]
        #[cfg(feature = "alloc")]
        nb_meta,
    })
}

pub(super) fn apply_iso_mod_inverse_transforms(
    arena: &mut IsoModArena,
    channels: &mut [IsoModChannelInfo; ISO_MAX_MOD_CHANNELS],
    num_ch: &mut usize,
    transforms: &[IsoModTransform],
    bit_depth: u32,
) -> Result<(), DiamError> {
    for &tr in transforms.iter().rev() {
        match tr {
            IsoModTransform::Rct { begin_c, rct_type } => {
                let c0 = channels.get(begin_c).copied().unwrap_or_default();
                let c1 = channels.get(begin_c + 1).copied().unwrap_or_default();
                let c2 = channels.get(begin_c + 2).copied().unwrap_or_default();
                iso_mod_inverse_rct(arena, [c0, c1, c2], rct_type)?;
            }
            IsoModTransform::Palette {
                begin_c,
                num_c,
                nb_colours,
                nb_deltas,
                d_pred,
                wp,
            } => {
                let pal_ch = channels.first().copied().unwrap_or_default();
                for i in 0..(*num_ch - 1) {
                    let src = channels.get(i + 1).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i) {
                        *dst = src;
                    }
                }
                *num_ch -= 1;
                let leader = channels.get(begin_c).copied().unwrap_or_default();
                let len = leader
                    .width
                    .checked_mul(leader.height)
                    .ok_or(DiamError::InvalidHeader)?;
                for i in (begin_c + 1..*num_ch).rev() {
                    let src = channels.get(i).copied().unwrap_or_default();
                    if let Some(dst) = channels.get_mut(i + num_c - 1) {
                        *dst = src;
                    }
                }
                for k in 1..num_c {
                    let off = arena.alloc(len)?;
                    if let Some(dst) = channels.get_mut(begin_c + k) {
                        *dst = IsoModChannelInfo {
                            width: leader.width,
                            height: leader.height,
                            hshift: leader.hshift,
                            vshift: leader.vshift,
                            offset: off,
                        };
                    }
                }
                *num_ch += num_c - 1;
                if let Some(targets) = channels.get(begin_c..begin_c + num_c) {
                    iso_mod_inverse_palette_with_mask(
                        arena,
                        pal_ch,
                        targets,
                        IsoModPaletteParams {
                            nb_colours,
                            nb_deltas,
                            d_pred,
                            wp,
                            bit_depth,
                        },
                    )?;
                }
            }
            IsoModTransform::Squeeze { params, count } => {
                for si in (0..count).rev() {
                    let sp = params.get(si).copied().unwrap_or(IsoModSqueezeParam {
                        horizontal: false,
                        in_place: false,
                        begin_c: 0,
                        num_c: 0,
                    });
                    let end = sp.begin_c + sp.num_c;
                    let res_start = if sp.in_place { end } else { *num_ch - sp.num_c };
                    let mut res_tmp = [IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS];
                    for k in 0..sp.num_c {
                        if let Some(dst) = res_tmp.get_mut(k) {
                            *dst = channels.get(res_start + k).copied().unwrap_or_default();
                        }
                    }
                    if sp.in_place {
                        for k in end..(*num_ch - sp.num_c) {
                            let src = channels.get(k + sp.num_c).copied().unwrap_or_default();
                            if let Some(dst) = channels.get_mut(k) {
                                *dst = src;
                            }
                        }
                    }
                    *num_ch -= sp.num_c;
                    for k in 0..sp.num_c {
                        let avg_ch = channels.get(sp.begin_c + k).copied().unwrap_or_default();
                        let res_ch = res_tmp.get(k).copied().unwrap_or_default();
                        let merged = if sp.horizontal {
                            iso_mod_inverse_squeeze_h(arena, avg_ch, res_ch)?
                        } else {
                            iso_mod_inverse_squeeze_v(arena, avg_ch, res_ch)?
                        };
                        if let Some(dst) = channels.get_mut(sp.begin_c + k) {
                            *dst = merged;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Decodes a single-group ISO/IEC 18181-1 `GlobalModular` stream into `arena`, applying all
/// inverse transforms (`RCT`, `Palette`, `Squeeze`), and returns the final channel table.
pub(super) fn decode_iso_jxl_global_modular(
    br: &mut LsbBitReader<'_>,
    initial_dims: &[(usize, usize)],
    bit_depth: u32,
    arena: &mut IsoModArena,
) -> Result<([IsoModChannelInfo; ISO_MAX_MOD_CHANNELS], usize), DiamError> {
    let global_ma_present = br.read_bits(1)? == 1;
    let mut global_ma = if global_ma_present {
        Some(IsoModMaConfig::parse(br)?)
    } else {
        None
    };
    if initial_dims.is_empty() {
        return Ok(([IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS], 0));
    }
    let mut hdr = parse_iso_mod_header(br, initial_dims)?;
    let mut local_ma = if hdr.use_global {
        None
    } else {
        Some(IsoModMaConfig::parse(br)?)
    };
    let ma = if hdr.use_global {
        global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
    } else {
        local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
    };
    for ci in 0..hdr.num_ch {
        let mut ch = hdr.channels.get(ci).copied().unwrap_or_default();
        let len = ch
            .width
            .checked_mul(ch.height)
            .ok_or(DiamError::InvalidHeader)?;
        ch.offset = arena.alloc(len)?;
        if let Some(dst) = hdr.channels.get_mut(ci) {
            *dst = ch;
        }
    }
    ma.decoder.begin(br)?;
    for ci in 0..hdr.num_ch {
        let ch_slice = hdr
            .channels
            .get(..hdr.num_ch)
            .ok_or(DiamError::InvalidHeader)?;
        decode_iso_mod_channel(br, ma, arena, ch_slice, ci, 0, hdr.wp_params)?;
    }
    ma.decoder.finalize()?;
    let tr_slice = hdr
        .transforms
        .get(..hdr.nb_transforms)
        .ok_or(DiamError::InvalidHeader)?;
    apply_iso_mod_inverse_transforms(
        arena,
        &mut hdr.channels,
        &mut hdr.num_ch,
        tr_slice,
        bit_depth,
    )?;
    Ok((hdr.channels, hdr.num_ch))
}

/// Decodes a Modular tile substream (`LfGroup` or `PassGroup`) using an optional shared global MA
/// config, returning the decoded tile channel table in `tile_arena`.
#[cfg(feature = "alloc")]
pub(super) fn decode_iso_jxl_modular_substream(
    br: &mut LsbBitReader<'_>,
    global_ma: Option<&mut IsoModMaConfig>,
    tile_dims: &[(usize, usize)],
    bit_depth: u32,
    stream_id: i32,
    tile_arena: &mut IsoModArena,
) -> Result<([IsoModChannelInfo; ISO_MAX_MOD_CHANNELS], usize), DiamError> {
    if tile_dims.is_empty() {
        return Ok(([IsoModChannelInfo::default(); ISO_MAX_MOD_CHANNELS], 0));
    }
    let mut hdr = parse_iso_mod_header(br, tile_dims)?;
    let mut local_ma = if hdr.use_global {
        None
    } else {
        Some(IsoModMaConfig::parse(br)?)
    };
    let ma = if hdr.use_global {
        global_ma.ok_or(DiamError::InvalidHeader)?
    } else {
        local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
    };
    for ci in 0..hdr.num_ch {
        let mut ch = hdr.channels.get(ci).copied().unwrap_or_default();
        let len = ch
            .width
            .checked_mul(ch.height)
            .ok_or(DiamError::InvalidHeader)?;
        ch.offset = tile_arena.alloc(len)?;
        if let Some(dst) = hdr.channels.get_mut(ci) {
            *dst = ch;
        }
    }
    ma.decoder.begin(br)?;
    for ci in 0..hdr.num_ch {
        let ch_slice = hdr
            .channels
            .get(..hdr.num_ch)
            .ok_or(DiamError::InvalidHeader)?;
        decode_iso_mod_channel(br, ma, tile_arena, ch_slice, ci, stream_id, hdr.wp_params)?;
    }
    ma.decoder.finalize()?;
    let tr_slice = hdr
        .transforms
        .get(..hdr.nb_transforms)
        .ok_or(DiamError::InvalidHeader)?;
    apply_iso_mod_inverse_transforms(
        tile_arena,
        &mut hdr.channels,
        &mut hdr.num_ch,
        tr_slice,
        bit_depth,
    )?;
    Ok((hdr.channels, hdr.num_ch))
}

pub(super) fn mod_sample_to_u8(val: i32, bits_per_sample: u32) -> u8 {
    let max_in = (1i32 << bits_per_sample.min(24)).saturating_sub(1).max(1);
    if bits_per_sample == 8 {
        val.clamp(0, 255) as u8
    } else {
        ((i64::from(val.clamp(0, max_in)) * 255 + i64::from(max_in / 2)) / i64::from(max_in))
            .clamp(0, 255) as u8
    }
}

pub(super) fn mod_sample_to_u16(val: i32, bits_per_sample: u32) -> u16 {
    let max_in = (1i32 << bits_per_sample.min(24)).saturating_sub(1).max(1);
    if bits_per_sample == 16 {
        val.clamp(0, 65_535) as u16
    } else {
        ((i64::from(val.clamp(0, max_in)) * 65_535 + i64::from(max_in / 2)) / i64::from(max_in))
            .clamp(0, 65_535) as u16
    }
}

/// Decodes a `PassGroup` tile directly to packed `RGBA8` when the group header specifies
/// a single zero-delta `Palette` transform with `<= 256` entries and no extra channels.
#[cfg(feature = "alloc")]
fn try_decode_palette_tile_rgba8(
    pg_slice: &[u8],
    global_ma: Option<&IsoModMaConfig>,
    tile_dims: &[(usize, usize)],
    color_chs: usize,
    stream_id: i32,
) -> Result<Option<Vec<u8>>, DiamError> {
    let mut pg_br = LsbBitReader::new(pg_slice);
    let mut pg_hdr = parse_iso_mod_header(&mut pg_br, tile_dims)?;
    if pg_hdr.nb_transforms != 1 || pg_hdr.nb_meta != 1 || pg_hdr.num_ch != 2 {
        return Ok(None);
    }
    let nb_colours = match pg_hdr.transforms.first() {
        Some(&IsoModTransform::Palette {
            begin_c: 0,
            num_c,
            nb_colours,
            nb_deltas: 0,
            ..
        }) if num_c == color_chs && nb_colours > 0 && nb_colours <= 256 => nb_colours,
        _ => return Ok(None),
    };
    let (Some(&(tw, th)),) = (tile_dims.first(),) else {
        return Ok(None);
    };
    let n_px = tw.checked_mul(th).ok_or(DiamError::InvalidHeader)?;
    let mut local_ma = if pg_hdr.use_global {
        global_ma.cloned()
    } else {
        Some(IsoModMaConfig::parse(&mut pg_br)?)
    };
    let ma = local_ma.as_mut().ok_or(DiamError::InvalidHeader)?;
    let mut tile_arena = IsoModArena::new();
    for ci in 0..pg_hdr.num_ch {
        let mut ch = pg_hdr.channels.get(ci).copied().unwrap_or_default();
        let len = ch
            .width
            .checked_mul(ch.height)
            .ok_or(DiamError::InvalidHeader)?;
        ch.offset = tile_arena.alloc(len)?;
        if let Some(dst) = pg_hdr.channels.get_mut(ci) {
            *dst = ch;
        }
    }
    ma.decoder.begin(&mut pg_br)?;
    let pal_ch = pg_hdr.channels.first().copied().unwrap_or_default();
    let idx_ch = pg_hdr.channels.get(1).copied().unwrap_or_default();
    {
        let ch_slice = pg_hdr
            .channels
            .get(..pg_hdr.num_ch)
            .ok_or(DiamError::InvalidHeader)?;
        decode_iso_mod_channel(
            &mut pg_br,
            ma,
            &mut tile_arena,
            ch_slice,
            0,
            stream_id,
            pg_hdr.wp_params,
        )?;
    }
    let mut lut = [0u32; 256];
    let pal_w = pal_ch.width;
    for (p, slot) in lut.iter_mut().enumerate().take(nb_colours) {
        let r_raw = tile_arena.data.get(pal_ch.offset + p).copied().unwrap_or(0);
        let g_raw = if color_chs == 1 {
            r_raw
        } else {
            tile_arena
                .data
                .get(pal_ch.offset + pal_w + p)
                .copied()
                .unwrap_or(0)
        };
        let b_raw = if color_chs == 1 {
            r_raw
        } else {
            tile_arena
                .data
                .get(pal_ch.offset + pal_w * 2 + p)
                .copied()
                .unwrap_or(0)
        };
        *slot = u32::from_le_bytes([
            mod_sample_to_u8(r_raw, 8),
            mod_sample_to_u8(g_raw, 8),
            mod_sample_to_u8(b_raw, 8),
            255,
        ]);
    }

    {
        let ch_slice = pg_hdr
            .channels
            .get(..pg_hdr.num_ch)
            .ok_or(DiamError::InvalidHeader)?;
        decode_iso_mod_channel(
            &mut pg_br,
            ma,
            &mut tile_arena,
            ch_slice,
            1,
            stream_id,
            pg_hdr.wp_params,
        )?;
    }
    ma.decoder.finalize()?;

    let idx_slice = tile_arena
        .data
        .get(idx_ch.offset..idx_ch.offset + n_px)
        .ok_or(DiamError::InvalidHeader)?;
    let mut tile_rgba = alloc::vec![0u8; n_px.checked_mul(4).ok_or(DiamError::InvalidHeader)?];
    let (idx_chunks, idx_rem) = idx_slice.as_chunks::<4>();
    let (out_chunks, out_rem) = tile_rgba.as_chunks_mut::<16>();
    for (&[i0, i1, i2, i3], oc) in idx_chunks.iter().zip(out_chunks.iter_mut()) {
        let p0 = lut
            .get(usize::try_from(i0).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        let p1 = lut
            .get(usize::try_from(i1).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        let p2 = lut
            .get(usize::try_from(i2).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        let p3 = lut
            .get(usize::try_from(i3).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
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
        ] = oc;
        [*o0, *o1, *o2, *o3] = p0;
        [*o4, *o5, *o6, *o7] = p1;
        [*o8, *o9, *o10, *o11] = p2;
        [*o12, *o13, *o14, *o15] = p3;
    }
    let (out_rem_chunks, _) = out_rem.as_chunks_mut::<4>();
    for (&i_rem, oc) in idx_rem.iter().zip(out_rem_chunks.iter_mut()) {
        *oc = lut
            .get(usize::try_from(i_rem).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
    }
    Ok(Some(tile_rgba))
}

#[allow(clippy::too_many_arguments, clippy::large_unopt_stack_frames)]
pub(super) fn decode_iso_jxl_modular_frame<R: crate::jxl::JxlParallelRunner + ?Sized>(
    br: &mut LsbBitReader<'_>,
    toc: &IsoJxlToc,
    #[cfg_attr(not(feature = "alloc"), allow(unused_variables))] fh_slice: &[u8],
    width: u32,
    height: u32,
    meta: &IsoJxlImageMetadata,
    #[cfg_attr(not(feature = "alloc"), allow(unused_variables))] fh: &IsoJxlFrameHeader,
    group_dim: u32,
    dst: &mut super::JxlPixelDst<'_>,
    #[cfg_attr(not(feature = "alloc"), allow(unused_variables))] runner: &R,
    #[cfg(feature = "alloc")] ref_frames: &[Option<super::vardct::IsoJxlReferenceFrame>; 4],
) -> Result<(u32, u32), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let group_size = usize::try_from(group_dim).map_err(|_| DiamError::UnsupportedFormat)?;

    if wi == 0 || hi == 0 || group_size == 0 {
        return Err(DiamError::UnsupportedFormat);
    }

    #[cfg(not(feature = "alloc"))]
    if !toc.is_single || wi > ISO_MAX_DIM || hi > ISO_MAX_DIM {
        return Err(DiamError::UnsupportedFormat);
    }

    let color_chs = if meta.is_grey && !meta.xyb_encoded {
        1usize
    } else {
        3usize
    };
    let mut dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
    for d in dims.iter_mut().take(color_chs) {
        *d = (wi, hi);
    }
    for i in 0..meta.num_extra {
        let shift = meta.ec_dim_shift.get(i).copied().unwrap_or(0);
        let ew = (wi + (1usize << shift) - 1) >> shift;
        let eh = (hi + (1usize << shift) - 1) >> shift;
        if let Some(d) = dims.get_mut(color_chs + i) {
            *d = (ew, eh);
        }
    }
    let total_chs = color_chs + meta.num_extra;
    let mut arena = IsoModArena::new();

    let (channels, num_ch) = if toc.is_single {
        if wi.div_ceil(group_size) != 1 || hi.div_ceil(group_size) != 1 {
            return Err(DiamError::UnsupportedFormat);
        }
        let _lf_dequant_def = br.read_bits(1)? == 1;
        if !_lf_dequant_def {
            for _ in 0..3 {
                let _ = br.read_bits(16)?;
            }
        }
        decode_iso_jxl_global_modular(
            br,
            dims.get(..total_chs).ok_or(DiamError::InvalidHeader)?,
            meta.bits_per_sample,
            &mut arena,
        )?
    } else {
        #[cfg(not(feature = "alloc"))]
        {
            return Err(DiamError::UnsupportedFormat);
        }
        #[cfg(feature = "alloc")]
        {
            let mut lf_br = LsbBitReader::new(toc.lf_global(fh_slice)?);
            let _lf_dequant_def = lf_br.read_bits(1)? == 1;
            if !_lf_dequant_def {
                for _ in 0..3 {
                    let _ = lf_br.read_bits(16)?;
                }
            }
            let global_ma_present = lf_br.read_bits(1)? == 1;
            let mut global_ma = if global_ma_present {
                Some(IsoModMaConfig::parse(&mut lf_br)?)
            } else {
                None
            };
            let patches_dict = if fh.has_patches() {
                Some(super::vardct::parse_iso_jxl_patches_dictionary(&mut lf_br)?)
            } else {
                None
            };
            let splines_bundle = if fh.has_splines() {
                Some(super::vardct::parse_iso_jxl_splines_bundle(&mut lf_br)?)
            } else {
                None
            };
            let noise_params = if fh.has_noise() {
                Some(super::vardct::parse_iso_jxl_noise_params(&mut lf_br)?)
            } else {
                None
            };
            let initial_dims = dims.get(..total_chs).ok_or(DiamError::InvalidHeader)?;
            let mut hdr = parse_iso_mod_header(&mut lf_br, initial_dims)?;

            let mut has_global_ch = false;
            let mut all_unshifted = true;
            for ci in 0..hdr.num_ch {
                let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                if ci < hdr.nb_meta || (ch.width <= group_size && ch.height <= group_size) {
                    has_global_ch = true;
                }
                if ch.hshift != 0 || ch.vshift != 0 {
                    all_unshifted = false;
                }
            }
            let all_rct = hdr
                .transforms
                .get(..hdr.nb_transforms)
                .is_some_and(|ts| ts.iter().all(|t| matches!(t, IsoModTransform::Rct { .. })));

            // Fused parallel path: decode each PassGroup tile, apply inverse RCT or palette LUT,
            // and pack RGBA8 inside each worker without allocating full-frame i32 planes.
            if let super::JxlPixelDst::Rgba8(dst_rgba) = dst
                && toc.num_groups > 1
                && toc.num_passes == 1
                && hdr.nb_meta == 0
                && hdr.num_ch >= color_chs
                && !has_global_ch
                && all_unshifted
                && all_rct
                && patches_dict.is_none()
                && splines_bundle.is_none()
                && noise_params.is_none()
            {
                type GroupRgbaResult = Result<(usize, usize, usize, usize, Vec<u8>), DiamError>;
                let num_groups_x = wi.div_ceil(group_size);
                let num_ch = hdr.num_ch;
                let tr_len = hdr.nb_transforms;
                let transforms_copy = hdr.transforms;
                let alpha_ch_idx = meta.alpha_index.map(|ai| color_chs + ai);
                let alpha_bps = meta
                    .alpha_index
                    .and_then(|ai| meta.ec_bits_per_sample.get(ai).copied())
                    .unwrap_or(meta.bits_per_sample);
                let alpha_eb = meta
                    .alpha_index
                    .and_then(|ai| meta.ec_exp_bits.get(ai).copied())
                    .unwrap_or(0);
                let fast_srgb8 = meta.bits_per_sample == 8
                    && meta.exp_bits == 0
                    && meta.colour_encoding.is_default_srgb();
                let color_mat = meta.colour_encoding.to_linear_srgb_matrix();
                let global_ma_ref = global_ma.as_ref();
                let results: Vec<GroupRgbaResult> =
                    runner.run_map(toc.num_groups, &|group: usize| {
                        let gx = group % num_groups_x;
                        let gy = group / num_groups_x;
                        let x0 = gx.saturating_mul(group_size);
                        let y0 = gy.saturating_mul(group_size);
                        let tw = wi.saturating_sub(x0).min(group_size);
                        let th = hi.saturating_sub(y0).min(group_size);
                        if tw == 0 || th == 0 {
                            return Ok((x0, y0, 0, 0, Vec::new()));
                        }
                        let mut pg_dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
                        for d in pg_dims.iter_mut().take(num_ch) {
                            *d = (tw, th);
                        }
                        let pg_slice = toc.pass_group(fh_slice, 0, group)?;
                        let stream_id = i32::try_from(1 + toc.num_lf_groups + group)
                            .map_err(|_| DiamError::InvalidHeader)?;
                        let pg_dims_slice =
                            pg_dims.get(..num_ch).ok_or(DiamError::InvalidHeader)?;
                        if fast_srgb8
                            && tr_len == 0
                            && meta.num_extra == 0
                            && let Some(tile_rgba) = try_decode_palette_tile_rgba8(
                                pg_slice,
                                global_ma_ref,
                                pg_dims_slice,
                                color_chs,
                                stream_id,
                            )?
                        {
                            return Ok((x0, y0, tw, th, tile_rgba));
                        }
                        let mut ma_clone = global_ma_ref.cloned();
                        let mut pg_br = LsbBitReader::new(pg_slice);
                        let mut tile_arena = IsoModArena::new();
                        let (mut tile_chs, mut tile_n) = decode_iso_jxl_modular_substream(
                            &mut pg_br,
                            ma_clone.as_mut(),
                            pg_dims_slice,
                            meta.bits_per_sample,
                            stream_id,
                            &mut tile_arena,
                        )?;
                        if tile_n < num_ch {
                            return Err(DiamError::InvalidHeader);
                        }
                        let tr_slice = transforms_copy
                            .get(..tr_len)
                            .ok_or(DiamError::InvalidHeader)?;
                        apply_iso_mod_inverse_transforms(
                            &mut tile_arena,
                            &mut tile_chs,
                            &mut tile_n,
                            tr_slice,
                            meta.bits_per_sample,
                        )?;
                        let c0 = tile_chs.first().copied().unwrap_or_default();
                        let c1 = tile_chs.get(1).copied().unwrap_or(c0);
                        let c2 = tile_chs.get(2).copied().unwrap_or(c0);
                        let ac = alpha_ch_idx.and_then(|idx| tile_chs.get(idx).copied());
                        let n_px = tw.checked_mul(th).ok_or(DiamError::InvalidHeader)?;
                        let mut tile_rgba =
                            alloc::vec![0u8; n_px.checked_mul(4).ok_or(DiamError::InvalidHeader)?];
                        for idx in 0..n_px {
                            let raw0 = tile_arena.data.get(c0.offset + idx).copied().unwrap_or(0);
                            let raw1 = if color_chs == 1 {
                                raw0
                            } else {
                                tile_arena.data.get(c1.offset + idx).copied().unwrap_or(0)
                            };
                            let raw2 = if color_chs == 1 {
                                raw0
                            } else {
                                tile_arena.data.get(c2.offset + idx).copied().unwrap_or(0)
                            };
                            let (r, g, b) = if fast_srgb8 {
                                (
                                    mod_sample_to_u8(raw0, 8),
                                    mod_sample_to_u8(raw1, 8),
                                    mod_sample_to_u8(raw2, 8),
                                )
                            } else {
                                let rgb_f = [
                                    crate::jxl::icc::normalize_sample_to_f32(
                                        raw0,
                                        meta.bits_per_sample,
                                        meta.exp_bits,
                                    ),
                                    crate::jxl::icc::normalize_sample_to_f32(
                                        raw1,
                                        meta.bits_per_sample,
                                        meta.exp_bits,
                                    ),
                                    crate::jxl::icc::normalize_sample_to_f32(
                                        raw2,
                                        meta.bits_per_sample,
                                        meta.exp_bits,
                                    ),
                                ];
                                let lin = meta.colour_encoding.to_linear_srgb(rgb_f, &color_mat);
                                (
                                    crate::jxl::icc::linear_srgb_to_u8(lin[0]),
                                    crate::jxl::icc::linear_srgb_to_u8(lin[1]),
                                    crate::jxl::icc::linear_srgb_to_u8(lin[2]),
                                )
                            };
                            let a = if let Some(ac) = ac {
                                let raw_a =
                                    tile_arena.data.get(ac.offset + idx).copied().unwrap_or(0);
                                if alpha_eb == 0 && alpha_bps == 8 {
                                    mod_sample_to_u8(raw_a, 8)
                                } else {
                                    crate::jxl::icc::normalize_alpha_to_u8(
                                        raw_a, alpha_bps, alpha_eb,
                                    )
                                }
                            } else {
                                255
                            };
                            let off = idx * 4;
                            if let Some(out) = tile_rgba.get_mut(off..off + 4)
                                && let [o0, o1, o2, o3] = out
                            {
                                *o0 = r;
                                *o1 = g;
                                *o2 = b;
                                *o3 = a;
                            }
                        }
                        Ok((x0, y0, tw, th, tile_rgba))
                    });
                for res in results {
                    let (x0, y0, tw, th, tile_rgba) = res?;
                    let row_bytes = tw.checked_mul(4).ok_or(DiamError::InvalidHeader)?;
                    for ty in 0..th {
                        let s_off = ty * row_bytes;
                        let d_off = ((y0 + ty) * wi + x0) * 4;
                        if let (Some(src), Some(dst)) = (
                            tile_rgba.get(s_off..s_off + row_bytes),
                            dst_rgba.get_mut(d_off..d_off + row_bytes),
                        ) {
                            dst.copy_from_slice(src);
                        }
                    }
                }
                return Ok((width, height));
            }

            for ci in 0..hdr.num_ch {
                let mut ch = hdr.channels.get(ci).copied().unwrap_or_default();
                let len = ch
                    .width
                    .checked_mul(ch.height)
                    .ok_or(DiamError::InvalidHeader)?;
                ch.offset = arena.alloc(len)?;
                if let Some(dst) = hdr.channels.get_mut(ci) {
                    *dst = ch;
                }
            }

            // Decode GlobalModular channels (meta-channels or channels fitting in one group).
            if has_global_ch {
                let mut local_ma = if hdr.use_global {
                    None
                } else {
                    Some(IsoModMaConfig::parse(&mut lf_br)?)
                };
                let ma = if hdr.use_global {
                    global_ma.as_mut().ok_or(DiamError::InvalidHeader)?
                } else {
                    local_ma.as_mut().ok_or(DiamError::InvalidHeader)?
                };
                ma.decoder.begin(&mut lf_br)?;
                for ci in 0..hdr.num_ch {
                    let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                    if ci < hdr.nb_meta || (ch.width <= group_size && ch.height <= group_size) {
                        let ch_slice = hdr
                            .channels
                            .get(..hdr.num_ch)
                            .ok_or(DiamError::InvalidHeader)?;
                        decode_iso_mod_channel(
                            &mut lf_br,
                            ma,
                            &mut arena,
                            ch_slice,
                            ci,
                            0,
                            hdr.wp_params,
                        )?;
                    }
                }
                ma.decoder.finalize()?;
            }

            // Decode LfGroup channels (hshift >= 3 && vshift >= 3).
            let lf_dim = group_size.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
            let num_lf_x = wi.div_ceil(lf_dim);
            let mut lf_indices = [0usize; ISO_MAX_MOD_CHANNELS];
            let mut lf_dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
            for lf_idx in 0..toc.num_lf_groups {
                let lgx = lf_idx % num_lf_x;
                let lgy = lf_idx / num_lf_x;
                let mut lf_count = 0usize;
                for ci in hdr.nb_meta..hdr.num_ch {
                    let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                    if !(ch.width <= group_size && ch.height <= group_size)
                        && ch.hshift >= 3
                        && ch.vshift >= 3
                    {
                        let tile_w = lf_dim >> (ch.hshift as usize);
                        let tile_h = lf_dim >> (ch.vshift as usize);
                        let x0 = lgx.saturating_mul(tile_w);
                        let y0 = lgy.saturating_mul(tile_h);
                        let tw = ch.width.saturating_sub(x0).min(tile_w);
                        let th = ch.height.saturating_sub(y0).min(tile_h);
                        if tw > 0 && th > 0 {
                            if let Some(idx_slot) = lf_indices.get_mut(lf_count) {
                                *idx_slot = ci;
                            }
                            if let Some(dim_slot) = lf_dims.get_mut(lf_count) {
                                *dim_slot = (tw, th);
                            }
                            lf_count += 1;
                        }
                    }
                }
                if lf_count > 0 {
                    let mut lg_br = LsbBitReader::new(toc.lf_group(fh_slice, lf_idx)?);
                    let mut tile_arena = IsoModArena::new();
                    let (tile_chs, tile_n) = decode_iso_jxl_modular_substream(
                        &mut lg_br,
                        global_ma.as_mut(),
                        lf_dims.get(..lf_count).ok_or(DiamError::InvalidHeader)?,
                        meta.bits_per_sample,
                        i32::try_from(1 + lf_idx).map_err(|_| DiamError::InvalidHeader)?,
                        &mut tile_arena,
                    )?;
                    if tile_n < lf_count {
                        return Err(DiamError::InvalidHeader);
                    }
                    for k in 0..lf_count {
                        let ci = lf_indices.get(k).copied().unwrap_or(0);
                        let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                        let tile_ch = tile_chs.get(k).copied().unwrap_or_default();
                        let tile_w = lf_dim >> (ch.hshift as usize);
                        let tile_h = lf_dim >> (ch.vshift as usize);
                        let x0 = lgx.saturating_mul(tile_w);
                        let y0 = lgy.saturating_mul(tile_h);
                        for ty in 0..tile_ch.height {
                            for tx in 0..tile_ch.width {
                                let val = tile_arena
                                    .data
                                    .get(tile_ch.offset + ty * tile_ch.width + tx)
                                    .copied()
                                    .unwrap_or(0);
                                let dst_idx = ch.offset + (y0 + ty) * ch.width + (x0 + tx);
                                if let Some(slot) = arena.data.get_mut(dst_idx) {
                                    *slot = val;
                                }
                            }
                        }
                    }
                }
            }

            // Decode PassGroup channels (hshift < 3 || vshift < 3).
            let num_groups_x = wi.div_ceil(group_size);
            let mut pg_indices = [0usize; ISO_MAX_MOD_CHANNELS];
            let mut pg_dims = [(0usize, 0usize); ISO_MAX_MOD_CHANNELS];
            for pass in 0..toc.num_passes {
                for group in 0..toc.num_groups {
                    let gx = group % num_groups_x;
                    let gy = group / num_groups_x;
                    let mut pg_count = 0usize;
                    for ci in hdr.nb_meta..hdr.num_ch {
                        let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                        if !(ch.width <= group_size && ch.height <= group_size)
                            && (ch.hshift < 3 || ch.vshift < 3)
                        {
                            let hs = ch.hshift.max(0) as usize;
                            let vs = ch.vshift.max(0) as usize;
                            let tile_w = group_size >> hs;
                            let tile_h = group_size >> vs;
                            let x0 = gx.saturating_mul(tile_w);
                            let y0 = gy.saturating_mul(tile_h);
                            let tw = ch.width.saturating_sub(x0).min(tile_w);
                            let th = ch.height.saturating_sub(y0).min(tile_h);
                            if tw > 0 && th > 0 {
                                if let Some(idx_slot) = pg_indices.get_mut(pg_count) {
                                    *idx_slot = ci;
                                }
                                if let Some(dim_slot) = pg_dims.get_mut(pg_count) {
                                    *dim_slot = (tw, th);
                                }
                                pg_count += 1;
                            }
                        }
                    }
                    if pg_count > 0 {
                        let mut pg_br = LsbBitReader::new(toc.pass_group(fh_slice, pass, group)?);
                        let mut tile_arena = IsoModArena::new();
                        let stream_id =
                            i32::try_from(1 + toc.num_lf_groups + pass * toc.num_groups + group)
                                .map_err(|_| DiamError::InvalidHeader)?;
                        let (tile_chs, tile_n) = decode_iso_jxl_modular_substream(
                            &mut pg_br,
                            global_ma.as_mut(),
                            pg_dims.get(..pg_count).ok_or(DiamError::InvalidHeader)?,
                            meta.bits_per_sample,
                            stream_id,
                            &mut tile_arena,
                        )?;
                        if tile_n < pg_count {
                            return Err(DiamError::InvalidHeader);
                        }
                        for k in 0..pg_count {
                            let ci = pg_indices.get(k).copied().unwrap_or(0);
                            let ch = hdr.channels.get(ci).copied().unwrap_or_default();
                            let tile_ch = tile_chs.get(k).copied().unwrap_or_default();
                            let hs = ch.hshift.max(0) as usize;
                            let vs = ch.vshift.max(0) as usize;
                            let tile_w = group_size >> hs;
                            let tile_h = group_size >> vs;
                            let x0 = gx.saturating_mul(tile_w);
                            let y0 = gy.saturating_mul(tile_h);
                            for ty in 0..tile_ch.height {
                                for tx in 0..tile_ch.width {
                                    let val = tile_arena
                                        .data
                                        .get(tile_ch.offset + ty * tile_ch.width + tx)
                                        .copied()
                                        .unwrap_or(0);
                                    let dst_idx = ch.offset + (y0 + ty) * ch.width + (x0 + tx);
                                    if let Some(slot) = arena.data.get_mut(dst_idx) {
                                        *slot = val;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let tr_slice = hdr
                .transforms
                .get(..hdr.nb_transforms)
                .ok_or(DiamError::InvalidHeader)?;
            apply_iso_mod_inverse_transforms(
                &mut arena,
                &mut hdr.channels,
                &mut hdr.num_ch,
                tr_slice,
                meta.bits_per_sample,
            )?;
            if patches_dict.is_some() || splines_bundle.is_some() || noise_params.is_some() {
                let npix = wi.checked_mul(hi).ok_or(DiamError::InvalidHeader)?;
                let max_val =
                    ((1u64 << meta.bits_per_sample.clamp(1, 31)).saturating_sub(1)) as f32;
                let inv_max = if max_val > 0.0 { 1.0 / max_val } else { 1.0 };
                let c0 = hdr.channels.first().copied().unwrap_or_default();
                let c1 = hdr.channels.get(1).copied().unwrap_or(c0);
                let c2 = hdr.channels.get(2).copied().unwrap_or(c0);
                let mut xyb_f = [
                    alloc::vec![0.0_f32; npix],
                    alloc::vec![0.0_f32; npix],
                    alloc::vec![0.0_f32; npix],
                ];
                for i in 0..npix {
                    let v0 = arena.data.get(c0.offset + i).copied().unwrap_or(0) as f32 * inv_max;
                    let v1 = if color_chs == 1 {
                        v0
                    } else {
                        arena.data.get(c1.offset + i).copied().unwrap_or(0) as f32 * inv_max
                    };
                    let v2 = if color_chs == 1 {
                        v0
                    } else {
                        arena.data.get(c2.offset + i).copied().unwrap_or(0) as f32 * inv_max
                    };
                    if let Some(p) = xyb_f[0].get_mut(i) {
                        *p = v0;
                    }
                    if let Some(p) = xyb_f[1].get_mut(i) {
                        *p = v1;
                    }
                    if let Some(p) = xyb_f[2].get_mut(i) {
                        *p = v2;
                    }
                }
                if let Some(dict) = patches_dict {
                    super::vardct::jxl_apply_patches_xyb(
                        &mut xyb_f, wi, wi, hi, &dict, ref_frames,
                    )?;
                }
                if let Some(bundle) = splines_bundle {
                    super::vardct::jxl_render_splines_xyb(&mut xyb_f, wi, wi, hi, &bundle);
                }
                if let Some(noise) = noise_params {
                    let [ch_x, ch_y, ch_b] = &mut xyb_f;
                    let mut planes: [&mut [f32]; 3] = [
                        ch_x.as_mut_slice(),
                        ch_y.as_mut_slice(),
                        ch_b.as_mut_slice(),
                    ];
                    super::vardct::jxl_apply_noise_xyb(
                        &mut planes,
                        wi,
                        wi,
                        hi,
                        &noise,
                        0,
                        0.0,
                        1.0,
                        0.5,
                        0.5,
                    );
                }
                for i in 0..npix {
                    if let (Some(&v0), Some(dst0)) =
                        (xyb_f[0].get(i), arena.data.get_mut(c0.offset + i))
                    {
                        *dst0 = (v0 * max_val + if v0 >= 0.0 { 0.5 } else { -0.5 }) as i32;
                    }
                    if color_chs > 1 {
                        if let (Some(&v1), Some(dst1)) =
                            (xyb_f[1].get(i), arena.data.get_mut(c1.offset + i))
                        {
                            *dst1 = (v1 * max_val + if v1 >= 0.0 { 0.5 } else { -0.5 }) as i32;
                        }
                        if let (Some(&v2), Some(dst2)) =
                            (xyb_f[2].get(i), arena.data.get_mut(c2.offset + i))
                        {
                            *dst2 = (v2 * max_val + if v2 >= 0.0 { 0.5 } else { -0.5 }) as i32;
                        }
                    }
                }
            }
            (hdr.channels, hdr.num_ch)
        }
    };
    if num_ch < color_chs {
        return Err(DiamError::InvalidHeader);
    }
    let alpha_ch = meta
        .alpha_index
        .and_then(|ai| channels.get(color_chs + ai).copied());
    let alpha_bps = meta
        .alpha_index
        .and_then(|ai| meta.ec_bits_per_sample.get(ai).copied())
        .unwrap_or(meta.bits_per_sample);
    let alpha_eb = meta
        .alpha_index
        .and_then(|ai| meta.ec_exp_bits.get(ai).copied())
        .unwrap_or(0);
    let c0 = channels.first().copied().unwrap_or_default();
    let c1 = channels.get(1).copied().unwrap_or(c0);
    let c2 = channels.get(2).copied().unwrap_or(c0);
    let fast_srgb8 =
        meta.bits_per_sample == 8 && meta.exp_bits == 0 && meta.colour_encoding.is_default_srgb();
    let color_mat = meta.colour_encoding.to_linear_srgb_matrix();
    for y in 0..hi {
        for x in 0..wi {
            let idx = y * wi + x;
            let raw0 = arena.data.get(c0.offset + idx).copied().unwrap_or(0);
            let raw1 = if color_chs == 1 {
                raw0
            } else {
                arena.data.get(c1.offset + idx).copied().unwrap_or(0)
            };
            let raw2 = if color_chs == 1 {
                raw0
            } else {
                arena.data.get(c2.offset + idx).copied().unwrap_or(0)
            };
            let raw_a_opt = alpha_ch.map(|ac| {
                let ax = x.min(ac.width.saturating_sub(1));
                let ay = y.min(ac.height.saturating_sub(1));
                arena
                    .data
                    .get(ac.offset + ay * ac.width + ax)
                    .copied()
                    .unwrap_or(0)
            });
            let off = idx * 4;
            match dst {
                super::JxlPixelDst::Rgba8(dst_rgba) => {
                    let (r, g, b) = if fast_srgb8 {
                        (
                            mod_sample_to_u8(raw0, 8),
                            mod_sample_to_u8(raw1, 8),
                            mod_sample_to_u8(raw2, 8),
                        )
                    } else {
                        let rgb_f = [
                            crate::jxl::icc::normalize_sample_to_f32(
                                raw0,
                                meta.bits_per_sample,
                                meta.exp_bits,
                            ),
                            crate::jxl::icc::normalize_sample_to_f32(
                                raw1,
                                meta.bits_per_sample,
                                meta.exp_bits,
                            ),
                            crate::jxl::icc::normalize_sample_to_f32(
                                raw2,
                                meta.bits_per_sample,
                                meta.exp_bits,
                            ),
                        ];
                        let lin = meta.colour_encoding.to_linear_srgb(rgb_f, &color_mat);
                        (
                            crate::jxl::icc::linear_srgb_to_u8(lin[0]),
                            crate::jxl::icc::linear_srgb_to_u8(lin[1]),
                            crate::jxl::icc::linear_srgb_to_u8(lin[2]),
                        )
                    };
                    let a = if let Some(raw_a) = raw_a_opt {
                        if alpha_eb == 0 && alpha_bps == 8 {
                            mod_sample_to_u8(raw_a, 8)
                        } else {
                            crate::jxl::icc::normalize_alpha_to_u8(raw_a, alpha_bps, alpha_eb)
                        }
                    } else {
                        255
                    };
                    if let Some(out) = dst_rgba.get_mut(off..off + 4)
                        && let [o0, o1, o2, o3] = out
                    {
                        *o0 = r;
                        *o1 = g;
                        *o2 = b;
                        *o3 = a;
                    }
                }
                super::JxlPixelDst::Rgba16(dst_rgba16) => {
                    let (r, g, b) = if meta.exp_bits == 0 {
                        (
                            mod_sample_to_u16(raw0, meta.bits_per_sample),
                            mod_sample_to_u16(raw1, meta.bits_per_sample),
                            mod_sample_to_u16(raw2, meta.bits_per_sample),
                        )
                    } else {
                        let f0 = crate::jxl::icc::normalize_sample_to_f32(
                            raw0,
                            meta.bits_per_sample,
                            meta.exp_bits,
                        );
                        let f1 = crate::jxl::icc::normalize_sample_to_f32(
                            raw1,
                            meta.bits_per_sample,
                            meta.exp_bits,
                        );
                        let f2 = crate::jxl::icc::normalize_sample_to_f32(
                            raw2,
                            meta.bits_per_sample,
                            meta.exp_bits,
                        );
                        (
                            (f0.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16,
                            (f1.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16,
                            (f2.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16,
                        )
                    };
                    let a = if let Some(raw_a) = raw_a_opt {
                        if alpha_eb == 0 {
                            mod_sample_to_u16(raw_a, alpha_bps)
                        } else {
                            let fa = crate::jxl::icc::normalize_sample_to_f32(
                                raw_a, alpha_bps, alpha_eb,
                            );
                            (fa.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16
                        }
                    } else {
                        65_535
                    };
                    if let Some(out) = dst_rgba16.get_mut(off..off + 4)
                        && let [o0, o1, o2, o3] = out
                    {
                        *o0 = r;
                        *o1 = g;
                        *o2 = b;
                        *o3 = a;
                    }
                }
                super::JxlPixelDst::RgbaF32(dst_f32) => {
                    let r = crate::jxl::icc::normalize_sample_to_f32(
                        raw0,
                        meta.bits_per_sample,
                        meta.exp_bits,
                    );
                    let g = crate::jxl::icc::normalize_sample_to_f32(
                        raw1,
                        meta.bits_per_sample,
                        meta.exp_bits,
                    );
                    let b = crate::jxl::icc::normalize_sample_to_f32(
                        raw2,
                        meta.bits_per_sample,
                        meta.exp_bits,
                    );
                    let a = if let Some(raw_a) = raw_a_opt {
                        crate::jxl::icc::normalize_sample_to_f32(raw_a, alpha_bps, alpha_eb)
                    } else {
                        1.0
                    };
                    if let Some(out) = dst_f32.get_mut(off..off + 4)
                        && let [o0, o1, o2, o3] = out
                    {
                        *o0 = r;
                        *o1 = g;
                        *o2 = b;
                        *o3 = a;
                    }
                }
            }
        }
    }
    Ok((width, height))
}

/// Learned single- or two-leaf Modular MA decision tree over the `|W - NW|` gradient property.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LearnedMaTree {
    /// Gradient magnitude property index used for splitting (`|W - NW|`).
    pub(crate) split_property: u8,
    /// Threshold separating left (`<= threshold`) and right (`> threshold`) leaves.
    pub(crate) split_threshold: i32,
    /// Predictor ID for the low-gradient leaf.
    pub(crate) left_pred: u8,
    /// Predictor ID for the high-gradient leaf.
    pub(crate) right_pred: u8,
    /// `true` when splitting reduced total SAD compared to a single leaf.
    pub(crate) is_split: bool,
    /// Total SAD cost of the learned tree.
    pub(crate) sad_cost: u64,
}

/// Learns a multi-level Modular MA decision tree over a residual tile.
///
/// When `effort >= 5` and `width * height >= 64`, evaluates candidate gradient-magnitude
/// thresholds (`[4, 8, 16, 32]`) on `|W - NW|` and selects the lowest-SAD `(left_pred, right_pred)`
/// leaf pair.
#[cfg(feature = "alloc")]
pub(crate) fn learn_ma_decision_tree(
    plane: &[i32],
    width: usize,
    height: usize,
    effort: u8,
) -> LearnedMaTree {
    let (base_pred, base_cost) = learn_ma_leaf_predictor(plane, width, height);
    let mut best = LearnedMaTree {
        split_property: 1,
        split_threshold: 8,
        left_pred: base_pred,
        right_pred: base_pred,
        is_split: false,
        sad_cost: base_cost,
    };
    if effort < 5 || width.saturating_mul(height) < 64 {
        return best;
    }

    let candidates: [u8; 5] = [0, 1, 2, 4, 5];
    let thresholds: [i32; 4] = [4, 8, 16, 32];
    for &thresh in &thresholds {
        let mut left_costs = [0u64; 5];
        let mut right_costs = [0u64; 5];
        for y in 0..height {
            for x in 0..width {
                let cur = plane.get(y * width + x).copied().unwrap_or(0);
                let w = if x > 0 {
                    plane.get(y * width + x - 1).copied().unwrap_or(0)
                } else {
                    0
                };
                let n = if y > 0 {
                    plane.get((y - 1) * width + x).copied().unwrap_or(0)
                } else {
                    0
                };
                let nw = if x > 0 && y > 0 {
                    plane.get((y - 1) * width + x - 1).copied().unwrap_or(0)
                } else {
                    0
                };
                let is_right = w.abs_diff(nw) > thresh.unsigned_abs();
                let target = if is_right {
                    &mut right_costs
                } else {
                    &mut left_costs
                };
                for (slot, &pred_id) in target.iter_mut().zip(candidates.iter()) {
                    let p = match pred_id {
                        0 => 0,
                        1 => w,
                        2 => n,
                        4 => (w + n) / 2,
                        _ => (w + n - nw).clamp(w.min(n), w.max(n)),
                    };
                    *slot = slot.saturating_add(cur.abs_diff(p) as u64);
                }
            }
        }
        let (l_idx, &l_cost) = left_costs
            .iter()
            .enumerate()
            .min_by_key(|&(_, &c)| c)
            .unwrap_or((4, &u64::MAX));
        let (r_idx, &r_cost) = right_costs
            .iter()
            .enumerate()
            .min_by_key(|&(_, &c)| c)
            .unwrap_or((4, &u64::MAX));
        let total = l_cost.saturating_add(r_cost);
        if total < best.sad_cost {
            best = LearnedMaTree {
                split_property: 1,
                split_threshold: thresh,
                left_pred: candidates.get(l_idx).copied().unwrap_or(5),
                right_pred: candidates.get(r_idx).copied().unwrap_or(5),
                is_split: true,
                sad_cost: total,
            };
        }
    }
    best
}

/// Evaluates candidate Modular predictors (`Zero=0`, `West=1`, `North=2`, `AvgWN=4`, `Gradient=5`)
/// across a single-channel residual tile and returns `(best_predictor_id, sad_cost)`.
#[cfg(feature = "alloc")]
pub(crate) fn learn_ma_leaf_predictor(plane: &[i32], width: usize, height: usize) -> (u8, u64) {
    let candidates: [u8; 5] = [0, 1, 2, 4, 5];
    let mut best_pred = 5u8;
    let mut best_cost = u64::MAX;
    for &pred_id in &candidates {
        let mut sad = 0u64;
        for y in 0..height {
            for x in 0..width {
                let cur = plane.get(y * width + x).copied().unwrap_or(0);
                let w = if x > 0 {
                    plane.get(y * width + x - 1).copied().unwrap_or(0)
                } else {
                    0
                };
                let n = if y > 0 {
                    plane.get((y - 1) * width + x).copied().unwrap_or(0)
                } else {
                    0
                };
                let nw = if x > 0 && y > 0 {
                    plane.get((y - 1) * width + x - 1).copied().unwrap_or(0)
                } else {
                    0
                };
                let p = match pred_id {
                    0 => 0,
                    1 => w,
                    2 => n,
                    4 => (w + n) / 2,
                    _ => (w + n - nw).clamp(w.min(n), w.max(n)),
                };
                sad = sad.saturating_add(cur.abs_diff(p) as u64);
            }
        }
        if sad < best_cost {
            best_cost = sad;
            best_pred = pred_id;
        }
    }
    (best_pred, best_cost)
}