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

//! JPEG XL entropy coding: canonical prefix codes, ANS histograms/alias tables, hybrid-uint, LZ77, and MA context trees.

use super::bitstream::{LsbBitReader, LsbBitWriter};
use diam_img_core::DiamError;

/// 12-bit rANS encoder (`LOG2_RANS_PRECISION = 12`, `M = 4096`).
pub struct RansEncoder {
    pub(super) state: u32,
}

impl RansEncoder {
    /// Initializes a 32-bit rANS encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self { state: 1 << 16 }
    }

    /// Encodes a symbol with cumulative frequency `start` and frequency `freq` (`M = 4096`).
    pub fn put(
        &mut self,
        start: u32,
        freq: u32,
        out: &mut [u8],
        pos: &mut usize,
    ) -> Result<(), DiamError> {
        let x_max = ((1u32 << 16) >> 12) * (1 << 16) * freq;
        while self.state >= x_max {
            let lo = (self.state & 0xFFFF) as u16;
            let bytes = lo.to_le_bytes();
            let dst = out
                .get_mut(*pos..*pos + 2)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            dst.copy_from_slice(&bytes);
            *pos += 2;
            self.state >>= 16;
        }
        self.state = ((self.state / freq) << 12) + (self.state % freq) + start;
        Ok(())
    }

    /// Flushes the final 32-bit rANS state.
    pub fn finish(self, out: &mut [u8], pos: &mut usize) -> Result<(), DiamError> {
        let dst = out
            .get_mut(*pos..*pos + 4)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(&self.state.to_le_bytes());
        *pos += 4;
        Ok(())
    }
}

impl Default for RansEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// 12-bit rANS decoder (`LOG2_RANS_PRECISION = 12`, `M = 4096`).
pub struct RansDecoder<'a> {
    pub(super) data: &'a [u8],
    pub(super) pos: usize,
    pub(super) state: u32,
}

impl<'a> RansDecoder<'a> {
    /// Initializes a 32-bit rANS decoder from the end of `data`.
    pub fn new(data: &'a [u8]) -> Result<Self, DiamError> {
        if data.len() < 4 {
            return Err(DiamError::UnexpectedEof);
        }
        let p = data.len() - 4;
        let s = data.get(p..data.len()).ok_or(DiamError::UnexpectedEof)?;
        let state =
            u32::from_le_bytes(<[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?);
        Ok(Self {
            data,
            pos: p,
            state,
        })
    }

    /// Decodes a 4-bit nibble (`0..16`, uniform `freq = 256`, `start = sym * 256`).
    pub fn get_nibble(&mut self) -> Result<u8, DiamError> {
        let sym = ((self.state & 0xFFF) >> 8) as u8;
        let start = u32::from(sym) << 8;
        self.state = 256 * (self.state >> 12) + (self.state & 0xFFF) - start;
        while self.state < (1 << 16) && self.pos >= 2 {
            self.pos -= 2;
            let b = self
                .data
                .get(self.pos..self.pos + 2)
                .ok_or(DiamError::UnexpectedEof)?;
            let arr = <[u8; 2]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
            let lo = u32::from(u16::from_le_bytes(arr));
            self.state = (self.state << 16) | lo;
        }
        Ok(sym)
    }

    /// Decodes a 4-bit symbol (`0..16`) using a normalized 12-bit [`RansHistogram`].
    pub fn get_sym(&mut self, hist: &RansHistogram) -> Result<u8, DiamError> {
        let slot = (self.state & 0xFFF) as u16;
        let mut sym = 0u8;
        for s in 0..16usize {
            let hi = hist.cdf.get(s + 1).copied().unwrap_or(4096);
            if slot < hi {
                sym = s as u8;
                break;
            }
        }
        let start = u32::from(hist.cdf.get(usize::from(sym)).copied().unwrap_or(0));
        let freq = u32::from(hist.freq.get(usize::from(sym)).copied().unwrap_or(1));
        self.state = freq * (self.state >> 12) + u32::from(slot) - start;
        while self.state < (1 << 16) && self.pos >= 2 {
            self.pos -= 2;
            let b = self
                .data
                .get(self.pos..self.pos + 2)
                .ok_or(DiamError::UnexpectedEof)?;
            let arr = <[u8; 2]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
            let lo = u32::from(u16::from_le_bytes(arr));
            self.state = (self.state << 16) | lo;
        }
        Ok(sym)
    }
}

/// Normalized 12-bit rANS probability table (`LOG2_RANS_PRECISION = 12`, sum == `4096`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RansHistogram {
    /// Per-symbol frequency (`freq[i] >= 0`, sum == `4096`).
    pub freq: [u16; 16],
    /// Cumulative distribution (`cdf[0] == 0`, `cdf[16] == 4096`).
    pub cdf: [u16; 17],
}

impl RansHistogram {
    /// Uniform 16-symbol histogram (`freq = 256` each).
    #[must_use]
    pub const fn uniform() -> Self {
        Self {
            freq: [256u16; 16],
            cdf: [
                0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584,
                3840, 4096,
            ],
        }
    }

    /// Builds a normalized histogram summing to `4096` from raw symbol counts.
    #[must_use]
    pub fn from_counts(counts: &[u32; 16]) -> Self {
        let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
        if total == 0 {
            return Self::uniform();
        }
        let mut freq = [0u16; 16];
        let mut sum = 0u32;
        let mut max_idx = 0usize;
        let mut max_cnt = 0u32;
        for i in 0..16usize {
            let c = counts.get(i).copied().unwrap_or(0);
            if c > max_cnt {
                max_cnt = c;
                max_idx = i;
            }
            let f = if c == 0 {
                0
            } else {
                ((u64::from(c) * 4096) / total).max(1) as u32
            };
            if let Some(slot) = freq.get_mut(i) {
                *slot = f as u16;
            }
            sum += f;
        }
        if sum < 4096 {
            if let Some(slot) = freq.get_mut(max_idx) {
                *slot = slot.saturating_add((4096 - sum) as u16);
            }
        } else if sum > 4096 {
            let mut excess = sum - 4096;
            for i in 0..16usize {
                if excess == 0 {
                    break;
                }
                if let Some(slot) = freq.get_mut(i)
                    && *slot > 1
                {
                    let take = u32::from(*slot - 1).min(excess);
                    *slot -= take as u16;
                    excess -= take;
                }
            }
        }
        let mut cdf = [0u16; 17];
        for i in 0..16usize {
            let f = freq.get(i).copied().unwrap_or(0);
            let prev = cdf.get(i).copied().unwrap_or(0);
            if let Some(next) = cdf.get_mut(i + 1) {
                *next = prev.saturating_add(f);
            }
        }
        Self { freq, cdf }
    }
}

/// Canonical prefix-code table for ISO/IEC 18181-1 Brotli prefix-mode (`use_brotli_prefix`) decoding.
pub struct BrotliPrefixTable {
    pub(super) max_len: u8,
    pub(super) counts: [u16; 16],
    pub(super) symbols: [u8; 16],
}

impl BrotliPrefixTable {
    /// Builds a canonical prefix table from per-symbol bit lengths (`0` = unused).
    pub fn from_lengths(lengths: &[u8; 16]) -> Result<Self, DiamError> {
        let mut counts = [0u16; 16];
        let mut max_len = 0u8;
        for &l in lengths {
            if l > 15 {
                return Err(DiamError::InvalidHeader);
            }
            if l > 0 {
                max_len = max_len.max(l);
                if let Some(c) = counts.get_mut(usize::from(l)) {
                    *c = c.saturating_add(1);
                }
            }
        }
        if max_len == 0 {
            return Err(DiamError::InvalidHeader);
        }
        let mut symbols = [0u8; 16];
        let mut pos = 0usize;
        for l in 1..=max_len {
            for (sym, &sl) in lengths.iter().enumerate() {
                if sl == l {
                    if let Some(dst) = symbols.get_mut(pos) {
                        *dst = sym as u8;
                    }
                    pos += 1;
                }
            }
        }
        Ok(Self {
            max_len,
            counts,
            symbols,
        })
    }

    /// Decodes one symbol from an LSB-first bit reader.
    pub fn decode(
        &self,
        br: &mut impl FnMut(usize) -> Result<u32, DiamError>,
    ) -> Result<u8, DiamError> {
        let mut code = 0u32;
        let mut first = 0u32;
        let mut index = 0usize;
        for l in 1..=usize::from(self.max_len) {
            code = (code << 1) | br(1)?;
            let cnt = u32::from(self.counts.get(l).copied().unwrap_or(0));
            if code < first + cnt {
                let idx = index + (code - first) as usize;
                return self
                    .symbols
                    .get(idx)
                    .copied()
                    .ok_or(DiamError::InvalidHeader);
            }
            index += cnt as usize;
            first = (first + cnt) << 1;
        }
        Err(DiamError::InvalidHeader)
    }
}

/// Maximum number of nodes in a serialized MA context tree.
pub const MAX_MA_TREE_NODES: usize = 15;
/// Maximum traversal depth allowed for an MA context tree.
pub const MAX_MA_TREE_DEPTH: usize = 4;
/// Maximum number of distinct MA context IDs (`0..MAX_MA_CONTEXTS`).
pub const MAX_MA_CONTEXTS: usize = 8;

/// A node in a JPEG XL Modular Meta-Adaptive (MA) context tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaTreeNode {
    /// Leaf node assigning a context ID (`0..MAX_MA_CONTEXTS`).
    Leaf {
        /// Context ID selected when traversal reaches this leaf.
        context_id: u8,
    },
    /// Internal split node testing `property > split_val`.
    Split {
        /// Property selector (`0` = channel, `1` = is_diff, `2` = row y).
        property: u8,
        /// Split threshold (`property > split_val` takes `right`, else `left`).
        split_val: i32,
        /// Child index when `property <= split_val`.
        left: usize,
        /// Child index when `property > split_val`.
        right: usize,
    },
}

/// Full Modular MA property context for neighbor-aware context selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaSampleCtx {
    /// Channel index (`0..4`).
    pub ch: u8,
    /// Sample kind (`0` = avg/pixel, `1` = diff) or group id.
    pub group_or_kind: i32,
    /// Pixel column `x`.
    pub x: u32,
    /// Pixel row `y`.
    pub y: u32,
    /// North neighbor sample `N`.
    pub n: i32,
    /// West neighbor sample `W`.
    pub w: i32,
    /// North-west neighbor sample `NW`.
    pub nw: i32,
    /// Previous-channel prediction error.
    pub prev_err: i32,
}

/// Bounded, `#![no_std]` Meta-Adaptive (MA) context tree for Modular residual coding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaContextTree {
    pub(super) nodes: [MaTreeNode; MAX_MA_TREE_NODES],
    pub(super) len: usize,
}

impl MaContextTree {
    /// Builds the default 4-context Modular MA tree (splits on avg/diff and channel pair).
    #[must_use]
    pub const fn default_modular() -> Self {
        let mut nodes = [MaTreeNode::Leaf { context_id: 0 }; MAX_MA_TREE_NODES];
        nodes[0] = MaTreeNode::Split {
            property: 1, // is_diff
            split_val: 0,
            left: 1,
            right: 2,
        };
        nodes[1] = MaTreeNode::Split {
            property: 0, // channel
            split_val: 1,
            left: 3,
            right: 4,
        };
        nodes[2] = MaTreeNode::Split {
            property: 0, // channel
            split_val: 1,
            left: 5,
            right: 6,
        };
        nodes[3] = MaTreeNode::Leaf { context_id: 0 };
        nodes[4] = MaTreeNode::Leaf { context_id: 1 };
        nodes[5] = MaTreeNode::Leaf { context_id: 2 };
        nodes[6] = MaTreeNode::Leaf { context_id: 3 };
        Self { nodes, len: 7 }
    }

    /// Evaluates the tree for `(channel, is_diff, y)` and returns its context ID.
    pub fn evaluate(&self, ch: u8, is_diff: u8, y: u32) -> Result<usize, DiamError> {
        self.evaluate_full(&MaSampleCtx {
            ch,
            group_or_kind: i32::from(is_diff),
            x: 0,
            y,
            n: 0,
            w: 0,
            nw: 0,
            prev_err: 0,
        })
    }

    /// Evaluates the tree using the full Modular neighbor property set (`0..=12`).
    pub fn evaluate_full(&self, ctx: &MaSampleCtx) -> Result<usize, DiamError> {
        let mut idx = 0usize;
        for _ in 0..=MAX_MA_TREE_DEPTH {
            if idx >= self.len {
                return Err(DiamError::InvalidHeader);
            }
            let node = self
                .nodes
                .get(idx)
                .copied()
                .ok_or(DiamError::InvalidHeader)?;
            match node {
                MaTreeNode::Leaf { context_id } => {
                    let cid = usize::from(context_id);
                    if cid >= MAX_MA_CONTEXTS {
                        return Err(DiamError::InvalidHeader);
                    }
                    return Ok(cid);
                }
                MaTreeNode::Split {
                    property,
                    split_val,
                    left,
                    right,
                } => {
                    let prop_val: i32 = match property {
                        0 => i32::from(ctx.ch),
                        1 => ctx.group_or_kind,
                        2 => ctx.y.min(i32::MAX as u32) as i32,
                        3 => (ctx.y & 1) as i32,
                        4 => ctx.x.min(i32::MAX as u32) as i32,
                        5 => ctx.n.saturating_abs(),
                        6 => ctx.w.saturating_abs(),
                        7 => ctx.n,
                        8 => ctx.w,
                        9 => ctx.w.saturating_sub(ctx.nw),
                        10 => ctx.n.saturating_sub(ctx.nw),
                        11 => ctx.w.saturating_add(ctx.n).saturating_sub(ctx.nw),
                        12 => ctx.prev_err,
                        _ => return Err(DiamError::UnsupportedFormat),
                    };
                    idx = if prop_val > split_val { right } else { left };
                }
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

/// Writes a single-leaf local MA tree using `Predictor::Gradient` (id `5`, offset `0`, multiplier `1`).
pub(super) fn write_iso_mod_single_leaf_ma_tree(
    bw: &mut LsbBitWriter<'_>,
) -> Result<(), DiamError> {
    // tree_dec with num_dist = 6:
    bw.write_bits(1, 0)?; // lz77 = 0
    bw.write_bits(1, 1)?; // simple_clustering = 1
    bw.write_bits(2, 0)?; // nbits = 0 (all 6 dists -> cluster 0)
    bw.write_bits(1, 1)?; // use_prefix = 1
    // HybridUintConfig(split_exponent = 15, msb = 0, lsb = 0) for log_alpha = 15:
    bw.write_bits(4, 15)?;
    // Prefix table with alpha = 7 (1 + 2^2 + 2 = 7):
    bw.write_bits(1, 1)?; // alpha > 1
    bw.write_bits(4, 2)?; // n = 2
    bw.write_bits(2, 2)?; // extra = 2 -> alpha = 7
    // Simple prefix table (hskip = 1) with nsym = 2 symbols: {0, 5} (abits = 3).
    bw.write_bits(2, 1)?; // hskip = 1
    bw.write_bits(2, 1)?; // nsym - 1 = 1 (2 symbols)
    bw.write_bits(3, 0)?; // sym0 = 0 (code = 0)
    bw.write_bits(3, 5)?; // sym1 = 5 (code = 1)
    // Emit leaf fields: prop = 0, pred = 5 (Gradient), off = 0, mul_log = 0, mul_bits = 0.
    bw.write_bits(1, 0)?; // prop = 0
    bw.write_bits(1, 1)?; // pred = 5
    bw.write_bits(1, 0)?; // off = 0
    bw.write_bits(1, 0)?; // mul_log = 0
    bw.write_bits(1, 0) // mul_bits = 0
}

/// Builds canonical prefix codes (max length 15) from `freqs[..48]` and writes the JXL prefix table.
pub(crate) fn write_iso_mod_prefix_table(
    bw: &mut LsbBitWriter<'_>,
    freqs: &[u32; 48],
) -> Result<([u16; 48], [u8; 48]), DiamError> {
    let mut codes = [0u16; 48];
    let mut lens = [0u8; 48];
    let mut active = [0u16; 48];
    let mut n_active = 0usize;
    let mut max_sym = 0usize;
    for (i, &f) in freqs.iter().enumerate() {
        if f > 0 {
            if let Some(s) = active.get_mut(n_active) {
                *s = i as u16;
            }
            n_active += 1;
            max_sym = i;
        }
    }

    if n_active <= 1 {
        let sym = if n_active == 1 {
            active.first().copied().unwrap_or(0)
        } else {
            0
        };
        if sym == 0 {
            // alpha = 1
            bw.write_bits(1, 0)?;
        } else {
            let alpha = usize::from(sym) + 1;
            let n = alpha.saturating_sub(1).max(1).ilog2() as usize;
            bw.write_bits(1, 1)?;
            bw.write_bits(4, n as u32)?;
            bw.write_bits(n, (alpha - 1 - (1usize << n)) as u32)?;
            let abits = alpha.next_power_of_two().trailing_zeros() as usize;
            bw.write_bits(2, 1)?; // hskip = 1
            bw.write_bits(2, 0)?; // nsym = 1
            bw.write_bits(abits, u32::from(sym))?;
        }
        return Ok((codes, lens));
    }

    let alpha = (max_sym + 1).max(2);
    let n_bits = alpha.saturating_sub(1).max(1).ilog2() as usize;
    bw.write_bits(1, 1)?;
    bw.write_bits(4, n_bits as u32)?;
    bw.write_bits(n_bits, (alpha - 1 - (1usize << n_bits)) as u32)?;
    let abits = alpha.next_power_of_two().trailing_zeros() as usize;

    if n_active <= 4 {
        bw.write_bits(2, 1)?; // hskip = 1
        bw.write_bits(2, (n_active - 1) as u32)?;
        for i in 0..n_active {
            bw.write_bits(abits, u32::from(active.get(i).copied().unwrap_or(0)))?;
        }
        let s_lens: [u8; 4] = match n_active {
            2 => [1, 1, 0, 0],
            3 => [1, 2, 2, 0],
            _ => {
                bw.write_bits(1, 0)?; // [2, 2, 2, 2]
                [2, 2, 2, 2]
            }
        };
        let mut bl_count = [0u16; 16];
        for i in 0..n_active {
            let sym = usize::from(active.get(i).copied().unwrap_or(0));
            let l = s_lens.get(i).copied().unwrap_or(0);
            if let Some(ls) = lens.get_mut(sym) {
                *ls = l;
            }
            if let Some(bc) = bl_count.get_mut(usize::from(l)) {
                *bc = bc.saturating_add(1);
            }
        }
        let mut next_code = [0u16; 16];
        let mut c = 0u16;
        for b in 1..=15usize {
            c = c.saturating_add(bl_count.get(b - 1).copied().unwrap_or(0)) << 1;
            if let Some(nc) = next_code.get_mut(b) {
                *nc = c;
            }
        }
        for sym in 0..48usize {
            let l = lens.get(sym).copied().unwrap_or(0);
            if l > 0
                && let Some(nc) = next_code.get_mut(usize::from(l))
                && let Some(cs) = codes.get_mut(sym)
            {
                *cs = (*nc).reverse_bits() >> (16 - usize::from(l));
                *nc = nc.saturating_add(1);
            }
        }
        return Ok((codes, lens));
    }

    // Complex prefix code (hskip = 0) with flat fixed-length codes for all active symbols.
    // Find minimal depth `d` such that `2^d >= alpha` (max 6 since alpha <= 48).
    let depth = alpha.next_power_of_two().trailing_zeros().clamp(1, 15) as u8;
    let total_syms = 1usize << usize::from(depth);
    let mut bl_count = [0u16; 16];
    let n_short = total_syms.saturating_sub(alpha);
    // Assign (depth - 1) to first n_short symbols and depth to the rest so Kraft sum == 1.
    for sym in 0..alpha {
        let l = if sym < n_short { depth - 1 } else { depth };
        if let Some(ls) = lens.get_mut(sym) {
            *ls = l;
        }
        if let Some(bc) = bl_count.get_mut(usize::from(l)) {
            *bc = bc.saturating_add(1);
        }
    }
    let mut next_code = [0u16; 16];
    let mut c = 0u16;
    for b in 1..=15usize {
        c = c.saturating_add(bl_count.get(b - 1).copied().unwrap_or(0)) << 1;
        if let Some(nc) = next_code.get_mut(b) {
            *nc = c;
        }
    }
    for sym in 0..alpha {
        let l = lens.get(sym).copied().unwrap_or(0);
        if l > 0
            && let Some(nc) = next_code.get_mut(usize::from(l))
            && let Some(cs) = codes.get_mut(sym)
        {
            *cs = (*nc).reverse_bits() >> (16 - usize::from(l));
            *nc = nc.saturating_add(1);
        }
    }

    // Write complex prefix code header using hskip = 0 and a 2-symbol code-length Huffman code
    // for {depth - 1, depth} (each with length 1 bit).
    bw.write_bits(2, 0)?; // hskip = 0
    // ORDER = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    // Each clcl entry uses varint [0, 4, 3, 8]: 0 -> 0b00, 1 -> 0b11,1,0.
    // Assign length 1 to symbol (depth - 1) and symbol depth.
    const ORDER: [u8; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let cl_a = depth - 1;
    let cl_b = depth;
    let mut acc = 0usize;
    for &cl_sym in &ORDER {
        if cl_sym == cl_a || cl_sym == cl_b {
            // encode 1: selector 3 (0b11) -> base 8, then bit 1, then bit 0 -> len 1
            bw.write_bits(2, 3)?;
            bw.write_bits(1, 1)?;
            bw.write_bits(1, 0)?;
            acc += 16;
            if acc == 32 {
                break;
            }
        } else {
            bw.write_bits(2, 0)?; // 0
        }
    }
    // Canonical code for {cl_a, cl_b} with length 1: smaller symbol gets 0, larger gets 1.
    for sym in 0..alpha {
        let l = lens.get(sym).copied().unwrap_or(0);
        bw.write_bits(1, u32::from(l == cl_b))?;
    }
    Ok((codes, lens))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JxlBrotliPrefix {
    pub(super) symbols: [u16; 64],
    pub(super) lengths: [u8; 64],
    pub(super) codes: [u16; 64],
    pub(super) count: usize,
    pub(super) max_len: u8,
}

impl Default for JxlBrotliPrefix {
    fn default() -> Self {
        Self::single(0)
    }
}

impl JxlBrotliPrefix {
    pub(super) const fn single(symbol: u16) -> Self {
        let mut symbols = [0u16; 64];
        if let Some(first) = symbols.first_mut() {
            *first = symbol;
        }
        Self {
            symbols,
            lengths: [0; 64],
            codes: [0; 64],
            count: 1,
            max_len: 0,
        }
    }

    pub(super) fn from_code_lengths(code_lengths: &[u8]) -> Result<Self, DiamError> {
        let mut bl_count = [0u16; 16];
        let mut max_len = 0u8;
        let mut count = 0usize;
        let mut symbols = [0u16; 64];
        let mut lengths = [0u8; 64];
        for (sym, &len) in code_lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            if len > 15 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = bl_count.get_mut(len as usize) {
                *slot = slot.saturating_add(1);
            }
            if len > max_len {
                max_len = len;
            }
            if count < 64 {
                if let (Some(s_slot), Some(l_slot)) =
                    (symbols.get_mut(count), lengths.get_mut(count))
                {
                    *s_slot = sym as u16;
                    *l_slot = len;
                }
                count += 1;
            }
        }
        if count == 0 {
            return Ok(Self::single(0));
        }
        if count == 1 {
            let sym = symbols.first().copied().unwrap_or(0);
            return Ok(Self::single(sym));
        }
        let mut next_code = [0u16; 16];
        let mut code = 0u16;
        for bits in 1..=15usize {
            let prev = bl_count.get(bits - 1).copied().unwrap_or(0);
            code = code.saturating_add(prev) << 1;
            if let Some(slot) = next_code.get_mut(bits) {
                *slot = code;
            }
        }
        let mut codes = [0u16; 64];
        for i in 0..count {
            let len = lengths.get(i).copied().unwrap_or(0) as usize;
            if len > 0
                && len <= 15
                && let Some(nc) = next_code.get_mut(len)
                && let Some(dst) = codes.get_mut(i)
            {
                *dst = (*nc).reverse_bits() >> (16 - len);
                *nc = nc.saturating_add(1);
            }
        }
        Ok(Self {
            symbols,
            lengths,
            codes,
            count,
            max_len,
        })
    }

    pub(super) fn decode_sym(&self, br: &mut LsbBitReader<'_>) -> Result<u32, DiamError> {
        if self.count <= 1 || self.max_len == 0 {
            return Ok(u32::from(self.symbols.first().copied().unwrap_or(0)));
        }
        let mut acc = 0u16;
        for len in 1..=usize::from(self.max_len) {
            let bit = br.read_bits(1)? as u16;
            acc |= bit << (len - 1);
            for i in 0..self.count {
                if usize::from(self.lengths.get(i).copied().unwrap_or(0)) == len
                    && self.codes.get(i).copied().unwrap_or(0) == acc
                {
                    return Ok(u32::from(self.symbols.get(i).copied().unwrap_or(0)));
                }
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

pub(super) fn read_jxl_brotli_prefix_table(
    br: &mut LsbBitReader<'_>,
    alphabet_size: usize,
) -> Result<JxlBrotliPrefix, DiamError> {
    if alphabet_size <= 1 {
        return Ok(JxlBrotliPrefix::single(0));
    }
    if alphabet_size > (1usize << 15) {
        return Err(DiamError::InvalidHeader);
    }
    let hskip = br.read_bits(2)?;
    if hskip == 1 {
        let abits = alphabet_size.next_power_of_two().trailing_zeros() as usize;
        let nsym = br.read_bits(2)? + 1;
        if nsym == 1 {
            let sym = br.read_bits(abits)? as usize;
            if sym >= alphabet_size {
                return Err(DiamError::InvalidHeader);
            }
            return Ok(JxlBrotliPrefix::single(sym as u16));
        }
        let mut syms = [0u16; 4];
        for i in 0..nsym as usize {
            let s = br.read_bits(abits)? as usize;
            if s >= alphabet_size {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = syms.get_mut(i) {
                *slot = s as u16;
            }
        }
        let lens = match nsym {
            2 => [1u8, 1, 0, 0],
            3 => [1u8, 2, 2, 0],
            _ => {
                if br.read_bits(1)? == 1 {
                    [1u8, 2, 3, 3]
                } else {
                    [2u8, 2, 2, 2]
                }
            }
        };
        let n = nsym as usize;
        let mut bl_count = [0u16; 16];
        let mut max_len = 0u8;
        for i in 0..n {
            let l = lens.get(i).copied().unwrap_or(0);
            if l > 0 {
                if let Some(slot) = bl_count.get_mut(l as usize) {
                    *slot = slot.saturating_add(1);
                }
                if l > max_len {
                    max_len = l;
                }
            }
        }
        let mut sorted_lens = [0u8; 64];
        let mut sorted_syms = [0u16; 64];
        let mut sorted_n = 0usize;
        for i in 0..n {
            if let (Some(&s), Some(&l)) = (syms.get(i), lens.get(i)) {
                let mut pos = sorted_n;
                while pos > 0 && sorted_syms.get(pos - 1).copied().unwrap_or(0) > s {
                    let ps = sorted_syms.get(pos - 1).copied().unwrap_or(0);
                    let pl = sorted_lens.get(pos - 1).copied().unwrap_or(0);
                    if let (Some(ds), Some(dl)) =
                        (sorted_syms.get_mut(pos), sorted_lens.get_mut(pos))
                    {
                        *ds = ps;
                        *dl = pl;
                    }
                    pos -= 1;
                }
                if let (Some(ds), Some(dl)) = (sorted_syms.get_mut(pos), sorted_lens.get_mut(pos)) {
                    *ds = s;
                    *dl = l;
                }
                sorted_n += 1;
            }
        }
        let mut nc2 = [0u16; 16];
        let mut c2 = 0u16;
        for bits in 1..=15usize {
            let prev = bl_count.get(bits - 1).copied().unwrap_or(0);
            c2 = c2.saturating_add(prev) << 1;
            if let Some(slot) = nc2.get_mut(bits) {
                *slot = c2;
            }
        }
        let mut f_syms = [0u16; 64];
        let mut f_lens = [0u8; 64];
        let mut f_codes = [0u16; 64];
        for i in 0..sorted_n {
            let s = sorted_syms.get(i).copied().unwrap_or(0);
            let l = sorted_lens.get(i).copied().unwrap_or(0);
            if l > 0
                && let Some(nc) = nc2.get_mut(l as usize)
                && let (Some(ds), Some(dl), Some(dc)) =
                    (f_syms.get_mut(i), f_lens.get_mut(i), f_codes.get_mut(i))
            {
                *ds = s;
                *dl = l;
                *dc = (*nc).reverse_bits() >> (16 - l as usize);
                *nc = nc.saturating_add(1);
            }
        }
        return Ok(JxlBrotliPrefix {
            symbols: f_syms,
            lengths: f_lens,
            codes: f_codes,
            count: sorted_n,
            max_len,
        });
    }
    const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut clcl = [0u8; 18];
    let mut acc = 0usize;
    let mut nz = 0usize;
    let mut nzs = 0usize;
    for &idx in ORDER.iter().skip(hskip as usize) {
        let base = br.read_u32_var([0, 0, 0, 0], [0, 4, 3, 8])? as u8;
        let len = if base == 8 {
            if br.read_bits(1)? == 1 {
                if br.read_bits(1)? == 1 { 5 } else { 1 }
            } else {
                2
            }
        } else {
            base
        };
        if let Some(slot) = clcl.get_mut(idx) {
            *slot = len;
        }
        if len != 0 {
            nz += 1;
            nzs = idx;
            acc += 32usize >> len;
            if acc == 32 {
                break;
            }
            if acc > 32 {
                return Err(DiamError::InvalidHeader);
            }
        }
    }
    let ch = if nz == 1 {
        JxlBrotliPrefix::single(nzs as u16)
    } else if acc == 32 {
        JxlBrotliPrefix::from_code_lengths(&clcl)?
    } else {
        return Err(DiamError::InvalidHeader);
    };
    let mut code_lengths = [0u8; 256];
    let eff_alpha = alphabet_size.min(256);
    let mut bitacc = 0usize;
    let mut prev_sym = 8u8;
    let mut last_nz = 8u8;
    let mut last_rep = 0usize;
    let mut rep = 0usize;
    let mut rep_sym = 0u8;
    for i in 0..alphabet_size {
        let cur = if rep > 0 {
            rep -= 1;
            rep_sym
        } else {
            let sym = ch.decode_sym(br)? as u8;
            let val = match sym {
                0 => 0,
                1..=15 => {
                    last_nz = sym;
                    sym
                }
                16 => {
                    rep = br.read_bits(2)? as usize + 3;
                    if prev_sym == 16 {
                        rep = rep
                            .saturating_add(last_rep.saturating_mul(3))
                            .saturating_sub(8);
                        last_rep = last_rep.saturating_add(rep);
                    } else {
                        last_rep = rep;
                    }
                    rep_sym = last_nz;
                    rep = rep.saturating_sub(1);
                    rep_sym
                }
                17 => {
                    rep = br.read_bits(3)? as usize + 3;
                    if prev_sym == 17 {
                        rep = rep
                            .saturating_add(last_rep.saturating_mul(7))
                            .saturating_sub(16);
                        last_rep = last_rep.saturating_add(rep);
                    } else {
                        last_rep = rep;
                    }
                    rep_sym = 0;
                    rep = rep.saturating_sub(1);
                    0
                }
                _ => return Err(DiamError::InvalidHeader),
            };
            prev_sym = sym;
            val
        };
        if i < eff_alpha
            && let Some(slot) = code_lengths.get_mut(i)
        {
            *slot = cur;
        }
        if cur != 0 {
            bitacc = bitacc.saturating_add(1usize << (15usize.saturating_sub(cur as usize)));
            if bitacc > (1usize << 15) {
                return Err(DiamError::InvalidHeader);
            }
            if bitacc == (1usize << 15) && rep == 0 {
                break;
            }
        }
    }
    if bitacc != (1usize << 15) || rep > 0 {
        return Err(DiamError::InvalidHeader);
    }
    let slice = code_lengths
        .get(..eff_alpha)
        .ok_or(DiamError::InvalidHeader)?;
    JxlBrotliPrefix::from_code_lengths(slice)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IsoJxlPrefixDecoder {
    pub(super) clusters: [u8; 16],
    pub(super) num_dists: usize,
    pub(super) num_clusters: usize,
    pub(super) configs: [HybridUintConfig; 4],
    pub(super) tables: [JxlBrotliPrefix; 4],
}

impl IsoJxlPrefixDecoder {
    pub(super) fn read_varint(
        &self,
        br: &mut LsbBitReader<'_>,
        ctx: usize,
    ) -> Result<u32, DiamError> {
        let cluster = usize::from(self.clusters.get(ctx).copied().unwrap_or(0));
        let table = self.tables.get(cluster).ok_or(DiamError::InvalidHeader)?;
        let cfg = self
            .configs
            .get(cluster)
            .copied()
            .ok_or(DiamError::InvalidHeader)?;
        let tok = table.decode_sym(br)?;
        cfg.decode_spec(tok, br)
    }
}

pub(super) fn parse_iso_jxl_prefix_decoder(
    br: &mut LsbBitReader<'_>,
    num_dist: usize,
    allow_lz77: bool,
) -> Result<IsoJxlPrefixDecoder, DiamError> {
    if num_dist == 0 || num_dist > 16 {
        return Err(DiamError::InvalidHeader);
    }
    let lz77 = br.read_bits(1)? == 1;
    if lz77 {
        if !allow_lz77 {
            return Err(DiamError::InvalidHeader);
        }
        return Err(DiamError::UnsupportedFormat);
    }
    let mut clusters = [0u8; 16];
    let num_clusters = if num_dist == 1 {
        1usize
    } else if br.read_bits(1)? == 1 {
        let nbits = br.read_bits(2)? as usize;
        let mut max_c = 0usize;
        for i in 0..num_dist {
            let c = if nbits > 0 {
                br.read_bits(nbits)? as usize
            } else {
                0
            };
            if c > max_c {
                max_c = c;
            }
            if let Some(slot) = clusters.get_mut(i) {
                *slot = c as u8;
            }
        }
        max_c + 1
    } else {
        let use_mtf = br.read_bits(1)? == 1;
        let meta = parse_iso_jxl_prefix_decoder(br, 1, num_dist > 2)?;
        let mut max_c = 0usize;
        for i in 0..num_dist {
            let c = meta.read_varint(br, 0)? as usize;
            if c > 255 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = clusters.get_mut(i) {
                *slot = c as u8;
            }
        }
        if use_mtf {
            let mut mtf = [0u8; 256];
            for (idx, m) in mtf.iter_mut().enumerate() {
                *m = idx as u8;
            }
            for i in 0..num_dist {
                let idx = usize::from(clusters.get(i).copied().unwrap_or(0));
                let val = mtf.get(idx).copied().unwrap_or(0);
                if let Some(slot) = clusters.get_mut(i) {
                    *slot = val;
                }
                for j in (1..=idx).rev() {
                    let prev = mtf.get(j - 1).copied().unwrap_or(0);
                    if let Some(dst) = mtf.get_mut(j) {
                        *dst = prev;
                    }
                }
                if let Some(first) = mtf.first_mut() {
                    *first = val;
                }
            }
        }
        for i in 0..num_dist {
            let c = usize::from(clusters.get(i).copied().unwrap_or(0));
            if c > max_c {
                max_c = c;
            }
        }
        max_c + 1
    };
    if num_clusters > 4 {
        return Err(DiamError::UnsupportedFormat);
    }
    let use_prefix_code = br.read_bits(1)? == 1;
    if !use_prefix_code {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut configs = [HybridUintConfig {
        split_exponent: 0,
        msb_in_token: 0,
        lsb_in_token: 0,
    }; 4];
    for i in 0..num_clusters {
        let cfg = parse_jxl_integer_config(br, 15)?;
        if let Some(slot) = configs.get_mut(i) {
            *slot = cfg;
        }
    }
    let mut tables = [JxlBrotliPrefix::single(0); 4];
    for i in 0..num_clusters {
        let alpha = if br.read_bits(1)? == 1 {
            let n = br.read_bits(4)? as usize;
            1usize + (1usize << n) + (br.read_bits(n)? as usize)
        } else {
            1usize
        };
        let tbl = read_jxl_brotli_prefix_table(br, alpha)?;
        if let Some(slot) = tables.get_mut(i) {
            *slot = tbl;
        }
    }
    Ok(IsoJxlPrefixDecoder {
        clusters,
        num_dists: num_dist,
        num_clusters,
        configs,
        tables,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IsoJxlMaNode {
    Decision {
        property: u32,
        value: i32,
        left: u8,
        right: u8,
    },
    Leaf {
        ctx: u8,
        predictor: u8,
        offset: i32,
        multiplier: u32,
    },
}

/// `#![no_std]` ISO/IEC 18181-1 Section 9.2 `MaConfig` tree and payload decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IsoJxlMaConfig {
    pub(super) nodes: [IsoJxlMaNode; 32],
    pub(super) num_tree_nodes: usize,
    pub(super) num_dists: usize,
    pub(super) decoder: IsoJxlPrefixDecoder,
}

impl IsoJxlMaConfig {
    pub(super) fn eval(&self, props: &[i32; 4]) -> (u8, u8, i32, u32) {
        let mut idx = 0usize;
        for _ in 0..32 {
            let Some(node) = self.nodes.get(idx) else {
                break;
            };
            match *node {
                IsoJxlMaNode::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    let p = props.get(property as usize).copied().unwrap_or(0);
                    idx = if p > value {
                        usize::from(left)
                    } else {
                        usize::from(right)
                    };
                }
                IsoJxlMaNode::Leaf {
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
}

pub(super) fn parse_iso_jxl_ma_config(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlMaConfig, DiamError> {
    let unpack_signed = |v: u32| -> i32 {
        let s = v as i32;
        (s >> 1) ^ -(s & 1)
    };
    let tree_dec = parse_iso_jxl_prefix_decoder(br, 6, true)?;
    let mut raw_prop = [0u32; 32];
    let mut raw_val = [0i32; 32];
    let mut raw_ctx = [0u8; 32];
    let mut raw_pred = [0u8; 32];
    let mut raw_off = [0i32; 32];
    let mut raw_mul = [1u32; 32];
    let mut is_leaf = [false; 32];
    let mut nodes_left = 1usize;
    let mut ctx = 0usize;
    let mut len = 0usize;
    while nodes_left > 0 {
        if len >= 32 {
            return Err(DiamError::InvalidHeader);
        }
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
            let mul = mb
                .saturating_add(1)
                .checked_shl(ml)
                .ok_or(DiamError::InvalidHeader)?;
            if let (Some(il), Some(rc), Some(rp), Some(ro), Some(rm)) = (
                is_leaf.get_mut(len),
                raw_ctx.get_mut(len),
                raw_pred.get_mut(len),
                raw_off.get_mut(len),
                raw_mul.get_mut(len),
            ) {
                *il = true;
                *rc = ctx as u8;
                *rp = pred as u8;
                *ro = off;
                *rm = mul;
            }
            ctx += 1;
        }
        len += 1;
    }
    let decoder = parse_iso_jxl_prefix_decoder(br, ctx, true)?;
    let mut nodes = [IsoJxlMaNode::Leaf {
        ctx: 0,
        predictor: 0,
        offset: 0,
        multiplier: 1,
    }; 32];
    let mut stack = [0u8; 32];
    let mut sp = 0usize;
    for i in (0..len).rev() {
        let leaf = is_leaf.get(i).copied().unwrap_or(true);
        let node = if leaf {
            IsoJxlMaNode::Leaf {
                ctx: raw_ctx.get(i).copied().unwrap_or(0),
                predictor: raw_pred.get(i).copied().unwrap_or(0),
                offset: raw_off.get(i).copied().unwrap_or(0),
                multiplier: raw_mul.get(i).copied().unwrap_or(1),
            }
        } else {
            if sp < 2 {
                return Err(DiamError::InvalidHeader);
            }
            sp -= 1;
            let left = stack.get(sp).copied().unwrap_or(0);
            sp -= 1;
            let right = stack.get(sp).copied().unwrap_or(0);
            IsoJxlMaNode::Decision {
                property: raw_prop.get(i).copied().unwrap_or(0),
                value: raw_val.get(i).copied().unwrap_or(0),
                left,
                right,
            }
        };
        if let Some(dst) = nodes.get_mut(i) {
            *dst = node;
        }
        if let Some(dst) = stack.get_mut(sp) {
            *dst = i as u8;
        }
        sp += 1;
    }
    Ok(IsoJxlMaConfig {
        nodes,
        num_tree_nodes: len,
        num_dists: ctx,
        decoder,
    })
}

/// Parsed ISO/IEC 18181-1 `LfGlobal` header and optional `GlobalModular` `MaConfig`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JxlAnsHistogram {
    pub(super) log_bucket_size: u32,
    pub(super) bucket_mask: u32,
    pub(super) dist: [u16; 256],
    pub(super) alias_symbol: [u8; 256],
    pub(super) alias_cutoff: [u8; 256],
    pub(super) alias_offset: [u16; 256],
    pub(super) table_size: usize,
}

impl JxlAnsHistogram {
    pub(super) fn read_u8(br: &mut LsbBitReader<'_>) -> Result<usize, DiamError> {
        if br.read_bits(1)? == 1 {
            let n = br.read_bits(3)? as usize;
            let extra = if n > 0 { br.read_bits(n)? as usize } else { 0 };
            Ok((1usize << n) + extra)
        } else {
            Ok(0)
        }
    }

    #[allow(clippy::same_functions_in_if_condition)]
    pub(super) fn read_ans_prefix(br: &mut LsbBitReader<'_>) -> Result<u16, DiamError> {
        Ok(match br.read_bits(3)? {
            0 => 10,
            1 => {
                if br.read_bits(1)? == 1 {
                    4
                } else if br.read_bits(1)? == 1 {
                    0
                } else if br.read_bits(1)? == 1 {
                    11
                } else if br.read_bits(1)? == 1 {
                    13
                } else {
                    12
                }
            }
            2 => 7,
            3 => {
                if br.read_bits(1)? == 1 {
                    1
                } else {
                    3
                }
            }
            4 => 6,
            5 => 8,
            6 => 9,
            _ => {
                if br.read_bits(1)? == 1 {
                    2
                } else {
                    5
                }
            }
        })
    }

    #[allow(clippy::same_functions_in_if_condition)]
    pub(super) fn parse(br: &mut LsbBitReader<'_>, log_alpha: u32) -> Result<Self, DiamError> {
        if !(5..=8).contains(&log_alpha) {
            return Err(DiamError::InvalidHeader);
        }
        let table_size = 1usize << log_alpha;
        let log_bucket_size = 12 - log_alpha;
        let bucket_size = 1u16 << log_bucket_size;
        let mut dist = [0u16; 256];
        let alpha_size: usize;
        if br.read_bits(1)? == 1 {
            if br.read_bits(1)? == 1 {
                let v0 = Self::read_u8(br)?;
                let v1 = Self::read_u8(br)?;
                if v0 == v1 || v0 >= table_size || v1 >= table_size {
                    return Err(DiamError::InvalidHeader);
                }
                alpha_size = v0.max(v1) + 1;
                let prob = br.read_bits(12)? as u16;
                if let Some(s) = dist.get_mut(v0) {
                    *s = prob;
                }
                if let Some(s) = dist.get_mut(v1) {
                    *s = 4096u16.saturating_sub(prob);
                }
            } else {
                let val = Self::read_u8(br)?;
                if val >= table_size {
                    return Err(DiamError::InvalidHeader);
                }
                alpha_size = val + 1;
                if let Some(s) = dist.get_mut(val) {
                    *s = 4096;
                }
            }
        } else if br.read_bits(1)? == 1 {
            alpha_size = Self::read_u8(br)? + 1;
            if alpha_size > table_size {
                return Err(DiamError::InvalidHeader);
            }
            let base = (4096 / alpha_size) as u16;
            let leftover = 4096 % alpha_size;
            for i in 0..alpha_size {
                if let Some(s) = dist.get_mut(i) {
                    *s = base + u16::from(i < leftover);
                }
            }
        } else {
            let mut len = 0usize;
            while len < 3 {
                if br.read_bits(1)? == 1 {
                    len += 1;
                } else {
                    break;
                }
            }
            let extra = if len > 0 { br.read_bits(len)? } else { 0 };
            let shift = (extra + (1u32 << len) - 1) as i16;
            if shift > 13 {
                return Err(DiamError::InvalidHeader);
            }
            alpha_size = Self::read_u8(br)? + 3;
            if alpha_size > table_size {
                return Err(DiamError::InvalidHeader);
            }
            let mut reps = [(0usize, 0usize); 32];
            let mut rep_len = 0usize;
            let mut omit_pos: Option<usize> = None;
            let mut omit_log = 0u16;
            let mut idx = 0usize;
            while idx < alpha_size {
                let p = Self::read_ans_prefix(br)?;
                if let Some(s) = dist.get_mut(idx) {
                    *s = p;
                }
                if p == 13 {
                    let rc = Self::read_u8(br)? + 4;
                    if idx + rc > alpha_size || rep_len >= reps.len() {
                        return Err(DiamError::InvalidHeader);
                    }
                    if let Some(rs) = reps.get_mut(rep_len) {
                        *rs = (idx, idx + rc);
                    }
                    rep_len += 1;
                    idx += rc;
                    continue;
                }
                if omit_pos.is_none() || p > omit_log {
                    omit_log = p;
                    omit_pos = Some(idx);
                }
                idx += 1;
            }
            let Some(omit_idx) = omit_pos else {
                return Err(DiamError::InvalidHeader);
            };
            let mut ri = 0usize;
            let mut acc = 0u16;
            let mut prev = 0u16;
            for i in 0..table_size {
                if ri < rep_len
                    && let Some(&(rs, re)) = reps.get(ri)
                    && rs <= i
                {
                    if re == i {
                        ri += 1;
                    } else {
                        if let Some(s) = dist.get_mut(i) {
                            *s = prev;
                        }
                        acc = acc.checked_add(prev).ok_or(DiamError::InvalidHeader)?;
                        if acc > 4096 {
                            return Err(DiamError::InvalidHeader);
                        }
                        continue;
                    }
                }
                let code = dist.get(i).copied().unwrap_or(0);
                if code == 0 || i == omit_idx {
                    prev = 0;
                    continue;
                }
                let val = if code > 1 {
                    let zeros = (code - 1) as i16;
                    let bc = (shift - ((12 - zeros) >> 1)).clamp(0, zeros) as usize;
                    let extra_b = if bc > 0 { br.read_bits(bc)? as u16 } else { 0 };
                    (1u16 << zeros) + (extra_b << (zeros as usize - bc))
                } else {
                    1
                };
                if let Some(s) = dist.get_mut(i) {
                    *s = val;
                }
                prev = val;
                acc = acc.checked_add(val).ok_or(DiamError::InvalidHeader)?;
                if acc > 4096 {
                    return Err(DiamError::InvalidHeader);
                }
            }
            if let Some(s) = dist.get_mut(omit_idx) {
                *s = 4096u16.saturating_sub(acc);
            }
        }
        let mut alias_symbol = [0u8; 256];
        let mut alias_cutoff = [0u8; 256];
        let mut alias_offset = [0u16; 256];
        if let Some(single_sym_idx) = dist.iter().take(table_size).position(|&d| d == 4096) {
            for i in 0..table_size {
                if let (Some(s), Some(c), Some(o)) = (
                    alias_symbol.get_mut(i),
                    alias_cutoff.get_mut(i),
                    alias_offset.get_mut(i),
                ) {
                    *s = single_sym_idx as u8;
                    *c = 0;
                    *o = bucket_size.wrapping_mul(i as u16);
                }
            }
            return Ok(Self {
                log_bucket_size,
                bucket_mask: u32::from(bucket_size - 1),
                dist,
                alias_symbol,
                alias_cutoff,
                alias_offset,
                table_size,
            });
        }
        let mut work_cutoff = [0u16; 256];
        let mut work_sym = [0u8; 256];
        let mut work_off = [0u16; 256];
        let mut under = [0usize; 256];
        let mut over = [0usize; 256];
        let mut u_len = 0usize;
        let mut o_len = 0usize;
        for i in 0..table_size {
            let d = dist.get(i).copied().unwrap_or(0);
            if let (Some(wc), Some(ws)) = (work_cutoff.get_mut(i), work_sym.get_mut(i)) {
                *wc = d;
                *ws = if i < alpha_size { i as u8 } else { 0 };
            }
            if d < bucket_size {
                if let Some(slot) = under.get_mut(u_len) {
                    *slot = i;
                }
                u_len += 1;
            } else if d > bucket_size {
                if let Some(slot) = over.get_mut(o_len) {
                    *slot = i;
                }
                o_len += 1;
            }
        }
        while o_len > 0 && u_len > 0 {
            o_len -= 1;
            u_len -= 1;
            let o = over.get(o_len).copied().unwrap_or(0);
            let u = under.get(u_len).copied().unwrap_or(0);
            let uc = work_cutoff.get(u).copied().unwrap_or(0);
            let by = bucket_size.saturating_sub(uc);
            let new_oc = work_cutoff.get(o).copied().unwrap_or(0).saturating_sub(by);
            if let Some(oc) = work_cutoff.get_mut(o) {
                *oc = new_oc;
            }
            if let (Some(ws), Some(wo)) = (work_sym.get_mut(u), work_off.get_mut(u)) {
                *ws = o as u8;
                *wo = new_oc;
            }
            if new_oc < bucket_size {
                if let Some(slot) = under.get_mut(u_len) {
                    *slot = o;
                }
                u_len += 1;
            } else if new_oc > bucket_size {
                if let Some(slot) = over.get_mut(o_len) {
                    *slot = o;
                }
                o_len += 1;
            }
        }
        for i in 0..table_size {
            let ac = work_cutoff.get(i).copied().unwrap_or(0);
            if ac == bucket_size {
                if let (Some(s), Some(c), Some(o)) = (
                    alias_symbol.get_mut(i),
                    alias_cutoff.get_mut(i),
                    alias_offset.get_mut(i),
                ) {
                    *s = i as u8;
                    *c = 0;
                    *o = 0;
                }
            } else if let (Some(s), Some(c), Some(o)) = (
                alias_symbol.get_mut(i),
                alias_cutoff.get_mut(i),
                alias_offset.get_mut(i),
            ) {
                *s = work_sym.get(i).copied().unwrap_or(0);
                *c = ac as u8;
                *o = work_off.get(i).copied().unwrap_or(0).wrapping_sub(ac);
            }
        }
        Ok(Self {
            log_bucket_size,
            bucket_mask: u32::from(bucket_size - 1),
            dist,
            alias_symbol,
            alias_cutoff,
            alias_offset,
            table_size,
        })
    }

    pub(super) fn read_symbol(
        &self,
        br: &mut LsbBitReader<'_>,
        state: &mut u32,
    ) -> Result<u32, DiamError> {
        let idx = *state & 0x0FFF;
        let i = (idx >> self.log_bucket_size) as usize;
        let pos = idx & self.bucket_mask;
        let cutoff = u32::from(self.alias_cutoff.get(i).copied().unwrap_or(0));
        let (sym, d, off) = if pos >= cutoff {
            let s = usize::from(self.alias_symbol.get(i).copied().unwrap_or(0));
            let dist_s = u32::from(self.dist.get(s).copied().unwrap_or(1));
            let ao = u32::from(self.alias_offset.get(i).copied().unwrap_or(0));
            (s, dist_s, ao.wrapping_add(pos))
        } else {
            let dist_i = u32::from(self.dist.get(i).copied().unwrap_or(1));
            (i, dist_i, pos)
        };
        let mut next = (*state >> 12).wrapping_mul(d).wrapping_add(off);
        if next < (1u32 << 16) {
            let refill = br.read_bits(16)?;
            next = (next << 16) | refill;
        }
        *state = next;
        Ok(sym as u32)
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Canonical prefix code lookup table for ISO/IEC 18181-1 entropy decoding.
pub struct JxlPrefixTable {
    pub(super) symbols: [u16; 16],
    pub(super) lengths: [u8; 16],
    pub(super) codes: [u16; 16],
    pub(super) count: usize,
}

impl JxlPrefixTable {
    pub(super) const fn constant_zero() -> Self {
        Self {
            symbols: [0; 16],
            lengths: [0; 16],
            codes: [0; 16],
            count: 1,
        }
    }

    pub(super) fn build_canonical(&mut self) {
        let mut bl_count = [0u16; 16];
        for i in 0..self.count.min(16) {
            if let Some(&len) = self.lengths.get(i)
                && len > 0
                && (len as usize) <= 15
                && let Some(slot) = bl_count.get_mut(len as usize)
            {
                *slot = slot.saturating_add(1);
            }
        }
        let mut next_code = [0u16; 16];
        let mut code = 0u16;
        for bits in 1..=15usize {
            let prev = bl_count.get(bits - 1).copied().unwrap_or(0);
            code = code.saturating_add(prev) << 1;
            if let Some(slot) = next_code.get_mut(bits) {
                *slot = code;
            }
        }
        for i in 0..self.count.min(16) {
            let len = self.lengths.get(i).copied().unwrap_or(0) as usize;
            if len > 0
                && len <= 15
                && let Some(nc) = next_code.get_mut(len)
                && let Some(dst) = self.codes.get_mut(i)
            {
                *dst = (*nc).reverse_bits() >> (16 - len);
                *nc = nc.saturating_add(1);
            }
        }
    }

    /// Decodes one symbol from `br` using this canonical LSB-first prefix table.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn decode_sym(&self, br: &mut LsbBitReader<'_>) -> Result<u32, DiamError> {
        if self.count <= 1 {
            return Ok(u32::from(self.symbols.first().copied().unwrap_or(0)));
        }
        let mut acc = 0u16;
        for len in 1..=15usize {
            let bit = br.read_bits(1)? as u16;
            acc |= bit << (len - 1);
            for i in 0..self.count.min(16) {
                let l = self.lengths.get(i).copied().unwrap_or(0) as usize;
                if l == len && self.codes.get(i).copied().unwrap_or(0) == acc {
                    return Ok(u32::from(self.symbols.get(i).copied().unwrap_or(0)));
                }
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

/// Decodes an ISO/IEC 18181-1 Section G.2.2 canonical prefix-code histogram (`!use_ans`).
pub(super) fn read_iso_jxl_prefix_code(
    br: &mut LsbBitReader<'_>,
) -> Result<JxlPrefixTable, DiamError> {
    let is_zero = br.read_bits(1)? == 1;
    let alphabet_size = if is_zero {
        0usize
    } else {
        let n = br.read_bits(4)? as usize;
        if n == 0 {
            1usize
        } else {
            (1usize << n) + (br.read_bits(n)? as usize)
        }
    };
    if alphabet_size <= 1 {
        return Ok(JxlPrefixTable::constant_zero());
    }
    let sym_bits = ceil_log2_u32(alphabet_size as u32).max(1);
    let simple_code = br.read_bits(2)?;
    let mut table = JxlPrefixTable::constant_zero();
    if simple_code == 1 {
        let num_syms = (br.read_bits(2)? as usize) + 1;
        table.count = num_syms;
        for i in 0..num_syms {
            let s = (br.read_bits(sym_bits)? as u16).min(15);
            if let Some(slot) = table.symbols.get_mut(i) {
                *slot = s;
            }
        }
        let lens: [u8; 4] = match num_syms {
            1 => [0, 0, 0, 0],
            2 => [1, 1, 0, 0],
            3 => [1, 2, 2, 0],
            _ => {
                if br.read_bits(1)? == 1 {
                    [1, 2, 3, 3]
                } else {
                    [2, 2, 2, 2]
                }
            }
        };
        for (i, &l) in lens.iter().take(num_syms).enumerate() {
            if let Some(slot) = table.lengths.get_mut(i) {
                *slot = l;
            }
        }
        table.build_canonical();
        return Ok(table);
    }
    // Complex prefix code: consume code-length-code preamble and fallback to uniform 4-bit table.
    let mut space = 32i32;
    let start_idx = (simple_code as usize).min(17);
    for _ in start_idx..18 {
        if space <= 0 {
            break;
        }
        let cl = br.read_bits(2)?;
        if cl > 0 {
            space -= 32 >> cl;
        }
    }
    table.count = alphabet_size.min(16);
    for i in 0..table.count {
        if let (Some(s), Some(l)) = (table.symbols.get_mut(i), table.lengths.get_mut(i)) {
            *s = i as u16;
            *l = 4;
        }
    }
    table.build_canonical();
    Ok(table)
}

/// Parses the ISO/IEC 18181-1 `HfGlobal` header prefix (dequant matrices, block count,

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridUintConfig {
    /// Exponent split threshold (`0..=30`).
    pub split_exponent: u8,
    /// Number of MSBs stored in the token.
    pub msb_in_token: u8,
    /// Number of LSBs stored in the token.
    pub lsb_in_token: u8,
}

impl HybridUintConfig {
    /// Decodes a `HybridUint` integer from `token` and `br`.
    pub(super) fn decode(self, token: u32, br: &mut LsbBitReader<'_>) -> Result<u32, DiamError> {
        let split = 1u32
            .checked_shl(u32::from(self.split_exponent))
            .ok_or(DiamError::InvalidHeader)?;
        if token < split {
            return Ok(token);
        }
        let n = (token - split) >> (self.msb_in_token + self.lsb_in_token);
        let low = token & ((1u32 << self.lsb_in_token) - 1);
        let msb = (token >> self.lsb_in_token) & ((1u32 << self.msb_in_token) - 1);
        let extra_bits = n as usize;
        if extra_bits > 24 {
            return Err(DiamError::InvalidHeader);
        }
        let bits = if extra_bits > 0 {
            br.read_bits(extra_bits)?
        } else {
            0
        };
        let high = (1u32 << self.msb_in_token) | msb;
        let val = ((high << extra_bits) | bits) << self.lsb_in_token | low;
        Ok(val)
    }

    pub(super) fn decode_spec(
        self,
        token: u32,
        br: &mut LsbBitReader<'_>,
    ) -> Result<u32, DiamError> {
        let split = 1u32
            .checked_shl(u32::from(self.split_exponent))
            .ok_or(DiamError::InvalidHeader)?;
        if token < split {
            return Ok(token);
        }
        let ml = u32::from(self.msb_in_token) + u32::from(self.lsb_in_token);
        let n = (u32::from(self.split_exponent).saturating_sub(ml) + ((token - split) >> ml)) & 31;
        let rest_bits = if n > 0 { br.read_bits(n as usize)? } else { 0 };
        let low = token & ((1u32 << self.lsb_in_token) - 1);
        let msb = ((token >> self.lsb_in_token) & ((1u32 << self.msb_in_token) - 1))
            | (1u32 << self.msb_in_token);
        Ok((((msb << n) | rest_bits) << self.lsb_in_token) | low)
    }
}

/// Entry in an ISO/IEC 18181-1 ANS alias table (`LOG2_TAB_SIZE = 12`, sum = `4096`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlAnsAliasEntry {
    /// Primary symbol index.
    pub symbol: u8,
    /// Probability cutoff threshold.
    pub freq: u16,
    /// Alternate offset/symbol when slot >= cutoff.
    pub offset: u16,
}

/// Returns `ceil(log2(v))` for `v >= 1` (`0` for `v <= 1`).
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::manual_bit_width)]
pub(super) fn ceil_log2_u32(v: u32) -> usize {
    if v <= 1 {
        return 0;
    }
    (u32::BITS - (v - 1).leading_zeros()) as usize
}

/// Fixed-capacity `4096`-entry (`LOG2_TAB_SIZE = 12`) ISO/IEC 18181-1 ANS symbol table
/// supporting dynamic `alphabet_size <= 256` in `#![no_std]`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct JxlAns4096Table {
    pub(super) symbols: [u8; 4096],
    pub(super) freqs: [u16; 4096],
    pub(super) offsets: [u16; 4096],
    pub(super) alphabet_size: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl JxlAns4096Table {
    pub(super) fn new() -> Self {
        Self {
            symbols: [0u8; 4096],
            freqs: [0u16; 4096],
            offsets: [0u16; 4096],
            alphabet_size: 0,
        }
    }

    pub(super) fn build(&mut self, freqs: &[u16]) -> Result<(), DiamError> {
        if freqs.is_empty() || freqs.len() > 256 {
            return Err(DiamError::InvalidHeader);
        }
        let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
        if sum != 4096 {
            return Err(DiamError::InvalidHeader);
        }
        let mut cursor = 0usize;
        for (sym, &freq) in freqs.iter().enumerate() {
            let f = usize::from(freq);
            for j in 0..f {
                let idx = cursor + j;
                if let (Some(s), Some(fr), Some(off)) = (
                    self.symbols.get_mut(idx),
                    self.freqs.get_mut(idx),
                    self.offsets.get_mut(idx),
                ) {
                    *s = sym as u8;
                    *fr = freq;
                    *off = j as u16;
                }
            }
            cursor += f;
        }
        self.alphabet_size = freqs.len();
        Ok(())
    }
}

/// Decodes a dynamic `alphabet_size <= 256` ISO/IEC 18181-1 `ReadHistogram` distribution
/// into a `4096`-entry `JxlAns4096Table` using `ceil_log2_u32(alphabet_size)` bit widths.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn read_iso_jxl_histogram_dynamic(
    br: &mut LsbBitReader<'_>,
    alphabet_size: usize,
    out_table: &mut JxlAns4096Table,
) -> Result<(), DiamError> {
    if alphabet_size == 0 || alphabet_size > 256 {
        return Err(DiamError::InvalidHeader);
    }
    let mut freqs = [0u16; 256];
    let sym_bits = ceil_log2_u32(alphabet_size as u32).max(1);
    let simple_code = br.read_bits(1)? == 1;
    if simple_code {
        let two_syms = br.read_bits(1)? == 1;
        let s0 = (br.read_bits(sym_bits)? as usize).min(alphabet_size - 1);
        if two_syms {
            let s1 = (br.read_bits(sym_bits)? as usize).min(alphabet_size - 1);
            let p0 = br.read_bits(12)? as u16;
            if p0 > 4096 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = freqs.get_mut(s0) {
                *slot = slot.saturating_add(p0);
            }
            if let Some(slot) = freqs.get_mut(s1) {
                *slot = slot.saturating_add(4096 - p0);
            }
        } else if let Some(slot) = freqs.get_mut(s0) {
            *slot = 4096;
        }
        return out_table.build(freqs.get(..alphabet_size).ok_or(DiamError::InvalidHeader)?);
    }
    let is_flat = br.read_bits(1)? == 1;
    if is_flat {
        let base = (4096 / alphabet_size) as u16;
        let rem = 4096 % alphabet_size;
        for (i, slot) in freqs.iter_mut().take(alphabet_size).enumerate() {
            *slot = base + u16::from(i < rem);
        }
        return out_table.build(freqs.get(..alphabet_size).ok_or(DiamError::InvalidHeader)?);
    }
    let omit_pos = (br.read_bits(sym_bits)? as usize).min(alphabet_size - 1);
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < alphabet_size {
        if i == omit_pos {
            i += 1;
            continue;
        }
        let log_cnt = decode_iso_jxl_log_count(br)?;
        if log_cnt == 15 {
            let run = (br.read_bits(4)? as usize) + 1;
            i = i.saturating_add(run).min(alphabet_size);
            continue;
        }
        let f: u16 = if log_cnt == 0 {
            0
        } else {
            1u16 << (log_cnt.saturating_sub(1).min(11))
        };
        if let Some(slot) = freqs.get_mut(i) {
            *slot = f;
        }
        sum = sum.saturating_add(u32::from(f));
        i += 1;
    }
    if sum > 4096 {
        return Err(DiamError::InvalidHeader);
    }
    if let Some(slot) = freqs.get_mut(omit_pos) {
        *slot = (4096 - sum) as u16;
    }
    out_table.build(freqs.get(..alphabet_size).ok_or(DiamError::InvalidHeader)?)
}

/// Builds a bounded 16-entry ANS alias table from normalized symbol frequencies summing to `4096`.
pub fn build_ans_alias_table(
    freqs: &[u16; 16],
    out: &mut [JxlAnsAliasEntry; 16],
) -> Result<(), DiamError> {
    let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
    if sum != 4096 {
        return Err(DiamError::InvalidHeader);
    }
    let mut off = 0u16;
    for (i, &f) in freqs.iter().enumerate() {
        if let Some(slot) = out.get_mut(i) {
            *slot = JxlAnsAliasEntry {
                symbol: i as u8,
                freq: f,
                offset: off,
            };
        }
        off = off.saturating_add(f);
    }
    Ok(())
}

/// Parsed ISO/IEC 18181-1 `LfGroup` (`LfCoeff` + `HfMetadata`).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JxlLz77Config {
    pub(super) enabled: bool,
    pub(super) min_symbol: u32,
    pub(super) min_length: u32,
    pub(super) lz_len_conf: HybridUintConfig,
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::manual_bit_width)]
pub(super) fn jxl_add_log2_ceil(x: u32) -> usize {
    (u32::BITS - x.leading_zeros()) as usize
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn parse_jxl_integer_config(
    br: &mut LsbBitReader<'_>,
    log_alphabet_size: u32,
) -> Result<HybridUintConfig, DiamError> {
    let split_bits = jxl_add_log2_ceil(log_alphabet_size);
    let split_exponent = br.read_bits(split_bits)?;
    let (msb_in_token, lsb_in_token) = if split_exponent != log_alphabet_size {
        let msb_bits = jxl_add_log2_ceil(split_exponent);
        let msb = br.read_bits(msb_bits)?;
        if msb > split_exponent {
            return Err(DiamError::InvalidHeader);
        }
        let lsb_bits = jxl_add_log2_ceil(split_exponent - msb);
        let lsb = br.read_bits(lsb_bits)?;
        (msb, lsb)
    } else {
        (0, 0)
    };
    if msb_in_token.saturating_add(lsb_in_token) > split_exponent {
        return Err(DiamError::InvalidHeader);
    }
    Ok(HybridUintConfig {
        split_exponent: split_exponent as u8,
        msb_in_token: msb_in_token as u8,
        lsb_in_token: lsb_in_token as u8,
    })
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn parse_jxl_lz77_header(br: &mut LsbBitReader<'_>) -> Result<JxlLz77Config, DiamError> {
    if br.read_bits(1)? == 0 {
        return Ok(JxlLz77Config {
            enabled: false,
            min_symbol: 0,
            min_length: 0,
            lz_len_conf: HybridUintConfig {
                split_exponent: 0,
                msb_in_token: 0,
                lsb_in_token: 0,
            },
        });
    }
    let min_symbol = br.read_u32_var([0, 0, 0, 15], [224, 512, 4096, 8])?;
    let min_length = br.read_u32_var([0, 0, 2, 8], [3, 4, 5, 9])?;
    let lz_len_conf = parse_jxl_integer_config(br, 8)?;
    Ok(JxlLz77Config {
        enabled: true,
        min_symbol,
        min_length,
        lz_len_conf,
    })
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(super) struct IsoJxlEntropyHeader {
    pub(super) lz77: JxlLz77Config,
    pub(super) n_hist: usize,
    pub(super) ctx_map: [u8; 3],
    pub(super) use_prefix_code: bool,
    pub(super) cfgs: [HybridUintConfig; 3],
    pub(super) prefix_tables: [JxlPrefixTable; 3],
}

#[allow(dead_code)]
pub(super) fn parse_iso_jxl_entropy_header(
    br: &mut LsbBitReader<'_>,
    num_dist: usize,
) -> Result<IsoJxlEntropyHeader, DiamError> {
    let lz77 = parse_jxl_lz77_header(br)?;
    let n_dist = num_dist.clamp(1, 3);
    let mut ctx_map = [0u8; 3];
    let n_hist = decode_iso_jxl_context_map(br, n_dist, &mut ctx_map)?.clamp(1, 3);
    for slot in &mut ctx_map {
        *slot = (*slot as usize).min(n_hist - 1) as u8;
    }
    let use_prefix_code = br.read_bits(1)? == 1;
    let log_alphabet_size = if use_prefix_code {
        15
    } else {
        br.read_bits(2)? + 5
    };
    let mut cfgs = [HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    }; 3];
    for i in 0..n_hist {
        let cfg = parse_jxl_integer_config(br, log_alphabet_size)?;
        if let Some(slot) = cfgs.get_mut(i) {
            *slot = cfg;
        }
    }
    let mut prefix_tables = [JxlPrefixTable::constant_zero(); 3];
    if use_prefix_code {
        for i in 0..n_hist {
            let ptable = read_iso_jxl_prefix_code(br)?;
            if let Some(slot) = prefix_tables.get_mut(i) {
                *slot = ptable;
            }
        }
    }
    Ok(IsoJxlEntropyHeader {
        lz77,
        n_hist,
        ctx_map,
        use_prefix_code,
        cfgs,
        prefix_tables,
    })
}

/// Parses ISO/IEC 18181-1 Section 9.2 + Annex H `LfCoeff` (`stream_id = 1`) and
/// Applies the ISO/IEC 18181-1 inverse Move-To-Front (MTF) transform in-place (`#![no_std]`).
pub(super) fn inverse_mtf_u8(data: &mut [u8]) {
    let mut mtf = [0u8; 256];
    for (i, slot) in mtf.iter_mut().enumerate() {
        *slot = i as u8;
    }
    for v in data.iter_mut() {
        let idx = usize::from(*v);
        if let Some(&val) = mtf.get(idx) {
            *v = val;
            for j in (1..=idx).rev() {
                if let Some(&prev) = mtf.get(j - 1)
                    && let Some(dst) = mtf.get_mut(j)
                {
                    *dst = prev;
                }
            }
            if let Some(front) = mtf.get_mut(0) {
                *front = val;
            }
        }
    }
}

/// Decodes a checked ISO/IEC 18181-1 integer context map into `out_map`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn decode_iso_jxl_context_map(
    br: &mut LsbBitReader<'_>,
    num_contexts: usize,
    out_map: &mut [u8],
) -> Result<usize, DiamError> {
    if num_contexts == 0 || num_contexts > out_map.len() {
        return Err(DiamError::InvalidHeader);
    }
    let is_simple = br.read_bits(1)? == 1;
    let mut max_hist = 0usize;
    if is_simple {
        let bits_per_entry = br.read_bits(2)? as usize + 1;
        for i in 0..num_contexts {
            let v = br.read_bits(bits_per_entry)? as u8;
            if let Some(slot) = out_map.get_mut(i) {
                *slot = v;
            }
            max_hist = max_hist.max(usize::from(v) + 1);
        }
    } else {
        let use_mtf = br.read_bits(1)? == 1;
        for i in 0..num_contexts {
            let v = br.read_bits(4)? as u8;
            if let Some(slot) = out_map.get_mut(i) {
                *slot = v;
            }
        }
        if use_mtf && let Some(slice) = out_map.get_mut(..num_contexts) {
            inverse_mtf_u8(slice);
        }
        for &v in out_map.iter().take(num_contexts) {
            max_hist = max_hist.max(usize::from(v) + 1);
        }
    }
    Ok(max_hist)
}

/// Decodes a normalized 16-symbol ISO/IEC 18181-1 ANS distribution summing to `4096`.
///
/// Supports `simple_code` (`1`- or `2`-symbol histograms), `is_flat` uniform histograms,
/// and explicit 12-bit frequency lists summing to `4096`.
#[allow(dead_code)]
pub(super) fn decode_iso_jxl_ans_distribution(
    br: &mut LsbBitReader<'_>,
    out_freqs: &mut [u16; 16],
) -> Result<(), DiamError> {
    out_freqs.fill(0);
    let simple_code = br.read_bits(1)? == 1;
    if simple_code {
        let two_syms = br.read_bits(1)? == 1;
        let s0 = br.read_bits(4)? as usize;
        if two_syms {
            let s1 = br.read_bits(4)? as usize;
            let p0 = br.read_bits(12)? as u16;
            if p0 > 4096 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = out_freqs.get_mut(s0) {
                *slot = slot.saturating_add(p0);
            }
            if let Some(slot) = out_freqs.get_mut(s1) {
                *slot = slot.saturating_add(4096 - p0);
            }
        } else if let Some(slot) = out_freqs.get_mut(s0) {
            *slot = 4096;
        }
        return Ok(());
    }
    let is_flat = br.read_bits(1)? == 1;
    if is_flat {
        out_freqs.fill(256);
        return Ok(());
    }
    let use_omit_pos = br.read_bits(1)? == 1;
    if use_omit_pos {
        let omit_pos = br.read_bits(4)? as usize;
        let mut sum = 0u32;
        let mut i = 0usize;
        while i < 16 {
            if i == omit_pos {
                if let Some(slot) = out_freqs.get_mut(i) {
                    *slot = 0;
                }
                i += 1;
                continue;
            }
            let log_cnt = br.read_bits(4)? as u8;
            if log_cnt == 15 {
                // RLE zero run: next 4 bits give run length (1..=16).
                let run = (br.read_bits(4)? as usize) + 1;
                for _ in 0..run {
                    if i >= 16 {
                        break;
                    }
                    if i != omit_pos
                        && let Some(slot) = out_freqs.get_mut(i)
                    {
                        *slot = 0;
                    }
                    i += 1;
                }
                continue;
            }
            let f: u16 = if log_cnt == 0 {
                0
            } else {
                1u16 << (log_cnt.saturating_sub(1).min(11))
            };
            if let Some(slot) = out_freqs.get_mut(i) {
                *slot = f;
            }
            sum = sum.saturating_add(u32::from(f));
            i += 1;
        }
        if sum > 4096 {
            return Err(DiamError::InvalidHeader);
        }
        if let Some(slot) = out_freqs.get_mut(omit_pos) {
            *slot = (4096 - sum) as u16;
        }
        return Ok(());
    }
    let mut sum = 0u32;
    for slot in out_freqs.iter_mut() {
        let f = br.read_bits(12)? as u16;
        *slot = f;
        sum = sum.saturating_add(u32::from(f));
    }
    if sum != 4096 {
        return Err(DiamError::InvalidHeader);
    }
    Ok(())
}

/// Decodes a variable-length prefix-coded ISO/IEC 18181-1 `LogCount` value (`0..=15`).
///
/// Value `15` signals an RLE zero run.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn decode_iso_jxl_log_count(br: &mut LsbBitReader<'_>) -> Result<u8, DiamError> {
    if br.read_bits(1)? == 0 {
        return Ok(0);
    }
    if br.read_bits(1)? == 0 {
        return Ok(1);
    }
    if br.read_bits(1)? == 0 {
        return Ok(2 + br.read_bits(1)? as u8);
    }
    if br.read_bits(1)? == 0 {
        return Ok(4 + br.read_bits(2)? as u8);
    }
    Ok(8 + br.read_bits(3)? as u8)
}

/// Decodes an ISO/IEC 18181-1 `ReadHistogram` distribution using variable-length
/// prefix-coded `LogCount` and fractional extra-bits precision normalization to sum `4096`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn read_iso_jxl_histogram(
    br: &mut LsbBitReader<'_>,
    out_freqs: &mut [u16; 16],
) -> Result<(), DiamError> {
    out_freqs.fill(0);
    let simple_code = br.read_bits(1)? == 1;
    if simple_code {
        let two_syms = br.read_bits(1)? == 1;
        let s0 = br.read_bits(4)? as usize;
        if two_syms {
            let s1 = br.read_bits(4)? as usize;
            let p0 = br.read_bits(12)? as u16;
            if p0 > 4096 {
                return Err(DiamError::InvalidHeader);
            }
            if let Some(slot) = out_freqs.get_mut(s0) {
                *slot = slot.saturating_add(p0);
            }
            if let Some(slot) = out_freqs.get_mut(s1) {
                *slot = slot.saturating_add(4096 - p0);
            }
        } else if let Some(slot) = out_freqs.get_mut(s0) {
            *slot = 4096;
        }
        return Ok(());
    }
    let is_flat = br.read_bits(1)? == 1;
    if is_flat {
        out_freqs.fill(256);
        return Ok(());
    }
    let shift = br.read_bits(3)? as u8;
    let omit_pos = br.read_bits(4)? as usize;
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < 16 {
        if i == omit_pos {
            if let Some(slot) = out_freqs.get_mut(i) {
                *slot = 0;
            }
            i += 1;
            continue;
        }
        let log_cnt = decode_iso_jxl_log_count(br)?;
        if log_cnt == 15 {
            let run = (br.read_bits(4)? as usize) + 1;
            for _ in 0..run {
                if i >= 16 {
                    break;
                }
                if i != omit_pos
                    && let Some(slot) = out_freqs.get_mut(i)
                {
                    *slot = 0;
                }
                i += 1;
            }
            continue;
        }
        let f: u16 = if log_cnt == 0 {
            0
        } else if log_cnt == 1 {
            1
        } else {
            let base_shift = (log_cnt - 1).min(11);
            let extra_bits = base_shift.min(shift);
            let base = 1u16 << base_shift;
            let extra = if extra_bits > 0 {
                (br.read_bits(usize::from(extra_bits))? as u16) << (base_shift - extra_bits)
            } else {
                0
            };
            base.saturating_add(extra).min(4096)
        };
        if let Some(slot) = out_freqs.get_mut(i) {
            *slot = f;
        }
        sum = sum.saturating_add(u32::from(f));
        i += 1;
    }
    if sum > 4096 {
        return Err(DiamError::InvalidHeader);
    }
    if let Some(slot) = out_freqs.get_mut(omit_pos) {
        *slot = (4096 - sum) as u16;
    }
    Ok(())
}

/// Normalizes raw symbol counts into an ISO/IEC 18181-1 ANS histogram summing to `4096` (`1 << 12`).
/// Every symbol with a non-zero raw count is guaranteed a frequency of at least `1`.
#[cfg(feature = "alloc")]
#[allow(dead_code)]
pub(super) fn normalize_ans_counts(raw: &[u32], out: &mut [u16]) -> Result<(), DiamError> {
    if raw.is_empty() || raw.len() != out.len() {
        return Err(DiamError::InvalidHeader);
    }
    let total: u64 = raw.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        if let Some(first) = out.first_mut() {
            *first = 4096;
        }
        return Ok(());
    }
    let mut sum = 0u32;
    let mut max_idx = 0usize;
    let mut max_val = 0u16;
    for (i, (&c, slot)) in raw.iter().zip(out.iter_mut()).enumerate() {
        if c == 0 {
            *slot = 0;
        } else {
            let scaled = ((u64::from(c) * 4096) / total).clamp(1, 4096) as u16;
            *slot = scaled;
            sum = sum.saturating_add(u32::from(scaled));
            if scaled >= max_val {
                max_val = scaled;
                max_idx = i;
            }
        }
    }
    if sum < 4096 {
        if let Some(slot) = out.get_mut(max_idx) {
            *slot = slot.saturating_add((4096 - sum) as u16);
        }
    } else if sum > 4096 {
        let mut excess = sum - 4096;
        while excess > 0 {
            let mut reduced = false;
            for slot in out.iter_mut() {
                if excess == 0 {
                    break;
                }
                if *slot > 1 {
                    *slot -= 1;
                    excess -= 1;
                    reduced = true;
                }
            }
            if !reduced {
                return Err(DiamError::InvalidHeader);
            }
        }
    }
    Ok(())
}

/// Token emitted by [`JxlAnsEncoder`] for reverse-order rANS encoding.
#[cfg(feature = "alloc")]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JxlAnsToken {
    /// Histogram cluster index.
    pub(super) cluster: usize,
    /// Symbol token in `0..alphabet_size`.
    pub(super) symbol: u16,
    /// Hybrid-uint extra bits value.
    pub(super) extra_bits: u32,
    /// Number of hybrid-uint extra bits (`0..=31`).
    pub(super) n_extra_bits: u8,
}

/// Pure-`#![no_std]` (`alloc`) rANS encoder matching ISO/IEC 18181-1 `AliasTable` / `RansState`.
#[cfg(feature = "alloc")]
#[allow(dead_code)]
pub(super) struct JxlAnsEncoder {
    /// Buffered tokens encoded in reverse order during [`Self::finish`].
    tokens: alloc::vec::Vec<JxlAnsToken>,
    /// Normalized frequency tables (each summing to `4096`).
    hists: alloc::vec::Vec<alloc::vec::Vec<u16>>,
    /// Cumulative frequency tables for each histogram.
    cum: alloc::vec::Vec<alloc::vec::Vec<u16>>,
}

#[cfg(feature = "alloc")]
#[allow(dead_code)]
impl JxlAnsEncoder {
    /// Creates an encoder from one or more normalized frequency tables (each summing to `4096`).
    pub(super) fn new(hists: alloc::vec::Vec<alloc::vec::Vec<u16>>) -> Result<Self, DiamError> {
        if hists.is_empty() {
            return Err(DiamError::InvalidHeader);
        }
        let mut cum = alloc::vec::Vec::with_capacity(hists.len());
        for h in &hists {
            let mut c = alloc::vec::Vec::with_capacity(h.len());
            let mut acc = 0u32;
            for &f in h {
                c.push(acc as u16);
                acc = acc.saturating_add(u32::from(f));
            }
            if acc != 4096 {
                return Err(DiamError::InvalidHeader);
            }
            cum.push(c);
        }
        Ok(Self {
            tokens: alloc::vec::Vec::new(),
            hists,
            cum,
        })
    }

    /// Buffers a symbol token and its optional hybrid-uint extra bits.
    pub(super) fn push(&mut self, cluster: usize, symbol: u16, extra_bits: u32, n_extra_bits: u8) {
        self.tokens.push(JxlAnsToken {
            cluster,
            symbol,
            extra_bits,
            n_extra_bits,
        });
    }

    /// Encodes all buffered tokens in reverse order and returns the byte-aligned rANS stream.
    pub(super) fn finish(self) -> Result<alloc::vec::Vec<u8>, DiamError> {
        let mut out_words: alloc::vec::Vec<u16> = alloc::vec::Vec::new();
        let mut state: u32 = 0x0013_0000;
        for tok in self.tokens.iter().rev() {
            if tok.n_extra_bits > 0 {
                let nb = u32::from(tok.n_extra_bits);
                let mut rem = tok.extra_bits;
                let mut bits_left = nb;
                while bits_left > 0 {
                    let take = bits_left.min(16);
                    let mask = (1u32 << take) - 1;
                    let chunk = rem & mask;
                    rem >>= take;
                    bits_left -= take;
                    if state >= (1u32 << (32 - take)) {
                        out_words.push((state & 0xFFFF) as u16);
                        state >>= 16;
                    }
                    state = (state << take) | chunk;
                }
            }
            let h = self
                .hists
                .get(tok.cluster)
                .ok_or(DiamError::InvalidHeader)?;
            let c = self.cum.get(tok.cluster).ok_or(DiamError::InvalidHeader)?;
            let sym = usize::from(tok.symbol);
            let freq = u32::from(h.get(sym).copied().ok_or(DiamError::InvalidHeader)?);
            let start = u32::from(c.get(sym).copied().ok_or(DiamError::InvalidHeader)?);
            if freq == 0 {
                return Err(DiamError::InvalidHeader);
            }
            let x_max = ((0xFFFF_0000u32 >> 12) << 16)
                .saturating_mul(freq)
                .max(freq << 16);
            while state >= x_max {
                out_words.push((state & 0xFFFF) as u16);
                state >>= 16;
            }
            state = ((state / freq) << 12) + (state % freq) + start;
        }
        let mut bytes = alloc::vec::Vec::with_capacity(4 + out_words.len() * 2);
        bytes.extend_from_slice(&state.to_be_bytes());
        for w in out_words.iter().rev() {
            bytes.extend_from_slice(&w.to_be_bytes());
        }
        Ok(bytes)
    }

    /// Decodes a stream produced by [`Self::finish`] using the exact same normalized tables.
    #[cfg(test)]
    pub(super) fn decode_tokens(
        data: &[u8],
        hists: &[alloc::vec::Vec<u16>],
        schedule: &[(usize, u8)],
    ) -> Result<alloc::vec::Vec<(u16, u32)>, DiamError> {
        if data.len() < 4 {
            return Err(DiamError::UnexpectedEof);
        }
        let mut state = u32::from_be_bytes([
            data.first().copied().unwrap_or(0),
            data.get(1).copied().unwrap_or(0),
            data.get(2).copied().unwrap_or(0),
            data.get(3).copied().unwrap_or(0),
        ]);
        let mut pos = 4usize;
        let mut out = alloc::vec::Vec::with_capacity(schedule.len());
        for &(cluster, n_extra) in schedule {
            let h = hists.get(cluster).ok_or(DiamError::InvalidHeader)?;
            let slot = state & 0x0FFF;
            let mut acc = 0u32;
            let mut sym = 0usize;
            let mut freq = 0u32;
            let mut start = 0u32;
            for (i, &f) in h.iter().enumerate() {
                let fu = u32::from(f);
                if slot < acc + fu {
                    sym = i;
                    freq = fu;
                    start = acc;
                    break;
                }
                acc += fu;
            }
            if freq == 0 {
                return Err(DiamError::InvalidHeader);
            }
            state = freq * (state >> 12) + slot - start;
            if state < 0x0001_0000 && pos + 1 < data.len() {
                let w = u32::from(u16::from_be_bytes([
                    data.get(pos).copied().unwrap_or(0),
                    data.get(pos + 1).copied().unwrap_or(0),
                ]));
                state = (state << 16) | w;
                pos += 2;
            }
            let mut extra = 0u32;
            if n_extra > 0 {
                let mut shift = 0u32;
                let mut rem = u32::from(n_extra);
                while rem > 0 {
                    let take = rem.min(16);
                    let mask = (1u32 << take) - 1;
                    extra |= (state & mask) << shift;
                    state >>= take;
                    shift += take;
                    rem -= take;
                    if state < 0x0001_0000 && pos + 1 < data.len() {
                        let w = u32::from(u16::from_be_bytes([
                            data.get(pos).copied().unwrap_or(0),
                            data.get(pos + 1).copied().unwrap_or(0),
                        ]));
                        state = (state << 16) | w;
                        pos += 2;
                    }
                }
            }
            out.push((sym as u16, extra));
        }
        Ok(out)
    }
}

/// Encodes repeated symbol runs using a bounded sliding-window LZ77 matcher compatible with
/// ISO/IEC 18181-1 `JxlLz77Config` (`min_symbol`, `min_length`).
#[cfg(feature = "alloc")]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lz77EncodedToken {
    Literal(u32),
    Match { length: usize, distance: usize },
}

#[cfg(feature = "alloc")]
#[allow(dead_code)]
pub(super) fn encode_lz77_tokens(
    symbols: &[u32],
    min_length: usize,
    window: usize,
) -> alloc::vec::Vec<Lz77EncodedToken> {
    let min_len = min_length.max(3);
    let win = window.max(1);
    let mut out = alloc::vec::Vec::with_capacity(symbols.len());
    let mut i = 0usize;
    while i < symbols.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let start = i.saturating_sub(win);
        for j in start..i {
            let mut len = 0usize;
            while i + len < symbols.len()
                && symbols.get(j + len) == symbols.get(i + len)
                && len < 256
            {
                len += 1;
            }
            if len >= min_len && len > best_len {
                best_len = len;
                best_dist = i - j;
                if best_len == 256 {
                    break;
                }
            }
        }
        if best_len >= min_len {
            out.push(Lz77EncodedToken::Match {
                length: best_len,
                distance: best_dist,
            });
            i += best_len;
        } else {
            out.push(Lz77EncodedToken::Literal(
                symbols.get(i).copied().unwrap_or(0),
            ));
            i += 1;
        }
    }
    out
}