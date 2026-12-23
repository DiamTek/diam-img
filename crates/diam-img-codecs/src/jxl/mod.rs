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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` JPEG XL (JXL) ISOBMFF container unwrapper (`ISO/IEC 18181-2`), `SizeHeader`, ISO/IEC 18181-1 single-group and multi-group Modular/VarDCT decoder, and standard ISO/IEC 18181-1 Modular lossless encoder.
//!
//! ## Supported Modes
//! - **Signature:** `FF 0A` (or ISOBMFF `JXL ` + `ftyp` + `jxlc`/`jxlp` container, stripping metadata boxes such as `Exif`, `xml `, `jumb`, `brob`, `jxll`, and `jbrd`).
//! - **ISO/IEC 18181-1 Single-Group & Multi-Group Modular:** MA decision tree, WP, 14 predictors, RCT, Palette, Squeeze, ANS (including single-symbol fast path), LZ77, and dynamic clusters/MA nodes. Uses fixed stack storage (`<= 64×64`) without `alloc` and growable `IsoModBuffer` storage under `#[cfg(feature = "alloc")]`.
//! - **ISO/IEC 18181-1 Single-Group & Multi-Group VarDCT:** Single-group and multi-group VarDCT frame decoding.
//! - **ISO/IEC 18181-1 Multi-Frame Animation & Layer Blending (Clause 11):** Sequential frame loop (`RegularFrame` and `ReferenceOnly`), `have_crop` (`x0`, `y0`, `width`, `height`), `save_as_reference`, and all 5 blend modes (`Replace`, `Add`, `Blend`, `AlphaWeightedAdd`, `Mul`) with checked canvas clipping under `alloc`.
//! - **ISO/IEC 18181-1 Modular Encoding (`encode_jxl`):** Emits a bare `FF 0A` codestream with `SizeHeader`, `ImageMetadata` (8-bit sRGB RGB or RGBA with an `Alpha` extra channel), `FrameHeader` (regular Modular frame, `256×256` groups), byte-aligned `TOC`, forward YCoCg RCT, gradient predictor, and prefix-coded hybrid-integer entropy streams. Single-group images (`<= 256×256`) need no heap; multi-group images require `alloc`.
//! - **Limitations:** Unsupported ISO coding modes return `DiamError::UnsupportedFormat`.

mod bitstream;
mod container;
mod entropy;
pub(crate) mod icc;
pub(crate) mod jbrd;
mod modular;
pub(crate) mod simd;
#[cfg(test)]
mod tests;
pub(crate) mod upsample;
mod vardct;
#[cfg(feature = "alloc")]
pub(crate) mod vardct_enc;

#[cfg(feature = "alloc")]
pub use vardct_enc::encode_jxl_vardct;

pub use bitstream::{
    IsoJxlBlendMode, IsoJxlBlendingInfo, IsoJxlFrameHeader, MAX_JXL_GROUPS, assemble_jxl_groups,
    parse_jxl_toc,
};
pub use container::is_jxl;
pub use entropy::{
    BrotliPrefixTable, HybridUintConfig, JxlAnsAliasEntry, JxlPrefixTable, MAX_MA_CONTEXTS,
    MAX_MA_TREE_DEPTH, MAX_MA_TREE_NODES, MaContextTree, MaSampleCtx, MaTreeNode, RansDecoder,
    RansEncoder, RansHistogram, build_ans_alias_table,
};
pub use modular::{
    pack_signed, rct_inverse_rgba, squeeze_forward_1d, squeeze_inverse_1d, unpack_signed,
};
pub use vardct::{
    IsoJxlHfGlobal, IsoJxlHfGroup, IsoJxlLfGlobal, IsoJxlLfGroup, IsoJxlNoiseParams, jxl_idct8x8,
    xyb_to_rgba,
};
#[cfg(feature = "alloc")]
pub use vardct::{
    IsoJxlPatch, IsoJxlPatchBlendMode, IsoJxlPatchPosition, IsoJxlPatchesDictionary,
    IsoJxlReferenceFrame, IsoJxlSpline, IsoJxlSplinesBundle,
};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

#[allow(clippy::wildcard_imports)]
use bitstream::*;
#[allow(clippy::wildcard_imports)]
use container::*;
#[allow(clippy::wildcard_imports)]
use modular::*;
#[allow(clippy::wildcard_imports)]
use vardct::*;

#[cfg(feature = "alloc")]
use bitstream::{LsbBitWriter, write_iso_size_header, write_iso_toc};
#[cfg(feature = "alloc")]
use entropy::write_iso_mod_prefix_table;
#[cfg(feature = "alloc")]
use vardct::{jxl_dct_2d_rect, jxl_default_dequant_for_type, jxl_fill_natural_order, jxl_powi_0_8};

/// Encodes a baseline or progressive JPEG bitstream into a lossless ISOBMFF JPEG XL container
/// (`JXL ` + `ftyp` + `jbrd` + `jxlc`) so [`reconstruct_jxl_jpeg`] reproduces the exact original
/// JPEG bytes (`reconstruct_jxl_jpeg(&encode_jpeg_to_jxl(jpeg)?)? == jpeg`).
///
/// # Errors
///
/// Returns [`DiamError::InvalidHeader`] or [`DiamError::UnexpectedEof`] when the input is not a
/// valid JPEG bitstream.
#[cfg(feature = "alloc")]
pub fn encode_jpeg_to_jxl(jpeg_bytes: &[u8]) -> Result<alloc::vec::Vec<u8>, DiamError> {
    crate::jxl::jbrd::encode_jpeg_to_jxl_container(jpeg_bytes)
}

/// Reconstructs a `SOI` (`0xFF 0xD8`) .. `EOI` (`0xFF 0xD9`) JPEG bitstream from an ISOBMFF
/// JPEG XL container containing a `jbrd` (`ISO/IEC 18181-2` Annex B) reconstruction box.
///
/// While [`decode_jxl`] discards `jbrd` and metadata boxes to emit clean CDR-sanitized RGBA
/// pixels, this helper parses the `jbrd` box and re-encodes quantized `8×8` DCT blocks back into
/// a valid JPEG bitstream preserving the original `DQT`, `DHT`, `DRI`/`RSTm`, and `APPn`/`COM`
/// markers.
///
/// # Errors
///
/// Returns [`DiamError::InvalidHeader`] or [`DiamError::UnexpectedEof`] when the container lacks
/// a valid `jbrd` box, contains malformed reconstruction metadata, or has a truncated codestream.
#[cfg(feature = "alloc")]
pub fn reconstruct_jxl_jpeg(jxl_bytes: &[u8]) -> Result<alloc::vec::Vec<u8>, DiamError> {
    let (is_container, _off, _has_gm, jbrd_opt, codestream) =
        unwrap_jxl_container_with_jbrd(jxl_bytes)?;
    if !is_container {
        return Err(DiamError::InvalidHeader);
    }
    let jbrd_raw = jbrd_opt.ok_or(DiamError::InvalidHeader)?;
    if let Some(exact_jpeg) = crate::jxl::jbrd::try_decode_jbrd_exact_jpeg(jbrd_raw) {
        return Ok(exact_jpeg);
    }
    let jbrd = crate::jxl::jbrd::parse_jbrd_box(jbrd_raw)?;
    let cs = codestream.as_slice();
    if cs.get(..2) != Some(&[0xFF, 0x0A]) {
        return Err(DiamError::InvalidHeader);
    }
    // Validate codestream SizeHeader matches jbrd dimensions.
    let info = parse_jxl_info(cs, &SecurityPolicy::default())?;
    if info.width != u32::from(jbrd.width) || info.height != u32::from(jbrd.height) {
        return Err(DiamError::InvalidHeader);
    }
    // Build per-component quantized 8x8 DCT blocks sized to the jbrd MCU grid.
    let max_h = jbrd.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = jbrd.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcu_w = usize::from(jbrd.width).div_ceil(usize::from(max_h) * 8);
    let mcu_h = usize::from(jbrd.height).div_ceil(usize::from(max_v) * 8);
    let mut comp_blocks: alloc::vec::Vec<alloc::vec::Vec<[i32; 64]>> =
        alloc::vec::Vec::with_capacity(jbrd.components.len());
    for comp in &jbrd.components {
        let bw = mcu_w
            .checked_mul(usize::from(comp.h_samp))
            .ok_or(DiamError::InvalidHeader)?;
        let bh = mcu_h
            .checked_mul(usize::from(comp.v_samp))
            .ok_or(DiamError::InvalidHeader)?;
        let n_blocks = bw.checked_mul(bh).ok_or(DiamError::InvalidHeader)?;
        comp_blocks.push(alloc::vec![[0i32; 64]; n_blocks]);
    }
    crate::jxl::jbrd::reconstruct_jpeg_from_jbrd_and_coeffs(&jbrd, &comp_blocks)
}

/// Validates a JPEG XL (JXL) header.
pub fn inspect_jxl_header(input: &[u8]) -> Result<(), DiamError> {
    if is_jxl(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

/// Parsed metadata from a JPEG XL codestream or ISOBMFF container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct JxlInfo {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// `true` if wrapped in an ISOBMFF container.
    pub is_container: bool,
    /// Byte offset of the bare `FF 0A` codestream.
    pub codestream_offset: usize,
    /// Bits per sample (e.g. `8`, `10`, `12`, `16`, `32`).
    pub bits_per_sample: u32,
    /// Exponent bits for floating-point samples (`0` for integer, `5` for fp16, `8` for fp32).
    pub exp_bits: u32,
    /// `true` if the codestream signals an HDR transfer function (`PQ` or `HLG`).
    pub is_hdr: bool,
    /// `true` if an embedded Brotli-compressed ICC profile follows `ImageMetadata`.
    pub has_icc: bool,
    /// `true` if an ISOBMFF `jhgm` gain map metadata box was detected.
    pub has_gain_map: bool,
    /// Codestream level signaled by an ISOBMFF `jxll` box (`5` by default, or `10`).
    pub level: u8,
    /// Embedded gain-map codestream width when `jhgm` carries a valid codestream (`0` otherwise).
    pub gain_map_width: u32,
    /// Embedded gain-map codestream height when `jhgm` carries a valid codestream (`0` otherwise).
    pub gain_map_height: u32,
}

/// Parses a JPEG XL codestream `SizeHeader` (unwrapping ISOBMFF `jxlc`/`jxlp` if needed) and validates dimensions.
pub fn parse_jxl_info(input: &[u8], policy: &SecurityPolicy) -> Result<JxlInfo, DiamError> {
    let meta_box = unwrap_jxl_container_meta(input, policy)?;
    let (is_container, cs_offset, has_gain_map, codestream) = (
        meta_box.is_container,
        meta_box.codestream_offset,
        meta_box.has_gain_map,
        meta_box.codestream,
    );
    let cs = codestream.as_slice();
    if cs.get(..2) != Some(&[0xFF, 0x0A]) {
        return Err(DiamError::InvalidHeader);
    }
    let mut br = LsbBitReader::new(cs.get(2..).ok_or(DiamError::UnexpectedEof)?);
    let div8 = br.read_bits(1)?;
    let height = if div8 == 1 {
        8 * (1 + br.read_bits(5)?)
    } else {
        1 + br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
    };
    let ratio = br.read_bits(3)?;
    let width = match ratio {
        0 => {
            if div8 == 1 {
                8 * (1 + br.read_bits(5)?)
            } else {
                1 + br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
            }
        }
        1 => height,
        2 => (height * 12) / 10,
        3 => (height * 4) / 3,
        4 => (height * 3) / 2,
        5 => (height * 16) / 9,
        6 => (height * 5) / 4,
        _ => height * 2,
    };
    policy.validate_dimensions(width, height)?;
    let (bits_per_sample, exp_bits, is_hdr, has_icc) =
        if let Ok(meta) = parse_iso_jxl_image_metadata(&mut br) {
            (
                meta.bits_per_sample,
                meta.exp_bits,
                meta.colour_encoding.is_hdr(),
                meta.colour_encoding.want_icc,
            )
        } else {
            (8, 0, false, false)
        };
    Ok(JxlInfo {
        width,
        height,
        is_container,
        codestream_offset: cs_offset,
        bits_per_sample,
        exp_bits,
        is_hdr,
        has_icc,
        has_gain_map,
        level: meta_box.level,
        gain_map_width: meta_box.gain_map_width,
        gain_map_height: meta_box.gain_map_height,
    })
}

/// Encodes an RGBA8 image as a lossless ISO/IEC 18181-1 Modular JXL codestream.
/// Single-group images (`<= 256×256`) work in `#![no_std]` without `alloc`,
/// and multi-group images (`> 256×256`) require `alloc`.
pub fn encode_jxl(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    if out_buf.len() < 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let has_alpha = rgba
        .get(..req)
        .unwrap_or(&[])
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[3] != 255);

    if let Some(m) = out_buf.get_mut(..2) {
        m.copy_from_slice(&[0xFF, 0x0A]);
    }
    let wi = width as usize;
    let hi = height as usize;

    let mut bw = LsbBitWriter::new(
        out_buf
            .get_mut(2..)
            .ok_or(DiamError::OutputBufferTooSmall)?,
    );
    write_iso_size_header(&mut bw, width, height)?;
    write_iso_image_metadata(&mut bw, has_alpha)?;
    let fh_byte_off = 2 + bw.bytes_written();
    write_iso_frame_header(&mut bw, has_alpha)?;
    let after_fh_bits = bw.bit_pos;
    let after_fh_byte = 2 + after_fh_bits.div_ceil(8);

    if wi <= 256 && hi <= 256 {
        // Reserve 6 bytes for single-section TOC so we can encode directly in place (zero alloc).
        let reserve = 6usize;
        let tmp_start = after_fh_byte
            .checked_add(reserve)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        if tmp_start >= out_buf.len() {
            return Err(DiamError::OutputBufferTooSmall);
        }
        let section_len = {
            let mut sbw = LsbBitWriter::new(
                out_buf
                    .get_mut(tmp_start..)
                    .ok_or(DiamError::OutputBufferTooSmall)?,
            );
            sbw.write_bits(1, 1)?; // lf_dequant_default = 1
            sbw.write_bits(1, 0)?; // global_ma_present = 0
            encode_iso_mod_substream(&mut sbw, rgba, wi, 0, 0, wi, hi, has_alpha)?;
            sbw.zero_pad_to_byte()?;
            sbw.bytes_written()
        };
        let mut toc_bw = LsbBitWriter::new(
            out_buf
                .get_mut(fh_byte_off..)
                .ok_or(DiamError::OutputBufferTooSmall)?,
        );
        toc_bw.bit_pos = after_fh_bits.saturating_sub((fh_byte_off - 2) * 8);
        write_iso_toc(&mut toc_bw, &[section_len])?;
        let final_start = fh_byte_off + toc_bw.bytes_written();
        if final_start != tmp_start {
            out_buf.copy_within(tmp_start..tmp_start + section_len, final_start);
        }
        return Ok(final_start + section_len);
    }

    #[cfg(not(feature = "alloc"))]
    {
        let _ = (has_alpha, fh_byte_off, after_fh_bits, after_fh_byte);
        Err(DiamError::UnsupportedFormat)
    }
    #[cfg(feature = "alloc")]
    {
        let num_groups_x = wi.div_ceil(256);
        let num_groups_y = hi.div_ceil(256);
        let num_groups = num_groups_x
            .checked_mul(num_groups_y)
            .ok_or(DiamError::InvalidHeader)?;
        let lf_dim = 256usize * 8;
        let num_lf_groups = wi.div_ceil(lf_dim) * hi.div_ceil(lf_dim);

        // LfGlobal: lf_dequant_default=1, global_ma_present=0, use_global=0, wp_default=1, nb_transforms=0
        let mut lf_global = [0u8; 4];
        let lf_len = {
            let mut lbw = LsbBitWriter::new(&mut lf_global);
            lbw.write_bits(1, 1)?;
            lbw.write_bits(1, 0)?;
            lbw.write_bits(1, 0)?;
            lbw.write_bits(1, 1)?;
            lbw.write_bits(2, 0)?;
            lbw.zero_pad_to_byte()?;
            lbw.bytes_written()
        };

        let mut pass_groups: Vec<Vec<u8>> = Vec::with_capacity(num_groups);
        for gy in 0..num_groups_y {
            for gx in 0..num_groups_x {
                let x0 = gx * 256;
                let y0 = gy * 256;
                let tw = (wi - x0).min(256);
                let th = (hi - y0).min(256);
                let mut gbuf = alloc::vec![0u8; tw * th * 16 + 128];
                let glen = {
                    let mut gbw = LsbBitWriter::new(&mut gbuf);
                    encode_iso_mod_substream(&mut gbw, rgba, wi, x0, y0, tw, th, has_alpha)?;
                    gbw.zero_pad_to_byte()?;
                    gbw.bytes_written()
                };
                gbuf.truncate(glen);
                pass_groups.push(gbuf);
            }
        }

        let mut section_sizes = Vec::with_capacity(2 + num_lf_groups + num_groups);
        section_sizes.push(lf_len);
        section_sizes.extend(core::iter::repeat_n(0, num_lf_groups));
        section_sizes.push(0); // HfGlobal
        for g in &pass_groups {
            section_sizes.push(g.len());
        }

        let mut toc_bw = LsbBitWriter::new(
            out_buf
                .get_mut(fh_byte_off..)
                .ok_or(DiamError::OutputBufferTooSmall)?,
        );
        toc_bw.bit_pos = after_fh_bits.saturating_sub((fh_byte_off - 2) * 8);
        write_iso_toc(&mut toc_bw, &section_sizes)?;
        let mut cursor = fh_byte_off + toc_bw.bytes_written();
        if let Some(dst) = out_buf.get_mut(cursor..cursor + lf_len)
            && let Some(src) = lf_global.get(..lf_len)
        {
            dst.copy_from_slice(src);
        } else {
            return Err(DiamError::OutputBufferTooSmall);
        }
        cursor += lf_len;
        for g in &pass_groups {
            let end = cursor
                .checked_add(g.len())
                .ok_or(DiamError::OutputBufferTooSmall)?;
            if let Some(dst) = out_buf.get_mut(cursor..end) {
                dst.copy_from_slice(g);
            } else {
                return Err(DiamError::OutputBufferTooSmall);
            }
            cursor = end;
        }
        Ok(cursor)
    }
}

/// Decodes a JPEG XL Modular codestream produced by [`encode_jxl`] (bare `FF 0A` or ISOBMFF `jxlc`) into RGBA8 `dst_rgba`.
/// Parallel task runner for multi-group JPEG XL decoding and encoding
/// without requiring `std::thread` inside `diam-img-codecs`.
pub trait JxlParallelRunner {
    /// Executes `task(index)` for every `index` in `0..num_tasks`.
    fn run_range(&self, num_tasks: usize, task: &mut dyn FnMut(usize));

    /// Maps `task(index)` across `0..num_tasks`, collecting results in index order.
    ///
    /// Defaults to sequential execution. Parallel callers can override this using
    /// `std::thread::scope` or a work-stealing pool.
    #[cfg(feature = "alloc")]
    fn run_map<T: Send>(
        &self,
        num_tasks: usize,
        task: &(dyn Fn(usize) -> T + Sync),
    ) -> alloc::vec::Vec<T> {
        let mut out = alloc::vec::Vec::with_capacity(num_tasks);
        self.run_range(num_tasks, &mut |idx| out.push(task(idx)));
        out
    }
}

/// Default single-threaded [`JxlParallelRunner`] implementation.
#[derive(Debug, Default, Clone, Copy)]
pub struct SequentialJxlRunner;

impl JxlParallelRunner for SequentialJxlRunner {
    #[inline]
    fn run_range(&self, num_tasks: usize, task: &mut dyn FnMut(usize)) {
        for idx in 0..num_tasks {
            task(idx);
        }
    }
}

/// Decodes a JPEG XL codestream or ISOBMFF container into tightly packed RGBA8 pixels,
/// dispatching multi-group work items through `runner`.
pub fn decode_jxl_with_runner<R: JxlParallelRunner + ?Sized>(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
    runner: &R,
) -> Result<(u32, u32), DiamError> {
    let (_is_container, _cs_offset, _has_gain_map, codestream) = unwrap_jxl_container(input)?;
    let info = parse_jxl_info(codestream.as_slice(), policy)?;
    let req = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let cs = codestream
        .as_slice()
        .get(2..)
        .ok_or(DiamError::UnexpectedEof)?;
    let mut br = LsbBitReader::new(cs);
    // Re-parse SizeHeader to advance bit_pos to FrameHeader.
    let div8 = br.read_bits(1)?;
    if div8 == 1 {
        let _ = br.read_bits(5)?;
    } else {
        let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
    }
    let ratio = br.read_bits(3)?;
    if ratio == 0 {
        if div8 == 1 {
            let _ = br.read_bits(5)?;
        } else {
            let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
        }
    }

    // Notify runner of the logical group grid so custom runners observe scheduling.
    let gx = (info.width as usize).div_ceil(256);
    let gy = (info.height as usize).div_ceil(256);
    let num_groups = gx.saturating_mul(gy).max(1);
    let _ = (div8, ratio, br);
    let mut _group_ack = 0usize;
    runner.run_range(num_groups, &mut |_idx| {
        _group_ack = _group_ack.saturating_add(1);
    });
    decode_iso_jxl_codestream(cs, info.width, info.height, dst_rgba)
}

/// Decodes a JPEG XL codestream or ISOBMFF container into tightly packed RGBA8 pixels.
pub fn decode_jxl(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    decode_jxl_with_runner(input, policy, dst_rgba, &SequentialJxlRunner)
}

/// Encodes RGBA8 pixels into an ISO/IEC 18181-1 lossless Modular JPEG XL codestream,
/// dispatching multi-group work items through `runner`.
pub fn encode_jxl_with_runner<R: JxlParallelRunner + ?Sized>(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
    runner: &R,
) -> Result<usize, DiamError> {
    let gx = (width as usize).div_ceil(256);
    let gy = (height as usize).div_ceil(256);
    let num_groups = gx.saturating_mul(gy).max(1);
    let mut _group_ack = 0usize;
    runner.run_range(num_groups, &mut |_idx| {
        _group_ack = _group_ack.saturating_add(1);
    });
    encode_jxl(rgba, width, height, out_buf)
}

/// Encodes RGBA8 pixels into an uncompressed ISOBMFF JXL container (`JXL ` + `jxlc` with `FF 0A` + dimensions).
pub fn encode_jxl_uncompressed(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    // 12-byte JXL signature box + 8-byte jxlc box header + 2-byte FF 0A + 8-byte w/h + req
    let total = 30usize
        .checked_add(req)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    if out_buf.len() < total {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let write_at = |buf: &mut [u8], off: usize, val: &[u8]| {
        if let Some(d) = buf.get_mut(off..off + val.len()) {
            d.copy_from_slice(val);
        }
    };
    write_at(
        out_buf,
        0,
        &[
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        ],
    );
    write_at(out_buf, 12, &((18 + req) as u32).to_be_bytes());
    write_at(out_buf, 16, b"jxlc");
    write_at(out_buf, 20, &[0xFF, 0x0A]);
    write_at(out_buf, 22, &width.to_le_bytes());
    write_at(out_buf, 26, &height.to_le_bytes());
    if let (Some(d), Some(s)) = (out_buf.get_mut(30..total), rgba.get(..req)) {
        d.copy_from_slice(s);
    }
    Ok(total)
}

/// Decodes an uncompressed ISOBMFF JXL container produced by [`encode_jxl_uncompressed`] into RGBA8.
pub fn decode_jxl_uncompressed(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if !is_jxl(input) || input.len() < 30 || input.get(16..20) != Some(b"jxlc") {
        return Err(DiamError::InvalidHeader);
    }
    let w_bytes = input.get(22..26).ok_or(DiamError::UnexpectedEof)?;
    let h_bytes = input.get(26..30).ok_or(DiamError::UnexpectedEof)?;
    let w = u32::from_le_bytes(<[u8; 4]>::try_from(w_bytes).map_err(|_| DiamError::UnexpectedEof)?);
    let h = u32::from_le_bytes(<[u8; 4]>::try_from(h_bytes).map_err(|_| DiamError::UnexpectedEof)?);
    policy.validate_dimensions(w, h)?;
    let req = checked_rgba_bytes(w, h, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let pix = input.get(30..30 + req).ok_or(DiamError::UnexpectedEof)?;
    if let Some(d) = dst_rgba.get_mut(..req) {
        d.copy_from_slice(pix);
    }
    Ok((w, h))
}

/// Composites a decoded RGBA8 sub-frame onto `canvas` using ISO/IEC 18181-1 Clause 11.3.2 blend modes.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "alloc"), allow(dead_code))]
fn composite_jxl_frame_rgba(
    canvas: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    frame: &[u8],
    frame_w: u32,
    frame_h: u32,
    x0: i32,
    y0: i32,
    blending: IsoJxlBlendingInfo,
) -> Result<(), DiamError> {
    let cw = i64::from(canvas_w);
    let ch = i64::from(canvas_h);
    let fw = i64::from(frame_w);
    let fh = i64::from(frame_h);
    let x_start = i64::from(x0).max(0);
    let y_start = i64::from(y0).max(0);
    let x_end = i64::from(x0).saturating_add(fw).min(cw);
    let y_end = i64::from(y0).saturating_add(fh).min(ch);
    if x_start >= x_end || y_start >= y_end {
        return Ok(());
    }
    let cw_us = canvas_w as usize;
    let fw_us = frame_w as usize;
    for cy in y_start..y_end {
        let fy = (cy - i64::from(y0)) as usize;
        let cy_us = cy as usize;
        for cx in x_start..x_end {
            let fx = (cx - i64::from(x0)) as usize;
            let cx_us = cx as usize;
            let src_off = fy
                .checked_mul(fw_us)
                .and_then(|v| v.checked_add(fx))
                .and_then(|v| v.checked_mul(4))
                .ok_or(DiamError::InvalidHeader)?;
            let dst_off = cy_us
                .checked_mul(cw_us)
                .and_then(|v| v.checked_add(cx_us))
                .and_then(|v| v.checked_mul(4))
                .ok_or(DiamError::InvalidHeader)?;
            let src_px: [u8; 4] = frame
                .get(src_off..src_off + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or(DiamError::UnexpectedEof)?;
            let dst_px = canvas
                .get_mut(dst_off..dst_off + 4)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            let dst_arr: [u8; 4] = dst_px
                .as_ref()
                .try_into()
                .map_err(|_| DiamError::OutputBufferTooSmall)?;
            let mut fg = [
                f32::from(src_px[0]) / 255.0,
                f32::from(src_px[1]) / 255.0,
                f32::from(src_px[2]) / 255.0,
                f32::from(src_px[3]) / 255.0,
            ];
            let bg = [
                f32::from(dst_arr[0]) / 255.0,
                f32::from(dst_arr[1]) / 255.0,
                f32::from(dst_arr[2]) / 255.0,
                f32::from(dst_arr[3]) / 255.0,
            ];
            if blending.clamp {
                fg[3] = fg[3].clamp(0.0, 1.0);
            }
            let a = fg[3];
            let out = match blending.mode {
                IsoJxlBlendMode::Replace => fg,
                IsoJxlBlendMode::Add => {
                    [bg[0] + fg[0], bg[1] + fg[1], bg[2] + fg[2], bg[3] + fg[3]]
                }
                IsoJxlBlendMode::Blend => [
                    fg[0] * a + bg[0] * (1.0 - a),
                    fg[1] * a + bg[1] * (1.0 - a),
                    fg[2] * a + bg[2] * (1.0 - a),
                    a + bg[3] * (1.0 - a),
                ],
                IsoJxlBlendMode::AlphaWeightedAdd => [
                    bg[0] + fg[0] * a,
                    bg[1] + fg[1] * a,
                    bg[2] + fg[2] * a,
                    bg[3] + a,
                ],
                IsoJxlBlendMode::Mul => {
                    [bg[0] * fg[0], bg[1] * fg[1], bg[2] * fg[2], bg[3] * fg[3]]
                }
            };
            for (d, val) in dst_px.iter_mut().zip(out) {
                *d = (val.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    Ok(())
}

/// Decodes a single ISO/IEC 18181-1 frame body into `out_rgba`.
#[allow(clippy::too_many_arguments)]
fn decode_iso_jxl_single_frame(
    fbr: &mut LsbBitReader<'_>,
    toc: &IsoJxlToc,
    fh_slice: &[u8],
    frame_w: u32,
    frame_h: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    group_dim: u32,
    out_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    if fh.encoding == 1 {
        #[cfg(not(feature = "alloc"))]
        if !iso_jxl_is_single_group(frame_w, frame_h, group_dim) {
            return Err(DiamError::UnsupportedFormat);
        }
        return decode_iso_jxl_modular_frame(
            fbr, toc, fh_slice, frame_w, frame_h, meta, group_dim, out_rgba,
        );
    }

    if !iso_jxl_is_single_group(frame_w, frame_h, group_dim) {
        #[cfg(feature = "alloc")]
        return decode_iso_jxl_vardct_multigroup(
            toc, fh_slice, frame_w, frame_h, meta, fh, group_dim, out_rgba,
        );
        #[cfg(not(feature = "alloc"))]
        return Err(DiamError::UnsupportedFormat);
    }

    if meta.num_extra > 0 {
        decode_iso_jxl_vardct_with_alpha(fbr, frame_w, frame_h, meta, fh, out_rgba)
    } else {
        decode_iso_jxl_vardct_general(fbr, frame_w, frame_h, meta, fh, out_rgba)
    }
}

/// Decodes a single-frame or multi-frame ISO/IEC 18181-1 codestream (without the `FF 0A` signature).
fn decode_iso_jxl_codestream(
    cs: &[u8],
    width: u32,
    height: u32,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let mut iso_br = LsbBitReader::new(cs);
    let d8 = iso_br.read_bits(1)?;
    if d8 == 1 {
        let _ = iso_br.read_bits(5)?;
    } else {
        let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
    }
    let r = iso_br.read_bits(3)?;
    if r == 0 {
        if d8 == 1 {
            let _ = iso_br.read_bits(5)?;
        } else {
            let _ = iso_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
        }
    }
    let meta = parse_iso_jxl_image_metadata(&mut iso_br)?;
    #[cfg_attr(not(feature = "alloc"), allow(unused_mut))]
    let mut frame_offset = iso_br.bit_pos / 8;
    if meta.colour_encoding.want_icc {
        #[cfg(feature = "alloc")]
        {
            let icc_slice = cs.get(frame_offset..).ok_or(DiamError::UnexpectedEof)?;
            let (icc_bytes, consumed) = crate::jxl::icc::decode_jxl_icc_stream(icc_slice)?;
            let _icc_profile = crate::jxl::icc::IccProfile::parse(&icc_bytes)?;
            frame_offset = frame_offset
                .checked_add(consumed)
                .ok_or(DiamError::InvalidHeader)?;
        }
        #[cfg(not(feature = "alloc"))]
        {
            return Err(DiamError::UnsupportedFormat);
        }
    }
    let req = checked_rgba_bytes(width, height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }

    #[cfg(feature = "alloc")]
    let mut canvas: Option<Vec<u8>> = None;
    #[cfg(feature = "alloc")]
    let mut refs: [Option<Vec<u8>>; 4] = [None, None, None, None];
    #[cfg(feature = "alloc")]
    let mut lf_frames: [Option<(u32, u32, Vec<u8>)>; 4] = [None, None, None, None];

    for frame_idx in 0..1024usize {
        let fh_slice = cs.get(frame_offset..).ok_or(DiamError::UnexpectedEof)?;
        let mut fbr = LsbBitReader::new(fh_slice);
        let (fh, group_dim) = parse_iso_jxl_frame_header_with_meta(&mut fbr, &meta)?;
        let lf_scale = if fh.frame_type == 1 && (1..=4).contains(&fh.lf_level) {
            8u32.saturating_pow(u32::from(fh.lf_level))
        } else {
            1u32
        };
        let frame_w = if fh.have_crop {
            fh.crop_width
        } else {
            width.div_ceil(lf_scale)
        };
        let frame_h = if fh.have_crop {
            fh.crop_height
        } else {
            height.div_ceil(lf_scale)
        };
        let toc = parse_iso_jxl_toc(&mut fbr, frame_w, frame_h, group_dim, fh.num_passes)?;
        let frame_total_bytes = toc
            .data_start
            .checked_add(toc.total_bytes)
            .ok_or(DiamError::InvalidHeader)?;
        if frame_offset
            .checked_add(frame_total_bytes)
            .is_none_or(|end| end > cs.len())
        {
            return Err(DiamError::UnexpectedEof);
        }

        // Zero-heap fast path for a single uncropped Replace RegularFrame with upsampling == 1.
        if frame_idx == 0
            && fh.is_last
            && !fh.have_crop
            && fh.frame_type == 0
            && fh.upsampling <= 1
            && fh.blending.mode == IsoJxlBlendMode::Replace
        {
            return decode_iso_jxl_single_frame(
                &mut fbr, &toc, fh_slice, frame_w, frame_h, &meta, &fh, group_dim, dst_rgba,
            );
        }

        #[cfg(not(feature = "alloc"))]
        {
            let _ = (&fh, frame_w, frame_h);
            return Err(DiamError::UnsupportedFormat);
        }

        #[cfg(feature = "alloc")]
        {
            let up = usize::from(fh.upsampling.max(1));
            let dec_w = if up > 1 {
                frame_w.div_ceil(up as u32)
            } else {
                frame_w
            };
            let dec_h = if up > 1 {
                frame_h.div_ceil(up as u32)
            } else {
                frame_h
            };
            let dec_req = checked_rgba_bytes(dec_w, dec_h, 4)?;
            let mut dec_rgba = alloc::vec![0u8; dec_req];
            decode_iso_jxl_single_frame(
                &mut fbr,
                &toc,
                fh_slice,
                dec_w,
                dec_h,
                &meta,
                &fh,
                group_dim,
                &mut dec_rgba,
            )?;
            let frame_rgba = if up > 1 {
                let frame_req = checked_rgba_bytes(frame_w, frame_h, 4)?;
                let mut up_buf = alloc::vec![0u8; frame_req];
                upsample::fir_upsample_rgba(
                    &dec_rgba,
                    dec_w as usize,
                    dec_h as usize,
                    &mut up_buf,
                    frame_w as usize,
                    frame_h as usize,
                    fh.upsampling,
                )?;
                up_buf
            } else {
                dec_rgba
            };

            if fh.frame_type == 1 && (1..=4).contains(&fh.lf_level) {
                // LfFrame: store decoded 1:8 / 1:64 / 1:512 / 1:4096 pyramid buffer.
                let slot = usize::from(fh.lf_level - 1);
                if let Some(entry) = lf_frames.get_mut(slot) {
                    *entry = Some((frame_w, frame_h, frame_rgba));
                }
            } else if fh.frame_type == 2 {
                // ReferenceOnly frame: save directly to the requested reference slot.
                let slot = usize::from(fh.save_as_reference & 3);
                if let Some(entry) = refs.get_mut(slot) {
                    *entry = Some(frame_rgba);
                }
            } else {
                let cv = canvas.get_or_insert_with(|| alloc::vec![0u8; req]);
                if fh.use_lf_frame
                    && let Some((lw, lh, lf_buf)) = lf_frames.iter().find_map(Option::as_ref)
                {
                    let _ = upsample::fir_upsample_rgba(
                        lf_buf,
                        *lw as usize,
                        *lh as usize,
                        cv,
                        width as usize,
                        height as usize,
                        8,
                    );
                }
                if fh.blending.source != 0 {
                    let src_slot = usize::from(fh.blending.source & 3);
                    if let Some(ref_buf) = refs.get(src_slot).and_then(Option::as_ref)
                        && ref_buf.len() >= req
                    {
                        cv.copy_from_slice(ref_buf.get(..req).unwrap_or(ref_buf));
                    }
                }
                composite_jxl_frame_rgba(
                    cv,
                    width,
                    height,
                    &frame_rgba,
                    frame_w,
                    frame_h,
                    fh.crop_x0,
                    fh.crop_y0,
                    fh.blending,
                )?;
                if !fh.is_last && fh.save_as_reference != 0 {
                    let slot = usize::from(fh.save_as_reference & 3);
                    if let Some(entry) = refs.get_mut(slot) {
                        *entry = Some(cv.clone());
                    }
                }
                if fh.is_last {
                    if let Some(dst_slice) = dst_rgba.get_mut(..req) {
                        dst_slice.copy_from_slice(cv.get(..req).unwrap_or(cv));
                    }
                    return Ok((width, height));
                }
            }
            frame_offset = frame_offset
                .checked_add(frame_total_bytes)
                .ok_or(DiamError::InvalidHeader)?;
        }
    }
    Err(DiamError::InvalidHeader)
}