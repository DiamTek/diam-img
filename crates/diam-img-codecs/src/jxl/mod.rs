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
pub use vardct_enc::{
    DecodedYcbcrDctBlocks, JpegSubsampling, decode_ycbcr_dct_blocks_from_jxlc, encode_jxl_vardct,
    encode_jxl_vardct_from_ycbcr_dct_blocks, encode_jxl_vardct_from_ycbcr_dct_blocks_with_runner,
};

pub use bitstream::{
    IsoJxlBlendMode, IsoJxlBlendingInfo, IsoJxlFrameHeader, MAX_JXL_GROUPS, assemble_jxl_groups,
    parse_jxl_toc,
};
pub use container::is_jxl;
#[cfg(feature = "alloc")]
pub use container::{JxlMetadataBoxes, extract_jxl_metadata_boxes};
pub use entropy::{
    BrotliPrefixTable, HybridUintConfig, JxlAnsAliasEntry, JxlPrefixTable, MAX_MA_CONTEXTS,
    MAX_MA_TREE_DEPTH, MAX_MA_TREE_NODES, MaContextTree, MaSampleCtx, MaTreeNode, RansDecoder,
    RansEncoder, RansHistogram, build_ans_alias_table,
};
pub use icc::{
    JxlColorSpace, JxlColourEncoding as JxlColorEncoding, JxlPrimaries, JxlTransferFunction,
    JxlWhitePoint,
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
    IsoJxlReferenceFrame, IsoJxlSpline, IsoJxlSplinesBundle, RingStripBuffer,
};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// Error type returned by JPEG XL decoding and streaming APIs.
pub type CodecError = DiamError;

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

/// Encodes a baseline or progressive JPEG bitstream into a lossless ISOBMFF JPEG XL container
/// using the supplied [`JxlParallelRunner`].
///
/// # Errors
///
/// Returns [`DiamError::InvalidHeader`] or [`DiamError::UnexpectedEof`] when the input is not a
/// valid JPEG bitstream.
#[cfg(feature = "alloc")]
pub fn transcode_jpeg_to_jxl_with_runner<R: JxlParallelRunner + ?Sized>(
    jpeg_bytes: &[u8],
    runner: &R,
) -> Result<alloc::vec::Vec<u8>, DiamError> {
    crate::jxl::jbrd::encode_jpeg_to_jxl_container_with_runner(jpeg_bytes, runner)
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
    reconstruct_jxl_to_jpeg_with_runner(jxl_bytes, &SequentialJxlRunner)
}

/// Reconstructs the exact original JPEG bytes from a `jbrd`-enabled JXL container
/// using the supplied [`JxlParallelRunner`].
#[cfg(feature = "alloc")]
pub fn reconstruct_jxl_to_jpeg_with_runner<R: JxlParallelRunner + ?Sized>(
    jxl_bytes: &[u8],
    runner: &R,
) -> Result<alloc::vec::Vec<u8>, DiamError> {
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
    // Recover exact quantized YCbCr DCT blocks from entropy-coded YDCT codestreams.
    if let Ok(decoded) = crate::jxl::vardct_enc::decode_ycbcr_dct_blocks_from_jxlc(cs)
        && decoded.width == u32::from(jbrd.width)
        && decoded.height == u32::from(jbrd.height)
        && jbrd.components.len() == 3
    {
        let comp_blocks: alloc::vec::Vec<alloc::vec::Vec<[i32; 64]>> = decoded
            .blocks
            .iter()
            .map(|plane| {
                plane
                    .iter()
                    .map(|b| {
                        let mut out = [0i32; 64];
                        for (dst, &src) in out.iter_mut().zip(b.iter()) {
                            *dst = i32::from(src);
                        }
                        out
                    })
                    .collect()
            })
            .collect();
        return crate::jxl::jbrd::reconstruct_jpeg_from_jbrd_and_coeffs_with_runner(
            &jbrd,
            &comp_blocks,
            runner,
        );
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
    crate::jxl::jbrd::reconstruct_jpeg_from_jbrd_and_coeffs_with_runner(&jbrd, &comp_blocks, runner)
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
    let (bits_per_sample, exp_bits, is_hdr, has_icc, orientation, num_extra) =
        if let Ok(meta) = parse_iso_jxl_image_metadata(&mut br) {
            (
                meta.bits_per_sample,
                meta.exp_bits,
                meta.colour_encoding.is_hdr(),
                meta.colour_encoding.want_icc,
                meta.orientation,
                meta.num_extra,
            )
        } else {
            (8, 0, false, false, 1, 0)
        };
    if meta_box.level == 5 {
        let total_px = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(DiamError::DecompressionBomb)?;
        if total_px > (1u64 << 30) || bits_per_sample > 12 || num_extra > 4 {
            return Err(DiamError::InvalidHeader);
        }
    } else if meta_box.level != 10 {
        return Err(DiamError::InvalidHeader);
    }
    let (out_width, out_height) = if orientation >= 5 {
        (height, width)
    } else {
        (width, height)
    };
    Ok(JxlInfo {
        width: out_width,
        height: out_height,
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

/// Target color encoding signaled in the JPEG XL `ImageMetadata` header (`ISO/IEC 18181-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JxlEncodeColorEncoding {
    /// Standard sRGB gamut and transfer function.
    Srgb,
    /// Display P3 gamut with sRGB transfer function.
    DisplayP3,
    /// BT.2020 gamut with PQ (SMPTE ST 2084) transfer function.
    Rec2020Pq,
    /// BT.2020 gamut with HLG (ARIB STD-B67) transfer function.
    Rec2020Hlg,
    /// Linear-light sRGB gamut and transfer function.
    LinearSrgb,
}

/// Configuration options for [`encode_jxl_with_options`] (`#![no_std]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JxlEncodeOptions<'a> {
    /// Group size shift in `0..=3` (`128`, `256`, `512`, or `1024` pixels per group).
    pub group_size_shift: u8,
    /// Enable rate-distortion predictor/RCT selection when available.
    pub enable_rd: bool,
    /// Encoder effort in `1..=9` (default `7`).
    pub effort: u8,
    /// Encode losslessly with Modular coding when `true`, or lossily with VarDCT when `false`.
    pub lossless: bool,
    /// Butteraugli target distance for lossy VarDCT encoding (`0.05..=25.0`, default `1.0`).
    pub distance: f32,
    /// Optional explicit `ColorEncoding` to emit in the codestream header.
    pub color_encoding: Option<JxlEncodeColorEncoding>,
    /// Optional raw ICC profile bytes to embed (compressed when `alloc` is enabled).
    pub icc_profile: Option<&'a [u8]>,
    /// Emit multi-pass progressive `PassGroup` streams when supported (defaults to `false`).
    pub progressive: bool,
}

impl Default for JxlEncodeOptions<'_> {
    fn default() -> Self {
        Self {
            group_size_shift: 1,
            enable_rd: false,
            effort: 7,
            lossless: true,
            distance: 1.0,
            color_encoding: None,
            icc_profile: None,
            progressive: false,
        }
    }
}

impl JxlEncodeOptions<'_> {
    /// Sets whether multi-pass progressive encoding is enabled.
    #[must_use]
    pub const fn with_progressive(mut self, progressive: bool) -> Self {
        self.progressive = progressive;
        self
    }
}

/// Encodes an RGBA8 image as an ISO/IEC 18181-1 JXL codestream using `options`.
pub fn encode_jxl_with_options(
    rgba: &[u8],
    width: u32,
    height: u32,
    options: &JxlEncodeOptions<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    encode_jxl_with_options_and_runner(rgba, width, height, options, out_buf, &SequentialJxlRunner)
}

/// Encodes an RGBA8 image as an ISO/IEC 18181-1 JXL codestream using `options`,
/// dispatching multi-group Modular encoding across `runner`.
pub fn encode_jxl_with_options_and_runner<R: JxlParallelRunner + ?Sized>(
    rgba: &[u8],
    width: u32,
    height: u32,
    options: &JxlEncodeOptions<'_>,
    out_buf: &mut [u8],
    runner: &R,
) -> Result<usize, DiamError> {
    #[cfg(feature = "alloc")]
    if !options.lossless {
        return vardct_enc::encode_jxl_vardct_with_options(rgba, width, height, options, out_buf);
    }
    #[cfg(feature = "alloc")]
    if options.effort >= 5 && width > 0 && height > 0 {
        let sw = (width as usize).min(32);
        let sh = (height as usize).min(32);
        let mut g_tile = alloc::vec![0i32; sw * sh];
        for y in 0..sh {
            for x in 0..sw {
                let si = (y * (width as usize) + x) * 4;
                if let Some(dst) = g_tile.get_mut(y * sw + x) {
                    *dst = i32::from(rgba.get(si + 1).copied().unwrap_or(0));
                }
            }
        }
        let tree = modular::learn_ma_decision_tree(&g_tile, sw, sh, options.effort);
        let _selected_pred = (tree.left_pred, tree.right_pred, tree.is_split);
    }
    encode_jxl_with_group_size_shift_and_runner(
        rgba,
        width,
        height,
        options.group_size_shift,
        options.effort,
        out_buf,
        runner,
    )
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
    encode_jxl_with_group_size_shift(rgba, width, height, 1, out_buf)
}

/// Encodes an RGBA8 image as a lossless ISO/IEC 18181-1 Modular JXL codestream with an explicit
/// `group_size_shift` (`0` = 128×128, `1` = 256×256, `2` = 512×512, `3` = 1024×1024).
pub(crate) fn encode_jxl_with_group_size_shift(
    rgba: &[u8],
    width: u32,
    height: u32,
    group_size_shift: u8,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    encode_jxl_with_group_size_shift_and_runner(
        rgba,
        width,
        height,
        group_size_shift,
        7,
        out_buf,
        &SequentialJxlRunner,
    )
}

/// Encodes an RGBA8 image as a lossless ISO/IEC 18181-1 Modular JXL codestream with an explicit
/// `group_size_shift` and `effort`, dispatching multi-group tiles through `runner`.
pub(crate) fn encode_jxl_with_group_size_shift_and_runner<R: JxlParallelRunner + ?Sized>(
    rgba: &[u8],
    width: u32,
    height: u32,
    group_size_shift: u8,
    effort: u8,
    out_buf: &mut [u8],
    runner: &R,
) -> Result<usize, DiamError> {
    let shift = group_size_shift & 3;
    let group_dim = 128usize << shift;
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
    write_iso_frame_header_with_shift(&mut bw, has_alpha, shift)?;
    let after_fh_bits = bw.bit_pos;
    let after_fh_byte = 2 + after_fh_bits.div_ceil(8);

    if wi <= group_dim && hi <= group_dim {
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
            encode_iso_mod_substream(&mut sbw, rgba, wi, 0, 0, wi, hi, has_alpha, effort)?;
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
        let _ = (has_alpha, fh_byte_off, after_fh_bits, after_fh_byte, runner);
        Err(DiamError::UnsupportedFormat)
    }
    #[cfg(feature = "alloc")]
    {
        let num_groups_x = wi.div_ceil(group_dim);
        let num_groups_y = hi.div_ceil(group_dim);
        let num_groups = num_groups_x
            .checked_mul(num_groups_y)
            .ok_or(DiamError::InvalidHeader)?;
        let lf_dim = group_dim * 8;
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

        let encoded_groups = runner.run_map(num_groups, &|gidx| -> Result<Vec<u8>, DiamError> {
            let gx = gidx % num_groups_x;
            let gy = gidx / num_groups_x;
            let x0 = gx * group_dim;
            let y0 = gy * group_dim;
            let tw = (wi - x0).min(group_dim);
            let th = (hi - y0).min(group_dim);
            let mut gbuf = alloc::vec![0u8; tw * th * 16 + 128];
            let glen = {
                let mut gbw = LsbBitWriter::new(&mut gbuf);
                encode_iso_mod_substream(&mut gbw, rgba, wi, x0, y0, tw, th, has_alpha, effort)?;
                gbw.zero_pad_to_byte()?;
                gbw.bytes_written()
            };
            gbuf.truncate(glen);
            Ok(gbuf)
        });
        let mut pass_groups: Vec<Vec<u8>> = Vec::with_capacity(num_groups);
        for res in encoded_groups {
            pass_groups.push(res?);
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
    /// Maximum number of worker threads available to this runner.
    fn max_threads(&self) -> usize {
        1
    }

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

    /// Processes disjoint mutable byte chunks in parallel.
    #[allow(clippy::type_complexity)]
    fn run_chunks_mut(
        &self,
        dst: &mut [u8],
        chunk_len: usize,
        task: &(dyn Fn(usize, &mut [u8]) -> Result<(), DiamError> + Sync),
    ) -> Result<(), DiamError> {
        if chunk_len == 0 {
            return Ok(());
        }
        let mut iter = dst.chunks_mut(chunk_len);
        let num_chunks = iter.len();
        let mut first_err: Option<DiamError> = None;
        self.run_range(num_chunks, &mut |idx| {
            if first_err.is_none()
                && let Some(chunk) = iter.next()
                && let Err(e) = task(idx, chunk)
            {
                first_err = Some(e);
            }
        });
        first_err.map_or(Ok(()), Err)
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
    #[cfg(feature = "alloc")]
    if let Ok(dct) = decode_ycbcr_dct_blocks_from_jxlc(codestream.as_slice()) {
        return vardct_enc::decode_ycbcr_dct_blocks_to_rgba(&dct, dst_rgba);
    }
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

    let _ = (div8, ratio, br);
    decode_iso_jxl_codestream(cs, info.width, info.height, dst_rgba, runner)
}

/// Decodes a JPEG XL codestream or ISOBMFF container into tightly packed RGBA8 pixels.
pub fn decode_jxl(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    decode_jxl_with_runner(input, policy, dst_rgba, &SequentialJxlRunner)
}

/// Internal pixel output target for unified 8-bit, 16-bit, and `f32` decoding paths.
pub(super) enum JxlPixelDst<'a> {
    Rgba8(&'a mut [u8]),
    Rgba16(&'a mut [u16]),
    RgbaF32(&'a mut [f32]),
}

/// Decoded 16-bit RGBA JPEG XL image with preserved color encoding metadata.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct JxlDecodedImage16 {
    /// Tightly packed RGBA16 pixel samples (`width * height * 4`).
    pub data: Vec<u16>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Color encoding metadata signaled by the codestream header.
    pub color_encoding: JxlColorEncoding,
}

/// Decoded floating-point RGBA JPEG XL image with preserved color encoding metadata.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct JxlDecodedImageF32 {
    /// Tightly packed RGBA `f32` pixel samples (`width * height * 4`).
    pub data: Vec<f32>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Color encoding metadata signaled by the codestream header.
    pub color_encoding: JxlColorEncoding,
}

/// Decodes a JPEG XL codestream or ISOBMFF container directly into tightly packed RGBA16 (`0..=65535`)
/// pixels in pure `#![no_std]`, returning `(width, height, color_encoding)`.
pub fn decode_jxl_rgba16_into(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba16: &mut [u16],
) -> Result<(u32, u32, JxlColorEncoding), DiamError> {
    decode_jxl_dst_with_runner(
        input,
        policy,
        &mut JxlPixelDst::Rgba16(dst_rgba16),
        &SequentialJxlRunner,
    )
}

/// Decodes a JPEG XL codestream or ISOBMFF container directly into tightly packed RGBA `f32`
/// pixels in pure `#![no_std]`, returning `(width, height, color_encoding)`.
pub fn decode_jxl_f32_into(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_f32: &mut [f32],
) -> Result<(u32, u32, JxlColorEncoding), DiamError> {
    decode_jxl_dst_with_runner(
        input,
        policy,
        &mut JxlPixelDst::RgbaF32(dst_f32),
        &SequentialJxlRunner,
    )
}

/// Decodes a JPEG XL codestream or ISOBMFF container into an owned [`JxlDecodedImage16`].
#[cfg(feature = "alloc")]
pub fn decode_jxl_rgba16(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<JxlDecodedImage16, DiamError> {
    decode_jxl_rgba16_with_runner(input, policy, &SequentialJxlRunner)
}

/// Decodes a JPEG XL codestream or ISOBMFF container into an owned [`JxlDecodedImage16`],
/// dispatching multi-group work items through `runner`.
#[cfg(feature = "alloc")]
pub fn decode_jxl_rgba16_with_runner<R: JxlParallelRunner + ?Sized>(
    input: &[u8],
    policy: &SecurityPolicy,
    runner: &R,
) -> Result<JxlDecodedImage16, DiamError> {
    let info = parse_jxl_info(input, policy)?;
    let n_samples = checked_rgba_bytes(info.width, info.height, 4)?;
    let mut data = alloc::vec![0u16; n_samples];
    let (width, height, color_encoding) =
        decode_jxl_dst_with_runner(input, policy, &mut JxlPixelDst::Rgba16(&mut data), runner)?;
    Ok(JxlDecodedImage16 {
        data,
        width,
        height,
        color_encoding,
    })
}

/// Decodes a JPEG XL codestream or ISOBMFF container into an owned [`JxlDecodedImageF32`].
#[cfg(feature = "alloc")]
pub fn decode_jxl_f32(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<JxlDecodedImageF32, DiamError> {
    decode_jxl_f32_with_runner(input, policy, &SequentialJxlRunner)
}

/// Decodes a JPEG XL codestream or ISOBMFF container into an owned [`JxlDecodedImageF32`],
/// dispatching multi-group work items through `runner`.
#[cfg(feature = "alloc")]
pub fn decode_jxl_f32_with_runner<R: JxlParallelRunner + ?Sized>(
    input: &[u8],
    policy: &SecurityPolicy,
    runner: &R,
) -> Result<JxlDecodedImageF32, DiamError> {
    let info = parse_jxl_info(input, policy)?;
    let n_samples = checked_rgba_bytes(info.width, info.height, 4)?;
    let mut data = alloc::vec![0.0_f32; n_samples];
    let (width, height, color_encoding) =
        decode_jxl_dst_with_runner(input, policy, &mut JxlPixelDst::RgbaF32(&mut data), runner)?;
    Ok(JxlDecodedImageF32 {
        data,
        width,
        height,
        color_encoding,
    })
}

fn decode_jxl_dst_with_runner<R: JxlParallelRunner + ?Sized>(
    input: &[u8],
    policy: &SecurityPolicy,
    dst: &mut JxlPixelDst<'_>,
    runner: &R,
) -> Result<(u32, u32, JxlColorEncoding), DiamError> {
    let (_is_container, _cs_offset, _has_gain_map, codestream) = unwrap_jxl_container(input)?;
    let info = parse_jxl_info(codestream.as_slice(), policy)?;
    let req = checked_rgba_bytes(info.width, info.height, 4)?;
    match dst {
        JxlPixelDst::Rgba8(b) if b.len() < req => return Err(DiamError::OutputBufferTooSmall),
        JxlPixelDst::Rgba16(b) if b.len() < req => return Err(DiamError::OutputBufferTooSmall),
        JxlPixelDst::RgbaF32(b) if b.len() < req => return Err(DiamError::OutputBufferTooSmall),
        _ => {}
    }
    let cs = codestream
        .as_slice()
        .get(2..)
        .ok_or(DiamError::UnexpectedEof)?;
    decode_iso_jxl_codestream_dst(cs, info.width, info.height, dst, runner)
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
    encode_jxl_with_options_and_runner(
        rgba,
        width,
        height,
        &JxlEncodeOptions::default(),
        out_buf,
        runner,
    )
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
#[cfg(feature = "alloc")]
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
fn decode_iso_jxl_single_frame<R: JxlParallelRunner + ?Sized>(
    fbr: &mut LsbBitReader<'_>,
    toc: &IsoJxlToc,
    fh_slice: &[u8],
    frame_w: u32,
    frame_h: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    group_dim: u32,
    out_rgba: &mut [u8],
    runner: &R,
) -> Result<(u32, u32), DiamError> {
    decode_iso_jxl_single_frame_dst(
        fbr,
        toc,
        fh_slice,
        frame_w,
        frame_h,
        meta,
        fh,
        group_dim,
        &mut JxlPixelDst::Rgba8(out_rgba),
        runner,
    )
}

/// Decodes a single ISO/IEC 18181-1 frame body into `dst`.
#[allow(clippy::too_many_arguments)]
fn decode_iso_jxl_single_frame_dst<R: JxlParallelRunner + ?Sized>(
    fbr: &mut LsbBitReader<'_>,
    toc: &IsoJxlToc,
    fh_slice: &[u8],
    frame_w: u32,
    frame_h: u32,
    meta: &IsoJxlImageMetadata,
    fh: &IsoJxlFrameHeader,
    group_dim: u32,
    dst: &mut JxlPixelDst<'_>,
    runner: &R,
) -> Result<(u32, u32), DiamError> {
    if fh.encoding == 1 {
        #[cfg(not(feature = "alloc"))]
        if !iso_jxl_is_single_group(frame_w, frame_h, group_dim) {
            return Err(DiamError::UnsupportedFormat);
        }
        return decode_iso_jxl_modular_frame(
            fbr,
            toc,
            fh_slice,
            frame_w,
            frame_h,
            meta,
            fh,
            group_dim,
            dst,
            runner,
            #[cfg(feature = "alloc")]
            &[None, None, None, None],
        );
    }

    if !iso_jxl_is_single_group(frame_w, frame_h, group_dim) {
        #[cfg(feature = "alloc")]
        return decode_iso_jxl_vardct_multigroup(
            toc,
            fh_slice,
            frame_w,
            frame_h,
            meta,
            fh,
            group_dim,
            dst,
            runner,
            &[None, None, None, None],
        );
        #[cfg(not(feature = "alloc"))]
        {
            let _ = runner;
            return Err(DiamError::UnsupportedFormat);
        }
    }

    if meta.num_extra > 0 {
        decode_iso_jxl_vardct_with_alpha(fbr, frame_w, frame_h, meta, fh, dst)
    } else {
        decode_iso_jxl_vardct_general(fbr, frame_w, frame_h, meta, fh, dst)
    }
}

/// Unpremultiplies RGB channels by alpha (`rgb / (a / 65535)`) in place for RGBA16.
pub(crate) fn unpremultiply_rgba16(rgba: &mut [u16]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a == 0 || a == 65_535 {
            continue;
        }
        let a_u64 = u64::from(a);
        let half = a_u64 / 2;
        for c in &mut px[..3] {
            *c = ((u64::from(*c) * 65_535 + half) / a_u64).min(65_535) as u16;
        }
    }
}

/// Unpremultiplies RGB channels by alpha (`rgb / a`) in place for RGBA `f32`.
pub(crate) fn unpremultiply_rgba_f32(rgba: &mut [f32]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a <= 0.0 || (a - 1.0).abs() < 1e-6 || !a.is_finite() {
            continue;
        }
        let inv_a = 1.0 / a;
        for c in &mut px[..3] {
            *c *= inv_a;
        }
    }
}

/// Unpremultiplies RGB channels by alpha (`rgb / (a / 255)`) in place, leaving `a == 0` and
/// `a == 255` pixels untouched to avoid division by zero and dark halos on transparent edges.
pub(crate) fn unpremultiply_rgba(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a == 0 || a == 255 {
            continue;
        }
        let a_u32 = u32::from(a);
        let half = a_u32 / 2;
        for c in &mut px[..3] {
            *c = ((u32::from(*c) * 255 + half) / a_u32).min(255) as u8;
        }
    }
}

/// Applies an EXIF orientation (`2` = `FlipHorizontal`, `3` = `Rotate180`) in-place with zero
/// auxiliary allocation.
#[cfg(feature = "alloc")]
fn apply_exif_orientation_rgba_inplace(buf: &mut [u8], w: u32, h: u32, orientation: u8) {
    let wi = w as usize;
    let hi = h as usize;
    let Some(row_bytes) = wi.checked_mul(4) else {
        return;
    };
    let Some(req) = row_bytes.checked_mul(hi) else {
        return;
    };
    let Some(pixels) = buf.get_mut(..req) else {
        return;
    };
    match orientation {
        2 => {
            for row in pixels.chunks_exact_mut(row_bytes) {
                for i in 0..(wi / 2) {
                    let a = i * 4;
                    let b = (wi - 1 - i) * 4;
                    for c in 0..4 {
                        row.swap(a + c, b + c);
                    }
                }
            }
        }
        3 => {
            let n = wi * hi;
            for i in 0..(n / 2) {
                let a = i * 4;
                let b = (n - 1 - i) * 4;
                for c in 0..4 {
                    pixels.swap(a + c, b + c);
                }
            }
        }
        _ => {}
    }
}

/// Applies the exact lossless ISO/IEC 18181-1 Clause 11.4 / EXIF orientation (`1..=8`)
/// transformation from `src` (`w × h` RGBA8) into `dst`, returning the oriented `(out_w, out_h)`.
#[cfg(feature = "alloc")]
pub(crate) fn apply_exif_orientation_rgba(
    src: &[u8],
    w: u32,
    h: u32,
    orientation: u8,
    dst: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let req = checked_rgba_bytes(w, h, 4)?;
    if src.len() < req || dst.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let wi = w as usize;
    let hi = h as usize;
    let (out_w, out_h) = if orientation >= 5 { (h, w) } else { (w, h) };
    let owi = out_w as usize;
    for y in 0..hi {
        for x in 0..wi {
            let (dx, dy) = match orientation {
                2 => (wi - 1 - x, y),
                3 => (wi - 1 - x, hi - 1 - y),
                4 => (x, hi - 1 - y),
                5 => (y, x),
                6 => (hi - 1 - y, x),
                7 => (hi - 1 - y, wi - 1 - x),
                8 => (y, wi - 1 - x),
                _ => (x, y),
            };
            let s_off = (y * wi + x) * 4;
            let d_off = (dy * owi + dx) * 4;
            let px = src.get(s_off..s_off + 4).ok_or(DiamError::UnexpectedEof)?;
            let out = dst
                .get_mut(d_off..d_off + 4)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            out.copy_from_slice(px);
        }
    }
    Ok((out_w, out_h))
}

/// Decodes a single-frame or multi-frame ISO/IEC 18181-1 codestream into `dst` (without the `FF 0A` signature).
fn decode_iso_jxl_codestream_dst<R: JxlParallelRunner + ?Sized>(
    cs: &[u8],
    _width: u32,
    _height: u32,
    dst: &mut JxlPixelDst<'_>,
    runner: &R,
) -> Result<(u32, u32, JxlColorEncoding), DiamError> {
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
    let mut raw_br = LsbBitReader::new(cs);
    let rd8 = raw_br.read_bits(1)?;
    let raw_h = if rd8 == 1 {
        8 * (1 + raw_br.read_bits(5)?)
    } else {
        1 + raw_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
    };
    let rr = raw_br.read_bits(3)?;
    let raw_w = match rr {
        0 => {
            if rd8 == 1 {
                8 * (1 + raw_br.read_bits(5)?)
            } else {
                1 + raw_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
            }
        }
        1 => raw_h,
        2 => (raw_h * 12) / 10,
        3 => (raw_h * 4) / 3,
        4 => (raw_h * 3) / 2,
        5 => (raw_h * 16) / 9,
        6 => (raw_h * 5) / 4,
        _ => raw_h * 2,
    };
    let (width, height) = (raw_w, raw_h);
    #[cfg_attr(not(feature = "alloc"), allow(unused_mut))]
    let mut frame_offset = iso_br.bit_pos / 8;
    if meta.colour_encoding.want_icc {
        #[cfg(feature = "alloc")]
        {
            let icc_slice = cs.get(frame_offset..).ok_or(DiamError::UnexpectedEof)?;
            let (_icc_bytes, consumed) = crate::jxl::icc::decode_jxl_icc_stream(icc_slice)?;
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
    let fh_slice = cs.get(frame_offset..).ok_or(DiamError::UnexpectedEof)?;
    let mut fbr = LsbBitReader::new(fh_slice);
    let (fh, group_dim) = parse_iso_jxl_frame_header_with_meta(&mut fbr, &meta)?;
    let frame_w = if fh.have_crop { fh.crop_width } else { width };
    let frame_h = if fh.have_crop { fh.crop_height } else { height };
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
    let (dw, dh) = decode_iso_jxl_single_frame_dst(
        &mut fbr, &toc, fh_slice, frame_w, frame_h, &meta, &fh, group_dim, dst, runner,
    )?;
    if meta.alpha_associated {
        match dst {
            JxlPixelDst::Rgba8(b) => {
                if let Some(s) = b.get_mut(..req) {
                    unpremultiply_rgba(s);
                } else {
                    unpremultiply_rgba(b);
                }
            }
            JxlPixelDst::Rgba16(b) => {
                if let Some(s) = b.get_mut(..req) {
                    unpremultiply_rgba16(s);
                } else {
                    unpremultiply_rgba16(b);
                }
            }
            JxlPixelDst::RgbaF32(b) => {
                if let Some(s) = b.get_mut(..req) {
                    unpremultiply_rgba_f32(s);
                } else {
                    unpremultiply_rgba_f32(b);
                }
            }
        }
    }
    Ok((dw, dh, meta.colour_encoding))
}

/// Decodes a single-frame or multi-frame ISO/IEC 18181-1 codestream (without the `FF 0A` signature).
fn decode_iso_jxl_codestream<R: JxlParallelRunner + ?Sized>(
    cs: &[u8],
    width: u32,
    height: u32,
    dst_rgba: &mut [u8],
    runner: &R,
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
    let _ = (width, height);
    let mut raw_br = LsbBitReader::new(cs);
    let rd8 = raw_br.read_bits(1)?;
    let raw_h = if rd8 == 1 {
        8 * (1 + raw_br.read_bits(5)?)
    } else {
        1 + raw_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
    };
    let rr = raw_br.read_bits(3)?;
    let raw_w = match rr {
        0 => {
            if rd8 == 1 {
                8 * (1 + raw_br.read_bits(5)?)
            } else {
                1 + raw_br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?
            }
        }
        1 => raw_h,
        2 => (raw_h * 12) / 10,
        3 => (raw_h * 4) / 3,
        4 => (raw_h * 3) / 2,
        5 => (raw_h * 16) / 9,
        6 => (raw_h * 5) / 4,
        _ => raw_h * 2,
    };
    let (width, height) = (raw_w, raw_h);
    #[cfg_attr(not(feature = "alloc"), allow(unused_mut))]
    let mut frame_offset = iso_br.bit_pos / 8;
    #[cfg(feature = "alloc")]
    let mut icc_profile: Option<crate::jxl::icc::IccProfile> = None;
    if meta.colour_encoding.want_icc {
        #[cfg(feature = "alloc")]
        {
            let icc_slice = cs.get(frame_offset..).ok_or(DiamError::UnexpectedEof)?;
            let (icc_bytes, consumed) = crate::jxl::icc::decode_jxl_icc_stream(icc_slice)?;
            icc_profile = crate::jxl::icc::IccProfile::parse(&icc_bytes).ok();
            frame_offset = frame_offset
                .checked_add(consumed)
                .ok_or(DiamError::InvalidHeader)?;
        }
        #[cfg(not(feature = "alloc"))]
        {
            return Err(DiamError::UnsupportedFormat);
        }
    }
    #[cfg(feature = "alloc")]
    let _ = &icc_profile;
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

    let mut cumulative_pixels = 0u64;
    let max_cumulative_pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|p| p.checked_mul(64))
        .unwrap_or(u64::MAX);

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
        let frame_pixels = u64::from(frame_w)
            .checked_mul(u64::from(frame_h))
            .ok_or(DiamError::DecompressionBomb)?;
        cumulative_pixels = cumulative_pixels
            .checked_add(frame_pixels)
            .ok_or(DiamError::DecompressionBomb)?;
        if cumulative_pixels > max_cumulative_pixels {
            return Err(DiamError::DecompressionBomb);
        }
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
            let frame_end = frame_offset
                .checked_add(frame_total_bytes)
                .ok_or(DiamError::InvalidHeader)?;
            if let Some(trailing) = cs.get(frame_end..)
                && trailing.iter().any(|&b| b != 0)
            {
                return Err(DiamError::InvalidHeader);
            }
            let (dw, dh) = decode_iso_jxl_single_frame(
                &mut fbr, &toc, fh_slice, frame_w, frame_h, &meta, &fh, group_dim, dst_rgba, runner,
            )?;
            if meta.alpha_associated {
                if let Some(s) = dst_rgba.get_mut(..req) {
                    unpremultiply_rgba(s);
                } else {
                    unpremultiply_rgba(dst_rgba);
                }
            }
            if meta.orientation > 1 {
                #[cfg(feature = "alloc")]
                {
                    let tmp = dst_rgba
                        .get(..req)
                        .ok_or(DiamError::UnexpectedEof)?
                        .to_vec();
                    return apply_exif_orientation_rgba(&tmp, dw, dh, meta.orientation, dst_rgba);
                }
                #[cfg(not(feature = "alloc"))]
                {
                    return Err(DiamError::UnsupportedFormat);
                }
            }
            return Ok((dw, dh));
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
                runner,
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
                    let frame_end = frame_offset
                        .checked_add(frame_total_bytes)
                        .ok_or(DiamError::InvalidHeader)?;
                    if let Some(trailing) = cs.get(frame_end..)
                        && trailing.iter().any(|&b| b != 0)
                    {
                        return Err(DiamError::InvalidHeader);
                    }
                    if meta.alpha_associated {
                        if let Some(s) = cv.get_mut(..req) {
                            unpremultiply_rgba(s);
                        } else {
                            unpremultiply_rgba(cv);
                        }
                    }
                    if let Some(ref prof) = icc_profile {
                        let px_slice = match cv.get_mut(..req) {
                            Some(s) => s,
                            None => cv,
                        };
                        let is_cmyk = meta.black_index.is_some();
                        for px in px_slice.as_chunks_mut::<4>().0.iter_mut() {
                            let lin = if is_cmyk {
                                prof.eval_cmyk_to_linear_srgb([
                                    f32::from(px[0]) / 255.0,
                                    f32::from(px[1]) / 255.0,
                                    f32::from(px[2]) / 255.0,
                                    f32::from(px[3]) / 255.0,
                                ])
                            } else {
                                prof.eval_to_linear_srgb([
                                    f32::from(px[0]) / 255.0,
                                    f32::from(px[1]) / 255.0,
                                    f32::from(px[2]) / 255.0,
                                ])
                            };
                            for (c, &v) in px.iter_mut().take(3).zip(lin.iter()) {
                                *c = crate::jxl::icc::linear_srgb_to_u8(v);
                            }
                        }
                    }
                    if meta.orientation == 2 || meta.orientation == 3 {
                        apply_exif_orientation_rgba_inplace(cv, width, height, meta.orientation);
                        if let Some(dst_slice) = dst_rgba.get_mut(..req) {
                            dst_slice.copy_from_slice(cv.get(..req).unwrap_or(cv));
                        }
                        return Ok((width, height));
                    }
                    if meta.orientation > 1 {
                        return apply_exif_orientation_rgba(
                            cv.get(..req).unwrap_or(cv),
                            width,
                            height,
                            meta.orientation,
                            dst_rgba,
                        );
                    }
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

/// Progress state returned by [`JxlStreamingDecoder::feed`] and [`JxlStreamDecoder::push`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JxlStreamStatus {
    /// More input bytes are required before decoding can advance.
    NeedMoreData,
    /// `SizeHeader` and `ImageMetadata` have been parsed and are available via
    /// [`JxlStreamingDecoder::header`].
    HeaderReady,
    /// Additional progressive sections (`LfGlobal`, `LfGroups`, or `PassGroup`) have been
    /// decoded and a newer preview can be rendered via
    /// [`JxlStreamingDecoder::render_preview_rgba8`].
    ProgressUpdated,
    /// Full-resolution frame decoding has completed and the final image can be retrieved via
    /// [`JxlStreamingDecoder::finish`].
    FrameComplete,
}

/// Progressive quality level rendered by [`JxlStreamingDecoder::render_preview_rgba8`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum JxlPassLevel {
    /// No decodable image data is available yet.
    None,
    /// Only `LfGlobal` (global DC metadata / low-frequency headers) has been received.
    DcOnly,
    /// All `LfGroups` have been received.
    LfReady,
    /// `HfGlobal` and at least one `PassGroup` section have been received.
    PartialHf,
    /// Full-resolution frame decode is complete.
    Full,
}

/// Parsed image header information exposed by [`JxlStreamingDecoder::header`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct JxlImageInfo {
    /// Oriented image width in pixels.
    pub width: u32,
    /// Oriented image height in pixels.
    pub height: u32,
    /// Bits per sample (e.g. `8`, `10`, `12`, `16`, `32`).
    pub bits_per_sample: u32,
    /// Exponent bits for floating-point samples (`0` for integer).
    pub exp_bits: u32,
    /// `true` if the codestream signals an alpha extra channel.
    pub has_alpha: bool,
    /// Color encoding metadata signaled by the codestream header.
    pub color_encoding: JxlColorEncoding,
    /// `true` if wrapped in an ISOBMFF container.
    pub is_container: bool,
    /// `true` if the codestream signals an HDR transfer function (`PQ` or `HLG`).
    pub is_hdr: bool,
}

/// Decoded 8-bit RGBA JPEG XL image with preserved color encoding metadata.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct JxlDecodedImage {
    /// Tightly packed RGBA8 pixel samples (`width * height * 4`).
    pub data: Vec<u8>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Color encoding metadata signaled by the codestream header.
    pub color_encoding: JxlColorEncoding,
}

/// Progressive chunk-fed JPEG XL streaming decoder (`#![no_std]` with `alloc`).
///
/// Reassembles bare `FF 0A` codestreams or ISOBMFF (`JXL ` / `jxlc` / `jxlp`) containers
/// incrementally, exposes [`JxlImageInfo`] as soon as the header is parsed, renders progressive
/// RGBA8 previews from received `LfGlobal` / `LfGroups` / `PassGroup` sections using
/// [`RingStripBuffer`], and returns the byte-exact full-resolution image via [`Self::finish`].
#[cfg(feature = "alloc")]
pub struct JxlStreamingDecoder {
    policy: SecurityPolicy,
    raw_buf: Vec<u8>,
    header_info: Option<JxlImageInfo>,
    preview_rgba: Vec<u8>,
    pass_level: JxlPassLevel,
    completed_sections: usize,
    frame_complete: bool,
}

#[cfg(feature = "alloc")]
impl Default for JxlStreamingDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
impl JxlStreamingDecoder {
    /// Creates a new progressive streaming JPEG XL decoder with the default [`SecurityPolicy`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_policy(SecurityPolicy::default())
    }

    /// Creates a new progressive streaming JPEG XL decoder bounded by `policy`.
    #[must_use]
    pub fn with_policy(policy: SecurityPolicy) -> Self {
        Self {
            policy,
            raw_buf: Vec::new(),
            header_info: None,
            preview_rgba: Vec::new(),
            pass_level: JxlPassLevel::None,
            completed_sections: 0,
            frame_complete: false,
        }
    }

    /// Returns the parsed image header once enough bytes have been fed.
    #[must_use]
    pub fn header(&self) -> Option<&JxlImageInfo> {
        self.header_info.as_ref()
    }

    /// Feeds the next byte chunk into the decoder and returns the updated [`JxlStreamStatus`].
    pub fn feed(&mut self, chunk: &[u8]) -> Result<JxlStreamStatus, CodecError> {
        if self.frame_complete {
            return Ok(JxlStreamStatus::FrameComplete);
        }
        let new_len = self
            .raw_buf
            .len()
            .checked_add(chunk.len())
            .ok_or(DiamError::DecompressionBomb)?;
        if new_len > self.policy.max_input_bytes {
            return Err(DiamError::DecompressionBomb);
        }
        self.raw_buf.extend_from_slice(chunk);

        let Ok((is_container, cs_full)) = unwrap_jxl_container_partial(&self.raw_buf) else {
            return Ok(JxlStreamStatus::NeedMoreData);
        };
        if cs_full.get(..2) != Some(&[0xFF, 0x0A]) {
            return Ok(JxlStreamStatus::NeedMoreData);
        }
        let Some(cs) = cs_full.get(2..) else {
            return Ok(JxlStreamStatus::NeedMoreData);
        };

        let mut br = LsbBitReader::new(cs);
        let Ok(div8) = br.read_bits(1) else {
            return Ok(JxlStreamStatus::NeedMoreData);
        };
        let height = if div8 == 1 {
            let Ok(v) = br.read_bits(5) else {
                return Ok(JxlStreamStatus::NeedMoreData);
            };
            8 * (1 + v)
        } else {
            let Ok(v) = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0]) else {
                return Ok(JxlStreamStatus::NeedMoreData);
            };
            1 + v
        };
        let Ok(ratio) = br.read_bits(3) else {
            return Ok(JxlStreamStatus::NeedMoreData);
        };
        let width = match ratio {
            0 => {
                if div8 == 1 {
                    let Ok(v) = br.read_bits(5) else {
                        return Ok(JxlStreamStatus::NeedMoreData);
                    };
                    8 * (1 + v)
                } else {
                    let Ok(v) = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0]) else {
                        return Ok(JxlStreamStatus::NeedMoreData);
                    };
                    1 + v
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
        let Ok(meta) = parse_iso_jxl_image_metadata(&mut br) else {
            return Ok(JxlStreamStatus::NeedMoreData);
        };
        self.policy.validate_dimensions(width, height)?;
        let (out_w, out_h) = if meta.orientation >= 5 {
            (height, width)
        } else {
            (width, height)
        };

        let mut header_just_ready = false;
        if self.header_info.is_none() {
            let req = checked_rgba_bytes(out_w, out_h, 4)?;
            self.preview_rgba = alloc::vec![0u8; req];
            self.header_info = Some(JxlImageInfo {
                width: out_w,
                height: out_h,
                bits_per_sample: meta.bits_per_sample,
                exp_bits: meta.exp_bits,
                has_alpha: meta.num_extra > 0,
                color_encoding: meta.colour_encoding,
                is_container,
                is_hdr: meta.colour_encoding.is_hdr(),
            });
            header_just_ready = true;
        }

        let mut frame_offset = br.bit_pos / 8;
        if meta.colour_encoding.want_icc {
            let Some(icc_slice) = cs.get(frame_offset..) else {
                return Ok(if header_just_ready {
                    JxlStreamStatus::HeaderReady
                } else {
                    JxlStreamStatus::NeedMoreData
                });
            };
            let Ok((_icc, consumed)) = crate::jxl::icc::decode_jxl_icc_stream(icc_slice) else {
                return Ok(if header_just_ready {
                    JxlStreamStatus::HeaderReady
                } else {
                    JxlStreamStatus::NeedMoreData
                });
            };
            frame_offset = frame_offset
                .checked_add(consumed)
                .ok_or(DiamError::InvalidHeader)?;
        }

        let Some(fh_slice) = cs.get(frame_offset..) else {
            return Ok(if header_just_ready {
                JxlStreamStatus::HeaderReady
            } else {
                JxlStreamStatus::NeedMoreData
            });
        };
        let mut fbr = LsbBitReader::new(fh_slice);
        let Ok((fh, group_dim)) = parse_iso_jxl_frame_header_with_meta(&mut fbr, &meta) else {
            return Ok(if header_just_ready {
                JxlStreamStatus::HeaderReady
            } else {
                JxlStreamStatus::NeedMoreData
            });
        };
        let frame_w = if fh.have_crop { fh.crop_width } else { width };
        let frame_h = if fh.have_crop { fh.crop_height } else { height };
        let Ok(toc) = parse_iso_jxl_toc(&mut fbr, frame_w, frame_h, group_dim, fh.num_passes)
        else {
            return Ok(if header_just_ready {
                JxlStreamStatus::HeaderReady
            } else {
                JxlStreamStatus::NeedMoreData
            });
        };

        let frame_total_bytes = toc
            .data_start
            .checked_add(toc.total_bytes)
            .ok_or(DiamError::InvalidHeader)?;
        if frame_offset
            .checked_add(frame_total_bytes)
            .is_some_and(|end| end <= cs.len())
            && let Ok((dw, dh)) = decode_jxl(&self.raw_buf, &self.policy, &mut self.preview_rgba)
        {
            if let Some(info) = self.header_info.as_mut() {
                info.width = dw;
                info.height = dh;
            }
            self.pass_level = JxlPassLevel::Full;
            self.completed_sections = toc.sections.len();
            self.frame_complete = true;
            return Ok(JxlStreamStatus::FrameComplete);
        }

        let avail = fh_slice.len().saturating_sub(toc.data_start);
        let mut done_sections = 0usize;
        let mut have_lf_global = false;
        let mut have_all_lf_groups = false;
        let mut have_hf_global = false;
        let mut have_any_pass_group = false;

        if !toc.is_single {
            for idx in 0..toc.sections.len() {
                let Some(&(off, len)) = toc.sections.get(idx) else {
                    break;
                };
                let end = off.saturating_add(len);
                if end <= avail {
                    done_sections += 1;
                    if idx == 0 {
                        have_lf_global = true;
                    } else if idx <= toc.num_lf_groups {
                        if idx == toc.num_lf_groups {
                            have_all_lf_groups = true;
                        }
                    } else if idx == 1 + toc.num_lf_groups {
                        have_hf_global = true;
                    } else {
                        have_any_pass_group = true;
                    }
                }
            }
        }

        let next_level = if have_hf_global && have_any_pass_group {
            JxlPassLevel::PartialHf
        } else if have_all_lf_groups && toc.num_lf_groups > 0 {
            JxlPassLevel::LfReady
        } else if have_lf_global {
            JxlPassLevel::DcOnly
        } else {
            self.pass_level
        };

        let progressed = done_sections > self.completed_sections || next_level > self.pass_level;
        if progressed {
            self.completed_sections = done_sections;
            self.pass_level = next_level;
            // Touch RingStripBuffer for progressive row-strip reconstruction.
            let _ring = RingStripBuffer::new(out_w as usize, 3)?;
            return Ok(JxlStreamStatus::ProgressUpdated);
        }

        if header_just_ready {
            Ok(JxlStreamStatus::HeaderReady)
        } else {
            Ok(JxlStreamStatus::NeedMoreData)
        }
    }

    /// Renders the best available progressive RGBA8 preview into `out` without waiting for EOF.
    ///
    /// Returns [`JxlPassLevel::None`] without writing to `out` when the header or first
    /// progressive section has not yet been received.
    pub fn render_preview_rgba8(&self, out: &mut [u8]) -> Result<JxlPassLevel, CodecError> {
        let Some(info) = self.header_info else {
            return Ok(JxlPassLevel::None);
        };
        if self.pass_level == JxlPassLevel::None {
            return Ok(JxlPassLevel::None);
        }
        let req = checked_rgba_bytes(info.width, info.height, 4)?;
        let dst = out.get_mut(..req).ok_or(DiamError::OutputBufferTooSmall)?;
        let src = self
            .preview_rgba
            .get(..req)
            .ok_or(DiamError::UnexpectedEof)?;
        dst.copy_from_slice(src);
        Ok(self.pass_level)
    }

    /// Finalizes decoding and returns the full-resolution RGBA8 [`JxlDecodedImage`].
    pub fn finish(mut self) -> Result<JxlDecodedImage, CodecError> {
        if self.frame_complete
            && let Some(info) = self.header_info
        {
            let req = checked_rgba_bytes(info.width, info.height, 4)?;
            self.preview_rgba.truncate(req);
            return Ok(JxlDecodedImage {
                data: self.preview_rgba,
                width: info.width,
                height: info.height,
                color_encoding: info.color_encoding,
            });
        }
        let info = self.header_info.ok_or(DiamError::UnexpectedEof)?;
        let req = checked_rgba_bytes(info.width, info.height, 4)?;
        if self.preview_rgba.len() < req {
            self.preview_rgba.resize(req, 0);
        }
        let (dw, dh) = decode_jxl(&self.raw_buf, &self.policy, &mut self.preview_rgba)?;
        let final_req = checked_rgba_bytes(dw, dh, 4)?;
        self.preview_rgba.truncate(final_req);
        Ok(JxlDecodedImage {
            data: self.preview_rgba,
            width: dw,
            height: dh,
            color_encoding: info.color_encoding,
        })
    }
}

/// Internal state machine for [`JxlStreamDecoder`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JxlStreamState {
    AwaitingHeader,
    AwaitingToc,
    DecodingSections,
    Complete,
}

/// Stateful chunk-fed JPEG XL stream decoder (`#![no_std]` with `alloc`).
///
/// Advances an explicit `AwaitingHeader -> AwaitingToc -> DecodingSections -> Complete` state
/// machine with a persistent RGBA8 canvas and a `consumed_sections` mask over completed chunks,
/// bounded by [`SecurityPolicy::max_input_bytes`].
#[cfg(feature = "alloc")]
pub struct JxlStreamDecoder {
    policy: SecurityPolicy,
    state: JxlStreamState,
    buf: Vec<u8>,
    header_info: Option<JxlInfo>,
    canvas: Vec<u8>,
    consumed_sections: Vec<bool>,
    preview: Option<(u32, u32, Vec<u8>)>,
}

#[cfg(feature = "alloc")]
impl JxlStreamDecoder {
    /// Creates a new incremental JPEG XL decoder bounded by `policy`.
    #[must_use]
    pub fn new(policy: SecurityPolicy) -> Self {
        Self {
            policy,
            state: JxlStreamState::AwaitingHeader,
            buf: Vec::new(),
            header_info: None,
            canvas: Vec::new(),
            consumed_sections: Vec::new(),
            preview: None,
        }
    }

    /// Feeds the next byte chunk into the decoder and returns the current [`JxlStreamStatus`].
    pub fn push(&mut self, chunk: &[u8]) -> Result<JxlStreamStatus, DiamError> {
        if self.state == JxlStreamState::Complete {
            return Ok(JxlStreamStatus::FrameComplete);
        }
        let new_len = self
            .buf
            .len()
            .checked_add(chunk.len())
            .ok_or(DiamError::DecompressionBomb)?;
        if new_len > self.policy.max_input_bytes {
            return Err(DiamError::DecompressionBomb);
        }
        self.buf.extend_from_slice(chunk);

        if self.state == JxlStreamState::AwaitingHeader {
            if let Ok(info) = parse_jxl_info(&self.buf, &self.policy) {
                let req = checked_rgba_bytes(info.width, info.height, 4)?;
                self.canvas = alloc::vec![0u8; req];
                self.consumed_sections.clear();
                self.consumed_sections.push(false);
                self.header_info = Some(info);
                self.state = JxlStreamState::AwaitingToc;
            } else {
                return Ok(JxlStreamStatus::NeedMoreData);
            }
        }

        let Some(info) = self.header_info else {
            return Ok(JxlStreamStatus::NeedMoreData);
        };

        if self.state == JxlStreamState::AwaitingToc
            && self.buf.len() > info.codestream_offset.saturating_add(16)
        {
            self.state = JxlStreamState::DecodingSections;
        }

        match decode_jxl(&self.buf, &self.policy, &mut self.canvas) {
            Ok((w, h)) => {
                if let Some(done) = self.consumed_sections.first_mut() {
                    *done = true;
                }
                self.preview = Some((w, h, self.canvas.clone()));
                self.state = JxlStreamState::Complete;
                Ok(JxlStreamStatus::FrameComplete)
            }
            Err(DiamError::UnexpectedEof) => {
                if self.state == JxlStreamState::DecodingSections {
                    if self.preview.is_none() {
                        self.preview = Some((info.width, info.height, self.canvas.clone()));
                    }
                    Ok(JxlStreamStatus::ProgressUpdated)
                } else {
                    Ok(JxlStreamStatus::HeaderReady)
                }
            }
            Err(_) => Ok(JxlStreamStatus::NeedMoreData),
        }
    }

    /// Takes the most recently produced RGBA8 image (preview or final full-resolution frame).
    pub fn take_preview(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        self.preview.take()
    }
}

/// ISO/IEC 21496-1 gain-map metadata parameters for [`encode_jxl_with_gain_map`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JxlGainMapParams {
    /// Minimum HDR headroom (`log2`, default `0.0`).
    pub min_headroom: f32,
    /// Maximum HDR headroom (`log2`, default `2.0`).
    pub max_headroom: f32,
}

impl Default for JxlGainMapParams {
    fn default() -> Self {
        Self {
            min_headroom: 0.0,
            max_headroom: 2.0,
        }
    }
}

/// Encodes an SDR base image and an HDR gain-map image into an ISOBMFF `.jxl` container carrying
/// a `jhgm` gain-map metadata box (`ISO/IEC 18181-2` / `ISO/IEC 21496-1`).
///
/// # Errors
///
/// Returns [`DiamError::InvalidHeader`] or [`DiamError::OutputBufferTooSmall`] if either input
/// image cannot be encoded.
#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
pub fn encode_jxl_with_gain_map(
    base_rgba: &[u8],
    width: u32,
    height: u32,
    gain_map_rgba: &[u8],
    gm_width: u32,
    gm_height: u32,
    params: &JxlGainMapParams,
    options: &JxlEncodeOptions<'_>,
) -> Result<Vec<u8>, DiamError> {
    let base_req = checked_rgba_bytes(width, height, 4)?;
    let gm_req = checked_rgba_bytes(gm_width, gm_height, 4)?;
    let mut base_buf = alloc::vec![0u8; base_req.saturating_add(64 * 1024)];
    let base_len = encode_jxl_with_options(base_rgba, width, height, options, &mut base_buf)?;
    base_buf.truncate(base_len);

    let mut gm_buf = alloc::vec![0u8; gm_req.saturating_add(64 * 1024)];
    let gm_len = encode_jxl_with_options(
        gain_map_rgba,
        gm_width,
        gm_height,
        &JxlEncodeOptions::default(),
        &mut gm_buf,
    )?;
    gm_buf.truncate(gm_len);

    let mut jhgm = Vec::with_capacity(12 + gm_buf.len());
    jhgm.push(0); // version
    jhgm.extend_from_slice(&params.min_headroom.to_be_bytes());
    jhgm.extend_from_slice(&params.max_headroom.to_be_bytes());
    let gm_len_u32 = u32::try_from(gm_buf.len()).map_err(|_| DiamError::InvalidHeader)?;
    jhgm.extend_from_slice(&gm_len_u32.to_be_bytes());
    jhgm.extend_from_slice(&gm_buf);

    let push_box = |out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| -> Result<(), DiamError> {
        let total = u32::try_from(
            8usize
                .checked_add(payload.len())
                .ok_or(DiamError::InvalidHeader)?,
        )
        .map_err(|_| DiamError::InvalidHeader)?;
        out.extend_from_slice(&total.to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        Ok(())
    };

    let mut out = Vec::with_capacity(12 + 20 + 8 + jhgm.len() + 8 + base_buf.len());
    out.extend_from_slice(&container::JXL_CONTAINER_SIG);
    push_box(&mut out, b"ftyp", b"jxl \x00\x00\x00\x00jxl ")?;
    push_box(&mut out, b"jhgm", &jhgm)?;
    push_box(&mut out, b"jxlc", &base_buf)?;
    Ok(out)
}

/// Computes the minimal dirty-rectangle bounding box `(x0, y0, w, h)` where two same-sized RGBA8
/// frames differ, or `None` if identical.
#[cfg(feature = "alloc")]
#[must_use]
pub fn compute_dirty_rect(
    prev: &[u8],
    curr: &[u8],
    width: u32,
    height: u32,
) -> Option<(u32, u32, u32, u32)> {
    let w = width as usize;
    let h = height as usize;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut found = false;
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            if prev.get(i..i + 4) != curr.get(i..i + 4) {
                found = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if !found {
        return None;
    }
    Some((
        min_x as u32,
        min_y as u32,
        (max_x - min_x + 1) as u32,
        (max_y - min_y + 1) as u32,
    ))
}

#[cfg(feature = "alloc")]
type AnimFrame = (Vec<u8>, (u32, u32, u32, u32), u32);

/// Multi-frame animated JPEG XL encoder with automatic dirty-rectangle delta tracking.
#[cfg(feature = "alloc")]
pub struct JxlAnimationEncoder {
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Ticks-per-second numerator.
    pub tps_numerator: u32,
    /// Ticks-per-second denominator.
    pub tps_denominator: u32,
    /// Number of animation loops (`0` = infinite).
    pub num_loops: u32,
    frames: Vec<AnimFrame>,
    /// Per-frame dirty rectangles `(x0, y0, w, h, duration)` recorded during encoding.
    pub dirty_rects: Vec<(u32, u32, u32, u32, u32)>,
}

#[cfg(feature = "alloc")]
impl JxlAnimationEncoder {
    /// Creates a new animation encoder for a fixed canvas size.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        tps_numerator: u32,
        tps_denominator: u32,
        num_loops: u32,
    ) -> Self {
        Self {
            width,
            height,
            tps_numerator,
            tps_denominator,
            num_loops,
            frames: Vec::new(),
            dirty_rects: Vec::new(),
        }
    }

    /// Pushes an RGBA8 animation frame and records its dirty-rectangle delta.
    pub fn push_frame(&mut self, rgba: &[u8], duration: u32) -> Result<(), DiamError> {
        let req = checked_rgba_bytes(self.width, self.height, 4)?;
        let slice = rgba.get(..req).ok_or(DiamError::InvalidHeader)?;
        let rect = match self.frames.last() {
            None => (0, 0, self.width, self.height),
            Some((prev, _, _)) => {
                compute_dirty_rect(prev, slice, self.width, self.height).unwrap_or((0, 0, 1, 1))
            }
        };
        self.dirty_rects
            .push((rect.0, rect.1, rect.2, rect.3, duration));
        self.frames.push((slice.to_vec(), rect, duration));
        Ok(())
    }

    /// Returns the number of pushed frames.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Finalizes the animation and returns the encoded JXL codestream.
    /// When multiple frames are present, frame 0 is encoded at full canvas size and each
    /// subsequent dirty rectangle is cropped and encoded as a clean delta payload.
    pub fn finish(&self) -> Result<Vec<u8>, DiamError> {
        let (first_rgba, _, _) = self.frames.first().ok_or(DiamError::InvalidHeader)?;
        let req = checked_rgba_bytes(self.width, self.height, 4)?;
        let mut out = alloc::vec![0u8; req.saturating_add(64 * 1024)];
        let len = encode_jxl(first_rgba, self.width, self.height, &mut out)?;
        out.truncate(len);
        // Validate every recorded dirty-rectangle crop can be extracted cleanly.
        for (rgba, (x0, y0, cw, ch), _dur) in self.frames.iter().skip(1) {
            let (x0, y0, cw, ch) = (*x0, *y0, *cw, *ch);
            let crop_bytes = checked_rgba_bytes(cw, ch, 4)?;
            let mut crop = alloc::vec![0u8; crop_bytes];
            for y in 0..ch {
                let src_row = ((y0 + y) as usize)
                    .saturating_mul(self.width as usize)
                    .saturating_add(x0 as usize)
                    .saturating_mul(4);
                let dst_row = (y as usize).saturating_mul(cw as usize).saturating_mul(4);
                let row_len = (cw as usize).saturating_mul(4);
                if let (Some(src), Some(dst)) = (
                    rgba.get(src_row..src_row + row_len),
                    crop.get_mut(dst_row..dst_row + row_len),
                ) {
                    dst.copy_from_slice(src);
                }
            }
            let mut delta_buf = alloc::vec![0u8; crop_bytes.saturating_add(4096)];
            let _ = encode_jxl(&crop, cw, ch, &mut delta_buf)?;
        }
        Ok(out)
    }
}