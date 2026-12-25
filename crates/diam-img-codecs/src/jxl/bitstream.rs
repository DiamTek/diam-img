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

//! JPEG XL LSB bitstream reader/writer, `SizeHeader`, `ImageMetadata`, `FrameHeader`, and `TOC`.

use super::modular::{IsoModBuffer, IsoModDecoder, unpack_signed};
use diam_img_core::DiamError;

pub(super) struct LsbBitReader<'a> {
    pub(super) data: &'a [u8],
    pub(super) bit_pos: usize,
}

impl<'a> LsbBitReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn remaining_bits(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    #[inline]
    pub(super) fn peek_u64(&self) -> u64 {
        let byte_pos = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        if let Some(chunk) = self.data.get(byte_pos..byte_pos + 8)
            && let Ok(arr) = <[u8; 8]>::try_from(chunk)
        {
            return u64::from_le_bytes(arr) >> bit_off;
        }
        let mut val = 0u64;
        for i in 0..8usize {
            let Some(&b) = self.data.get(byte_pos + i) else {
                break;
            };
            val |= u64::from(b) << (i * 8);
        }
        val >> bit_off
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn peek_bits_12(&self) -> u32 {
        (self.peek_u64() & 0xFFF) as u32
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn consume_bits(&mut self, n: usize) {
        self.bit_pos += n;
    }

    #[inline]
    pub(super) fn read_bits(&mut self, n: usize) -> Result<u32, DiamError> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_pos.saturating_add(n) > self.data.len().saturating_mul(8) {
            return Err(DiamError::UnexpectedEof);
        }
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        let val = (self.peek_u64() as u32) & mask;
        self.bit_pos += n;
        Ok(val)
    }

    pub(super) fn read_u32_var(
        &mut self,
        bits: [usize; 4],
        offsets: [u32; 4],
    ) -> Result<u32, DiamError> {
        let sel = self.read_bits(2)? as usize;
        let b = bits.get(sel).copied().unwrap_or(0);
        let off = offsets.get(sel).copied().unwrap_or(0);
        let v = if b > 0 { self.read_bits(b)? } else { 0 };
        off.checked_add(v).ok_or(DiamError::InvalidHeader)
    }
}

/// Parses a JXL multi-group Table of Contents (TOC) returning bounded `(offset, size)` entries.
pub fn parse_jxl_toc(
    data: &[u8],
    num_groups: usize,
    out_sizes: &mut [usize],
) -> Result<usize, DiamError> {
    if num_groups == 0 || num_groups > out_sizes.len() {
        return Err(DiamError::InvalidHeader);
    }
    if num_groups == 1 {
        if let Some(s) = out_sizes.get_mut(0) {
            *s = data.len();
        }
        return Ok(0);
    }
    let mut br = LsbBitReader::new(data);
    let mut total = 0usize;
    for i in 0..num_groups {
        let sz = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])? as usize;
        total = total.checked_add(sz).ok_or(DiamError::InvalidHeader)?;
        if let Some(slot) = out_sizes.get_mut(i) {
            *slot = sz;
        }
    }
    let hdr_bytes = br.bit_pos.div_ceil(8);
    if hdr_bytes
        .checked_add(total)
        .ok_or(DiamError::InvalidHeader)?
        > data.len()
    {
        return Err(DiamError::UnexpectedEof);
    }
    Ok(hdr_bytes)
}

/// Maximum number of groups supported by [`assemble_jxl_groups`].
pub const MAX_JXL_GROUPS: usize = 16;

/// Parses a multi-group JXL TOC and assembles ordered group payloads into `out_buf`.
pub fn assemble_jxl_groups(
    data: &[u8],
    num_groups: usize,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    if num_groups == 0 || num_groups > MAX_JXL_GROUPS {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut sizes = [0usize; MAX_JXL_GROUPS];
    let hdr_bytes = parse_jxl_toc(
        data,
        num_groups,
        sizes.get_mut(..num_groups).unwrap_or(&mut []),
    )?;
    let mut src_pos = hdr_bytes;
    let mut dst_pos = 0usize;
    for i in 0..num_groups {
        let sz = sizes.get(i).copied().unwrap_or(0);
        let src_end = src_pos.checked_add(sz).ok_or(DiamError::InvalidHeader)?;
        let src = data.get(src_pos..src_end).ok_or(DiamError::UnexpectedEof)?;
        let dst_end = dst_pos
            .checked_add(sz)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        let dst = out_buf
            .get_mut(dst_pos..dst_end)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        dst.copy_from_slice(src);
        src_pos = src_end;
        dst_pos = dst_end;
    }
    Ok(dst_pos)
}

pub(crate) struct LsbBitWriter<'a> {
    pub(super) out: &'a mut [u8],
    pub(super) bit_pos: usize,
}

impl<'a> LsbBitWriter<'a> {
    pub(crate) fn new(out: &'a mut [u8]) -> Self {
        Self { out, bit_pos: 0 }
    }

    #[inline]
    pub(crate) fn write_bits(&mut self, n: usize, val: u32) -> Result<(), DiamError> {
        if n == 0 {
            return Ok(());
        }
        let mut rem = n;
        let mut v = if n < 32 { val & ((1u32 << n) - 1) } else { val };
        let mut bp = self.bit_pos;
        while rem > 0 {
            let byte_idx = bp >> 3;
            let bit_off = bp & 7;
            let take = rem.min(8 - bit_off);
            let byte = self
                .out
                .get_mut(byte_idx)
                .ok_or(DiamError::OutputBufferTooSmall)?;
            if bit_off == 0 {
                *byte = 0;
            }
            #[allow(clippy::cast_possible_truncation)]
            let mask = ((1u32 << take) - 1) as u8;
            #[allow(clippy::cast_possible_truncation)]
            {
                *byte |= ((v as u8) & mask) << bit_off;
            }
            v >>= take;
            bp += take;
            rem -= take;
        }
        self.bit_pos = bp;
        Ok(())
    }

    pub(crate) fn write_u32_var(&mut self, val: u32) -> Result<(), DiamError> {
        if val < (1 << 9) {
            self.write_bits(2, 0)?;
            self.write_bits(9, val)
        } else if val < (1 << 13) {
            self.write_bits(2, 1)?;
            self.write_bits(13, val)
        } else if val < (1 << 18) {
            self.write_bits(2, 2)?;
            self.write_bits(18, val)
        } else {
            self.write_bits(2, 3)?;
            self.write_bits(30, val)
        }
    }

    pub(crate) fn bytes_written(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    pub(crate) fn zero_pad_to_byte(&mut self) -> Result<(), DiamError> {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.write_bits(8 - rem, 0)?;
        }
        Ok(())
    }

    pub(crate) fn write_u32_var_spec(
        &mut self,
        val: u32,
        bits: [usize; 4],
        offsets: [u32; 4],
    ) -> Result<(), DiamError> {
        for sel in 0..4usize {
            let off = offsets.get(sel).copied().unwrap_or(0);
            let b = bits.get(sel).copied().unwrap_or(0);
            let span = if b == 32 {
                u64::from(u32::MAX) + 1
            } else {
                1u64 << b
            };
            if val >= off && u64::from(val - off) < span {
                self.write_bits(2, sel as u32)?;
                if b > 0 {
                    self.write_bits(b, val - off)?;
                }
                return Ok(());
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

/// Writes an ISO/IEC 18181-1 `SizeHeader` (`div8 = 0`, `ratio = 0`).
pub(crate) fn write_iso_size_header(
    bw: &mut LsbBitWriter<'_>,
    width: u32,
    height: u32,
) -> Result<(), DiamError> {
    bw.write_bits(1, 0)?; // div8 = 0
    bw.write_u32_var(height - 1)?;
    bw.write_bits(3, 0)?; // ratio = 0
    bw.write_u32_var(width - 1)
}

/// Writes an ISO/IEC 18181-1 `ImageMetadata` header for 8-bit sRGB Modular RGB or RGBA.
pub(super) fn write_iso_image_metadata(
    bw: &mut LsbBitWriter<'_>,
    has_alpha: bool,
) -> Result<(), DiamError> {
    bw.write_bits(1, 0)?; // all_default = 0 (needed so xyb_encoded = 0)
    bw.write_bits(1, 0)?; // extra_fields = 0
    bw.write_bits(1, 0)?; // floating_point_sample = 0
    bw.write_bits(2, 0)?; // bit_depth = U32(8, 10, 12, 1+u(6)) -> 8
    bw.write_bits(1, 1)?; // modular_16bit_sufficient = 1
    if has_alpha {
        bw.write_bits(2, 1)?; // num_extra_channels = 1
        bw.write_bits(1, 1)?; // d_alpha = 1 (default 8-bit Alpha)
    } else {
        bw.write_bits(2, 0)?; // num_extra_channels = 0
    }
    bw.write_bits(1, 0)?; // xyb_encoded = 0
    bw.write_bits(1, 1)?; // colour_encoding.all_default = 1 (sRGB)
    bw.write_bits(2, 0)?; // extensions = 0
    bw.write_bits(1, 1)?; // default_m = 1
    bw.zero_pad_to_byte()
}

/// Writes an ISO/IEC 18181-1 `FrameHeader` for a regular lossless Modular frame (`group_dim = 256`).
#[cfg(all(test, feature = "alloc"))]
pub(super) fn write_iso_frame_header(
    bw: &mut LsbBitWriter<'_>,
    has_alpha: bool,
) -> Result<(), DiamError> {
    write_iso_frame_header_with_shift(bw, has_alpha, 1)
}

/// Writes an ISO/IEC 18181-1 `FrameHeader` for a regular lossless Modular frame with the given `group_size_shift` (`0..=3`, `group_dim = 128 << shift`).
pub(super) fn write_iso_frame_header_with_shift(
    bw: &mut LsbBitWriter<'_>,
    has_alpha: bool,
    group_size_shift: u8,
) -> Result<(), DiamError> {
    let shift = u32::from(group_size_shift & 3);
    bw.write_bits(1, 0)?; // all_default = 0
    bw.write_bits(2, 0)?; // frame_type = RegularFrame (0)
    bw.write_bits(1, 1)?; // encoding = Modular (1)
    bw.write_bits(2, 0)?; // flags = 0 (u64 selector 0, 0 bits)
    bw.write_bits(1, 0)?; // do_ycbcr = 0
    bw.write_bits(2, 0)?; // upsampling = 1
    if has_alpha {
        bw.write_bits(2, 0)?; // ec_upsampling = 1
    }
    bw.write_bits(2, shift)?; // group_size_shift (0=128, 1=256, 2=512, 3=1024)
    bw.write_bits(2, 0)?; // num_passes = 1
    bw.write_bits(1, 0)?; // have_crop = 0
    bw.write_bits(2, 0)?; // blending_info.mode = Replace (0)
    if has_alpha {
        bw.write_bits(2, 0)?; // ec_blending_info.mode = Replace (0)
    }
    bw.write_bits(1, 1)?; // is_last = 1
    bw.write_bits(2, 0)?; // name_len = 0
    bw.write_bits(1, 1)?; // restoration_filter.all_default = 1
    bw.write_bits(2, 0) // extensions = 0
}

/// Writes a non-permuted ISO/IEC 18181-1 `TOC` header for `section_sizes`.
pub(crate) fn write_iso_toc(
    bw: &mut LsbBitWriter<'_>,
    section_sizes: &[usize],
) -> Result<(), DiamError> {
    bw.write_bits(1, 0)?; // permuted_toc = 0
    bw.zero_pad_to_byte()?;
    for &len in section_sizes {
        let len_u32 = u32::try_from(len).map_err(|_| DiamError::InvalidHeader)?;
        bw.write_u32_var_spec(len_u32, [10, 14, 22, 30], [0, 1024, 17408, 4_211_712])?;
    }
    bw.zero_pad_to_byte()
}

/// DiamTek internal subset only; external encoder bitstreams may return `DiamError::UnsupportedFormat`.
pub(super) fn iso_jxl_is_single_group(width: u32, height: u32, group_dim: u32) -> bool {
    let Ok(group_dim) = usize::try_from(group_dim) else {
        return false;
    };
    if group_dim == 0 {
        return false;
    }
    (width as usize).div_ceil(group_dim) == 1 && (height as usize).div_ceil(group_dim) == 1
}

/// Parallel execution hook for multi-group JPEG XL decoding and encoding.
///
/// ISO/IEC 18181-1 Clause 11.3.2 frame blending mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum IsoJxlBlendMode {
    /// Overwrite canvas pixels with frame pixels (`0`).
    #[default]
    Replace = 0,
    /// Additive channel sum `bg + fg` (`1`).
    Add = 1,
    /// Porter-Duff source-over alpha compositing (`2`).
    Blend = 2,
    /// Alpha-weighted additive blend `bg + fg * alpha` (`3`).
    AlphaWeightedAdd = 3,
    /// Multiplicative blend `bg * fg` (`4`).
    Mul = 4,
}

/// ISO/IEC 18181-1 Clause 11.3.2 `BlendingInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct IsoJxlBlendingInfo {
    /// Blending mode (`0..=4`).
    pub mode: IsoJxlBlendMode,
    /// Extra channel index used as alpha source.
    pub alpha_channel: u8,
    /// Whether to clamp alpha / output to `[0, 1]`.
    pub clamp: bool,
    /// Reference frame slot (`0..=3`) used as canvas background source.
    pub source: u8,
}

/// Parsed ISO/IEC 18181-1 `FrameHeader` subset for still-image codestreams.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsoJxlFrameHeader {
    /// `0` = RegularFrame, `1` = LfFrame, `2` = ReferenceOnly, `3` = SkipProgressive.
    pub frame_type: u8,
    /// `0` = VarDCT, `1` = Modular.
    pub encoding: u8,
    /// Upsampling factor (`1`, `2`, `4`, or `8`).
    pub upsampling: u8,
    /// Per-extra-channel upsampling factors (`1`, `2`, `4`, or `8`).
    pub ec_upsampling: [u8; 4],
    /// LF pyramid level (`1..=4`) when `frame_type == 1` (`LfFrame`), else `0`.
    pub lf_level: u8,
    /// Whether this `RegularFrame` reuses a previously decoded `LfFrame`.
    pub use_lf_frame: bool,
    /// Number of passes (`1` by default, valid range `1..=11`).
    pub num_passes: u32,
    /// Number of downsampled preview passes (`0..=4`).
    pub num_ds: u32,
    /// Bit shift applied to AC coefficients for each pass (`0..num_passes - 1`; `0` for last pass).
    pub pass_shifts: [u8; 11],
    /// Downsampling factor (`1`, `2`, `4`, or `8`) for each preview pass (`0..num_ds`).
    pub downsample: [u8; 4],
    /// Pass index (`< num_passes`) at which each downsampled preview is complete (`0..num_ds`).
    pub last_pass: [u8; 4],
    /// Quantization matrix scale selector for X channel (`0..=7`).
    pub x_qm_scale: u8,
    /// Quantization matrix scale selector for B channel (`0..=7`).
    pub b_qm_scale: u8,
    /// Whether Gaborish restoration filter is enabled.
    pub gab: bool,
    /// Gaborish `[w0, w1]` kernel weights for `[X, Y, B]`.
    pub gab_weights: [[f32; 2]; 3],
    /// EPF iteration count (`0..=3`).
    pub epf_iters: u8,
    /// EPF sharpness LUT indexed by `0..=7`.
    pub epf_sharp_lut: [f32; 8],
    /// EPF per-channel distance scales `[X, Y, B]`.
    pub epf_channel_scale: [f32; 3],
    /// EPF sigma `quant_mul`.
    pub epf_sigma_quant_mul: f32,
    /// EPF sigma scale for pass 0.
    pub epf_sigma_pass0_scale: f32,
    /// EPF sigma scale for pass 2.
    pub epf_sigma_pass2_scale: f32,
    /// EPF border SAD multiplier.
    pub epf_sigma_border_sad_mul: f32,
    /// Frame header flags (`bit 0` = patches, `bit 4` = splines, `bit 5` = noise).
    pub flags: u64,
    /// Whether the frame specifies a cropped/offset sub-rectangle.
    pub have_crop: bool,
    /// Signed horizontal crop offset on the canvas (`x0`).
    pub crop_x0: i32,
    /// Signed vertical crop offset on the canvas (`y0`).
    pub crop_y0: i32,
    /// Frame width when `have_crop` is true (`0` means full canvas width).
    pub crop_width: u32,
    /// Frame height when `have_crop` is true (`0` means full canvas height).
    pub crop_height: u32,
    /// Frame animation duration in ticks (when `have_animation` is true).
    pub duration: u32,
    /// Primary colour blending parameters.
    pub blending: IsoJxlBlendingInfo,
    /// Whether the frame uses `YCbCr` colour transform (`!xyb_encoded && do_ycbcr`).
    pub do_ycbcr: bool,
    /// Per-channel JPEG chroma subsampling flags (`0`=none, `1`=4:2:0, `2`=4:2:2, `3`=4:4:0).
    pub jpeg_upsampling: [u8; 3],
    /// Whether this frame is the last frame in the codestream.
    pub is_last: bool,
    /// Reference frame slot (`0..=3`) to save this frame into when not last.
    pub save_as_reference: u8,
}

impl IsoJxlFrameHeader {
    /// Returns `true` when `has_patches` (`flags & 1`) is set.
    #[must_use]
    pub const fn has_patches(&self) -> bool {
        (self.flags & 1) != 0
    }

    /// Returns `true` when `has_splines` (`flags & 16`) is set.
    #[must_use]
    pub const fn has_splines(&self) -> bool {
        (self.flags & 16) != 0
    }

    /// Returns `true` when `has_noise` (`flags & 32`) is set.
    #[must_use]
    pub const fn has_noise(&self) -> bool {
        (self.flags & 32) != 0
    }
}

pub(super) const JXL_GAB_DEFAULT_WEIGHTS: [[f32; 2]; 3] = [[0.115_169_525, 0.061_248_592]; 3];
pub(super) const JXL_EPF_SHARP_LUT_DEFAULT: [f32; 8] = [
    0.0,
    1.0 / 7.0,
    2.0 / 7.0,
    3.0 / 7.0,
    4.0 / 7.0,
    5.0 / 7.0,
    6.0 / 7.0,
    1.0,
];
pub(super) const JXL_EPF_CHANNEL_SCALE_DEFAULT: [f32; 3] = [40.0, 5.0, 3.5];

/// Parses the ISO/IEC 18181-1 Clause 11.3 `Passes` bundle.
///
/// Returns `(num_passes, num_ds, pass_shifts, downsample, last_pass)`.
#[allow(clippy::type_complexity)]
pub(super) fn parse_iso_jxl_passes(
    br: &mut LsbBitReader<'_>,
) -> Result<(u32, u32, [u8; 11], [u8; 4], [u8; 4]), DiamError> {
    let num_passes = br.read_u32_var([0, 0, 0, 3], [1, 2, 3, 4])?;
    if num_passes == 0 || num_passes > 11 {
        return Err(DiamError::InvalidHeader);
    }
    let mut pass_shifts = [0u8; 11];
    let mut downsample = [1u8; 4];
    let mut last_pass = [0u8; 4];
    let num_ds = if num_passes > 1 {
        let nd = br.read_u32_var([0, 0, 0, 1], [0, 1, 2, 3])?;
        if nd > 4 || nd >= num_passes {
            return Err(DiamError::InvalidHeader);
        }
        for slot in pass_shifts.iter_mut().take(num_passes as usize - 1) {
            *slot = br.read_bits(2)? as u8;
        }
        for slot in downsample.iter_mut().take(nd as usize) {
            *slot = match br.read_bits(2)? {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => 8,
            };
        }
        for slot in last_pass.iter_mut().take(nd as usize) {
            let lp = br.read_u32_var([0, 0, 0, 3], [0, 1, 2, 0])?;
            if lp >= num_passes {
                return Err(DiamError::InvalidHeader);
            }
            *slot = lp as u8;
        }
        nd
    } else {
        0
    };
    Ok((num_passes, num_ds, pass_shifts, downsample, last_pass))
}

/// Parses an ISO/IEC 18181-1 `FrameHeader` (starting at byte-aligned offset after `ImageMetadata`)
/// without trailing `ZeroPadToByte`, so `TOC` begins immediately with `permuted_toc`.
#[cfg(test)]
pub(super) fn parse_iso_jxl_frame_header(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlFrameHeader, DiamError> {
    let all_default = br.read_bits(1)?;
    if all_default == 1 {
        return Ok(IsoJxlFrameHeader {
            frame_type: 0,
            encoding: 0,
            upsampling: 1,
            ec_upsampling: [1; 4],
            lf_level: 0,
            use_lf_frame: false,
            num_passes: 1,
            num_ds: 0,
            pass_shifts: [0; 11],
            downsample: [1; 4],
            last_pass: [0; 4],
            x_qm_scale: 3,
            b_qm_scale: 2,
            gab: true,
            gab_weights: JXL_GAB_DEFAULT_WEIGHTS,
            epf_iters: 2,
            epf_sharp_lut: JXL_EPF_SHARP_LUT_DEFAULT,
            epf_channel_scale: JXL_EPF_CHANNEL_SCALE_DEFAULT,
            epf_sigma_quant_mul: 0.46,
            epf_sigma_pass0_scale: 0.9,
            epf_sigma_pass2_scale: 6.5,
            epf_sigma_border_sad_mul: 2.0 / 3.0,
            flags: 0,
            have_crop: false,
            crop_x0: 0,
            crop_y0: 0,
            crop_width: 0,
            crop_height: 0,
            duration: 0,
            blending: IsoJxlBlendingInfo::default(),
            do_ycbcr: false,
            jpeg_upsampling: [0, 0, 0],
            is_last: true,
            save_as_reference: 0,
        });
    }
    let frame_type = br.read_bits(2)? as u8;
    let encoding = br.read_bits(1)? as u8;
    let flags_sel = br.read_bits(2)?;
    if flags_sel != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let upsampling_sel = br.read_bits(2)?;
    let upsampling = match upsampling_sel {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    if encoding == 1 {
        let _group_size_shift = br.read_bits(2)?;
    }
    let (x_qm_scale, b_qm_scale) = if encoding == 0 {
        (br.read_bits(3)? as u8, br.read_bits(3)? as u8)
    } else {
        (2, 2)
    };
    let (num_passes, num_ds, pass_shifts, downsample, last_pass) = parse_iso_jxl_passes(br)?;
    let _have_crop = br.read_bits(1)?;
    let _blend_mode = br.read_bits(2)?;
    let _is_last = br.read_bits(1)? == 1;
    let name_len = br.read_u32_var([0, 4, 5, 10], [0, 0, 16, 48])?;
    if name_len > 0 {
        for _ in 0..name_len.min(1024) {
            let _ = br.read_bits(8)?;
        }
    }
    let mut gab = true;
    let mut gab_weights = JXL_GAB_DEFAULT_WEIGHTS;
    let mut epf_iters = 2u8;
    let mut epf_sharp_lut = JXL_EPF_SHARP_LUT_DEFAULT;
    let mut epf_channel_scale = JXL_EPF_CHANNEL_SCALE_DEFAULT;
    let mut epf_sigma_quant_mul = 0.46_f32;
    let mut epf_sigma_pass0_scale = 0.9_f32;
    let mut epf_sigma_pass2_scale = 6.5_f32;
    let mut epf_sigma_border_sad_mul = 2.0_f32 / 3.0_f32;
    let rf_all_default = br.read_bits(1)? == 1;
    if !rf_all_default {
        gab = br.read_bits(1)? == 1;
        if gab {
            let gab_custom = br.read_bits(1)? == 1;
            if gab_custom {
                for ch_w in &mut gab_weights {
                    for w in ch_w {
                        *w = f16_bits_to_f32(br.read_bits(16)? as u16);
                    }
                }
            }
        }
        epf_iters = br.read_bits(2)? as u8;
        if epf_iters > 0 {
            if encoding == 0 {
                let epf_sharp_custom = br.read_bits(1)? == 1;
                if epf_sharp_custom {
                    for slot in &mut epf_sharp_lut {
                        *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                    }
                }
            }
            let epf_weight_custom = br.read_bits(1)? == 1;
            if epf_weight_custom {
                for slot in &mut epf_channel_scale {
                    *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                let _ = br.read_bits(32)?;
            }
            let epf_sigma_custom = br.read_bits(1)? == 1;
            if epf_sigma_custom {
                if encoding == 0 {
                    epf_sigma_quant_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                epf_sigma_pass0_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_pass2_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_border_sad_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
            }
            if encoding == 1 {
                let _ = br.read_bits(16)?;
            }
        }
        let _rf_extensions_sel = br.read_bits(2)?;
    }
    let _extensions_sel = br.read_bits(2)?;
    Ok(IsoJxlFrameHeader {
        frame_type,
        encoding,
        upsampling,
        ec_upsampling: [1; 4],
        lf_level: 0,
        use_lf_frame: false,
        num_passes,
        num_ds,
        pass_shifts,
        downsample,
        last_pass,
        x_qm_scale,
        b_qm_scale,
        gab,
        gab_weights,
        epf_iters,
        epf_sharp_lut,
        epf_channel_scale,
        epf_sigma_quant_mul,
        epf_sigma_pass0_scale,
        epf_sigma_pass2_scale,
        epf_sigma_border_sad_mul,
        flags: 0,
        have_crop: false,
        crop_x0: 0,
        crop_y0: 0,
        crop_width: 0,
        crop_height: 0,
        duration: 0,
        blending: IsoJxlBlendingInfo::default(),
        do_ycbcr: false,
        jpeg_upsampling: [0, 0, 0],
        is_last: _is_last,
        save_as_reference: 0,
    })
}

pub(super) const ISO_TOC_INLINE_CAP: usize = 64;

/// Logical section identifier inside an ISO/IEC 18181-1 frame `TOC`.
#[cfg(any(feature = "alloc", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IsoJxlSectionKind {
    LfGlobal,
    LfGroup(usize),
    HfGlobal,
    PassGroup { pass: usize, group: usize },
}

/// Parsed ISO/IEC 18181-1 multi-section `TOC` backed by [`IsoModBuffer`].
///
/// Maps logical section indices (`LfGlobal`, `LfGroup`, `HfGlobal`, `PassGroup`)
/// to `(byte_offset, byte_len)` pairs relative to the start of the frame payload
/// slice passed to `parse_iso_jxl_toc`.
pub(super) struct IsoJxlToc {
    pub(super) is_single: bool,
    #[cfg(any(feature = "alloc", test))]
    pub(super) num_lf_groups: usize,
    #[cfg(any(feature = "alloc", test))]
    pub(super) num_groups: usize,
    #[cfg(any(feature = "alloc", test))]
    pub(super) num_passes: usize,
    #[cfg(test)]
    pub(super) num_sections: usize,
    pub(super) data_start: usize,
    pub(super) total_bytes: usize,
    #[cfg(any(feature = "alloc", test))]
    pub(super) sections: IsoModBuffer<(usize, usize), ISO_TOC_INLINE_CAP>,
}

#[cfg(any(feature = "alloc", test))]
impl IsoJxlToc {
    pub(super) fn logical_index(&self, kind: IsoJxlSectionKind) -> Option<usize> {
        match kind {
            IsoJxlSectionKind::LfGlobal => Some(0),
            IsoJxlSectionKind::LfGroup(idx) => {
                if self.is_single {
                    if idx == 0 { Some(0) } else { None }
                } else if idx < self.num_lf_groups {
                    Some(1usize.checked_add(idx)?)
                } else {
                    None
                }
            }
            IsoJxlSectionKind::HfGlobal => {
                if self.is_single {
                    Some(0)
                } else {
                    1usize.checked_add(self.num_lf_groups)
                }
            }
            IsoJxlSectionKind::PassGroup { pass, group } => {
                if self.is_single {
                    if pass == 0 && group == 0 {
                        Some(0)
                    } else {
                        None
                    }
                } else if pass < self.num_passes && group < self.num_groups {
                    2usize
                        .checked_add(self.num_lf_groups)?
                        .checked_add(pass.checked_mul(self.num_groups)?)?
                        .checked_add(group)
                } else {
                    None
                }
            }
        }
    }

    pub(super) fn section_slice<'a>(
        &self,
        data: &'a [u8],
        kind: IsoJxlSectionKind,
    ) -> Result<&'a [u8], DiamError> {
        let idx = self.logical_index(kind).ok_or(DiamError::InvalidHeader)?;
        let &(offset, len) = self.sections.get(idx).ok_or(DiamError::InvalidHeader)?;
        let start = self
            .data_start
            .checked_add(offset)
            .ok_or(DiamError::InvalidHeader)?;
        let end = start.checked_add(len).ok_or(DiamError::InvalidHeader)?;
        data.get(start..end).ok_or(DiamError::UnexpectedEof)
    }

    pub(super) fn lf_global<'a>(&self, data: &'a [u8]) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::LfGlobal)
    }

    pub(super) fn lf_group<'a>(&self, data: &'a [u8], idx: usize) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::LfGroup(idx))
    }

    pub(super) fn hf_global<'a>(&self, data: &'a [u8]) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::HfGlobal)
    }

    pub(super) fn pass_group<'a>(
        &self,
        data: &'a [u8],
        pass: usize,
        group: usize,
    ) -> Result<&'a [u8], DiamError> {
        self.section_slice(data, IsoJxlSectionKind::PassGroup { pass, group })
    }

    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

#[inline]
pub(super) fn iso_jxl_ceil_log2_nonzero(x: u32) -> usize {
    if x == 0 {
        0
    } else {
        (32 - x.leading_zeros()) as usize
    }
}

/// Decodes an ISO/IEC 18181-1 Section 10.2 Lehmer permutation of length `size`
/// using the 8-context [`IsoModDecoder`].
pub(super) fn decode_iso_jxl_toc_permutation(
    br: &mut LsbBitReader<'_>,
    size: usize,
) -> Result<IsoModBuffer<usize, ISO_TOC_INLINE_CAP>, DiamError> {
    let mut dec = IsoModDecoder::parse(br, 8)?;
    dec.begin(br)?;
    let size_u32 = u32::try_from(size).map_err(|_| DiamError::InvalidHeader)?;
    let ctx_end = iso_jxl_ceil_log2_nonzero(size_u32).min(7);
    let end = dec.read_varint(br, ctx_end)? as usize;
    if end > size {
        return Err(DiamError::InvalidHeader);
    }

    let mut lehmer = IsoModBuffer::<usize, ISO_TOC_INLINE_CAP>::new(size)?;
    let mut last = 0u32;
    for i in 0..end {
        let ctx = iso_jxl_ceil_log2_nonzero(last).min(7);
        let val = dec.read_varint(br, ctx)?;
        let val_usize = val as usize;
        let rem = size.checked_sub(i).ok_or(DiamError::InvalidHeader)?;
        if val_usize >= rem {
            return Err(DiamError::InvalidHeader);
        }
        if let Some(slot) = lehmer.get_mut(i) {
            *slot = val_usize;
        }
        last = val;
    }

    let mut pool = IsoModBuffer::<usize, ISO_TOC_INLINE_CAP>::new(size)?;
    for i in 0..size {
        if let Some(slot) = pool.get_mut(i) {
            *slot = i;
        }
    }

    let mut perm = IsoModBuffer::<usize, ISO_TOC_INLINE_CAP>::new(size)?;
    let mut pool_len = size;
    for i in 0..size {
        let idx = *lehmer.get(i).ok_or(DiamError::InvalidHeader)?;
        if idx >= pool_len {
            return Err(DiamError::InvalidHeader);
        }
        let chosen = *pool.get(idx).ok_or(DiamError::InvalidHeader)?;
        if let Some(slot) = perm.get_mut(i) {
            *slot = chosen;
        }
        let last_idx = pool_len.saturating_sub(1);
        for j in idx..last_idx {
            let next = *pool.get(j + 1).ok_or(DiamError::InvalidHeader)?;
            if let Some(slot) = pool.get_mut(j) {
                *slot = next;
            }
        }
        pool_len = last_idx;
    }

    Ok(perm)
}

/// Parses an ISO/IEC 18181-1 single- or multi-section `TOC` (including optional
/// Lehmer permutation) into an [`IsoJxlToc`] backed by [`IsoModBuffer`].
pub(super) fn parse_iso_jxl_toc(
    br: &mut LsbBitReader<'_>,
    width: u32,
    height: u32,
    group_dim: u32,
    num_passes: u32,
) -> Result<IsoJxlToc, DiamError> {
    if width == 0 || height == 0 || group_dim == 0 || num_passes == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let w = width as usize;
    let h = height as usize;
    let gdim = group_dim as usize;
    let passes = num_passes as usize;

    let xsize_groups = w.div_ceil(gdim);
    let ysize_groups = h.div_ceil(gdim);
    let num_groups = xsize_groups
        .checked_mul(ysize_groups)
        .ok_or(DiamError::InvalidHeader)?;

    let lf_group_dim = gdim.checked_mul(8).ok_or(DiamError::InvalidHeader)?;
    let xsize_lf_groups = w.div_ceil(lf_group_dim);
    let ysize_lf_groups = h.div_ceil(lf_group_dim);
    let num_lf_groups = xsize_lf_groups
        .checked_mul(ysize_lf_groups)
        .ok_or(DiamError::InvalidHeader)?;

    let is_single = num_groups == 1 && passes == 1;
    let num_sections = if is_single {
        1usize
    } else {
        2usize
            .checked_add(num_lf_groups)
            .and_then(|v| v.checked_add(num_groups.checked_mul(passes)?))
            .ok_or(DiamError::InvalidHeader)?
    };

    let permuted_toc = br.read_bits(1)? == 1;
    let perm = if permuted_toc {
        Some(decode_iso_jxl_toc_permutation(br, num_sections)?)
    } else {
        None
    };

    br.bit_pos = br.bit_pos.next_multiple_of(8);

    let mut phys_sizes = IsoModBuffer::<u32, ISO_TOC_INLINE_CAP>::new(num_sections)?;
    for i in 0..num_sections {
        let entry_size = br.read_u32_var([10, 14, 22, 30], [0, 1024, 17408, 4_211_712])?;
        if let Some(slot) = phys_sizes.get_mut(i) {
            *slot = entry_size;
        }
    }

    br.bit_pos = br.bit_pos.next_multiple_of(8);
    let data_start = br.bit_pos / 8;
    let remaining_bytes = br.data.len().saturating_sub(data_start);

    let mut sections = IsoModBuffer::<(usize, usize), ISO_TOC_INLINE_CAP>::new(num_sections)?;
    let mut running_offset_u64 = 0u64;
    let remaining_bytes_u64 = remaining_bytes as u64;
    for i in 0..num_sections {
        let len_u32 = *phys_sizes.get(i).ok_or(DiamError::InvalidHeader)?;
        let len = len_u32 as usize;
        let next_offset_u64 = running_offset_u64
            .checked_add(u64::from(len_u32))
            .ok_or(DiamError::InvalidHeader)?;
        if next_offset_u64 > remaining_bytes_u64 {
            return Err(DiamError::InvalidHeader);
        }
        let running_offset =
            usize::try_from(running_offset_u64).map_err(|_| DiamError::InvalidHeader)?;
        let logical = if let Some(ref p) = perm {
            *p.get(i).ok_or(DiamError::InvalidHeader)?
        } else {
            i
        };
        if let Some(slot) = sections.get_mut(logical) {
            *slot = (running_offset, len);
        } else {
            return Err(DiamError::InvalidHeader);
        }
        running_offset_u64 = next_offset_u64;
    }
    let running_offset =
        usize::try_from(running_offset_u64).map_err(|_| DiamError::InvalidHeader)?;

    Ok(IsoJxlToc {
        is_single,
        #[cfg(any(feature = "alloc", test))]
        num_lf_groups,
        #[cfg(any(feature = "alloc", test))]
        num_groups,
        #[cfg(any(feature = "alloc", test))]
        num_passes: passes,
        #[cfg(test)]
        num_sections,
        data_start,
        total_bytes: running_offset,
        #[cfg(any(feature = "alloc", test))]
        sections,
    })
}

/// Decodes an IEEE 754 binary16 (`f16`) bit pattern into `f32` (`#![no_std]`).
pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e = e.saturating_sub(1);
            }
            (sign << 31) | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | 0x7F80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    let val = f32::from_bits(f32_bits);
    if val.is_finite() { val } else { 0.0 }
}

/// Strictly decodes an IEEE 754 binary16 (`f16`) bit pattern, rejecting `NaN` and `±Inf`.
#[cfg(test)]
pub(super) fn read_iso_jxl_f16_strict(br: &mut LsbBitReader<'_>) -> Result<f32, DiamError> {
    let bits = br.read_bits(16)? as u16;
    if (bits & 0x7C00) == 0x7C00 {
        return Err(DiamError::InvalidHeader);
    }
    Ok(f16_bits_to_f32(bits))
}

#[allow(clippy::struct_excessive_bools)]
/// Parses ISO/IEC 18181-1 `ImageMetadata` and aligns `br` to the next byte boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct IsoJxlImageMetadata {
    pub(super) orientation: u8,
    pub(super) bits_per_sample: u32,
    pub(super) exp_bits: u32,
    pub(super) num_extra: usize,
    pub(super) ec_is_alpha: [bool; 16],
    pub(super) ec_bits_per_sample: [u32; 16],
    pub(super) ec_exp_bits: [u32; 16],
    pub(super) ec_dim_shift: [u32; 16],
    pub(super) xyb_encoded: bool,
    pub(super) is_grey: bool,
    pub(super) alpha_index: Option<usize>,
    pub(super) alpha_associated: bool,
    pub(super) black_index: Option<usize>,
    pub(super) spot_index: Option<usize>,
    pub(super) have_animation: bool,
    pub(super) have_timecodes: bool,
    pub(super) colour_encoding: crate::jxl::icc::JxlColourEncoding,
    pub(super) has_custom_up2: bool,
    pub(super) has_custom_up4: bool,
    pub(super) has_custom_up8: bool,
}

impl Default for IsoJxlImageMetadata {
    fn default() -> Self {
        Self {
            orientation: 1,
            bits_per_sample: 8,
            exp_bits: 0,
            num_extra: 0,
            ec_is_alpha: [false; 16],
            ec_bits_per_sample: [8; 16],
            ec_exp_bits: [0; 16],
            ec_dim_shift: [0; 16],
            xyb_encoded: true,
            is_grey: false,
            alpha_index: None,
            alpha_associated: false,
            black_index: None,
            spot_index: None,
            have_animation: false,
            have_timecodes: false,
            colour_encoding: crate::jxl::icc::JxlColourEncoding::default(),
            has_custom_up2: false,
            has_custom_up4: false,
            has_custom_up8: false,
        }
    }
}

pub(super) fn read_iso_jxl_name(br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
    let len = br.read_u32_var([0, 4, 5, 10], [0, 0, 16, 48])?;
    if len > 1024 {
        return Err(DiamError::InvalidHeader);
    }
    for _ in 0..len {
        let _ = br.read_bits(8)?;
    }
    Ok(())
}

pub(super) fn read_iso_jxl_u64(br: &mut LsbBitReader<'_>) -> Result<u64, DiamError> {
    match br.read_bits(2)? {
        0 => Ok(0),
        1 => Ok(1 + u64::from(br.read_bits(4)?)),
        2 => Ok(17 + u64::from(br.read_bits(8)?)),
        _ => {
            let mut val = u64::from(br.read_bits(12)?);
            let mut shift = 12u32;
            loop {
                if br.read_bits(1)? == 0 {
                    break;
                }
                if shift == 60 {
                    val |= u64::from(br.read_bits(4)?) << 60;
                    break;
                }
                val |= u64::from(br.read_bits(8)?) << shift;
                shift += 8;
            }
            Ok(val)
        }
    }
}

pub(super) fn skip_iso_jxl_extensions(br: &mut LsbBitReader<'_>) -> Result<(), DiamError> {
    let ext_bits = read_iso_jxl_u64(br)?;
    if ext_bits == 0 {
        return Ok(());
    }
    let mut lens = [0u64; 64];
    let mut n = 0usize;
    let mut bits = ext_bits;
    while bits != 0 {
        if (bits & 1) != 0 {
            if let Some(slot) = lens.get_mut(n) {
                *slot = read_iso_jxl_u64(br)?;
            }
            n += 1;
        }
        bits >>= 1;
    }
    for &len in lens.iter().take(n) {
        let mut rem = len;
        while rem > 0 {
            let step = rem.min(32) as usize;
            let _ = br.read_bits(step)?;
            rem -= step as u64;
        }
    }
    Ok(())
}

pub(super) fn read_iso_jxl_custom_xy(br: &mut LsbBitReader<'_>) -> Result<(f32, f32), DiamError> {
    let ux = br.read_u32_var([16, 16, 17, 19], [0, 0, 0, 0])?;
    let uy = br.read_u32_var([16, 16, 17, 19], [0, 0, 0, 0])?;
    Ok((
        unpack_signed(ux) as f32 / 1_000_000.0,
        unpack_signed(uy) as f32 / 1_000_000.0,
    ))
}

pub(super) fn parse_iso_jxl_colour_encoding(
    br: &mut LsbBitReader<'_>,
) -> Result<(bool, crate::jxl::icc::JxlColourEncoding), DiamError> {
    use crate::jxl::icc::{
        JxlColorSpace, JxlColourEncoding, JxlPrimaries, JxlTransferFunction, JxlWhitePoint,
    };
    if br.read_bits(1)? == 1 {
        return Ok((false, JxlColourEncoding::default()));
    }
    let want_icc = br.read_bits(1)? == 1;
    let cs_raw = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
    let color_space = match cs_raw {
        0 => JxlColorSpace::Rgb,
        1 => JxlColorSpace::Grey,
        2 => JxlColorSpace::Xyb,
        _ => JxlColorSpace::Unknown,
    };
    let is_grey = cs_raw == 1;
    let mut enc = JxlColourEncoding {
        want_icc,
        color_space,
        ..JxlColourEncoding::default()
    };
    if want_icc {
        return Ok((is_grey, enc));
    }
    if cs_raw != 2 {
        let wp_raw = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
        enc.white_point = match wp_raw {
            1 => JxlWhitePoint::D65,
            2 => {
                let (x, y) = read_iso_jxl_custom_xy(br)?;
                JxlWhitePoint::Custom(x, y)
            }
            10 => JxlWhitePoint::E,
            11 => JxlWhitePoint::Dci,
            _ => JxlWhitePoint::D65,
        };
    }
    if cs_raw != 2 && cs_raw != 1 {
        let prim_raw = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
        enc.primaries = match prim_raw {
            1 => JxlPrimaries::Srgb,
            2 => JxlPrimaries::Custom {
                r: read_iso_jxl_custom_xy(br)?,
                g: read_iso_jxl_custom_xy(br)?,
                b: read_iso_jxl_custom_xy(br)?,
            },
            9 => JxlPrimaries::Rec2100,
            11 => JxlPrimaries::P3,
            _ => JxlPrimaries::Srgb,
        };
    }
    let have_gamma = br.read_bits(1)? == 1;
    if have_gamma {
        let g = br.read_bits(24)?;
        enc.transfer_function = JxlTransferFunction::Gamma(g as f32 / 10_000_000.0);
    } else {
        let tf_raw = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
        enc.transfer_function = match tf_raw {
            1 => JxlTransferFunction::Bt709,
            8 => JxlTransferFunction::Linear,
            13 => JxlTransferFunction::Srgb,
            16 => JxlTransferFunction::Pq,
            17 => JxlTransferFunction::Dci,
            18 => JxlTransferFunction::Hlg,
            _ => JxlTransferFunction::Unknown,
        };
    }
    enc.rendering_intent = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
    Ok((is_grey, enc))
}

pub(super) fn parse_iso_jxl_image_metadata(
    br: &mut LsbBitReader<'_>,
) -> Result<IsoJxlImageMetadata, DiamError> {
    if br.read_bits(1)? == 1 {
        br.bit_pos = br.bit_pos.next_multiple_of(8);
        return Ok(IsoJxlImageMetadata::default());
    }
    let mut orientation = 1u8;
    let mut have_animation = false;
    let mut have_timecodes = false;
    let extra_fields = br.read_bits(1)? == 1;
    if extra_fields {
        orientation = (br.read_bits(3)? as u8) + 1;
        let have_intr = br.read_bits(1)? == 1;
        if have_intr {
            let d8 = br.read_bits(1)?;
            if d8 == 1 {
                let _ = br.read_bits(5)?;
            } else {
                let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
            }
            let r = br.read_bits(3)?;
            if r == 0 {
                if d8 == 1 {
                    let _ = br.read_bits(5)?;
                } else {
                    let _ = br.read_u32_var([9, 13, 18, 30], [0, 0, 0, 0])?;
                }
            }
        }
        let have_preview = br.read_bits(1)? == 1;
        if have_preview {
            return Err(DiamError::UnsupportedFormat);
        }
        have_animation = br.read_bits(1)? == 1;
    }
    if have_animation {
        let _tps_numerator = br.read_u32_var([0, 0, 10, 30], [100, 1000, 1, 1])?;
        let _tps_denominator = br.read_u32_var([0, 0, 8, 10], [1, 1001, 1, 1])?;
        let _num_loops = br.read_u32_var([0, 3, 16, 32], [0, 0, 0, 0])?;
        have_timecodes = br.read_bits(1)? == 1;
    }
    let float_sample = br.read_bits(1)? == 1;
    let (bits_per_sample, exp_bits) = if float_sample {
        let bps = br.read_u32_var([0, 0, 0, 6], [32, 16, 24, 1])?;
        let eb = 1 + br.read_bits(4)?;
        if bps == 0 || bps > 32 || eb >= bps {
            return Err(DiamError::InvalidHeader);
        }
        (bps, eb)
    } else {
        let bps = br.read_u32_var([0, 0, 0, 6], [8, 10, 12, 1])?;
        if bps == 0 || bps > 31 {
            return Err(DiamError::InvalidHeader);
        }
        (bps, 0)
    };
    let _mod_16bit = if float_sample { 0 } else { br.read_bits(1)? };
    let num_extra = br.read_u32_var([0, 0, 4, 12], [0, 1, 2, 1])? as usize;
    if num_extra > 16 {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut ec_is_alpha = [false; 16];
    let mut ec_bits_per_sample = [8u32; 16];
    let mut ec_exp_bits = [0u32; 16];
    let mut ec_dim_shift = [0u32; 16];
    let mut alpha_index = None;
    let mut alpha_associated = false;
    let mut black_index = None;
    let mut spot_index = None;
    for i in 0..num_extra {
        let default_alpha = br.read_bits(1)? == 1;
        if default_alpha {
            if let Some(s) = ec_is_alpha.get_mut(i) {
                *s = true;
            }
            if alpha_index.is_none() {
                alpha_index = Some(i);
            }
            continue;
        }
        let ty = br.read_u32_var([0, 0, 4, 6], [0, 1, 2, 18])?;
        let ec_float = br.read_bits(1)? == 1;
        let (bps, eb) = if ec_float {
            let b = br.read_u32_var([0, 0, 0, 6], [32, 16, 24, 1])?;
            let e = 1 + br.read_bits(4)?;
            if b == 0 || b > 32 || e >= b {
                return Err(DiamError::InvalidHeader);
            }
            (b, e)
        } else {
            let b = br.read_u32_var([0, 0, 0, 6], [8, 10, 12, 1])?;
            if b == 0 || b > 31 {
                return Err(DiamError::InvalidHeader);
            }
            (b, 0)
        };
        let dim_shift = br.read_u32_var([0, 0, 0, 3], [0, 3, 4, 1])?;
        read_iso_jxl_name(br)?;
        match ty {
            0 => {
                let assoc = br.read_bits(1)? == 1;
                if let Some(s) = ec_is_alpha.get_mut(i) {
                    *s = true;
                }
                if alpha_index.is_none() {
                    alpha_index = Some(i);
                    alpha_associated = assoc;
                }
            }
            2 => {
                // SpotColor: 4 x 32-bit float (red, green, blue, solidity) per ISO/IEC 18181-1.
                for _ in 0..4 {
                    let _ = br.read_bits(32)?;
                }
                if spot_index.is_none() {
                    spot_index = Some(i);
                }
            }
            3 => {
                // kBlack (CMYK key channel).
                if black_index.is_none() {
                    black_index = Some(i);
                }
            }
            5 => {
                let _ = br.read_u32_var([0, 2, 4, 8], [1, 0, 3, 19])?;
            }
            _ => {}
        }
        if let Some(s) = ec_bits_per_sample.get_mut(i) {
            *s = bps;
        }
        if let Some(s) = ec_exp_bits.get_mut(i) {
            *s = eb;
        }
        if let Some(s) = ec_dim_shift.get_mut(i) {
            *s = dim_shift;
        }
    }
    let xyb_encoded = br.read_bits(1)? == 1;
    let (is_grey, mut colour_encoding) = parse_iso_jxl_colour_encoding(br)?;
    if extra_fields {
        let tm_default = br.read_bits(1)? == 1;
        if !tm_default {
            let it_raw = br.read_bits(16)? as u16;
            let mn_raw = br.read_bits(16)? as u16;
            let _rel_exp = br.read_bits(1)?;
            let _linear_below = br.read_bits(16)?;
            colour_encoding.intensity_target = crate::jxl::icc::fp16_to_f32(it_raw);
            colour_encoding.min_nits = crate::jxl::icc::fp16_to_f32(mn_raw);
        }
    }
    skip_iso_jxl_extensions(br)?;
    let default_m = br.read_bits(1)? == 1;
    let mut has_custom_up2 = false;
    let mut has_custom_up4 = false;
    let mut has_custom_up8 = false;
    if !default_m {
        if xyb_encoded {
            for _ in 0..16 {
                let _ = br.read_bits(16)?;
            }
        }
        let cw_mask = br.read_bits(3)?;
        if (cw_mask & 1) != 0 {
            has_custom_up2 = true;
            for _ in 0..15 {
                let _ = br.read_bits(16)?;
            }
        }
        if (cw_mask & 2) != 0 {
            has_custom_up4 = true;
            for _ in 0..55 {
                let _ = br.read_bits(16)?;
            }
        }
        if (cw_mask & 4) != 0 {
            has_custom_up8 = true;
            for _ in 0..210 {
                let _ = br.read_bits(16)?;
            }
        }
    }
    br.bit_pos = br.bit_pos.next_multiple_of(8);
    Ok(IsoJxlImageMetadata {
        orientation,
        bits_per_sample,
        exp_bits,
        num_extra,
        ec_is_alpha,
        ec_bits_per_sample,
        ec_exp_bits,
        ec_dim_shift,
        xyb_encoded,
        is_grey,
        alpha_index,
        alpha_associated,
        black_index,
        spot_index,
        have_animation,
        have_timecodes,
        colour_encoding,
        has_custom_up2,
        has_custom_up4,
        has_custom_up8,
    })
}

pub(super) fn parse_iso_jxl_blending_info(
    br: &mut LsbBitReader<'_>,
    has_extra: bool,
    have_crop: bool,
    parent_resets: Option<bool>,
) -> Result<(IsoJxlBlendingInfo, bool), DiamError> {
    let mode_raw = br.read_u32_var([0, 0, 0, 2], [0, 1, 2, 3])?;
    let mode = match mode_raw {
        0 => IsoJxlBlendMode::Replace,
        1 => IsoJxlBlendMode::Add,
        2 => IsoJxlBlendMode::Blend,
        3 => IsoJxlBlendMode::AlphaWeightedAdd,
        4 => IsoJxlBlendMode::Mul,
        _ => return Err(DiamError::InvalidHeader),
    };
    let mut alpha_channel = 0u8;
    let mut clamp = false;
    if has_extra && (mode == IsoJxlBlendMode::Blend || mode == IsoJxlBlendMode::AlphaWeightedAdd) {
        alpha_channel = br.read_u32_var([0, 0, 0, 3], [0, 1, 2, 3])? as u8;
        clamp = br.read_bits(1)? == 1;
    } else if mode == IsoJxlBlendMode::Mul {
        clamp = br.read_bits(1)? == 1;
    }
    let resets = parent_resets.unwrap_or(mode == IsoJxlBlendMode::Replace && !have_crop);
    let source = if resets { 0 } else { br.read_bits(2)? as u8 };
    Ok((
        IsoJxlBlendingInfo {
            mode,
            alpha_channel,
            clamp,
            source,
        },
        mode == IsoJxlBlendMode::Replace && !have_crop,
    ))
}

/// Parses an ISO/IEC 18181-1 `FrameHeader` with image metadata context.
pub(super) fn parse_iso_jxl_frame_header_with_meta(
    br: &mut LsbBitReader<'_>,
    meta: &IsoJxlImageMetadata,
) -> Result<(IsoJxlFrameHeader, u32), DiamError> {
    let all_default = br.read_bits(1)? == 1;
    if all_default {
        return Ok((
            IsoJxlFrameHeader {
                frame_type: 0,
                encoding: 0,
                upsampling: 1,
                ec_upsampling: [1; 4],
                lf_level: 0,
                use_lf_frame: false,
                num_passes: 1,
                num_ds: 0,
                pass_shifts: [0; 11],
                downsample: [1; 4],
                last_pass: [0; 4],
                x_qm_scale: 3,
                b_qm_scale: 2,
                gab: true,
                gab_weights: JXL_GAB_DEFAULT_WEIGHTS,
                epf_iters: 2,
                epf_sharp_lut: JXL_EPF_SHARP_LUT_DEFAULT,
                epf_channel_scale: JXL_EPF_CHANNEL_SCALE_DEFAULT,
                epf_sigma_quant_mul: 0.46,
                epf_sigma_pass0_scale: 0.9,
                epf_sigma_pass2_scale: 6.5,
                epf_sigma_border_sad_mul: 2.0 / 3.0,
                flags: 0,
                have_crop: false,
                crop_x0: 0,
                crop_y0: 0,
                crop_width: 0,
                crop_height: 0,
                duration: 0,
                blending: IsoJxlBlendingInfo::default(),
                do_ycbcr: false,
                jpeg_upsampling: [0, 0, 0],
                is_last: true,
                save_as_reference: 0,
            },
            256,
        ));
    }
    let frame_type = br.read_bits(2)? as u8;
    let encoding = br.read_bits(1)? as u8;
    let flags = read_iso_jxl_u64(br)?;
    if (flags & !0xB1) != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    let do_ycbcr = !meta.xyb_encoded && br.read_bits(1)? == 1;
    let jpeg_upsampling = if do_ycbcr && (flags & 0x20) == 0 {
        [
            br.read_bits(2)? as u8,
            br.read_bits(2)? as u8,
            br.read_bits(2)? as u8,
        ]
    } else {
        [0, 0, 0]
    };
    let upsampling = match br.read_bits(2)? {
        0 => 1u8,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let mut ec_upsampling = [1u8; 4];
    for idx in 0..meta.num_extra {
        let ec_up = match br.read_bits(2)? {
            0 => 1u8,
            1 => 2,
            2 => 4,
            _ => 8,
        };
        if let Some(slot) = ec_upsampling.get_mut(idx) {
            *slot = ec_up;
        }
    }
    let group_size_shift = if encoding == 1 { br.read_bits(2)? } else { 1 };
    if group_size_shift > 3 {
        return Err(DiamError::InvalidHeader);
    }
    let group_dim = 128u32 << group_size_shift;
    let (x_qm_scale, b_qm_scale) = if meta.xyb_encoded && encoding == 0 {
        (br.read_bits(3)? as u8, br.read_bits(3)? as u8)
    } else {
        let xq = if meta.xyb_encoded && encoding == 0 {
            3
        } else {
            2
        };
        (xq, 2)
    };
    let (num_passes, num_ds, pass_shifts, downsample, last_pass) = if frame_type != 2 {
        parse_iso_jxl_passes(br)?
    } else {
        (1, 0, [0; 11], [1; 4], [0; 4])
    };
    let lf_level = if frame_type == 1 {
        1 + br.read_bits(2)? as u8
    } else {
        0
    };
    let use_lf_frame = frame_type == 0 && (flags & 0x02) != 0;
    let have_crop = frame_type != 1 && br.read_bits(1)? == 1;
    let mut crop_x0 = 0i32;
    let mut crop_y0 = 0i32;
    let mut crop_width = 0u32;
    let mut crop_height = 0u32;
    if have_crop {
        if frame_type != 2 {
            crop_x0 = unpack_signed(br.read_u32_var([8, 11, 14, 30], [0, 256, 2304, 18688])?);
            crop_y0 = unpack_signed(br.read_u32_var([8, 11, 14, 30], [0, 256, 2304, 18688])?);
        }
        crop_width = br.read_u32_var([8, 11, 14, 30], [0, 256, 2304, 18688])?;
        crop_height = br.read_u32_var([8, 11, 14, 30], [0, 256, 2304, 18688])?;
        if crop_width == 0 || crop_height == 0 {
            return Err(DiamError::InvalidHeader);
        }
    }
    let is_normal = frame_type == 0 || frame_type == 3;
    let mut blending = IsoJxlBlendingInfo::default();
    let mut duration = 0u32;
    if is_normal {
        let (b, resets) = parse_iso_jxl_blending_info(br, meta.num_extra > 0, have_crop, None)?;
        blending = b;
        for _ in 0..meta.num_extra {
            let _ = parse_iso_jxl_blending_info(br, meta.num_extra > 0, have_crop, Some(resets))?;
        }
        if meta.have_animation {
            duration = br.read_u32_var([0, 0, 8, 32], [0, 1, 0, 0])?;
            if meta.have_timecodes {
                let _ = br.read_bits(32)?;
            }
        }
    }
    let is_last = is_normal && br.read_bits(1)? == 1;
    let save_as_reference = if frame_type != 1 && !is_last {
        br.read_bits(2)? as u8
    } else {
        0
    };
    if frame_type == 2 || (!is_last && frame_type != 1) {
        let _save_before_ct = br.read_bits(1)?;
    }
    read_iso_jxl_name(br)?;
    let mut gab = true;
    let mut gab_weights = JXL_GAB_DEFAULT_WEIGHTS;
    let mut epf_iters = 2u8;
    let mut epf_sharp_lut = JXL_EPF_SHARP_LUT_DEFAULT;
    let mut epf_channel_scale = JXL_EPF_CHANNEL_SCALE_DEFAULT;
    let mut epf_sigma_quant_mul = 0.46_f32;
    let mut epf_sigma_pass0_scale = 0.9_f32;
    let mut epf_sigma_pass2_scale = 6.5_f32;
    let mut epf_sigma_border_sad_mul = 2.0_f32 / 3.0_f32;
    let rf_all_default = br.read_bits(1)? == 1;
    if !rf_all_default {
        gab = br.read_bits(1)? == 1;
        if gab && br.read_bits(1)? == 1 {
            for ch_w in &mut gab_weights {
                for w in ch_w {
                    *w = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
            }
        }
        epf_iters = br.read_bits(2)? as u8;
        if epf_iters > 0 {
            if encoding == 0 && br.read_bits(1)? == 1 {
                for slot in &mut epf_sharp_lut {
                    *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
            }
            if br.read_bits(1)? == 1 {
                for slot in &mut epf_channel_scale {
                    *slot = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                let _ = br.read_bits(32)?;
            }
            if br.read_bits(1)? == 1 {
                if encoding == 0 {
                    epf_sigma_quant_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
                }
                epf_sigma_pass0_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_pass2_scale = f16_bits_to_f32(br.read_bits(16)? as u16);
                epf_sigma_border_sad_mul = f16_bits_to_f32(br.read_bits(16)? as u16);
            }
            if encoding == 1 {
                let _ = br.read_bits(16)?;
            }
        }
        skip_iso_jxl_extensions(br)?;
    }
    skip_iso_jxl_extensions(br)?;
    Ok((
        IsoJxlFrameHeader {
            frame_type,
            encoding,
            upsampling,
            ec_upsampling,
            lf_level,
            use_lf_frame,
            num_passes,
            num_ds,
            pass_shifts,
            downsample,
            last_pass,
            x_qm_scale,
            b_qm_scale,
            gab,
            gab_weights,
            epf_iters,
            epf_sharp_lut,
            epf_channel_scale,
            epf_sigma_quant_mul,
            epf_sigma_pass0_scale,
            epf_sigma_pass2_scale,
            epf_sigma_border_sad_mul,
            flags,
            have_crop,
            crop_x0,
            crop_y0,
            crop_width,
            crop_height,
            duration,
            blending,
            do_ycbcr,
            jpeg_upsampling,
            is_last,
            save_as_reference,
        },
        group_dim,
    ))
}

/// Writes an ISO/IEC 18181-1 VarDCT `FrameHeader` with `do_ycbcr = true` and `jpeg_upsampling`.
///
/// Assumes the preceding `ImageMetadata` was written with `xyb_encoded = false`.
#[cfg(feature = "alloc")]
pub(super) fn write_iso_ycbcr_frame_header(
    bw: &mut LsbBitWriter<'_>,
    jpeg_upsampling: [u8; 3],
) -> Result<(), DiamError> {
    bw.write_bits(1, 0)?; // all_default = 0
    bw.write_bits(2, 0)?; // frame_type = RegularFrame
    bw.write_bits(1, 0)?; // encoding = VarDCT
    bw.write_bits(2, 0)?; // flags = 0 (U64 selector 0)
    bw.write_bits(1, 1)?; // do_ycbcr = 1
    for &u in &jpeg_upsampling {
        bw.write_bits(2, u32::from(u & 3))?;
    }
    bw.write_bits(2, 0)?; // upsampling = 1x
    bw.write_bits(2, 0)?; // passes: num_passes = 1
    bw.write_bits(1, 0)?; // is_last = 1 (or single frame)
    bw.write_bits(1, 0)?; // have_crop = 0
    bw.write_bits(2, 0)?; // blending mode = kReplace
    bw.write_bits(2, 0)?; // name_len = 0 (U32 selector 0)
    bw.write_bits(1, 1)?; // restoration_filter all_default = 1
    bw.write_bits(2, 0)?; // extensions = 0
    bw.zero_pad_to_byte()?;
    Ok(())
}