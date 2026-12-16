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

//! Pure-Rust `#![no_std]` WebP (`VP8L` lossless decode/encode; container header inspection for
//! `VP8`, `VP8X`, `ANIM`, `ANMF`, `ALPH`, `EXIF`, and `ICCP`) implementation.

use diam_img_core::{
    AnimatedPolicy, Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport,
    Orientation, SecurityPolicy, SecurityProfile, checked_rgba_bytes, identify_icc_profile,
    parse_exif_orientation,
};

use crate::bitstream::{
    ByteReader, LsbBitReader, LsbBitWriter, SliceWriter, le_u16_at, le_u24_at, le_u32_at, s_at,
    s_copy, s_get, s_set,
};

const VP8L_SIG: u8 = 0x2F;
const VP8_KEYFRAME_START: [u8; 3] = [0x9D, 0x01, 0x2A];

struct WebpHeaderInfo {
    width: u32,
    height: u32,
    is_animated: bool,
    color_space: CanonicalColorSpace,
    orientation: Orientation,
    stripped_metadata_bytes: usize,
    stripped_chunk_count: u32,
    stripped_icc_bytes: usize,
    stripped_trailing_bytes: usize,
    payload_kind: WebpPayloadKind,
    vp8_offset: usize,
    vp8_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WebpPayloadKind {
    Vp8,
    Vp8L,
}

fn inspect_webp_internal(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<WebpHeaderInfo, DiamError> {
    if input.len() < 12 || input.get(..4) != Some(b"RIFF") || input.get(8..12) != Some(b"WEBP") {
        return Err(DiamError::InvalidHeader);
    }

    let mut r = ByteReader::new(input.get(4..).ok_or(DiamError::UnexpectedEof)?);
    let riff_size = usize::try_from(r.read_u32_le()?).map_err(|_| DiamError::DimensionOverflow)?;
    if riff_size < 4 {
        return Err(DiamError::InvalidHeader);
    }
    let riff_end = 8usize
        .checked_add(riff_size)
        .ok_or(DiamError::DimensionOverflow)?;
    if riff_end > input.len() {
        return Err(DiamError::UnexpectedEof);
    }
    let trailing = input.len().saturating_sub(riff_end);

    let mut info = WebpHeaderInfo {
        width: 0,
        height: 0,
        is_animated: false,
        color_space: CanonicalColorSpace::Srgb,
        orientation: Orientation::Normal,
        stripped_metadata_bytes: 0,
        stripped_chunk_count: 0,
        stripped_icc_bytes: 0,
        stripped_trailing_bytes: trailing,
        payload_kind: WebpPayloadKind::Vp8L,
        vp8_offset: 0,
        vp8_len: 0,
    };

    let mut pos = 12usize;
    let mut found_image = false;
    let mut chunk_guard = 0usize;

    while pos + 8 <= riff_end {
        chunk_guard += 1;
        if chunk_guard > 4096 {
            return Err(DiamError::CorruptBitstream);
        }
        let fourcc = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
        let chunk_len = usize::try_from(le_u32_at(input, pos + 4)?)
            .map_err(|_| DiamError::DimensionOverflow)?;
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(chunk_len)
            .ok_or(DiamError::DimensionOverflow)?;
        if data_end > riff_end {
            return Err(DiamError::UnexpectedEof);
        }
        let chunk_data = input
            .get(data_start..data_end)
            .ok_or(DiamError::UnexpectedEof)?;
        let padded_end = data_end + (chunk_len & 1);
        pos = padded_end.min(riff_end);

        match fourcc {
            b"VP8X" => {
                if chunk_len < 10 {
                    return Err(DiamError::InvalidHeader);
                }
                let flags = s_at(chunk_data, 0)?;
                let w = 1 + le_u24_at(chunk_data, 4)?;
                let h = 1 + le_u24_at(chunk_data, 7)?;
                policy.validate_dimensions(w, h)?;
                info.width = w;
                info.height = h;
                if (flags & 0x02) != 0 {
                    info.is_animated = true;
                    if policy.animated == AnimatedPolicy::Reject {
                        return Err(DiamError::AnimationRejected);
                    }
                }
            }
            b"ANIM" => {
                info.is_animated = true;
                if policy.animated == AnimatedPolicy::Reject {
                    return Err(DiamError::AnimationRejected);
                }
                info.stripped_metadata_bytes += chunk_len;
                info.stripped_chunk_count += 1;
            }
            b"ANMF" => {
                info.is_animated = true;
                if policy.animated == AnimatedPolicy::Reject {
                    return Err(DiamError::AnimationRejected);
                }
                if !found_image && chunk_len > 16 {
                    // First frame payload starts at offset 16 inside ANMF
                    let frame_sub = chunk_data.get(16..).ok_or(DiamError::UnexpectedEof)?;
                    if frame_sub.len() >= 8 {
                        let sub_fourcc = frame_sub.get(0..4).ok_or(DiamError::UnexpectedEof)?;
                        let sub_len = usize::try_from(le_u32_at(frame_sub, 4)?)
                            .map_err(|_| DiamError::DimensionOverflow)?;
                        let sub_start = data_start + 16 + 8;
                        if sub_start.saturating_add(sub_len) <= data_end
                            && let Some(sub_payload) = frame_sub.get(8..8 + sub_len)
                        {
                            if sub_fourcc == b"VP8L" {
                                let (w, h) = parse_vp8l_dims(sub_payload)?;
                                policy.validate_dimensions(w, h)?;
                                info.width = w;
                                info.height = h;
                                info.payload_kind = WebpPayloadKind::Vp8L;
                                info.vp8_offset = sub_start;
                                info.vp8_len = sub_len;
                                found_image = true;
                            } else if sub_fourcc == b"VP8 " {
                                let (w, h) = parse_vp8_dims(sub_payload)?;
                                policy.validate_dimensions(w, h)?;
                                info.width = w;
                                info.height = h;
                                info.payload_kind = WebpPayloadKind::Vp8;
                                info.vp8_offset = sub_start;
                                info.vp8_len = sub_len;
                                found_image = true;
                            }
                        }
                    }
                }
            }
            b"ALPH" => {}
            b"VP8L" => {
                if !found_image {
                    let (w, h) = parse_vp8l_dims(chunk_data)?;
                    policy.validate_dimensions(w, h)?;
                    info.width = w;
                    info.height = h;
                    info.payload_kind = WebpPayloadKind::Vp8L;
                    info.vp8_offset = data_start;
                    info.vp8_len = chunk_len;
                    found_image = true;
                }
            }
            b"VP8 " => {
                if !found_image {
                    let (w, h) = parse_vp8_dims(chunk_data)?;
                    policy.validate_dimensions(w, h)?;
                    info.width = w;
                    info.height = h;
                    info.payload_kind = WebpPayloadKind::Vp8;
                    info.vp8_offset = data_start;
                    info.vp8_len = chunk_len;
                    found_image = true;
                }
            }
            b"ICCP" => {
                if let Some(matched) = identify_icc_profile(chunk_data) {
                    info.color_space = matched;
                }
                info.stripped_icc_bytes += chunk_len;
                info.stripped_chunk_count += 1;
            }
            b"EXIF" => {
                if policy.allow_orientation && policy.profile == SecurityProfile::Standard {
                    info.orientation = parse_exif_orientation(chunk_data);
                }
                info.stripped_metadata_bytes += chunk_len;
                info.stripped_chunk_count += 1;
            }
            _ => {
                info.stripped_metadata_bytes += chunk_len;
                info.stripped_chunk_count += 1;
            }
        }
    }

    if !found_image {
        return Err(DiamError::InvalidHeader);
    }

    Ok(info)
}

fn parse_vp8l_dims(data: &[u8]) -> Result<(u32, u32), DiamError> {
    if data.len() < 5 || s_at(data, 0)? != VP8L_SIG {
        return Err(DiamError::InvalidHeader);
    }
    let bits = le_u32_at(data, 1)?;
    let w = (bits & 0x3FFF) + 1;
    let h = ((bits >> 14) & 0x3FFF) + 1;
    let version = (bits >> 29) & 0x07;
    if version != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    Ok((w, h))
}

fn parse_vp8_dims(data: &[u8]) -> Result<(u32, u32), DiamError> {
    if data.len() < 10 {
        return Err(DiamError::InvalidHeader);
    }
    let frame_tag = le_u24_at(data, 0)?;
    if (frame_tag & 1) != 0 {
        return Err(DiamError::UnsupportedFormat);
    }
    if data.get(3..6) != Some(&VP8_KEYFRAME_START) {
        return Err(DiamError::InvalidHeader);
    }
    let w = u32::from(le_u16_at(data, 6)? & 0x3FFF);
    let h = u32::from(le_u16_at(data, 8)? & 0x3FFF);
    if w == 0 || h == 0 {
        return Err(DiamError::InvalidHeader);
    }
    Ok((w, h))
}

/// Inspects a WebP stream header without allocating pixel buffers.
pub fn inspect_webp(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_webp_internal(input, policy)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::WebP,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
        color_space: info.color_space,
        orientation_applied: info.orientation,
        stripped_metadata_bytes: info.stripped_metadata_bytes,
        stripped_chunk_count: info.stripped_chunk_count,
        stripped_icc_bytes: info.stripped_icc_bytes,
        stripped_trailing_bytes: info.stripped_trailing_bytes,
        was_animated: info.is_animated,
        peak_arena_bytes: 0,
    })
}

/// Decodes a lossless WebP (`VP8L`) stream into `dst_rgba`.
///
/// Lossy `VP8` bitstreams are validated by [`inspect_webp`] for dimensions and metadata
/// presence, then rejected here with [`DiamError::UnsupportedFormat`].
pub fn decode_webp_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_webp_internal(input, policy)?;
    let required = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < required {
        return Err(DiamError::OutputBufferTooSmall);
    }

    let payload = input
        .get(info.vp8_offset..info.vp8_offset + info.vp8_len)
        .ok_or(DiamError::UnexpectedEof)?;

    match info.payload_kind {
        WebpPayloadKind::Vp8L => {
            decode_vp8l_image(payload, info.width, info.height, arena, dst_rgba)?;
        }
        WebpPayloadKind::Vp8 => {
            crate::vp8::decode_vp8_rgba(payload, info.width, info.height, arena, dst_rgba)?;
        }
    }

    Ok(ImageMetadataReport {
        input_format: ImageFormat::WebP,
        output_format: policy.output_format,
        input_width: info.width,
        input_height: info.height,
        output_width: info.width,
        output_height: info.height,
        color_space: info.color_space,
        orientation_applied: info.orientation,
        stripped_metadata_bytes: info.stripped_metadata_bytes,
        stripped_chunk_count: info.stripped_chunk_count,
        stripped_icc_bytes: info.stripped_icc_bytes,
        stripped_trailing_bytes: info.stripped_trailing_bytes,
        was_animated: info.is_animated,
        peak_arena_bytes: arena.peak(),
    })
}

// ================================
// VP8L Lossless Decoder & Encoder
// ================================

const VP8L_MAX_BITS: usize = 15;
const VP8L_CODELEN_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const VP8L_DISTANCE_MAP: [(i8, i8); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

#[derive(Clone, Copy)]
enum Vp8lTree {
    Constant(u16),
    Two([u16; 2]),
    Full {
        counts: [u16; VP8L_MAX_BITS + 1],
        sym_offset: usize,
        sym_len: usize,
    },
}

impl Vp8lTree {
    fn build(
        lengths: &[u8],
        sym_pool: &mut [u8],
        sym_offset: usize,
    ) -> Result<(Self, usize), DiamError> {
        let mut nonzero = 0usize;
        let mut single_sym = 0u16;
        for (s, &l) in lengths.iter().enumerate() {
            if l > 0 {
                nonzero += 1;
                single_sym = s as u16;
            }
        }
        if nonzero == 0 {
            return Ok((Self::Constant(0), 0));
        }
        if nonzero == 1 {
            return Ok((Self::Constant(single_sym), 0));
        }
        let mut counts = [0u16; VP8L_MAX_BITS + 1];
        for &l in lengths {
            let lu = usize::from(l);
            if lu > VP8L_MAX_BITS {
                return Err(DiamError::CorruptBitstream);
            }
            if lu > 0
                && let Some(c) = counts.get_mut(lu)
            {
                *c = c.saturating_add(1);
            }
        }
        let mut left = 1i32;
        for len in 1..=VP8L_MAX_BITS {
            left <<= 1;
            left -= i32::from(s_get(&counts, len));
            if left < 0 {
                return Err(DiamError::CorruptBitstream);
            }
        }
        let mut offsets = [0u16; VP8L_MAX_BITS + 1];
        let mut acc = 0u16;
        for len in 1..=VP8L_MAX_BITS {
            s_set(&mut offsets, len, acc);
            acc = acc.saturating_add(s_get(&counts, len));
        }
        let sym_len = usize::from(acc);
        let used_bytes = sym_len.saturating_mul(2);
        if sym_offset.saturating_add(used_bytes) > sym_pool.len() {
            return Err(DiamError::ArenaExhausted);
        }
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let lu = usize::from(l);
                let idx = usize::from(s_get(&offsets, lu));
                s_set(&mut offsets, lu, idx as u16 + 1);
                if idx >= sym_len {
                    return Err(DiamError::CorruptBitstream);
                }
                s_copy(sym_pool, sym_offset + idx * 2, &(sym as u16).to_le_bytes())?;
            }
        }
        Ok((
            Self::Full {
                counts,
                sym_offset,
                sym_len,
            },
            used_bytes,
        ))
    }

    fn decode(&self, br: &mut LsbBitReader<'_>, sym_pool: &[u8]) -> Result<u16, DiamError> {
        match self {
            Self::Constant(sym) => Ok(*sym),
            Self::Two([s0, s1]) => {
                let bit = br.read_bits(1)?;
                Ok(if bit == 0 { *s0 } else { *s1 })
            }
            Self::Full {
                counts,
                sym_offset,
                sym_len,
            } => {
                let mut code = 0i32;
                let mut first = 0i32;
                let mut index = 0i32;
                for len in 1..=VP8L_MAX_BITS {
                    code |= br.read_bits(1)? as i32;
                    let count = i32::from(s_get(counts, len));
                    if code - count < first {
                        let idx = usize::try_from(index + (code - first))
                            .map_err(|_| DiamError::CorruptBitstream)?;
                        if idx >= *sym_len {
                            return Err(DiamError::CorruptBitstream);
                        }
                        let byte_off = sym_offset + idx * 2;
                        let b0 = *sym_pool.get(byte_off).ok_or(DiamError::CorruptBitstream)?;
                        let b1 = *sym_pool
                            .get(byte_off + 1)
                            .ok_or(DiamError::CorruptBitstream)?;
                        return Ok(u16::from_le_bytes([b0, b1]));
                    }
                    index += count;
                    first += count;
                    first <<= 1;
                    code <<= 1;
                }
                Err(DiamError::CorruptBitstream)
            }
        }
    }
}

fn read_vp8l_prefix_code(
    br: &mut LsbBitReader<'_>,
    alphabet_size: usize,
    sym_pool: &mut [u8],
    sym_offset: usize,
) -> Result<(Vp8lTree, usize), DiamError> {
    if alphabet_size > 2328 {
        return Err(DiamError::CorruptBitstream);
    }
    let is_simple = br.read_bits(1)?;
    if is_simple == 1 {
        let num_syms = br.read_bits(1)? + 1;
        let is_first_8bits = br.read_bits(1)?;
        let sym0 = br.read_bits(if is_first_8bits == 1 { 8 } else { 1 })? as u16;
        if usize::from(sym0) >= alphabet_size {
            return Err(DiamError::CorruptBitstream);
        }
        if num_syms == 1 {
            return Ok((Vp8lTree::Constant(sym0), 0));
        }
        let sym1 = br.read_bits(8)? as u16;
        if usize::from(sym1) >= alphabet_size {
            return Err(DiamError::CorruptBitstream);
        }
        return Ok((Vp8lTree::Two([sym0, sym1]), 0));
    }

    let num_code_lengths = usize::try_from(br.read_bits(4)?).unwrap_or(0) + 4;
    if num_code_lengths > 19 {
        return Err(DiamError::CorruptBitstream);
    }
    let mut cl_lens = [0u8; 19];
    for &ord in VP8L_CODELEN_ORDER.iter().take(num_code_lengths) {
        s_set(&mut cl_lens, ord, br.read_bits(3)? as u8);
    }
    let mut cl_pool = [0u8; 19 * 2];
    let (cl_tree, _) = Vp8lTree::build(&cl_lens, &mut cl_pool, 0)?;

    let use_max_sym = br.read_bits(1)?;
    let max_symbol = if use_max_sym == 0 {
        alphabet_size
    } else {
        let len_nbits = 2 + 2 * usize::try_from(br.read_bits(3)?).unwrap_or(0);
        if len_nbits > 16 {
            return Err(DiamError::CorruptBitstream);
        }
        let m = 2 + usize::try_from(br.read_bits(len_nbits as u8)?).unwrap_or(0);
        if m > alphabet_size {
            return Err(DiamError::CorruptBitstream);
        }
        m
    };

    let mut code_lengths = [0u8; 2328];
    let mut prev_nonzero = 8u8;
    let mut sym = 0usize;
    let mut remaining_tokens = max_symbol;
    while sym < alphabet_size {
        if remaining_tokens == 0 {
            break;
        }
        remaining_tokens -= 1;
        let cl = cl_tree.decode(br, &cl_pool)?;
        match cl {
            0..=15 => {
                s_set(&mut code_lengths, sym, cl as u8);
                if cl != 0 {
                    prev_nonzero = cl as u8;
                }
                sym += 1;
            }
            16 => {
                let repeat = 3 + usize::try_from(br.read_bits(2)?).unwrap_or(0);
                for _ in 0..repeat {
                    if sym >= alphabet_size {
                        return Err(DiamError::CorruptBitstream);
                    }
                    s_set(&mut code_lengths, sym, prev_nonzero);
                    sym += 1;
                }
            }
            17 => {
                let repeat = 3 + usize::try_from(br.read_bits(3)?).unwrap_or(0);
                for _ in 0..repeat {
                    if sym >= alphabet_size {
                        return Err(DiamError::CorruptBitstream);
                    }
                    s_set(&mut code_lengths, sym, 0);
                    sym += 1;
                }
            }
            18 => {
                let repeat = 11 + usize::try_from(br.read_bits(7)?).unwrap_or(0);
                for _ in 0..repeat {
                    if sym >= alphabet_size {
                        return Err(DiamError::CorruptBitstream);
                    }
                    s_set(&mut code_lengths, sym, 0);
                    sym += 1;
                }
            }
            _ => return Err(DiamError::CorruptBitstream),
        }
    }

    Vp8lTree::build(
        code_lengths
            .get(..alphabet_size)
            .ok_or(DiamError::CorruptBitstream)?,
        sym_pool,
        sym_offset,
    )
}

#[derive(Clone, Copy)]
enum Vp8lTransform {
    Predictor { size_bits: u8 },
    Color { size_bits: u8 },
    SubtractGreen,
    ColorIndexing { num_colors: usize, width_bits: u8 },
}

fn decode_vp8l_image(
    data: &[u8],
    width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    if data.len() < 5 || s_at(data, 0)? != VP8L_SIG {
        return Err(DiamError::InvalidHeader);
    }
    decode_vp8l_raw_pixels(
        data.get(5..).ok_or(DiamError::InvalidHeader)?,
        width,
        height,
        arena,
        dst_rgba,
    )
}

fn vp8l_prefix_code_val(sym: u16, br: &mut LsbBitReader<'_>) -> Result<usize, DiamError> {
    let s = usize::from(sym);
    if s < 4 {
        return Ok(s + 1);
    }
    let extra_bits = (s - 2) >> 1;
    let offset = (2 + (s & 1)) << extra_bits;
    let extra = usize::try_from(br.read_bits(extra_bits as u8)?).unwrap_or(0);
    Ok(offset + extra + 1)
}

fn decode_vp8l_raw_pixels(
    bitstream: &[u8],
    width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let mut br = LsbBitReader::new(bitstream);
    let _ = decode_vp8l_layer(&mut br, width, width, height, arena, dst_rgba, 0)?;
    Ok(())
}

fn decode_vp8l_layer(
    br: &mut LsbBitReader<'_>,
    cur_width: u32,
    full_width: u32,
    height: u32,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
    depth: usize,
) -> Result<u32, DiamError> {
    if br.read_bits(1)? == 1 {
        if depth >= 4 {
            return Err(DiamError::CorruptBitstream);
        }
        let kind = br.read_bits(2)?;
        match kind {
            0 => {
                let sb = (br.read_bits(3)? + 2) as u8;
                let gw = cur_width.div_ceil(1 << sb);
                let gh = height.div_ceil(1 << sb);
                let grid_bytes = usize::try_from(gw)
                    .ok()
                    .and_then(|w| usize::try_from(gh).ok().and_then(|h| w.checked_mul(h)))
                    .and_then(|px| px.checked_mul(4))
                    .ok_or(DiamError::DimensionOverflow)?;
                arena.with_alloc(grid_bytes, |pred_mem, sub| {
                    decode_vp8l_pixel_data_opt(br, gw, gh, pred_mem, sub, false)?;
                    let mut w_cur = decode_vp8l_layer(
                        br,
                        cur_width,
                        full_width,
                        height,
                        sub,
                        dst_rgba,
                        depth + 1,
                    )?;
                    apply_vp8l_inverse_transform(
                        Vp8lTransform::Predictor { size_bits: sb },
                        &mut w_cur,
                        full_width,
                        height,
                        pred_mem,
                        sb,
                        &[],
                        0,
                        &[],
                        dst_rgba,
                    )?;
                    Ok(w_cur)
                })
            }
            1 => {
                let sb = (br.read_bits(3)? + 2) as u8;
                let gw = cur_width.div_ceil(1 << sb);
                let gh = height.div_ceil(1 << sb);
                let grid_bytes = usize::try_from(gw)
                    .ok()
                    .and_then(|w| usize::try_from(gh).ok().and_then(|h| w.checked_mul(h)))
                    .and_then(|px| px.checked_mul(4))
                    .ok_or(DiamError::DimensionOverflow)?;
                arena.with_alloc(grid_bytes, |color_mem, sub| {
                    decode_vp8l_pixel_data_opt(br, gw, gh, color_mem, sub, false)?;
                    let mut w_cur = decode_vp8l_layer(
                        br,
                        cur_width,
                        full_width,
                        height,
                        sub,
                        dst_rgba,
                        depth + 1,
                    )?;
                    apply_vp8l_inverse_transform(
                        Vp8lTransform::Color { size_bits: sb },
                        &mut w_cur,
                        full_width,
                        height,
                        &[],
                        0,
                        color_mem,
                        sb,
                        &[],
                        dst_rgba,
                    )?;
                    Ok(w_cur)
                })
            }
            2 => {
                let mut w_cur = decode_vp8l_layer(
                    br,
                    cur_width,
                    full_width,
                    height,
                    arena,
                    dst_rgba,
                    depth + 1,
                )?;
                apply_vp8l_inverse_transform(
                    Vp8lTransform::SubtractGreen,
                    &mut w_cur,
                    full_width,
                    height,
                    &[],
                    0,
                    &[],
                    0,
                    &[],
                    dst_rgba,
                )?;
                Ok(w_cur)
            }
            3 => {
                let num_colors = usize::try_from(br.read_bits(8)?).unwrap_or(0) + 1;
                let width_bits = if num_colors <= 2 {
                    3
                } else if num_colors <= 4 {
                    2
                } else if num_colors <= 16 {
                    1
                } else {
                    0
                };
                let pal_bytes = num_colors * 4;
                let mut palette_rgba = [0u8; 256 * 4];
                let mut pal_tmp = [0u8; 256 * 4];
                decode_vp8l_pixel_data_opt(
                    br,
                    num_colors as u32,
                    1,
                    pal_tmp
                        .get_mut(..pal_bytes)
                        .ok_or(DiamError::CorruptBitstream)?,
                    arena,
                    false,
                )?;
                let mut prev = [0u8; 4];
                for i in 0..num_colors {
                    for c in 0..4 {
                        let v = s_get(&pal_tmp, i * 4 + c).wrapping_add(s_get(&prev, c));
                        s_set(&mut palette_rgba, i * 4 + c, v);
                        s_set(&mut prev, c, v);
                    }
                }
                let packed_width = cur_width.div_ceil(1 << width_bits);
                let mut w_cur = decode_vp8l_layer(
                    br,
                    packed_width,
                    full_width,
                    height,
                    arena,
                    dst_rgba,
                    depth + 1,
                )?;
                apply_vp8l_inverse_transform(
                    Vp8lTransform::ColorIndexing {
                        num_colors,
                        width_bits,
                    },
                    &mut w_cur,
                    full_width,
                    height,
                    &[],
                    0,
                    &[],
                    0,
                    palette_rgba.get(..pal_bytes).unwrap_or(&[]),
                    dst_rgba,
                )?;
                Ok(w_cur)
            }
            _ => Err(DiamError::CorruptBitstream),
        }
    } else {
        let decoded_px_bytes = usize::try_from(cur_width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|px| px.checked_mul(4))
            .ok_or(DiamError::DimensionOverflow)?;
        let px_slice = dst_rgba
            .get_mut(..decoded_px_bytes)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        decode_vp8l_pixel_data_opt(br, cur_width, height, px_slice, arena, true)?;
        Ok(cur_width)
    }
}

fn decode_vp8l_pixel_data_opt(
    br: &mut LsbBitReader<'_>,
    width: u32,
    height: u32,
    out_rgba: &mut [u8],
    arena: &mut Arena<'_>,
    allow_meta: bool,
) -> Result<(), DiamError> {
    let use_color_cache = br.read_bits(1)?;
    let color_cache_bits = if use_color_cache == 1 {
        let bits = br.read_bits(4)? as u8;
        if !(1..=11).contains(&bits) {
            return Err(DiamError::CorruptBitstream);
        }
        bits
    } else {
        0
    };
    let cache_size = if color_cache_bits > 0 {
        1usize << color_cache_bits
    } else {
        0
    };

    let use_meta = if allow_meta { br.read_bits(1)? } else { 0 };
    let mut meta_bits = 0u8;
    let mut meta_w = 0u32;
    let mut num_groups = 1usize;

    // For meta-Huffman, decode group map if present; store group indices in arena if needed.
    let meta_bytes = if use_meta == 1 {
        meta_bits = (br.read_bits(3)? + 2) as u8;
        meta_w = width.div_ceil(1 << meta_bits);
        let meta_h = height.div_ceil(1 << meta_bits);
        (meta_w as usize) * (meta_h as usize) * 4
    } else {
        0
    };

    let cache_bytes = cache_size * 4;
    let total_scratch = meta_bytes + cache_bytes;

    arena.with_alloc(total_scratch, |scratch, sub| {
        let (meta_mem, cache_mem) = scratch
            .split_at_mut_checked(meta_bytes)
            .ok_or(DiamError::ArenaExhausted)?;

        if use_meta == 1 {
            let meta_h = height.div_ceil(1 << meta_bits);
            decode_vp8l_pixel_data_opt(br, meta_w, meta_h, meta_mem, sub, false)?;
            for px in meta_mem.as_chunks::<4>().0 {
                let g = (usize::from(s_get(px, 0)) << 8) | usize::from(s_get(px, 1));
                num_groups = num_groups.max(g + 1);
            }
            if num_groups > 64 {
                // Keep tree group bound safe
                return Err(DiamError::UnsupportedFormat);
            }
        }

        // Decode Huffman groups (usually 1 group; cap at 64). Store symbol tables in arena.
        let per_group_syms = (256 + 24 + cache_size) + 256 * 3 + 40;
        let pool_bytes = num_groups.saturating_mul(per_group_syms).saturating_mul(2);

        sub.with_alloc(pool_bytes, |sym_pool, _| {
            let mut green_trees = [None::<Vp8lTree>; 64];
            let mut red_trees = [None::<Vp8lTree>; 64];
            let mut blue_trees = [None::<Vp8lTree>; 64];
            let mut alpha_trees = [None::<Vp8lTree>; 64];
            let mut dist_trees = [None::<Vp8lTree>; 64];
            let mut pool_cursor = 0usize;

            for g_idx in 0..num_groups {
                if let Some(slot) = green_trees.get_mut(g_idx) {
                    let (t, used) =
                        read_vp8l_prefix_code(br, 256 + 24 + cache_size, sym_pool, pool_cursor)?;
                    pool_cursor += used;
                    *slot = Some(t);
                }
                if let Some(slot) = red_trees.get_mut(g_idx) {
                    let (t, used) = read_vp8l_prefix_code(br, 256, sym_pool, pool_cursor)?;
                    pool_cursor += used;
                    *slot = Some(t);
                }
                if let Some(slot) = blue_trees.get_mut(g_idx) {
                    let (t, used) = read_vp8l_prefix_code(br, 256, sym_pool, pool_cursor)?;
                    pool_cursor += used;
                    *slot = Some(t);
                }
                if let Some(slot) = alpha_trees.get_mut(g_idx) {
                    let (t, used) = read_vp8l_prefix_code(br, 256, sym_pool, pool_cursor)?;
                    pool_cursor += used;
                    *slot = Some(t);
                }
                if let Some(slot) = dist_trees.get_mut(g_idx) {
                    let (t, used) = read_vp8l_prefix_code(br, 40, sym_pool, pool_cursor)?;
                    pool_cursor += used;
                    *slot = Some(t);
                }
            }

            let total_px = (width as usize) * (height as usize);
            let mut px_idx = 0usize;
            let w_us = width as usize;

            while px_idx < total_px {
                let g_idx = if use_meta == 1 {
                    let x = px_idx % w_us;
                    let y = px_idx / w_us;
                    let tile_idx = ((y >> meta_bits) * (meta_w as usize) + (x >> meta_bits)) * 4;
                    ((usize::from(s_get(meta_mem, tile_idx)) << 8)
                        | usize::from(s_get(meta_mem, tile_idx + 1)))
                    .min(num_groups - 1)
                } else {
                    0
                };

                let gt = green_trees
                    .get(g_idx)
                    .and_then(|o| o.as_ref())
                    .ok_or(DiamError::CorruptBitstream)?;
                let sym = gt.decode(br, sym_pool)?;

                if sym < 256 {
                    let g = sym as u8;
                    let r = red_trees
                        .get(g_idx)
                        .and_then(|o| o.as_ref())
                        .ok_or(DiamError::CorruptBitstream)?
                        .decode(br, sym_pool)? as u8;
                    let b = blue_trees
                        .get(g_idx)
                        .and_then(|o| o.as_ref())
                        .ok_or(DiamError::CorruptBitstream)?
                        .decode(br, sym_pool)? as u8;
                    let a = alpha_trees
                        .get(g_idx)
                        .and_then(|o| o.as_ref())
                        .ok_or(DiamError::CorruptBitstream)?
                        .decode(br, sym_pool)? as u8;

                    s_copy(out_rgba, px_idx * 4, &[r, g, b, a])?;
                    if color_cache_bits > 0 {
                        vp8l_cache_insert(cache_mem, color_cache_bits, [r, g, b, a]);
                    }
                    px_idx += 1;
                } else if sym < 256 + 24 {
                    let len = vp8l_prefix_code_val(sym - 256, br)?;
                    let dist_sym = dist_trees
                        .get(g_idx)
                        .and_then(|o| o.as_ref())
                        .ok_or(DiamError::CorruptBitstream)?
                        .decode(br, sym_pool)?;
                    let dist_code = vp8l_prefix_code_val(dist_sym, br)?;
                    let dist = if dist_code <= 120 {
                        let (dx, dy) = VP8L_DISTANCE_MAP
                            .get(dist_code - 1)
                            .copied()
                            .unwrap_or((0, 1));
                        let d = i32::from(dy) * (width as i32) + i32::from(dx);
                        if d < 1 { 1usize } else { d as usize }
                    } else {
                        dist_code - 120
                    };

                    if dist == 0 || dist > px_idx || px_idx + len > total_px {
                        return Err(DiamError::CorruptBitstream);
                    }
                    for _ in 0..len {
                        let src_off = (px_idx - dist) * 4;
                        let px = [
                            s_at(out_rgba, src_off)?,
                            s_at(out_rgba, src_off + 1)?,
                            s_at(out_rgba, src_off + 2)?,
                            s_at(out_rgba, src_off + 3)?,
                        ];
                        s_copy(out_rgba, px_idx * 4, &px)?;
                        if color_cache_bits > 0 {
                            vp8l_cache_insert(cache_mem, color_cache_bits, px);
                        }
                        px_idx += 1;
                    }
                } else {
                    let cache_idx = usize::from(sym - 256 - 24);
                    let c_off = cache_idx * 4;
                    let px = [
                        *cache_mem.get(c_off).ok_or(DiamError::CorruptBitstream)?,
                        *cache_mem
                            .get(c_off + 1)
                            .ok_or(DiamError::CorruptBitstream)?,
                        *cache_mem
                            .get(c_off + 2)
                            .ok_or(DiamError::CorruptBitstream)?,
                        *cache_mem
                            .get(c_off + 3)
                            .ok_or(DiamError::CorruptBitstream)?,
                    ];
                    s_copy(out_rgba, px_idx * 4, &px)?;
                    px_idx += 1;
                }
            }

            Ok(())
        })
    })
}

#[inline]
fn vp8l_cache_insert(cache: &mut [u8], bits: u8, rgba: [u8; 4]) {
    let argb = (u32::from(rgba[3]) << 24)
        | (u32::from(rgba[0]) << 16)
        | (u32::from(rgba[1]) << 8)
        | u32::from(rgba[2]);
    let idx = ((argb.wrapping_mul(0x1e35_a7bd)) >> (32 - bits)) as usize;
    let off = idx * 4;
    if let Some(dst) = cache.get_mut(off..off + 4) {
        dst.copy_from_slice(&rgba);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_vp8l_inverse_transform(
    transform: Vp8lTransform,
    cur_width: &mut u32,
    full_width: u32,
    height: u32,
    pred_mem: &[u8],
    _pred_bits: u8,
    color_mem: &[u8],
    _color_bits: u8,
    palette: &[u8],
    rgba: &mut [u8],
) -> Result<(), DiamError> {
    let w = *cur_width as usize;
    let h = height as usize;
    match transform {
        Vp8lTransform::SubtractGreen => {
            if let Some(slice) = rgba.get_mut(..w * h * 4) {
                for [r, g, b, _] in slice.as_chunks_mut::<4>().0 {
                    *r = r.wrapping_add(*g);
                    *b = b.wrapping_add(*g);
                }
            }
        }
        Vp8lTransform::Color { size_bits } => {
            let gw = cur_width.div_ceil(1 << size_bits) as usize;
            for y in 0..h {
                for x in 0..w {
                    let tile = ((y >> size_bits) * gw + (x >> size_bits)) * 4;
                    let g2r = color_mem.get(tile + 2).copied().unwrap_or(0) as i8 as i32;
                    let g2b = color_mem.get(tile + 1).copied().unwrap_or(0) as i8 as i32;
                    let r2b = color_mem.get(tile).copied().unwrap_or(0) as i8 as i32;
                    let off = (y * w + x) * 4;
                    let r = s_get(rgba, off);
                    let g = s_get(rgba, off + 1);
                    let b = s_get(rgba, off + 2);
                    let new_r = r.wrapping_add(((g2r * (g as i8 as i32)) >> 5) as u8);
                    let mut new_b = b.wrapping_add(((g2b * (g as i8 as i32)) >> 5) as u8);
                    new_b = new_b.wrapping_add(((r2b * (new_r as i8 as i32)) >> 5) as u8);
                    s_set(rgba, off, new_r);
                    s_set(rgba, off + 2, new_b);
                }
            }
        }
        Vp8lTransform::Predictor { size_bits } => {
            let gw = cur_width.div_ceil(1 << size_bits) as usize;
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 4;
                    let pred = if x == 0 && y == 0 {
                        [0, 0, 0, 255]
                    } else if y == 0 {
                        let l = off - 4;
                        [
                            s_get(rgba, l),
                            s_get(rgba, l + 1),
                            s_get(rgba, l + 2),
                            s_get(rgba, l + 3),
                        ]
                    } else if x == 0 {
                        let t = off - w * 4;
                        [
                            s_get(rgba, t),
                            s_get(rgba, t + 1),
                            s_get(rgba, t + 2),
                            s_get(rgba, t + 3),
                        ]
                    } else {
                        let tile = ((y >> size_bits) * gw + (x >> size_bits)) * 4;
                        let mode = pred_mem.get(tile + 1).copied().unwrap_or(0);
                        let l = off - 4;
                        let t = off - w * 4;
                        let tl = t - 4;
                        let tr = if x + 1 < w { t + 4 } else { off - (x * 4) };
                        let sl = rgba.get(l..l + 4).unwrap_or(&[0; 4]);
                        let st = rgba.get(t..t + 4).unwrap_or(&[0; 4]);
                        let stl = rgba.get(tl..tl + 4).unwrap_or(&[0; 4]);
                        let str_ = rgba.get(tr..tr + 4).unwrap_or(&[0; 4]);
                        vp8l_predict(mode, sl, st, stl, str_)
                    };
                    for (c, &p) in pred.iter().enumerate() {
                        let cur = s_get(rgba, off + c);
                        s_set(rgba, off + c, cur.wrapping_add(p));
                    }
                }
            }
        }
        Vp8lTransform::ColorIndexing {
            num_colors,
            width_bits,
        } => {
            let fw = full_width as usize;
            let bits_per_px = 8usize >> width_bits;
            let mask = ((1u16 << bits_per_px) - 1) as u8;
            let ppb = 1usize << width_bits;
            for y in (0..h).rev() {
                for x in (0..fw).rev() {
                    let src_x = x >> width_bits;
                    let green = s_get(rgba, (y * w + src_x) * 4 + 1);
                    let shift = (x & (ppb - 1)) * bits_per_px;
                    let idx = usize::from((green >> shift) & mask);
                    let pal = if idx < num_colors {
                        palette.get(idx * 4..idx * 4 + 4).unwrap_or(&[0, 0, 0, 0])
                    } else {
                        &[0, 0, 0, 0]
                    };
                    let _ = s_copy(rgba, (y * fw + x) * 4, pal);
                }
            }
            *cur_width = full_width;
        }
    }
    Ok(())
}

fn vp8l_predict(mode: u8, l: &[u8], t: &[u8], tl: &[u8], tr: &[u8]) -> [u8; 4] {
    let avg2 = |a: &[u8], b: &[u8]| -> [u8; 4] {
        [
            ((u16::from(s_get(a, 0)) + u16::from(s_get(b, 0))) / 2) as u8,
            ((u16::from(s_get(a, 1)) + u16::from(s_get(b, 1))) / 2) as u8,
            ((u16::from(s_get(a, 2)) + u16::from(s_get(b, 2))) / 2) as u8,
            ((u16::from(s_get(a, 3)) + u16::from(s_get(b, 3))) / 2) as u8,
        ]
    };
    match mode {
        0 => [0, 0, 0, 255],
        1 => [s_get(l, 0), s_get(l, 1), s_get(l, 2), s_get(l, 3)],
        2 => [s_get(t, 0), s_get(t, 1), s_get(t, 2), s_get(t, 3)],
        3 => [s_get(tr, 0), s_get(tr, 1), s_get(tr, 2), s_get(tr, 3)],
        4 => [s_get(tl, 0), s_get(tl, 1), s_get(tl, 2), s_get(tl, 3)],
        5 => {
            let lr = avg2(l, tr);
            avg2(&lr, t)
        }
        6 => avg2(l, tl),
        7 => avg2(l, t),
        8 => avg2(tl, t),
        9 => avg2(t, tr),
        10 => {
            let a = avg2(l, tl);
            let b = avg2(t, tr);
            avg2(&a, &b)
        }
        11 => {
            let mut l_diff = 0i32;
            let mut t_diff = 0i32;
            for c in 0..4 {
                let lc = i32::from(s_get(l, c));
                let tc = i32::from(s_get(t, c));
                let tlc = i32::from(s_get(tl, c));
                let p = lc + tc - tlc;
                l_diff += (p - lc).abs();
                t_diff += (p - tc).abs();
            }
            if l_diff < t_diff {
                [s_get(l, 0), s_get(l, 1), s_get(l, 2), s_get(l, 3)]
            } else {
                [s_get(t, 0), s_get(t, 1), s_get(t, 2), s_get(t, 3)]
            }
        }
        12 => {
            let mut out = [0u8; 4];
            for (c, slot) in out.iter_mut().enumerate() {
                let v = i32::from(s_get(l, c)) + i32::from(s_get(t, c)) - i32::from(s_get(tl, c));
                *slot = v.clamp(0, 255) as u8;
            }
            out
        }
        13 => {
            let lt = avg2(l, t);
            let mut out = [0u8; 4];
            for (c, slot) in out.iter_mut().enumerate() {
                let ltc = i32::from(s_get(&lt, c));
                let v = ltc + (ltc - i32::from(s_get(tl, c))) / 2;
                *slot = v.clamp(0, 255) as u8;
            }
            out
        }
        _ => [0, 0, 0, 255],
    }
}

/// Encodes an RGBA8 image into a canonical, metadata-free lossless WebP (`VP8L`) stream.
///
/// Always emits lossless `VP8L` (ignoring `_quality`) to preserve exact pixel and alpha
/// fidelity with full browser and decoder compatibility.
pub fn encode_webp_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    _quality: u8,
    _arena: &mut Arena<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let expected = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < expected {
        return Err(DiamError::UnexpectedEof);
    }
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(DiamError::InvalidHeader);
    }

    let has_alpha = rgba
        .get(..expected)
        .unwrap_or(&[])
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[3] != 255);
    encode_webp_vp8l(rgba, width, height, has_alpha, out_buf)
}

fn encode_webp_vp8l(
    rgba: &[u8],
    width: u32,
    height: u32,
    has_alpha: bool,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let payload_start = {
        let mut writer = SliceWriter::new(out_buf);
        writer.write_bytes(b"RIFF")?;
        writer.write_u32_le(0)?;
        writer.write_bytes(b"WEBP")?;
        writer.write_bytes(b"VP8L")?;
        writer.write_u32_le(0)?;
        writer.written()
    };
    let vp8l_len_pos = payload_start - 4;

    let payload_tail = out_buf
        .get_mut(payload_start..)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    let mut bw = LsbBitWriter::new(payload_tail);
    bw.write_bits(u32::from(VP8L_SIG), 8)?;

    let header_bits = ((width - 1) & 0x3FFF)
        | (((height - 1) & 0x3FFF) << 14)
        | (if has_alpha { 1 << 28 } else { 0 });
    bw.write_bits(header_bits, 32)?;

    bw.write_bits(1, 1)?;
    bw.write_bits(2, 2)?;
    bw.write_bits(0, 1)?;
    bw.write_bits(0, 1)?;
    bw.write_bits(0, 1)?;

    for ch in 0..4 {
        if ch == 3 && !has_alpha {
            bw.write_bits(1, 1)?;
            bw.write_bits(0, 1)?;
            bw.write_bits(1, 1)?;
            bw.write_bits(255, 8)?;
            continue;
        }
        if ch == 0 {
            // Green alphabet size is 280: 0..=231 at 8 bits, 232..=279 at 9 bits (Kraft sum = 1).
            bw.write_bits(0, 1)?;
            bw.write_bits(9, 4)?;
            for &sym in VP8L_CODELEN_ORDER.iter().take(13) {
                let cl_len = if sym == 8 {
                    1
                } else if sym == 9 || sym == 16 {
                    2
                } else {
                    0
                };
                bw.write_bits(cl_len, 3)?;
            }
            // Canonical codes for {8, 9, 16}: 8 -> 0 (1 bit), 9 -> 10 (2 bits, LSB-first 0b01), 16 -> 11 (2 bits, LSB-first 0b11).
            bw.write_bits(0, 1)?; // use_max_symbol = 0 (280 symbols)
            // Sym 0: len 8 (0, 1 bit), then 16 (0b11, 2 bits) x 38 (228) + 16 (0b11, 0) = 232 symbols at len 8
            bw.write_bits(0, 1)?;
            for _ in 0..38 {
                bw.write_bits(0b11, 2)?;
                bw.write_bits(3, 2)?;
            }
            bw.write_bits(0b11, 2)?;
            bw.write_bits(0, 2)?; // repeat 3 -> total 232
            // Sym 232: len 9 (0b01, 2 bits), then 16 (0b11, 2 bits) x 7 (42) + 16 (0b11, 2) = 48 symbols at len 9
            bw.write_bits(0b01, 2)?;
            for _ in 0..7 {
                bw.write_bits(0b11, 2)?;
                bw.write_bits(3, 2)?;
            }
            bw.write_bits(0b11, 2)?;
            bw.write_bits(2, 2)?; // repeat 5 -> total 48
            continue;
        }
        bw.write_bits(0, 1)?;
        bw.write_bits(8, 4)?;
        for &sym in VP8L_CODELEN_ORDER.iter().take(12) {
            let cl_len = if sym == 8 || sym == 16 { 1 } else { 0 };
            bw.write_bits(cl_len, 3)?;
        }
        bw.write_bits(0, 1)?;
        // Sym 8 = bit 0 (literal code length 8), Sym 16 = bit 1 (repeat prev_nonzero).
        bw.write_bits(0, 1)?;
        for _ in 0..42 {
            bw.write_bits(1, 1)?;
            bw.write_bits(3, 2)?;
        }
        bw.write_bits(1, 1)?;
        bw.write_bits(0, 2)?;
    }

    bw.write_bits(1, 1)?;
    bw.write_bits(0, 1)?;
    bw.write_bits(0, 1)?;
    bw.write_bits(0, 1)?;

    let px_count = (width as usize) * (height as usize);
    let pixels = rgba.get(..px_count * 4).unwrap_or(&[]).as_chunks::<4>().0;
    let write_green = |bw: &mut LsbBitWriter<'_>, sym: u16| -> Result<(), DiamError> {
        if sym < 232 {
            bw.write_bits(u32::from((sym as u8).reverse_bits()), 8)
        } else {
            let code = 464u16 + (sym - 232);
            bw.write_bits(u32::from(code.reverse_bits() >> 7), 9)
        }
    };

    let w_usize = width as usize;
    let mut i = 0usize;
    while i < pixels.len() {
        // Check for a match against the previous row (VP8L distance code 0 -> dist = width).
        if i >= w_usize {
            let mut run = 0usize;
            while i + run < pixels.len()
                && run < 4096
                && pixels.get(i + run) == pixels.get(i + run - w_usize)
            {
                run += 1;
            }
            if run >= 3 {
                // Encode VP8L LZ77 length `run` (1..=4096).
                if run <= 4 {
                    write_green(&mut bw, 256 + (run as u16 - 1))?;
                } else {
                    let v = run - 1;
                    let nbits = (usize::BITS - 1 - v.leading_zeros()) as u8;
                    let extra_bits = nbits.saturating_sub(1);
                    let high_two = (v >> extra_bits) as u16;
                    let sym = 256 + 2 * u16::from(nbits) + (high_two & 1);
                    write_green(&mut bw, sym)?;
                    if extra_bits > 0 {
                        let extra = (v & ((1usize << extra_bits) - 1)) as u32;
                        bw.write_bits(extra, extra_bits)?;
                    }
                }
                i += run;
                continue;
            }
        }

        let px = pixels.get(i).ok_or(DiamError::UnexpectedEof)?;
        let r0 = s_get(px, 0);
        let g = s_get(px, 1);
        let b0 = s_get(px, 2);
        let a0 = s_get(px, 3);
        let r = r0.wrapping_sub(g);
        let b = b0.wrapping_sub(g);
        write_green(&mut bw, u16::from(g))?;
        bw.write_bits(u32::from(r.reverse_bits()), 8)?;
        bw.write_bits(u32::from(b.reverse_bits()), 8)?;
        if has_alpha {
            bw.write_bits(u32::from(a0.reverse_bits()), 8)?;
        }
        i += 1;
    }

    let vp8l_payload_len = bw.finish()?;
    let mut total_written = payload_start + vp8l_payload_len;
    if total_written % 2 == 1 {
        let pad_slot = out_buf
            .get_mut(total_written)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        *pad_slot = 0;
        total_written += 1;
    }

    let riff_size = u32::try_from(total_written - 8).map_err(|_| DiamError::DimensionOverflow)?;
    let vp8l_len_u32 = u32::try_from(vp8l_payload_len).map_err(|_| DiamError::DimensionOverflow)?;
    if let Some(d) = out_buf.get_mut(4..8) {
        d.copy_from_slice(&riff_size.to_le_bytes());
    }
    if let Some(d) = out_buf.get_mut(vp8l_len_pos..vp8l_len_pos + 4) {
        d.copy_from_slice(&vp8l_len_u32.to_le_bytes());
    }

    Ok(total_written)
}
