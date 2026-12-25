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

//! ISO/IEC 18181-2 ISOBMFF JPEG XL container unwrapping and metadata box stripping.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use diam_img_core::{DiamError, SecurityPolicy};

/// Parsed metadata and codestream extracted from a JPEG XL container (`ISO/IEC 18181-2`).
pub(super) struct JxlContainerUnwrap<'a> {
    pub(super) is_container: bool,
    pub(super) codestream_offset: usize,
    pub(super) has_gain_map: bool,
    pub(super) level: u8,
    pub(super) gain_map_width: u32,
    pub(super) gain_map_height: u32,
    pub(super) jbrd: Option<&'a [u8]>,
    pub(super) codestream: JxlCodestream<'a>,
}

/// Inspects a `SizeHeader` inside a bare `FF 0A` codestream (used for `jhgm` gain-map validation).
fn parse_size_header_dims(cs: &[u8]) -> Result<(u32, u32), DiamError> {
    if cs.get(..2) != Some(&[0xFF, 0x0A]) {
        return Err(DiamError::InvalidHeader);
    }
    let mut br = super::bitstream::LsbBitReader::new(cs.get(2..).ok_or(DiamError::UnexpectedEof)?);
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
    Ok((width, height))
}

/// 12-byte JPEG XL ISOBMFF signature box (`ISO/IEC 18181-2` Clause 5).
pub(super) const JXL_CONTAINER_SIG: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

/// Extracts currently available codestream bytes from a bare `FF 0A` codestream or a potentially
/// truncated ISOBMFF container (`jxlc` / `jxlp` boxes), returning `(is_container, codestream)`.
#[cfg(feature = "alloc")]
pub(super) fn unwrap_jxl_container_partial(input: &[u8]) -> Result<(bool, Vec<u8>), DiamError> {
    if input.len() < 2 {
        return Err(DiamError::UnexpectedEof);
    }
    if input.get(..2) == Some(&[0xFF, 0x0A]) {
        return Ok((false, input.to_vec()));
    }
    if input.len() < 12 {
        if JXL_CONTAINER_SIG.starts_with(input) {
            return Err(DiamError::UnexpectedEof);
        }
        return Err(DiamError::InvalidHeader);
    }
    if input.get(..12) != Some(&JXL_CONTAINER_SIG) {
        return Err(DiamError::InvalidHeader);
    }

    let mut pos = 12usize;
    let mut out = Vec::new();
    let mut parts: Vec<(u32, &[u8])> = Vec::new();

    while pos < input.len() {
        let rem = input.len() - pos;
        if rem < 8 {
            break;
        }
        let s = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
        let size32 =
            u32::from_be_bytes(<[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?);
        let box_type = input
            .get(pos + 4..pos + 8)
            .ok_or(DiamError::UnexpectedEof)?;

        let (header_len, box_end, truncated) = match size32 {
            0 => (8usize, input.len(), false),
            1 => {
                if rem < 16 {
                    break;
                }
                let s64 = input
                    .get(pos + 8..pos + 16)
                    .ok_or(DiamError::UnexpectedEof)?;
                let size64 = u64::from_be_bytes(
                    <[u8; 8]>::try_from(s64).map_err(|_| DiamError::UnexpectedEof)?,
                );
                if size64 < 16 {
                    return Err(DiamError::InvalidHeader);
                }
                let size = usize::try_from(size64).map_err(|_| DiamError::InvalidHeader)?;
                let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
                if end > input.len() {
                    (16usize, input.len(), true)
                } else {
                    (16usize, end, false)
                }
            }
            2..=7 => return Err(DiamError::InvalidHeader),
            n => {
                let end = pos
                    .checked_add(n as usize)
                    .ok_or(DiamError::InvalidHeader)?;
                if end > input.len() {
                    (8usize, input.len(), true)
                } else {
                    (8usize, end, false)
                }
            }
        };

        let payload_start = pos
            .checked_add(header_len)
            .ok_or(DiamError::InvalidHeader)?;
        let payload = input.get(payload_start..box_end).unwrap_or(&[]);

        if box_type == b"jxlc" {
            out.clear();
            out.extend_from_slice(payload);
            return Ok((true, out));
        } else if box_type == b"jxlp" && payload.len() >= 4 {
            let seq_bytes = payload.get(..4).ok_or(DiamError::UnexpectedEof)?;
            let seq = u32::from_be_bytes(
                <[u8; 4]>::try_from(seq_bytes).map_err(|_| DiamError::UnexpectedEof)?,
            ) & 0x7FFF_FFFF;
            let data = payload.get(4..).unwrap_or(&[]);
            parts.push((seq, data));
        }

        if truncated {
            break;
        }
        pos = box_end;
    }

    if !parts.is_empty() {
        parts.sort_by_key(|(seq, _)| *seq);
        for (_, data) in parts {
            out.extend_from_slice(data);
        }
    }

    if out.is_empty() {
        Err(DiamError::UnexpectedEof)
    } else {
        Ok((true, out))
    }
}

/// Returns `true` when `input` is a bare JXL codestream (`FF 0A`) or ISOBMFF JXL container.
#[must_use]
pub fn is_jxl(input: &[u8]) -> bool {
    (input.len() >= 2 && input.get(..2) == Some(&[0xFF, 0x0A]))
        || (input.len() >= 12 && input.get(..12) == Some(&JXL_CONTAINER_SIG))
}

/// Borrowed or reassembled bare `FF 0A` JPEG XL codestream.
pub(super) enum JxlCodestream<'a> {
    Borrowed(&'a [u8]),
    #[cfg(feature = "alloc")]
    Owned(Vec<u8>),
}

impl JxlCodestream<'_> {
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Validates an ISOBMFF `ftyp` box payload for JPEG XL (`ISO/IEC 18181-2` Clause 6).
pub(super) fn validate_jxl_ftyp(payload: &[u8]) -> Result<(), DiamError> {
    if payload.len() < 8 || !(payload.len() - 8).is_multiple_of(4) {
        return Err(DiamError::InvalidHeader);
    }
    if payload.get(..4) == Some(b"jxl ") {
        return Ok(());
    }
    let brands = payload.get(8..).ok_or(DiamError::InvalidHeader)?;
    if brands.as_chunks::<4>().0.iter().any(|b| b == b"jxl ") {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

/// Explicit state machine tracking `jxlc` / `jxlp` codestream box exclusivity (`ISO/IEC 18181-2`).
enum CodestreamState<'a> {
    None,
    Complete {
        offset: usize,
        payload: &'a [u8],
    },
    Partial {
        finished: bool,
        last_seq: Option<u32>,
        first_offset: usize,
        single: &'a [u8],
        #[cfg(feature = "alloc")]
        parts: Vec<(u32, &'a [u8])>,
        total_len: usize,
    },
}

/// Optional raw metadata boxes extracted from an ISOBMFF JPEG XL container (`ISO/IEC 18181-2`).
///
/// [`crate::jxl::decode_jxl`] and `sanitize_image` continue stripping all metadata boxes
/// unconditionally; this struct is returned only by [`extract_jxl_metadata_boxes`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JxlMetadataBoxes {
    /// Raw or decompressed `Exif` box payload, if present.
    pub exif: Option<Vec<u8>>,
    /// Raw or decompressed `xml ` (XMP) box payload, if present.
    pub xml: Option<Vec<u8>>,
    /// Raw or decompressed `jumb` (JUMBF/C2PA) box payload, if present.
    pub jumbf: Option<Vec<u8>>,
}

/// Unwraps a bare `FF 0A` JPEG XL codestream or an ISOBMFF container (`ISO/IEC 18181-2` Clauses 5–9),
/// including `jxll`, `brob`, `jhgm`, and `jbrd` box inspection.
pub(super) fn unwrap_jxl_container_meta<'a>(
    input: &'a [u8],
    policy: &SecurityPolicy,
) -> Result<JxlContainerUnwrap<'a>, DiamError> {
    if input.get(..2) == Some(&[0xFF, 0x0A]) {
        return Ok(JxlContainerUnwrap {
            is_container: false,
            codestream_offset: 0,
            has_gain_map: false,
            level: 5,
            gain_map_width: 0,
            gain_map_height: 0,
            jbrd: None,
            codestream: JxlCodestream::Borrowed(input),
        });
    }
    if input.get(..12) != Some(&JXL_CONTAINER_SIG) {
        return Err(DiamError::InvalidHeader);
    }

    let mut pos = 12usize;
    let mut has_valid_ftyp = false;
    let mut has_gain_map = false;
    let mut level = 5u8;
    let mut gain_map_width = 0u32;
    let mut gain_map_height = 0u32;
    let mut jbrd_payload: Option<&'a [u8]> = None;
    let mut cs_state = CodestreamState::None;

    while pos < input.len() {
        let rem = input.len() - pos;
        if rem < 8 {
            return Err(DiamError::UnexpectedEof);
        }
        let s = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
        let size32 =
            u32::from_be_bytes(<[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?);
        let box_type = input
            .get(pos + 4..pos + 8)
            .ok_or(DiamError::UnexpectedEof)?;

        let (header_len, box_end) = match size32 {
            0 => (8usize, input.len()),
            1 => {
                if rem < 16 {
                    return Err(DiamError::UnexpectedEof);
                }
                let s64 = input
                    .get(pos + 8..pos + 16)
                    .ok_or(DiamError::UnexpectedEof)?;
                let size64 = u64::from_be_bytes(
                    <[u8; 8]>::try_from(s64).map_err(|_| DiamError::UnexpectedEof)?,
                );
                if size64 < 16 {
                    return Err(DiamError::InvalidHeader);
                }
                let size = usize::try_from(size64).map_err(|_| DiamError::InvalidHeader)?;
                let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
                if end > input.len() {
                    return Err(DiamError::UnexpectedEof);
                }
                (16usize, end)
            }
            2..=7 => return Err(DiamError::InvalidHeader),
            n => {
                let end = pos
                    .checked_add(n as usize)
                    .ok_or(DiamError::InvalidHeader)?;
                if end > input.len() {
                    return Err(DiamError::UnexpectedEof);
                }
                (8usize, end)
            }
        };

        let payload_start = pos
            .checked_add(header_len)
            .ok_or(DiamError::InvalidHeader)?;
        let payload = input
            .get(payload_start..box_end)
            .ok_or(DiamError::UnexpectedEof)?;

        match box_type {
            b"ftyp" => {
                validate_jxl_ftyp(payload)?;
                has_valid_ftyp = true;
            }
            b"jxll" => {
                // ISO/IEC 18181-2 Clause 7: JPEG XL codestream level box (5 or 10).
                if payload.len() != 1 {
                    return Err(DiamError::InvalidHeader);
                }
                let lv = payload.first().copied().ok_or(DiamError::InvalidHeader)?;
                if lv != 5 && lv != 10 {
                    return Err(DiamError::InvalidHeader);
                }
                level = lv;
            }
            b"brob" => {
                // ISO/IEC 18181-2 Clause 8: Brotli-compressed metadata box.
                // Validate 4-byte original box type + bounded Brotli payload; still stripped by CDR.
                if payload.len() < 4 {
                    return Err(DiamError::InvalidHeader);
                }
                #[cfg(feature = "alloc")]
                {
                    let compressed = payload.get(4..).ok_or(DiamError::InvalidHeader)?;
                    if !compressed.is_empty() {
                        let max_out = policy.max_input_bytes.min(4 * 1024 * 1024);
                        let _ = crate::jxl::icc::brotli_decompress(compressed, max_out)?;
                    }
                }
            }
            b"jxlc" => {
                if !matches!(cs_state, CodestreamState::None) {
                    return Err(DiamError::InvalidHeader);
                }
                cs_state = CodestreamState::Complete {
                    offset: payload_start,
                    payload,
                };
            }
            b"jxlp" => {
                if payload.len() < 4 {
                    return Err(DiamError::UnexpectedEof);
                }
                let c_bytes = payload.get(..4).ok_or(DiamError::UnexpectedEof)?;
                let counter = u32::from_be_bytes(
                    <[u8; 4]>::try_from(c_bytes).map_err(|_| DiamError::UnexpectedEof)?,
                );
                let is_last = (counter & 0x8000_0000) != 0;
                let seq = counter & 0x7FFF_FFFF;
                let frag = payload.get(4..).ok_or(DiamError::UnexpectedEof)?;
                match &mut cs_state {
                    CodestreamState::None => {
                        #[cfg(not(feature = "alloc"))]
                        if seq != 0 {
                            return Err(DiamError::InvalidHeader);
                        }
                        if frag.len() > policy.max_input_bytes {
                            return Err(DiamError::DecompressionBomb);
                        }
                        let first_offset = payload_start
                            .checked_add(4)
                            .ok_or(DiamError::InvalidHeader)?;
                        #[cfg(feature = "alloc")]
                        let parts = alloc::vec![(seq, frag)];
                        cs_state = CodestreamState::Partial {
                            finished: is_last,
                            last_seq: if is_last { Some(seq) } else { None },
                            first_offset,
                            single: frag,
                            #[cfg(feature = "alloc")]
                            parts,
                            total_len: frag.len(),
                        };
                    }
                    CodestreamState::Complete { .. } => return Err(DiamError::InvalidHeader),
                    CodestreamState::Partial {
                        finished,
                        last_seq,
                        #[cfg(not(feature = "alloc"))]
                        single,
                        #[cfg(feature = "alloc")]
                            single: _,
                        first_offset,
                        #[cfg(feature = "alloc")]
                        parts,
                        total_len,
                    } => {
                        let new_total = total_len
                            .checked_add(frag.len())
                            .ok_or(DiamError::DecompressionBomb)?;
                        if new_total > policy.max_input_bytes {
                            return Err(DiamError::DecompressionBomb);
                        }
                        #[cfg(feature = "alloc")]
                        {
                            if parts.iter().any(|&(s, _)| s == seq) {
                                return Err(DiamError::InvalidHeader);
                            }
                            if let Some(ls) = *last_seq
                                && (is_last || seq > ls)
                            {
                                return Err(DiamError::InvalidHeader);
                            }
                            if is_last {
                                *last_seq = Some(seq);
                                *finished = true;
                            }
                            if seq == 0 {
                                *first_offset = payload_start
                                    .checked_add(4)
                                    .ok_or(DiamError::InvalidHeader)?;
                            }
                            parts.push((seq, frag));
                            *total_len = new_total;
                        }
                        #[cfg(not(feature = "alloc"))]
                        {
                            let _ = (
                                single,
                                last_seq,
                                finished,
                                first_offset,
                                total_len,
                                is_last,
                                new_total,
                            );
                            return Err(DiamError::UnsupportedFormat);
                        }
                    }
                }
            }
            b"jhgm" => {
                // ISO/IEC 18181-2 / ISO 21496-1 gain map metadata box: require at least a 1-byte version field.
                if payload.is_empty() {
                    return Err(DiamError::InvalidHeader);
                }
                has_gain_map = true;
                // Parse optional embedded gain-map codestream if prefixed by metadata length:
                // version (1B) + meta_len (2B BE) + meta + optional FF 0A codestream.
                if payload.len() >= 5 {
                    let meta_len = u16::from_be_bytes([
                        payload.get(1).copied().unwrap_or(0),
                        payload.get(2).copied().unwrap_or(0),
                    ]) as usize;
                    let gm_off = 3usize.saturating_add(meta_len);
                    if let Some(gm_cs) = payload.get(gm_off..)
                        && gm_cs.get(..2) == Some(&[0xFF, 0x0A])
                        && let Ok((gw, gh)) = parse_size_header_dims(gm_cs)
                        && policy.validate_dimensions(gw, gh).is_ok()
                    {
                        gain_map_width = gw;
                        gain_map_height = gh;
                    }
                }
            }
            b"jbrd" => {
                // ISO/IEC 18181-2 Annex B JPEG Bitstream Reconstruction Data box.
                if jbrd_payload.is_some() || payload.is_empty() {
                    return Err(DiamError::InvalidHeader);
                }
                jbrd_payload = Some(payload);
            }
            _ => {
                // Ignore/strip non-codestream metadata boxes (`Exif`, `xml `, `jumb`, etc.).
            }
        }

        pos = box_end;
    }

    if !has_valid_ftyp {
        return Err(DiamError::InvalidHeader);
    }

    match cs_state {
        CodestreamState::Complete { offset, payload } => {
            if payload.get(..2) != Some(&[0xFF, 0x0A]) {
                return Err(DiamError::InvalidHeader);
            }
            Ok(JxlContainerUnwrap {
                is_container: true,
                codestream_offset: offset,
                has_gain_map,
                level,
                gain_map_width,
                gain_map_height,
                jbrd: jbrd_payload,
                codestream: JxlCodestream::Borrowed(payload),
            })
        }
        CodestreamState::Partial {
            finished,
            last_seq,
            first_offset,
            single,
            #[cfg(feature = "alloc")]
            mut parts,
            total_len,
        } => {
            if !finished {
                return Err(DiamError::InvalidHeader);
            }
            #[cfg(feature = "alloc")]
            let cs = {
                parts.sort_unstable_by_key(|&(seq, _)| seq);
                let expected_last = last_seq.ok_or(DiamError::InvalidHeader)?;
                if parts.len() != (expected_last as usize).saturating_add(1) {
                    return Err(DiamError::InvalidHeader);
                }
                for (idx, &(seq, _)) in parts.iter().enumerate() {
                    if seq as usize != idx {
                        return Err(DiamError::InvalidHeader);
                    }
                }
                if parts.len() == 1 {
                    let only = parts.first().map_or(single, |&(_, frag)| frag);
                    JxlCodestream::Borrowed(only)
                } else {
                    let mut out = Vec::with_capacity(total_len);
                    for &(_, frag) in &parts {
                        out.extend_from_slice(frag);
                    }
                    JxlCodestream::Owned(out)
                }
            };
            #[cfg(not(feature = "alloc"))]
            let cs = {
                let _ = (last_seq, total_len);
                JxlCodestream::Borrowed(single)
            };
            if cs.as_slice().get(..2) != Some(&[0xFF, 0x0A]) {
                return Err(DiamError::InvalidHeader);
            }
            Ok(JxlContainerUnwrap {
                is_container: true,
                codestream_offset: first_offset,
                has_gain_map,
                level,
                gain_map_width,
                gain_map_height,
                jbrd: jbrd_payload,
                codestream: cs,
            })
        }
        CodestreamState::None => Err(DiamError::InvalidHeader),
    }
}

/// Opt-in raw metadata box inspector for ISOBMFF JPEG XL containers (`ISO/IEC 18181-2`).
///
/// Extracts bounded-decompressed `Exif`, `xml `, and `jumb` (JUMBF/C2PA) payloads without altering
/// [`crate::jxl::decode_jxl`] or `sanitize_image`, which continue stripping all metadata boxes
/// unconditionally.
#[cfg(feature = "alloc")]
pub fn extract_jxl_metadata_boxes(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<JxlMetadataBoxes, DiamError> {
    policy.validate()?;
    policy.validate_input_len(input.len())?;

    if input.get(..2) == Some(&[0xFF, 0x0A]) {
        return Ok(JxlMetadataBoxes::default());
    }
    if input.get(..12) != Some(&JXL_CONTAINER_SIG) {
        return Err(DiamError::InvalidHeader);
    }

    let max_out = policy.max_input_bytes.min(4 * 1024 * 1024);
    let mut out = JxlMetadataBoxes::default();
    let mut pos = 12usize;

    while pos < input.len() {
        let rem = input.len() - pos;
        if rem < 8 {
            return Err(DiamError::UnexpectedEof);
        }
        let s = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
        let size32 =
            u32::from_be_bytes(<[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?);
        let box_type = input
            .get(pos + 4..pos + 8)
            .ok_or(DiamError::UnexpectedEof)?;

        let (header_len, box_end) = match size32 {
            0 => (8usize, input.len()),
            1 => {
                if rem < 16 {
                    return Err(DiamError::UnexpectedEof);
                }
                let s64 = input
                    .get(pos + 8..pos + 16)
                    .ok_or(DiamError::UnexpectedEof)?;
                let size64 = u64::from_be_bytes(
                    <[u8; 8]>::try_from(s64).map_err(|_| DiamError::UnexpectedEof)?,
                );
                if size64 < 16 {
                    return Err(DiamError::InvalidHeader);
                }
                let size = usize::try_from(size64).map_err(|_| DiamError::InvalidHeader)?;
                let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
                if end > input.len() {
                    return Err(DiamError::UnexpectedEof);
                }
                (16usize, end)
            }
            2..=7 => return Err(DiamError::InvalidHeader),
            n => {
                let end = pos
                    .checked_add(n as usize)
                    .ok_or(DiamError::InvalidHeader)?;
                if end > input.len() {
                    return Err(DiamError::UnexpectedEof);
                }
                (8usize, end)
            }
        };

        let payload_start = pos
            .checked_add(header_len)
            .ok_or(DiamError::InvalidHeader)?;
        let payload = input
            .get(payload_start..box_end)
            .ok_or(DiamError::UnexpectedEof)?;

        match box_type {
            b"Exif" if out.exif.is_none() => {
                if payload.len() <= max_out {
                    out.exif = Some(payload.to_vec());
                } else {
                    return Err(DiamError::DecompressionBomb);
                }
            }
            b"xml " if out.xml.is_none() => {
                if payload.len() <= max_out {
                    out.xml = Some(payload.to_vec());
                } else {
                    return Err(DiamError::DecompressionBomb);
                }
            }
            b"jumb" if out.jumbf.is_none() => {
                if payload.len() <= max_out {
                    out.jumbf = Some(payload.to_vec());
                } else {
                    return Err(DiamError::DecompressionBomb);
                }
            }
            b"brob" => {
                if payload.len() < 4 {
                    return Err(DiamError::InvalidHeader);
                }
                let orig_type = payload.get(..4).ok_or(DiamError::InvalidHeader)?;
                let compressed = payload.get(4..).ok_or(DiamError::InvalidHeader)?;
                if !compressed.is_empty() {
                    let target = match orig_type {
                        b"Exif" if out.exif.is_none() => Some(&mut out.exif),
                        b"xml " if out.xml.is_none() => Some(&mut out.xml),
                        b"jumb" if out.jumbf.is_none() => Some(&mut out.jumbf),
                        _ => None,
                    };
                    if let Some(slot) = target {
                        *slot = Some(crate::jxl::icc::brotli_decompress(compressed, max_out)?.0);
                    }
                }
            }
            _ => {}
        }

        pos = box_end;
    }

    Ok(out)
}

/// Unwraps a bare `FF 0A` JPEG XL codestream or an ISOBMFF container (`ISO/IEC 18181-2` Clauses 5–9).
#[allow(clippy::type_complexity)]
pub(super) fn unwrap_jxl_container_with_jbrd(
    input: &[u8],
) -> Result<(bool, usize, bool, Option<&[u8]>, JxlCodestream<'_>), DiamError> {
    let meta = unwrap_jxl_container_meta(input, &SecurityPolicy::default())?;
    Ok((
        meta.is_container,
        meta.codestream_offset,
        meta.has_gain_map,
        meta.jbrd,
        meta.codestream,
    ))
}

/// Unwraps a bare `FF 0A` JPEG XL codestream or an ISOBMFF container, discarding `jbrd` and all
/// other non-codestream metadata boxes so `decode_jxl` stays strictly CDR-sanitized.
pub(super) fn unwrap_jxl_container(
    input: &[u8],
) -> Result<(bool, usize, bool, JxlCodestream<'_>), DiamError> {
    let (is_container, off, has_gain_map, _jbrd, cs) = unwrap_jxl_container_with_jbrd(input)?;
    Ok((is_container, off, has_gain_map, cs))
}