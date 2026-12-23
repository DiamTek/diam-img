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
    let mut jxlc_payload: Option<(usize, &'a [u8])> = None;
    let mut jxlp_count = 0u32;
    let mut jxlp_finished = false;
    let mut jxlp_first_offset = 0usize;
    let mut jxlp_single: Option<&'a [u8]> = None;
    #[cfg(feature = "alloc")]
    let mut jxlp_buf: Option<Vec<u8>> = None;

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
                        let _ = crate::jxl::icc::brotli_decompress(compressed, 4 * 1024 * 1024)?;
                    }
                }
            }
            b"jxlc" => {
                if jxlc_payload.is_some() || jxlp_count > 0 {
                    return Err(DiamError::InvalidHeader);
                }
                jxlc_payload = Some((payload_start, payload));
            }
            b"jxlp" => {
                if jxlc_payload.is_some() || jxlp_finished {
                    return Err(DiamError::InvalidHeader);
                }
                if payload.len() < 4 {
                    return Err(DiamError::UnexpectedEof);
                }
                let c_bytes = payload.get(..4).ok_or(DiamError::UnexpectedEof)?;
                let counter = u32::from_be_bytes(
                    <[u8; 4]>::try_from(c_bytes).map_err(|_| DiamError::UnexpectedEof)?,
                );
                let is_last = (counter & 0x8000_0000) != 0;
                let seq = counter & 0x7FFF_FFFF;
                if seq != jxlp_count {
                    return Err(DiamError::InvalidHeader);
                }
                let frag = payload.get(4..).ok_or(DiamError::UnexpectedEof)?;
                if jxlp_count == 0 {
                    jxlp_first_offset = payload_start
                        .checked_add(4)
                        .ok_or(DiamError::InvalidHeader)?;
                    jxlp_single = Some(frag);
                } else {
                    #[cfg(feature = "alloc")]
                    {
                        let buf = jxlp_buf.get_or_insert_with(|| {
                            let first = jxlp_single.unwrap_or(&[]);
                            let mut v = Vec::with_capacity(first.len().saturating_add(frag.len()));
                            v.extend_from_slice(first);
                            v
                        });
                        buf.extend_from_slice(frag);
                    }
                    #[cfg(not(feature = "alloc"))]
                    {
                        let _ = frag;
                        return Err(DiamError::UnsupportedFormat);
                    }
                }
                jxlp_count = jxlp_count.checked_add(1).ok_or(DiamError::InvalidHeader)?;
                if is_last {
                    jxlp_finished = true;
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

    if let Some((off, payload)) = jxlc_payload {
        if payload.get(..2) != Some(&[0xFF, 0x0A]) {
            return Err(DiamError::InvalidHeader);
        }
        return Ok(JxlContainerUnwrap {
            is_container: true,
            codestream_offset: off,
            has_gain_map,
            level,
            gain_map_width,
            gain_map_height,
            jbrd: jbrd_payload,
            codestream: JxlCodestream::Borrowed(payload),
        });
    }

    if jxlp_count > 0 {
        if !jxlp_finished {
            return Err(DiamError::InvalidHeader);
        }
        #[cfg(feature = "alloc")]
        let cs = if let Some(buf) = jxlp_buf {
            JxlCodestream::Owned(buf)
        } else {
            JxlCodestream::Borrowed(jxlp_single.ok_or(DiamError::InvalidHeader)?)
        };
        #[cfg(not(feature = "alloc"))]
        let cs = JxlCodestream::Borrowed(jxlp_single.ok_or(DiamError::InvalidHeader)?);
        if cs.as_slice().get(..2) != Some(&[0xFF, 0x0A]) {
            return Err(DiamError::InvalidHeader);
        }
        return Ok(JxlContainerUnwrap {
            is_container: true,
            codestream_offset: jxlp_first_offset,
            has_gain_map,
            level,
            gain_map_width,
            gain_map_height,
            jbrd: jbrd_payload,
            codestream: cs,
        });
    }

    Err(DiamError::InvalidHeader)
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