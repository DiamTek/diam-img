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

//! Pure-Rust `#![no_std]` AVIF (ISOBMFF) container inspection and security validation.
//!
//! Pixel-level AV1 OBU decoding and encoding intentionally return
//! [`DiamError::UnsupportedFormat`] after header and policy validation.

use diam_img_core::{
    AnimatedPolicy, Arena, CanonicalColorSpace, DiamError, ImageFormat, ImageMetadataReport,
    Orientation, SecurityPolicy, SecurityProfile, checked_rgba_bytes, identify_icc_profile,
    parse_exif_orientation,
};

use crate::bitstream::{ByteReader, be_u16_at, be_u32_at, s_at};

struct AvifHeaderInfo {
    width: u32,
    height: u32,
    is_animated: bool,
    color_space: CanonicalColorSpace,
    orientation: Orientation,
    stripped_metadata_bytes: usize,
    stripped_chunk_count: u32,
    stripped_icc_bytes: usize,
    stripped_trailing_bytes: usize,
    primary_item_len: usize,
}

#[derive(Clone, Copy, Default)]
struct ItemInfo {
    id: u32,
    kind: [u8; 4],
    offset: usize,
    len: usize,
    construction_method: u8,
}

fn read_be_uint(slice: &[u8]) -> Result<usize, DiamError> {
    if slice.is_empty() {
        return Ok(0);
    }
    if slice.len() > 8 {
        return Err(DiamError::DimensionOverflow);
    }
    let mut v = 0u64;
    for &b in slice {
        v = (v << 8) | u64::from(b);
    }
    usize::try_from(v).map_err(|_| DiamError::DimensionOverflow)
}

fn parse_box_header(data: &[u8], pos: usize) -> Result<(usize, [u8; 4], usize), DiamError> {
    let hdr = data.get(pos..pos + 8).ok_or(DiamError::UnexpectedEof)?;
    let sz32 = be_u32_at(hdr, 0)?;
    let box_type = [s_at(hdr, 4)?, s_at(hdr, 5)?, s_at(hdr, 6)?, s_at(hdr, 7)?];
    let (total_size, hdr_len) = if sz32 == 1 {
        let sz_bytes = data
            .get(pos + 8..pos + 16)
            .ok_or(DiamError::UnexpectedEof)?;
        let sz64 = u64::from_be_bytes(
            <[u8; 8]>::try_from(sz_bytes).map_err(|_| DiamError::UnexpectedEof)?,
        );
        let sz = usize::try_from(sz64).map_err(|_| DiamError::DimensionOverflow)?;
        (sz, 16usize)
    } else if sz32 == 0 {
        (data.len().saturating_sub(pos), 8usize)
    } else {
        (
            usize::try_from(sz32).map_err(|_| DiamError::DimensionOverflow)?,
            8usize,
        )
    };
    if total_size < hdr_len || pos.saturating_add(total_size) > data.len() {
        return Err(DiamError::CorruptBitstream);
    }
    Ok((total_size, box_type, hdr_len))
}

fn inspect_avif_internal(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<AvifHeaderInfo, DiamError> {
    if input.len() < 16 {
        return Err(DiamError::InvalidHeader);
    }

    let (ftyp_sz, ftyp_kind, ftyp_hdr) = parse_box_header(input, 0)?;
    if &ftyp_kind != b"ftyp" || ftyp_sz < ftyp_hdr + 8 {
        return Err(DiamError::InvalidHeader);
    }
    let ftyp_payload = input
        .get(ftyp_hdr..ftyp_sz)
        .ok_or(DiamError::InvalidHeader)?;
    let major = ftyp_payload.get(0..4).ok_or(DiamError::InvalidHeader)?;
    let mut is_avif = major == b"avif" || major == b"avis";
    let mut is_animated = major == b"avis";
    let mut off = 8usize;
    while off + 4 <= ftyp_payload.len() {
        let brand = ftyp_payload
            .get(off..off + 4)
            .ok_or(DiamError::InvalidHeader)?;
        if brand == b"avif" {
            is_avif = true;
        } else if brand == b"avis" {
            is_avif = true;
            is_animated = true;
        }
        off += 4;
    }
    if !is_avif {
        return Err(DiamError::InvalidHeader);
    }
    if is_animated && policy.animated == AnimatedPolicy::Reject {
        return Err(DiamError::AnimationRejected);
    }

    let mut info = AvifHeaderInfo {
        width: 0,
        height: 0,
        is_animated,
        color_space: CanonicalColorSpace::Srgb,
        orientation: Orientation::Normal,
        stripped_metadata_bytes: 0,
        stripped_chunk_count: 0,
        stripped_icc_bytes: 0,
        stripped_trailing_bytes: 0,
        primary_item_len: 0,
    };

    let mut pos = ftyp_sz;
    let mut primary_id = 0u32;
    let mut items = [ItemInfo::default(); 64];
    let mut item_count = 0usize;
    let mut idat_base = 0usize;
    let mut mdat_end = pos;
    let mut found_ispe = false;

    while pos + 8 <= input.len() {
        let (bsz, btype, bhdr) = match parse_box_header(input, pos) {
            Ok(v) => v,
            Err(_) => {
                // Any non-box trailing bytes after mdat/meta are trailing polyglot payloads.
                info.stripped_trailing_bytes = input.len().saturating_sub(pos);
                break;
            }
        };
        let body_start = pos + bhdr;
        let body_end = pos + bsz;
        mdat_end = body_end;

        match &btype {
            b"moov" => {
                info.is_animated = true;
                if policy.animated == AnimatedPolicy::Reject {
                    return Err(DiamError::AnimationRejected);
                }
                info.stripped_metadata_bytes += bsz;
                info.stripped_chunk_count += 1;
            }
            b"meta" => {
                if body_start + 4 > body_end {
                    return Err(DiamError::InvalidHeader);
                }
                let mut mpos = body_start + 4; // FullBox version + flags
                let meta_slice = input.get(..body_end).ok_or(DiamError::CorruptBitstream)?;
                while mpos + 8 <= body_end {
                    let (msz, mtype, mhdr) = parse_box_header(meta_slice, mpos)?;
                    let m_body_start = mpos + mhdr;
                    let m_body_end = mpos + msz;
                    let m_body = input
                        .get(m_body_start..m_body_end)
                        .ok_or(DiamError::CorruptBitstream)?;

                    match &mtype {
                        b"pitm" => {
                            if m_body.len() >= 6 {
                                let ver = s_at(m_body, 0)?;
                                primary_id = if ver == 0 {
                                    u32::from(be_u16_at(m_body, 4)?)
                                } else if m_body.len() >= 8 {
                                    be_u32_at(m_body, 4)?
                                } else {
                                    0
                                };
                            }
                        }
                        b"iinf" => {
                            parse_iinf(m_body, &mut items, &mut item_count)?;
                        }
                        b"iloc" => {
                            parse_iloc(m_body, &mut items, &mut item_count)?;
                        }
                        b"idat" => {
                            idat_base = m_body_start;
                        }
                        b"iprp" => {
                            let mut ipos = 0usize;
                            while ipos + 8 <= m_body.len() {
                                let (isz, itype, ihdr) = parse_box_header(m_body, ipos)?;
                                if &itype == b"ipco" {
                                    let ipco = m_body
                                        .get(ipos + ihdr..ipos + isz)
                                        .ok_or(DiamError::CorruptBitstream)?;
                                    let mut cpos = 0usize;
                                    while cpos + 8 <= ipco.len() {
                                        let (csz, ctype, chdr) = parse_box_header(ipco, cpos)?;
                                        let cbody = ipco
                                            .get(cpos + chdr..cpos + csz)
                                            .ok_or(DiamError::CorruptBitstream)?;
                                        match &ctype {
                                            b"ispe" => {
                                                if cbody.len() >= 12 {
                                                    let w = be_u32_at(cbody, 4)?;
                                                    let h = be_u32_at(cbody, 8)?;
                                                    policy.validate_dimensions(w, h)?;
                                                    info.width = w;
                                                    info.height = h;
                                                    found_ispe = true;
                                                }
                                            }
                                            b"colr" => {
                                                if let Some(c_kind) = cbody.get(0..4)
                                                    && (c_kind == b"prof" || c_kind == b"rICC")
                                                    && let Some(icc) = cbody.get(4..)
                                                {
                                                    if let Some(cs) = identify_icc_profile(icc) {
                                                        info.color_space = cs;
                                                    }
                                                    info.stripped_icc_bytes += icc.len();
                                                    info.stripped_chunk_count += 1;
                                                }
                                            }
                                            _ => {}
                                        }
                                        cpos += csz;
                                    }
                                }
                                ipos += isz;
                            }
                        }
                        _ => {}
                    }
                    mpos += msz;
                }
            }
            b"mdat" | b"free" | b"skip" => {}
            _ => {
                info.stripped_metadata_bytes += bsz;
                info.stripped_chunk_count += 1;
            }
        }
        pos = body_end;
    }

    if mdat_end < input.len() && info.stripped_trailing_bytes == 0 {
        info.stripped_trailing_bytes = input.len().saturating_sub(mdat_end);
    }

    // Resolve item offsets and inspect EXIF/XMP metadata items to strip.
    for item in items.get(..item_count).unwrap_or(&[]).iter() {
        let abs_off = if item.construction_method == 1 {
            idat_base.saturating_add(item.offset)
        } else {
            item.offset
        };
        if abs_off.saturating_add(item.len) > input.len() {
            continue;
        }
        if item.id == primary_id || (&item.kind == b"av01" && info.primary_item_len == 0) {
            info.primary_item_len = item.len;
        } else if &item.kind == b"Exif" {
            if policy.allow_orientation
                && policy.profile == SecurityProfile::Standard
                && let Some(exif_slice) = input.get(abs_off..abs_off + item.len)
                && exif_slice.len() > 4
            {
                let tiff_off = be_u32_at(exif_slice, 0)? as usize;
                if let Some(sub) = exif_slice.get(4 + tiff_off..) {
                    info.orientation = parse_exif_orientation(sub);
                }
            }
            info.stripped_metadata_bytes += item.len;
            info.stripped_chunk_count += 1;
        } else if &item.kind == b"mime" {
            info.stripped_metadata_bytes += item.len;
            info.stripped_chunk_count += 1;
        }
    }

    if !found_ispe || info.primary_item_len == 0 {
        return Err(DiamError::InvalidHeader);
    }

    Ok(info)
}

fn parse_iinf(
    body: &[u8],
    items: &mut [ItemInfo; 64],
    item_count: &mut usize,
) -> Result<(), DiamError> {
    if body.len() < 6 {
        return Err(DiamError::CorruptBitstream);
    }
    let ver = s_at(body, 0)?;
    let (count, mut pos) = if ver == 0 {
        (usize::from(be_u16_at(body, 4)?), 6usize)
    } else if body.len() >= 8 {
        (
            usize::try_from(be_u32_at(body, 4)?).map_err(|_| DiamError::DimensionOverflow)?,
            8usize,
        )
    } else {
        return Err(DiamError::CorruptBitstream);
    };

    for _ in 0..count.min(64) {
        if pos + 8 > body.len() {
            break;
        }
        let (sz, btype, hdr) = parse_box_header(body, pos)?;
        if &btype == b"infe" && hdr + 8 <= sz {
            let ib = body
                .get(pos + hdr..pos + sz)
                .ok_or(DiamError::CorruptBitstream)?;
            let iver = s_at(ib, 0)?;
            let entry = if iver == 2 && ib.len() >= 12 {
                let id = u32::from(be_u16_at(ib, 4)?);
                let kind = [s_at(ib, 8)?, s_at(ib, 9)?, s_at(ib, 10)?, s_at(ib, 11)?];
                Some((id, kind))
            } else if iver == 3 && ib.len() >= 14 {
                let id = be_u32_at(ib, 4)?;
                let kind = [s_at(ib, 10)?, s_at(ib, 11)?, s_at(ib, 12)?, s_at(ib, 13)?];
                Some((id, kind))
            } else {
                None
            };
            if let Some((id, kind)) = entry {
                if let Some(existing) = items
                    .get_mut(..*item_count)
                    .unwrap_or(&mut [])
                    .iter_mut()
                    .find(|it| it.id == id)
                {
                    existing.kind = kind;
                } else if let Some(slot) = items.get_mut(*item_count) {
                    slot.id = id;
                    slot.kind = kind;
                    *item_count += 1;
                }
            }
        }
        pos += sz;
    }
    Ok(())
}

fn parse_iloc(
    body: &[u8],
    items: &mut [ItemInfo; 64],
    item_count: &mut usize,
) -> Result<(), DiamError> {
    if body.len() < 8 {
        return Err(DiamError::CorruptBitstream);
    }
    let ver = s_at(body, 0)?;
    let b4 = s_at(body, 4)?;
    let b5 = s_at(body, 5)?;
    let offset_size = usize::from(b4 >> 4);
    let length_size = usize::from(b4 & 0x0f);
    let base_offset_size = usize::from(b5 >> 4);
    let index_size = if ver == 1 || ver == 2 {
        usize::from(b5 & 0x0f)
    } else {
        0
    };

    let mut r = ByteReader::new(body.get(6..).ok_or(DiamError::CorruptBitstream)?);
    let item_cnt = if ver < 2 {
        usize::from(r.read_u16_be()?)
    } else {
        usize::try_from(r.read_u32_be()?).map_err(|_| DiamError::DimensionOverflow)?
    };

    for _ in 0..item_cnt.min(64) {
        let item_id = if ver < 2 {
            u32::from(r.read_u16_be()?)
        } else {
            r.read_u32_be()?
        };
        let cm = if ver == 1 || ver == 2 {
            let v = r.read_u16_be()?;
            (v & 0x0f) as u8
        } else {
            0
        };
        let _data_ref = r.read_u16_be()?;
        let base_off = read_be_uint(r.read_bytes(base_offset_size)?)?;
        let extent_cnt = usize::from(r.read_u16_be()?);
        let mut first_off = 0usize;
        let mut first_len = 0usize;
        for e in 0..extent_cnt {
            if index_size > 0 {
                let _ = r.read_bytes(index_size)?;
            }
            let ext_off = read_be_uint(r.read_bytes(offset_size)?)?;
            let ext_len = read_be_uint(r.read_bytes(length_size)?)?;
            if e == 0 {
                first_off = base_off.saturating_add(ext_off);
                first_len = ext_len;
            }
        }

        if let Some(existing) = items
            .get_mut(..*item_count)
            .unwrap_or(&mut [])
            .iter_mut()
            .find(|it| it.id == item_id)
        {
            existing.offset = first_off;
            existing.len = first_len;
            existing.construction_method = cm;
        } else if let Some(slot) = items.get_mut(*item_count) {
            *slot = ItemInfo {
                id: item_id,
                kind: [0; 4],
                offset: first_off,
                len: first_len,
                construction_method: cm,
            };
            *item_count += 1;
        }
    }
    Ok(())
}

/// Inspects an AVIF stream header without decoding pixels.
pub fn inspect_avif(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    let info = inspect_avif_internal(input, policy)?;
    Ok(ImageMetadataReport {
        input_format: ImageFormat::Avif,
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

/// Validates an AVIF ISOBMFF container against `policy` and returns
/// [`DiamError::UnsupportedFormat`] because AV1 OBU pixel decoding is not enabled.
pub fn decode_avif_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    _arena: &mut Arena<'_>,
    _dst_rgba: &mut [u8],
) -> Result<ImageMetadataReport, DiamError> {
    let _ = inspect_avif_internal(input, policy)?;
    Err(DiamError::UnsupportedFormat)
}

/// Validates RGBA8 encoder inputs and returns [`DiamError::UnsupportedFormat`] because
/// AVIF pixel encoding is not enabled.
pub fn encode_avif_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    _quality: u8,
    _arena: &mut Arena<'_>,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    if width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let expected = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < expected {
        return Err(DiamError::UnexpectedEof);
    }
    if out_buf.is_empty() {
        return Err(DiamError::OutputBufferTooSmall);
    }
    Err(DiamError::UnsupportedFormat)
}