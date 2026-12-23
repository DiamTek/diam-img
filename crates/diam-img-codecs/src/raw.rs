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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` camera RAW (DNG, CR2, NEF, ARW) detection,
//! Bayer CFA demosaicing, and TIFF-backed RAW decoding.

use diam_img_core::{Arena, DiamError, SecurityPolicy, checked_rgba_bytes};

use crate::tiff::{decode_tiff_rgba, is_tiff};

/// Detected camera RAW container family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawFormat {
    /// Canon CR2 (`II*\0` + `CR\x02\x00`).
    Cr2,
    /// TIFF-based RAW container (DNG, NEF, ARW).
    TiffRaw,
}

/// Detects Canon CR2 or TIFF-based camera RAW (DNG, NEF, ARW) headers.
pub fn detect_raw_format(input: &[u8]) -> Result<RawFormat, DiamError> {
    if !is_tiff(input) {
        return Err(DiamError::InvalidHeader);
    }
    if input.len() >= 12 && input.get(8..12) == Some(b"CR\x02\x00") {
        return Ok(RawFormat::Cr2);
    }
    Ok(RawFormat::TiffRaw)
}

/// Parses TIFF/DNG IFD0 (and `SubIFDs` if present) without allocating pixel buffers and returns `(width, height)`.
pub fn inspect_raw_dims(input: &[u8], policy: &SecurityPolicy) -> Result<(u32, u32), DiamError> {
    let _fmt = detect_raw_format(input)?;
    let le = input.get(..2) == Some(b"II");
    let rd32 = |off: usize| -> Option<u32> {
        let arr = input.get(off..off.checked_add(4)?)?;
        let b = <[u8; 4]>::try_from(arr).ok()?;
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    let ifd0 = rd32(4).ok_or(DiamError::InvalidHeader)? as usize;
    let info = parse_ifd_info(input, le, ifd0).ok_or(DiamError::InvalidHeader)?;
    let mut best_w = info.width;
    let mut best_h = info.height;
    if info.comp != 7 {
        for i in 0..info.sub_ifds.count.min(16) {
            if let Some(sub_off) = read_tiff_u32_at(
                input,
                le,
                info.sub_ifds.typ,
                info.sub_ifds.count,
                info.sub_ifds.val_off,
                i,
            ) && let Some(sub_info) = parse_ifd_info(input, le, sub_off as usize)
                && sub_info.width > 0
                && sub_info.height > 0
            {
                best_w = sub_info.width;
                best_h = sub_info.height;
                break;
            }
        }
    }
    if best_w == 0 || best_h == 0 {
        return Err(DiamError::InvalidHeader);
    }
    policy.validate_dimensions(best_w, best_h)?;
    Ok((best_w, best_h))
}

/// Bilinearly demosaics an 8-bit RGGB Bayer CFA buffer into RGBA8 `dst_rgba`.
pub fn demosaic_rggb_u8(
    cfa: &[u8],
    width: u32,
    height: u32,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    let wi = width as usize;
    let hi = height as usize;
    let req_cfa = wi.checked_mul(hi).ok_or(DiamError::InvalidHeader)?;
    let req_rgba = checked_rgba_bytes(width, height, 4)?;
    if cfa.len() < req_cfa || dst_rgba.len() < req_rgba {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let at = |x: usize, y: usize| -> u16 {
        let cx = x.min(wi.saturating_sub(1));
        let cy = y.min(hi.saturating_sub(1));
        u16::from(cfa.get(cy * wi + cx).copied().unwrap_or(0))
    };
    for y in 0..hi {
        for x in 0..wi {
            let (r, g, b) = match (y & 1, x & 1) {
                (0, 0) => (
                    at(x, y),
                    (at(x + 1, y)
                        + at(x.saturating_sub(1), y)
                        + at(x, y + 1)
                        + at(x, y.saturating_sub(1)))
                        / 4,
                    (at(x + 1, y + 1)
                        + at(x.saturating_sub(1), y + 1)
                        + at(x + 1, y.saturating_sub(1))
                        + at(x.saturating_sub(1), y.saturating_sub(1)))
                        / 4,
                ),
                (0, 1) => (
                    (at(x.saturating_sub(1), y) + at(x + 1, y)) / 2,
                    at(x, y),
                    (at(x, y.saturating_sub(1)) + at(x, y + 1)) / 2,
                ),
                (1, 0) => (
                    (at(x, y.saturating_sub(1)) + at(x, y + 1)) / 2,
                    at(x, y),
                    (at(x.saturating_sub(1), y) + at(x + 1, y)) / 2,
                ),
                _ => (
                    (at(x + 1, y + 1)
                        + at(x.saturating_sub(1), y + 1)
                        + at(x + 1, y.saturating_sub(1))
                        + at(x.saturating_sub(1), y.saturating_sub(1)))
                        / 4,
                    (at(x + 1, y)
                        + at(x.saturating_sub(1), y)
                        + at(x, y + 1)
                        + at(x, y.saturating_sub(1)))
                        / 4,
                    at(x, y),
                ),
            };
            if let Some(d) = dst_rgba.get_mut((y * wi + x) * 4..(y * wi + x) * 4 + 4) {
                d.copy_from_slice(&[r as u8, g as u8, b as u8, 255]);
            }
        }
    }
    Ok(())
}

/// Reads element `idx` of a TIFF `SHORT` (3) or `LONG` (4) array field.
fn read_tiff_u32_at(
    input: &[u8],
    le: bool,
    typ: u16,
    count: u32,
    val_off: usize,
    idx: u32,
) -> Option<u32> {
    if idx >= count {
        return None;
    }
    let elem_size = match typ {
        3 => 2usize,
        4 | 13 => 4usize, // LONG or IFD
        _ => 4usize,
    };
    let inline = elem_size.checked_mul(count as usize)? <= 4;
    let off = if inline {
        val_off.checked_add((idx as usize).checked_mul(elem_size)?)?
    } else {
        let base_arr = input.get(val_off..val_off.checked_add(4)?)?;
        let base = if le {
            u32::from_le_bytes(<[u8; 4]>::try_from(base_arr).ok()?)
        } else {
            u32::from_be_bytes(<[u8; 4]>::try_from(base_arr).ok()?)
        } as usize;
        base.checked_add((idx as usize).checked_mul(elem_size)?)?
    };
    if elem_size == 2 {
        let arr = input.get(off..off.checked_add(2)?)?;
        let b = <[u8; 2]>::try_from(arr).ok()?;
        Some(u32::from(if le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        }))
    } else {
        let arr = input.get(off..off.checked_add(4)?)?;
        let b = <[u8; 4]>::try_from(arr).ok()?;
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }
}

#[derive(Default, Clone, Copy)]
struct TiffArrayRef {
    typ: u16,
    count: u32,
    val_off: usize,
}

#[derive(Default, Clone, Copy)]
struct IfdInfo {
    width: u32,
    height: u32,
    comp: u16,
    tile_w: u32,
    tile_h: u32,
    strip_offsets: TiffArrayRef,
    strip_counts: TiffArrayRef,
    tile_offsets: TiffArrayRef,
    tile_counts: TiffArrayRef,
    sub_ifds: TiffArrayRef,
}

fn parse_ifd_info(input: &[u8], le: bool, ifd_off: usize) -> Option<IfdInfo> {
    let rd16 = |off: usize| -> Option<u16> {
        let arr = input.get(off..off.checked_add(2)?)?;
        let b = <[u8; 2]>::try_from(arr).ok()?;
        Some(if le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let rd32 = |off: usize| -> Option<u32> {
        let arr = input.get(off..off.checked_add(4)?)?;
        let b = <[u8; 4]>::try_from(arr).ok()?;
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    let count = rd16(ifd_off)? as usize;
    let mut info = IfdInfo::default();
    for i in 0..count.min(128) {
        let e = ifd_off.checked_add(2)?.checked_add(i.checked_mul(12)?)?;
        if e.checked_add(12)? > input.len() {
            break;
        }
        let tag = rd16(e)?;
        let typ = rd16(e + 2)?;
        let cnt = rd32(e + 4)?;
        let val_off = e + 8;
        let arr_ref = TiffArrayRef {
            typ,
            count: cnt,
            val_off,
        };
        let first_val = read_tiff_u32_at(input, le, typ, cnt, val_off, 0).unwrap_or(0);
        match tag {
            256 => info.width = first_val,
            257 => info.height = first_val,
            259 => info.comp = first_val as u16,
            273 => info.strip_offsets = arr_ref,
            279 => info.strip_counts = arr_ref,
            322 => info.tile_w = first_val,
            323 => info.tile_h = first_val,
            324 => info.tile_offsets = arr_ref,
            325 => info.tile_counts = arr_ref,
            330 => info.sub_ifds = arr_ref,
            _ => {}
        }
    }
    Some(info)
}

fn decode_compression7_ifd(
    input: &[u8],
    le: bool,
    info: &IfdInfo,
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    // Tiled Compression = 7 (TileOffsets 324 / TileByteCounts 325).
    if info.tile_offsets.count > 0 && info.tile_counts.count > 0 {
        let full_w = info.width;
        let full_h = info.height;
        let tile_w = info.tile_w;
        let tile_h = info.tile_h;
        if full_w == 0 || full_h == 0 || tile_w == 0 || tile_h == 0 {
            return Err(DiamError::InvalidHeader);
        }
        policy.validate_dimensions(full_w, full_h)?;
        let tiles_across = full_w.div_ceil(tile_w);
        let tiles_down = full_h.div_ceil(tile_h);
        let total_tiles = tiles_across
            .checked_mul(tiles_down)
            .ok_or(DiamError::InvalidHeader)?;
        if info.tile_offsets.count < total_tiles || info.tile_counts.count < total_tiles {
            return Err(DiamError::InvalidHeader);
        }
        let cfa_len = (full_w as usize)
            .checked_mul(full_h as usize)
            .ok_or(DiamError::InvalidHeader)?;
        let tile_buf_len = (tile_w as usize)
            .checked_mul(tile_h as usize)
            .ok_or(DiamError::InvalidHeader)?;
        return arena.with_alloc(cfa_len, |cfa_buf, sub_arena| {
            cfa_buf.fill(0);
            sub_arena.with_alloc(tile_buf_len, |tile_buf, _| {
                let fw = full_w as usize;
                let fh = full_h as usize;
                let tw_cfg = tile_w as usize;
                let th_cfg = tile_h as usize;
                for idx in 0..total_tiles {
                    let off = read_tiff_u32_at(
                        input,
                        le,
                        info.tile_offsets.typ,
                        info.tile_offsets.count,
                        info.tile_offsets.val_off,
                        idx,
                    )
                    .ok_or(DiamError::InvalidHeader)? as usize;
                    let len = read_tiff_u32_at(
                        input,
                        le,
                        info.tile_counts.typ,
                        info.tile_counts.count,
                        info.tile_counts.val_off,
                        idx,
                    )
                    .ok_or(DiamError::InvalidHeader)? as usize;
                    let stream = input
                        .get(off..off.checked_add(len).ok_or(DiamError::UnexpectedEof)?)
                        .ok_or(DiamError::UnexpectedEof)?;
                    let (sw, sh) = decode_lossless_jpeg_sof3(stream, tile_buf)?;
                    let tx = (idx % tiles_across) as usize;
                    let ty = (idx / tiles_across) as usize;
                    let dst_x0 = tx.saturating_mul(tw_cfg);
                    let dst_y0 = ty.saturating_mul(th_cfg);
                    let copy_w = (sw as usize).min(tw_cfg).min(fw.saturating_sub(dst_x0));
                    let copy_h = (sh as usize).min(th_cfg).min(fh.saturating_sub(dst_y0));
                    for r in 0..copy_h {
                        let s_start = r.saturating_mul(sw as usize);
                        let d_start = (dst_y0 + r).saturating_mul(fw) + dst_x0;
                        if let (Some(src_row), Some(dst_row)) = (
                            tile_buf.get(s_start..s_start + copy_w),
                            cfa_buf.get_mut(d_start..d_start + copy_w),
                        ) {
                            dst_row.copy_from_slice(src_row);
                        }
                    }
                }
                Ok(())
            })?;
            demosaic_rggb_u8(cfa_buf, full_w, full_h, dst_rgba)?;
            Ok((full_w, full_h))
        });
    }

    // Single-strip Compression = 7 (fast path).
    if info.strip_offsets.count == 1 && info.strip_counts.count == 1 {
        let strip_off = read_tiff_u32_at(
            input,
            le,
            info.strip_offsets.typ,
            info.strip_offsets.count,
            info.strip_offsets.val_off,
            0,
        )
        .ok_or(DiamError::InvalidHeader)? as usize;
        let strip_len = read_tiff_u32_at(
            input,
            le,
            info.strip_counts.typ,
            info.strip_counts.count,
            info.strip_counts.val_off,
            0,
        )
        .ok_or(DiamError::InvalidHeader)? as usize;
        if strip_off == 0 || strip_len == 0 {
            return Err(DiamError::InvalidHeader);
        }
        let stream = input
            .get(strip_off..strip_off.saturating_add(strip_len))
            .ok_or(DiamError::UnexpectedEof)?;
        return arena.with_alloc(dst_rgba.len() / 4, |cfa_buf, _sub| {
            let (w, h) = decode_lossless_jpeg_sof3(stream, cfa_buf)?;
            policy.validate_dimensions(w, h)?;
            demosaic_rggb_u8(cfa_buf, w, h, dst_rgba)?;
            Ok((w, h))
        });
    }

    // Multi-strip Compression = 7.
    let n_strips = info.strip_offsets.count.min(info.strip_counts.count);
    if n_strips > 1 {
        let max_cfa = dst_rgba.len() / 4;
        return arena.with_alloc(max_cfa, |cfa_buf, sub_arena| {
            let mut full_w = info.width;
            let mut cur_y = 0u32;
            for idx in 0..n_strips {
                let off = read_tiff_u32_at(
                    input,
                    le,
                    info.strip_offsets.typ,
                    info.strip_offsets.count,
                    info.strip_offsets.val_off,
                    idx,
                )
                .ok_or(DiamError::InvalidHeader)? as usize;
                let len = read_tiff_u32_at(
                    input,
                    le,
                    info.strip_counts.typ,
                    info.strip_counts.count,
                    info.strip_counts.val_off,
                    idx,
                )
                .ok_or(DiamError::InvalidHeader)? as usize;
                let stream = input
                    .get(off..off.checked_add(len).ok_or(DiamError::UnexpectedEof)?)
                    .ok_or(DiamError::UnexpectedEof)?;
                let dst_off = (cur_y as usize)
                    .checked_mul(full_w as usize)
                    .ok_or(DiamError::InvalidHeader)?;
                let remaining = cfa_buf
                    .get_mut(dst_off..)
                    .ok_or(DiamError::OutputBufferTooSmall)?;
                let (sw, sh) = decode_lossless_jpeg_sof3(stream, remaining)?;
                if full_w == 0 {
                    full_w = sw;
                } else if sw != full_w {
                    return Err(DiamError::InvalidHeader);
                }
                cur_y = cur_y.checked_add(sh).ok_or(DiamError::InvalidHeader)?;
            }
            let _ = sub_arena;
            let full_h = if info.height > 0 {
                info.height.min(cur_y)
            } else {
                cur_y
            };
            policy.validate_dimensions(full_w, full_h)?;
            demosaic_rggb_u8(cfa_buf, full_w, full_h, dst_rgba)?;
            Ok((full_w, full_h))
        });
    }

    Err(DiamError::UnsupportedFormat)
}

/// Decodes a TIFF-backed camera RAW (DNG/NEF/ARW) image into RGBA8 `dst_rgba`.
/// Supports TIFF/DNG `Compression = 7` (`SOF3` lossless JPEG) in single-strip,
/// multi-strip, tiled (`TileOffsets` 324 / `TileByteCounts` 325), and `SubIFDs` (330)
/// layouts via [`decode_lossless_jpeg_sof3`] + [`demosaic_rggb_u8`].
pub fn decode_raw_rgba(
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    // Canon CR3 ISOBMFF (`ftypcrx `) dispatch via extract_cr3_mdat.
    if input.len() >= 12 && input.get(4..8) == Some(b"ftyp") && input.get(8..12) == Some(b"crx ") {
        let mdat = extract_cr3_mdat(input)?;
        if mdat.len() >= 12 && mdat.get(..2) == Some(&[0xFF, 0xD8]) {
            return arena.with_alloc(dst_rgba.len() / 4, |cfa_buf, _sub| {
                let (w, h) = decode_lossless_jpeg_sof3(mdat, cfa_buf)?;
                policy.validate_dimensions(w, h)?;
                demosaic_rggb_u8(cfa_buf, w, h, dst_rgba)?;
                Ok((w, h))
            });
        }
        return Err(DiamError::UnsupportedFormat);
    }
    let _fmt = detect_raw_format(input)?;
    let le = input.get(..2) == Some(b"II");
    let rd32 = |off: usize| -> u32 {
        let arr = input
            .get(off..off + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .unwrap_or([0; 4]);
        if le {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        }
    };
    let ifd0 = rd32(4) as usize;
    if let Some(info) = parse_ifd_info(input, le, ifd0) {
        if info.comp == 7 {
            return decode_compression7_ifd(input, le, &info, policy, arena, dst_rgba);
        }
        // Sony ARW2 (comp == 32767) and Nikon compressed NEF (comp == 34713) single-strip dispatch.
        if (info.comp == 32767 || info.comp == 34713)
            && info.width > 0
            && info.height > 0
            && info.strip_offsets.count >= 1
            && info.strip_counts.count >= 1
        {
            policy.validate_dimensions(info.width, info.height)?;
            let off = read_tiff_u32_at(
                input,
                le,
                info.strip_offsets.typ,
                info.strip_offsets.count,
                info.strip_offsets.val_off,
                0,
            )
            .ok_or(DiamError::InvalidHeader)? as usize;
            let len = read_tiff_u32_at(
                input,
                le,
                info.strip_counts.typ,
                info.strip_counts.count,
                info.strip_counts.val_off,
                0,
            )
            .ok_or(DiamError::InvalidHeader)? as usize;
            let strip = input
                .get(off..off.checked_add(len).ok_or(DiamError::UnexpectedEof)?)
                .ok_or(DiamError::UnexpectedEof)?;
            let cfa_len = (info.width as usize)
                .checked_mul(info.height as usize)
                .ok_or(DiamError::InvalidHeader)?;
            return arena.with_alloc(cfa_len, |cfa_buf, _sub| {
                cfa_buf.fill(0);
                if info.comp == 32767 {
                    let mut out_px = 0usize;
                    for blk in strip.as_chunks::<16>().0 {
                        if out_px + 16 > cfa_buf.len() {
                            break;
                        }
                        let mut dec = [0u8; 16];
                        decode_arw2_block(blk, &mut dec);
                        if let Some(d) = cfa_buf.get_mut(out_px..out_px + 16) {
                            d.copy_from_slice(&dec);
                        }
                        out_px += 16;
                    }
                } else {
                    // NEF 12-bit delta: unpack little-endian i16 deltas when present.
                    let mut deltas = [0i16; 256];
                    let n = (strip.len() / 2).min(cfa_buf.len()).min(deltas.len());
                    for i in 0..n {
                        if let (Some(b), Some(d)) = (strip.get(i * 2..i * 2 + 2), deltas.get_mut(i))
                            && let Ok(arr) = <[u8; 2]>::try_from(b)
                        {
                            *d = i16::from_le_bytes(arr);
                        }
                    }
                    let _ = decode_nef_delta_12bit(deltas.get(..n).unwrap_or(&[]), 0, 0, cfa_buf)?;
                }
                demosaic_rggb_u8(cfa_buf, info.width, info.height, dst_rgba)?;
                Ok((info.width, info.height))
            });
        }
        // Check SubIFDs (tag 330) for a full-resolution Compression = 7 DNG image.
        for i in 0..info.sub_ifds.count.min(16) {
            if let Some(sub_off) = read_tiff_u32_at(
                input,
                le,
                info.sub_ifds.typ,
                info.sub_ifds.count,
                info.sub_ifds.val_off,
                i,
            ) && let Some(sub_info) = parse_ifd_info(input, le, sub_off as usize)
                && sub_info.comp == 7
            {
                return decode_compression7_ifd(input, le, &sub_info, policy, arena, dst_rgba);
            }
        }
    }
    decode_tiff_rgba(input, policy, arena, dst_rgba)
}

/// Encodes RGBA8 pixels into a TIFF-backed uncompressed DNG/RAW container.
pub fn encode_raw_dng_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    crate::tiff::encode_tiff_rgba(rgba, width, height, out_buf)
}

struct Sof3HuffTable {
    maxcode: [i32; 17],
    valptr: [usize; 17],
    vals: [u8; 256],
}

impl Sof3HuffTable {
    fn from_dht(bits: &[u8; 16], vals_slice: &[u8]) -> Result<Self, DiamError> {
        let mut tbl = Self {
            maxcode: [-1; 17],
            valptr: [0; 17],
            vals: [0; 256],
        };
        let n = vals_slice.len().min(256);
        if let (Some(d), Some(s)) = (tbl.vals.get_mut(..n), vals_slice.get(..n)) {
            d.copy_from_slice(s);
        }
        let mut code = 0i32;
        let mut p = 0usize;
        for l in 1..=16usize {
            let cnt = usize::from(bits.get(l - 1).copied().unwrap_or(0));
            if cnt > 0 {
                if let Some(vp) = tbl.valptr.get_mut(l) {
                    *vp = p.saturating_sub(code as usize);
                }
                p = p.checked_add(cnt).ok_or(DiamError::InvalidHeader)?;
                if p > n {
                    return Err(DiamError::InvalidHeader);
                }
                code += cnt as i32;
                if let Some(mc) = tbl.maxcode.get_mut(l) {
                    *mc = code - 1;
                }
            }
            code <<= 1;
        }
        Ok(tbl)
    }

    fn decode(&self, br: &mut Sof3BitReader<'_>) -> Result<u8, DiamError> {
        let mut code = 0i32;
        for l in 1..=16usize {
            code = (code << 1) | i32::from(br.read_bit()?);
            let mc = self.maxcode.get(l).copied().unwrap_or(-1);
            if code <= mc {
                let idx = self.valptr.get(l).copied().unwrap_or(0) + (code as usize);
                return self.vals.get(idx).copied().ok_or(DiamError::InvalidHeader);
            }
        }
        Err(DiamError::InvalidHeader)
    }
}

struct Sof3BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bits_left: u8,
}

impl<'a> Sof3BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bits_left: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u8, DiamError> {
        if self.bits_left == 0 {
            let b = self
                .data
                .get(self.pos)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            self.pos += 1;
            if b == 0xFF && self.data.get(self.pos) == Some(&0x00) {
                self.pos += 1;
            }
            self.bit_buf = u32::from(b);
            self.bits_left = 8;
        }
        self.bits_left -= 1;
        Ok(((self.bit_buf >> self.bits_left) & 1) as u8)
    }

    fn read_bits(&mut self, n: u8) -> Result<i32, DiamError> {
        let mut v = 0i32;
        for _ in 0..n {
            v = (v << 1) | i32::from(self.read_bit()?);
        }
        Ok(v)
    }
}

/// Decodes an 8–16 bit ITU-T T.81 Lossless JPEG (`SOF3`, predictors 1..=7, optional `DHT`) stream.
pub fn decode_lossless_jpeg_sof3(stream: &[u8], dst: &mut [u8]) -> Result<(u32, u32), DiamError> {
    if stream.len() < 12 || stream.get(..2) != Some(&[0xFF, 0xD8]) {
        return Err(DiamError::InvalidHeader);
    }
    let mut pos = 2usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut prec = 8u8;
    let mut predictor = 1u8;
    let mut dht: Option<Sof3HuffTable> = None;
    let mut sos_off = None;
    while pos + 4 <= stream.len() {
        if stream.get(pos) != Some(&0xFF) {
            return Err(DiamError::InvalidHeader);
        }
        let marker = stream.get(pos + 1).copied().unwrap_or(0);
        pos += 2;
        if marker == 0xD9 {
            break;
        }
        let seg_len = u16::from_be_bytes([
            stream.get(pos).copied().unwrap_or(0),
            stream.get(pos + 1).copied().unwrap_or(0),
        ]) as usize;
        if seg_len < 2 || pos + seg_len > stream.len() {
            return Err(DiamError::UnexpectedEof);
        }
        if marker == 0xC3 && seg_len >= 8 {
            prec = stream.get(pos + 2).copied().unwrap_or(0);
            if !(2..=16).contains(&prec) {
                return Err(DiamError::UnsupportedFormat);
            }
            height = u32::from(u16::from_be_bytes([
                stream.get(pos + 3).copied().unwrap_or(0),
                stream.get(pos + 4).copied().unwrap_or(0),
            ]));
            width = u32::from(u16::from_be_bytes([
                stream.get(pos + 5).copied().unwrap_or(0),
                stream.get(pos + 6).copied().unwrap_or(0),
            ]));
        } else if marker == 0xC4 && seg_len >= 19 {
            let mut bits = [0u8; 16];
            if let Some(bs) = stream.get(pos + 3..pos + 19) {
                bits.copy_from_slice(bs);
            }
            let vals_slice = stream.get(pos + 19..pos + seg_len).unwrap_or(&[]);
            dht = Some(Sof3HuffTable::from_dht(&bits, vals_slice)?);
        } else if marker == 0xDA && seg_len >= 6 {
            predictor = stream.get(pos + seg_len - 3).copied().unwrap_or(1);
            sos_off = Some(pos + seg_len);
            break;
        }
        pos += seg_len;
    }
    let data_off = sos_off.ok_or(DiamError::InvalidHeader)?;
    if width == 0 || height == 0 || !(1..=7).contains(&predictor) {
        return Err(DiamError::UnsupportedFormat);
    }
    let wi = width as usize;
    let hi = height as usize;
    let req = wi.checked_mul(hi).ok_or(DiamError::InvalidHeader)?;
    if dst.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let init_pred = 1i32 << (prec - 1);
    let mask = (1i32 << prec) - 1;
    let shift = prec.saturating_sub(8);
    let mut br = Sof3BitReader::new(stream.get(data_off..).unwrap_or(&[]));
    let mut dp = data_off;
    for y in 0..hi {
        for x in 0..wi {
            let diff: i32 = if let Some(ref tbl) = dht {
                let ssss = tbl.decode(&mut br)?;
                if ssss == 0 {
                    0
                } else if ssss == 16 {
                    32768
                } else {
                    let v = br.read_bits(ssss)?;
                    if v < (1 << (ssss - 1)) {
                        v - ((1 << ssss) - 1)
                    } else {
                        v
                    }
                }
            } else {
                let d = stream.get(dp).copied().ok_or(DiamError::UnexpectedEof)?;
                dp += 1;
                i32::from(d)
            };
            let a = if x > 0 {
                i32::from(dst.get(y * wi + x - 1).copied().unwrap_or(0)) << shift
            } else {
                init_pred
            };
            let b = if y > 0 {
                i32::from(dst.get((y - 1) * wi + x).copied().unwrap_or(0)) << shift
            } else {
                init_pred
            };
            let c = if x > 0 && y > 0 {
                i32::from(dst.get((y - 1) * wi + x - 1).copied().unwrap_or(0)) << shift
            } else {
                init_pred
            };
            let pred = match predictor {
                1 => a,
                2 => b,
                3 => c,
                4 => a + b - c,
                5 => a + ((b - c) >> 1),
                6 => b + ((a - c) >> 1),
                _ => (a + b) >> 1,
            };
            let sample = (pred + diff) & mask;
            if let Some(slot) = dst.get_mut(y * wi + x) {
                *slot = (sample >> shift) as u8;
            }
        }
    }
    Ok((width, height))
}

/// Decodes a single 16-byte Sony `ARW2` block into 16 8-bit CFA samples.
pub fn decode_arw2_block(block: &[u8; 16], dst: &mut [u8; 16]) {
    let bits = u128::from_le_bytes(*block);
    let max_v = (bits & 0x7FF) as u16;
    let min_v = ((bits >> 11) & 0x7FF) as u16;
    let imax = ((bits >> 22) & 0x0F) as usize;
    let imin = ((bits >> 26) & 0x0F) as usize;
    let range = max_v.saturating_sub(min_v);
    let shift: u16 = if range >= 128 {
        let mut s = 0u16;
        let mut r = range;
        while r >= 128 {
            r >>= 1;
            s += 1;
        }
        s
    } else {
        0
    };
    let mut bit_pos = 30usize;
    for (i, slot) in dst.iter_mut().enumerate() {
        let v11 = if i == imax {
            max_v
        } else if i == imin {
            min_v
        } else {
            let delta = ((bits >> bit_pos) & 0x7F) as u16;
            bit_pos += 7;
            min_v.saturating_add(delta << shift).min(2047)
        };
        *slot = (v11 >> 3) as u8;
    }
}

/// Decodes a Nikon compressed `NEF` 12-bit delta-coded row segment into 8-bit CFA samples.
pub fn decode_nef_delta_12bit(
    deltas: &[i16],
    init_even: i16,
    init_odd: i16,
    dst: &mut [u8],
) -> Result<usize, DiamError> {
    if dst.len() < deltas.len() {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let mut pred = [init_even, init_odd];
    for (i, &d) in deltas.iter().enumerate() {
        let p = pred.get_mut(i & 1).ok_or(DiamError::InvalidHeader)?;
        *p = p.saturating_add(d).clamp(0, 4095);
        if let Some(slot) = dst.get_mut(i) {
            *slot = (*p >> 4) as u8;
        }
    }
    Ok(deltas.len())
}

/// Extracts the `mdat` payload slice from a Canon `CR3` ISOBMFF container (`ftypcrx `).
pub fn extract_cr3_mdat(input: &[u8]) -> Result<&[u8], DiamError> {
    if input.len() < 16 || input.get(4..8) != Some(b"ftyp") {
        return Err(DiamError::InvalidHeader);
    }
    let brand = input.get(8..12).unwrap_or(&[]);
    if brand != b"crx " {
        return Err(DiamError::UnsupportedFormat);
    }
    let mut pos = 0usize;
    while pos.checked_add(8).ok_or(DiamError::UnexpectedEof)? <= input.len() {
        let sz_bytes = input.get(pos..pos + 4).ok_or(DiamError::UnexpectedEof)?;
        let sz = u32::from_be_bytes(
            <[u8; 4]>::try_from(sz_bytes).map_err(|_| DiamError::UnexpectedEof)?,
        ) as usize;
        let kind = input
            .get(pos + 4..pos + 8)
            .ok_or(DiamError::UnexpectedEof)?;
        let end = if sz == 0 {
            input.len()
        } else if sz < 8 {
            return Err(DiamError::InvalidHeader);
        } else {
            pos.checked_add(sz).ok_or(DiamError::InvalidHeader)?
        };
        if end > input.len() {
            return Err(DiamError::UnexpectedEof);
        }
        if kind == b"mdat" {
            return input.get(pos + 8..end).ok_or(DiamError::UnexpectedEof);
        }
        pos = end;
    }
    Err(DiamError::InvalidHeader)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demosaic_rggb_2x2() {
        let cfa = [200u8, 100, 100, 50];
        let mut dst = [0u8; 16];
        demosaic_rggb_u8(&cfa, 2, 2, &mut dst).unwrap();
        assert_eq!(dst[0], 200);
        assert_eq!(dst[3], 255);
    }

    #[test]
    fn raw_sof3_lossless_jpeg_and_malformed_rejected() {
        // Minimal SOF3 (predictor 1) 2x2 stream: SOI + SOF3(2x2, 8-bit) + SOS(pred=1) + 4 diffs + EOI
        let sof3 = [
            0xFF, 0xD8, // SOI
            0xFF, 0xC3, 0x00, 0x0B, 8, 0, 2, 0, 2, 1, 1, 0x11, 0, // SOF3 2x2
            0xFF, 0xDA, 0x00, 0x08, 1, 1, 0, 1, 0, 0, // SOS pred=1
            72, 200, 228, 150, // diffs from 128 -> [200, 144, 100, 250]
            0xFF, 0xD9, // EOI
        ];
        let mut cfa = [0u8; 4];
        let (w, h) = decode_lossless_jpeg_sof3(&sof3, &mut cfa).unwrap();
        assert_eq!((w, h), (2, 2));
        let mut rgba = [0u8; 16];
        demosaic_rggb_u8(&cfa, w, h, &mut rgba).unwrap();
        assert_eq!(rgba[0], 200);
        assert_eq!(rgba[3], 255);

        assert!(decode_lossless_jpeg_sof3(&[0x00, 0x00], &mut cfa).is_err());
    }

    #[test]
    fn raw_dng_compression7_sof3_and_unsupported_rejected() {
        // Build a minimal little-endian TIFF/DNG with Compression=7 (SOF3 2x2).
        let sof3 = [
            0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 2, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xDA, 0x00,
            0x08, 1, 1, 0, 1, 0, 0, 72, 200, 228, 150, 0xFF, 0xD9,
        ];
        let mut dng = [0u8; 128];
        dng[0..4].copy_from_slice(b"II*\0");
        dng[4..8].copy_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
        dng[8..10].copy_from_slice(&3u16.to_le_bytes()); // 3 tags
        // Tag 259 (Compression = 7)
        dng[10..12].copy_from_slice(&259u16.to_le_bytes());
        dng[12..14].copy_from_slice(&3u16.to_le_bytes()); // SHORT
        dng[14..18].copy_from_slice(&1u32.to_le_bytes()); // count = 1
        dng[18..22].copy_from_slice(&7u32.to_le_bytes());
        // Tag 273 (StripOffsets = 48)
        dng[22..24].copy_from_slice(&273u16.to_le_bytes());
        dng[24..26].copy_from_slice(&4u16.to_le_bytes()); // LONG
        dng[26..30].copy_from_slice(&1u32.to_le_bytes()); // count = 1
        dng[30..34].copy_from_slice(&48u32.to_le_bytes());
        // Tag 279 (StripByteCounts = sof3.len())
        dng[34..36].copy_from_slice(&279u16.to_le_bytes());
        dng[36..38].copy_from_slice(&4u16.to_le_bytes()); // LONG
        dng[38..42].copy_from_slice(&1u32.to_le_bytes()); // count = 1
        dng[42..46].copy_from_slice(&(sof3.len() as u32).to_le_bytes());
        dng[48..48 + sof3.len()].copy_from_slice(&sof3);

        let mut scratch = [0u8; 16384];
        let mut arena = Arena::new(&mut scratch);
        let mut rgba = [0u8; 16];
        let (w, h) = decode_raw_rgba(
            &dng[..48 + sof3.len()],
            &SecurityPolicy::default(),
            &mut arena,
            &mut rgba,
        )
        .unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgba[0], 200);
        assert_eq!(rgba[3], 255);

        // CR3 / non-TIFF rejected
        assert!(
            decode_raw_rgba(
                b"0000ftypcrx ",
                &SecurityPolicy::default(),
                &mut arena,
                &mut rgba
            )
            .is_err()
        );
    }

    #[test]
    fn raw_sof3_12bit_huffman_dht_decode() {
        let sof3_12 = [
            0xFF, 0xD8, // SOI
            0xFF, 0xC4, 0x00, 0x14, 0x00, // DHT: class 0, id 0
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,    // L[1]=1
            0x00, // V[0] = SSSS 0
            0xFF, 0xC3, 0x00, 0x0B, 12, 0, 1, 0, 2, 1, 1, 0x11, 0, // SOF3 12-bit 2x1
            0xFF, 0xDA, 0x00, 0x08, 1, 1, 0, 1, 0, 0,    // SOS pred=1
            0x00, // bits: 0, 0 -> two SSSS=0 samples
            0xFF, 0xD9,
        ];
        let mut cfa = [0u8; 2];
        let (w, h) = decode_lossless_jpeg_sof3(&sof3_12, &mut cfa).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(cfa, [128, 128]);
    }

    fn write_ifd_entry(buf: &mut [u8], off: usize, tag: u16, typ: u16, cnt: u32, val: u32) {
        buf[off..off + 2].copy_from_slice(&tag.to_le_bytes());
        buf[off + 2..off + 4].copy_from_slice(&typ.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&cnt.to_le_bytes());
        buf[off + 8..off + 12].copy_from_slice(&val.to_le_bytes());
    }

    #[test]
    fn raw_dng_compression7_multistrip() {
        // Two 2x1 SOF3 strips stacked to form a 2x2 RGGB image.
        let strip0 = [
            0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 1, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xDA, 0x00,
            0x08, 1, 1, 0, 1, 0, 0, 72, 200, 0xFF, 0xD9,
        ];
        let strip1 = [
            0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 1, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xDA, 0x00,
            0x08, 1, 1, 0, 1, 0, 0, 228, 150, 0xFF, 0xD9,
        ];
        let mut dng = [0u8; 256];
        dng[0..4].copy_from_slice(b"II*\0");
        dng[4..8].copy_from_slice(&8u32.to_le_bytes());
        dng[8..10].copy_from_slice(&5u16.to_le_bytes());
        write_ifd_entry(&mut dng, 10, 256, 4, 1, 2); // ImageWidth = 2
        write_ifd_entry(&mut dng, 22, 257, 4, 1, 2); // ImageLength = 2
        write_ifd_entry(&mut dng, 34, 259, 3, 1, 7); // Compression = 7
        write_ifd_entry(&mut dng, 46, 273, 4, 2, 80); // StripOffsets array at 80
        write_ifd_entry(&mut dng, 58, 279, 4, 2, 88); // StripByteCounts array at 88
        let s0_off = 96u32;
        let s1_off = s0_off + strip0.len() as u32;
        dng[80..84].copy_from_slice(&s0_off.to_le_bytes());
        dng[84..88].copy_from_slice(&s1_off.to_le_bytes());
        dng[88..92].copy_from_slice(&(strip0.len() as u32).to_le_bytes());
        dng[92..96].copy_from_slice(&(strip1.len() as u32).to_le_bytes());
        dng[s0_off as usize..s1_off as usize].copy_from_slice(&strip0);
        let end = s1_off as usize + strip1.len();
        dng[s1_off as usize..end].copy_from_slice(&strip1);

        let mut scratch = [0u8; 16384];
        let mut arena = Arena::new(&mut scratch);
        let mut rgba = [0u8; 16];
        let (w, h) = decode_raw_rgba(
            &dng[..end],
            &SecurityPolicy::default(),
            &mut arena,
            &mut rgba,
        )
        .unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgba[0], 200);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn raw_dng_compression7_tiled() {
        // Two 2x2 SOF3 tiles side-by-side to form a 4x2 RGGB image.
        let tile = [
            0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 2, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xDA, 0x00,
            0x08, 1, 1, 0, 1, 0, 0, 72, 200, 228, 150, 0xFF, 0xD9,
        ];
        let mut dng = [0u8; 256];
        dng[0..4].copy_from_slice(b"II*\0");
        dng[4..8].copy_from_slice(&8u32.to_le_bytes());
        dng[8..10].copy_from_slice(&7u16.to_le_bytes());
        write_ifd_entry(&mut dng, 10, 256, 4, 1, 4); // ImageWidth = 4
        write_ifd_entry(&mut dng, 22, 257, 4, 1, 2); // ImageLength = 2
        write_ifd_entry(&mut dng, 34, 259, 3, 1, 7); // Compression = 7
        write_ifd_entry(&mut dng, 46, 322, 4, 1, 2); // TileWidth = 2
        write_ifd_entry(&mut dng, 58, 323, 4, 1, 2); // TileLength = 2
        write_ifd_entry(&mut dng, 70, 324, 4, 2, 100); // TileOffsets at 100
        write_ifd_entry(&mut dng, 82, 325, 4, 2, 108); // TileByteCounts at 108
        let t0_off = 120u32;
        let t1_off = t0_off + tile.len() as u32;
        dng[100..104].copy_from_slice(&t0_off.to_le_bytes());
        dng[104..108].copy_from_slice(&t1_off.to_le_bytes());
        dng[108..112].copy_from_slice(&(tile.len() as u32).to_le_bytes());
        dng[112..116].copy_from_slice(&(tile.len() as u32).to_le_bytes());
        dng[t0_off as usize..t1_off as usize].copy_from_slice(&tile);
        let end = t1_off as usize + tile.len();
        dng[t1_off as usize..end].copy_from_slice(&tile);

        let mut scratch = [0u8; 16384];
        let mut arena = Arena::new(&mut scratch);
        let mut rgba = [0u8; 32];
        let (w, h) = decode_raw_rgba(
            &dng[..end],
            &SecurityPolicy::default(),
            &mut arena,
            &mut rgba,
        )
        .unwrap();
        assert_eq!((w, h), (4, 2));
        assert_eq!(rgba[0], 200);
        assert_eq!(rgba[8], 200);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn raw_dng_compression7_subifd() {
        let sof3 = [
            0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 2, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xDA, 0x00,
            0x08, 1, 1, 0, 1, 0, 0, 72, 200, 228, 150, 0xFF, 0xD9,
        ];
        let mut dng = [0u8; 256];
        dng[0..4].copy_from_slice(b"II*\0");
        dng[4..8].copy_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
        dng[8..10].copy_from_slice(&2u16.to_le_bytes());
        write_ifd_entry(&mut dng, 10, 259, 3, 1, 1); // IFD0 Compression = 1 (thumbnail)
        write_ifd_entry(&mut dng, 22, 330, 4, 1, 40); // SubIFDs -> offset 40

        // SubIFD at 40 with Compression = 7
        dng[40..42].copy_from_slice(&3u16.to_le_bytes());
        write_ifd_entry(&mut dng, 42, 259, 3, 1, 7);
        write_ifd_entry(&mut dng, 54, 273, 4, 1, 80);
        write_ifd_entry(&mut dng, 66, 279, 4, 1, sof3.len() as u32);
        let end = 80 + sof3.len();
        dng[80..end].copy_from_slice(&sof3);

        let mut scratch = [0u8; 16384];
        let mut arena = Arena::new(&mut scratch);
        let mut rgba = [0u8; 16];
        let (w, h) = decode_raw_rgba(
            &dng[..end],
            &SecurityPolicy::default(),
            &mut arena,
            &mut rgba,
        )
        .unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgba[0], 200);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn raw_arw2_nef_cr3_decoders_and_malformed() {
        // ARW2 16-pixel block: max=1600, min=800, imax=0, imin=1
        let mut bits: u128 = 0x640 | (0x320 << 11) | (1 << 26);
        // Set first non-extremum delta (pixel 2) to 10.
        bits |= 10u128 << 30;
        let block = bits.to_le_bytes();
        let mut arw_out = [0u8; 16];
        decode_arw2_block(&block, &mut arw_out);
        assert_eq!(arw_out[0], (1600 >> 3) as u8);
        assert_eq!(arw_out[1], (800 >> 3) as u8);
        assert!(arw_out[2] >= arw_out[1]);

        // NEF 12-bit delta decode
        let mut nef_out = [0u8; 4];
        let n = decode_nef_delta_12bit(&[16, 32, -16, 0], 1024, 2048, &mut nef_out).unwrap();
        assert_eq!(n, 4);
        assert_eq!(nef_out[0], (1040 >> 4) as u8);
        assert_eq!(nef_out[1], (2080 >> 4) as u8);

        // CR3 mdat extraction + malformed rejection
        let mut cr3 = [0u8; 32];
        cr3[0..4].copy_from_slice(&16u32.to_be_bytes());
        cr3[4..8].copy_from_slice(b"ftyp");
        cr3[8..12].copy_from_slice(b"crx ");
        cr3[16..20].copy_from_slice(&12u32.to_be_bytes());
        cr3[20..24].copy_from_slice(b"mdat");
        cr3[24..28].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(extract_cr3_mdat(&cr3[..28]).unwrap(), &[1, 2, 3, 4]);
        assert!(extract_cr3_mdat(b"invalid").is_err());
    }
}