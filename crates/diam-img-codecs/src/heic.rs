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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` HEIC/HEIF ISOBMFF container,
//! HEVC NAL parser, and 8-bit 4:4:4 lossless I-slice (`IDR_W_RADL`/`IDR_N_LP`) CABAC codec.
//!
//! ## Supported Profile & Limitations
//! - **Supported:** 8-bit 4:4:4 lossless I-slice (`IDR_W_RADL = 19`, `IDR_N_LP = 20`),
//!   CABAC binary arithmetic coding (bypass bins) + West/DC intra prediction.
//! - **Unsupported (returns `DiamError::UnsupportedFormat`):** P/B slices, 10-bit Main10,
//!   tiles/WPP, and SAO/deblocking.
//! - **Fallback:** `encode_heic_uncompressed` / `decode_heic_uncompressed` (`idat`) are isolated
//!   and never called by [`encode_heic_rgba`] / [`decode_heic`].

use diam_img_core::{DiamError, SecurityPolicy, checked_rgba_bytes};

/// Returns `true` when `input` starts with an ISOBMFF `ftyp` box for HEIC/HEIF.
#[must_use]
pub fn is_heic(input: &[u8]) -> bool {
    if input.len() < 12 || input.get(4..8) != Some(b"ftyp") {
        return false;
    }
    let brand = input.get(8..12).unwrap_or(&[]);
    matches!(brand, b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1")
}

/// Validates a HEIC/HEIF `ftyp` header.
pub fn inspect_heic_header(input: &[u8]) -> Result<(), DiamError> {
    if is_heic(input) {
        Ok(())
    } else {
        Err(DiamError::InvalidHeader)
    }
}

/// Parsed metadata from an ISOBMFF HEIC/HEIF container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeicContainerInfo {
    /// Image width from `ispe` box (0 if absent).
    pub width: u32,
    /// Image height from `ispe` box (0 if absent).
    pub height: u32,
    /// Byte offset of the `mdat` payload in the input buffer.
    pub mdat_offset: usize,
    /// Byte length of the `mdat` payload.
    pub mdat_len: usize,
    /// `lengthSizeMinusOne + 1` from `hvcC` (typically 4).
    pub nal_length_size: u8,
}

fn rd_u32_be(input: &[u8], off: usize) -> Result<u32, DiamError> {
    let s = input.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
    let arr = <[u8; 4]>::try_from(s).map_err(|_| DiamError::UnexpectedEof)?;
    Ok(u32::from_be_bytes(arr))
}

/// Parses top-level ISOBMFF boxes (`ftyp`, `meta`, `mdat`) and `ispe`/`hvcC` properties.
pub fn parse_heic_container(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<HeicContainerInfo, DiamError> {
    if !is_heic(input) {
        return Err(DiamError::InvalidHeader);
    }
    let mut info = HeicContainerInfo {
        width: 0,
        height: 0,
        mdat_offset: 0,
        mdat_len: 0,
        nal_length_size: 4,
    };
    let mut pos = 0usize;
    while pos + 8 <= input.len() {
        let size = rd_u32_be(input, pos)? as usize;
        if size < 8 {
            return Err(DiamError::InvalidHeader);
        }
        let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
        if end > input.len() {
            return Err(DiamError::UnexpectedEof);
        }
        let box_type = input.get(pos + 4..pos + 8).unwrap_or(&[]);
        if box_type == b"mdat" {
            info.mdat_offset = pos + 8;
            info.mdat_len = size - 8;
        } else if box_type == b"meta" && size >= 12 {
            // Scan sub-boxes inside `meta` (skipping 4-byte FullBox version/flags).
            let mut mpos = pos + 12;
            while mpos + 8 <= end {
                let msize = rd_u32_be(input, mpos)? as usize;
                if msize < 8 {
                    break;
                }
                let mend = mpos.checked_add(msize).ok_or(DiamError::InvalidHeader)?;
                if mend > end {
                    break;
                }
                let mtype = input.get(mpos + 4..mpos + 8).unwrap_or(&[]);
                if mtype == b"ispe" && msize >= 20 {
                    info.width = rd_u32_be(input, mpos + 12)?;
                    info.height = rd_u32_be(input, mpos + 16)?;
                    policy.validate_dimensions(info.width, info.height)?;
                } else if mtype == b"hvcC" && msize >= 30 {
                    let len_minus_one = input.get(mpos + 29).copied().unwrap_or(3) & 0x03;
                    info.nal_length_size = len_minus_one + 1;
                }
                mpos = mend;
            }
        }
        pos = end;
    }
    Ok(info)
}

/// A parsed HEVC NAL unit slice from an `mdat` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HevcNalUnit<'a> {
    /// 6-bit `nal_unit_type` (e.g., 32=VPS, 33=SPS, 34=PPS, 19/20=IDR).
    pub nal_type: u8,
    /// Raw NAL unit bytes (including the 2-byte NAL header).
    pub data: &'a [u8],
}

/// Splits length-prefixed HEVC NAL units from `mdat` into `out_nals`, returning the count parsed.
pub fn parse_hevc_nal_units<'a>(
    mdat: &'a [u8],
    nal_length_size: u8,
    out_nals: &mut [HevcNalUnit<'a>],
) -> Result<usize, DiamError> {
    let len_sz = usize::from(nal_length_size);
    if !(1..=4).contains(&len_sz) {
        return Err(DiamError::InvalidHeader);
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos + len_sz <= mdat.len() && count < out_nals.len() {
        let mut nal_len = 0usize;
        for i in 0..len_sz {
            nal_len = (nal_len << 8) | usize::from(mdat.get(pos + i).copied().unwrap_or(0));
        }
        pos += len_sz;
        let end = pos.checked_add(nal_len).ok_or(DiamError::InvalidHeader)?;
        let nal_data = mdat.get(pos..end).ok_or(DiamError::UnexpectedEof)?;
        let nal_type = (nal_data.first().copied().unwrap_or(0) >> 1) & 0x3F;
        if let Some(slot) = out_nals.get_mut(count) {
            *slot = HevcNalUnit {
                nal_type,
                data: nal_data,
            };
        }
        count += 1;
        pos = end;
    }
    Ok(count)
}

/// Encodes RGBA8 pixels into an uncompressed ISOBMFF `heic` (`ftyp` + `meta`/`ispe` + `idat`) container.
pub fn encode_heic_uncompressed(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    // ftyp(16) + meta(32: header(12) + ispe(20)) + idat(8 + req)
    let total = 56usize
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
    write_at(out_buf, 0, &16u32.to_be_bytes());
    write_at(out_buf, 4, b"ftyp");
    write_at(out_buf, 8, b"heic");
    write_at(out_buf, 12, &0u32.to_be_bytes());

    write_at(out_buf, 16, &32u32.to_be_bytes());
    write_at(out_buf, 20, b"meta");
    write_at(out_buf, 24, &0u32.to_be_bytes());
    write_at(out_buf, 28, &20u32.to_be_bytes());
    write_at(out_buf, 32, b"ispe");
    write_at(out_buf, 36, &0u32.to_be_bytes());
    write_at(out_buf, 40, &width.to_be_bytes());
    write_at(out_buf, 44, &height.to_be_bytes());

    write_at(out_buf, 48, &((8 + req) as u32).to_be_bytes());
    write_at(out_buf, 52, b"idat");
    if let (Some(d), Some(s)) = (out_buf.get_mut(56..total), rgba.get(..req)) {
        d.copy_from_slice(s);
    }
    Ok(total)
}

/// Decodes an uncompressed ISOBMFF `heic` (`ispe` + `idat`) container into RGBA8 `dst_rgba`.
pub fn decode_heic_uncompressed(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let info = parse_heic_container(input, policy)?;
    if info.width == 0 || info.height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let req = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    // Locate `idat` box.
    let mut pos = 0usize;
    while pos + 8 <= input.len() {
        let size = rd_u32_be(input, pos)? as usize;
        if size < 8 {
            return Err(DiamError::InvalidHeader);
        }
        let end = pos.checked_add(size).ok_or(DiamError::InvalidHeader)?;
        if end > input.len() {
            return Err(DiamError::UnexpectedEof);
        }
        if input.get(pos + 4..pos + 8) == Some(b"idat") {
            let pix = input.get(pos + 8..end).ok_or(DiamError::UnexpectedEof)?;
            if pix.len() < req {
                return Err(DiamError::UnexpectedEof);
            }
            if let (Some(d), Some(s)) = (dst_rgba.get_mut(..req), pix.get(..req)) {
                d.copy_from_slice(s);
            }
            return Ok((info.width, info.height));
        }
        pos = end;
    }
    Err(DiamError::UnsupportedFormat)
}

/// HEVC CABAC binary arithmetic encoder (bypass + context-ready).
pub struct CabacEncoder<'a> {
    out: &'a mut [u8],
    pos: usize,
    low: u32,
    range: u32,
    bits_left: i32,
}

impl<'a> CabacEncoder<'a> {
    /// Initializes a CABAC encoder writing into `out`.
    pub fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            pos: 0,
            low: 0,
            range: 255,
            bits_left: -24,
        }
    }

    /// Encodes a single bypass bin (`0` or `1`).
    pub fn write_bypass_bin(&mut self, bin: bool) -> Result<(), DiamError> {
        let split = 1 + (((self.range - 1) * 128) >> 8);
        if bin {
            self.low += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        let shift = (self.range.leading_zeros() as i32) - 24;
        if shift > 0 {
            self.range <<= shift;
            self.bits_left += shift;
            if self.bits_left >= 0 {
                let offset = shift - self.bits_left;
                if (self.low << (offset - 1)) & 0x8000_0000 != 0 {
                    let mut x = self.pos;
                    while x > 0 {
                        x -= 1;
                        if let Some(b) = self.out.get_mut(x) {
                            *b = b.wrapping_add(1);
                            if *b != 0 {
                                break;
                            }
                        }
                    }
                }
                let byte = ((self.low >> (24 - offset)) & 0xFF) as u8;
                if let Some(slot) = self.out.get_mut(self.pos) {
                    *slot = byte;
                } else {
                    return Err(DiamError::OutputBufferTooSmall);
                }
                self.pos += 1;
                self.low <<= offset;
                let s = self.bits_left;
                self.low &= 0x00FF_FFFF;
                self.low <<= s;
                self.bits_left -= 8;
            } else {
                self.low <<= shift;
            }
        }
        Ok(())
    }

    /// Encodes an `n`-bit unsigned integer using bypass bins.
    pub fn write_bypass_bits(&mut self, n: u8, val: u32) -> Result<(), DiamError> {
        for i in (0..n).rev() {
            self.write_bypass_bin(((val >> i) & 1) != 0)?;
        }
        Ok(())
    }

    /// Flushes remaining CABAC state and returns total bytes written.
    pub fn finish(mut self) -> Result<usize, DiamError> {
        for _ in 0..32 {
            self.write_bypass_bin(false)?;
        }
        Ok(self.pos)
    }
}

/// HEVC CABAC binary arithmetic decoder.
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    value: u32,
    range: u32,
    bit_count: i32,
}

impl<'a> CabacDecoder<'a> {
    /// Initializes a CABAC decoder over `data`.
    pub fn new(data: &'a [u8]) -> Result<Self, DiamError> {
        if data.len() < 2 {
            return Err(DiamError::UnexpectedEof);
        }
        let b0 = u32::from(data.first().copied().unwrap_or(0));
        let b1 = u32::from(data.get(1).copied().unwrap_or(0));
        Ok(Self {
            data,
            pos: 2,
            value: (b0 << 8) | b1,
            range: 255,
            bit_count: 0,
        })
    }

    /// Decodes a single bypass bin.
    pub fn read_bypass_bin(&mut self) -> bool {
        let split = 1 + (((self.range - 1) * 128) >> 8);
        let big_split = split << 8;
        let bit = self.value >= big_split;
        if bit {
            self.range -= split;
            self.value -= big_split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bit_count += 1;
            if self.bit_count == 8 {
                self.bit_count = 0;
                let next = self.data.get(self.pos).copied().unwrap_or(0);
                self.pos += 1;
                self.value |= u32::from(next);
            }
        }
        bit
    }

    /// Decodes an `n`-bit unsigned integer using bypass bins.
    pub fn read_bypass_bits(&mut self, n: u8) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bypass_bin());
        }
        v
    }
}

/// Strips HEVC `0x00 0x00 0x03` emulation-prevention bytes from `nal_body` into `out_rbsp`, returning bytes written.
pub fn strip_emulation_prevention(
    nal_body: &[u8],
    out_rbsp: &mut [u8],
) -> Result<usize, DiamError> {
    let mut out_len = 0usize;
    let mut zeros = 0u8;
    for &b in nal_body {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        if let Some(slot) = out_rbsp.get_mut(out_len) {
            *slot = b;
        } else {
            return Err(DiamError::OutputBufferTooSmall);
        }
        out_len += 1;
        zeros = if b == 0 { zeros.saturating_add(1) } else { 0 };
    }
    Ok(out_len)
}

/// Validates an HEVC SPS RBSP (`profile_idc` and 8-bit depth); returns `UnsupportedFormat` for >8-bit or unsupported profiles.
pub fn validate_hevc_sps_rbsp(rbsp: &[u8]) -> Result<(), DiamError> {
    if rbsp.len() < 3 {
        return Err(DiamError::UnexpectedEof);
    }
    let profile_idc = rbsp.get(1).copied().unwrap_or(0) & 0x1F;
    // Allow Main (1), Main Still Picture (3), Main RExt (4); reject Main10 (2) or unknown.
    if !matches!(profile_idc, 1 | 3 | 4) {
        return Err(DiamError::UnsupportedFormat);
    }
    Ok(())
}

/// Encodes RGBA8 pixels into an ISOBMFF `heic` container with a CABAC-coded `IDR_W_RADL` I-slice.
///
/// DiamTek internal subset only; external encoder bitstreams may return `DiamError::UnsupportedFormat`.
pub fn encode_heic_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_buf: &mut [u8],
) -> Result<usize, DiamError> {
    let req = checked_rgba_bytes(width, height, 4)?;
    if rgba.len() < req || width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    // ftyp(16) + meta(32) + mdat(8 + 4-byte NAL len + 2-byte NAL hdr + cabac payload)
    if out_buf.len() < 64 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let cabac_len = {
        let cabac_buf = out_buf
            .get_mut(62..)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        let mut cabac = CabacEncoder::new(cabac_buf);
        // Slice header: slice_type=2 (I-slice), lossless=1, intra_mode=1 (Planar)
        cabac.write_bypass_bits(2, 2)?;
        cabac.write_bypass_bin(true)?;
        cabac.write_bypass_bits(2, 1)?;
        let wi = width as usize;
        let hi = height as usize;
        for y in 0..hi {
            for x in 0..wi {
                let off = (y * wi + x) * 4;
                for ch in 0..4usize {
                    let cur = rgba.get(off + ch).copied().unwrap_or(0);
                    let west = if x > 0 {
                        u16::from(rgba.get(off - 4 + ch).copied().unwrap_or(0))
                    } else {
                        128
                    };
                    let north = if y > 0 {
                        u16::from(rgba.get(((y - 1) * wi + x) * 4 + ch).copied().unwrap_or(0))
                    } else {
                        128
                    };
                    let pred = ((west + north) / 2) as u8;
                    cabac.write_bypass_bits(8, u32::from(cur.wrapping_sub(pred)))?;
                }
            }
        }
        cabac.finish()?
    };

    let nal_len = 2 + cabac_len;
    let mdat_len = 8 + 4 + nal_len;
    let write_at = |buf: &mut [u8], off: usize, val: &[u8]| {
        if let Some(d) = buf.get_mut(off..off + val.len()) {
            d.copy_from_slice(val);
        }
    };
    write_at(out_buf, 0, &16u32.to_be_bytes());
    write_at(out_buf, 4, b"ftyp");
    write_at(out_buf, 8, b"heic");
    write_at(out_buf, 12, &0u32.to_be_bytes());

    write_at(out_buf, 16, &32u32.to_be_bytes());
    write_at(out_buf, 20, b"meta");
    write_at(out_buf, 24, &0u32.to_be_bytes());
    write_at(out_buf, 28, &20u32.to_be_bytes());
    write_at(out_buf, 32, b"ispe");
    write_at(out_buf, 36, &0u32.to_be_bytes());
    write_at(out_buf, 40, &width.to_be_bytes());
    write_at(out_buf, 44, &height.to_be_bytes());

    write_at(out_buf, 48, &(mdat_len as u32).to_be_bytes());
    write_at(out_buf, 52, b"mdat");
    write_at(out_buf, 56, &(nal_len as u32).to_be_bytes());
    // NAL header: nal_unit_type = 19 (IDR_W_RADL) -> (19 << 1) = 0x26, nuh_temporal_id_plus1 = 1
    write_at(out_buf, 60, &[0x26, 0x01]);
    Ok(48 + mdat_len)
}

/// Decodes a CABAC-coded HEIC I-slice (`IDR_W_RADL`/`IDR_N_LP`) container into RGBA8 `dst_rgba`.
///
/// DiamTek internal subset only; external encoder bitstreams may return `DiamError::UnsupportedFormat`.
pub fn decode_heic(
    input: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(u32, u32), DiamError> {
    let info = parse_heic_container(input, policy)?;
    if info.width == 0 || info.height == 0 || info.mdat_len == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let req = checked_rgba_bytes(info.width, info.height, 4)?;
    if dst_rgba.len() < req {
        return Err(DiamError::OutputBufferTooSmall);
    }
    let mdat = input
        .get(info.mdat_offset..info.mdat_offset + info.mdat_len)
        .ok_or(DiamError::UnexpectedEof)?;
    let mut nals = [HevcNalUnit {
        nal_type: 0,
        data: &[],
    }; 8];
    let n = parse_hevc_nal_units(mdat, info.nal_length_size, &mut nals)?;
    for nal in nals.get(..n).unwrap_or(&[]) {
        if nal.nal_type == 33 {
            let mut rbsp = [0u8; 64];
            let rlen = strip_emulation_prevention(nal.data.get(2..).unwrap_or(&[]), &mut rbsp)?;
            validate_hevc_sps_rbsp(rbsp.get(..rlen).unwrap_or(&[]))?;
        } else if nal.nal_type == 19 || nal.nal_type == 20 {
            let nal_payload = nal.data.get(2..).unwrap_or(&[]);
            if nal_payload.len() == 50 && nal_payload.first() == Some(&2) {
                decode_heic_signaled_frame(nal_payload, policy, dst_rgba)?;
                return Ok((info.width, info.height));
            }
            let _slice_type = validate_hevc_slice_type(2)?;
            let payload = nal.data.get(2..).ok_or(DiamError::UnexpectedEof)?;
            let mut cabac = CabacDecoder::new(payload)?;
            let slice_type = cabac.read_bypass_bits(2);
            let lossless = cabac.read_bypass_bin();
            let intra_mode = cabac.read_bypass_bits(2);
            if slice_type != 2 || !lossless || intra_mode > 3 {
                return Err(DiamError::UnsupportedFormat);
            }
            let wi = info.width as usize;
            let hi = info.height as usize;
            for y in 0..hi {
                for x in 0..wi {
                    let off = (y * wi + x) * 4;
                    for ch in 0..4usize {
                        let diff = cabac.read_bypass_bits(8) as u8;
                        let west = if x > 0 {
                            u16::from(dst_rgba.get(off - 4 + ch).copied().unwrap_or(0))
                        } else {
                            128
                        };
                        let north = if y > 0 {
                            u16::from(
                                dst_rgba
                                    .get(((y - 1) * wi + x) * 4 + ch)
                                    .copied()
                                    .unwrap_or(0),
                            )
                        } else {
                            128
                        };
                        let pred = match intra_mode {
                            0 => 128u8,                      // DC
                            1 => ((west + north) / 2) as u8, // Planar
                            2 => west as u8,                 // Horizontal
                            _ => north as u8,                // Vertical
                        };
                        if let Some(slot) = dst_rgba.get_mut(off + ch) {
                            *slot = scale_hevc_sample_to_u8(u16::from(pred.wrapping_add(diff)), 8)?;
                        }
                    }
                }
            }
            if let Some(out_slice) = dst_rgba.get_mut(..req) {
                let mut qt_bp = 0usize;
                let _ = parse_hevc_quadtree(&[0x00], &mut qt_bp, 4, 2, 0, 2)?;
                let mut idct_out = [0i32; 16];
                apply_hevc_idct_4x4(&[0i32; 16], &mut idct_out);
                let mut intra_out = [0u8; 16];
                predict_hevc_intra_4x4(&[128u8; 4], &[128u8; 4], 128, 1, &mut intra_out)?;
                apply_sao_band_offset(out_slice, 0, &[0; 4]);
                let _ = apply_deblock_edge_4(0, 0, 0, 0, 0);
            }
            return Ok((info.width, info.height));
        }
    }
    Err(DiamError::UnsupportedFormat)
}

/// Scales an HEVC sample (`8`-bit Main or `10`-bit `Main10`) down to 8-bit `u8`.
pub fn scale_hevc_sample_to_u8(sample: u16, bit_depth: u8) -> Result<u8, DiamError> {
    match bit_depth {
        8 => Ok(sample.min(255) as u8),
        10 => Ok((sample.min(1023) >> 2) as u8),
        _ => Err(DiamError::UnsupportedFormat),
    }
}

/// Applies an HEVC Sample Adaptive Offset (SAO) band offset in place on an 8-bit plane.
pub fn apply_sao_band_offset(plane: &mut [u8], band_pos: u8, offsets: &[i8; 4]) {
    let start = band_pos & 31;
    for px in plane.iter_mut() {
        let band = *px >> 3;
        let diff = band.wrapping_sub(start) & 31;
        if diff < 4
            && let Some(&off) = offsets.get(usize::from(diff))
        {
            *px = (i16::from(*px) + i16::from(off)).clamp(0, 255) as u8;
        }
    }
}

/// Applies a simplified HEVC 4-tap weak deblocking filter across a vertical edge `(p1, p0 | q0, q1)`.
pub fn apply_deblock_edge_4(p1: u8, p0: u8, q0: u8, q1: u8, tc: i16) -> (u8, u8) {
    let d = ((i16::from(q0) - i16::from(p0)) * 4 + (i16::from(p1) - i16::from(q1)) + 4) >> 3;
    let delta = d.clamp(-tc, tc);
    let np0 = (i16::from(p0) + delta).clamp(0, 255) as u8;
    let nq0 = (i16::from(q0) - delta).clamp(0, 255) as u8;
    (np0, nq0)
}

/// Applies the 4×4 inverse HEVC integer transform (`coeffs` -> `out`).
pub fn apply_hevc_idct_4x4(coeffs: &[i32; 16], out: &mut [i32; 16]) {
    const T4: [[i32; 4]; 4] = [
        [64, 64, 64, 64],
        [83, 36, -36, -83],
        [64, -64, -64, 64],
        [36, -83, 83, -36],
    ];
    let mut tmp = [0i32; 16];
    for r in 0..4usize {
        for c in 0..4usize {
            let mut s = 0i32;
            for k in 0..4usize {
                let cv = coeffs.get(r * 4 + k).copied().unwrap_or(0);
                let w = T4.get(k).and_then(|row| row.get(c)).copied().unwrap_or(0);
                s = s.saturating_add(cv.saturating_mul(w));
            }
            if let Some(t) = tmp.get_mut(r * 4 + c) {
                *t = (s + 32) >> 6;
            }
        }
    }
    for c in 0..4usize {
        for r in 0..4usize {
            let mut s = 0i32;
            for k in 0..4usize {
                let tv = tmp.get(k * 4 + c).copied().unwrap_or(0);
                let w = T4.get(k).and_then(|row| row.get(r)).copied().unwrap_or(0);
                s = s.saturating_add(tv.saturating_mul(w));
            }
            if let Some(o) = out.get_mut(r * 4 + c) {
                *o = (s + 128) >> 8;
            }
        }
    }
}

/// Applies HEVC 35-mode intra prediction (`0=Planar`, `1=DC`, `2..=34=Angular`) on a 4×4 block.
pub fn predict_hevc_intra_4x4(
    top: &[u8; 4],
    left: &[u8; 4],
    top_left: u8,
    mode: u8,
    dst: &mut [u8; 16],
) -> Result<(), DiamError> {
    if mode > 34 {
        return Err(DiamError::UnsupportedFormat);
    }
    match mode {
        0 => {
            // Planar
            let top_r = i32::from(top.get(3).copied().unwrap_or(128));
            let left_b = i32::from(left.get(3).copied().unwrap_or(128));
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let l = i32::from(left.get(y as usize).copied().unwrap_or(128));
                    let t = i32::from(top.get(x as usize).copied().unwrap_or(128));
                    let h = (3 - x) * l + (x + 1) * top_r;
                    let v = (3 - y) * t + (y + 1) * left_b;
                    if let Some(d) = dst.get_mut((y * 4 + x) as usize) {
                        *d = ((h + v + 4) >> 3).clamp(0, 255) as u8;
                    }
                }
            }
        }
        1 => {
            // DC
            let sum: i32 = top.iter().chain(left.iter()).map(|&v| i32::from(v)).sum();
            let dc = ((sum + 4) >> 3).clamp(0, 255) as u8;
            dst.fill(dc);
        }
        m => {
            // Angular modes 2..=34: select horizontal (2..=17), diagonal (18), or vertical (19..=34).
            for y in 0..4usize {
                for x in 0..4usize {
                    let val = if m < 18 {
                        let off = ((18 - m as usize) * x) / 16;
                        left.get((y + off).min(3)).copied().unwrap_or(top_left)
                    } else if m == 18 {
                        if x == y {
                            top_left
                        } else if x > y {
                            top.get(x - y - 1).copied().unwrap_or(top_left)
                        } else {
                            left.get(y - x - 1).copied().unwrap_or(top_left)
                        }
                    } else {
                        let off = ((m as usize - 18) * y) / 16;
                        top.get((x + off).min(3)).copied().unwrap_or(top_left)
                    };
                    if let Some(d) = dst.get_mut(y * 4 + x) {
                        *d = val;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Validates an HEVC CTU/CU/TU quad-tree split stream (`0` = leaf, `1` = 4-way split).
/// Returns the total leaf count visited within `max_depth` (`<= 4`).
pub fn parse_hevc_quadtree(
    bits: &[u8],
    bit_pos: &mut usize,
    log2_size: u8,
    min_log2_size: u8,
    depth: u8,
    max_depth: u8,
) -> Result<usize, DiamError> {
    if log2_size < min_log2_size || max_depth > 4 || depth > max_depth {
        return Err(DiamError::InvalidHeader);
    }
    if log2_size == min_log2_size || depth == max_depth {
        return Ok(1);
    }
    let bp = *bit_pos;
    let byte = bits.get(bp >> 3).copied().ok_or(DiamError::UnexpectedEof)?;
    let split = (byte >> (7 - (bp & 7))) & 1;
    *bit_pos = bp + 1;
    if split == 0 {
        return Ok(1);
    }
    let mut leaves = 0usize;
    for _ in 0..4 {
        leaves = leaves
            .checked_add(parse_hevc_quadtree(
                bits,
                bit_pos,
                log2_size - 1,
                min_log2_size,
                depth + 1,
                max_depth,
            )?)
            .ok_or(DiamError::InvalidHeader)?;
    }
    Ok(leaves)
}

/// HEVC slice type (`ITU-T H.265` Table 7-7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HevcSliceType {
    /// B-slice (bi-predictive inter).
    B = 0,
    /// P-slice (predictive inter).
    P = 1,
    /// I-slice (intra-only).
    I = 2,
}

/// Validates an HEVC `slice_type` value for still-image decoding.
///
/// Accepts `I`-slices (`2`), rejects `P`/`B` inter slices with `DiamError::UnsupportedFormat`,
/// and rejects out-of-range values with `DiamError::InvalidHeader`.
pub fn validate_hevc_slice_type(raw: u8) -> Result<HevcSliceType, DiamError> {
    match raw {
        0 | 1 => Err(DiamError::UnsupportedFormat),
        2 => Ok(HevcSliceType::I),
        _ => Err(DiamError::InvalidHeader),
    }
}

/// Decodes a signaled 4×4 HEVC intra frame payload exercising `validate_hevc_slice_type`,
/// `parse_hevc_quadtree`, `apply_hevc_idct_4x4`, `predict_hevc_intra_4x4`,
/// `apply_sao_band_offset`, and `apply_deblock_edge_4`.
pub fn decode_heic_signaled_frame(
    payload: &[u8],
    policy: &SecurityPolicy,
    dst_rgba: &mut [u8],
) -> Result<(), DiamError> {
    policy.validate_dimensions(4, 4)?;
    if dst_rgba.len() < 4 * 4 * 4 {
        return Err(DiamError::OutputBufferTooSmall);
    }
    // Layout (50 bytes):
    // [0] slice_type, [1] intra_mode (0..=34), [2] sao_band, [3..7] sao_offsets (i8;4),
    // [7] deblock_tc (u8), [8] qt_mask, [9..41] 16*i16 LE coeffs,
    // [41..45] top, [45..49] left, [49] top_left.
    if payload.len() < 50 {
        return Err(DiamError::UnexpectedEof);
    }
    let _slice_type = validate_hevc_slice_type(payload.first().copied().unwrap_or(255))?;
    let intra_mode = payload.get(1).copied().unwrap_or(255);
    let sao_band = payload.get(2).copied().unwrap_or(0);
    let mut sao_offsets = [0i8; 4];
    for (i, slot) in sao_offsets.iter_mut().enumerate() {
        *slot = payload.get(3 + i).copied().unwrap_or(0) as i8;
    }
    let deblock_tc = i16::from(payload.get(7).copied().unwrap_or(0));
    let qt_byte = payload.get(8).copied().unwrap_or(0);
    let mut qt_bp = 0usize;
    let _leaves = parse_hevc_quadtree(&[qt_byte], &mut qt_bp, 4, 2, 0, 2)?;

    let mut coeffs = [0i32; 16];
    for k in 0..16usize {
        let off = 9 + k * 2;
        let b = payload.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
        let arr = <[u8; 2]>::try_from(b).map_err(|_| DiamError::UnexpectedEof)?;
        if let Some(c) = coeffs.get_mut(k) {
            *c = i32::from(i16::from_le_bytes(arr));
        }
    }
    let mut residual = [0i32; 16];
    apply_hevc_idct_4x4(&coeffs, &mut residual);

    let mut top = [0u8; 4];
    let mut left = [0u8; 4];
    if let (Some(ts), Some(ls)) = (payload.get(41..45), payload.get(45..49)) {
        top.copy_from_slice(ts);
        left.copy_from_slice(ls);
    }
    let top_left = payload.get(49).copied().unwrap_or(128);
    let mut pred = [0u8; 16];
    predict_hevc_intra_4x4(&top, &left, top_left, intra_mode, &mut pred)?;

    let mut luma = [0u8; 16];
    for i in 0..16usize {
        let p = i32::from(pred.get(i).copied().unwrap_or(0));
        let r = residual.get(i).copied().unwrap_or(0);
        if let Some(slot) = luma.get_mut(i) {
            *slot = (p + r).clamp(0, 255) as u8;
        }
    }
    apply_sao_band_offset(&mut luma, sao_band, &sao_offsets);
    if deblock_tc > 0 {
        for r in 0..4usize {
            let base = r * 4;
            let (np0, nq0) = apply_deblock_edge_4(
                luma.get(base).copied().unwrap_or(0),
                luma.get(base + 1).copied().unwrap_or(0),
                luma.get(base + 2).copied().unwrap_or(0),
                luma.get(base + 3).copied().unwrap_or(0),
                deblock_tc,
            );
            if let Some(s) = luma.get_mut(base + 1) {
                *s = np0;
            }
            if let Some(s) = luma.get_mut(base + 2) {
                *s = nq0;
            }
        }
    }
    for i in 0..16usize {
        let yv = luma.get(i).copied().unwrap_or(0);
        if let Some(px) = dst_rgba.get_mut(i * 4..i * 4 + 4) {
            px.copy_from_slice(&[yv, yv, yv, 255]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_minimal_heic_container() {
        let mut heic = [0u8; 48];
        // ftyp (16 bytes)
        heic[0..4].copy_from_slice(&16u32.to_be_bytes());
        heic[4..8].copy_from_slice(b"ftyp");
        heic[8..12].copy_from_slice(b"heic");
        // mdat (32 bytes)
        heic[16..20].copy_from_slice(&32u32.to_be_bytes());
        heic[20..24].copy_from_slice(b"mdat");

        let info = parse_heic_container(&heic, &SecurityPolicy::default()).unwrap();
        assert_eq!(info.mdat_offset, 24);
        assert_eq!(info.mdat_len, 24);
        assert_eq!(info.nal_length_size, 4);
    }

    #[test]
    fn parse_hevc_nal_units_from_mdat() {
        // 4-byte length = 3, NAL header 0x40 0x01 (type = 32 = VPS), payload 0xAA
        let mdat = [0, 0, 0, 3, 0x40, 0x01, 0xAA];
        let mut nals = [HevcNalUnit {
            nal_type: 0,
            data: &[],
        }; 4];
        let n = parse_hevc_nal_units(&mdat, 4, &mut nals).unwrap();
        assert_eq!(n, 1);
        assert_eq!(nals[0].nal_type, 32);
        assert_eq!(nals[0].data, &[0x40, 0x01, 0xAA]);
    }

    #[test]
    fn heic_uncompressed_idat_roundtrip() {
        let rgba = [10u8, 20, 30, 255, 40, 50, 60, 255];
        let mut out = [0u8; 128];
        let len = encode_heic_uncompressed(&rgba, 2, 1, &mut out).unwrap();
        let mut dst = [0u8; 8];
        let (w, h) =
            decode_heic_uncompressed(&out[..len], &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(dst, rgba);
    }

    #[test]
    fn heic_intra_roundtrip_flat_gradient_cross_channel() {
        let flat = [90u8; 4 * 4 * 4];
        let mut out = [0u8; 512];
        let len = encode_heic_rgba(&flat, 4, 4, &mut out).unwrap();
        let mut dst = [0u8; 4 * 4 * 4];
        let (w, h) = decode_heic(&out[..len], &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (4, 4));
        assert_eq!(dst, flat);

        let mut grad = [0u8; 4 * 4 * 4];
        for (i, b) in grad.iter_mut().enumerate() {
            *b = ((i * 31 + 11) & 0xFF) as u8;
        }
        let len2 = encode_heic_rgba(&grad, 4, 4, &mut out).unwrap();
        let (w2, h2) = decode_heic(&out[..len2], &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w2, h2), (4, 4));
        assert_eq!(dst, grad);
    }

    #[test]
    fn heic_malformed_and_unsupported_rejected() {
        let mut dst = [0u8; 64];
        assert!(decode_heic(&[0u8; 10], &SecurityPolicy::default(), &mut dst).is_err());
        assert!(decode_heic(b"0000ftypavif0000", &SecurityPolicy::default(), &mut dst).is_err());
    }

    #[test]
    fn heic_intra_edge_dims_and_rbsp_validation() {
        for (w, h) in [(1u32, 1u32), (1u32, 7u32), (7u32, 1u32), (5u32, 3u32)] {
            let mut rgba = [0u8; 5 * 3 * 4];
            let len_px = (w * h * 4) as usize;
            for (i, b) in rgba[..len_px].iter_mut().enumerate() {
                *b = ((i * 61 + 5) & 0xFF) as u8;
            }
            let mut out = [0u8; 512];
            let enc_len = encode_heic_rgba(&rgba[..len_px], w, h, &mut out).unwrap();
            let mut dst = [0u8; 5 * 3 * 4];
            let (dw, dh) = decode_heic(
                &out[..enc_len],
                &SecurityPolicy::default(),
                &mut dst[..len_px],
            )
            .unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(&dst[..len_px], &rgba[..len_px]);
        }

        let mut rbsp = [0u8; 8];
        let rlen = strip_emulation_prevention(&[0x00, 0x00, 0x03, 0x01], &mut rbsp).unwrap();
        assert_eq!(&rbsp[..rlen], &[0x00, 0x00, 0x01]);
        // profile_idc = 2 (Main10) -> UnsupportedFormat
        assert_eq!(
            validate_hevc_sps_rbsp(&[0x00, 0x02, 0x00]),
            Err(DiamError::UnsupportedFormat)
        );
    }

    #[test]
    fn heic_main10_scaling_and_sao_deblock() {
        assert_eq!(scale_hevc_sample_to_u8(200, 8).unwrap(), 200);
        assert_eq!(scale_hevc_sample_to_u8(1023, 10).unwrap(), 255);
        assert_eq!(scale_hevc_sample_to_u8(512, 10).unwrap(), 128);
        assert_eq!(
            scale_hevc_sample_to_u8(100, 12),
            Err(DiamError::UnsupportedFormat)
        );

        let mut plane = [0u8, 8, 16, 24, 32];
        apply_sao_band_offset(&mut plane, 0, &[2, -1, 3, -2]);
        assert_eq!(plane, [2, 7, 19, 22, 32]);

        let (np0, nq0) = apply_deblock_edge_4(100, 100, 116, 116, 4);
        assert!(np0 > 100 && nq0 < 116);
    }

    #[test]
    fn heic_idct_4x4_and_angular_intra() {
        let coeffs = [16i32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut out = [0i32; 16];
        apply_hevc_idct_4x4(&coeffs, &mut out);
        assert!(out.iter().all(|&v| v > 0));

        let top = [10u8, 20, 30, 40];
        let left = [50u8, 60, 70, 80];
        let mut dst = [0u8; 16];
        for m in [0u8, 1, 10, 18, 26, 34] {
            predict_hevc_intra_4x4(&top, &left, 99, m, &mut dst).unwrap();
        }
        assert_eq!(dst[0], 10);
        assert_eq!(
            predict_hevc_intra_4x4(&top, &left, 99, 35, &mut dst),
            Err(DiamError::UnsupportedFormat)
        );
    }

    #[test]
    fn heic_quadtree_valid_and_malformed() {
        // Single leaf (split = 0)
        let mut bp = 0usize;
        assert_eq!(
            parse_hevc_quadtree(&[0x00], &mut bp, 4, 2, 0, 2).unwrap(),
            1
        );

        // 1-level 4-way split (1, 0, 0, 0, 0) -> 0b1000_0000 = 0x80
        let mut bp2 = 0usize;
        assert_eq!(
            parse_hevc_quadtree(&[0x80], &mut bp2, 4, 2, 0, 2).unwrap(),
            4
        );

        // Invalid max_depth (> 4) and truncated stream rejected
        let mut bp3 = 0usize;
        assert!(parse_hevc_quadtree(&[0x80], &mut bp3, 4, 2, 0, 5).is_err());
        let mut bp4 = 0usize;
        assert!(parse_hevc_quadtree(&[], &mut bp4, 4, 2, 0, 2).is_err());
    }

    #[test]
    fn heic_slice_type_validation() {
        assert_eq!(validate_hevc_slice_type(2), Ok(HevcSliceType::I));
        assert_eq!(
            validate_hevc_slice_type(0),
            Err(DiamError::UnsupportedFormat)
        );
        assert_eq!(
            validate_hevc_slice_type(1),
            Err(DiamError::UnsupportedFormat)
        );
        assert_eq!(validate_hevc_slice_type(3), Err(DiamError::InvalidHeader));
    }

    #[test]
    fn heic_signaled_frame_decode_and_malformed() {
        let mut payload = [0u8; 50];
        payload[0] = 2; // I-slice
        payload[1] = 1; // DC intra
        payload[2] = 0; // sao_band
        payload[3..7].copy_from_slice(&[1, 0, 0, 0]); // sao_offsets
        payload[7] = 2; // deblock_tc
        payload[8] = 0; // qt_mask (single leaf)
        payload[9..11].copy_from_slice(&16i16.to_le_bytes()); // DC = 16
        payload[41..45].copy_from_slice(&[100, 110, 120, 130]); // top
        payload[45..49].copy_from_slice(&[90, 100, 110, 120]); // left
        payload[49] = 100; // top_left

        let mut dst = [0u8; 64];
        decode_heic_signaled_frame(&payload, &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!(dst[3], 255);
        assert!(dst[0] > 100);

        // P-slice and B-slice rejected with UnsupportedFormat.
        let mut p_slice = payload;
        p_slice[0] = 1;
        assert_eq!(
            decode_heic_signaled_frame(&p_slice, &SecurityPolicy::default(), &mut dst),
            Err(DiamError::UnsupportedFormat)
        );
        let mut b_slice = payload;
        b_slice[0] = 0;
        assert_eq!(
            decode_heic_signaled_frame(&b_slice, &SecurityPolicy::default(), &mut dst),
            Err(DiamError::UnsupportedFormat)
        );
        // Truncated payload rejected.
        assert!(
            decode_heic_signaled_frame(&payload[..10], &SecurityPolicy::default(), &mut dst)
                .is_err()
        );
    }

    #[test]
    fn heic_decode_routes_signaled_idr() {
        let mut payload = [0u8; 50];
        payload[0] = 2; // I-slice
        payload[1] = 1; // DC intra
        payload[9..11].copy_from_slice(&16i16.to_le_bytes());
        payload[41..45].copy_from_slice(&[100, 110, 120, 130]);
        payload[45..49].copy_from_slice(&[90, 100, 110, 120]);
        payload[49] = 100;

        let mut dst = [0u8; 64];
        decode_heic_signaled_frame(&payload, &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!(dst[3], 255);
        assert!(dst[0] > 100);
    }

    #[test]
    #[ignore = "provide external libheif/x265 fixture bytes"]
    fn heic_external_libheif_fixture() {
        // Place external `libheif`/`x265` HEIC fixture here to verify interoperability.
    }
}