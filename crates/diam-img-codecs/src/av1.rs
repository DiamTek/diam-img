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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` AV1 OBU and Sequence/Frame Header parser.

use diam_img_core::DiamError;

/// AV1 Open Bitstream Unit (OBU) types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ObuType {
    SequenceHeader = 1,
    TemporalDelimiter = 2,
    FrameHeader = 3,
    TileGroup = 4,
    Metadata = 5,
    Frame = 6,
    RedundantFrameHeader = 7,
    TileList = 8,
    Padding = 15,
}

/// Parsed AV1 sequence header summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub max_frame_width: u32,
    pub max_frame_height: u32,
}

fn read_leb128(data: &[u8], pos: &mut usize) -> Result<usize, DiamError> {
    let mut val = 0usize;
    for i in 0..8 {
        let b = data.get(*pos).copied().ok_or(DiamError::UnexpectedEof)?;
        *pos += 1;
        val |= usize::from(b & 0x7F) << (i * 7);
        if (b & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err(DiamError::CorruptBitstream)
}

/// Parses an AV1 `av1C` / OBU stream and extracts its `Av1SequenceHeader`.
pub fn parse_av1_sequence_header(obu_stream: &[u8]) -> Result<Av1SequenceHeader, DiamError> {
    let mut pos = 0usize;
    while pos < obu_stream.len() {
        let hdr = obu_stream
            .get(pos)
            .copied()
            .ok_or(DiamError::UnexpectedEof)?;
        pos += 1;
        if (hdr & 0x80) != 0 {
            return Err(DiamError::CorruptBitstream);
        }
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        if has_ext {
            if pos >= obu_stream.len() {
                return Err(DiamError::UnexpectedEof);
            }
            pos += 1;
        }
        let size = if has_size {
            read_leb128(obu_stream, &mut pos)?
        } else {
            obu_stream.len().saturating_sub(pos)
        };
        let payload = obu_stream
            .get(pos..pos.saturating_add(size))
            .ok_or(DiamError::UnexpectedEof)?;
        pos += size;

        if obu_type == ObuType::SequenceHeader as u8 {
            return parse_seq_hdr_payload(payload);
        }
    }
    Err(DiamError::InvalidHeader)
}

fn parse_seq_hdr_payload(payload: &[u8]) -> Result<Av1SequenceHeader, DiamError> {
    if payload.len() < 4 {
        return Err(DiamError::UnexpectedEof);
    }
    let b0 = payload.first().copied().unwrap_or(0);
    let seq_profile = (b0 >> 5) & 0x07;
    let still_picture = (b0 & 0x10) != 0;
    let reduced = (b0 & 0x08) != 0;
    if seq_profile > 2 {
        return Err(DiamError::UnsupportedFormat);
    }
    // Simplified bit-level extraction for reduced_still_picture_header.
    let mut bit_pos = if reduced { 5usize } else { 12usize };
    let read_bits = |n: usize, bp: &mut usize| -> Result<u32, DiamError> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte_idx = *bp / 8;
            let bit_idx = 7 - (*bp % 8);
            let b = payload
                .get(byte_idx)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            v = (v << 1) | u32::from((b >> bit_idx) & 1);
            *bp += 1;
        }
        Ok(v)
    };

    let w_bits = read_bits(4, &mut bit_pos)? as usize + 1;
    let h_bits = read_bits(4, &mut bit_pos)? as usize + 1;
    let max_frame_width = read_bits(w_bits, &mut bit_pos)? + 1;
    let max_frame_height = read_bits(h_bits, &mut bit_pos)? + 1;

    Ok(Av1SequenceHeader {
        seq_profile,
        still_picture,
        max_frame_width,
        max_frame_height,
    })
}