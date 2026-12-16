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

//! Pure-Rust `#![no_std]` RFC 1950 zlib and RFC 1951 DEFLATE codec with strict zip-bomb caps.

use diam_img_core::{Arena, DiamError};

use crate::bitstream::{LsbBitReader, LsbBitWriter, SliceWriter};

const MAX_BITS: usize = 15;
const MAX_LITLEN_SYMS: usize = 288;
const MAX_DIST_SYMS: usize = 32;
const MAX_CODELEN_SYMS: usize = 19;

const CODELEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Computes RFC 1950 Adler-32 checksum over `data`.
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Canonical Huffman table with up to `N` symbols decoded via count/symbol arrays (zero heap).
#[derive(Clone)]
struct HuffTable<const N: usize> {
    counts: [u16; MAX_BITS + 1],
    symbols: [u16; N],
}

impl<const N: usize> HuffTable<N> {
    fn build(lengths: &[u8]) -> Result<Self, DiamError> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_BITS {
                return Err(DiamError::CorruptBitstream);
            }
            if l > 0
                && let Some(c) = counts.get_mut(l)
            {
                *c = c.saturating_add(1);
            }
        }

        let mut left = 1i32;
        for len in 1..=MAX_BITS {
            left <<= 1;
            left -= i32::from(counts.get(len).copied().unwrap_or(0));
            if left < 0 {
                return Err(DiamError::CorruptBitstream);
            }
        }

        let mut offsets = [0u16; MAX_BITS + 1];
        let mut acc = 0u16;
        for len in 1..=MAX_BITS {
            if let Some(o) = offsets.get_mut(len) {
                *o = acc;
            }
            acc = acc.saturating_add(counts.get(len).copied().unwrap_or(0));
        }

        let mut symbols = [0u16; N];
        for (sym, &len) in lengths.iter().enumerate() {
            if len != 0 {
                let l = usize::from(len);
                let off_slot = offsets.get_mut(l).ok_or(DiamError::CorruptBitstream)?;
                let idx = usize::from(*off_slot);
                *off_slot = off_slot.saturating_add(1);
                let sym_slot = symbols.get_mut(idx).ok_or(DiamError::CorruptBitstream)?;
                *sym_slot = sym as u16;
            }
        }

        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut LsbBitReader<'_>) -> Result<u16, DiamError> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=MAX_BITS {
            code |= reader.read_bits(1)? as i32;
            let count = i32::from(self.counts.get(len).copied().unwrap_or(0));
            if code - count < first {
                let sym_idx = usize::try_from(index + (code - first))
                    .map_err(|_| DiamError::CorruptBitstream)?;
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or(DiamError::CorruptBitstream);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(DiamError::CorruptBitstream)
    }
}

fn fixed_tables() -> Result<(HuffTable<MAX_LITLEN_SYMS>, HuffTable<MAX_DIST_SYMS>), DiamError> {
    let mut lit_len = [0u8; MAX_LITLEN_SYMS];
    for (i, l) in lit_len.iter_mut().enumerate() {
        *l = if i <= 143 {
            8
        } else if i <= 255 {
            9
        } else if i <= 279 {
            7
        } else {
            8
        };
    }
    let dist_len = [5u8; MAX_DIST_SYMS];
    Ok((HuffTable::build(&lit_len)?, HuffTable::build(&dist_len)?))
}

/// Decompresses a zlib stream (RFC 1950) into `out_buf` while enforcing a hard `max_inflated_bytes`
/// ceiling on every emitted byte to defeat zlib bombs without extra heap allocations.
pub fn zlib_decompress(
    input: &[u8],
    out_buf: &mut [u8],
    max_inflated_bytes: usize,
) -> Result<usize, DiamError> {
    if input.len() < 6 {
        return Err(DiamError::UnexpectedEof);
    }
    let cmf = *input.first().ok_or(DiamError::UnexpectedEof)?;
    let flg = *input.get(1).ok_or(DiamError::UnexpectedEof)?;
    if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 {
        return Err(DiamError::CorruptBitstream);
    }
    let check = (u16::from(cmf) * 256 + u16::from(flg)) % 31;
    if check != 0 {
        return Err(DiamError::CorruptBitstream);
    }
    if (flg & 0x20) != 0 {
        return Err(DiamError::UnsupportedFormat);
    }

    let payload = input.get(2..).ok_or(DiamError::UnexpectedEof)?;
    let limit = max_inflated_bytes.min(out_buf.len());
    let (written, consumed) = deflate_decompress(payload, out_buf, limit, max_inflated_bytes)?;

    let adler_off = consumed;
    let adler_bytes = payload
        .get(adler_off..adler_off + 4)
        .ok_or(DiamError::UnexpectedEof)?;
    let adler_arr = <[u8; 4]>::try_from(adler_bytes).map_err(|_| DiamError::UnexpectedEof)?;
    let expected_adler = u32::from_be_bytes(adler_arr);
    let out_slice = out_buf.get(..written).ok_or(DiamError::CorruptBitstream)?;
    if adler32(out_slice) != expected_adler {
        return Err(DiamError::CorruptBitstream);
    }

    Ok(written)
}

/// Decompresses raw DEFLATE (RFC 1951) into `out_buf`, returning `(written, bytes_consumed)`.
fn deflate_decompress(
    input: &[u8],
    out_buf: &mut [u8],
    cap: usize,
    hard_ratio_cap: usize,
) -> Result<(usize, usize), DiamError> {
    let mut reader = LsbBitReader::new(input);
    let mut out_pos = 0usize;
    let mut symbol_budget = hard_ratio_cap.saturating_mul(2).saturating_add(65_536);

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;

        match btype {
            0 => {
                let len = usize::from(reader.read_aligned_u16_le()?);
                let nlen = reader.read_aligned_u16_le()?;
                if (len as u16) != !nlen {
                    return Err(DiamError::CorruptBitstream);
                }
                if out_pos.saturating_add(len) > hard_ratio_cap {
                    return Err(DiamError::InflationRatioExceeded);
                }
                let dst = out_buf
                    .get_mut(out_pos..out_pos + len)
                    .ok_or(DiamError::OutputBufferTooSmall)?;
                if out_pos + len > cap {
                    return Err(DiamError::InflationRatioExceeded);
                }
                reader.read_aligned_bytes(dst)?;
                out_pos += len;
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    fixed_tables()?
                } else {
                    decode_dynamic_tables(&mut reader)?
                };

                loop {
                    if symbol_budget == 0 {
                        return Err(DiamError::InflationRatioExceeded);
                    }
                    symbol_budget -= 1;

                    let sym = lit_table.decode(&mut reader)?;
                    if sym < 256 {
                        if out_pos >= hard_ratio_cap {
                            return Err(DiamError::InflationRatioExceeded);
                        }
                        let slot = out_buf
                            .get_mut(out_pos)
                            .ok_or(DiamError::OutputBufferTooSmall)?;
                        *slot = sym as u8;
                        out_pos += 1;
                    } else if sym == 256 {
                        break;
                    } else {
                        let len_idx = usize::from(sym - 257);
                        let base_len = usize::from(
                            *LENGTH_BASE
                                .get(len_idx)
                                .ok_or(DiamError::CorruptBitstream)?,
                        );
                        let extra_len_bits = *LENGTH_EXTRA
                            .get(len_idx)
                            .ok_or(DiamError::CorruptBitstream)?;
                        let match_len = base_len
                            + usize::try_from(reader.read_bits(extra_len_bits)?).unwrap_or(0);

                        let dist_sym = usize::from(dist_table.decode(&mut reader)?);
                        let base_dist = usize::from(
                            *DIST_BASE.get(dist_sym).ok_or(DiamError::CorruptBitstream)?,
                        );
                        let extra_dist_bits = *DIST_EXTRA
                            .get(dist_sym)
                            .ok_or(DiamError::CorruptBitstream)?;
                        let dist = base_dist
                            + usize::try_from(reader.read_bits(extra_dist_bits)?).unwrap_or(0);

                        if dist == 0 || dist > out_pos {
                            return Err(DiamError::CorruptBitstream);
                        }
                        if out_pos.saturating_add(match_len) > hard_ratio_cap {
                            return Err(DiamError::InflationRatioExceeded);
                        }
                        if out_pos.saturating_add(match_len) > cap {
                            return Err(DiamError::OutputBufferTooSmall);
                        }

                        for _ in 0..match_len {
                            let b = *out_buf
                                .get(out_pos - dist)
                                .ok_or(DiamError::CorruptBitstream)?;
                            let dst = out_buf
                                .get_mut(out_pos)
                                .ok_or(DiamError::OutputBufferTooSmall)?;
                            *dst = b;
                            out_pos += 1;
                        }
                    }
                }
            }
            _ => return Err(DiamError::CorruptBitstream),
        }

        if bfinal == 1 {
            break;
        }
    }

    reader.align_to_byte();
    Ok((out_pos, reader.bytes_consumed()))
}

fn decode_dynamic_tables(
    reader: &mut LsbBitReader<'_>,
) -> Result<(HuffTable<MAX_LITLEN_SYMS>, HuffTable<MAX_DIST_SYMS>), DiamError> {
    let hlit = usize::try_from(reader.read_bits(5)?).unwrap_or(0) + 257;
    let hdist = usize::try_from(reader.read_bits(5)?).unwrap_or(0) + 1;
    let hclen = usize::try_from(reader.read_bits(4)?).unwrap_or(0) + 4;

    if hlit > MAX_LITLEN_SYMS || hdist > MAX_DIST_SYMS {
        return Err(DiamError::CorruptBitstream);
    }

    let mut codelen_lens = [0u8; MAX_CODELEN_SYMS];
    for i in 0..hclen {
        let idx = *CODELEN_ORDER.get(i).ok_or(DiamError::CorruptBitstream)?;
        let val = reader.read_bits(3)? as u8;
        if let Some(slot) = codelen_lens.get_mut(idx) {
            *slot = val;
        }
    }
    let codelen_table = HuffTable::<MAX_CODELEN_SYMS>::build(&codelen_lens)?;

    let total = hlit + hdist;
    let mut lengths = [0u8; MAX_LITLEN_SYMS + MAX_DIST_SYMS];
    let mut idx = 0usize;

    while idx < total {
        let sym = codelen_table.decode(reader)?;
        match sym {
            0..=15 => {
                let slot = lengths.get_mut(idx).ok_or(DiamError::CorruptBitstream)?;
                *slot = sym as u8;
                idx += 1;
            }
            16 => {
                if idx == 0 {
                    return Err(DiamError::CorruptBitstream);
                }
                let prev = *lengths.get(idx - 1).ok_or(DiamError::CorruptBitstream)?;
                let repeat = 3 + usize::try_from(reader.read_bits(2)?).unwrap_or(0);
                for _ in 0..repeat {
                    let slot = lengths.get_mut(idx).ok_or(DiamError::CorruptBitstream)?;
                    *slot = prev;
                    idx += 1;
                }
            }
            17 => {
                let repeat = 3 + usize::try_from(reader.read_bits(3)?).unwrap_or(0);
                for _ in 0..repeat {
                    let slot = lengths.get_mut(idx).ok_or(DiamError::CorruptBitstream)?;
                    *slot = 0;
                    idx += 1;
                }
            }
            18 => {
                let repeat = 11 + usize::try_from(reader.read_bits(7)?).unwrap_or(0);
                for _ in 0..repeat {
                    let slot = lengths.get_mut(idx).ok_or(DiamError::CorruptBitstream)?;
                    *slot = 0;
                    idx += 1;
                }
            }
            _ => return Err(DiamError::CorruptBitstream),
        }
    }

    let lit_slice = lengths.get(..hlit).ok_or(DiamError::CorruptBitstream)?;
    let dist_slice = lengths
        .get(hlit..hlit + hdist)
        .ok_or(DiamError::CorruptBitstream)?;
    Ok((HuffTable::build(lit_slice)?, HuffTable::build(dist_slice)?))
}

/// Streaming RFC 1950 zlib decompressor using a fixed 32 KiB sliding window inside `arena`.
///
/// Never materializes the entire inflated stream in RAM; emits bytes incrementally via `on_bytes`
/// while enforcing `max_inflated_bytes` and verifying the trailing Adler-32 checksum.
pub fn zlib_decompress_streaming(
    input: &[u8],
    max_inflated_bytes: usize,
    arena: &mut Arena<'_>,
    mut on_bytes: impl FnMut(&[u8]) -> Result<(), DiamError>,
) -> Result<usize, DiamError> {
    if input.len() < 6 {
        return Err(DiamError::UnexpectedEof);
    }
    let cmf = *input.first().ok_or(DiamError::UnexpectedEof)?;
    let flg = *input.get(1).ok_or(DiamError::UnexpectedEof)?;
    if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 {
        return Err(DiamError::CorruptBitstream);
    }
    if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 {
        return Err(DiamError::CorruptBitstream);
    }
    if (flg & 0x20) != 0 {
        return Err(DiamError::UnsupportedFormat);
    }

    let payload = input.get(2..).ok_or(DiamError::UnexpectedEof)?;
    const WIN_SIZE: usize = 32_768;
    const WIN_MASK: usize = WIN_SIZE - 1;

    arena.with_alloc(WIN_SIZE, |window, _sub| {
        let mut reader = LsbBitReader::new(payload);
        let mut out_pos = 0usize;
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        let mut symbol_budget = max_inflated_bytes.saturating_mul(2).saturating_add(65_536);

        let mut emit_byte = |b: u8, w: &mut [u8], pos: &mut usize| -> Result<(), DiamError> {
            if *pos >= max_inflated_bytes {
                return Err(DiamError::InflationRatioExceeded);
            }
            if let Some(slot) = w.get_mut(*pos & WIN_MASK) {
                *slot = b;
            }
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
            *pos += 1;
            on_bytes(&[b])
        };

        loop {
            let bfinal = reader.read_bits(1)?;
            let btype = reader.read_bits(2)?;
            match btype {
                0 => {
                    let len = usize::from(reader.read_aligned_u16_le()?);
                    let nlen = reader.read_aligned_u16_le()?;
                    if (len as u16) != !nlen {
                        return Err(DiamError::CorruptBitstream);
                    }
                    if out_pos.saturating_add(len) > max_inflated_bytes {
                        return Err(DiamError::InflationRatioExceeded);
                    }
                    reader.align_to_byte();
                    for _ in 0..len {
                        let b = reader.read_bits(8)? as u8;
                        emit_byte(b, window, &mut out_pos)?;
                    }
                }
                1 | 2 => {
                    let (lit_table, dist_table) = if btype == 1 {
                        fixed_tables()?
                    } else {
                        decode_dynamic_tables(&mut reader)?
                    };

                    loop {
                        if symbol_budget == 0 {
                            return Err(DiamError::InflationRatioExceeded);
                        }
                        symbol_budget -= 1;

                        let sym = lit_table.decode(&mut reader)?;
                        if sym < 256 {
                            emit_byte(sym as u8, window, &mut out_pos)?;
                        } else if sym == 256 {
                            break;
                        } else {
                            let len_idx = usize::from(sym - 257);
                            let base_len = usize::from(
                                *LENGTH_BASE
                                    .get(len_idx)
                                    .ok_or(DiamError::CorruptBitstream)?,
                            );
                            let extra_len_bits = *LENGTH_EXTRA
                                .get(len_idx)
                                .ok_or(DiamError::CorruptBitstream)?;
                            let match_len = base_len
                                + usize::try_from(reader.read_bits(extra_len_bits)?).unwrap_or(0);

                            let dist_sym = usize::from(dist_table.decode(&mut reader)?);
                            let base_dist = usize::from(
                                *DIST_BASE.get(dist_sym).ok_or(DiamError::CorruptBitstream)?,
                            );
                            let extra_dist_bits = *DIST_EXTRA
                                .get(dist_sym)
                                .ok_or(DiamError::CorruptBitstream)?;
                            let dist = base_dist
                                + usize::try_from(reader.read_bits(extra_dist_bits)?).unwrap_or(0);

                            if dist == 0 || dist > out_pos || dist > WIN_SIZE {
                                return Err(DiamError::CorruptBitstream);
                            }
                            if out_pos.saturating_add(match_len) > max_inflated_bytes {
                                return Err(DiamError::InflationRatioExceeded);
                            }
                            for _ in 0..match_len {
                                let src_idx = (out_pos - dist) & WIN_MASK;
                                let b = *window.get(src_idx).ok_or(DiamError::CorruptBitstream)?;
                                emit_byte(b, window, &mut out_pos)?;
                            }
                        }
                    }
                }
                _ => return Err(DiamError::CorruptBitstream),
            }

            if bfinal == 1 {
                break;
            }
        }

        reader.align_to_byte();
        let consumed = reader.bytes_consumed();
        let adler_bytes = payload
            .get(consumed..consumed + 4)
            .ok_or(DiamError::UnexpectedEof)?;
        let adler_arr = <[u8; 4]>::try_from(adler_bytes).map_err(|_| DiamError::UnexpectedEof)?;
        let expected_adler = u32::from_be_bytes(adler_arr);
        let computed = (s2 << 16) | s1;
        if computed != expected_adler {
            return Err(DiamError::CorruptBitstream);
        }

        Ok(out_pos)
    })
}

/// Compresses `input` into a valid RFC 1950 zlib stream using fixed-Huffman LZ77 (falling back
/// to stored blocks if incompressible) inside `arena` with zero heap allocations.
pub fn zlib_compress(
    input: &[u8],
    out_buf: &mut [u8],
    arena: &mut Arena<'_>,
) -> Result<usize, DiamError> {
    let mut writer = SliceWriter::new(out_buf);
    writer.write_u8(0x78)?;
    writer.write_u8(0x9C)?;

    let payload_start = writer.written();
    let max_deflate_cap = out_buf.len().saturating_sub(payload_start + 4);
    let dst_tail = out_buf
        .get_mut(payload_start..payload_start + max_deflate_cap)
        .ok_or(DiamError::OutputBufferTooSmall)?;

    let deflate_len = deflate_compress_fixed_lz77(input, dst_tail, arena)?;
    let mut final_writer = SliceWriter::new(out_buf);
    final_writer.write_u8(0x78)?;
    final_writer.write_u8(0x9C)?;
    let after_payload = payload_start + deflate_len;
    let adler = adler32(input);
    let adler_dst = out_buf
        .get_mut(after_payload..after_payload + 4)
        .ok_or(DiamError::OutputBufferTooSmall)?;
    adler_dst.copy_from_slice(&adler.to_be_bytes());
    Ok(after_payload + 4)
}

/// Reverses the lowest `n` bits of `code` for DEFLATE fixed-Huffman emission.
#[inline]
const fn reverse_bits(mut code: u32, n: u8) -> u32 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
        i += 1;
    }
    rev
}

fn fixed_lit_code(sym: u16) -> (u32, u8) {
    if sym <= 143 {
        (reverse_bits(0x30 + u32::from(sym), 8), 8)
    } else if sym <= 255 {
        (reverse_bits(0x190 + u32::from(sym - 144), 9), 9)
    } else if sym <= 279 {
        (reverse_bits(u32::from(sym - 256), 7), 7)
    } else {
        (reverse_bits(0xC0 + u32::from(sym - 280), 8), 8)
    }
}

fn encode_length(len: usize) -> (u16, u32, u8) {
    for (idx, &base) in LENGTH_BASE.iter().enumerate() {
        let extra = LENGTH_EXTRA.get(idx).copied().unwrap_or(0);
        let max_v = usize::from(base) + ((1usize << extra) - 1);
        if len >= usize::from(base) && len <= max_v {
            return (257 + idx as u16, (len - usize::from(base)) as u32, extra);
        }
    }
    (285, 0, 0)
}

fn encode_dist(dist: usize) -> (u16, u32, u8) {
    for (idx, &base) in DIST_BASE.iter().enumerate() {
        let extra = DIST_EXTRA.get(idx).copied().unwrap_or(0);
        let max_v = usize::from(base) + ((1usize << extra) - 1);
        if dist >= usize::from(base) && dist <= max_v {
            return (idx as u16, (dist - usize::from(base)) as u32, extra);
        }
    }
    (0, 0, 0)
}

/// Hash-chained fixed-Huffman LZ77 compressor using a bounded 32 KiB hash table inside `arena`.
fn deflate_compress_fixed_lz77(
    input: &[u8],
    out_buf: &mut [u8],
    arena: &mut Arena<'_>,
) -> Result<usize, DiamError> {
    if input.is_empty() {
        let mut bw = LsbBitWriter::new(out_buf);
        bw.write_bits(1, 1)?;
        bw.write_bits(1, 2)?;
        let (code, bits) = fixed_lit_code(256);
        bw.write_bits(code, bits)?;
        return bw.finish();
    }

    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let table_bytes = HASH_SIZE * 4;

    let compressed = arena.with_alloc(table_bytes, |head_bytes, _sub| {
        head_bytes.fill(0xff);
        let mut bw = LsbBitWriter::new(out_buf);
        bw.write_bits(1, 1)?;
        bw.write_bits(1, 2)?;

        let mut i = 0usize;
        while i < input.len() {
            let mut best_len = 0usize;
            let mut best_dist = 0usize;

            if i + 3 <= input.len() {
                let b0 = usize::from(*input.get(i).unwrap_or(&0));
                let b1 = usize::from(*input.get(i + 1).unwrap_or(&0));
                let b2 = usize::from(*input.get(i + 2).unwrap_or(&0));
                let h = ((b0 << 8) ^ (b1 << 4) ^ b2) & (HASH_SIZE - 1);
                let slot_off = h * 4;
                let prev_pos = head_bytes
                    .get(slot_off..slot_off + 4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map(u32::from_le_bytes)
                    .unwrap_or(u32::MAX);

                if let Some(dst) = head_bytes.get_mut(slot_off..slot_off + 4) {
                    dst.copy_from_slice(&(i as u32).to_le_bytes());
                }

                if prev_pos != u32::MAX {
                    let prev = prev_pos as usize;
                    let dist = i.saturating_sub(prev);
                    if (1..=32_768).contains(&dist) {
                        let max_match = (input.len() - i).min(258);
                        let mut m = 0usize;
                        while m < max_match && input.get(prev + m) == input.get(i + m) {
                            m += 1;
                        }
                        if m >= 3 {
                            best_len = m;
                            best_dist = dist;
                        }
                    }
                }
            }

            if best_len >= 3 {
                let (lsym, lextra, lbits) = encode_length(best_len);
                let (lcode, lcode_bits) = fixed_lit_code(lsym);
                bw.write_bits(lcode, lcode_bits)?;
                bw.write_bits(lextra, lbits)?;

                let (dsym, dextra, dbits) = encode_dist(best_dist);
                let dcode = reverse_bits(u32::from(dsym), 5);
                bw.write_bits(dcode, 5)?;
                bw.write_bits(dextra, dbits)?;
                i += best_len;
            } else {
                let b = u16::from(*input.get(i).unwrap_or(&0));
                let (code, bits) = fixed_lit_code(b);
                bw.write_bits(code, bits)?;
                i += 1;
            }
        }

        let (eob, eob_bits) = fixed_lit_code(256);
        bw.write_bits(eob, eob_bits)?;
        bw.finish()
    });

    if let Ok(len) = compressed
        && len <= input.len() + 5
    {
        return Ok(len);
    }

    // Stored-block fallback when input is incompressible.
    let mut bw = LsbBitWriter::new(out_buf);
    let mut offset = 0usize;
    while offset < input.len() {
        let chunk = (input.len() - offset).min(65_535);
        let is_last = offset + chunk == input.len();
        bw.write_bits(if is_last { 1 } else { 0 }, 1)?;
        bw.write_bits(0, 2)?;
        bw.flush_byte()?;
        let l16 = chunk as u16;
        bw.write_aligned_bytes(&l16.to_le_bytes())?;
        bw.write_aligned_bytes(&(!l16).to_le_bytes())?;
        let slice = input
            .get(offset..offset + chunk)
            .ok_or(DiamError::CorruptBitstream)?;
        bw.write_aligned_bytes(slice)?;
        offset += chunk;
    }
    bw.finish()
}

/// Streaming RFC 1950 zlib writer that compresses arbitrary-length scanline stripes into `out_buf`
/// using only a bounded scratch hash table in `arena`.
pub struct StreamingZlibWriter {
    bit_buf: u64,
    bit_count: u8,
    s1: u32,
    s2: u32,
    pos: usize,
}

impl StreamingZlibWriter {
    /// Writes the 2-byte zlib header (`0x78 0x9C`) at the start of `out_buf[start_pos..]`.
    pub fn start(out_buf: &mut [u8], start_pos: usize) -> Result<Self, DiamError> {
        let mut s = Self {
            bit_buf: 0,
            bit_count: 0,
            s1: 1,
            s2: 0,
            pos: start_pos,
        };
        s.push_raw_byte(out_buf, 0x78)?;
        s.push_raw_byte(out_buf, 0x9C)?;
        Ok(s)
    }

    fn push_raw_byte(&mut self, out_buf: &mut [u8], b: u8) -> Result<(), DiamError> {
        let slot = out_buf
            .get_mut(self.pos)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        *slot = b;
        self.pos += 1;
        Ok(())
    }

    fn write_bits(&mut self, out_buf: &mut [u8], val: u32, n: u8) -> Result<(), DiamError> {
        if n == 0 {
            return Ok(());
        }
        let mask = if n == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << n) - 1
        };
        self.bit_buf |= (u64::from(val) & mask) << self.bit_count;
        self.bit_count += n;
        while self.bit_count >= 8 {
            let b = (self.bit_buf & 0xff) as u8;
            self.push_raw_byte(out_buf, b)?;
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
        Ok(())
    }

    /// Emits one DEFLATE block (fixed Huffman LZ77) for `stripe`, updating Adler-32.
    pub fn write_block(
        &mut self,
        out_buf: &mut [u8],
        stripe: &[u8],
        is_final: bool,
        arena: &mut Arena<'_>,
    ) -> Result<(), DiamError> {
        for &b in stripe {
            self.s1 = (self.s1 + u32::from(b)) % 65_521;
            self.s2 = (self.s2 + self.s1) % 65_521;
        }

        self.write_bits(out_buf, if is_final { 1 } else { 0 }, 1)?;
        self.write_bits(out_buf, 1, 2)?;

        const HASH_SIZE: usize = 1 << 12;
        arena.with_alloc(HASH_SIZE * 4, |head_bytes, _| {
            head_bytes.fill(0xff);
            let mut i = 0usize;
            while i < stripe.len() {
                let mut best_len = 0usize;
                let mut best_dist = 0usize;
                if i + 3 <= stripe.len() {
                    let b0 = usize::from(*stripe.get(i).unwrap_or(&0));
                    let b1 = usize::from(*stripe.get(i + 1).unwrap_or(&0));
                    let b2 = usize::from(*stripe.get(i + 2).unwrap_or(&0));
                    let h = ((b0 << 8) ^ (b1 << 4) ^ b2) & (HASH_SIZE - 1);
                    let slot_off = h * 4;
                    let prev_pos = head_bytes
                        .get(slot_off..slot_off + 4)
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map(u32::from_le_bytes)
                        .unwrap_or(u32::MAX);
                    if let Some(dst) = head_bytes.get_mut(slot_off..slot_off + 4) {
                        dst.copy_from_slice(&(i as u32).to_le_bytes());
                    }
                    if prev_pos != u32::MAX {
                        let prev = prev_pos as usize;
                        let dist = i.saturating_sub(prev);
                        if (1..=32_768).contains(&dist) {
                            let max_match = (stripe.len() - i).min(258);
                            let mut m = 0usize;
                            while m < max_match && stripe.get(prev + m) == stripe.get(i + m) {
                                m += 1;
                            }
                            if m >= 3 {
                                best_len = m;
                                best_dist = dist;
                            }
                        }
                    }
                }

                if best_len >= 3 {
                    let (lsym, lextra, lbits) = encode_length(best_len);
                    let (lcode, lcode_bits) = fixed_lit_code(lsym);
                    self.write_bits(out_buf, lcode, lcode_bits)?;
                    self.write_bits(out_buf, lextra, lbits)?;
                    let (dsym, dextra, dbits) = encode_dist(best_dist);
                    let dcode = reverse_bits(u32::from(dsym), 5);
                    self.write_bits(out_buf, dcode, 5)?;
                    self.write_bits(out_buf, dextra, dbits)?;
                    i += best_len;
                } else {
                    let b = u16::from(*stripe.get(i).unwrap_or(&0));
                    let (code, bits) = fixed_lit_code(b);
                    self.write_bits(out_buf, code, bits)?;
                    i += 1;
                }
            }
            let (eob, eob_bits) = fixed_lit_code(256);
            self.write_bits(out_buf, eob, eob_bits)
        })
    }

    /// Flushes partial bits, appends the 4-byte Adler-32 trailer, and returns the end offset.
    pub fn finish(mut self, out_buf: &mut [u8]) -> Result<usize, DiamError> {
        if self.bit_count > 0 {
            let b = (self.bit_buf & 0xff) as u8;
            self.push_raw_byte(out_buf, b)?;
            self.bit_buf = 0;
            self.bit_count = 0;
        }
        let adler = (self.s2 << 16) | self.s1;
        for b in adler.to_be_bytes() {
            self.push_raw_byte(out_buf, b)?;
        }
        Ok(self.pos)
    }
}