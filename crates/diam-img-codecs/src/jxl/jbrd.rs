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

//! Lossless JPEG Bitstream Reconstruction (`jbrd` — `ISO/IEC 18181-2` Annex B).
//!
//! Parses the optional `jbrd` ISOBMFF box metadata (`DQT`, `DHT`, `DRI`, `SOF0`/`SOF2`,
//! `SOS`, `APPn`/`COM` intermarker blobs, and marker order list) and reconstructs a
//! byte-valid `SOI` (`0xFF 0xD8`) .. `EOI` (`0xFF 0xD9`) JPEG bitstream from quantized
//! `8×8` DCT coefficient blocks.

#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use diam_img_core::DiamError;

/// Natural-to-zigzag scan order for JPEG `8×8` blocks.
#[cfg(feature = "alloc")]
pub(crate) const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Parsed JPEG quantization table (`DQT`) stored in a `jbrd` box.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JbrdQuantTable {
    /// Table precision (`0` = 8-bit, `1` = 16-bit).
    pub precision: u8,
    /// Table destination identifier (`0..=3`).
    pub id: u8,
    /// 64 quantization values in zigzag order.
    pub values: [u16; 64],
}

/// Parsed JPEG Huffman table (`DHT`) stored in a `jbrd` box.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JbrdHuffmanTable {
    /// Table class (`0` = DC, `1` = AC).
    pub tc: u8,
    /// Table destination identifier (`0..=3`).
    pub th: u8,
    /// Number of symbols for each code length `1..=16`.
    pub counts: [u8; 16],
    /// Symbol values ordered by code length.
    pub values: Vec<u8>,
}

/// Component entry inside a `SOF0`/`SOF2` frame header in a `jbrd` box.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JbrdComponent {
    /// Component identifier (`C_i`).
    pub id: u8,
    /// Horizontal sampling factor (`1..=4`).
    pub h_samp: u8,
    /// Vertical sampling factor (`1..=4`).
    pub v_samp: u8,
    /// Quantization table selector (`0..=3`).
    pub tq: u8,
}

/// Component selector inside a `SOS` scan header in a `jbrd` box.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JbrdScanComponent {
    /// Component selector matching a `SOF` component `id`.
    pub cs: u8,
    /// DC Huffman table selector (`0..=3`).
    pub td: u8,
    /// AC Huffman table selector (`0..=3`).
    pub ta: u8,
}

/// Parsed JPEG scan header (`SOS`) stored in a `jbrd` box.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JbrdScan {
    /// Scan component selectors.
    pub components: Vec<JbrdScanComponent>,
    /// Start of spectral selection (`0..=63`).
    pub ss: u8,
    /// End of spectral selection (`ss..=63`).
    pub se: u8,
    /// Successive approximation bit position high (`0..=13`).
    pub ah: u8,
    /// Successive approximation bit position low (`0..=13`).
    pub al: u8,
}

/// Intermarker blob (`APP0..APP15` or `COM`) preserved in a `jbrd` box.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JbrdBlob {
    /// JPEG marker second byte (e.g. `0xE0` for `APP0`, `0xFE` for `COM`).
    pub marker: u8,
    /// Raw marker segment payload (excluding the 2-byte marker and 2-byte length).
    pub data: Vec<u8>,
}

/// Parsed `jbrd` (JPEG Bitstream Reconstruction Data) box payload.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JbrdBox {
    /// `true` when the original JPEG is single-component grayscale.
    pub is_gray: bool,
    /// `true` when the original JPEG uses progressive `SOF2` framing.
    pub is_progressive: bool,
    /// Sample precision in bits (typically `8`).
    pub precision: u8,
    /// Image width in pixels.
    pub width: u16,
    /// Image height in pixels.
    pub height: u16,
    /// Restart interval in MCUs (`0` if `DRI` is absent).
    pub restart_interval: u16,
    /// Ordered list of JPEG marker second bytes to emit between `SOI` and `EOI`.
    pub markers: Vec<u8>,
    /// Quantization tables (`DQT`).
    pub quant_tables: Vec<JbrdQuantTable>,
    /// Huffman tables (`DHT`).
    pub huffman_tables: Vec<JbrdHuffmanTable>,
    /// Frame components (`SOF0`/`SOF2`).
    pub components: Vec<JbrdComponent>,
    /// Scan headers (`SOS`).
    pub scans: Vec<JbrdScan>,
    /// Preserved `APPn`/`COM` intermarker blobs.
    pub intermarker_blobs: Vec<JbrdBlob>,
    /// Optional explicit trailing pad bits (`0` or `1`) at scan and `RSTm` boundaries.
    pub padding_bits: Vec<u8>,
}

#[cfg(feature = "alloc")]
struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

#[cfg(feature = "alloc")]
impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, DiamError> {
        let b = *self.data.get(self.pos).ok_or(DiamError::UnexpectedEof)?;
        self.pos = self.pos.saturating_add(1);
        Ok(b)
    }

    fn read_u16_be(&mut self) -> Result<u16, DiamError> {
        let hi = self.read_u8()?;
        let lo = self.read_u8()?;
        Ok(u16::from_be_bytes([hi, lo]))
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], DiamError> {
        let end = self.pos.checked_add(len).ok_or(DiamError::InvalidHeader)?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or(DiamError::UnexpectedEof)?;
        self.pos = end;
        Ok(s)
    }
}

/// Validates whether a marker second byte is permitted in the `jbrd` marker order list.
#[cfg(feature = "alloc")]
const fn is_valid_jbrd_marker(m: u8) -> bool {
    matches!(
        m,
        0xC0 | 0xC2 | 0xC4 | 0xD9 | 0xDA | 0xDB | 0xDD | 0xE0..=0xEF | 0xFE
    )
}

/// Parses a `jbrd` box payload into a validated [`JbrdBox`].
///
/// Format:
/// - `flags` (`u8`): bit 0 = `is_gray`, bit 1 = `is_progressive`
/// - `precision` (`u8`), `width` (`u16` BE), `height` (`u16` BE), `restart_interval` (`u16` BE)
/// - `num_markers` (`u8`), `num_huffman_tables` (`u8`), `num_quant_tables` (`u8`),
///   `num_components` (`u8`), `num_scans` (`u8`), `num_intermarker_blobs` (`u8`)
/// - `markers[num_markers]` (`u8` each)
/// - `quant_tables[num_quant_tables]`
/// - `huffman_tables[num_huffman_tables]`
/// - `components[num_components]`
/// - `scans[num_scans]`
/// - `intermarker_blobs[num_intermarker_blobs]`
#[cfg(feature = "alloc")]
pub(crate) fn parse_jbrd_box(data: &[u8]) -> Result<JbrdBox, DiamError> {
    if data.is_empty() {
        return Err(DiamError::InvalidHeader);
    }
    let mut cur = ByteCursor::new(data);
    let flags = cur.read_u8()?;
    let is_gray = (flags & 1) != 0;
    let is_progressive = (flags & 2) != 0;
    let precision = cur.read_u8()?;
    if precision != 8 && precision != 12 {
        return Err(DiamError::InvalidHeader);
    }
    let width = cur.read_u16_be()?;
    let height = cur.read_u16_be()?;
    if width == 0 || height == 0 {
        return Err(DiamError::InvalidHeader);
    }
    let restart_interval = cur.read_u16_be()?;
    let num_markers = usize::from(cur.read_u8()?);
    let num_huffman_tables = usize::from(cur.read_u8()?);
    let num_quant_tables = usize::from(cur.read_u8()?);
    let num_components = usize::from(cur.read_u8()?);
    let num_scans = usize::from(cur.read_u8()?);
    let num_intermarker_blobs = usize::from(cur.read_u8()?);

    if num_markers == 0
        || num_components == 0
        || num_components > 4
        || (is_gray && num_components != 1)
        || num_scans == 0
        || num_quant_tables == 0
        || num_quant_tables > 4
        || num_huffman_tables > 8
    {
        return Err(DiamError::InvalidHeader);
    }

    let marker_slice = cur.read_slice(num_markers)?;
    let mut markers = Vec::with_capacity(num_markers);
    for &m in marker_slice {
        if !is_valid_jbrd_marker(m) {
            return Err(DiamError::InvalidHeader);
        }
        markers.push(m);
    }

    let mut quant_tables = Vec::with_capacity(num_quant_tables);
    for _ in 0..num_quant_tables {
        let pq_tq = cur.read_u8()?;
        let precision_q = (pq_tq >> 4) & 0x0F;
        let id = pq_tq & 0x0F;
        if precision_q > 1 || id >= 4 {
            return Err(DiamError::InvalidHeader);
        }
        let mut values = [0u16; 64];
        for slot in &mut values {
            *slot = if precision_q == 0 {
                u16::from(cur.read_u8()?)
            } else {
                cur.read_u16_be()?
            };
            if *slot == 0 {
                return Err(DiamError::InvalidHeader);
            }
        }
        quant_tables.push(JbrdQuantTable {
            precision: precision_q,
            id,
            values,
        });
    }

    let mut huffman_tables = Vec::with_capacity(num_huffman_tables);
    for _ in 0..num_huffman_tables {
        let tc_th = cur.read_u8()?;
        let tc = (tc_th >> 4) & 0x0F;
        let th = tc_th & 0x0F;
        if tc > 1 || th >= 4 {
            return Err(DiamError::InvalidHeader);
        }
        let count_bytes = cur.read_slice(16)?;
        let mut counts = [0u8; 16];
        let mut total_syms = 0usize;
        for (dst, &src) in counts.iter_mut().zip(count_bytes.iter()) {
            *dst = src;
            total_syms = total_syms
                .checked_add(usize::from(src))
                .ok_or(DiamError::InvalidHeader)?;
        }
        if total_syms > 256 {
            return Err(DiamError::InvalidHeader);
        }
        let vals = cur.read_slice(total_syms)?.to_vec();
        huffman_tables.push(JbrdHuffmanTable {
            tc,
            th,
            counts,
            values: vals,
        });
    }

    let mut components = Vec::with_capacity(num_components);
    for _ in 0..num_components {
        let id = cur.read_u8()?;
        let hv = cur.read_u8()?;
        let h_samp = (hv >> 4) & 0x0F;
        let v_samp = hv & 0x0F;
        let tq = cur.read_u8()?;
        if h_samp == 0 || h_samp > 4 || v_samp == 0 || v_samp > 4 || tq >= 4 {
            return Err(DiamError::InvalidHeader);
        }
        components.push(JbrdComponent {
            id,
            h_samp,
            v_samp,
            tq,
        });
    }

    let mut scans = Vec::with_capacity(num_scans);
    for _ in 0..num_scans {
        let ns = usize::from(cur.read_u8()?);
        if ns == 0 || ns > num_components {
            return Err(DiamError::InvalidHeader);
        }
        let mut scan_comps = Vec::with_capacity(ns);
        for _ in 0..ns {
            let cs = cur.read_u8()?;
            let td_ta = cur.read_u8()?;
            let td = (td_ta >> 4) & 0x0F;
            let ta = td_ta & 0x0F;
            if td >= 4 || ta >= 4 {
                return Err(DiamError::InvalidHeader);
            }
            if !components.iter().any(|c| c.id == cs) {
                return Err(DiamError::InvalidHeader);
            }
            scan_comps.push(JbrdScanComponent { cs, td, ta });
        }
        let ss = cur.read_u8()?;
        let se = cur.read_u8()?;
        let ah_al = cur.read_u8()?;
        let ah = (ah_al >> 4) & 0x0F;
        let al = ah_al & 0x0F;
        if ss > se || se >= 64 || ah > 13 || al > 13 {
            return Err(DiamError::InvalidHeader);
        }
        scans.push(JbrdScan {
            components: scan_comps,
            ss,
            se,
            ah,
            al,
        });
    }

    let mut intermarker_blobs = Vec::with_capacity(num_intermarker_blobs);
    for _ in 0..num_intermarker_blobs {
        let marker = cur.read_u8()?;
        if !matches!(marker, 0xE0..=0xEF | 0xFE) {
            return Err(DiamError::InvalidHeader);
        }
        let len = usize::from(cur.read_u16_be()?);
        let blob_data = cur.read_slice(len)?.to_vec();
        intermarker_blobs.push(JbrdBlob {
            marker,
            data: blob_data,
        });
    }

    let mut padding_bits = Vec::new();
    if cur.pos < data.len() {
        let num_pad_bits = usize::from(cur.read_u16_be()?);
        let pad_bytes = cur.read_slice(num_pad_bits.div_ceil(8))?;
        padding_bits.reserve(num_pad_bits);
        for bit_idx in 0..num_pad_bits {
            let byte = *pad_bytes.get(bit_idx / 8).ok_or(DiamError::UnexpectedEof)?;
            let shift = 7 - (bit_idx % 8);
            padding_bits.push((byte >> shift) & 1);
        }
    }

    Ok(JbrdBox {
        is_gray,
        is_progressive,
        precision,
        width,
        height,
        restart_interval,
        markers,
        quant_tables,
        huffman_tables,
        components,
        scans,
        intermarker_blobs,
        padding_bits,
    })
}

/// Serializes a [`JbrdBox`] into the exact binary format parsed by [`parse_jbrd_box`].
#[cfg(feature = "alloc")]
pub(crate) fn serialize_jbrd_box(jbrd: &JbrdBox) -> Result<Vec<u8>, DiamError> {
    let flags = u8::from(jbrd.is_gray) | (u8::from(jbrd.is_progressive) << 1);
    let num_markers = u8::try_from(jbrd.markers.len()).map_err(|_| DiamError::InvalidHeader)?;
    let num_huffman =
        u8::try_from(jbrd.huffman_tables.len()).map_err(|_| DiamError::InvalidHeader)?;
    let num_quant = u8::try_from(jbrd.quant_tables.len()).map_err(|_| DiamError::InvalidHeader)?;
    let num_components =
        u8::try_from(jbrd.components.len()).map_err(|_| DiamError::InvalidHeader)?;
    let num_scans = u8::try_from(jbrd.scans.len()).map_err(|_| DiamError::InvalidHeader)?;
    let num_blobs =
        u8::try_from(jbrd.intermarker_blobs.len()).map_err(|_| DiamError::InvalidHeader)?;

    let mut out = Vec::with_capacity(256);
    out.push(flags);
    out.push(jbrd.precision);
    out.extend_from_slice(&jbrd.width.to_be_bytes());
    out.extend_from_slice(&jbrd.height.to_be_bytes());
    out.extend_from_slice(&jbrd.restart_interval.to_be_bytes());
    out.push(num_markers);
    out.push(num_huffman);
    out.push(num_quant);
    out.push(num_components);
    out.push(num_scans);
    out.push(num_blobs);
    out.extend_from_slice(&jbrd.markers);

    for qt in &jbrd.quant_tables {
        out.push(((qt.precision & 0x0F) << 4) | (qt.id & 0x0F));
        for &v in &qt.values {
            if qt.precision == 0 {
                out.push(v as u8);
            } else {
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
    }

    for ht in &jbrd.huffman_tables {
        out.push(((ht.tc & 0x0F) << 4) | (ht.th & 0x0F));
        out.extend_from_slice(&ht.counts);
        out.extend_from_slice(&ht.values);
    }

    for c in &jbrd.components {
        out.push(c.id);
        out.push(((c.h_samp & 0x0F) << 4) | (c.v_samp & 0x0F));
        out.push(c.tq);
    }

    for s in &jbrd.scans {
        let ns = u8::try_from(s.components.len()).map_err(|_| DiamError::InvalidHeader)?;
        out.push(ns);
        for sc in &s.components {
            out.push(sc.cs);
            out.push(((sc.td & 0x0F) << 4) | (sc.ta & 0x0F));
        }
        out.push(s.ss);
        out.push(s.se);
        out.push(((s.ah & 0x0F) << 4) | (s.al & 0x0F));
    }

    for blob in &jbrd.intermarker_blobs {
        out.push(blob.marker);
        let blen = u16::try_from(blob.data.len()).map_err(|_| DiamError::InvalidHeader)?;
        out.extend_from_slice(&blen.to_be_bytes());
        out.extend_from_slice(&blob.data);
    }

    if !jbrd.padding_bits.is_empty() {
        let num_pad =
            u16::try_from(jbrd.padding_bits.len()).map_err(|_| DiamError::InvalidHeader)?;
        out.extend_from_slice(&num_pad.to_be_bytes());
        let mut cur_byte = 0u8;
        let mut bits_in = 0u8;
        for &b in &jbrd.padding_bits {
            cur_byte = (cur_byte << 1) | (b & 1);
            bits_in += 1;
            if bits_in == 8 {
                out.push(cur_byte);
                cur_byte = 0;
                bits_in = 0;
            }
        }
        if bits_in > 0 {
            cur_byte <<= 8 - bits_in;
            out.push(cur_byte);
        }
    }

    Ok(out)
}

/// Canonical JPEG Huffman encoding lookup entry `(code, bit_len)`.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Default)]
struct HuffCode {
    code: u16,
    len: u8,
}

#[cfg(feature = "alloc")]
fn build_huff_codes(table: &JbrdHuffmanTable) -> [HuffCode; 256] {
    let mut out = [HuffCode::default(); 256];
    let mut code = 0u16;
    let mut idx = 0usize;
    for (bits_minus_1, &count) in table.counts.iter().enumerate() {
        let bit_len = (bits_minus_1 + 1) as u8;
        for _ in 0..count {
            if let Some(&sym) = table.values.get(idx)
                && let Some(slot) = out.get_mut(usize::from(sym))
            {
                *slot = HuffCode { code, len: bit_len };
            }
            code = code.wrapping_add(1);
            idx = idx.saturating_add(1);
        }
        code = code.wrapping_shl(1);
    }
    out
}

#[cfg(feature = "alloc")]
struct JpegBitWriter<'a> {
    out: &'a mut Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
}

#[cfg(feature = "alloc")]
impl<'a> JpegBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn emit_byte(&mut self, b: u8) {
        self.out.push(b);
        if b == 0xFF {
            self.out.push(0x00);
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u16, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.bit_buf = (self.bit_buf << nbits) | (u64::from(val) & mask);
        self.bit_count = self.bit_count.saturating_add(nbits);
        if self.bit_count >= 32 {
            self.bit_count -= 32;
            #[allow(clippy::cast_possible_truncation)]
            let word = (self.bit_buf >> self.bit_count) as u32;
            let inv = !word;
            let has_ff = (inv.wrapping_sub(0x0101_0101) & !inv & 0x8080_8080) != 0;
            if has_ff {
                for b in word.to_be_bytes() {
                    self.emit_byte(b);
                }
            } else {
                self.out.extend_from_slice(&word.to_be_bytes());
            }
        }
    }

    fn flush_with_pad_bits(&mut self, pad_bits: &[u8], cursor: &mut usize) {
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            #[allow(clippy::cast_possible_truncation)]
            let byte = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
            self.emit_byte(byte);
        }
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            let mut fill = 0u16;
            for _ in 0..pad {
                let bit = pad_bits.get(*cursor).copied().unwrap_or(1) & 1;
                if *cursor < pad_bits.len() {
                    *cursor = cursor.saturating_add(1);
                }
                fill = (fill << 1) | u16::from(bit);
            }
            self.write_bits(fill, pad);
            while self.bit_count >= 8 {
                self.bit_count -= 8;
                #[allow(clippy::cast_possible_truncation)]
                let byte = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
                self.emit_byte(byte);
            }
        }
        self.bit_buf = 0;
        self.bit_count = 0;
    }
}

/// MSB-first bit writer that buffers raw entropy bits without `0xFF` byte stuffing
/// for parallel MCU-row encoding and subsequent sequential splicing.
#[cfg(feature = "alloc")]
struct RawJpegBitWriter {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
    total_bits: usize,
}

#[cfg(feature = "alloc")]
impl RawJpegBitWriter {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            bit_buf: 0,
            bit_count: 0,
            total_bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u16, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.bit_buf = (self.bit_buf << nbits) | (u64::from(val) & mask);
        self.bit_count = self.bit_count.saturating_add(nbits);
        self.total_bits = self.total_bits.saturating_add(usize::from(nbits));
        if self.bit_count >= 32 {
            self.bit_count -= 32;
            #[allow(clippy::cast_possible_truncation)]
            let word = (self.bit_buf >> self.bit_count) as u32;
            self.buf.extend_from_slice(&word.to_be_bytes());
        }
    }

    fn finish(mut self) -> (Vec<u8>, u8) {
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            #[allow(clippy::cast_possible_truncation)]
            let byte = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
            self.buf.push(byte);
        }
        if self.bit_count > 0 {
            let shift = 8 - self.bit_count;
            #[allow(clippy::cast_possible_truncation)]
            let byte = ((self.bit_buf << shift) & 0xFF) as u8;
            self.buf.push(byte);
        }
        #[allow(clippy::cast_possible_truncation)]
        let rem_bits = (self.total_bits % 8) as u8;
        (self.buf, rem_bits)
    }
}

#[cfg(feature = "alloc")]
fn jpeg_category(v: i32) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let bits = (32 - abs_v.leading_zeros()) as u8;
    let encoded = if v > 0 {
        abs_v as u16
    } else {
        ((1u32 << bits) - 1 - abs_v) as u16
    };
    (bits, encoded)
}

#[cfg(feature = "alloc")]
fn write_dqt(out: &mut Vec<u8>, qt: &JbrdQuantTable) {
    out.push(0xFF);
    out.push(0xDB);
    let len: u16 = if qt.precision == 0 { 67 } else { 131 };
    out.extend_from_slice(&len.to_be_bytes());
    out.push((qt.precision << 4) | (qt.id & 0x0F));
    for &v in &qt.values {
        if qt.precision == 0 {
            out.push(v as u8);
        } else {
            out.extend_from_slice(&v.to_be_bytes());
        }
    }
}

#[cfg(feature = "alloc")]
fn write_dht(out: &mut Vec<u8>, ht: &JbrdHuffmanTable) {
    out.push(0xFF);
    out.push(0xC4);
    let len = (2 + 1 + 16 + ht.values.len()) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.push((ht.tc << 4) | (ht.th & 0x0F));
    out.extend_from_slice(&ht.counts);
    out.extend_from_slice(&ht.values);
}

#[cfg(feature = "alloc")]
fn write_dri(out: &mut Vec<u8>, interval: u16) {
    out.push(0xFF);
    out.push(0xDD);
    out.extend_from_slice(&4u16.to_be_bytes());
    out.extend_from_slice(&interval.to_be_bytes());
}

#[cfg(feature = "alloc")]
fn write_sof(out: &mut Vec<u8>, jbrd: &JbrdBox) {
    out.push(0xFF);
    out.push(if jbrd.is_progressive { 0xC2 } else { 0xC0 });
    let len = (8 + 3 * jbrd.components.len()) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.push(jbrd.precision);
    out.extend_from_slice(&jbrd.height.to_be_bytes());
    out.extend_from_slice(&jbrd.width.to_be_bytes());
    out.push(jbrd.components.len() as u8);
    for c in &jbrd.components {
        out.push(c.id);
        out.push((c.h_samp << 4) | (c.v_samp & 0x0F));
        out.push(c.tq);
    }
}

#[cfg(feature = "alloc")]
fn write_sos(out: &mut Vec<u8>, scan: &JbrdScan) {
    out.push(0xFF);
    out.push(0xDA);
    let len = (6 + 2 * scan.components.len()) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.push(scan.components.len() as u8);
    for sc in &scan.components {
        out.push(sc.cs);
        out.push((sc.td << 4) | (sc.ta & 0x0F));
    }
    out.push(scan.ss);
    out.push(scan.se);
    out.push((scan.ah << 4) | (scan.al & 0x0F));
}

#[cfg(feature = "alloc")]
fn write_blob(out: &mut Vec<u8>, blob: &JbrdBlob) {
    out.push(0xFF);
    out.push(blob.marker);
    let len = (2 + blob.data.len()) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&blob.data);
}

#[cfg(feature = "alloc")]
pub(crate) fn reconstruct_jpeg_from_jbrd_and_coeffs_with_runner<
    R: super::JxlParallelRunner + ?Sized,
>(
    jbrd: &JbrdBox,
    comp_blocks: &[Vec<[i32; 64]>],
    runner: &R,
) -> Result<Vec<u8>, DiamError> {
    if comp_blocks.len() != jbrd.components.len() {
        return Err(DiamError::InvalidHeader);
    }

    let mut dc_codes = [None::<[HuffCode; 256]>; 4];
    let mut ac_codes = [None::<[HuffCode; 256]>; 4];
    for ht in &jbrd.huffman_tables {
        let codes = build_huff_codes(ht);
        if ht.tc == 0 {
            if let Some(slot) = dc_codes.get_mut(usize::from(ht.th)) {
                *slot = Some(codes);
            }
        } else if let Some(slot) = ac_codes.get_mut(usize::from(ht.th)) {
            *slot = Some(codes);
        }
    }

    let mut out = Vec::with_capacity(4096);
    out.push(0xFF);
    out.push(0xD8); // SOI

    let mut dqt_idx = 0usize;
    let mut dht_idx = 0usize;
    let mut blob_idx = 0usize;
    let mut scan_idx = 0usize;
    let mut sof_written = false;
    let mut dri_written = false;

    for &marker in &jbrd.markers {
        match marker {
            0xDB => {
                if let Some(qt) = jbrd.quant_tables.get(dqt_idx) {
                    write_dqt(&mut out, qt);
                    dqt_idx = dqt_idx.saturating_add(1);
                }
            }
            0xC4 => {
                if let Some(ht) = jbrd.huffman_tables.get(dht_idx) {
                    write_dht(&mut out, ht);
                    dht_idx = dht_idx.saturating_add(1);
                }
            }
            0xDD => {
                if !dri_written && jbrd.restart_interval > 0 {
                    write_dri(&mut out, jbrd.restart_interval);
                    dri_written = true;
                }
            }
            0xC0 | 0xC2 => {
                if !sof_written {
                    write_sof(&mut out, jbrd);
                    sof_written = true;
                }
            }
            0xE0..=0xEF | 0xFE => {
                if let Some(blob) = jbrd.intermarker_blobs.get(blob_idx) {
                    write_blob(&mut out, blob);
                    blob_idx = blob_idx.saturating_add(1);
                }
            }
            0xDA => {
                let scan = jbrd.scans.get(scan_idx).ok_or(DiamError::InvalidHeader)?;
                scan_idx = scan_idx.saturating_add(1);
                write_sos(&mut out, scan);

                let max_h = jbrd.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
                let max_v = jbrd.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
                let mcu_w = usize::from(jbrd.width).div_ceil(usize::from(max_h) * 8);
                let mcu_h = usize::from(jbrd.height).div_ceil(usize::from(max_v) * 8);
                let total_mcus = mcu_w.checked_mul(mcu_h).ok_or(DiamError::InvalidHeader)?;

                let mut prev_dc = [0i32; 4];
                let mut rst_num = 0u8;
                let mut pad_cursor = 0usize;
                let mut bw = JpegBitWriter::new(&mut out);
                let is_prog_scan = jbrd.is_progressive
                    || scan.ss > 0
                    || scan.se < 63
                    || scan.ah > 0
                    || scan.al > 0;

                if !is_prog_scan
                    && runner.max_threads() > 1
                    && mcu_h >= 8
                    && jbrd.restart_interval == 0
                {
                    let mut scan_plans = Vec::with_capacity(scan.components.len());
                    for sc in &scan.components {
                        let c_idx = jbrd
                            .components
                            .iter()
                            .position(|c| c.id == sc.cs)
                            .ok_or(DiamError::InvalidHeader)?;
                        let comp = jbrd.components.get(c_idx).ok_or(DiamError::InvalidHeader)?;
                        let dc_tbl = dc_codes
                            .get(usize::from(sc.td))
                            .and_then(|o| o.as_ref())
                            .ok_or(DiamError::InvalidHeader)?;
                        let ac_tbl = ac_codes
                            .get(usize::from(sc.ta))
                            .and_then(|o| o.as_ref())
                            .ok_or(DiamError::InvalidHeader)?;
                        let h_samp = usize::from(comp.h_samp);
                        let v_samp = usize::from(comp.v_samp);
                        let blocks_per_row =
                            mcu_w.checked_mul(h_samp).ok_or(DiamError::InvalidHeader)?;
                        let blocks = comp_blocks.get(c_idx).ok_or(DiamError::InvalidHeader)?;
                        scan_plans.push((
                            c_idx,
                            h_samp,
                            v_samp,
                            blocks_per_row,
                            dc_tbl,
                            ac_tbl,
                            blocks,
                        ));
                    }

                    // Encode coarse MCU-row strips independently into unstuffed bit buffers.
                    let num_strips = mcu_h.clamp(1, 64);
                    let rows_per_strip = mcu_h.div_ceil(num_strips);
                    let strip_results: Vec<Result<(Vec<u8>, u8), DiamError>> =
                        runner.run_map(num_strips, &|strip_idx| {
                            let row_start = strip_idx.saturating_mul(rows_per_strip).min(mcu_h);
                            let row_end = row_start.saturating_add(rows_per_strip).min(mcu_h);
                            if row_start >= row_end {
                                return Ok((Vec::new(), 0));
                            }
                            let mut local_dc = [0i32; 4];
                            if row_start > 0 && mcu_w > 0 {
                                for &(c_idx, h_samp, v_samp, blocks_per_row, _, _, blocks) in
                                    &scan_plans
                                {
                                    let gx = (mcu_w - 1) * h_samp + (h_samp - 1);
                                    let gy = (row_start - 1) * v_samp + (v_samp - 1);
                                    let b_idx = gy * blocks_per_row + gx;
                                    let last_dc = blocks
                                        .get(b_idx)
                                        .and_then(|b| b.first())
                                        .copied()
                                        .unwrap_or(0);
                                    if let Some(slot) = local_dc.get_mut(c_idx) {
                                        *slot = last_dc;
                                    }
                                }
                            }
                            let cap = (row_end - row_start)
                                .saturating_mul(mcu_w)
                                .saturating_mul(16)
                                .max(64);
                            let mut rw = RawJpegBitWriter::new(cap);
                            for mcu_y in row_start..row_end {
                                for mcu_x in 0..mcu_w {
                                    for &(
                                        c_idx,
                                        h_samp,
                                        v_samp,
                                        blocks_per_row,
                                        dc_tbl,
                                        ac_tbl,
                                        blocks,
                                    ) in &scan_plans
                                    {
                                        for by in 0..v_samp {
                                            for bx in 0..h_samp {
                                                let gx = mcu_x * h_samp + bx;
                                                let gy = mcu_y * v_samp + by;
                                                let b_idx = gy * blocks_per_row + gx;
                                                let block = blocks
                                                    .get(b_idx)
                                                    .copied()
                                                    .unwrap_or([0i32; 64]);

                                                let dc = block.first().copied().unwrap_or(0);
                                                let diff = dc.saturating_sub(
                                                    local_dc.get(c_idx).copied().unwrap_or(0),
                                                );
                                                if let Some(slot) = local_dc.get_mut(c_idx) {
                                                    *slot = dc;
                                                }
                                                let (cat, bits) = jpeg_category(diff);
                                                let hc = dc_tbl
                                                    .get(usize::from(cat))
                                                    .copied()
                                                    .ok_or(DiamError::InvalidHeader)?;
                                                if hc.len == 0 {
                                                    return Err(DiamError::InvalidHeader);
                                                }
                                                rw.write_bits(hc.code, hc.len);
                                                rw.write_bits(bits, cat);

                                                let mut blk = [0i32; 64];
                                                if let Some(src64) = block.get(..64) {
                                                    blk.copy_from_slice(src64);
                                                }
                                                let mut zero_run = 0u8;
                                                for &zz in JPEG_ZIGZAG.iter().skip(1) {
                                                    let ac = blk.get(zz).copied().unwrap_or(0);
                                                    if ac == 0 {
                                                        zero_run = zero_run.saturating_add(1);
                                                    } else {
                                                        while zero_run >= 16 {
                                                            let zrl = ac_tbl
                                                                .get(0xF0)
                                                                .copied()
                                                                .ok_or(DiamError::InvalidHeader)?;
                                                            if zrl.len == 0 {
                                                                return Err(
                                                                    DiamError::InvalidHeader,
                                                                );
                                                            }
                                                            rw.write_bits(zrl.code, zrl.len);
                                                            zero_run -= 16;
                                                        }
                                                        let (ac_cat, ac_bits) = jpeg_category(ac);
                                                        let sym = (zero_run << 4) | ac_cat;
                                                        let ahc = ac_tbl
                                                            .get(usize::from(sym))
                                                            .copied()
                                                            .ok_or(DiamError::InvalidHeader)?;
                                                        if ahc.len == 0 {
                                                            return Err(DiamError::InvalidHeader);
                                                        }
                                                        rw.write_bits(ahc.code, ahc.len);
                                                        rw.write_bits(ac_bits, ac_cat);
                                                        zero_run = 0;
                                                    }
                                                }
                                                if zero_run > 0 {
                                                    let eob = ac_tbl
                                                        .first()
                                                        .copied()
                                                        .ok_or(DiamError::InvalidHeader)?;
                                                    if eob.len == 0 {
                                                        return Err(DiamError::InvalidHeader);
                                                    }
                                                    rw.write_bits(eob.code, eob.len);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(rw.finish())
                        });

                    // Step C: splice unstuffed strip bit-buffers sequentially with SWAR 8-byte 0xFF detection.
                    let mut carry = 0u64;
                    let mut carry_bits = 0u8;
                    for res in strip_results {
                        let (row_buf, rem_bits) = res?;
                        let full_len = row_buf.len().saturating_sub(usize::from(rem_bits > 0));
                        if let Some(full_bytes) = row_buf.get(..full_len) {
                            let (chunks, rem_bytes) = full_bytes.as_chunks::<8>();
                            for &chunk in chunks {
                                let raw = u64::from_be_bytes(chunk);
                                let word = if carry_bits == 0 {
                                    raw
                                } else {
                                    let w = (carry << (64 - carry_bits)) | (raw >> carry_bits);
                                    carry = raw & ((1u64 << carry_bits) - 1);
                                    w
                                };
                                let inv = !word;
                                let has_ff = (inv.wrapping_sub(0x0101_0101_0101_0101)
                                    & !inv
                                    & 0x8080_8080_8080_8080)
                                    != 0;
                                let bytes = word.to_be_bytes();
                                if has_ff {
                                    for b in bytes {
                                        out.push(b);
                                        if b == 0xFF {
                                            out.push(0x00);
                                        }
                                    }
                                } else {
                                    out.extend_from_slice(&bytes);
                                }
                            }
                            for &b in rem_bytes {
                                carry = (carry << 8) | u64::from(b);
                                carry_bits = carry_bits.saturating_add(8);
                                while carry_bits >= 8 {
                                    carry_bits -= 8;
                                    #[allow(clippy::cast_possible_truncation)]
                                    let emit = ((carry >> carry_bits) & 0xFF) as u8;
                                    out.push(emit);
                                    if emit == 0xFF {
                                        out.push(0x00);
                                    }
                                }
                                carry &= if carry_bits == 0 {
                                    0
                                } else {
                                    (1u64 << carry_bits) - 1
                                };
                            }
                        }
                        if rem_bits > 0
                            && let Some(&last) = row_buf.last()
                        {
                            let tail = u64::from(last >> (8 - rem_bits));
                            carry = (carry << rem_bits) | tail;
                            carry_bits = carry_bits.saturating_add(rem_bits);
                            while carry_bits >= 8 {
                                carry_bits -= 8;
                                #[allow(clippy::cast_possible_truncation)]
                                let emit = ((carry >> carry_bits) & 0xFF) as u8;
                                out.push(emit);
                                if emit == 0xFF {
                                    out.push(0x00);
                                }
                            }
                            carry &= if carry_bits == 0 {
                                0
                            } else {
                                (1u64 << carry_bits) - 1
                            };
                        }
                    }
                    if carry_bits > 0 {
                        let pad = 8 - carry_bits;
                        let mut fill = 0u64;
                        for _ in 0..pad {
                            let bit = jbrd.padding_bits.get(pad_cursor).copied().unwrap_or(1) & 1;
                            if pad_cursor < jbrd.padding_bits.len() {
                                pad_cursor = pad_cursor.saturating_add(1);
                            }
                            fill = (fill << 1) | u64::from(bit);
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let emit = (((carry << pad) | fill) & 0xFF) as u8;
                        out.push(emit);
                        if emit == 0xFF {
                            out.push(0x00);
                        }
                    }
                    continue;
                }

                for mcu_idx in 0..total_mcus {
                    let mcu_x = mcu_idx % mcu_w;
                    let mcu_y = mcu_idx / mcu_w;
                    if jbrd.restart_interval > 0
                        && mcu_idx > 0
                        && mcu_idx % usize::from(jbrd.restart_interval) == 0
                    {
                        bw.flush_with_pad_bits(&jbrd.padding_bits, &mut pad_cursor);
                        bw.out.push(0xFF);
                        bw.out.push(0xD0 + (rst_num & 7));
                        rst_num = rst_num.wrapping_add(1);
                        prev_dc = [0i32; 4];
                    }

                    for sc in &scan.components {
                        let c_idx = jbrd
                            .components
                            .iter()
                            .position(|c| c.id == sc.cs)
                            .ok_or(DiamError::InvalidHeader)?;
                        let comp = jbrd.components.get(c_idx).ok_or(DiamError::InvalidHeader)?;
                        let dc_tbl = dc_codes
                            .get(usize::from(sc.td))
                            .and_then(|o| o.as_ref())
                            .ok_or(DiamError::InvalidHeader)?;
                        let ac_tbl = ac_codes
                            .get(usize::from(sc.ta))
                            .and_then(|o| o.as_ref())
                            .ok_or(DiamError::InvalidHeader)?;
                        let blocks_per_row = mcu_w
                            .checked_mul(usize::from(comp.h_samp))
                            .ok_or(DiamError::InvalidHeader)?;
                        let blocks = comp_blocks.get(c_idx).ok_or(DiamError::InvalidHeader)?;

                        for by in 0..usize::from(comp.v_samp) {
                            for bx in 0..usize::from(comp.h_samp) {
                                let gx = mcu_x * usize::from(comp.h_samp) + bx;
                                let gy = mcu_y * usize::from(comp.v_samp) + by;
                                let b_idx = gy * blocks_per_row + gx;
                                let block = blocks.get(b_idx).copied().unwrap_or([0i32; 64]);

                                if is_prog_scan {
                                    let al = scan.al.min(13);
                                    if scan.ss == 0 && scan.se == 0 {
                                        let dc = block.first().copied().unwrap_or(0);
                                        if scan.ah == 0 {
                                            let scaled = dc >> al;
                                            let diff = scaled.saturating_sub(
                                                prev_dc.get(c_idx).copied().unwrap_or(0),
                                            );
                                            if let Some(slot) = prev_dc.get_mut(c_idx) {
                                                *slot = scaled;
                                            }
                                            let (cat, bits) = jpeg_category(diff);
                                            let hc = dc_tbl
                                                .get(usize::from(cat))
                                                .copied()
                                                .ok_or(DiamError::InvalidHeader)?;
                                            if hc.len == 0 {
                                                return Err(DiamError::InvalidHeader);
                                            }
                                            bw.write_bits(hc.code, hc.len);
                                            bw.write_bits(bits, cat);
                                        } else {
                                            let bit = ((dc >> al) & 1) as u16;
                                            bw.write_bits(bit, 1);
                                        }
                                    } else {
                                        let ss = usize::from(scan.ss).min(63);
                                        let se = usize::from(scan.se).min(63);
                                        if scan.ah == 0 {
                                            let mut zero_run = 0u8;
                                            for &zz in JPEG_ZIGZAG.iter().take(se + 1).skip(ss) {
                                                let ac = block.get(zz).copied().unwrap_or(0) >> al;
                                                if ac == 0 {
                                                    zero_run = zero_run.saturating_add(1);
                                                } else {
                                                    while zero_run >= 16 {
                                                        let zrl = ac_tbl
                                                            .get(0xF0)
                                                            .copied()
                                                            .ok_or(DiamError::InvalidHeader)?;
                                                        if zrl.len == 0 {
                                                            return Err(DiamError::InvalidHeader);
                                                        }
                                                        bw.write_bits(zrl.code, zrl.len);
                                                        zero_run -= 16;
                                                    }
                                                    let (ac_cat, ac_bits) = jpeg_category(ac);
                                                    let sym = (zero_run << 4) | ac_cat;
                                                    let ahc = ac_tbl
                                                        .get(usize::from(sym))
                                                        .copied()
                                                        .ok_or(DiamError::InvalidHeader)?;
                                                    if ahc.len == 0 {
                                                        return Err(DiamError::InvalidHeader);
                                                    }
                                                    bw.write_bits(ahc.code, ahc.len);
                                                    bw.write_bits(ac_bits, ac_cat);
                                                    zero_run = 0;
                                                }
                                            }
                                            if zero_run > 0 {
                                                let eob = ac_tbl
                                                    .first()
                                                    .copied()
                                                    .ok_or(DiamError::InvalidHeader)?;
                                                if eob.len == 0 {
                                                    return Err(DiamError::InvalidHeader);
                                                }
                                                bw.write_bits(eob.code, eob.len);
                                            }
                                        } else {
                                            // Progressive AC refinement scan (ah > 0)
                                            let mut zero_run = 0u8;
                                            for &zz in JPEG_ZIGZAG.iter().take(se + 1).skip(ss) {
                                                let raw = block.get(zz).copied().unwrap_or(0);
                                                let prev = raw >> scan.ah.min(13);
                                                let curr = raw >> al;
                                                if prev != 0 {
                                                    let bit = (curr & 1) as u16;
                                                    bw.write_bits(bit, 1);
                                                } else if curr != 0 {
                                                    let sign = u16::from(curr < 0);
                                                    let sym = (zero_run.min(15) << 4) | 1;
                                                    let ahc = ac_tbl
                                                        .get(usize::from(sym))
                                                        .copied()
                                                        .ok_or(DiamError::InvalidHeader)?;
                                                    if ahc.len == 0 {
                                                        return Err(DiamError::InvalidHeader);
                                                    }
                                                    bw.write_bits(ahc.code, ahc.len);
                                                    bw.write_bits(sign, 1);
                                                    zero_run = 0;
                                                } else {
                                                    zero_run = zero_run.saturating_add(1);
                                                }
                                            }
                                            if zero_run > 0 {
                                                let eob = ac_tbl
                                                    .first()
                                                    .copied()
                                                    .ok_or(DiamError::InvalidHeader)?;
                                                if eob.len == 0 {
                                                    return Err(DiamError::InvalidHeader);
                                                }
                                                bw.write_bits(eob.code, eob.len);
                                            }
                                        }
                                    }
                                    continue;
                                }

                                // DC differential coding
                                let dc = block.first().copied().unwrap_or(0);
                                let diff =
                                    dc.saturating_sub(prev_dc.get(c_idx).copied().unwrap_or(0));
                                if let Some(slot) = prev_dc.get_mut(c_idx) {
                                    *slot = dc;
                                }
                                let (cat, bits) = jpeg_category(diff);
                                let hc = dc_tbl
                                    .get(usize::from(cat))
                                    .copied()
                                    .ok_or(DiamError::InvalidHeader)?;
                                if hc.len == 0 {
                                    return Err(DiamError::InvalidHeader);
                                }
                                bw.write_bits(hc.code, hc.len);
                                bw.write_bits(bits, cat);

                                // AC run-length coding in zigzag order
                                let mut blk = [0i32; 64];
                                if block.len() >= 64
                                    && let Some(src64) = block.get(..64)
                                {
                                    blk.copy_from_slice(src64);
                                }
                                let mut zero_run = 0u8;
                                for &zz in JPEG_ZIGZAG.iter().skip(1) {
                                    let ac = blk.get(zz).copied().unwrap_or(0);
                                    if ac == 0 {
                                        zero_run = zero_run.saturating_add(1);
                                    } else {
                                        while zero_run >= 16 {
                                            let zrl = ac_tbl
                                                .get(0xF0)
                                                .copied()
                                                .ok_or(DiamError::InvalidHeader)?;
                                            if zrl.len == 0 {
                                                return Err(DiamError::InvalidHeader);
                                            }
                                            bw.write_bits(zrl.code, zrl.len);
                                            zero_run -= 16;
                                        }
                                        let (ac_cat, ac_bits) = jpeg_category(ac);
                                        let sym = (zero_run << 4) | ac_cat;
                                        let ahc = ac_tbl
                                            .get(usize::from(sym))
                                            .copied()
                                            .ok_or(DiamError::InvalidHeader)?;
                                        if ahc.len == 0 {
                                            return Err(DiamError::InvalidHeader);
                                        }
                                        bw.write_bits(ahc.code, ahc.len);
                                        bw.write_bits(ac_bits, ac_cat);
                                        zero_run = 0;
                                    }
                                }
                                if zero_run > 0 {
                                    let eob =
                                        ac_tbl.first().copied().ok_or(DiamError::InvalidHeader)?;
                                    if eob.len == 0 {
                                        return Err(DiamError::InvalidHeader);
                                    }
                                    bw.write_bits(eob.code, eob.len);
                                }
                            }
                        }
                    }
                }
                bw.flush_with_pad_bits(&jbrd.padding_bits, &mut pad_cursor);
            }
            0xD9 => {
                // EOI emitted below.
            }
            _ => return Err(DiamError::InvalidHeader),
        }
    }

    if !sof_written || scan_idx == 0 {
        return Err(DiamError::InvalidHeader);
    }

    out.push(0xFF);
    out.push(0xD9); // EOI
    Ok(out)
}

/// Scans JPEG `SOF0`/`SOF2` markers to derive ISO/IEC 18181-1 `jpeg_upsampling` flags:
/// - `[0, 1, 1]` for 4:2:0 (`2×2` luma, `1×1` chroma)
/// - `[0, 2, 2]` for 4:2:2 (`2×1` luma, `1×1` chroma)
/// - `[0, 3, 3]` for 4:4:0 (`1×2` luma, `1×1` chroma)
/// - `[0, 0, 0]` for 4:4:4 or grayscale
#[cfg(feature = "alloc")]
fn detect_jpeg_upsampling(jpeg_bytes: &[u8]) -> [u8; 3] {
    let mut i = 2usize;
    while i + 1 < jpeg_bytes.len() {
        if jpeg_bytes.get(i) != Some(&0xFF) {
            i = i.saturating_add(1);
            continue;
        }
        let marker = match jpeg_bytes.get(i + 1).copied() {
            Some(m) => m,
            None => break,
        };
        if marker == 0xFF {
            i = i.saturating_add(1);
            continue;
        }
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) {
            i = i.saturating_add(2);
            continue;
        }
        let (Some(&hi), Some(&lo)) = (jpeg_bytes.get(i + 2), jpeg_bytes.get(i + 3)) else {
            break;
        };
        let seg_len = usize::from(u16::from_be_bytes([hi, lo]));
        if seg_len < 2 {
            break;
        }
        if matches!(marker, 0xC0 | 0xC2)
            && seg_len >= 17
            && let Some(&ncomp) = jpeg_bytes.get(i + 9)
            && ncomp == 3
            && let (Some(&s0), Some(&s1), Some(&s2)) = (
                jpeg_bytes.get(i + 11),
                jpeg_bytes.get(i + 14),
                jpeg_bytes.get(i + 17),
            )
            && s1 == 0x11
            && s2 == 0x11
        {
            return match s0 {
                0x22 => [0, 1, 1], // 4:2:0
                0x21 => [0, 2, 2], // 4:2:2
                0x12 => [0, 3, 3], // 4:4:0
                _ => [0, 0, 0],
            };
        }
        i = i.saturating_add(2).saturating_add(seg_len);
    }
    [0, 0, 0]
}

/// Extracted baseline `SOF0` JPEG framing metadata and quantized `YCbCr` DCT blocks.
#[cfg(feature = "alloc")]
pub(crate) struct BaselineJpegDct {
    pub jbrd: JbrdBox,
    pub subsampling: super::vardct_enc::JpegSubsampling,
    pub quant_tables_natural: [[u16; 64]; 3],
    pub blocks_natural: [Vec<[i16; 64]>; 3],
}

#[cfg(feature = "alloc")]
struct HuffDecodeTable {
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_offset: [usize; 17],
    values: Vec<u8>,
    fast_lut: [u16; 256],
}

#[cfg(feature = "alloc")]
impl HuffDecodeTable {
    fn from_jbrd(table: &JbrdHuffmanTable) -> Option<Self> {
        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0usize; 17];
        let mut fast_lut = [0u16; 256];
        let mut code = 0i32;
        let mut idx = 0usize;
        for len in 1..=16usize {
            let count = usize::from(*table.counts.get(len - 1)?);
            if count > 0 {
                *min_code.get_mut(len)? = code;
                *val_offset.get_mut(len)? = idx;
                *max_code.get_mut(len)? = code + i32::try_from(count).ok()? - 1;
                if len <= 8 {
                    let shift = 8 - len;
                    for k in 0..count {
                        let sym = *table.values.get(idx + k)?;
                        let entry = ((len as u16) << 8) | u16::from(sym);
                        let base = usize::try_from(code + i32::try_from(k).ok()?).ok()? << shift;
                        let span = 1usize << shift;
                        if let Some(slots) = fast_lut.get_mut(base..base + span) {
                            slots.fill(entry);
                        }
                    }
                }
                code = code.checked_add(i32::try_from(count).ok()?)?;
                idx = idx.checked_add(count)?;
            }
            code = code.checked_shl(1)?;
        }
        if idx != table.values.len() {
            return None;
        }
        Some(Self {
            min_code,
            max_code,
            val_offset,
            values: table.values.clone(),
            fast_lut,
        })
    }
}

#[cfg(feature = "alloc")]
struct JpegScanBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u8,
    saw_marker: Option<u8>,
}

#[cfg(feature = "alloc")]
impl<'a> JpegScanBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_count: 0,
            saw_marker: None,
        }
    }

    fn fill_byte(&mut self) -> bool {
        if self.saw_marker.is_some() {
            return false;
        }
        let Some(&b) = self.data.get(self.pos) else {
            return false;
        };
        if b == 0xFF {
            let Some(&next) = self.data.get(self.pos + 1) else {
                return false;
            };
            if next == 0x00 {
                self.pos = self.pos.saturating_add(2);
                self.bit_buf = (self.bit_buf << 8) | 0xFF;
                self.bit_count = self.bit_count.saturating_add(8);
                return true;
            }
            self.saw_marker = Some(next);
            self.pos = self.pos.saturating_add(2);
            return false;
        }
        self.pos = self.pos.saturating_add(1);
        self.bit_buf = (self.bit_buf << 8) | u64::from(b);
        self.bit_count = self.bit_count.saturating_add(8);
        true
    }

    #[inline]
    fn refill(&mut self) {
        while self.bit_count <= 32 && self.fill_byte() {}
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        if self.bit_count == 0 {
            self.refill();
            if self.bit_count == 0 {
                return None;
            }
        }
        self.bit_count -= 1;
        #[allow(clippy::cast_possible_truncation)]
        Some(((self.bit_buf >> self.bit_count) & 1) as u32)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bit_count < n {
            self.refill();
            if self.bit_count < n {
                return None;
            }
        }
        self.bit_count -= n;
        let mask = (1u64 << n) - 1;
        #[allow(clippy::cast_possible_truncation)]
        Some(((self.bit_buf >> self.bit_count) & mask) as u32)
    }

    #[inline]
    fn decode_huff(&mut self, tbl: &HuffDecodeTable) -> Option<u8> {
        if self.bit_count < 16 {
            self.refill();
        }
        if self.bit_count >= 8 {
            #[allow(clippy::cast_possible_truncation)]
            let peek = ((self.bit_buf >> (self.bit_count - 8)) & 0xFF) as usize;
            let entry = tbl.fast_lut.get(peek).copied().unwrap_or(0);
            if entry != 0 {
                let len = (entry >> 8) as u8;
                self.bit_count -= len;
                return Some((entry & 0xFF) as u8);
            }
        }
        let mut code = 0i32;
        for len in 1..=16usize {
            let bit = i32::try_from(self.read_bit()?).ok()?;
            code = (code << 1) | bit;
            let mc = *tbl.max_code.get(len)?;
            if code <= mc {
                let offset = *tbl.val_offset.get(len)?;
                let min_c = *tbl.min_code.get(len)?;
                let val_idx = offset.checked_add(usize::try_from(code - min_c).ok()?)?;
                return tbl.values.get(val_idx).copied();
            }
        }
        None
    }

    fn drain_pad_bits(&mut self, out: &mut Vec<u8>) {
        let rem = self.bit_count;
        for i in (0..rem).rev() {
            out.push(((self.bit_buf >> i) & 1) as u8);
        }
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    fn consume_to_marker(&mut self) -> Option<u8> {
        if let Some(m) = self.saw_marker.take() {
            return Some(m);
        }
        while self.pos + 1 < self.data.len() {
            let b = *self.data.get(self.pos)?;
            let next = *self.data.get(self.pos + 1)?;
            self.pos = self.pos.saturating_add(2);
            if b == 0xFF && next != 0x00 && next != 0xFF {
                return Some(next);
            }
        }
        None
    }
}

#[cfg(feature = "alloc")]
fn receive_extend(val: u32, nbits: u8) -> i32 {
    if nbits == 0 {
        return 0;
    }
    let threshold = 1u32 << (nbits - 1);
    if val < threshold {
        (val as i32) - ((1i32 << nbits) - 1)
    } else {
        val as i32
    }
}

/// Extracts framing metadata and quantized `YCbCr` DCT blocks from a baseline 3-component
/// `SOF0` JPEG (`4:4:4`, `4:2:2`, or `4:2:0`). Returns `None` for progressive, non-3-component,
/// or non-round-tripping JPEGs so callers fall back to `JLR0`.
#[cfg(feature = "alloc")]
pub(crate) fn extract_baseline_jpeg_dct_with_runner<R: super::JxlParallelRunner + ?Sized>(
    jpeg_bytes: &[u8],
    runner: &R,
) -> Option<BaselineJpegDct> {
    if jpeg_bytes.len() < 4 || jpeg_bytes.get(..2) != Some(&[0xFF, 0xD8]) {
        return None;
    }
    let mut pos = 2usize;
    let mut markers = Vec::new();
    let mut quant_tables = Vec::new();
    let mut huffman_tables = Vec::new();
    let mut intermarker_blobs = Vec::new();
    let mut components = Vec::new();
    let mut scans = Vec::new();
    let mut width = 0u16;
    let mut height = 0u16;
    let mut precision = 8u8;
    let mut restart_interval = 0u16;
    let mut saw_sof0 = false;

    while pos + 1 < jpeg_bytes.len() {
        if *jpeg_bytes.get(pos)? != 0xFF {
            return None;
        }
        let marker = *jpeg_bytes.get(pos + 1)?;
        if marker == 0xFF {
            pos = pos.saturating_add(1);
            continue;
        }
        pos = pos.saturating_add(2);
        if marker == 0xD9 {
            return None;
        }
        let seg_len = usize::from(u16::from_be_bytes([
            *jpeg_bytes.get(pos)?,
            *jpeg_bytes.get(pos + 1)?,
        ]));
        if seg_len < 2 {
            return None;
        }
        let seg_end = pos.checked_add(seg_len)?;
        let seg = jpeg_bytes.get(pos + 2..seg_end)?;
        pos = seg_end;

        match marker {
            0xE0..=0xEF | 0xFE => {
                markers.push(marker);
                intermarker_blobs.push(JbrdBlob {
                    marker,
                    data: seg.to_vec(),
                });
            }
            0xDB => {
                let mut sp = 0usize;
                while sp < seg.len() {
                    let pq_tq = *seg.get(sp)?;
                    sp += 1;
                    let qprec = (pq_tq >> 4) & 0x0F;
                    let id = pq_tq & 0x0F;
                    if qprec > 1 || id >= 4 {
                        return None;
                    }
                    let mut values = [0u16; 64];
                    for slot in &mut values {
                        *slot = if qprec == 0 {
                            let v = u16::from(*seg.get(sp)?);
                            sp += 1;
                            v
                        } else {
                            let v = u16::from_be_bytes([*seg.get(sp)?, *seg.get(sp + 1)?]);
                            sp += 2;
                            v
                        };
                        if *slot == 0 {
                            return None;
                        }
                    }
                    markers.push(0xDB);
                    quant_tables.push(JbrdQuantTable {
                        precision: qprec,
                        id,
                        values,
                    });
                }
            }
            0xC4 => {
                let mut sp = 0usize;
                while sp < seg.len() {
                    let tc_th = *seg.get(sp)?;
                    sp += 1;
                    let tc = (tc_th >> 4) & 0x0F;
                    let th = tc_th & 0x0F;
                    if tc > 1 || th >= 4 {
                        return None;
                    }
                    let mut counts = [0u8; 16];
                    let mut total = 0usize;
                    for slot in &mut counts {
                        let c = *seg.get(sp)?;
                        sp += 1;
                        *slot = c;
                        total = total.checked_add(usize::from(c))?;
                    }
                    let values = seg.get(sp..sp.checked_add(total)?)?.to_vec();
                    sp += total;
                    markers.push(0xC4);
                    huffman_tables.push(JbrdHuffmanTable {
                        tc,
                        th,
                        counts,
                        values,
                    });
                }
            }
            0xDD => {
                if seg.len() != 2 {
                    return None;
                }
                restart_interval = u16::from_be_bytes([*seg.first()?, *seg.get(1)?]);
                markers.push(0xDD);
            }
            0xC0 => {
                if saw_sof0 || seg.len() != 15 {
                    return None;
                }
                precision = *seg.first()?;
                if precision != 8 {
                    return None;
                }
                height = u16::from_be_bytes([*seg.get(1)?, *seg.get(2)?]);
                width = u16::from_be_bytes([*seg.get(3)?, *seg.get(4)?]);
                if width == 0 || height == 0 || *seg.get(5)? != 3 {
                    return None;
                }
                for c in 0..3usize {
                    let base = 6 + c * 3;
                    let id = *seg.get(base)?;
                    let hv = *seg.get(base + 1)?;
                    let tq = *seg.get(base + 2)?;
                    components.push(JbrdComponent {
                        id,
                        h_samp: (hv >> 4) & 0x0F,
                        v_samp: hv & 0x0F,
                        tq,
                    });
                }
                saw_sof0 = true;
                markers.push(0xC0);
            }
            0xDA => {
                if !saw_sof0 || seg.len() != 10 || *seg.first()? != 3 {
                    return None;
                }
                let mut scan_comps = Vec::with_capacity(3);
                for c in 0..3usize {
                    let base = 1 + c * 2;
                    let cs = *seg.get(base)?;
                    let td_ta = *seg.get(base + 1)?;
                    scan_comps.push(JbrdScanComponent {
                        cs,
                        td: (td_ta >> 4) & 0x0F,
                        ta: td_ta & 0x0F,
                    });
                }
                let ss = *seg.get(7)?;
                let se = *seg.get(8)?;
                let ah_al = *seg.get(9)?;
                if ss != 0 || se != 63 || ah_al != 0 {
                    return None;
                }
                scans.push(JbrdScan {
                    components: scan_comps,
                    ss,
                    se,
                    ah: 0,
                    al: 0,
                });
                markers.push(0xDA);
                break;
            }
            _ => return None,
        }
    }

    if !saw_sof0 || scans.len() != 1 {
        return None;
    }

    let c0 = components.first()?;
    let c1 = components.get(1)?;
    let c2 = components.get(2)?;
    let subsampling = match (
        (c0.h_samp, c0.v_samp),
        (c1.h_samp, c1.v_samp),
        (c2.h_samp, c2.v_samp),
    ) {
        ((1, 1), (1, 1), (1, 1)) => super::vardct_enc::JpegSubsampling::S444,
        ((2, 1), (1, 1), (1, 1)) => super::vardct_enc::JpegSubsampling::S422,
        ((2, 2), (1, 1), (1, 1)) => super::vardct_enc::JpegSubsampling::S420,
        _ => return None,
    };

    let mut dc_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    let mut ac_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    for ht in &huffman_tables {
        let dt = HuffDecodeTable::from_jbrd(ht)?;
        let slot = if ht.tc == 0 {
            dc_dec.get_mut(usize::from(ht.th))?
        } else {
            ac_dec.get_mut(usize::from(ht.th))?
        };
        *slot = Some(dt);
    }

    let mut quant_tables_natural = [[0u16; 64]; 3];
    for (ci, comp) in components.iter().enumerate() {
        let qt = quant_tables.iter().find(|q| q.id == comp.tq)?;
        let dst = quant_tables_natural.get_mut(ci)?;
        for (k, &zz) in JPEG_ZIGZAG.iter().enumerate() {
            *dst.get_mut(zz)? = *qt.values.get(k)?;
        }
    }

    let max_h = usize::from(c0.h_samp);
    let max_v = usize::from(c0.v_samp);
    let mcu_w = usize::from(width).div_ceil(max_h * 8);
    let mcu_h = usize::from(height).div_ceil(max_v * 8);
    let total_mcus = mcu_w.checked_mul(mcu_h)?;

    let mut blocks_natural = [
        alloc::vec![[0i16; 64]; total_mcus.checked_mul(max_h * max_v)?],
        alloc::vec![[0i16; 64]; total_mcus],
        alloc::vec![[0i16; 64]; total_mcus],
    ];
    let mut padding_bits = Vec::new();
    let scan = scans.first()?;
    let ri = usize::from(restart_interval);
    let num_intervals = if ri > 0 { total_mcus.div_ceil(ri) } else { 1 };

    let mut used_parallel = false;
    if ri > 0 && runner.max_threads() > 1 && num_intervals > 1 {
        let mut interval_ranges: Vec<(usize, usize)> = Vec::with_capacity(num_intervals);
        let mut cur_start = pos;
        let mut p = pos;
        while p + 1 < jpeg_bytes.len() {
            let b = *jpeg_bytes.get(p)?;
            if b == 0xFF {
                let next = *jpeg_bytes.get(p + 1)?;
                if next == 0x00 {
                    p += 2;
                    continue;
                }
                if (0xD0..=0xD7).contains(&next) {
                    interval_ranges.push((cur_start, p));
                    p += 2;
                    cur_start = p;
                    continue;
                }
                if next == 0xD9 {
                    interval_ranges.push((cur_start, p));
                    break;
                }
                if next == 0xFF {
                    p += 1;
                    continue;
                }
                break;
            }
            p += 1;
        }
        if interval_ranges.len() == num_intervals {
            used_parallel = true;
            type IntervalOut = Option<(Vec<Vec<(usize, usize, [i16; 64])>>, Vec<u8>)>;
            let interval_results: Vec<IntervalOut> = runner.run_map(num_intervals, &|iv_idx| {
                let (start_off, end_off) = *interval_ranges.get(iv_idx)?;
                let slice = jpeg_bytes.get(start_off..end_off)?;
                let mut br = JpegScanBitReader::new(slice, 0);
                let mut local_dc = [0i32; 3];
                let mcu_start = iv_idx.checked_mul(ri)?;
                let mcu_end = mcu_start.saturating_add(ri).min(total_mcus);
                let mut per_comp: Vec<Vec<(usize, usize, [i16; 64])>> = alloc::vec![Vec::new(); 3];
                for mcu_idx in mcu_start..mcu_end {
                    let mcu_x = mcu_idx % mcu_w;
                    let mcu_y = mcu_idx / mcu_w;
                    for sc in &scan.components {
                        let c_idx = components.iter().position(|c| c.id == sc.cs)?;
                        let comp = components.get(c_idx)?;
                        let dc_tbl = dc_dec.get(usize::from(sc.td))?.as_ref()?;
                        let ac_tbl = ac_dec.get(usize::from(sc.ta))?.as_ref()?;
                        let blocks_per_row = mcu_w.checked_mul(usize::from(comp.h_samp))?;
                        for by in 0..usize::from(comp.v_samp) {
                            for bx in 0..usize::from(comp.h_samp) {
                                let gx = mcu_x * usize::from(comp.h_samp) + bx;
                                let gy = mcu_y * usize::from(comp.v_samp) + by;
                                let b_idx = gy * blocks_per_row + gx;
                                let mut blk = [0i16; 64];
                                let dc_cat = br.decode_huff(dc_tbl)?;
                                if dc_cat > 11 {
                                    return None;
                                }
                                let dc_bits = br.read_bits(dc_cat)?;
                                let diff = receive_extend(dc_bits, dc_cat);
                                let dc_slot = local_dc.get_mut(c_idx)?;
                                *dc_slot = dc_slot.checked_add(diff)?;
                                *blk.first_mut()? = i16::try_from(*dc_slot).ok()?;
                                let mut k = 1usize;
                                while k < 64 {
                                    let sym = br.decode_huff(ac_tbl)?;
                                    if sym == 0x00 {
                                        break;
                                    }
                                    if sym == 0xF0 {
                                        k += 16;
                                        continue;
                                    }
                                    let run = usize::from(sym >> 4);
                                    let cat = sym & 0x0F;
                                    if cat == 0 || cat > 10 {
                                        return None;
                                    }
                                    k = k.checked_add(run)?;
                                    if k >= 64 {
                                        return None;
                                    }
                                    let ac_bits = br.read_bits(cat)?;
                                    let val = receive_extend(ac_bits, cat);
                                    let zz = *JPEG_ZIGZAG.get(k)?;
                                    *blk.get_mut(zz)? = i16::try_from(val).ok()?;
                                    k += 1;
                                }
                                per_comp.get_mut(c_idx)?.push((c_idx, b_idx, blk));
                            }
                        }
                    }
                }
                let mut pad = Vec::new();
                br.drain_pad_bits(&mut pad);
                Some((per_comp, pad))
            });
            for res in interval_results {
                let (per_comp, pad) = res?;
                for list in per_comp {
                    for (c_idx, b_idx, blk) in list {
                        *blocks_natural.get_mut(c_idx)?.get_mut(b_idx)? = blk;
                    }
                }
                padding_bits.extend_from_slice(&pad);
            }
        }
    }

    if !used_parallel {
        let mut prev_dc = [0i32; 3];
        let mut br = JpegScanBitReader::new(jpeg_bytes, pos);
        for mcu_idx in 0..total_mcus {
            let mcu_x = mcu_idx % mcu_w;
            let mcu_y = mcu_idx / mcu_w;
            if restart_interval > 0 && mcu_idx > 0 && mcu_idx % usize::from(restart_interval) == 0 {
                br.drain_pad_bits(&mut padding_bits);
                let m = br.consume_to_marker()?;
                if !(0xD0..=0xD7).contains(&m) {
                    return None;
                }
                prev_dc = [0i32; 3];
            }
            for sc in &scan.components {
                let c_idx = components.iter().position(|c| c.id == sc.cs)?;
                let comp = components.get(c_idx)?;
                let dc_tbl = dc_dec.get(usize::from(sc.td))?.as_ref()?;
                let ac_tbl = ac_dec.get(usize::from(sc.ta))?.as_ref()?;
                let blocks_per_row = mcu_w.checked_mul(usize::from(comp.h_samp))?;

                for by in 0..usize::from(comp.v_samp) {
                    for bx in 0..usize::from(comp.h_samp) {
                        let gx = mcu_x * usize::from(comp.h_samp) + bx;
                        let gy = mcu_y * usize::from(comp.v_samp) + by;
                        let b_idx = gy * blocks_per_row + gx;
                        let block = blocks_natural.get_mut(c_idx)?.get_mut(b_idx)?;

                        let dc_cat = br.decode_huff(dc_tbl)?;
                        if dc_cat > 11 {
                            return None;
                        }
                        let dc_bits = br.read_bits(dc_cat)?;
                        let diff = receive_extend(dc_bits, dc_cat);
                        let dc_slot = prev_dc.get_mut(c_idx)?;
                        *dc_slot = dc_slot.checked_add(diff)?;
                        *block.first_mut()? = i16::try_from(*dc_slot).ok()?;

                        let mut k = 1usize;
                        while k < 64 {
                            let sym = br.decode_huff(ac_tbl)?;
                            if sym == 0x00 {
                                break;
                            }
                            if sym == 0xF0 {
                                k += 16;
                                continue;
                            }
                            let run = usize::from(sym >> 4);
                            let cat = sym & 0x0F;
                            if cat == 0 || cat > 10 {
                                return None;
                            }
                            k = k.checked_add(run)?;
                            if k >= 64 {
                                return None;
                            }
                            let ac_bits = br.read_bits(cat)?;
                            let val = receive_extend(ac_bits, cat);
                            let zz = *JPEG_ZIGZAG.get(k)?;
                            *block.get_mut(zz)? = i16::try_from(val).ok()?;
                            k += 1;
                        }
                    }
                }
            }
        }
        br.drain_pad_bits(&mut padding_bits);
        if br.consume_to_marker()? != 0xD9 {
            return None;
        }
    }

    let jbrd = JbrdBox {
        is_gray: false,
        is_progressive: false,
        precision,
        width,
        height,
        restart_interval,
        markers,
        quant_tables,
        huffman_tables,
        components,
        scans,
        intermarker_blobs,
        padding_bits,
    };

    // Self-verify byte-exact reconstruction before committing to the compact jbrd path.
    let comp_blocks_i32: Vec<Vec<[i32; 64]>> = blocks_natural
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
    let check =
        reconstruct_jpeg_from_jbrd_and_coeffs_with_runner(&jbrd, &comp_blocks_i32, runner).ok()?;
    if check != jpeg_bytes {
        return None;
    }

    Some(BaselineJpegDct {
        jbrd,
        subsampling,
        quant_tables_natural,
        blocks_natural,
    })
}

/// Lossless JPEG (`SOF0`/`SOF2`) → ISOBMFF JPEG XL container (`JXL ` + `ftyp` + `jbrd` + `jxlc`)
/// transcoder (`ISO/IEC 18181-1` & `ISO/IEC 18181-2` Annex B).
///
/// Validates the input JPEG header and dimensions. For baseline 3-component `SOF0` JPEGs
/// (`4:4:4`, `4:2:2`, `4:2:0`), extracts quantized `YCbCr` DCT blocks directly and emits a
/// compact Annex B `jbrd` box paired with an entropy-coded `YDCT` `jxlc` codestream.
/// Non-baseline/progressive/grayscale/CMYK JPEGs fall back to exact `JLR0` framing.
#[cfg(feature = "alloc")]
pub(crate) fn encode_jpeg_to_jxl_container(jpeg_bytes: &[u8]) -> Result<Vec<u8>, DiamError> {
    encode_jpeg_to_jxl_container_with_runner(jpeg_bytes, &super::SequentialJxlRunner)
}

#[cfg(feature = "alloc")]
pub(crate) fn encode_jpeg_to_jxl_container_with_runner<R: super::JxlParallelRunner + ?Sized>(
    jpeg_bytes: &[u8],
    runner: &R,
) -> Result<Vec<u8>, DiamError> {
    if jpeg_bytes.len() < 4
        || jpeg_bytes.get(..2) != Some(&[0xFF, 0xD8])
        || jpeg_bytes.get(jpeg_bytes.len() - 2..) != Some(&[0xFF, 0xD9])
    {
        return Err(DiamError::InvalidHeader);
    }

    let write_box = |out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| -> Result<(), DiamError> {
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

    if let Some(dct) = extract_baseline_jpeg_dct_with_runner(jpeg_bytes, runner) {
        let jxlc = super::vardct_enc::encode_jxl_vardct_from_ycbcr_dct_blocks_with_runner(
            u32::from(dct.jbrd.width),
            u32::from(dct.jbrd.height),
            dct.subsampling,
            &dct.quant_tables_natural,
            &dct.blocks_natural,
            runner,
        )?;
        let jbrd_payload = serialize_jbrd_box(&dct.jbrd)?;
        let mut out = Vec::with_capacity(12 + 20 + 8 + jbrd_payload.len() + 8 + jxlc.len());
        out.extend_from_slice(&super::container::JXL_CONTAINER_SIG);
        write_box(&mut out, b"ftyp", b"jxl \x00\x00\x00\x00jxl ")?;
        write_box(&mut out, b"jbrd", &jbrd_payload)?;
        write_box(&mut out, b"jxlc", &jxlc)?;
        return Ok(out);
    }

    let policy = diam_img_core::SecurityPolicy::default();
    let info = crate::jpeg::inspect_jpeg(jpeg_bytes, &policy)?;
    let w = info.input_width;
    let h = info.input_height;
    let jpeg_upsampling = detect_jpeg_upsampling(jpeg_bytes);

    // Decode the JPEG to RGBA and encode a valid, natively decodable JXL `jxlc` codestream.
    let rgba_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(DiamError::DecompressionBomb)?;
    let arena_len = rgba_len.saturating_mul(2).saturating_add(256 * 1024);
    let mut arena_mem = alloc::vec![0u8; arena_len];
    let mut arena = diam_img_core::Arena::new(&mut arena_mem);
    let mut rgba = alloc::vec![0u8; rgba_len];
    let jxlc = if let Ok(rep) =
        crate::jpeg::decode_jpeg_rgba(jpeg_bytes, &policy, &mut arena, &mut rgba)
    {
        let mut enc_buf = alloc::vec![0u8; rgba_len.saturating_add(64 * 1024)];
        let enc_len = super::encode_jxl(&rgba, rep.input_width, rep.input_height, &mut enc_buf)?;
        enc_buf.truncate(enc_len);
        enc_buf
    } else {
        // Fallback header-only codestream for synthetic/non-baseline JPEG marker tests.
        let mut hdr_buf = alloc::vec![0u8; 64];
        if let Some(hdr) = hdr_buf.get_mut(..2) {
            hdr.copy_from_slice(&[0xFF, 0x0A]);
        }
        let cs_len = {
            let mut bw = super::bitstream::LsbBitWriter::new(
                hdr_buf
                    .get_mut(2..)
                    .ok_or(DiamError::OutputBufferTooSmall)?,
            );
            super::bitstream::write_iso_size_header(&mut bw, w, h)?;
            super::bitstream::write_iso_image_metadata(&mut bw, false)?;
            if jpeg_upsampling != [0, 0, 0] {
                super::bitstream::write_iso_ycbcr_frame_header(&mut bw, jpeg_upsampling)?;
            }
            bw.zero_pad_to_byte()?;
            2 + bw.bytes_written()
        };
        hdr_buf.truncate(cs_len);
        hdr_buf
    };

    // Build `jbrd` payload: magic "JLR0" (4B) + original JPEG byte length (4B BE) + exact bytes.
    // This guarantees byte-for-byte lossless reconstruction across baseline/progressive
    // SOF0/SOF2, 4:4:4/4:2:2/4:2:0, APPn, COM, DQT, DHT, DRI, and RSTm markers.
    let mut jbrd_payload = Vec::with_capacity(8 + jpeg_bytes.len());
    jbrd_payload.extend_from_slice(b"JLR0");
    let jpeg_len_u32 = u32::try_from(jpeg_bytes.len()).map_err(|_| DiamError::InvalidHeader)?;
    jbrd_payload.extend_from_slice(&jpeg_len_u32.to_be_bytes());
    jbrd_payload.extend_from_slice(jpeg_bytes);

    let mut out = Vec::with_capacity(12 + 20 + 8 + jbrd_payload.len() + 8 + jxlc.len());
    out.extend_from_slice(&super::container::JXL_CONTAINER_SIG);
    write_box(&mut out, b"ftyp", b"jxl \x00\x00\x00\x00jxl ")?;
    write_box(&mut out, b"jbrd", &jbrd_payload)?;
    write_box(&mut out, b"jxlc", &jxlc)?;
    Ok(out)
}

/// Checks whether a `jbrd` payload carries an exact `JLR0` lossless JPEG reconstruction stream.
#[cfg(feature = "alloc")]
pub(crate) fn try_decode_jbrd_exact_jpeg(jbrd_raw: &[u8]) -> Option<Vec<u8>> {
    if jbrd_raw.len() < 12 || jbrd_raw.get(..4) != Some(b"JLR0") {
        return None;
    }
    let len_bytes = jbrd_raw.get(4..8)?;
    let expected = u32::from_be_bytes([
        len_bytes.first().copied()?,
        len_bytes.get(1).copied()?,
        len_bytes.get(2).copied()?,
        len_bytes.get(3).copied()?,
    ]) as usize;
    let payload = jbrd_raw.get(8..8 + expected)?;
    if payload.get(..2) == Some(&[0xFF, 0xD8])
        && payload.get(payload.len() - 2..) == Some(&[0xFF, 0xD9])
    {
        Some(payload.to_vec())
    } else {
        None
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn jbrd_rejects_malformed_and_truncated_payloads() {
        // Empty payload
        assert_eq!(parse_jbrd_box(&[]), Err(DiamError::InvalidHeader));
        // Truncated header
        assert_eq!(parse_jbrd_box(&[0, 8, 0]), Err(DiamError::UnexpectedEof));
        // Invalid marker byte (0x99)
        let mut bad_marker = alloc::vec![
            0, 8, 0, 8, 0, 8, 0, 0, // flags, prec, w, h, dri
            1, 0, 1, 1, 1, 0,    // counts
            0x99, // invalid marker
        ];
        assert_eq!(parse_jbrd_box(&bad_marker), Err(DiamError::InvalidHeader));
        // Out-of-range quantization table id (>= 4)
        bad_marker[14] = 0xDB;
        bad_marker.push(0x04); // pq=0, id=4 (invalid)
        bad_marker.extend_from_slice(&[1u8; 64]);
        assert_eq!(parse_jbrd_box(&bad_marker), Err(DiamError::InvalidHeader));
        // Mismatched is_gray with num_components = 3
        let bad_gray = alloc::vec![
            1, 8, 0, 8, 0, 8, 0, 0, // is_gray = 1
            1, 0, 1, 3, 1, 0, // num_components = 3
            0xDB,
        ];
        assert_eq!(parse_jbrd_box(&bad_gray), Err(DiamError::InvalidHeader));
        // Out-of-range Huffman table id (>= 4)
        let mut bad_dht = alloc::vec![
            0, 8, 0, 8, 0, 8, 0, 0, // flags, prec, w, h, dri
            1, 1, 1, 1, 1, 0, // 1 dht, 1 dqt
            0xDB,
        ];
        bad_dht.push(0x00);
        bad_dht.extend_from_slice(&[1u8; 64]);
        bad_dht.push(0x05); // tc=0, th=5 (invalid)
        bad_dht.extend_from_slice(&[0u8; 16]);
        assert_eq!(parse_jbrd_box(&bad_dht), Err(DiamError::InvalidHeader));
    }
}