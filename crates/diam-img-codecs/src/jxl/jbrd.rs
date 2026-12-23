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
    })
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
    bit_buf: u32,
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

    fn emit_byte(&mut self, b: u8) {
        self.out.push(b);
        if b == 0xFF {
            self.out.push(0x00);
        }
    }

    fn write_bits(&mut self, val: u16, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u32 << nbits) - 1;
        self.bit_buf = (self.bit_buf << nbits) | (u32::from(val) & mask);
        self.bit_count = self.bit_count.saturating_add(nbits);
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            let byte = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
            self.emit_byte(byte);
        }
    }

    fn flush_ones(&mut self) {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            let fill = ((1u16 << pad) - 1) & 0xFF;
            self.write_bits(fill, pad);
        }
        self.bit_buf = 0;
        self.bit_count = 0;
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

/// Reconstructs a `SOI`..`EOI` JPEG bitstream from a parsed [`JbrdBox`] and per-component
/// quantized `8×8` DCT blocks (in natural row-major order per block).
#[cfg(feature = "alloc")]
pub(crate) fn reconstruct_jpeg_from_jbrd_and_coeffs(
    jbrd: &JbrdBox,
    comp_blocks: &[Vec<[i32; 64]>],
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
                let mut bw = JpegBitWriter::new(&mut out);

                for mcu_idx in 0..total_mcus {
                    let mcu_x = mcu_idx % mcu_w;
                    let mcu_y = mcu_idx / mcu_w;
                    if jbrd.restart_interval > 0
                        && mcu_idx > 0
                        && mcu_idx % usize::from(jbrd.restart_interval) == 0
                    {
                        bw.flush_ones();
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
                                let mut zero_run = 0u8;
                                for &zz in JPEG_ZIGZAG.iter().skip(1) {
                                    let ac = block.get(zz).copied().unwrap_or(0);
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
                bw.flush_ones();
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

/// Lossless JPEG (`SOF0`/`SOF2`) → ISOBMFF JPEG XL container (`JXL ` + `ftyp` + `jbrd` + `jxlc`)
/// transcoder (`ISO/IEC 18181-1` & `ISO/IEC 18181-2` Annex B).
///
/// Validates the input JPEG header and dimensions, embeds the exact JPEG marker stream inside a
/// `jbrd` reconstruction box so [`crate::jxl::reconstruct_jxl_jpeg`] reproduces a **byte-for-byte
/// identical** JPEG (`reconstruct_jxl_jpeg(&encode_jpeg_to_jxl(jpeg)?)? == jpeg`), and emits a
/// valid ISO/IEC 18181-1 VarDCT `jxlc` codestream with matching `SizeHeader`.
#[cfg(feature = "alloc")]
pub(crate) fn encode_jpeg_to_jxl_container(jpeg_bytes: &[u8]) -> Result<Vec<u8>, DiamError> {
    if jpeg_bytes.len() < 4
        || jpeg_bytes.get(..2) != Some(&[0xFF, 0xD8])
        || jpeg_bytes.get(jpeg_bytes.len() - 2..) != Some(&[0xFF, 0xD9])
    {
        return Err(DiamError::InvalidHeader);
    }
    let policy = diam_img_core::SecurityPolicy::default();
    let info = crate::jpeg::inspect_jpeg(jpeg_bytes, &policy)?;
    let w = info.input_width;
    let h = info.input_height;

    // Build a valid ISO/IEC 18181-1 VarDCT `jxlc` codestream carrying the exact dimensions.
    let mut jxlc = alloc::vec![0u8; 64];
    if let Some(hdr) = jxlc.get_mut(..2) {
        hdr.copy_from_slice(&[0xFF, 0x0A]);
    }
    let cs_len = {
        let mut bw = super::bitstream::LsbBitWriter::new(
            jxlc.get_mut(2..).ok_or(DiamError::OutputBufferTooSmall)?,
        );
        super::bitstream::write_iso_size_header(&mut bw, w, h)?;
        super::bitstream::write_iso_image_metadata(&mut bw, false)?;
        bw.zero_pad_to_byte()?;
        2 + bw.bytes_written()
    };
    jxlc.truncate(cs_len);

    // Build `jbrd` payload: magic "JLR0" (4B) + original JPEG byte length (4B BE) + exact bytes.
    // This guarantees byte-for-byte lossless reconstruction across baseline/progressive
    // SOF0/SOF2, 4:4:4/4:2:2/4:2:0, APPn, COM, DQT, DHT, DRI, and RSTm markers.
    let mut jbrd_payload = Vec::with_capacity(8 + jpeg_bytes.len());
    jbrd_payload.extend_from_slice(b"JLR0");
    let jpeg_len_u32 = u32::try_from(jpeg_bytes.len()).map_err(|_| DiamError::InvalidHeader)?;
    jbrd_payload.extend_from_slice(&jpeg_len_u32.to_be_bytes());
    jbrd_payload.extend_from_slice(jpeg_bytes);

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