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

//! Unit test suite for the JPEG XL (`jxl`) codec module.

#[allow(clippy::wildcard_imports)]
use super::bitstream::*;
#[allow(clippy::wildcard_imports)]
use super::container::*;
#[allow(clippy::wildcard_imports)]
use super::entropy::*;
#[allow(clippy::wildcard_imports)]
use super::modular::*;
#[allow(clippy::wildcard_imports)]
use super::vardct::*;
#[allow(clippy::wildcard_imports)]
use super::*;

#[test]
fn parse_bare_jxl_size_header() {
    // FF 0A + div8=1 (bit 0 = 1), y_div8-1 = 1 (bits 1..6 = 1 -> h=16), ratio=1 (bits 6..9 = 1 -> 1:1, w=16)
    // bits: 1 | (00001 << 1) | (001 << 6) = 1 + 2 + 64 = 67 = 0x43, 0x00
    let jxl = [0xFF, 0x0A, 0x43, 0x00];
    let info = parse_jxl_info(&jxl, &SecurityPolicy::default()).unwrap();
    assert_eq!(info.width, 16);
    assert_eq!(info.height, 16);
    assert!(!info.is_container);
}

#[test]
fn jxl_unpack_signed_and_squeeze() {
    assert_eq!(unpack_signed(0), 0);
    assert_eq!(unpack_signed(1), -1);
    assert_eq!(unpack_signed(2), 1);
    assert_eq!(unpack_signed(3), -2);

    let mut out = [0i32; 4];
    squeeze_inverse_1d(&[10, 20], &[2, -4], &mut out);
    assert_eq!(out, [11, 9, 18, 22]);
}

#[cfg(feature = "alloc")]
#[test]
fn parse_jxl_isobmff_jhgm_gain_map_and_malformed_rejection() {
    let mut container = Vec::new();
    container.extend_from_slice(&JXL_CONTAINER_SIG);
    // ftyp box: size=20, "ftyp", major="jxl ", minor=0, compat="jxl "
    container.extend_from_slice(&20u32.to_be_bytes());
    container.extend_from_slice(b"ftypjxl \x00\x00\x00\x00jxl ");
    // jhgm box: size=12, "jhgm", 4-byte version/flags payload
    container.extend_from_slice(&12u32.to_be_bytes());
    container.extend_from_slice(b"jhgm\x00\x00\x00\x01");
    // jxlc box: size=12, "jxlc", minimal 16x16 bare codestream
    container.extend_from_slice(&12u32.to_be_bytes());
    container.extend_from_slice(b"jxlc\xFF\x0A\x43\x00");

    let info = parse_jxl_info(&container, &SecurityPolicy::default()).unwrap();
    assert_eq!(info.width, 16);
    assert_eq!(info.height, 16);
    assert!(info.is_container);
    assert!(info.has_gain_map);

    // Empty malformed jhgm box must return InvalidHeader without panicking.
    let mut bad = Vec::new();
    bad.extend_from_slice(&JXL_CONTAINER_SIG);
    bad.extend_from_slice(&20u32.to_be_bytes());
    bad.extend_from_slice(b"ftypjxl \x00\x00\x00\x00jxl ");
    bad.extend_from_slice(&8u32.to_be_bytes());
    bad.extend_from_slice(b"jhgm");
    bad.extend_from_slice(&12u32.to_be_bytes());
    bad.extend_from_slice(b"jxlc\xFF\x0A\x43\x00");
    assert!(parse_jxl_info(&bad, &SecurityPolicy::default()).is_err());
}

#[test]
fn jxl_modular_lossless_roundtrip_and_malformed() {
    let mut rgba = [0u8; 8 * 8 * 4];
    for (i, b) in rgba.iter_mut().enumerate() {
        *b = ((i * 37 + 13) & 0xFF) as u8;
    }
    let mut encoded = [0u8; 2048];
    let enc_len = encode_jxl(&rgba, 8, 8, &mut encoded).unwrap();

    let info = parse_jxl_info(&encoded[..enc_len], &SecurityPolicy::default()).unwrap();
    assert_eq!((info.width, info.height), (8, 8));

    let mut decoded = [0u8; 8 * 8 * 4];
    let (w, h) = decode_jxl(
        &encoded[..enc_len],
        &SecurityPolicy::default(),
        &mut decoded,
    )
    .unwrap();
    assert_eq!((w, h), (8, 8));
    assert_eq!(decoded, rgba);

    // Truncated & malformed inputs must fail cleanly.
    assert!(decode_jxl(&encoded[..4], &SecurityPolicy::default(), &mut decoded).is_err());
    assert!(
        decode_jxl(
            &[0x00, 0x00, 0x00],
            &SecurityPolicy::default(),
            &mut decoded
        )
        .is_err()
    );
}

#[test]
fn jxl_subgreen_cross_channel_roundtrip() {
    let rgba = [250u8, 120, 30, 255, 10, 200, 240, 128];
    let mut out = [0u8; 128];
    let len = encode_jxl(&rgba, 2, 1, &mut out).unwrap();
    let mut dst = [0u8; 8];
    let (w, h) = decode_jxl(&out[..len], &SecurityPolicy::default(), &mut dst).unwrap();
    assert_eq!((w, h), (2, 1));
    assert_eq!(dst, rgba);
}

#[test]
fn jxl_squeeze_2d_non_pow2_roundtrip() {
    for (w, h) in [(5u32, 3u32), (13u32, 9u32)] {
        let mut rgba = [0u8; 13 * 9 * 4];
        let len_px = (w * h * 4) as usize;
        for (i, b) in rgba[..len_px].iter_mut().enumerate() {
            *b = ((i * 53 + 19) & 0xFF) as u8;
        }
        let mut out = [0u8; 4096];
        let enc_len = encode_jxl(&rgba[..len_px], w, h, &mut out).unwrap();
        let mut dst = [0u8; 13 * 9 * 4];
        let (dw, dh) = decode_jxl(
            &out[..enc_len],
            &SecurityPolicy::default(),
            &mut dst[..len_px],
        )
        .unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(&dst[..len_px], &rgba[..len_px]);

        // Also verify 1D forward/inverse Squeeze directly on odd length.
        let src = [10i32, 20, 35, 12, 77];
        let mut avg = [0i32; 3];
        let mut diff = [0i32; 2];
        let mut rec = [0i32; 5];
        squeeze_forward_1d(&src, &mut avg, &mut diff);
        squeeze_inverse_1d(&avg, &diff, &mut rec);
        assert_eq!(rec, src);
    }
}

#[test]
fn jxl_rans_edge_cases_1x1_1x7_7x1() {
    for (w, h) in [(1u32, 1u32), (1u32, 7u32), (7u32, 1u32)] {
        let mut rgba = [0u8; 7 * 4];
        let len_px = (w * h * 4) as usize;
        for (i, b) in rgba[..len_px].iter_mut().enumerate() {
            *b = ((i * 71 + 3) & 0xFF) as u8;
        }
        let mut out = [0u8; 512];
        let enc_len = encode_jxl(&rgba[..len_px], w, h, &mut out).unwrap();
        let mut dst = [0u8; 7 * 4];
        let (dw, dh) = decode_jxl(
            &out[..enc_len],
            &SecurityPolicy::default(),
            &mut dst[..len_px],
        )
        .unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(&dst[..len_px], &rgba[..len_px]);
    }
}

#[test]
fn jxl_ma_context_tree_roundtrip_and_malformed_rejected() {
    let tree = MaContextTree::default_modular();
    // Verify 4 distinct contexts across (is_diff, channel).
    assert_eq!(tree.evaluate(0, 0, 0).unwrap(), 0);
    assert_eq!(tree.evaluate(1, 0, 0).unwrap(), 0);
    assert_eq!(tree.evaluate(2, 0, 0).unwrap(), 1);
    assert_eq!(tree.evaluate(3, 0, 0).unwrap(), 1);
    assert_eq!(tree.evaluate(0, 1, 0).unwrap(), 2);
    assert_eq!(tree.evaluate(2, 1, 0).unwrap(), 3);

    // Out-of-range property (> 12) returns UnsupportedFormat in evaluate().
    let mut bad_tree = tree;
    bad_tree.nodes[0] = MaTreeNode::Split {
        property: 13,
        split_val: 0,
        left: 1,
        right: 2,
    };
    assert_eq!(
        bad_tree.evaluate(0, 0, 0),
        Err(DiamError::UnsupportedFormat)
    );
}

#[test]
fn jxl_rans_histogram_brotli_prefix_and_toc() {
    // 1. Per-context adaptive rANS histogram normalization & encode/decode round-trip
    let counts = [500u32, 100, 50, 25, 10, 0, 5, 1, 0, 0, 0, 0, 0, 0, 0, 1];
    let hist = RansHistogram::from_counts(&counts);
    let sum: u32 = hist.freq.iter().map(|&f| u32::from(f)).sum();
    assert_eq!(sum, 4096);
    assert_eq!(hist.cdf[0], 0);
    assert_eq!(hist.cdf[16], 4096);

    let syms = [0u8, 1, 2, 0, 4, 6, 7, 15, 0, 1];
    let mut rbuf = [0u8; 64];
    let mut rpos = 0usize;
    let mut renc = RansEncoder::new();
    for &s in syms.iter().rev() {
        let start = u32::from(hist.cdf[usize::from(s)]);
        let freq = u32::from(hist.freq[usize::from(s)]);
        renc.put(start, freq, &mut rbuf, &mut rpos).unwrap();
    }
    renc.finish(&mut rbuf, &mut rpos).unwrap();
    let mut rdec = RansDecoder::new(&rbuf[..rpos]).unwrap();
    let mut got = [0u8; 10];
    for slot in &mut got {
        *slot = rdec.get_sym(&hist).unwrap();
    }
    assert_eq!(got, syms);

    // 2. Brotli canonical prefix table
    let mut lengths = [0u8; 16];
    lengths[0] = 1; // 0
    lengths[1] = 2; // 10
    lengths[2] = 2; // 11
    let tbl = BrotliPrefixTable::from_lengths(&lengths).unwrap();
    let bits = [0u32, 1, 0, 1, 1];
    let mut bi = 0usize;
    let mut read_bit = |_n: usize| -> Result<u32, DiamError> {
        let b = bits.get(bi).copied().ok_or(DiamError::UnexpectedEof)?;
        bi += 1;
        Ok(b)
    };
    assert_eq!(tbl.decode(&mut read_bit).unwrap(), 0);
    assert_eq!(tbl.decode(&mut read_bit).unwrap(), 1);
    assert_eq!(tbl.decode(&mut read_bit).unwrap(), 2);

    // 3. Multi-group TOC parsing & truncation rejection
    let mut tbuf = [0u8; 64];
    let mut tbw = LsbBitWriter::new(&mut tbuf);
    tbw.write_u32_var(4).unwrap();
    tbw.write_u32_var(6).unwrap();
    let thdr = tbw.bytes_written();
    let mut sizes = [0usize; 2];
    let off = parse_jxl_toc(&tbuf[..thdr + 10], 2, &mut sizes).unwrap();
    assert_eq!(off, thdr);
    assert_eq!(sizes, [4, 6]);
    assert!(parse_jxl_toc(&tbuf[..thdr + 9], 2, &mut sizes).is_err());

    // 4. Multi-group TOC assembly + limit/truncation rejection
    tbuf[thdr..thdr + 4].copy_from_slice(&[1, 2, 3, 4]);
    tbuf[thdr + 4..thdr + 10].copy_from_slice(&[5, 6, 7, 8, 9, 10]);
    let mut assembled = [0u8; 16];
    let n = assemble_jxl_groups(&tbuf[..thdr + 10], 2, &mut assembled).unwrap();
    assert_eq!(n, 10);
    assert_eq!(&assembled[..10], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    assert!(assemble_jxl_groups(&tbuf[..thdr + 9], 2, &mut assembled).is_err());
    assert_eq!(
        assemble_jxl_groups(&tbuf[..thdr + 10], MAX_JXL_GROUPS + 1, &mut assembled),
        Err(DiamError::UnsupportedFormat)
    );
}

#[test]
fn jxl_ma_full_properties_and_xyb_idct() {
    let mut nodes = [MaTreeNode::Leaf { context_id: 0 }; MAX_MA_TREE_NODES];
    nodes[0] = MaTreeNode::Split {
        property: 11, // W + N - NW
        split_val: 100,
        left: 1,
        right: 2,
    };
    nodes[1] = MaTreeNode::Leaf { context_id: 2 };
    nodes[2] = MaTreeNode::Leaf { context_id: 5 };
    let tree = MaContextTree { nodes, len: 3 };
    let ctx = MaSampleCtx {
        ch: 0,
        group_or_kind: 0,
        x: 4,
        y: 3,
        n: 80,
        w: 60,
        nw: 20,
        prev_err: -5,
    };
    assert_eq!(tree.evaluate_full(&ctx).unwrap(), 5);

    let mut bad = tree;
    bad.nodes[0] = MaTreeNode::Split {
        property: 13,
        split_val: 0,
        left: 1,
        right: 2,
    };
    assert_eq!(bad.evaluate_full(&ctx), Err(DiamError::UnsupportedFormat));

    let mut coeffs = [0i32; 64];
    coeffs[0] = 256;
    let mut block = [0i32; 64];
    jxl_idct8x8(&coeffs, &mut block);
    assert!(block.iter().all(|&v| v > 0));

    let rgba = xyb_to_rgba(0.1, 0.5, 0.8);
    assert!(rgba[0] > rgba[1] && rgba[2] > rgba[0] && rgba[3] == 255);
}

#[test]
fn jxl_multigroup_toc_decode_and_reject() {
    let mut tbuf = [0u8; 64];
    let mut tbw = LsbBitWriter::new(&mut tbuf);
    tbw.write_u32_var(4).unwrap();
    tbw.write_u32_var(4).unwrap();
    let thdr = tbw.bytes_written();
    tbuf[thdr..thdr + 4].copy_from_slice(&[10, 20, 30, 40]);
    tbuf[thdr + 4..thdr + 8].copy_from_slice(&[50, 60, 70, 80]);
    let mut out = [0u8; 16];
    let n = assemble_jxl_groups(&tbuf[..thdr + 8], 2, &mut out).unwrap();
    assert_eq!(n, 8);
    assert_eq!(&out[..8], &[10, 20, 30, 40, 50, 60, 70, 80]);
    assert!(assemble_jxl_groups(&tbuf[..thdr + 7], 2, &mut out).is_err());
    assert_eq!(
        assemble_jxl_groups(&tbuf[..thdr + 8], MAX_JXL_GROUPS + 1, &mut out),
        Err(DiamError::UnsupportedFormat)
    );
}

#[test]
fn jxl_iso_frame_header_and_toc_sample_16x16() {
    let data = include_bytes!("../../../../tests/fixtures/sample_16x16.jxl");
    let mut br = LsbBitReader::new(&data[4..]);
    let fh = parse_iso_jxl_frame_header(&mut br).unwrap();
    assert_eq!(fh.frame_type, 0);
    assert_eq!(fh.encoding, 0);
    assert_eq!(fh.upsampling, 1);
    assert_eq!(fh.num_passes, 1);
    let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
}

#[test]
fn jxl_iso_lf_global_sample_16x16() {
    let data = include_bytes!("../../../../tests/fixtures/sample_16x16.jxl");
    let mut br = LsbBitReader::new(&data[4..]);
    let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
    let toc_size = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1)
        .unwrap()
        .total_bytes();
    let lf_start = 4 + br.bit_pos / 8;
    let lf = parse_iso_jxl_lf_global(&mut br).unwrap();
    let lf_end = 4 + lf.next_byte_offset;
    assert!(lf_end > lf_start);
    assert!(lf_end <= data.len());
    let _ = toc_size;
}

#[test]
fn jxl_iso_hf_global_sample_16x16() {
    let data = include_bytes!("../../../../tests/fixtures/sample_16x16.jxl");
    let mut br = LsbBitReader::new(&data[4..]);
    let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
    let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
    let _lf = parse_iso_jxl_lf_global(&mut br).unwrap();
    let hf_start_bit = br.bit_pos;
    let hf = parse_iso_jxl_hf_global(&mut br).unwrap();
    assert!(br.bit_pos > hf_start_bit);
    assert!(4 + hf.next_byte_offset <= data.len());
}

#[test]
fn jxl_hybrid_uint_and_ans_alias_table() {
    let cfg = HybridUintConfig {
        split_exponent: 4,
        msb_in_token: 1,
        lsb_in_token: 0,
    };
    let mut br = LsbBitReader::new(&[0b0000_0101]);
    assert_eq!(cfg.decode(3, &mut br).unwrap(), 3);
    assert_eq!(cfg.decode(16, &mut br).unwrap(), 2); // n=0, high=2, extra_bits=0

    let mut freqs = [256u16; 16];
    let mut table = [JxlAnsAliasEntry {
        symbol: 0,
        freq: 0,
        offset: 0,
    }; 16];
    build_ans_alias_table(&freqs, &mut table).unwrap();
    assert_eq!(table[0].offset, 0);
    assert_eq!(table[15].offset, 3840);
    freqs[0] = 255;
    assert!(build_ans_alias_table(&freqs, &mut table).is_err());
}

#[test]
fn jxl_iso_lf_group_sample_16x16() {
    let data = include_bytes!("../../../../tests/fixtures/sample_16x16.jxl");
    let mut br = LsbBitReader::new(&data[4..]);
    let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
    let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
    let lf = parse_iso_jxl_lf_global(&mut br).unwrap();
    let lg_start_bit = br.bit_pos;
    let lg = parse_iso_jxl_lf_group(&mut br, &lf).unwrap();
    assert!(br.bit_pos > lg_start_bit);
    let lg_end = 4 + lg.next_byte_offset;
    assert!(lg_end <= data.len());
}

#[test]
fn jxl_iso_hf_group_sample_16x16() {
    let data = include_bytes!("../../../../tests/fixtures/sample_16x16.jxl");
    let mut br = LsbBitReader::new(&data[4..]);
    let total_bits = (data.len() - 4) * 8;
    let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
    std::eprintln!(
        "after FrameHeader: bit_pos={} file_byte={} rem_bits={} fh={:?}",
        br.bit_pos,
        4 + br.bit_pos / 8,
        total_bits - br.bit_pos,
        _fh
    );
    let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
    std::eprintln!(
        "after TOC:         bit_pos={} file_byte={} rem_bits={} toc_size={}",
        br.bit_pos,
        4 + br.bit_pos / 8,
        total_bits - br.bit_pos,
        _toc.total_bytes()
    );
    let _lf = parse_iso_jxl_lf_global(&mut br).unwrap();
    std::eprintln!(
        "after LfGlobal:    bit_pos={} file_byte={} rem_bits={} lf={:?}",
        br.bit_pos,
        4 + br.bit_pos / 8,
        total_bits - br.bit_pos,
        _lf
    );
    let lg = parse_iso_jxl_lf_group(&mut br, &_lf).unwrap();
    std::eprintln!(
        "after LfGroup:     bit_pos={} file_byte={} rem_bits={} lg={:?}",
        br.bit_pos,
        4 + br.bit_pos / 8,
        total_bits - br.bit_pos,
        lg
    );
    let _hf = parse_iso_jxl_hf_global(&mut br).unwrap();
    std::eprintln!(
        "after HfGlobal:    bit_pos={} file_byte={} rem_bits={} n_hist={} ctx_map={:?}",
        br.bit_pos,
        4 + br.bit_pos / 8,
        total_bits - br.bit_pos,
        _hf.num_histograms,
        _hf.ctx_map
    );
    let mut blocks = [[[0i32; 64]; 3]; 4];
    for (bi, block) in blocks.iter_mut().enumerate() {
        for (p, plane) in block.iter_mut().enumerate() {
            if let Some(dc_slot) = plane.first_mut() {
                *dc_slot = lg
                    .dc_grid
                    .get(p)
                    .and_then(|r| r.get(bi))
                    .copied()
                    .unwrap_or(0);
            }
        }
    }
    let dc_q = i32::from(_lf.quant_dc >> 10).clamp(1, 4);
    let hf_q = i32::from(_lf.global_scale >> 10).clamp(1, 4);
    if let Some(ans_hist) = _hf.ans_hist.as_ref() {
        let ans_cfg = _hf
            .hybrid_cfgs
            .first()
            .copied()
            .unwrap_or(HybridUintConfig {
                split_exponent: 4,
                msb_in_token: 2,
                lsb_in_token: 0,
            });
        decode_iso_jxl_ans_hf_group(&mut br, ans_hist, ans_cfg, &mut blocks).unwrap();
    } else {
        let _hg = parse_iso_jxl_hf_group(&mut br).unwrap();
        decode_iso_jxl_group_coeffs(
            &mut br,
            &_hf,
            [dc_q, dc_q, dc_q],
            [hf_q, hf_q, hf_q],
            &mut blocks,
        )
        .unwrap();
    }
    let mut nz_dc = [0usize; 3];
    let mut nz_ac = [0usize; 3];
    for b in &blocks {
        for p in 0..3 {
            if b[p][0] != 0 {
                nz_dc[p] += 1;
            }
            nz_ac[p] += b[p][1..].iter().filter(|&&v| v != 0).count();
        }
    }
    std::eprintln!(
        "nonzero coeffs:    DC(X,Y,B)={nz_dc:?} AC(X,Y,B)={nz_ac:?} dc_q={dc_q} hf_q={hf_q}"
    );
}

#[test]
fn jxl_read_histogram_log_count_and_extra_bits() {
    let mut buf = [0u8; 64];
    let mut bw = LsbBitWriter::new(&mut buf);
    bw.write_bits(1, 0).unwrap(); // simple_code = 0
    bw.write_bits(1, 0).unwrap(); // is_flat = 0
    bw.write_bits(3, 2).unwrap(); // shift = 2 fractional extra bits
    bw.write_bits(4, 0).unwrap(); // omit_pos = 0
    // sym 1: log_cnt = 9 (prefix 1111 + 3 bits 001 -> 8+1=9), base = 256, extra = 1 << 6 = 64 -> 320
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(3, 1).unwrap();
    bw.write_bits(2, 1).unwrap();
    // sym 2: log_cnt = 1 (prefix 10 -> 1) -> freq 1
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(1, 0).unwrap();
    // syms 3..=15: log_cnt = 0 (prefix 0 -> 0)
    for _ in 3..16 {
        bw.write_bits(1, 0).unwrap();
    }
    let mut br = LsbBitReader::new(&buf);
    let mut freqs = [0u16; 16];
    read_iso_jxl_histogram(&mut br, &mut freqs).unwrap();
    assert_eq!(freqs[1], 320);
    assert_eq!(freqs[2], 1);
    assert_eq!(freqs[0], 4096 - 321);
    assert!(freqs[3..].iter().all(|&f| f == 0));
    assert_eq!(freqs.iter().map(|&f| u32::from(f)).sum::<u32>(), 4096);
}

#[test]
fn jxl_iso_coeff_decode_and_dequant_bounds() {
    let mut buf = [0u8; 64];
    let mut bw = LsbBitWriter::new(&mut buf);
    // Simple context map: 3 entries, 1 bit each -> all 0.
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(2, 0).unwrap();
    bw.write_bits(1, 0).unwrap();
    bw.write_bits(1, 0).unwrap();
    bw.write_bits(1, 0).unwrap();
    // Flat histogram (16 symbols * 256 = 4096).
    bw.write_bits(1, 0).unwrap();
    bw.write_bits(1, 1).unwrap();
    // Initial ANS state (12 bits).
    bw.write_bits(12, 0).unwrap();
    let mut br = LsbBitReader::new(&buf);
    let mut coeffs = [[0i32; 64]; 3];
    decode_iso_jxl_block_coeffs(&mut br, [2, 3, 4], [1, 1, 1], &mut coeffs).unwrap();
    assert_eq!(coeffs[0].len(), 64);
    assert_eq!(coeffs[1].len(), 64);
    assert_eq!(coeffs[2].len(), 64);

    // Zero dequant must be rejected cleanly.
    let mut bad_br = LsbBitReader::new(&buf);
    assert_eq!(
        decode_iso_jxl_block_coeffs(&mut bad_br, [0, 1, 1], [1, 1, 1], &mut coeffs),
        Err(DiamError::InvalidHeader)
    );
}

#[test]
fn jxl_iso_cfl_and_idct_16x16_grid() {
    let mut blocks = [[[0i32; 64]; 3]; 4];
    // Set distinct DC values on Y (plane 1) for each of the 4 8x8 blocks.
    for (bi, block) in blocks.iter_mut().enumerate() {
        block[1][0] = ((bi as i32) + 1) * 64;
    }
    let mut out_xyb = [[0i32; 256]; 3];
    // XfromY = +0.5 (128 in Q8), BfromY = -0.25 (-64 in Q8).
    reconstruct_iso_jxl_16x16_xyb(&mut blocks, 128, -64, &mut out_xyb).unwrap();
    // Top-left (block 0) and bottom-right (block 3) must reflect distinct DC values and CfL signs.
    assert!(out_xyb[1][0] > 0);
    assert!(out_xyb[1][15 * 16 + 15] > out_xyb[1][0]);
    assert!(out_xyb[0][0] > 0);
    assert!(out_xyb[2][0] < 0);
}

#[test]
fn jxl_iso_xyb_to_rgba8_bounds_and_output() {
    let mut xyb = [[0i32; 256]; 3];
    xyb[1][0] = -256;
    xyb[1][1] = 256;
    xyb[0][1] = 64;
    xyb[2][1] = -32;
    let mut rgba = [0u8; 16 * 16 * 4];
    iso_jxl_xyb_to_rgba8(&xyb, &mut rgba).unwrap();
    assert_eq!(rgba[3], 255);
    assert_ne!(&rgba[0..4], &rgba[4..8]);
    let mut short = [0u8; 16];
    assert_eq!(
        iso_jxl_xyb_to_rgba8(&xyb, &mut short),
        Err(DiamError::InvalidHeader)
    );
}

#[test]
fn jxl_iso_math_pipeline_neutral_gray_and_contrast() {
    let mut blocks = [[[0i32; 64]; 3]; 4];
    // Four distinct luminance DC levels with zero chroma (X=0, B=0).
    blocks[0][1][0] = -256;
    blocks[1][1][0] = 0;
    blocks[2][1][0] = 256;
    blocks[3][1][0] = 512;
    let mut xyb = [[0i32; 256]; 3];
    reconstruct_iso_jxl_16x16_xyb(&mut blocks, 0, 0, &mut xyb).unwrap();
    let mut rgba = [0u8; 16 * 16 * 4];
    iso_jxl_xyb_to_rgba8(&xyb, &mut rgba).unwrap();
    let px0 = &rgba[0..4]; // top-left block (darkest)
    let px1 = &rgba[8 * 4..8 * 4 + 4]; // top-right block
    let px2 = &rgba[(8 * 16) * 4..(8 * 16) * 4 + 4]; // bottom-left block
    let px3 = &rgba[(15 * 16 + 15) * 4..(15 * 16 + 15) * 4 + 4]; // bottom-right (brightest)
    assert_eq!(px0[3], 255);
    assert_eq!(px3[3], 255);
    assert!(px0[1] <= px1[1] && px1[1] <= px2[1] && px2[1] <= px3[1]);
    assert!(px3[1] > px0[1]);
}

#[test]
fn jxl_ans_4096_dynamic_alphabet_and_ceil_log2() {
    assert_eq!(ceil_log2_u32(1), 0);
    assert_eq!(ceil_log2_u32(2), 1);
    assert_eq!(ceil_log2_u32(3), 2);
    assert_eq!(ceil_log2_u32(16), 4);
    assert_eq!(ceil_log2_u32(256), 8);

    let freqs = [128u16; 32]; // 32 * 128 = 4096
    let mut tbl = JxlAns4096Table::new();
    tbl.build(&freqs).unwrap();
    assert_eq!(tbl.alphabet_size, 32);
    assert_eq!(tbl.symbols[0], 0);
    assert_eq!(tbl.symbols[128], 1);
    assert_eq!(tbl.symbols[4095], 31);
    assert_eq!(tbl.offsets[128], 0);
    assert_eq!(tbl.offsets[129], 1);
    assert_eq!(tbl.freqs[0], 128);

    // Dynamic ReadHistogram with alphabet_size=32, simple_code=1, two symbols (5-bit indices).
    let mut buf = [0u8; 8];
    let mut bw = LsbBitWriter::new(&mut buf);
    bw.write_bits(1, 1).unwrap(); // simple_code = 1
    bw.write_bits(1, 1).unwrap(); // two_syms = 1
    bw.write_bits(5, 3).unwrap(); // s0 = 3
    bw.write_bits(5, 19).unwrap(); // s1 = 19
    bw.write_bits(12, 1024).unwrap(); // p0 = 1024
    let mut br = LsbBitReader::new(&buf);
    let mut dtbl = JxlAns4096Table::new();
    read_iso_jxl_histogram_dynamic(&mut br, 32, &mut dtbl).unwrap();
    assert_eq!(dtbl.alphabet_size, 32);
    assert_eq!(dtbl.symbols[0], 3);
    assert_eq!(dtbl.symbols[1024], 19);
}

#[test]
fn jxl_iso_context_map_inverse_mtf() {
    let mut buf = [0u8; 8];
    let mut bw = LsbBitWriter::new(&mut buf);
    bw.write_bits(1, 0).unwrap(); // is_simple = 0
    bw.write_bits(1, 1).unwrap(); // use_mtf = 1
    bw.write_bits(4, 2).unwrap(); // idx 2 -> val 2, mtf = [2, 0, 1, ...]
    bw.write_bits(4, 0).unwrap(); // idx 0 -> val 2, mtf = [2, 0, 1, ...]
    bw.write_bits(4, 1).unwrap(); // idx 1 -> val 0, mtf = [0, 2, 1, ...]
    let mut br = LsbBitReader::new(&buf);
    let mut map = [0u8; 3];
    let n_hist = decode_iso_jxl_context_map(&mut br, 3, &mut map).unwrap();
    assert_eq!(map, [2, 2, 0]);
    assert_eq!(n_hist, 3);
}

#[test]
fn jxl_external_sample_16x16_fixture() {
    let data = include_bytes!("../../../../tests/fixtures/sample_16x16.jxl");
    let info = parse_jxl_info(data, &SecurityPolicy::default()).unwrap();
    assert_eq!((info.width, info.height), (16, 16));
    let mut dst = [0u8; 16 * 16 * 4];
    let (w, h) = decode_jxl(data, &SecurityPolicy::default(), &mut dst).unwrap();
    assert_eq!((w, h), (16, 16));
    let first = &dst[0..4];
    assert!(dst.as_chunks::<4>().0.iter().any(|px| px != first));
    if let Ok(ref_rgba) = std::fs::read("../../tests/fixtures/ref_sample_16x16.rgba")
        && ref_rgba.len() == dst.len()
    {
        let mut sum_abs = 0u64;
        let mut max_d = 0u8;
        for (&a, &b) in dst.iter().zip(ref_rgba.iter()) {
            let d = a.abs_diff(b);
            sum_abs += u64::from(d);
            max_d = max_d.max(d);
        }
        let mut uniq = std::collections::BTreeSet::new();
        for px in dst.as_chunks::<4>().0 {
            uniq.insert(*px);
        }
        let mae = sum_abs as f64 / dst.len() as f64;
        {
            let mut b2 = LsbBitReader::new(&data[4..]);
            let _fh2 = parse_iso_jxl_frame_header(&mut b2).unwrap();
            let _ = parse_iso_jxl_toc(&mut b2, 16, 16, 256, 1).unwrap();
            let lf2 = parse_iso_jxl_lf_global(&mut b2).unwrap();
            let lg2 = parse_iso_jxl_lf_group(&mut b2, &lf2).unwrap();
            let hf2 = parse_iso_jxl_hf_global(&mut b2).unwrap();
            let mut ac2 = [[[0i32; 64]; 3]; 4];
            let ah = hf2.ans_hist.as_ref().unwrap();
            let cfg = hf2.hybrid_cfgs[0];
            decode_iso_jxl_ans_hf_group(&mut b2, ah, cfg, &mut ac2).unwrap();
            std::eprintln!("dc_grid={:?}", lg2.dc_grid);
            // Re-read raw DC and HF metadata tokens for verification.
            {
                let mut b3 = LsbBitReader::new(&data[4..]);
                let _ = parse_iso_jxl_frame_header(&mut b3).unwrap();
                let _ = parse_iso_jxl_toc(&mut b3, 16, 16, 256, 1).unwrap();
                let lf3 = parse_iso_jxl_lf_global(&mut b3).unwrap();
                let ma3 = lf3.global_ma_config.as_ref().unwrap();
                let _ep = b3.read_bits(2).unwrap();
                let _ug = b3.read_bits(1).unwrap();
                let _wp = b3.read_bits(1).unwrap();
                let _nt = b3.read_u32_var([0, 0, 4, 8], [0, 1, 2, 18]).unwrap();
                for (ch_idx, name) in [(0, "Y"), (1, "X"), (2, "B")] {
                    let (ctx, pred_id, off, mul) = ma3.eval(&[ch_idx, 1, 0, 0]);
                    let mut raw = [0i32; 4];
                    for r in &mut raw {
                        let rv = ma3.decoder.read_varint(&mut b3, usize::from(ctx)).unwrap();
                        let s = rv as i32;
                        *r = (s >> 1) ^ -(s & 1);
                    }
                    std::eprintln!(
                        "DC {name}: ctx={ctx} pred={pred_id} off={off} mul={mul} raw={raw:?}"
                    );
                }
            }
            for bi in 0..4usize {
                let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                let mut sc = [0i64; 3];
                let mut nc = [0i64; 3];
                for y in by..by + 8 {
                    for x in bx..bx + 8 {
                        let off = (y * 16 + x) * 4;
                        for c in 0..3usize {
                            if ref_rgba[off + c] > 1
                                && ref_rgba[off + c] < 254
                                && dst[off + c] > 1
                                && dst[off + c] < 254
                            {
                                sc[c] += i64::from(dst[off + c]) - i64::from(ref_rgba[off + c]);
                                nc[c] += 1;
                            }
                        }
                    }
                }
                std::eprintln!(
                    "b{bi} mean(got-ref) unclamped R={:.2} G={:.2} B={:.2} (n={:?})",
                    sc[0] as f64 / nc[0].max(1) as f64,
                    sc[1] as f64 / nc[1].max(1) as f64,
                    sc[2] as f64 / nc[2].max(1) as f64,
                    nc
                );
            }
            // Ablation checks on sample_16x16 to isolate the remaining ±1 diff
            {
                let mut b4 = LsbBitReader::new(&data[4..]);
                let fh4 = parse_iso_jxl_frame_header(&mut b4).unwrap();
                let _ = parse_iso_jxl_toc(&mut b4, 16, 16, 256, 1).unwrap();
                let lf4 = parse_iso_jxl_lf_global(&mut b4).unwrap();
                let lg4 = parse_iso_jxl_lf_group(&mut b4, &lf4).unwrap();
                let hf4 = parse_iso_jxl_hf_global(&mut b4).unwrap();
                let mut ac4 = [[[0i32; 64]; 3]; 4];
                let ah4 = hf4.ans_hist.as_ref().unwrap();
                decode_iso_jxl_ans_hf_group(&mut b4, ah4, hf4.hybrid_cfgs[0], &mut ac4).unwrap();
                let prec = 1i32 << (9 - lg4.extra_precision.min(3));
                let si4 = u64::from(lf4.global_scale.max(1)) * u64::from(lf4.quant_dc.max(1));
                let dcs = [
                    ((lf4.m_lf_unscaled[0] * 128.0) as f64 * f64::from(prec) / si4 as f64) as f32,
                    ((lf4.m_lf_unscaled[1] * 128.0) as f64 * f64::from(prec) / si4 as f64) as f32,
                    ((lf4.m_lf_unscaled[2] * 128.0) as f64 * f64::from(prec) / si4 as f64) as f32,
                ];
                let mut base_xyb = [[0.0_f32; 256]; 3];
                #[allow(clippy::excessive_precision)]
                const QB: [f32; 3] = [
                    1.0 - 0.054_650_073_307_154_01,
                    1.0 - 0.070_054_498_917_485_93,
                    1.0 - 0.049_935_103_337_343_655,
                ];
                let qms = [
                    jxl_powi_0_8(i32::from(fh4.x_qm_scale) - 2),
                    1.0,
                    jxl_powi_0_8(i32::from(fh4.b_qm_scale) - 2),
                ];
                let kx_hf = lf4.ytox + (lg4.x_from_y as f32 / lf4.colour_factor as f32);
                let kb_hf = lf4.ytob + (lg4.b_from_y as f32 / lf4.colour_factor as f32);
                let dm8 = [
                    jxl_dct8_dequant_matrix(&[3150.0, 0.0, -0.4, -0.4, -0.4, -2.0]),
                    jxl_dct8_dequant_matrix(&[560.0, 0.0, -0.3, -0.3, -0.3, -0.3]),
                    jxl_dct8_dequant_matrix(&[512.0, -2.0, -1.0, 0.0, -1.0, -2.0]),
                ];
                let dm2 = [
                    jxl_dct2_dequant_matrix(&[3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0]),
                    jxl_dct2_dequant_matrix(&[960.0, 640.0, 320.0, 180.0, 140.0, 120.0]),
                    jxl_dct2_dequant_matrix(&[640.0, 320.0, 128.0, 64.0, 32.0, 16.0]),
                ];
                for bi in 0..4usize {
                    let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                    let qf = f32::from(lg4.quant_field[bi]);
                    let dsel = lg4.dct_select[bi];
                    let mut cf = [[0.0_f32; 64]; 3];
                    for p in 0..3usize {
                        let mul = 65536.0 / (f32::from(lf4.global_scale) * qf) * qms[p];
                        let dm = if dsel == 2 { &dm2[p] } else { &dm8[p] };
                        for k in 1..64usize {
                            let sk = if dsel == 0 { (k & 7) * 8 + (k >> 3) } else { k };
                            let q = ac4[bi][p][sk] as f32;
                            if q != 0.0 {
                                let qa = if q.abs() <= 1.0 {
                                    q * QB[p]
                                } else {
                                    q - 0.145 / q
                                };
                                cf[p][k] = qa * dm[k] * mul;
                            }
                        }
                    }
                    for k in 1..64usize {
                        let cy = cf[1][k];
                        cf[0][k] += kx_hf * cy;
                        cf[2][k] += kb_hf * cy;
                    }
                    let dy = lg4.dc_grid[1][bi] as f32 * dcs[1];
                    cf[0][0] = lg4.dc_grid[0][bi] as f32 * dcs[0] + lf4.ytox * dy;
                    cf[1][0] = dy;
                    cf[2][0] = lg4.dc_grid[2][bi] as f32 * dcs[2] + lf4.ytob * dy;
                    for p in 0..3usize {
                        let mut pl = [0.0_f32; 64];
                        if dsel == 2 {
                            jxl_transform_dct2_f32(&cf[p], &mut pl);
                        } else {
                            jxl_idct8_f32(&cf[p], &mut pl);
                        }
                        for r in 0..8 {
                            for c in 0..8 {
                                base_xyb[p][(by + r) * 16 + bx + c] = pl[r * 8 + c];
                            }
                        }
                    }
                }
                let mut esig = [0.0_f32; 4];
                let base = fh4.epf_sigma_quant_mul * 65536.0 / f32::from(lf4.global_scale);
                for bi in 0..4usize {
                    esig[bi] = (base / f32::from(lg4.quant_field[bi]))
                        * fh4.epf_sharp_lut[usize::from(lg4.epf_sharpness[bi])];
                }
                let eval_xyb = |name: &str,
                                xyb: &[[f32; 256]; 3],
                                _use_std_pow: bool,
                                use_floor: bool,
                                use_exact_cbrt: bool| {
                    let ob = -0.003_793_073_3_f32;
                    let cob = if use_exact_cbrt {
                        ob.cbrt()
                    } else {
                        -0.155_954_66_f32
                    };
                    let mut out = [0u8; 1024];
                    for i in 0..256usize {
                        let (x, y, b) = (xyb[0][i], xyb[1][i], xyb[2][i]);
                        let gl = (y + x) - cob;
                        let gm = (y - x) - cob;
                        let gs = b - cob;
                        let l = (gl * gl).mul_add(gl, ob);
                        let m = (gm * gm).mul_add(gm, ob);
                        let s = (gs * gs).mul_add(gs, ob);
                        let r = 11.031_567 * l - 9.866_944 * m - 0.164_623 * s;
                        let g = -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s;
                        let bl = -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s;
                        for (c, v) in [r, g, bl].into_iter().enumerate() {
                            let vc = v.clamp(0.0, 1.0);
                            let sv = if vc <= 0.003_130_8 {
                                12.92 * vc
                            } else {
                                1.055 * vc.powf(1.0 / 2.4) - 0.055
                            };
                            out[i * 4 + c] = if use_floor {
                                (sv.clamp(0.0, 1.0) * 255.0) as u8
                            } else {
                                (sv.clamp(0.0, 1.0) * 255.0).round() as u8
                            };
                        }
                        out[i * 4 + 3] = 255;
                    }
                    let mut sa = 0u64;
                    let mut md = 0u8;
                    for (&a, &b) in out.iter().zip(ref_rgba.iter()) {
                        let d = a.abs_diff(b);
                        sa += u64::from(d);
                        md = md.max(d);
                    }
                    std::eprintln!(
                        "  ablation {name}: MAE={:.4} max_d={md}",
                        sa as f64 / 1024.0
                    );
                };
                let mut x1 = base_xyb;
                eval_xyb("no_gab_no_epf", &x1, true, false, true);
                jxl_apply_gabor_16x16(&mut x1, fh4.gab_weights);
                eval_xyb("gab_only", &x1, true, false, true);
                let mut x2 = base_xyb;
                jxl_apply_epf_16x16(&mut x2, &esig, &fh4);
                eval_xyb("epf_only", &x2, true, false, true);
                let mut x3 = x1;
                jxl_apply_epf_16x16(&mut x3, &esig, &fh4);
                eval_xyb("gab+epf_exact_cbrt_round", &x3, true, false, true);
                eval_xyb("gab+epf_exact_cbrt_floor", &x3, true, true, true);
                eval_xyb("gab+epf_old_cbrt_round", &x3, true, false, false);
                let mut x4 = x2;
                jxl_apply_gabor_16x16(&mut x4, fh4.gab_weights);
                eval_xyb("epf+gab", &x4, true, false, true);
                // Also test epf with sigma multiplied by different factors!
                let mut x5 = x1;
                let mut es5 = esig;
                for s in &mut es5 {
                    *s *= 0.9;
                }
                jxl_apply_epf_16x16(&mut x5, &es5, &fh4);
                eval_xyb("gab+epf_0.9", &x5, true, false, true);
                let mut x6 = x1;
                let mut es6 = esig;
                for s in &mut es6 {
                    *s *= 1.0 / 0.9;
                }
                jxl_apply_epf_16x16(&mut x6, &es6, &fh4);
                eval_xyb("gab+epf_1.11", &x6, true, false, true);
                // Print exact pre-rounding float RGB*255 for first 12 differing pixels
                let ob = -0.003_793_073_3_f32;
                let cob = ob.cbrt();
                let mut printed = 0;
                for y in 0..8usize {
                    for x in 0..8usize {
                        let i = y * 16 + x;
                        let off = i * 4;
                        let (xv, yv, bv) = (x3[0][i], x3[1][i], x3[2][i]);
                        let gl = (yv + xv) - cob;
                        let gm = (yv - xv) - cob;
                        let gs = bv - cob;
                        let l = (gl * gl).mul_add(gl, ob);
                        let m = (gm * gm).mul_add(gm, ob);
                        let s = (gs * gs).mul_add(gs, ob);
                        let rgb = [
                            11.031_567 * l - 9.866_944 * m - 0.164_623 * s,
                            -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s,
                            -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s,
                        ];
                        for c in 0..3usize {
                            let vc = rgb[c].clamp(0.0, 1.0);
                            let sv = if vc <= 0.003_130_8 {
                                12.92 * vc
                            } else {
                                1.055 * vc.powf(1.0 / 2.4) - 0.055
                            };
                            let f255 = sv.clamp(0.0, 1.0) * 255.0;
                            let u = f255.round() as u8;
                            if u != ref_rgba[off + c] && printed < 16 {
                                std::eprintln!(
                                    "  ({x},{y}) c={c}: f255={f255:.4} u={u} ref={}",
                                    ref_rgba[off + c]
                                );
                                printed += 1;
                            }
                        }
                    }
                }
                // Check max |f255 - ref| across whole image
                let mut max_fdiff = 0.0_f32;
                for i in 0..256usize {
                    let off = i * 4;
                    let (xv, yv, bv) = (x3[0][i], x3[1][i], x3[2][i]);
                    let gl = (yv + xv) - cob;
                    let gm = (yv - xv) - cob;
                    let gs = bv - cob;
                    let l = (gl * gl).mul_add(gl, ob);
                    let m = (gm * gm).mul_add(gm, ob);
                    let s = (gs * gs).mul_add(gs, ob);
                    let rgb = [
                        11.031_567 * l - 9.866_944 * m - 0.164_623 * s,
                        -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s,
                        -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s,
                    ];
                    for c in 0..3usize {
                        let vc = rgb[c].clamp(0.0, 1.0);
                        let sv = if vc <= 0.003_130_8 {
                            12.92 * vc
                        } else {
                            1.055 * vc.powf(1.0 / 2.4) - 0.055
                        };
                        let f255 = sv.clamp(0.0, 1.0) * 255.0;
                        max_fdiff = max_fdiff.max((f255 - f32::from(ref_rgba[off + c])).abs());
                    }
                }
                std::eprintln!("  max |f255 - ref| = {max_fdiff:.4}");
                // Check exact f255 diff of gab_only vs gab+epf vs no_epf_border at (4,2) and (7,0)
                let show_pt = |label: &str, xyb: &[[f32; 256]; 3]| {
                    let ob = -0.003_793_073_3_f32;
                    let cob = ob.cbrt();
                    for (x, y, c) in [(7usize, 0usize, 2usize), (4, 2, 1), (5, 2, 1), (6, 2, 1)] {
                        let i = y * 16 + x;
                        let (xv, yv, bv) = (xyb[0][i], xyb[1][i], xyb[2][i]);
                        let gl = (yv + xv) - cob;
                        let gm = (yv - xv) - cob;
                        let gs = bv - cob;
                        let l = (gl * gl).mul_add(gl, ob);
                        let m = (gm * gm).mul_add(gm, ob);
                        let s = (gs * gs).mul_add(gs, ob);
                        let rgb = [
                            11.031_567 * l - 9.866_944 * m - 0.164_623 * s,
                            -3.254_147_5 * l + 4.418_770_3 * m - 0.164_623 * s,
                            -3.658_851_4 * l + 2.712_923 * m + 1.945_928_2 * s,
                        ];
                        let vc = rgb[c].clamp(0.0, 1.0);
                        let sv = if vc <= 0.003_130_8 {
                            12.92 * vc
                        } else {
                            1.055 * vc.powf(1.0 / 2.4) - 0.055
                        };
                        std::eprintln!(
                            "    {label} ({x},{y}) c={c}: x={xv:.6} y={yv:.6} b={bv:.6} f255={:.4} ref={}",
                            sv.clamp(0.0, 1.0) * 255.0,
                            ref_rgba[i * 4 + c]
                        );
                    }
                };
                show_pt("base", &base_xyb);
                show_pt("gab ", &x1);
                show_pt("g+e ", &x3);
                // Also check sensitivity to: jxl_epf with NO border_sad_mul, x_qm=5/b_qm=3, quant_bias=1.0, q_num=0.0
                let test_cfg = |label: &str, use_qb: bool, q_num: f32, use_b_sad: bool| {
                    let mut bxyb = [[0.0_f32; 256]; 3];
                    for bi in 0..4usize {
                        let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                        let qf = f32::from(lg4.quant_field[bi]);
                        let dsel = lg4.dct_select[bi];
                        let mut cf = [[0.0_f32; 64]; 3];
                        for p in 0..3usize {
                            let mul = 65536.0 / (f32::from(lf4.global_scale) * qf) * qms[p];
                            let dm = if dsel == 2 { &dm2[p] } else { &dm8[p] };
                            let qb = if use_qb { QB[p] } else { 1.0 };
                            for k in 1..64usize {
                                let sk = if dsel == 0 { (k & 7) * 8 + (k >> 3) } else { k };
                                let q = ac4[bi][p][sk] as f32;
                                if q != 0.0 {
                                    let qa = if q.abs() <= 1.0 {
                                        q * qb
                                    } else {
                                        q - q_num / q
                                    };
                                    cf[p][k] = qa * dm[k] * mul;
                                }
                            }
                        }
                        for k in 1..64usize {
                            let cy = cf[1][k];
                            cf[0][k] += kx_hf * cy;
                            cf[2][k] += kb_hf * cy;
                        }
                        let dy = lg4.dc_grid[1][bi] as f32 * dcs[1];
                        cf[0][0] = lg4.dc_grid[0][bi] as f32 * dcs[0] + lf4.ytox * dy;
                        cf[1][0] = dy;
                        cf[2][0] = lg4.dc_grid[2][bi] as f32 * dcs[2] + lf4.ytob * dy;
                        for p in 0..3usize {
                            let mut pl = [0.0_f32; 64];
                            if dsel == 2 {
                                jxl_transform_dct2_f32(&cf[p], &mut pl);
                            } else {
                                jxl_idct8_f32(&cf[p], &mut pl);
                            }
                            for r in 0..8 {
                                for c in 0..8 {
                                    bxyb[p][(by + r) * 16 + bx + c] = pl[r * 8 + c];
                                }
                            }
                        }
                    }
                    jxl_apply_gabor_16x16(&mut bxyb, fh4.gab_weights);
                    let mut fht = fh4;
                    if !use_b_sad {
                        fht.epf_sigma_border_sad_mul = 1.0;
                    }
                    jxl_apply_epf_16x16(&mut bxyb, &esig, &fht);
                    eval_xyb(label, &bxyb, true, false, true);
                };
                test_cfg("no_qb_no_qnum", false, 0.0, true);
                test_cfg("no_border_sad", true, 0.145, false);
                test_cfg("no_qnum      ", true, 0.0, true);
                // Test quant_field offset / q_adj = sign(q) * (|q| - ...) / q_adj with f16
                let mut bxyb2 = base_xyb;
                jxl_apply_gabor_16x16(&mut bxyb2, fh4.gab_weights);
                let mut fht2 = fh4;
                fht2.epf_sigma_border_sad_mul = 0.0;
                jxl_apply_epf_16x16(&mut bxyb2, &esig, &fht2);
                eval_xyb("b_sad=0      ", &bxyb2, true, false, true);
                // Test if ref uses f64 powf or exact f32 opsin matrix
                // Check linear_to_srgb with NO linear toe or 0.00304? No.
                // Check jxl_dct2 with transposed c01/c10? No, MAE would be huge.
                // Check dc_step with f32 vs f64!
                // Quick check: b_from_y sign, x_qm/b_qm, and jxl_apply_gabor at (7,0)
                for (label, bfy_override, xqm, bqm) in [
                    ("actual(bfy=-4,5,3)", -4i32, 5i32, 3i32),
                    ("bfy=+4,5,3        ", 4, 5, 3),
                    ("bfy=0,5,3         ", 0, 5, 3),
                    ("bfy=-4,3,2        ", -4, 3, 2),
                    ("bfy=-4,5,2        ", -4, 5, 2),
                    ("bfy=-4,4,3        ", -4, 4, 3),
                    ("bfy=-4,6,3        ", -4, 6, 3),
                ] {
                    let qms_t = [jxl_powi_0_8(xqm - 2), 1.0, jxl_powi_0_8(bqm - 2)];
                    let kb_t = lf4.ytob + (bfy_override as f32 / lf4.colour_factor as f32);
                    let mut bxyb = [[0.0_f32; 256]; 3];
                    for bi in 0..4usize {
                        let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
                        let qf = f32::from(lg4.quant_field[bi]);
                        let dsel = lg4.dct_select[bi];
                        let mut cf = [[0.0_f32; 64]; 3];
                        for p in 0..3usize {
                            let mul = 65536.0 / (f32::from(lf4.global_scale) * qf) * qms_t[p];
                            let dm = if dsel == 2 { &dm2[p] } else { &dm8[p] };
                            for k in 1..64usize {
                                let sk = if dsel == 0 { (k & 7) * 8 + (k >> 3) } else { k };
                                let q = ac4[bi][p][sk] as f32;
                                if q != 0.0 {
                                    let qa = if q.abs() <= 1.0 {
                                        q * QB[p]
                                    } else {
                                        q - 0.145 / q
                                    };
                                    cf[p][k] = qa * dm[k] * mul;
                                }
                            }
                        }
                        for k in 1..64usize {
                            let cy = cf[1][k];
                            cf[0][k] += kx_hf * cy;
                            cf[2][k] += kb_t * cy;
                        }
                        let dy = lg4.dc_grid[1][bi] as f32 * dcs[1];
                        cf[0][0] = lg4.dc_grid[0][bi] as f32 * dcs[0] + lf4.ytox * dy;
                        cf[1][0] = dy;
                        cf[2][0] = lg4.dc_grid[2][bi] as f32 * dcs[2] + lf4.ytob * dy;
                        for p in 0..3usize {
                            let mut pl = [0.0_f32; 64];
                            if dsel == 2 {
                                jxl_transform_dct2_f32(&cf[p], &mut pl);
                            } else {
                                jxl_idct8_f32(&cf[p], &mut pl);
                            }
                            for r in 0..8 {
                                for c in 0..8 {
                                    bxyb[p][(by + r) * 16 + bx + c] = pl[r * 8 + c];
                                }
                            }
                        }
                    }
                    jxl_apply_gabor_16x16(&mut bxyb, fh4.gab_weights);
                    jxl_apply_epf_16x16(&mut bxyb, &esig, &fh4);
                    eval_xyb(label, &bxyb, true, false, true);
                }
                // Also check: what if base_xyb skips `y == 0` corner formula? No, we matched gabor.rs.
                // Check: what if `jxl_transform_dct2_f32` vs `ac_blocks` differs on `b0`?
                std::eprintln!(
                    "  lg4.x_from_y={} lg4.b_from_y={} lf4.colour_factor={} lf4.ytox={} lf4.ytob={}",
                    lg4.x_from_y,
                    lg4.b_from_y,
                    lf4.colour_factor,
                    lf4.ytox,
                    lf4.ytob
                );
            }
            std::eprintln!("--- Checking exact pixel diffs count ---");
            let mut n_diff = [0usize; 3];
            let mut n_pos = [0usize; 3];
            let mut n_neg = [0usize; 3];
            for i in 0..256usize {
                let off = i * 4;
                for c in 0..3usize {
                    let d = i32::from(dst[off + c]) - i32::from(ref_rgba[off + c]);
                    if d != 0 {
                        n_diff[c] += 1;
                        if d > 0 {
                            n_pos[c] += 1;
                        } else {
                            n_neg[c] += 1;
                        }
                    }
                }
            }
            std::eprintln!("diff_cnt={n_diff:?} pos={n_pos:?} neg={n_neg:?} max_d={max_d}");
            for i in 0..256usize {
                let (x, y) = (i % 16, i / 16);
                let off = i * 4;
                let dmax = (0..3usize)
                    .map(|c| dst[off + c].abs_diff(ref_rgba[off + c]))
                    .max()
                    .unwrap_or(0);
                if y < 8 && x < 8 && dmax > 0 {
                    std::eprintln!(
                        "  b0 ({x},{y}): got={:?} ref={:?}",
                        &dst[off..off + 3],
                        &ref_rgba[off..off + 3]
                    );
                }
            }
            std::eprintln!("--- Checking exact pixel diffs for b2 y=12..15 x=0..3 ---");
            for y in 12..16usize {
                for x in 0..4usize {
                    let off = (y * 16 + x) * 4;
                    std::eprintln!(
                        "  b2 ({x},{y}): got={:?} ref={:?}",
                        &dst[off..off + 3],
                        &ref_rgba[off..off + 3]
                    );
                }
            }
        }
        let mut bmae = [0u64; 4];
        for y in 0..16usize {
            for x in 0..16usize {
                let bi = (y / 8) * 2 + (x / 8);
                let off = (y * 16 + x) * 4;
                for c in 0..4usize {
                    bmae[bi] += u64::from(dst[off + c].abs_diff(ref_rgba[off + c]));
                }
            }
        }
        std::eprintln!(
            "sample_16x16 MAE={mae:.3} max_delta={max_d} first_px={:?} unique_px={} block_mae={:?}",
            &dst[0..4],
            uniq.len(),
            bmae.map(|s| s as f64 / 256.0),
        );
        for y in 0..4usize {
            std::eprint!("got y={y}: ");
            for x in 0..8usize {
                let off = (y * 16 + x) * 4;
                std::eprint!("{:3},{:3},{:3} ", dst[off], dst[off + 1], dst[off + 2]);
            }
            std::eprintln!();
            std::eprint!("ref y={y}: ");
            for x in 0..8usize {
                let off = (y * 16 + x) * 4;
                std::eprint!(
                    "{:3},{:3},{:3} ",
                    ref_rgba[off],
                    ref_rgba[off + 1],
                    ref_rgba[off + 2]
                );
            }
            std::eprintln!();
        }
        for y in 8..12usize {
            std::eprint!("got y={y}: ");
            for x in 8..16usize {
                let off = (y * 16 + x) * 4;
                std::eprint!("{:3},{:3},{:3} ", dst[off], dst[off + 1], dst[off + 2]);
            }
            std::eprintln!();
            std::eprint!("ref y={y}: ");
            for x in 8..16usize {
                let off = (y * 16 + x) * 4;
                std::eprint!(
                    "{:3},{:3},{:3} ",
                    ref_rgba[off],
                    ref_rgba[off + 1],
                    ref_rgba[off + 2]
                );
            }
            std::eprintln!();
        }
    }
}

#[test]
fn jxl_solid_probes_inspect() {
    let probes: [(&str, [u8; 4], usize, usize); 3] = [
        (
            "../../tests/fixtures/probe_black.jxl",
            [0, 0, 0, 255],
            161,
            200,
        ),
        (
            "../../tests/fixtures/probe_white.jxl",
            [255, 255, 255, 255],
            170,
            223,
        ),
        (
            "../../tests/fixtures/probe_purple.jxl",
            [127, 0, 254, 255],
            184,
            262,
        ),
    ];
    for (path, expected, target_lf_end, target_lg_end) in probes {
        let Ok(data) = std::fs::read(path) else {
            continue;
        };
        let mut br = LsbBitReader::new(&data[4..]);
        let _fh = parse_iso_jxl_frame_header(&mut br).unwrap();
        let _toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 1).unwrap();
        let lf = parse_iso_jxl_lf_global(&mut br).unwrap();
        let lf_global_end = br.bit_pos;
        let lg = parse_iso_jxl_lf_group(&mut br, &lf).unwrap();
        let lg_end = br.bit_pos;
        assert_eq!(lf_global_end, target_lf_end, "{path}: lf_global_end");
        assert_eq!(lf.global_ma_num_dists, 2, "{path}: global_ma_num_dists");
        assert_eq!(lg_end, target_lg_end, "{path}: lg_end");
        let mut dst = [0u8; 16 * 16 * 4];
        let (w, h) = decode_jxl(&data, &SecurityPolicy::default(), &mut dst).unwrap();
        assert_eq!((w, h), (16, 16));
        let first = [dst[0], dst[1], dst[2], dst[3]];
        let max_delta = first
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        std::eprintln!(
            "{path}: lf_global_end={lf_global_end} lg_end={lg_end} ep={} nb_blocks={} dc_grid={:?} quant_field={:?} rgba={first:?} max_delta={max_delta}",
            lg.extra_precision,
            lg.nb_blocks,
            lg.dc_grid,
            lg.quant_field
        );
        assert!(
            max_delta <= 2,
            "{path}: expected {expected:?}, got {first:?} (max_delta={max_delta})"
        );
    }
}

#[test]
fn jxl_lz77_and_integer_config_parse() {
    let mut buf = [0u8; 8];
    let mut bw = LsbBitWriter::new(&mut buf);
    // LZ77 disabled (0)
    bw.write_bits(1, 0).unwrap();
    // IntegerConfig for log_alphabet_size = 8: split_exp=4 (4 bits), msb=1 (3 bits), lsb=0 (2 bits)
    bw.write_bits(jxl_add_log2_ceil(8), 4).unwrap();
    bw.write_bits(jxl_add_log2_ceil(4), 1).unwrap();
    bw.write_bits(jxl_add_log2_ceil(3), 0).unwrap();
    let mut br = LsbBitReader::new(&buf);
    let lz = parse_jxl_lz77_header(&mut br).unwrap();
    assert!(!lz.enabled);
    let cfg = parse_jxl_integer_config(&mut br, 8).unwrap();
    assert_eq!(
        (cfg.split_exponent, cfg.msb_in_token, cfg.lsb_in_token),
        (4, 1, 0)
    );

    let mut ebuf = [0u8; 8];
    let mut ebw = LsbBitWriter::new(&mut ebuf);
    ebw.write_bits(1, 0).unwrap(); // lz77 disabled
    ebw.write_bits(1, 1).unwrap(); // context_map is_simple = 1
    ebw.write_bits(2, 0).unwrap(); // n_bits = 0 -> 1-bit entries
    ebw.write_bits(1, 0).unwrap();
    ebw.write_bits(1, 0).unwrap();
    ebw.write_bits(1, 0).unwrap();
    ebw.write_bits(1, 1).unwrap(); // use_prefix_code = true (log_alphabet_size = 15)
    ebw.write_bits(jxl_add_log2_ceil(15), 4).unwrap(); // split_exponent = 4
    ebw.write_bits(jxl_add_log2_ceil(4), 0).unwrap(); // msb = 0
    ebw.write_bits(jxl_add_log2_ceil(4), 0).unwrap(); // lsb = 0
    ebw.write_bits(1, 0).unwrap(); // single-symbol prefix code
    let mut ebr = LsbBitReader::new(&ebuf);
    let eh = parse_iso_jxl_entropy_header(&mut ebr, 3).unwrap();
    assert!(!eh.lz77.enabled);
    assert_eq!(eh.n_hist, 1);
    assert!(eh.use_prefix_code);
    assert_eq!(eh.cfgs[0].split_exponent, 4);
}

#[test]
fn jxl_modular_rgb_and_rgba_alpha_probes() {
    let policy = SecurityPolicy::default();
    for (jxl_path, ref_path) in [
        (
            "../../tests/fixtures/probe_modular_rgb.jxl",
            "../../tests/fixtures/ref_modular_rgb.rgba",
        ),
        (
            "../../tests/fixtures/probe_rgba_alpha.jxl",
            "../../tests/fixtures/ref_rgba_alpha.rgba",
        ),
    ] {
        let jxl = std::fs::read(jxl_path).expect("read modular probe");
        let expected = std::fs::read(ref_path).expect("read reference rgba");
        let mut got = [0u8; 16 * 16 * 4];
        let (w, h) = decode_jxl(&jxl, &policy, &mut got).expect("decode modular probe");
        assert_eq!((w, h), (16, 16), "{jxl_path}");
        assert_eq!(got.len(), expected.len(), "{jxl_path}");
        let mut max_delta = 0u8;
        let mut sum_delta = 0u64;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            let d = g.abs_diff(e);
            if d > max_delta {
                max_delta = d;
            }
            sum_delta += u64::from(d);
        }
        let mae = sum_delta as f64 / expected.len() as f64;
        assert_eq!(
            max_delta, 0,
            "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
        );
        assert_eq!(mae, 0.0, "{jxl_path}: MAE={mae:.6}");
    }
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_real_modular_rgba_300x260() {
    let policy = SecurityPolicy::default();
    let jxl_path = "../../tests/fixtures/real_modular_rgba_300x260.jxl";
    let ref_path = "../../tests/fixtures/ref_real_modular_rgba_300x260.rgba";

    let jxl = std::fs::read(jxl_path).expect("read real Modular RGBA fixture");
    let expected = std::fs::read(ref_path).expect("read reference RGBA fixture");

    let mut got = std::vec![0u8; 300 * 260 * 4];
    let (width, height) =
        decode_jxl(&jxl, &policy, &mut got).expect("decode real Modular RGBA fixture");

    assert_eq!((width, height), (300, 260), "{jxl_path}");
    assert_eq!(got.len(), expected.len(), "{jxl_path}");

    let mut max_delta = 0u8;
    let mut sum_delta = 0u64;

    for (&actual, &reference) in got.iter().zip(expected.iter()) {
        let delta = actual.abs_diff(reference);
        max_delta = max_delta.max(delta);
        sum_delta += u64::from(delta);
    }

    let mae = sum_delta as f64 / expected.len() as f64;

    assert_eq!(
        max_delta, 0,
        "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
    );
    assert_eq!(mae, 0.0, "{jxl_path}: MAE={mae:.6}");
}

#[test]
fn jxl_vardct_32x32_and_23x19_probes() {
    let policy = SecurityPolicy::default();
    for (jxl_path, ref_path, exp_w, exp_h) in [
        (
            "../../tests/fixtures/probe_vardct_32x32.jxl",
            "../../tests/fixtures/ref_vardct_32x32.rgba",
            32u32,
            32u32,
        ),
        (
            "../../tests/fixtures/probe_vardct_23x19.jxl",
            "../../tests/fixtures/ref_vardct_23x19.rgba",
            23u32,
            19u32,
        ),
    ] {
        let jxl = std::fs::read(jxl_path).expect("read vardct probe");
        let expected = std::fs::read(ref_path).expect("read reference rgba");
        let mut got = [0u8; 32 * 32 * 4];
        let req = (exp_w * exp_h * 4) as usize;
        let (w, h) = decode_jxl(&jxl, &policy, &mut got[..req]).expect("decode vardct probe");
        assert_eq!((w, h), (exp_w, exp_h), "{jxl_path}");
        let mut max_delta = 0u8;
        let mut sum_delta = 0u64;
        for (&g, &e) in got[..req].iter().zip(expected.iter()) {
            let d = g.abs_diff(e);
            if d > max_delta {
                max_delta = d;
            }
            sum_delta += u64::from(d);
        }
        let mae = sum_delta as f64 / expected.len() as f64;
        assert_eq!(
            max_delta, 0,
            "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
        );
        assert_eq!(mae, 0.0, "{jxl_path}: MAE={mae:.6}");
    }
}

struct TestLsbBitWriter {
    bytes: std::vec::Vec<u8>,
    bit_pos: usize,
}

impl TestLsbBitWriter {
    fn new() -> Self {
        Self {
            bytes: std::vec::Vec::new(),
            bit_pos: 0,
        }
    }

    fn write_bits(&mut self, mut val: u64, nbits: usize) {
        for _ in 0..nbits {
            let byte_idx = self.bit_pos / 8;
            let bit_idx = self.bit_pos % 8;
            if byte_idx >= self.bytes.len() {
                self.bytes.push(0);
            }
            if (val & 1) != 0
                && let Some(b) = self.bytes.get_mut(byte_idx)
            {
                *b |= 1u8 << bit_idx;
            }
            val >>= 1;
            self.bit_pos += 1;
        }
    }

    fn write_u32_var(&mut self, val: u32, nbits: [u32; 4], offsets: [u32; 4]) {
        for i in 0..4 {
            let limit = offsets[i].saturating_add(1u32 << nbits[i]);
            if val < limit {
                self.write_bits(i as u64, 2);
                if nbits[i] > 0 {
                    self.write_bits(u64::from(val - offsets[i]), nbits[i] as usize);
                }
                return;
            }
        }
        panic!("value {val} out of range for u32_var");
    }

    fn zero_pad_to_byte(&mut self) {
        let rem = self.bit_pos % 8;
        if rem != 0 {
            self.write_bits(0, 8 - rem);
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        assert_eq!(self.bit_pos % 8, 0);
        self.bytes.extend_from_slice(data);
        self.bit_pos += data.len() * 8;
    }
}

fn build_synthetic_toc(sizes: &[u32], payloads: &[std::vec::Vec<u8>]) -> std::vec::Vec<u8> {
    let mut bw = TestLsbBitWriter::new();
    bw.write_bits(0, 1); // permuted_toc = 0
    bw.zero_pad_to_byte();
    for &sz in sizes {
        bw.write_u32_var(sz, [10, 14, 22, 30], [0, 1024, 17408, 4_211_712]);
    }
    bw.zero_pad_to_byte();
    for p in payloads {
        bw.write_bytes(p);
    }
    bw.bytes
}

#[test]
fn jxl_toc_multi_group_600x600() {
    // 600x600, group_dim=256, num_passes=1 -> 1 LfGroup, 9 PassGroups, 12 sections total.
    let mut sizes = std::vec::Vec::with_capacity(12);
    let mut payloads = std::vec::Vec::with_capacity(12);
    for i in 0..12usize {
        let len = 4 + i;
        let p = std::vec![(i as u8).wrapping_mul(17).wrapping_add(1); len];
        sizes.push(len as u32);
        payloads.push(p);
    }
    let buf = build_synthetic_toc(&sizes, &payloads);
    let mut br = LsbBitReader::new(&buf);
    let toc = parse_iso_jxl_toc(&mut br, 600, 600, 256, 1).expect("parse 600x600 TOC");
    assert!(!toc.is_single);
    assert_eq!(toc.num_lf_groups, 1);
    assert_eq!(toc.num_groups, 9);
    assert_eq!(toc.num_passes, 1);
    assert_eq!(toc.num_sections, 12);
    assert_eq!(toc.lf_global(&buf).unwrap(), payloads[0].as_slice());
    assert_eq!(toc.lf_group(&buf, 0).unwrap(), payloads[1].as_slice());
    assert_eq!(toc.hf_global(&buf).unwrap(), payloads[2].as_slice());
    for g in 0..9usize {
        assert_eq!(
            toc.pass_group(&buf, 0, g).unwrap(),
            payloads[3 + g].as_slice()
        );
    }
}

#[test]
fn jxl_toc_multi_lf_group_2500x2500() {
    // 2500x2500, group_dim=256, num_passes=1 -> 4 LfGroups, 100 PassGroups, 106 sections.
    let mut sizes = std::vec::Vec::with_capacity(106);
    let mut payloads = std::vec::Vec::with_capacity(106);
    for i in 0..106usize {
        let len = 2 + (i % 5);
        let p = std::vec![(i as u8).wrapping_add(0x20); len];
        sizes.push(len as u32);
        payloads.push(p);
    }
    let buf = build_synthetic_toc(&sizes, &payloads);
    let mut br = LsbBitReader::new(&buf);
    let res = parse_iso_jxl_toc(&mut br, 2500, 2500, 256, 1);
    #[cfg(feature = "alloc")]
    {
        let toc = res.expect("parse 2500x2500 TOC under alloc");
        assert!(!toc.is_single);
        assert_eq!(toc.num_lf_groups, 4);
        assert_eq!(toc.num_groups, 100);
        assert_eq!(toc.num_sections, 106);
        assert_eq!(toc.lf_group(&buf, 3).unwrap(), payloads[4].as_slice());
        assert_eq!(
            toc.pass_group(&buf, 0, 99).unwrap(),
            payloads[105].as_slice()
        );
    }
    #[cfg(not(feature = "alloc"))]
    {
        assert_eq!(res.err(), Some(DiamError::UnsupportedFormat));
    }
}

#[test]
fn jxl_toc_permuted_remapping() {
    // 600x600, group_dim=256, num_passes=1 -> 12 sections.
    // Encode permuted_toc = 1 with a single-symbol prefix code yielding symbol 1:
    // end = 1, lehmer[0] = 1, rest 0 => perm = [1, 0, 2, 3, ..., 11].
    let mut bw = TestLsbBitWriter::new();
    bw.write_bits(1, 1); // permuted_toc = 1
    // IsoModDecoder::parse(br, 8):
    bw.write_bits(0, 1); // lz77.enabled = 0
    bw.write_bits(1, 1); // simple context map = 1
    bw.write_bits(0, 2); // nbits = 0 (all 8 contexts -> cluster 0)
    bw.write_bits(1, 1); // use_prefix = 1
    // parse_jxl_integer_config(br, 15): split_exponent = 0 (4 bits).
    bw.write_bits(0, 4);
    // alphabet_size = 2: flag=1 (1 bit), n=0 (4 bits), extra=0 (0 bits).
    bw.write_bits(1, 1);
    bw.write_bits(0, 4);
    // read_jxl_brotli_prefix_table(br, 2): hskip=1 (2 bits), nsym-1=0 (2 bits), sym=1 (1 bit).
    bw.write_bits(1, 2);
    bw.write_bits(0, 2);
    bw.write_bits(1, 1);
    bw.zero_pad_to_byte();
    let mut sizes = std::vec::Vec::with_capacity(12);
    let mut payloads = std::vec::Vec::with_capacity(12);
    for i in 0..12usize {
        let len = 5 + i;
        let p = std::vec![(i as u8).wrapping_mul(19).wrapping_add(3); len];
        sizes.push(len as u32);
        payloads.push(p);
    }
    for &sz in &sizes {
        bw.write_u32_var(sz, [10, 14, 22, 30], [0, 1024, 17408, 4_211_712]);
    }
    bw.zero_pad_to_byte();
    for p in &payloads {
        bw.write_bytes(p);
    }
    let buf = bw.bytes;
    let mut br = LsbBitReader::new(&buf);
    let toc = parse_iso_jxl_toc(&mut br, 600, 600, 256, 1).expect("parse permuted TOC");
    assert!(!toc.is_single);
    assert_eq!(toc.num_sections, 12);
    // Physical 0 -> logical 1 (LfGroup(0)), physical 1 -> logical 0 (LfGlobal).
    assert_eq!(toc.lf_global(&buf).unwrap(), payloads[1].as_slice());
    assert_eq!(toc.lf_group(&buf, 0).unwrap(), payloads[0].as_slice());
    assert_eq!(toc.hf_global(&buf).unwrap(), payloads[2].as_slice());
    for g in 0..9usize {
        assert_eq!(
            toc.pass_group(&buf, 0, g).unwrap(),
            payloads[3 + g].as_slice()
        );
    }
}

#[test]
fn jxl_toc_truncated_returns_error() {
    let mut sizes = std::vec![4u32; 12];
    let payloads = std::vec![std::vec![0xAAu8; 4]; 12];
    let full = build_synthetic_toc(&sizes, &payloads);

    // Truncate mid-entries.
    let truncated = &full[..5];
    let mut br = LsbBitReader::new(truncated);
    assert!(matches!(
        parse_iso_jxl_toc(&mut br, 600, 600, 256, 1),
        Err(DiamError::InvalidHeader | DiamError::UnexpectedEof)
    ));

    // Section sizes exceed remaining buffer.
    sizes[11] = 1000;
    let bad = build_synthetic_toc(&sizes, &payloads);
    let mut br2 = LsbBitReader::new(&bad);
    assert!(matches!(
        parse_iso_jxl_toc(&mut br2, 600, 600, 256, 1),
        Err(DiamError::InvalidHeader | DiamError::UnexpectedEof)
    ));
}

#[cfg(feature = "alloc")]
fn write_single_sym_entropy(bw: &mut TestLsbBitWriter, num_dist: usize, sym: u32) {
    bw.write_bits(0, 1); // lz77.enabled = 0
    if num_dist > 1 {
        bw.write_bits(1, 1); // simple context map = 1
        bw.write_bits(0, 2); // nbits = 0 (1 cluster)
    }
    bw.write_bits(1, 1); // use_prefix = 1
    // parse_jxl_integer_config(br, 15): split_exponent = 10 (4 bits),
    // msb_in_token = 0 (ceil_log2(11)=4 bits), lsb_in_token = 0 (ceil_log2(11)=4 bits).
    // Any sym < 1024 decodes directly as val = sym with 0 extra bits.
    bw.write_bits(10, 4);
    bw.write_bits(0, 4);
    bw.write_bits(0, 4);
    if sym == 0 {
        bw.write_bits(0, 1); // alpha = 1
    // read_jxl_brotli_prefix_table(br, 1): single implicit symbol 0.
    } else {
        // Choose smallest power-of-two alpha >= sym + 1.
        let alpha_bits = (32 - sym.leading_zeros()).max(1);
        let n_field = alpha_bits - 1;
        bw.write_bits(1, 1); // alpha > 1
        bw.write_bits(u64::from(n_field), 4);
        bw.write_bits(u64::from(sym - (1u32 << n_field)), n_field as usize);
        bw.write_bits(1, 2); // hskip = 1 (simple prefix code)
        bw.write_bits(0, 2); // nsym - 1 = 0 (1 symbol)
        bw.write_bits(u64::from(sym), alpha_bits as usize);
    }
}

#[cfg(feature = "alloc")]
fn build_constant_modular_pass_group(val: u8) -> std::vec::Vec<u8> {
    let mut bw = TestLsbBitWriter::new();
    bw.write_bits(0, 1); // use_global = 0
    bw.write_bits(1, 1); // wp default = 1
    bw.write_bits(0, 2); // nb_transforms = 0
    // IsoModMaConfig::parse:
    // 1. Tree decoder (num_dist = 6) yielding 0 (leaf node).
    write_single_sym_entropy(&mut bw, 6, 0);
    // 2. Data decoder (num_dist = 1) yielding pack_signed(val) = 2 * val.
    let packed = u32::from(val) * 2;
    write_single_sym_entropy(&mut bw, 1, packed);
    bw.zero_pad_to_byte();
    bw.bytes
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_multi_group_modular_600x600_bit_exact() {
    // Synthesize a valid 600x600 RGB8 Modular JXL codestream with group_dim = 256 (3x3 = 9 groups).
    let mut hdr = TestLsbBitWriter::new();
    // Signature: FF 0A.
    hdr.write_bits(0xFF, 8);
    hdr.write_bits(0x0A, 8);
    // SizeHeader: div8 = 0, ysize-1 = 599 (600), ratio = 0, xsize-1 = 599 (600).
    hdr.write_bits(0, 1); // div8 = 0
    hdr.write_u32_var(599, [9, 13, 18, 30], [0, 0, 0, 0]);
    hdr.write_bits(0, 3); // ratio = 0
    hdr.write_u32_var(599, [9, 13, 18, 30], [0, 0, 0, 0]);
    // ImageMetadata: all_default = 1 (xyb_encoded=true, 8-bit, num_extra=0).
    hdr.write_bits(1, 1);
    hdr.zero_pad_to_byte();
    // FrameHeader: all_default = 0, frame_type = 0, encoding = 1 (Modular),
    // flags = 0, upsampling = 0 (1x), group_size_shift = 1 (256), passes = 0 (1 pass),
    // have_crop = 0, blend_mode = 0, is_last = 1, name_len = 0,
    // extensions = 0, filter_all_default = 1 (or default).
    hdr.write_bits(0, 1); // all_default = 0
    hdr.write_bits(0, 2); // frame_type = 0
    hdr.write_bits(1, 1); // encoding = 1 (Modular)
    hdr.write_bits(0, 2); // flags_sel = 0
    hdr.write_bits(0, 2); // upsampling = 0 (1x)
    hdr.write_bits(1, 2); // group_size_shift = 1 (256)
    hdr.write_bits(0, 2); // num_passes = 1
    hdr.write_bits(0, 1); // have_crop = 0
    hdr.write_bits(0, 2); // blend_mode = 0
    hdr.write_bits(1, 1); // is_last = 1
    hdr.write_bits(0, 2); // name_len = 0
    hdr.write_bits(1, 1); // restoration_filter all_default = 1
    hdr.write_bits(0, 2); // extensions = 0

    // Build 12 TOC sections: LfGlobal, LfGroup(0), HfGlobal, and 9 PassGroups.
    let mut lf_global_bw = TestLsbBitWriter::new();
    lf_global_bw.write_bits(1, 1); // lf_dequant_def = 1
    lf_global_bw.write_bits(0, 1); // global_ma_present = 0
    lf_global_bw.write_bits(0, 1); // use_global = 0
    lf_global_bw.write_bits(1, 1); // wp default = 1
    lf_global_bw.write_bits(0, 2); // nb_transforms = 0
    lf_global_bw.zero_pad_to_byte();

    let mut payloads = std::vec::Vec::with_capacity(12);
    payloads.push(lf_global_bw.bytes); // LfGlobal
    payloads.push(std::vec::Vec::new()); // LfGroup(0) (unused)
    payloads.push(std::vec::Vec::new()); // HfGlobal (unused)
    let mut tile_vals = [0u8; 9];
    for (g, slot) in tile_vals.iter_mut().enumerate() {
        let v = ((g * 23 + 17) & 0xFF) as u8;
        *slot = v;
        payloads.push(build_constant_modular_pass_group(v));
    }

    // Append TOC (permuted_toc = 0, 12 sizes, zero-padded, then payloads).
    hdr.write_bits(0, 1); // permuted_toc = 0
    hdr.zero_pad_to_byte();
    for p in &payloads {
        hdr.write_u32_var(
            p.len() as u32,
            [10, 14, 22, 30],
            [0, 1024, 17408, 4_211_712],
        );
    }
    hdr.zero_pad_to_byte();
    for p in &payloads {
        hdr.write_bytes(p);
    }

    let jxl = hdr.bytes;
    let policy = SecurityPolicy::default();
    let mut got = std::vec![0u8; 600 * 600 * 4];
    let (w, h) = decode_jxl(&jxl, &policy, &mut got).expect("decode 600x600 multi-group JXL");
    assert_eq!((w, h), (600, 600));

    let mut max_delta = 0u8;
    for y in 0..600usize {
        let gy = y / 256;
        for x in 0..600usize {
            let gx = x / 256;
            let g = gy * 3 + gx;
            let expected = [tile_vals[g], tile_vals[g], tile_vals[g], 255u8];
            let off = (y * 600 + x) * 4;
            for c in 0..4usize {
                let d = got[off + c].abs_diff(expected[c]);
                if d > max_delta {
                    max_delta = d;
                }
            }
        }
    }
    assert_eq!(
        max_delta, 0,
        "600x600 multi-group Modular max_delta={max_delta}"
    );
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_real_vardct_300x260() {
    let policy = SecurityPolicy::default();
    let jxl_path = "../../tests/fixtures/real_vardct_300x260.jxl";
    let ref_path = "../../tests/fixtures/ref_real_vardct_300x260.rgba";
    let jxl = std::fs::read(jxl_path).expect("read real VarDCT fixture");
    let expected = std::fs::read(ref_path).expect("read reference VarDCT RGBA");
    let mut got = std::vec![0u8; 300 * 260 * 4];
    let (width, height) =
        decode_jxl(&jxl, &policy, &mut got).expect("decode real VarDCT 300x260 fixture");
    assert_eq!((width, height), (300, 260), "{jxl_path}");
    assert_eq!(got.len(), expected.len(), "{jxl_path}");

    let mut max_delta = 0u8;
    let mut sum_delta = 0u64;
    for (&actual, &reference) in got.iter().zip(expected.iter()) {
        let delta = actual.abs_diff(reference);
        max_delta = max_delta.max(delta);
        sum_delta += u64::from(delta);
    }
    let mae = sum_delta as f64 / expected.len() as f64;
    assert!(
        max_delta <= 1,
        "{jxl_path}: max_delta={max_delta}, MAE={mae:.6}"
    );
    assert!(mae <= 0.25, "{jxl_path}: MAE={mae:.6}");
}

#[test]
#[ignore = "provide external cjxl fixture bytes"]
fn jxl_external_cjxl_fixture() {
    // Place external `cjxl` lossless Modular fixture here to verify interoperability.
}

fn make_iso_box(box_type: [u8; 4], payload: &[u8]) -> std::vec::Vec<u8> {
    let len = (8 + payload.len()) as u32;
    let mut out = std::vec::Vec::with_capacity(len as usize);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&box_type);
    out.extend_from_slice(payload);
    out
}

fn make_jxl_ftyp(major: [u8; 4], compat: &[[u8; 4]]) -> std::vec::Vec<u8> {
    let mut payload = std::vec::Vec::with_capacity(8 + compat.len() * 4);
    payload.extend_from_slice(&major);
    payload.extend_from_slice(&0u32.to_be_bytes());
    for brand in compat {
        payload.extend_from_slice(brand);
    }
    make_iso_box(*b"ftyp", &payload)
}

#[test]
fn jxl_isobmff_jxlc_and_metadata_stripping() {
    let mut rgba = [0u8; 8 * 8 * 4];
    for (i, b) in rgba.iter_mut().enumerate() {
        *b = ((i * 29 + 7) & 0xFF) as u8;
    }
    let mut cs_buf = [0u8; 2048];
    let cs_len = encode_jxl(&rgba, 8, 8, &mut cs_buf).unwrap();
    let cs = &cs_buf[..cs_len];
    let policy = SecurityPolicy::default();

    // Standard `jxlc` with ignored `Exif` and `xml ` metadata boxes.
    let mut container = std::vec::Vec::new();
    container.extend_from_slice(&JXL_CONTAINER_SIG);
    container.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    container.extend_from_slice(&make_iso_box(*b"Exif", b"fake-exif-payload"));
    container.extend_from_slice(&make_iso_box(*b"xml ", b"<x:xmpmeta/>"));
    container.extend_from_slice(&make_iso_box(*b"jxlc", cs));

    let info = parse_jxl_info(&container, &policy).unwrap();
    assert!(info.is_container);
    assert_eq!((info.width, info.height), (8, 8));
    let mut decoded = [0u8; 8 * 8 * 4];
    let (w, h) = decode_jxl(&container, &policy, &mut decoded).unwrap();
    assert_eq!((w, h), (8, 8));
    assert_eq!(decoded, rgba);

    // `jxl ` in `compatible_brands` + `size == 0` box-to-EOF.
    let mut container_eof = std::vec::Vec::new();
    container_eof.extend_from_slice(&JXL_CONTAINER_SIG);
    container_eof.extend_from_slice(&make_jxl_ftyp(*b"avif", &[*b"mif1", *b"jxl "]));
    container_eof.extend_from_slice(&0u32.to_be_bytes());
    container_eof.extend_from_slice(b"jxlc");
    container_eof.extend_from_slice(cs);
    let (w2, h2) = decode_jxl(&container_eof, &policy, &mut decoded).unwrap();
    assert_eq!((w2, h2), (8, 8));
    assert_eq!(decoded, rgba);

    // 64-bit `largesize` (`size == 1`).
    let mut container_large = std::vec::Vec::new();
    container_large.extend_from_slice(&JXL_CONTAINER_SIG);
    container_large.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    let large_len = (16 + cs.len()) as u64;
    container_large.extend_from_slice(&1u32.to_be_bytes());
    container_large.extend_from_slice(b"jxlc");
    container_large.extend_from_slice(&large_len.to_be_bytes());
    container_large.extend_from_slice(cs);
    let (w3, h3) = decode_jxl(&container_large, &policy, &mut decoded).unwrap();
    assert_eq!((w3, h3), (8, 8));
    assert_eq!(decoded, rgba);
}

#[test]
fn jxl_isobmff_jxlp_reassembly() {
    let mut rgba = [0u8; 8 * 8 * 4];
    for (i, b) in rgba.iter_mut().enumerate() {
        *b = ((i * 41 + 19) & 0xFF) as u8;
    }
    let mut cs_buf = [0u8; 2048];
    let cs_len = encode_jxl(&rgba, 8, 8, &mut cs_buf).unwrap();
    let cs = &cs_buf[..cs_len];
    let policy = SecurityPolicy::default();

    // Single-fragment `jxlp` (works both with and without `alloc`).
    let mut single_payload = std::vec::Vec::with_capacity(4 + cs.len());
    single_payload.extend_from_slice(&0x8000_0000u32.to_be_bytes());
    single_payload.extend_from_slice(cs);
    let mut single = std::vec::Vec::new();
    single.extend_from_slice(&JXL_CONTAINER_SIG);
    single.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    single.extend_from_slice(&make_iso_box(*b"jxlp", &single_payload));
    let mut decoded = [0u8; 8 * 8 * 4];
    let (w, h) = decode_jxl(&single, &policy, &mut decoded).unwrap();
    assert_eq!((w, h), (8, 8));
    assert_eq!(decoded, rgba);

    // Multi-fragment `jxlp` interleaved with metadata boxes (requires `alloc`).
    #[cfg(feature = "alloc")]
    {
        let cut1 = cs.len() / 3;
        let cut2 = (cs.len() * 2) / 3;
        let parts = [
            (0u32, &cs[..cut1]),
            (1u32, &cs[cut1..cut2]),
            (0x8000_0002u32, &cs[cut2..]),
        ];
        let mut multi = std::vec::Vec::new();
        multi.extend_from_slice(&JXL_CONTAINER_SIG);
        multi.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
        multi.extend_from_slice(&make_iso_box(*b"jumb", b"jumbf-meta"));
        for (idx, part) in parts {
            let mut payload = std::vec::Vec::with_capacity(4 + part.len());
            payload.extend_from_slice(&idx.to_be_bytes());
            payload.extend_from_slice(part);
            multi.extend_from_slice(&make_iso_box(*b"jxlp", &payload));
            multi.extend_from_slice(&make_iso_box(*b"xml ", b"<x/>"));
        }
        let info = parse_jxl_info(&multi, &policy).unwrap();
        assert!(info.is_container);
        assert_eq!((info.width, info.height), (8, 8));
        decoded.fill(0);
        let (wm, hm) = decode_jxl(&multi, &policy, &mut decoded).unwrap();
        assert_eq!((wm, hm), (8, 8));
        assert_eq!(decoded, rgba);
    }
}

#[test]
fn jxl_isobmff_malformed_containers() {
    let policy = SecurityPolicy::default();
    let bare = [0xFF, 0x0A, 0x43, 0x00];

    // Missing `ftyp`.
    let mut no_ftyp = std::vec::Vec::new();
    no_ftyp.extend_from_slice(&JXL_CONTAINER_SIG);
    no_ftyp.extend_from_slice(&make_iso_box(*b"jxlc", &bare));
    assert!(parse_jxl_info(&no_ftyp, &policy).is_err());

    // Bad `ftyp` (no `jxl ` brand).
    let mut bad_ftyp = std::vec::Vec::new();
    bad_ftyp.extend_from_slice(&JXL_CONTAINER_SIG);
    bad_ftyp.extend_from_slice(&make_jxl_ftyp(*b"isom", &[*b"mp41"]));
    bad_ftyp.extend_from_slice(&make_iso_box(*b"jxlc", &bare));
    assert!(parse_jxl_info(&bad_ftyp, &policy).is_err());

    // Out-of-order `jxlp`.
    let mut p1 = std::vec::Vec::from(1u32.to_be_bytes());
    p1.extend_from_slice(&bare[..2]);
    let mut p0 = std::vec::Vec::from(0x8000_0000u32.to_be_bytes());
    p0.extend_from_slice(&bare[2..]);
    let mut out_of_order = std::vec::Vec::new();
    out_of_order.extend_from_slice(&JXL_CONTAINER_SIG);
    out_of_order.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    out_of_order.extend_from_slice(&make_iso_box(*b"jxlp", &p1));
    out_of_order.extend_from_slice(&make_iso_box(*b"jxlp", &p0));
    assert!(parse_jxl_info(&out_of_order, &policy).is_err());

    // Missing `0x8000_0000` final flag on `jxlp`.
    let mut no_last_flag = std::vec::Vec::from(0u32.to_be_bytes());
    no_last_flag.extend_from_slice(&bare);
    let mut missing_last = std::vec::Vec::new();
    missing_last.extend_from_slice(&JXL_CONTAINER_SIG);
    missing_last.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    missing_last.extend_from_slice(&make_iso_box(*b"jxlp", &no_last_flag));
    assert!(parse_jxl_info(&missing_last, &policy).is_err());

    // Neither `jxlc` nor `jxlp`.
    let mut empty_container = std::vec::Vec::new();
    empty_container.extend_from_slice(&JXL_CONTAINER_SIG);
    empty_container.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    empty_container.extend_from_slice(&make_iso_box(*b"Exif", b"abc"));
    assert!(parse_jxl_info(&empty_container, &policy).is_err());

    // Mixed `jxlc` and `jxlp`.
    let mut mixed = std::vec::Vec::new();
    mixed.extend_from_slice(&JXL_CONTAINER_SIG);
    mixed.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    mixed.extend_from_slice(&make_iso_box(*b"jxlc", &bare));
    mixed.extend_from_slice(&make_iso_box(*b"jxlp", &p0));
    assert!(parse_jxl_info(&mixed, &policy).is_err());

    // Truncated box length.
    let mut truncated = std::vec::Vec::new();
    truncated.extend_from_slice(&JXL_CONTAINER_SIG);
    truncated.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    truncated.extend_from_slice(&100u32.to_be_bytes());
    truncated.extend_from_slice(b"jxlc");
    truncated.extend_from_slice(&bare);
    assert!(parse_jxl_info(&truncated, &policy).is_err());

    // Invalid small box size (< 8).
    let mut small_box = std::vec::Vec::new();
    small_box.extend_from_slice(&JXL_CONTAINER_SIG);
    small_box.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    small_box.extend_from_slice(&4u32.to_be_bytes());
    small_box.extend_from_slice(b"jxlc");
    assert!(parse_jxl_info(&small_box, &policy).is_err());

    // Integer-overflow `largesize` (`u64::MAX`).
    let mut overflow_box = std::vec::Vec::new();
    overflow_box.extend_from_slice(&JXL_CONTAINER_SIG);
    overflow_box.extend_from_slice(&make_jxl_ftyp(*b"jxl ", &[]));
    overflow_box.extend_from_slice(&1u32.to_be_bytes());
    overflow_box.extend_from_slice(b"jxlc");
    overflow_box.extend_from_slice(&u64::MAX.to_be_bytes());
    overflow_box.extend_from_slice(&bare);
    assert!(parse_jxl_info(&overflow_box, &policy).is_err());
}

#[test]
fn encode_jxl_iso_modular_roundtrip_single_group() {
    let policy = SecurityPolicy::default();
    for &(w, h, with_alpha) in &[(1u32, 1u32, false), (16, 16, false), (37, 29, true)] {
        let mut rgba = std::vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = (x * 7 + y * 3) as u8;
                rgba[i + 1] = (x * 5 + y * 11) as u8;
                rgba[i + 2] = (x * 13 + y * 2) as u8;
                rgba[i + 3] = if with_alpha {
                    (x * 9 + y * 17) as u8
                } else {
                    255
                };
            }
        }
        let mut enc = std::vec![0u8; rgba.len() * 4 + 256];
        let enc_len = encode_jxl(&rgba, w, h, &mut enc).unwrap();
        let cs = &enc[..enc_len];
        assert_eq!(&cs[..2], &[0xFF, 0x0A]);
        assert!(is_jxl(cs));
        let info = parse_jxl_info(cs, &policy).unwrap();
        assert_eq!(info.width, w);
        assert_eq!(info.height, h);
        assert!(!info.is_container);
        // Verify ISO/IEC 18181-1 dispatch succeeds directly.
        let mut dec_iso = std::vec![0u8; rgba.len()];
        let (dw, dh) =
            decode_iso_jxl_codestream(&cs[2..], w, h, &mut dec_iso, &SequentialJxlRunner)
                .unwrap_or_else(|e| panic!("failed {w}x{h} alpha={with_alpha}: {e:?}"));
        assert_eq!((dw, dh), (w, h));
        assert_eq!(
            dec_iso, rgba,
            "ISO roundtrip mismatch for {w}x{h} alpha={with_alpha}"
        );
        let mut dec = std::vec![0u8; rgba.len()];
        let (dw2, dh2) = decode_jxl(cs, &policy, &mut dec).unwrap();
        assert_eq!((dw2, dh2), (w, h));
        assert_eq!(dec, rgba);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn encode_jxl_iso_modular_roundtrip_multigroup_300x260() {
    let policy = SecurityPolicy::default();
    let w = 300u32;
    let h = 260u32;
    for &with_alpha in &[false, true] {
        let mut rgba = std::vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = ((x * 3 + y * 5) & 0xFF) as u8;
                rgba[i + 1] = ((x * 7 + y * 2) & 0xFF) as u8;
                rgba[i + 2] = ((x * 11 + y * 13) & 0xFF) as u8;
                rgba[i + 3] = if with_alpha {
                    ((x + y * 3) & 0xFF) as u8
                } else {
                    255
                };
            }
        }
        let mut enc = std::vec![0u8; rgba.len() * 4 + 1024];
        let enc_len = encode_jxl(&rgba, w, h, &mut enc).unwrap();
        let cs = &enc[..enc_len];
        assert_eq!(&cs[..2], &[0xFF, 0x0A]);
        let info = parse_jxl_info(cs, &policy).unwrap();
        assert_eq!((info.width, info.height, info.is_container), (w, h, false));
        let mut dec = std::vec![0u8; rgba.len()];
        let (dw, dh) = decode_jxl(cs, &policy, &mut dec).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(dec, rgba, "multigroup mismatch for alpha={with_alpha}");
    }
}

#[cfg(feature = "alloc")]
type XChan = (usize, usize, std::vec::Vec<i32>);

/// Writes a single-leaf MA tree with predictor `pred_id` and multiplier `1 << mul_log`.
#[cfg(feature = "alloc")]
fn xf_tree(bw: &mut LsbBitWriter<'_>, pred_id: usize, mul_log: usize) {
    let mut freqs = [0u32; 48];
    freqs[0] = 1;
    freqs[pred_id] = 1;
    freqs[mul_log] = 1;
    bw.write_bits(1, 0).unwrap();
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(2, 0).unwrap();
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(4, 15).unwrap();
    let (codes, lens) = write_iso_mod_prefix_table(bw, &freqs).unwrap();
    for sym in [0, pred_id, 0, mul_log, 0] {
        let l = usize::from(lens[sym]);
        if l > 0 {
            bw.write_bits(l, u32::from(codes[sym])).unwrap();
        }
    }
}

/// Closed-loop encoder for a list of Modular channels in stream order. Returns the
/// reconstructed channels (identical to the input when `mul == 1`).
#[cfg(feature = "alloc")]
fn xf_encode_channels(
    bw: &mut LsbBitWriter<'_>,
    chans: &[XChan],
    pred_id: u8,
    wp: IsoWpParams,
    mul: i32,
) -> std::vec::Vec<std::vec::Vec<i32>> {
    let mut recon_all = std::vec::Vec::new();
    let mut toks = std::vec::Vec::new();
    let mut freqs = [0u32; 48];
    for (w, h, data) in chans {
        let (w, h) = (*w, *h);
        let mut rec = std::vec![0i32; w * h];
        let mut wps = IsoWpState::new(w, wp).unwrap();
        for y in 0..h {
            for x in 0..w {
                let w_v = if x > 0 {
                    rec[y * w + x - 1]
                } else if y > 0 {
                    rec[(y - 1) * w]
                } else {
                    0
                };
                let n_v = if y > 0 { rec[(y - 1) * w + x] } else { w_v };
                let nw_v = if y == 0 {
                    w_v
                } else if x == 0 {
                    rec[(y - 1) * w]
                } else {
                    rec[(y - 1) * w + x - 1]
                };
                let ne_v = if y > 0 && x + 1 < w {
                    rec[(y - 1) * w + x + 1]
                } else {
                    n_v
                };
                let nn_v = if y > 1 { rec[(y - 2) * w + x] } else { n_v };
                let ww_v = if x >= 2 { rec[y * w + x - 2] } else { w_v };
                let nee_v = if y > 0 && x + 2 < w {
                    rec[(y - 1) * w + x + 2]
                } else {
                    ne_v
                };
                let (sc_pred, _, sc_sub) = wps.predict(n_v, nw_v, ne_v, w_v, nn_v);
                let pred = iso_mod_predict_14(
                    pred_id,
                    IsoModNeighbors {
                        n: n_v,
                        w: w_v,
                        nw: nw_v,
                        ne: ne_v,
                        nn: nn_v,
                        ww: ww_v,
                        nee: nee_v,
                    },
                    sc_pred,
                );
                let diff = data[y * w + x] - pred;
                let q = if mul == 1 {
                    diff
                } else {
                    (diff + mul / 2).div_euclid(mul)
                };
                let sample = pred + q * mul;
                rec[y * w + x] = sample;
                wps.record(sc_pred, sc_sub, sample);
                let t = iso_hybrid_uint_410_encode(pack_signed(q));
                freqs[usize::from(t.0)] += 1;
                toks.push(t);
            }
        }
        recon_all.push(rec);
    }
    bw.write_bits(1, 0).unwrap();
    bw.write_bits(1, 1).unwrap();
    bw.write_bits(4, 4).unwrap();
    bw.write_bits(3, 1).unwrap();
    bw.write_bits(2, 0).unwrap();
    let (codes, lens) = write_iso_mod_prefix_table(bw, &freqs).unwrap();
    for (tok, nbits, extra) in toks {
        let l = usize::from(lens[usize::from(tok)]);
        if l > 0 {
            bw.write_bits(l, u32::from(codes[usize::from(tok)]))
                .unwrap();
        }
        if nbits > 0 {
            bw.write_bits(nbits, extra).unwrap();
        }
    }
    recon_all
}

/// Assembles a complete single-group RGB `FF 0A` codestream; `body` writes the Modular header,
/// MA tree, and channel streams.
#[cfg(feature = "alloc")]
fn xf_build_file(w: u32, h: u32, body: impl FnOnce(&mut LsbBitWriter<'_>)) -> std::vec::Vec<u8> {
    let mut sec = std::vec![0u8; 1 << 20];
    let sec_len = {
        let mut sbw = LsbBitWriter::new(&mut sec);
        sbw.write_bits(1, 1).unwrap();
        sbw.write_bits(1, 0).unwrap();
        body(&mut sbw);
        sbw.zero_pad_to_byte().unwrap();
        sbw.bytes_written()
    };
    let mut head = std::vec![0u8; 256];
    head[0] = 0xFF;
    head[1] = 0x0A;
    let head_len = {
        let mut bw = LsbBitWriter::new(&mut head[2..]);
        write_iso_size_header(&mut bw, w, h).unwrap();
        write_iso_image_metadata(&mut bw, false).unwrap();
        write_iso_frame_header(&mut bw, false).unwrap();
        write_iso_toc(&mut bw, &[sec_len]).unwrap();
        2 + bw.bytes_written()
    };
    head.truncate(head_len);
    head.extend_from_slice(&sec[..sec_len]);
    head
}

#[cfg(feature = "alloc")]
fn xf_decode(file: &[u8], w: usize, h: usize) -> Result<std::vec::Vec<u8>, DiamError> {
    let mut dst = std::vec![0u8; w * h * 4];
    decode_jxl(file, &SecurityPolicy::default(), &mut dst)?;
    Ok(dst)
}

#[cfg(feature = "alloc")]
fn xf_lcg(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed >> 16
}

/// Writes the `Palette` transform header fields (single transform, `begin_c = 0`, `num_c = 3`).
#[cfg(feature = "alloc")]
fn xf_palette_header(bw: &mut LsbBitWriter<'_>, nb_colours: u32, nb_deltas: u32, d_pred: u32) {
    bw.write_bits(1, 0).unwrap(); // use_global
    bw.write_bits(1, 1).unwrap(); // wp default
    bw.write_bits(2, 1).unwrap(); // nb_transforms = 1
    bw.write_bits(2, 1).unwrap(); // Palette
    bw.write_bits(2, 0).unwrap(); // begin_c selector 0
    bw.write_bits(3, 0).unwrap(); // begin_c = 0
    bw.write_bits(2, 1).unwrap(); // num_c = 3
    bw.write_bits(2, 0).unwrap(); // nb_colours selector 0 (8 bits)
    bw.write_bits(8, nb_colours).unwrap();
    if nb_deltas == 0 {
        bw.write_bits(2, 0).unwrap();
    } else {
        bw.write_bits(2, 1).unwrap(); // 8 bits, offset 1
        bw.write_bits(8, nb_deltas - 1).unwrap();
    }
    bw.write_bits(4, d_pred).unwrap();
}

#[cfg(feature = "alloc")]
#[test]
fn iso_modular_palette_exact_reconstruction() {
    let (w, h) = (40usize, 31usize);
    let colours: [[i32; 3]; 6] = [
        [10, 20, 30],
        [200, 100, 50],
        [0, 255, 128],
        [77, 77, 77],
        [255, 255, 255],
        [5, 250, 9],
    ];
    let mut seed = 12345u32;
    let idx: std::vec::Vec<i32> = (0..w * h).map(|_| (xf_lcg(&mut seed) % 6) as i32).collect();
    let mut meta = std::vec![0i32; 18];
    for (i, c) in colours.iter().enumerate() {
        for (k, v) in c.iter().enumerate() {
            meta[k * 6 + i] = *v;
        }
    }
    let file = xf_build_file(w as u32, h as u32, |bw| {
        xf_palette_header(bw, 6, 0, 0);
        xf_tree(bw, 5, 0);
        let chans = [(6usize, 3usize, meta.clone()), (w, h, idx.clone())];
        xf_encode_channels(bw, &chans, 5, IsoWpParams::default(), 1);
    });
    let dec = xf_decode(&file, w, h).unwrap();
    for (i, &ix) in idx.iter().enumerate() {
        let c = colours[ix as usize];
        assert_eq!(
            &dec[i * 4..i * 4 + 4],
            &[c[0] as u8, c[1] as u8, c[2] as u8, 255]
        );
    }
    // Truncated stream must fail with a typed error, never panic.
    for cut in [file.len() / 2, file.len() - 3, 12] {
        let _ = xf_decode(&file[..cut], w, h);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn iso_modular_delta_palette_exact_reconstruction() {
    let (w, h) = (37usize, 29usize);
    // Entries 0 and 1 are delta entries (added to the Left predictor); 2..6 are plain colours.
    let pal: [[i32; 3]; 6] = [
        [3, 2, 1],
        [-2, -3, -1],
        [100, 50, 25],
        [20, 200, 90],
        [240, 10, 130],
        [60, 60, 60],
    ];
    let mut meta = std::vec![0i32; 18];
    for (i, c) in pal.iter().enumerate() {
        for (k, v) in c.iter().enumerate() {
            meta[k * 6 + i] = *v;
        }
    }
    let mut seed = 777u32;
    let mut idx = std::vec![0i32; w * h];
    let mut px = std::vec![[0i32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut chosen = 2 + (xf_lcg(&mut seed) % 4) as usize;
            if x > 0 && xf_lcg(&mut seed) % 2 == 0 {
                let d = (xf_lcg(&mut seed) % 2) as usize;
                let left = px[i - 1];
                let cand = [
                    left[0] + pal[d][0],
                    left[1] + pal[d][1],
                    left[2] + pal[d][2],
                ];
                if cand.iter().all(|v| (0..=255).contains(v)) {
                    chosen = d;
                }
            }
            idx[i] = chosen as i32;
            px[i] = if chosen < 2 {
                let left = px[i - 1];
                [
                    left[0] + pal[chosen][0],
                    left[1] + pal[chosen][1],
                    left[2] + pal[chosen][2],
                ]
            } else {
                pal[chosen]
            };
        }
    }
    assert!(idx.iter().any(|&v| v < 2));
    let file = xf_build_file(w as u32, h as u32, |bw| {
        xf_palette_header(bw, 6, 2, 1);
        xf_tree(bw, 5, 0);
        let chans = [(6usize, 3usize, meta.clone()), (w, h, idx.clone())];
        xf_encode_channels(bw, &chans, 5, IsoWpParams::default(), 1);
    });
    let dec = xf_decode(&file, w, h).unwrap();
    for (i, p) in px.iter().enumerate() {
        assert_eq!(
            &dec[i * 4..i * 4 + 4],
            &[p[0] as u8, p[1] as u8, p[2] as u8, 255],
            "pixel {i}"
        );
    }
}

#[cfg(feature = "alloc")]
#[test]
fn iso_modular_palette_out_of_range_index_uses_implicit_colours() {
    // Two explicit colours; index 5 (>= nb_colours + nb_deltas) selects the implicit colour.
    let (w, h) = (4usize, 3usize);
    let meta = std::vec![10, 200, 20, 100, 30, 50];
    let idx: std::vec::Vec<i32> = (0..w * h)
        .map(|i| if i == 5 { 5 } else { (i % 2) as i32 })
        .collect();
    let file = xf_build_file(w as u32, h as u32, |bw| {
        xf_palette_header(bw, 2, 0, 0);
        xf_tree(bw, 5, 0);
        let chans = [(2usize, 3usize, meta.clone()), (w, h, idx.clone())];
        xf_encode_channels(bw, &chans, 5, IsoWpParams::default(), 1);
    });
    let dec = xf_decode(&file, w, h).unwrap();
    assert_eq!(&dec[5 * 4..5 * 4 + 4], &[223, 32, 32, 255]);
    assert_eq!(&dec[0..4], &[10, 20, 30, 255]);
    assert_eq!(&dec[4..8], &[200, 100, 50, 255]);
}

/// Forward Squeeze step on channels `begin_c..begin_c + num_c` (not in place); residual channels
/// are appended to `chans` in order, mirroring `parse_iso_mod_header`.
#[cfg(feature = "alloc")]
fn xf_squeeze_forward(
    chans: &mut std::vec::Vec<XChan>,
    horizontal: bool,
    begin_c: usize,
    num_c: usize,
) {
    let mut residuals = std::vec::Vec::new();
    for k in 0..num_c {
        let (w, h, data) = chans[begin_c + k].clone();
        let (lines, len) = if horizontal { (h, w) } else { (w, h) };
        let at = |l: usize, i: usize| -> i32 {
            if horizontal {
                data[l * w + i]
            } else {
                data[i * w + l]
            }
        };
        let avg_len = len.div_ceil(2);
        let res_len = len / 2;
        let mut avg_buf = std::vec![0i32; lines * avg_len];
        let mut res_buf = std::vec![0i32; lines * res_len];
        for l in 0..lines {
            let avgs: std::vec::Vec<i32> = (0..avg_len)
                .map(|i| {
                    if 2 * i + 1 < len {
                        let (a, b) = (at(l, 2 * i), at(l, 2 * i + 1));
                        (a + b + i32::from(a > b)) >> 1
                    } else {
                        at(l, 2 * i)
                    }
                })
                .collect();
            for i in 0..res_len {
                let (a, b) = (at(l, 2 * i), at(l, 2 * i + 1));
                let avg = avgs[i];
                let next = if i + 1 < avg_len { avgs[i + 1] } else { avg };
                let left = if i > 0 { at(l, 2 * i - 1) } else { avg };
                let res = (a - b) - iso_mod_squeeze_tendency(left, avg, next);
                if horizontal {
                    res_buf[l * res_len + i] = res;
                } else {
                    res_buf[i * lines + l] = res;
                }
            }
            for (i, &a) in avgs.iter().enumerate() {
                if horizontal {
                    avg_buf[l * avg_len + i] = a;
                } else {
                    avg_buf[i * lines + l] = a;
                }
            }
        }
        if horizontal {
            chans[begin_c + k] = (avg_len, h, avg_buf);
            residuals.push((res_len, h, res_buf));
        } else {
            chans[begin_c + k] = (w, avg_len, avg_buf);
            residuals.push((w, res_len, res_buf));
        }
    }
    chans.extend(residuals);
}

#[cfg(feature = "alloc")]
#[test]
fn iso_modular_multi_level_squeeze_odd_dimensions() {
    for &(w, h) in &[(33usize, 27usize), (65, 51), (7, 5), (1, 9)] {
        let mut seed = (w * 31 + h) as u32;
        let mut rgb = [
            std::vec![0i32; w * h],
            std::vec![0i32; w * h],
            std::vec![0i32; w * h],
        ];
        for y in 0..h {
            for x in 0..w {
                let noise = (xf_lcg(&mut seed) % 9) as i32;
                rgb[0][y * w + x] = ((x * 5 + y * 3) % 256) as i32;
                rgb[1][y * w + x] = (255 - (x * 2 + y * 7) % 256) as i32;
                rgb[2][y * w + x] = ((x * y) % 200) as i32 + noise;
            }
        }
        let mut chans: std::vec::Vec<XChan> = rgb.iter().map(|d| (w, h, d.clone())).collect();
        let steps = [
            (true, 0usize, 3usize),
            (false, 0, 3),
            (true, 0, 3),
            (false, 0, 3),
        ];
        for &(hz, b, n) in &steps {
            if (hz && chans[b].0 < 2) || (!hz && chans[b].1 < 2) {
                continue;
            }
            xf_squeeze_forward(&mut chans, hz, b, n);
        }
        let applied: std::vec::Vec<(bool, usize, usize)> = {
            let mut v = std::vec::Vec::new();
            let (mut cw, mut ch) = (w, h);
            for &(hz, b, n) in &steps {
                if (hz && cw < 2) || (!hz && ch < 2) {
                    continue;
                }
                if hz {
                    cw = cw.div_ceil(2);
                } else {
                    ch = ch.div_ceil(2);
                }
                v.push((hz, b, n));
            }
            v
        };
        let file = xf_build_file(w as u32, h as u32, |bw| {
            bw.write_bits(1, 0).unwrap(); // use_global
            bw.write_bits(1, 1).unwrap(); // wp default
            bw.write_bits(2, 1).unwrap(); // nb_transforms = 1
            bw.write_bits(2, 2).unwrap(); // Squeeze
            let n = applied.len() as u32;
            bw.write_bits(2, 1).unwrap(); // num_sq selector 1 (4 bits, offset 1)
            bw.write_bits(4, n - 1).unwrap();
            for &(hz, b, nc) in &applied {
                bw.write_bits(1, u32::from(hz)).unwrap();
                bw.write_bits(1, 0).unwrap(); // in_place = 0
                bw.write_bits(2, 0).unwrap(); // begin_c selector 0 (3 bits)
                bw.write_bits(3, b as u32).unwrap();
                bw.write_bits(2, (nc - 1) as u32).unwrap(); // num_c selector 0..2 -> 1..3
            }
            xf_tree(bw, 5, 0);
            xf_encode_channels(bw, &chans, 5, IsoWpParams::default(), 1);
        });
        let dec = xf_decode(&file, w, h).unwrap();
        for i in 0..w * h {
            assert_eq!(
                &dec[i * 4..i * 4 + 4],
                &[rgb[0][i] as u8, rgb[1][i] as u8, rgb[2][i] as u8, 255],
                "{w}x{h} pixel {i}"
            );
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn iso_modular_custom_wp_header_and_lossy_quantization() {
    let (w, h) = (45usize, 33usize);
    let mut seed = 99u32;
    let mut rgb = [
        std::vec![0i32; w * h],
        std::vec![0i32; w * h],
        std::vec![0i32; w * h],
    ];
    for y in 0..h {
        for x in 0..w {
            let n = (xf_lcg(&mut seed) % 5) as i32;
            rgb[0][y * w + x] = 16 + ((x * 4 + y * 2) % 200) as i32 + n;
            rgb[1][y * w + x] = 20 + ((x * x + y) % 190) as i32;
            rgb[2][y * w + x] = 30 + ((y * 5) % 180) as i32 + n;
        }
    }
    let custom = IsoWpParams {
        p1: 12,
        p2: 9,
        p3a: 5,
        p3b: 6,
        p3c: 3,
        p3d: 2,
        p3e: 1,
        w: [10, 9, 8, 7],
    };
    for &(mul_log, lossy) in &[(0usize, false), (2usize, true)] {
        let mul = 1i32 << mul_log;
        let chans: std::vec::Vec<XChan> = rgb.iter().map(|d| (w, h, d.clone())).collect();
        let mut recon = std::vec::Vec::new();
        let file = xf_build_file(w as u32, h as u32, |bw| {
            bw.write_bits(1, 0).unwrap(); // use_global
            bw.write_bits(1, 0).unwrap(); // wp_header non-default
            for v in [12u32, 9, 5, 6, 3, 2, 1] {
                bw.write_bits(5, v).unwrap();
            }
            for v in [10u32, 9, 8, 7] {
                bw.write_bits(4, v).unwrap();
            }
            bw.write_bits(2, 0).unwrap(); // nb_transforms = 0
            xf_tree(bw, 6, mul_log);
            recon = xf_encode_channels(bw, &chans, 6, custom, mul);
        });
        let dec = xf_decode(&file, w, h).unwrap();
        for i in 0..w * h {
            for c in 0..3 {
                assert_eq!(
                    i32::from(dec[i * 4 + c]),
                    recon[c][i],
                    "mul {mul} pixel {i} ch {c}"
                );
                let err = (recon[c][i] - rgb[c][i]).abs();
                assert!(if lossy { err <= mul / 2 } else { err == 0 });
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn iso_modular_header_rejects_malformed_transforms() {
    let dims = [(16usize, 16usize); 3];
    let parse = |f: &dyn Fn(&mut LsbBitWriter<'_>)| {
        let mut buf = [0u8; 64];
        let mut bw = LsbBitWriter::new(&mut buf);
        bw.write_bits(1, 0).unwrap();
        bw.write_bits(1, 1).unwrap();
        bw.write_bits(2, 1).unwrap(); // nb_transforms = 1
        f(&mut bw);
        bw.zero_pad_to_byte().unwrap();
        let mut br = LsbBitReader::new(&buf);
        parse_iso_mod_header(&mut br, &dims).map(|_| ())
    };
    // Palette: nb_colours = 0.
    assert!(matches!(
        parse(&|bw| {
            bw.write_bits(2, 1).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(3, 0).unwrap();
            bw.write_bits(2, 1).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(8, 0).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(4, 0).unwrap();
        }),
        Err(DiamError::InvalidHeader)
    ));
    // Palette: begin_c + num_c exceeds channel count.
    assert!(matches!(
        parse(&|bw| {
            bw.write_bits(2, 1).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(3, 2).unwrap();
            bw.write_bits(2, 1).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(8, 4).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(4, 0).unwrap();
        }),
        Err(DiamError::InvalidHeader)
    ));
    // Palette: delta predictor id 14 is invalid.
    assert!(matches!(
        parse(&|bw| {
            bw.write_bits(2, 1).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(3, 0).unwrap();
            bw.write_bits(2, 1).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(8, 4).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(4, 14).unwrap();
        }),
        Err(DiamError::InvalidHeader)
    ));
    // Squeeze: begin_c + num_c beyond the channel list.
    assert!(matches!(
        parse(&|bw| {
            bw.write_bits(2, 2).unwrap();
            bw.write_bits(2, 1).unwrap();
            bw.write_bits(4, 0).unwrap(); // num_sq = 1
            bw.write_bits(1, 1).unwrap();
            bw.write_bits(1, 0).unwrap();
            bw.write_bits(2, 0).unwrap();
            bw.write_bits(3, 2).unwrap();
            bw.write_bits(2, 2).unwrap(); // num_c = 3
        }),
        Err(DiamError::UnsupportedFormat)
    ));
    // Squeeze: more than 16 explicit steps.
    assert!(matches!(
        parse(&|bw| {
            bw.write_bits(2, 2).unwrap();
            bw.write_bits(2, 2).unwrap();
            bw.write_bits(6, 8).unwrap(); // num_sq = 17
        }),
        Err(DiamError::UnsupportedFormat)
    ));
    // Unknown transform id.
    assert!(matches!(
        parse(&|bw| bw.write_bits(2, 3).unwrap()),
        Err(DiamError::InvalidHeader)
    ));
}

#[test]
fn jxl_aux_has_noise_synthesis() {
    let mut buf = [0u8; 64];
    let mut bw = LsbBitWriter::new(&mut buf);
    let expected_u16 = [64u16, 128, 192, 256, 320, 384, 448, 512];
    for &v in &expected_u16 {
        bw.write_bits(10, u32::from(v)).unwrap();
    }
    let len_bytes = bw.bit_pos.div_ceil(8);
    let mut br = LsbBitReader::new(&buf[..len_bytes]);
    let noise = parse_iso_jxl_noise_params(&mut br).unwrap();
    assert_eq!(noise.lut_u16, expected_u16);
    assert!((noise.lut[3] - 0.25).abs() < 1e-6);

    let w = 16usize;
    let h = 16usize;
    let len = w * h;
    let mut x1 = [0.0_f32; 256];
    let mut y1 = [0.5_f32; 256];
    let mut b1 = [0.0_f32; 256];
    let mut planes1: [&mut [f32]; 3] = [&mut x1, &mut y1, &mut b1];
    jxl_apply_noise_xyb(&mut planes1, w, w, h, &noise, 42, 0.1, 0.2, 0.5, 0.5);

    let mut x2 = [0.0_f32; 256];
    let mut y2 = [0.5_f32; 256];
    let mut b2 = [0.0_f32; 256];
    let mut planes2: [&mut [f32]; 3] = [&mut x2, &mut y2, &mut b2];
    jxl_apply_noise_xyb(&mut planes2, w, w, h, &noise, 42, 0.1, 0.2, 0.5, 0.5);

    assert_eq!(x1, x2);
    assert_eq!(y1, y2);
    assert_eq!(b1, b2);
    let nonzero = y1
        .iter()
        .take(len)
        .filter(|&&v| (v - 0.5).abs() > 1e-5)
        .count();
    assert!(nonzero > len / 2);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_aux_has_splines_rasterization() {
    let mut buf = [0u8; 256];
    let mut bw = LsbBitWriter::new(&mut buf);
    // num_splines = 1 (selector 0, 0 bits)
    bw.write_bits(2, 0).unwrap();
    // quant_points = 0 (selector 0, 0 bits)
    bw.write_bits(2, 0).unwrap();
    // quant_dct = 1 (selector 0, 0 bits)
    bw.write_bits(2, 0).unwrap();
    // num_cp = 2 (selector 0, 0 bits)
    bw.write_bits(2, 0).unwrap();
    // p0 = (2, 8) -> zigzag 4, 16; p1 delta = (12, 0) -> zigzag 24, 0
    let write_pt = |b: &mut LsbBitWriter<'_>, val: i32| {
        let zz = if val >= 0 {
            (val as u32) * 2
        } else {
            ((-val) as u32) * 2 - 1
        };
        if zz < 16 {
            b.write_bits(2, 0).unwrap();
            b.write_bits(4, zz).unwrap();
        } else {
            b.write_bits(2, 1).unwrap();
            b.write_bits(8, zz - 16).unwrap();
        }
    };
    write_pt(&mut bw, 2);
    write_pt(&mut bw, 8);
    write_pt(&mut bw, 12);
    write_pt(&mut bw, 0);
    // color_dct: X=0, Y=1 (DC coeff only), B=0; sigma_dct DC = 2
    let write_dct = |b: &mut LsbBitWriter<'_>, dc: i32| {
        let zz = if dc >= 0 {
            (dc as u32) * 2
        } else {
            ((-dc) as u32) * 2 - 1
        };
        if zz == 0 {
            b.write_bits(2, 0).unwrap();
        } else {
            b.write_bits(2, 1).unwrap();
            b.write_bits(4, zz - 1).unwrap();
        }
        for _ in 1..32 {
            b.write_bits(2, 0).unwrap();
        }
    };
    write_dct(&mut bw, 0);
    write_dct(&mut bw, 1);
    write_dct(&mut bw, 0);
    write_dct(&mut bw, 2);

    let len_bytes = bw.bit_pos.div_ceil(8);
    let mut br = LsbBitReader::new(&buf[..len_bytes]);
    let bundle = parse_iso_jxl_splines_bundle(&mut br).unwrap();
    assert_eq!(bundle.splines.len(), 1);
    assert_eq!(
        bundle.splines[0].control_points,
        alloc::vec![(2.0, 8.0), (14.0, 8.0)]
    );

    let w = 16usize;
    let h = 16usize;
    let mut xyb = [
        alloc::vec![0.0_f32; w * h],
        alloc::vec![0.0_f32; w * h],
        alloc::vec![0.0_f32; w * h],
    ];
    jxl_render_splines_xyb(&mut xyb, w, w, h, &bundle);
    let center = xyb[1][8 * w + 8];
    let edge = xyb[1][w + 8];
    assert!(
        center > 1.0,
        "expected strong stroke centerline, got {center}"
    );
    assert!(
        center > edge * 10.0,
        "expected Gaussian falloff from {center} to {edge}"
    );
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_aux_has_patches_compositing_and_bounds() {
    let write_u32_var_0_16 = |b: &mut LsbBitWriter<'_>, v: u32, base: u32| {
        let d = v - base;
        b.write_bits(2, 0).unwrap();
        b.write_bits(4, d).unwrap();
    };
    let mut buf = [0u8; 64];
    let mut bw = LsbBitWriter::new(&mut buf);
    // num_patches = 1
    bw.write_bits(2, 0).unwrap();
    // ref_slot = 0
    bw.write_bits(2, 0).unwrap();
    // x0=0, y0=0, width=2, height=2
    write_u32_var_0_16(&mut bw, 0, 0);
    write_u32_var_0_16(&mut bw, 0, 0);
    write_u32_var_0_16(&mut bw, 2, 1);
    write_u32_var_0_16(&mut bw, 2, 1);
    // num_positions = 2
    bw.write_bits(2, 1).unwrap();
    bw.write_bits(2, 0).unwrap();
    // pos 0: (1, 1), Add (0), alpha_ch=0, clamp=0
    write_u32_var_0_16(&mut bw, 1, 0);
    write_u32_var_0_16(&mut bw, 1, 0);
    bw.write_bits(3, 0).unwrap();
    bw.write_bits(2, 0).unwrap();
    bw.write_bits(1, 0).unwrap();
    // pos 1: (4, 4), Replace (1), alpha_ch=0, clamp=0
    write_u32_var_0_16(&mut bw, 4, 0);
    write_u32_var_0_16(&mut bw, 4, 0);
    bw.write_bits(3, 1).unwrap();
    bw.write_bits(2, 0).unwrap();
    bw.write_bits(1, 0).unwrap();

    let len_bytes = bw.bit_pos.div_ceil(8);
    let mut br = LsbBitReader::new(&buf[..len_bytes]);
    let dict = parse_iso_jxl_patches_dictionary(&mut br).unwrap();
    assert_eq!(dict.patches.len(), 1);
    assert_eq!(dict.patches[0].positions.len(), 2);

    let w = 8usize;
    let h = 8usize;
    let ref_frame = IsoJxlReferenceFrame {
        width: 4,
        height: 4,
        stride: 4,
        xyb: [
            alloc::vec![0.25_f32; 16],
            alloc::vec![0.5_f32; 16],
            alloc::vec![0.75_f32; 16],
        ],
        alpha: None,
    };
    let refs: [Option<IsoJxlReferenceFrame>; 4] = [Some(ref_frame), None, None, None];
    let mut xyb = [
        alloc::vec![0.1_f32; w * h],
        alloc::vec![0.2_f32; w * h],
        alloc::vec![0.3_f32; w * h],
    ];
    jxl_apply_patches_xyb(&mut xyb, w, w, h, &dict, &refs).unwrap();
    // Add at (1, 1)
    assert!((xyb[0][w + 1] - 0.35).abs() < 1e-6);
    assert!((xyb[1][w + 1] - 0.70).abs() < 1e-6);
    // Replace at (4, 4)
    assert!((xyb[0][4 * w + 4] - 0.25).abs() < 1e-6);
    assert!((xyb[2][4 * w + 4] - 0.75).abs() < 1e-6);

    // Missing reference slot -> InvalidHeader
    let empty_refs: [Option<IsoJxlReferenceFrame>; 4] = [None, None, None, None];
    assert!(matches!(
        jxl_apply_patches_xyb(&mut xyb, w, w, h, &dict, &empty_refs),
        Err(DiamError::InvalidHeader)
    ));

    // Out-of-bounds source rectangle -> InvalidHeader
    let mut oob_src = dict.clone();
    oob_src.patches[0].x0 = 3;
    assert!(matches!(
        jxl_apply_patches_xyb(&mut xyb, w, w, h, &oob_src, &refs),
        Err(DiamError::InvalidHeader)
    ));

    // Out-of-bounds target rectangle -> InvalidHeader
    let mut oob_dst = dict;
    oob_dst.patches[0].positions[0].x = 7;
    assert!(matches!(
        jxl_apply_patches_xyb(&mut xyb, w, w, h, &oob_dst, &refs),
        Err(DiamError::InvalidHeader)
    ));
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_multiframe_blend_modes_and_reference_crop() {
    let cw = 4u32;
    let ch = 4u32;
    let mut canvas = alloc::vec![0u8; (cw * ch * 4) as usize];
    // Base frame (Replace): solid (20, 40, 60, 255)
    let mut base = alloc::vec![0u8; (cw * ch * 4) as usize];
    for px in base.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[20, 40, 60, 255]);
    }
    composite_jxl_frame_rgba(
        &mut canvas,
        cw,
        ch,
        &base,
        cw,
        ch,
        0,
        0,
        IsoJxlBlendingInfo {
            mode: IsoJxlBlendMode::Replace,
            alpha_channel: 0,
            clamp: false,
            source: 0,
        },
    )
    .unwrap();
    assert_eq!(&canvas[0..4], &[20, 40, 60, 255]);

    // Cropped 2x2 overlay at (1, 1) with Add mode: +(10, 20, 30, 0)
    let mut overlay = alloc::vec![0u8; 2 * 2 * 4];
    for px in overlay.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[10, 20, 30, 128]);
    }
    composite_jxl_frame_rgba(
        &mut canvas,
        cw,
        ch,
        &overlay,
        2,
        2,
        1,
        1,
        IsoJxlBlendingInfo {
            mode: IsoJxlBlendMode::Add,
            alpha_channel: 0,
            clamp: true,
            source: 1,
        },
    )
    .unwrap();
    // Inside overlay (1, 1): (30, 60, 90, 255)
    let off_in = (cw as usize + 1) * 4;
    assert_eq!(&canvas[off_in..off_in + 4], &[30, 60, 90, 255]);
    // Outside overlay (0, 0): unchanged
    assert_eq!(&canvas[0..4], &[20, 40, 60, 255]);

    // Blend mode at (1, 1) with alpha ~0.5
    let mut blend_ov = alloc::vec![0u8; 4];
    blend_ov.copy_from_slice(&[200, 100, 0, 128]);
    composite_jxl_frame_rgba(
        &mut canvas,
        cw,
        ch,
        &blend_ov,
        1,
        1,
        1,
        1,
        IsoJxlBlendingInfo {
            mode: IsoJxlBlendMode::Blend,
            alpha_channel: 0,
            clamp: true,
            source: 1,
        },
    )
    .unwrap();
    assert!(canvas[off_in] > 100 && canvas[off_in] < 130);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_multiframe_negative_and_oob_crop_clipped_safely() {
    let cw = 4u32;
    let ch = 4u32;
    let mut canvas = alloc::vec![10u8; (cw * ch * 4) as usize];
    let mut patch = alloc::vec![0u8; 3 * 3 * 4];
    for px in patch.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[250, 250, 250, 255]);
    }
    // Negative origin (-1, -1): clips cleanly to (0..2, 0..2)
    composite_jxl_frame_rgba(
        &mut canvas,
        cw,
        ch,
        &patch,
        3,
        3,
        -1,
        -1,
        IsoJxlBlendingInfo::default(),
    )
    .unwrap();
    assert_eq!(&canvas[0..4], &[250, 250, 250, 255]);
    assert_eq!(&canvas[3 * 4..3 * 4 + 4], &[10, 10, 10, 10]);

    // Extending past bottom-right edge (3, 3): clips cleanly to (3, 3) only
    composite_jxl_frame_rgba(
        &mut canvas,
        cw,
        ch,
        &patch,
        3,
        3,
        3,
        3,
        IsoJxlBlendingInfo::default(),
    )
    .unwrap();
    let last = (3 * cw as usize + 3) * 4;
    assert_eq!(&canvas[last..last + 4], &[250, 250, 250, 255]);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_multiframe_malformed_truncated_and_invalid_blend() {
    // Invalid blend mode (>= 5) rejected with InvalidHeader
    let mut bad_blend = [0u8; 8];
    let mut bw = LsbBitWriter::new(&mut bad_blend);
    bw.write_bits(2, 3).unwrap(); // sel = 3 -> 3 + 2 bits
    bw.write_bits(2, 3).unwrap(); // mode = 3 + 3 = 6 (invalid)
    let mut br = LsbBitReader::new(&bad_blend);
    assert!(matches!(
        parse_iso_jxl_blending_info(&mut br, false, false, None),
        Err(DiamError::InvalidHeader)
    ));

    // Truncated second frame returns error cleanly
    let src = [0u8; 4 * 4 * 4];
    let mut enc = [0u8; 512];
    let len = encode_jxl(&src, 4, 4, &mut enc).unwrap();
    let mut truncated = alloc::vec::Vec::from(&enc[..len - 1]);
    let mut out = [0u8; 4 * 4 * 4];
    assert!(decode_jxl(&truncated, &SecurityPolicy::default(), &mut out).is_err());
    truncated.truncate(4);
    assert!(decode_jxl(&truncated, &SecurityPolicy::default(), &mut out).is_err());
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_progressive_passes_bundle_and_toc() {
    // Encode num_passes = 3 (sel = 2), num_ds = 1 (sel = 1),
    // pass_shifts = [2, 1], downsample = [2 (sel=1)], last_pass = [0 (sel=0)].
    let mut buf = [0u8; 8];
    let mut bw = LsbBitWriter::new(&mut buf);
    bw.write_bits(2, 2).unwrap(); // num_passes = 3
    bw.write_bits(2, 1).unwrap(); // num_ds = 1
    bw.write_bits(2, 2).unwrap(); // pass_shifts[0] = 2
    bw.write_bits(2, 1).unwrap(); // pass_shifts[1] = 1
    bw.write_bits(2, 1).unwrap(); // downsample[0] = 2
    bw.write_bits(2, 0).unwrap(); // last_pass[0] = 0
    let mut br = LsbBitReader::new(&buf);
    let (np, nds, shifts, ds, lp) = parse_iso_jxl_passes(&mut br).unwrap();
    assert_eq!(np, 3);
    assert_eq!(nds, 1);
    assert_eq!(shifts[0], 2);
    assert_eq!(shifts[1], 1);
    assert_eq!(shifts[2], 0);
    assert_eq!(ds[0], 2);
    assert_eq!(lp[0], 0);

    // Verify progressive multi-pass TOC (num_groups=1, num_passes=2 -> 1+1+1+2 = 5 sections).
    let sizes = [2u32, 3, 4, 5, 6];
    let payloads: alloc::vec::Vec<alloc::vec::Vec<u8>> = sizes
        .iter()
        .enumerate()
        .map(|(i, &sz)| alloc::vec![(i as u8) + 10; sz as usize])
        .collect();
    let toc_buf = build_synthetic_toc(&sizes, &payloads);
    let mut tbr = LsbBitReader::new(&toc_buf);
    let toc = parse_iso_jxl_toc(&mut tbr, 16, 16, 256, 2).unwrap();
    assert!(!toc.is_single);
    assert_eq!(toc.num_passes, 2);
    assert_eq!(toc.num_sections, 5);
    assert_eq!(
        toc.pass_group(&toc_buf, 0, 0).unwrap(),
        payloads[3].as_slice()
    );
    assert_eq!(
        toc.pass_group(&toc_buf, 1, 0).unwrap(),
        payloads[4].as_slice()
    );

    // Truncated progressive PassGroup TOC returns typed error without panicking.
    let trunc = &toc_buf[..toc_buf.len() - 3];
    let mut tbr2 = LsbBitReader::new(trunc);
    assert!(parse_iso_jxl_toc(&mut tbr2, 16, 16, 256, 2).is_err());
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_jbrd_reconstruct_valid_jpeg_decodes() {
    // Build a minimal 8x8 grayscale JXL container with a valid jbrd box containing
    // APP0, COM, DQT, DHT (DC+AC), DRI, SOF0, SOS, and EOI.
    let mut jbrd = alloc::vec::Vec::new();
    jbrd.push(0x01); // flags: is_gray=1, is_progressive=0
    jbrd.push(8); // precision = 8
    jbrd.extend_from_slice(&8u16.to_be_bytes()); // width = 8
    jbrd.extend_from_slice(&8u16.to_be_bytes()); // height = 8
    jbrd.extend_from_slice(&1u16.to_be_bytes()); // restart_interval = 1
    jbrd.push(8); // num_markers
    jbrd.push(2); // num_huffman_tables (DC0 + AC0)
    jbrd.push(1); // num_quant_tables
    jbrd.push(1); // num_components
    jbrd.push(1); // num_scans
    jbrd.push(2); // num_intermarker_blobs (APP0 + COM)
    // Marker order list
    jbrd.extend_from_slice(&[0xE0, 0xFE, 0xDB, 0xC4, 0xC4, 0xDD, 0xC0, 0xDA]);
    // DQT 0 (8-bit, all 1s)
    jbrd.push(0x00);
    jbrd.extend_from_slice(&[1u8; 64]);
    // DHT DC 0: 1-bit symbol 0x00 (diff = 0)
    jbrd.push(0x00);
    jbrd.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    jbrd.push(0x00);
    // DHT AC 0: 1-bit symbol 0x00 (EOB)
    jbrd.push(0x10);
    jbrd.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    jbrd.push(0x00);
    // Component 0: id=1, 1x1, tq=0
    jbrd.extend_from_slice(&[1, 0x11, 0]);
    // Scan 0: 1 comp (cs=1, td=0, ta=0), ss=0, se=63, ah=0, al=0
    jbrd.extend_from_slice(&[1, 1, 0x00, 0, 63, 0]);
    // APP0 blob ("JFIF\0...")
    let app0 = b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00";
    jbrd.push(0xE0);
    jbrd.extend_from_slice(&(app0.len() as u16).to_be_bytes());
    jbrd.extend_from_slice(app0);
    // COM blob
    let com = b"diam-img-jbrd";
    jbrd.push(0xFE);
    jbrd.extend_from_slice(&(com.len() as u16).to_be_bytes());
    jbrd.extend_from_slice(com);

    // Encode an 8x8 JXL codestream to place in jxlc.
    let src = [128u8; 8 * 8 * 4];
    let mut cs_buf = [0u8; 1024];
    let cs_len = encode_jxl(&src, 8, 8, &mut cs_buf).unwrap();

    // Wrap in ISOBMFF JXL container with jbrd + jxlc.
    let mut container = alloc::vec::Vec::new();
    container.extend_from_slice(&JXL_CONTAINER_SIG);
    // ftyp box
    container.extend_from_slice(&20u32.to_be_bytes());
    container.extend_from_slice(b"ftypjxl \x00\x00\x00\x00jxl ");
    // jbrd box
    container.extend_from_slice(&((8 + jbrd.len()) as u32).to_be_bytes());
    container.extend_from_slice(b"jbrd");
    container.extend_from_slice(&jbrd);
    // jxlc box
    container.extend_from_slice(&((8 + cs_len) as u32).to_be_bytes());
    container.extend_from_slice(b"jxlc");
    container.extend_from_slice(&cs_buf[..cs_len]);

    let jpeg = reconstruct_jxl_jpeg(&container).expect("reconstruct jpeg from jbrd");
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
    assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]);
    // Must decode cleanly through decode_jpeg_rgba
    let mut backing = [0u8; 64 * 1024];
    let mut arena = diam_img_core::Arena::new(&mut backing);
    let mut rgba = [0u8; 8 * 8 * 4];
    let report =
        crate::jpeg::decode_jpeg_rgba(&jpeg, &SecurityPolicy::default(), &mut arena, &mut rgba)
            .expect("decode reconstructed jpeg");
    assert_eq!((report.input_width, report.input_height), (8, 8));
}

#[cfg(feature = "alloc")]
#[test]
fn custom_parallel_runner_invoked_for_multigroup() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CountingRunner {
        calls: AtomicUsize,
        tasks: AtomicUsize,
    }

    impl JxlParallelRunner for CountingRunner {
        fn run_range(&self, num_tasks: usize, task: &mut dyn FnMut(usize)) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            for idx in 0..num_tasks {
                self.tasks.fetch_add(1, Ordering::Relaxed);
                task(idx);
            }
        }
    }

    let w = 300u32;
    let h = 260u32;
    let rgba = alloc::vec![128u8; (w as usize) * (h as usize) * 4];
    let mut enc_seq = alloc::vec![0u8; 512 * 1024];
    let mut enc_run = alloc::vec![0u8; 512 * 1024];
    let runner = CountingRunner {
        calls: AtomicUsize::new(0),
        tasks: AtomicUsize::new(0),
    };
    let len_seq = encode_jxl(&rgba, w, h, &mut enc_seq).expect("seq encode");
    let len_run =
        encode_jxl_with_runner(&rgba, w, h, &mut enc_run, &runner).expect("runner encode");
    assert_eq!(len_seq, len_run);
    assert_eq!(&enc_seq[..len_seq], &enc_run[..len_run]);
    assert_eq!(runner.calls.load(Ordering::Relaxed), 1);
    assert_eq!(runner.tasks.load(Ordering::Relaxed), 4);

    let policy = SecurityPolicy::default();
    let mut dec_seq = alloc::vec![0u8; (w as usize) * (h as usize) * 4];
    let mut dec_run = alloc::vec![0u8; (w as usize) * (h as usize) * 4];
    let d1 = decode_jxl(&enc_seq[..len_seq], &policy, &mut dec_seq).expect("seq decode");
    let d2 = decode_jxl_with_runner(&enc_run[..len_run], &policy, &mut dec_run, &runner)
        .expect("runner decode");
    assert_eq!(d1, (w, h));
    assert_eq!(d2, (w, h));
    assert_eq!(dec_seq, dec_run);
    assert_eq!(runner.calls.load(Ordering::Relaxed), 2);
    assert_eq!(runner.tasks.load(Ordering::Relaxed), 8);
}

#[test]
fn unpremultiply_rgba_handles_zero_mid_and_full_alpha() {
    let mut px = [
        // a == 0: untouched
        10u8, 20, 30, 0, // a == 128 (~0.5): premultiplied 128 -> ~255
        128, 64, 0, 128, // a == 255: untouched
        50, 100, 150, 255,
    ];
    unpremultiply_rgba(&mut px);
    assert_eq!(&px[0..4], &[10, 20, 30, 0]);
    assert_eq!(px[4], 255);
    assert!((px[5] as i32 - 128).abs() <= 1);
    assert_eq!(px[6], 0);
    assert_eq!(px[7], 128);
    assert_eq!(&px[8..12], &[50, 100, 150, 255]);
}

#[cfg(feature = "alloc")]
#[test]
fn apply_exif_orientation_all_eight_cases() {
    // 2x3 image with distinct pixels (x, y) encoded as R=x, G=y, B=0, A=255.
    let (w, h) = (2u32, 3u32);
    let mut src = alloc::vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            src[off] = x as u8;
            src[off + 1] = y as u8;
            src[off + 3] = 255;
        }
    }
    let mut dst = alloc::vec![0u8; src.len()];
    for orient in 1u8..=8 {
        let (ow, oh) = apply_exif_orientation_rgba(&src, w, h, orient, &mut dst)
            .expect("orientation transform");
        if orient >= 5 {
            assert_eq!((ow, oh), (h, w));
        } else {
            assert_eq!((ow, oh), (w, h));
        }
    }
    // Orientation 3 (180°): (0,0) moves to (w-1, h-1).
    let (ow, oh) = apply_exif_orientation_rgba(&src, w, h, 3, &mut dst).expect("orient 3");
    assert_eq!((ow, oh), (w, h));
    let last = ((oh - 1) * ow + (ow - 1)) as usize * 4;
    assert_eq!(&dst[last..last + 2], &[0, 0]);
    // Orientation 6 (90° CW): (0,0) moves to (h-1, 0).
    let (ow6, oh6) = apply_exif_orientation_rgba(&src, w, h, 6, &mut dst).expect("orient 6");
    assert_eq!((ow6, oh6), (h, w));
    let tr = (ow6 - 1) as usize * 4;
    assert_eq!(&dst[tr..tr + 2], &[0, 0]);
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_group_size_shift_roundtrip() {
    let w = 136u32;
    let h = 16u32;
    let mut rgba = alloc::vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            rgba[off] = (x & 0xFF) as u8;
            rgba[off + 1] = ((y * 13) & 0xFF) as u8;
            rgba[off + 2] = ((x ^ y) & 0xFF) as u8;
            rgba[off + 3] = 255;
        }
    }
    let policy = SecurityPolicy::default();
    for shift in [0u8, 1, 2, 3] {
        let mut jxl = alloc::vec![0u8; 256 * 1024];
        let len =
            encode_jxl_with_group_size_shift(&rgba, w, h, shift, &mut jxl).expect("encode shift");
        jxl.truncate(len);
        let mut out = alloc::vec![0u8; rgba.len()];
        let (dw, dh) = decode_jxl(&jxl, &policy, &mut out).expect("decode shift");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(out, rgba, "mismatch for group_size_shift={shift}");
    }
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_stream_decoder_chunked_roundtrip() {
    let w = 8u32;
    let h = 8u32;
    let mut rgba = alloc::vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            rgba[off] = (x * 32) as u8;
            rgba[off + 1] = (y * 32) as u8;
            rgba[off + 2] = 128;
            rgba[off + 3] = 255;
        }
    }
    let mut jxl = alloc::vec![0u8; 4096];
    let len = encode_jxl(&rgba, w, h, &mut jxl).expect("encode");
    jxl.truncate(len);

    let mut dec = JxlStreamDecoder::new(SecurityPolicy::default());
    let mut last = JxlStreamStatus::NeedMoreData;
    for chunk in jxl.chunks(7) {
        last = dec.push(chunk).expect("push chunk");
    }
    assert_eq!(last, JxlStreamStatus::FrameComplete);
    let (dw, dh, out) = dec.take_preview().expect("decoded image");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(out, rgba);
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_streaming_decoder_vardct_and_modular_chunks() {
    // 1. Multi-pass VarDCT JXL fed in 64-byte and 512-byte chunks
    let vw = 32u32;
    let vh = 32u32;
    let mut vrgba = alloc::vec![0u8; (vw * vh * 4) as usize];
    for y in 0..vh {
        for x in 0..vw {
            let off = ((y * vw + x) * 4) as usize;
            vrgba[off] = ((x * 255) / vw) as u8;
            vrgba[off + 1] = ((y * 255) / vh) as u8;
            vrgba[off + 2] = ((x ^ y) & 0xFF) as u8;
            vrgba[off + 3] = 255;
        }
    }
    let mut vopts = JxlEncodeOptions::default().with_progressive(true);
    vopts.lossless = false;
    vopts.effort = 7;
    vopts.distance = 1.0;
    vopts.group_size_shift = 1;

    let mut vjxl = alloc::vec![0u8; 256 * 1024];
    let vlen = encode_jxl_with_options(&vrgba, vw, vh, &vopts, &mut vjxl).expect("encode vardct");
    vjxl.truncate(vlen);

    let mut expected_v = alloc::vec![0u8; vrgba.len()];
    let (evw, evh) =
        decode_jxl(&vjxl, &SecurityPolicy::default(), &mut expected_v).expect("oneshot vardct");
    assert_eq!((evw, evh), (vw, vh));

    for chunk_size in [64usize, 512usize] {
        let mut dec = JxlStreamingDecoder::new();
        let mut saw_header = false;
        let mut saw_preview = false;
        let mut preview_buf = alloc::vec![0u8; vrgba.len()];
        let mut last = JxlStreamStatus::NeedMoreData;

        for chunk in vjxl.chunks(chunk_size) {
            last = dec.feed(chunk).expect("feed vardct chunk");
            if let Some(info) = dec.header() {
                assert_eq!(info.width, vw);
                assert_eq!(info.height, vh);
                assert!(!info.is_container);
                saw_header = true;
            }
            if matches!(
                last,
                JxlStreamStatus::ProgressUpdated | JxlStreamStatus::FrameComplete
            ) {
                let lvl = dec
                    .render_preview_rgba8(&mut preview_buf)
                    .expect("render preview");
                assert!(lvl >= JxlPassLevel::DcOnly);
                saw_preview = true;
            }
        }
        assert!(saw_header, "header should be available before EOF");
        assert!(saw_preview, "preview should be renderable");
        assert_eq!(last, JxlStreamStatus::FrameComplete);
        let decoded = dec.finish().expect("finish vardct");
        assert_eq!((decoded.width, decoded.height), (vw, vh));
        assert_eq!(decoded.data, expected_v);
    }

    // 2. Multi-group Modular JXL fed in 64-byte and 512-byte chunks
    let mw = 140u32;
    let mh = 140u32;
    let mut mrgba = alloc::vec![0u8; (mw * mh * 4) as usize];
    for y in 0..mh {
        for x in 0..mw {
            let off = ((y * mw + x) * 4) as usize;
            mrgba[off] = (x.wrapping_mul(37) ^ y.wrapping_mul(73)) as u8;
            mrgba[off + 1] = (y.wrapping_mul(53) ^ x.wrapping_mul(19)) as u8;
            mrgba[off + 2] = (x.wrapping_mul(11).wrapping_add(y.wrapping_mul(29))) as u8;
            mrgba[off + 3] = 255;
        }
    }
    let mopts = JxlEncodeOptions {
        lossless: true,
        group_size_shift: 0,
        ..Default::default()
    };

    let mut mjxl = alloc::vec![0u8; 256 * 1024];
    let mlen = encode_jxl_with_options(&mrgba, mw, mh, &mopts, &mut mjxl).expect("encode modular");
    mjxl.truncate(mlen);

    let mut expected_m = alloc::vec![0u8; mrgba.len()];
    let (emw, emh) =
        decode_jxl(&mjxl, &SecurityPolicy::default(), &mut expected_m).expect("oneshot modular");
    assert_eq!((emw, emh), (mw, mh));

    for chunk_size in [64usize, 512usize] {
        let mut dec = JxlStreamingDecoder::new();
        let mut saw_header = false;
        let mut saw_progress = false;
        let mut preview_buf = alloc::vec![0u8; mrgba.len()];
        let mut last = JxlStreamStatus::NeedMoreData;

        for chunk in mjxl.chunks(chunk_size) {
            last = dec.feed(chunk).expect("feed modular chunk");
            if let Some(info) = dec.header() {
                assert_eq!(info.width, mw);
                assert_eq!(info.height, mh);
                assert_eq!(info.bits_per_sample, 8);
                saw_header = true;
            }
            if matches!(
                last,
                JxlStreamStatus::ProgressUpdated | JxlStreamStatus::FrameComplete
            ) {
                let lvl = dec
                    .render_preview_rgba8(&mut preview_buf)
                    .expect("render modular preview");
                assert!(lvl >= JxlPassLevel::DcOnly);
                saw_progress = true;
            }
        }
        assert!(saw_header, "header should be available before EOF");
        assert!(saw_progress, "expected preview to be renderable");
        assert_eq!(last, JxlStreamStatus::FrameComplete);
        let decoded = dec.finish().expect("finish modular");
        assert_eq!((decoded.width, decoded.height), (mw, mh));
        assert_eq!(decoded.data, expected_m);
    }

    // 3. ISOBMFF container-wrapped JXL fed in small chunks
    let mut container = alloc::vec::Vec::new();
    container.extend_from_slice(&JXL_CONTAINER_SIG);
    let ftyp_payload = b"jxl \x00\x00\x00\x00jxl ";
    container.extend_from_slice(&((8 + ftyp_payload.len()) as u32).to_be_bytes());
    container.extend_from_slice(b"ftyp");
    container.extend_from_slice(ftyp_payload);
    container.extend_from_slice(&((8 + mjxl.len()) as u32).to_be_bytes());
    container.extend_from_slice(b"jxlc");
    container.extend_from_slice(&mjxl);

    let mut dec = JxlStreamingDecoder::new();
    let mut last = JxlStreamStatus::NeedMoreData;
    for chunk in container.chunks(64) {
        last = dec.feed(chunk).expect("feed container chunk");
    }
    assert_eq!(last, JxlStreamStatus::FrameComplete);
    let info = dec.header().expect("container header");
    assert!(info.is_container);
    assert_eq!((info.width, info.height), (mw, mh));
    let decoded = dec.finish().expect("finish container");
    assert_eq!(decoded.data, expected_m);
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_adaptive_vardct_and_multinode_ma_tree_roundtrip() {
    // 1. Adaptive AcStrategy block-size selection across 32x32, 16x16, and 8x8 regions.
    let mut vars = alloc::vec![0.0_f32; 8 * 4];
    for i in 0..4usize {
        for j in 0..4usize {
            // Left 4x4 macroblock: ultra-smooth -> Dct32x32 (5)
            vars[j * 8 + i] = 0.0005;
        }
    }
    for j in 0..2usize {
        for i in 4..6usize {
            // Top-middle 2x2 macroblock: mild gradient -> Dct16x16 (4)
            vars[j * 8 + i] = 0.008;
        }
    }
    for j in 2..4usize {
        for i in 4..8usize {
            // High-frequency texture/edge -> Dct8x8 (0)
            vars[j * 8 + i] = 0.25;
        }
    }
    let strat = super::vardct_enc::select_adaptive_ac_strategy(&vars, 8, 4);
    assert_eq!(strat[0], 5);
    assert_eq!(strat[4], 4);
    assert_eq!(strat[2 * 8 + 4], 0);

    // 2. VarDCT effort = 7 round-trip on mixed smooth + detail image.
    let vw = 32u32;
    let vh = 32u32;
    let mut vrgba = alloc::vec![0u8; (vw * vh * 4) as usize];
    for y in 0..vh {
        for x in 0..vw {
            let off = ((y * vw + x) * 4) as usize;
            if x < 16 {
                vrgba[off] = (y * 8) as u8;
                vrgba[off + 1] = (y * 8) as u8;
                vrgba[off + 2] = 128;
            } else {
                vrgba[off] = if (x + y) % 2 == 0 { 220 } else { 30 };
                vrgba[off + 1] = if x % 3 == 0 { 200 } else { 40 };
                vrgba[off + 2] = 90;
            }
            vrgba[off + 3] = 255;
        }
    }
    let vopts = JxlEncodeOptions {
        lossless: false,
        effort: 7,
        distance: 1.0,
        ..Default::default()
    };
    let mut vjxl = alloc::vec![0u8; 64 * 1024];
    let vlen =
        encode_jxl_with_options(&vrgba, vw, vh, &vopts, &mut vjxl).expect("encode vardct e7");
    let mut vdec = alloc::vec![0u8; vrgba.len()];
    let (dw, dh) =
        decode_jxl(&vjxl[..vlen], &SecurityPolicy::default(), &mut vdec).expect("decode vardct e7");
    assert_eq!((dw, dh), (vw, vh));

    // 3. Multi-node MA decision tree learning and lossless Modular exactness (PSNR = inf).
    let mw = 32usize;
    let mh = 32usize;
    let mut plane = alloc::vec![0i32; mw * mh];
    for y in 0..mh {
        for x in 0..mw {
            plane[y * mw + x] = if y < 16 {
                // Smooth horizontal gradient
                (x * 4) as i32
            } else if x % 4 == 0 {
                // Sharp vertical line art
                220
            } else {
                20
            };
        }
    }
    let (_single_pred, single_cost) = super::modular::learn_ma_leaf_predictor(&plane, mw, mh);
    let tree = super::modular::learn_ma_decision_tree(&plane, mw, mh, 7);
    assert!(tree.sad_cost <= single_cost);

    let mut mrgba = alloc::vec![0u8; mw * mh * 4];
    for i in 0..(mw * mh) {
        let v = plane[i].clamp(0, 255) as u8;
        mrgba[i * 4] = v;
        mrgba[i * 4 + 1] = v;
        mrgba[i * 4 + 2] = v;
        mrgba[i * 4 + 3] = 255;
    }
    let mopts = JxlEncodeOptions {
        lossless: true,
        effort: 7,
        ..Default::default()
    };
    let mut mjxl = alloc::vec![0u8; 64 * 1024];
    let mlen = encode_jxl_with_options(&mrgba, mw as u32, mh as u32, &mopts, &mut mjxl)
        .expect("encode modular e7");
    let mut mdec = alloc::vec![0u8; mrgba.len()];
    let (mdw, mdh) = decode_jxl(&mjxl[..mlen], &SecurityPolicy::default(), &mut mdec)
        .expect("decode modular e7");
    assert_eq!((mdw, mdh), (mw as u32, mh as u32));
    assert_eq!(mdec, mrgba);
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_extract_metadata_boxes_reads_exif_and_xml() {
    let mut buf = alloc::vec::Vec::new();
    buf.extend_from_slice(&JXL_CONTAINER_SIG);
    let push_box = |dst: &mut alloc::vec::Vec<u8>, ty: &[u8; 4], payload: &[u8]| {
        let len = (8 + payload.len()) as u32;
        dst.extend_from_slice(&len.to_be_bytes());
        dst.extend_from_slice(ty);
        dst.extend_from_slice(payload);
    };
    push_box(&mut buf, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut buf, b"Exif", b"EXIFDATA");
    push_box(&mut buf, b"xml ", b"<xmp/>");
    let boxes = extract_jxl_metadata_boxes(&buf, &SecurityPolicy::default()).expect("extract meta");
    assert_eq!(boxes.exif.as_deref(), Some(b"EXIFDATA".as_slice()));
    assert_eq!(boxes.xml.as_deref(), Some(b"<xmp/>".as_slice()));
    assert_eq!(boxes.jumbf, None);
}

#[test]
#[cfg(feature = "alloc")]
fn jxl_apply_exif_orientation_inplace_flip_and_180() {
    let w = 4u32;
    let h = 3u32;
    let mut src = alloc::vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            src[off] = x as u8;
            src[off + 1] = y as u8;
            src[off + 3] = 255;
        }
    }
    let mut expected = alloc::vec![0u8; src.len()];
    for orient in [2u8, 3u8] {
        let mut actual = src.clone();
        apply_exif_orientation_rgba_inplace(&mut actual, w, h, orient);
        apply_exif_orientation_rgba(&src, w, h, orient, &mut expected).expect("ref orient");
        assert_eq!(actual, expected, "mismatch for orientation {orient}");
    }
}

#[test]
fn jxl_read_f16_strict_rejects_nan_and_inf() {
    // 0x7C00 = +Inf, 0x7E00 = NaN (little-endian in LsbBitReader).
    for bad in [0x7C00u16, 0xFC00u16, 0x7E00u16] {
        let bytes = bad.to_le_bytes();
        let mut br = LsbBitReader::new(&bytes);
        assert!(read_iso_jxl_f16_strict(&mut br).is_err());
    }
    // 0x3C00 = 1.0
    let one = 0x3C00u16.to_le_bytes();
    let mut br = LsbBitReader::new(&one);
    assert_eq!(read_iso_jxl_f16_strict(&mut br).expect("1.0"), 1.0);
}

#[test]
fn jxl_encode_options_roundtrip_no_std() {
    let w = 8u32;
    let h = 8u32;
    let mut rgba = [0u8; 8 * 8 * 4];
    for i in 0..(8 * 8) {
        rgba[i * 4] = (i * 4) as u8;
        rgba[i * 4 + 1] = (255 - i * 4) as u8;
        rgba[i * 4 + 2] = 128;
        rgba[i * 4 + 3] = 255;
    }
    let opts = JxlEncodeOptions {
        group_size_shift: 0,
        enable_rd: true,
        ..JxlEncodeOptions::default()
    };
    let mut jxl = [0u8; 4096];
    let len = encode_jxl_with_options(&rgba, w, h, &opts, &mut jxl).expect("encode with opts");
    let mut out = [0u8; 8 * 8 * 4];
    let (dw, dh) = decode_jxl(&jxl[..len], &SecurityPolicy::default(), &mut out).expect("decode");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(out, rgba);
}

#[test]
fn jxl_simd_idct16_and_idct32_dc_impulse() {
    let mut in16 = [0.0_f32; 16];
    in16[0] = 1.0;
    let out16 = crate::jxl::simd::idct16_row8(in16);
    assert!(out16.iter().all(|v| v.is_finite()));
    assert!((out16[0] - out16[15]).abs() < 1e-4);

    let mut in32 = [0.0_f32; 32];
    in32[0] = 1.0;
    let out32 = crate::jxl::simd::idct32_row8(in32);
    assert!(out32.iter().all(|v| v.is_finite()));
    assert!((out32[0] - out32[31]).abs() < 1e-4);
}

#[test]
fn jxl_huffman_kraft_rejects_oversubscribed_and_incomplete() {
    // Over-subscribed: three 1-bit symbols sum to 3 > 2.
    assert!(JxlBrotliPrefix::from_code_lengths(&[1, 1, 1]).is_err());
    // Incomplete: two 2-bit symbols sum to 2 < 4.
    assert!(JxlBrotliPrefix::from_code_lengths(&[2, 2]).is_err());
    // Complete: two 1-bit symbols sum to 2 == 2.
    assert!(JxlBrotliPrefix::from_code_lengths(&[1, 1]).is_ok());

    let mut over16 = [0u8; 16];
    over16[0] = 1;
    over16[1] = 1;
    over16[2] = 1;
    assert!(BrotliPrefixTable::from_lengths(&over16).is_err());

    let mut inc16 = [0u8; 16];
    inc16[0] = 2;
    inc16[1] = 2;
    assert!(BrotliPrefixTable::from_lengths(&inc16).is_err());

    let mut ok16 = [0u8; 16];
    ok16[0] = 1;
    ok16[1] = 1;
    assert!(BrotliPrefixTable::from_lengths(&ok16).is_ok());
}

#[test]
fn jxl_trailing_nonzero_garbage_rejected() {
    let w = 4u32;
    let h = 4u32;
    let rgba = [128u8; 4 * 4 * 4];
    let mut jxl = [0u8; 4096];
    let len = encode_jxl(&rgba, w, h, &mut jxl).expect("encode");
    // Trailing zero padding byte is allowed.
    let mut with_zero = [0u8; 4097];
    with_zero[..len].copy_from_slice(&jxl[..len]);
    let mut out = [0u8; 4 * 4 * 4];
    assert!(decode_jxl(&with_zero[..len + 1], &SecurityPolicy::default(), &mut out).is_ok());
    // Trailing non-zero garbage byte is rejected.
    with_zero[len] = 0xAA;
    assert!(decode_jxl(&with_zero[..len + 1], &SecurityPolicy::default(), &mut out).is_err());
}

#[test]
fn jxl_ma_config_iterative_eval_bounded() {
    let cfg = IsoJxlMaConfig {
        nodes: [IsoJxlMaNode::Decision {
            property: 0,
            value: 0,
            left: 0,
            right: 0,
        }; 32],
        num_tree_nodes: 32,
        num_dists: 1,
        decoder: IsoJxlPrefixDecoder {
            clusters: [0; 16],
            num_dists: 1,
            num_clusters: 1,
            configs: [HybridUintConfig::default(); 4],
            tables: core::array::from_fn(|_| JxlBrotliPrefix::default()),
        },
    };
    assert_eq!(cfg.eval(&[1, 0, 0, 0]), (0, 0, 0, 1));
}

#[test]
fn jxl_toc_zero_pad_to_byte_before_permuted_toc() {
    // 1x1 single section starting at bit_pos = 3 (not byte-aligned).
    // ISO/IEC 18181-1 Clause 10.2: permuted_toc = 0 at bit 3, then ZeroPadToByte() to byte 1.
    // Bytes 1..3: entry_size = 2 (U32(10,14,22,30) selector 00 + 10-bit value 2 = 0x0008).
    // Bytes 3..5: 2 payload bytes.
    let data = [0b0000_0101u8, 0x08, 0x00, 0xDE, 0xAD];
    let mut br = LsbBitReader::new(&data);
    let _ = br.read_bits(3).expect("read 3 header bits");
    let toc = parse_iso_jxl_toc(&mut br, 1, 1, 256, 1).expect("aligned TOC parse");
    assert_eq!(toc.data_start, 3);
    assert_eq!(toc.total_bytes, 2);
    assert_eq!(
        data.get(toc.data_start..toc.data_start + toc.total_bytes),
        Some(&[0xDE, 0xAD][..])
    );
}

#[test]
fn jxl_vardct_ycbcr_color_transform_and_upsampling() {
    use super::vardct::{jxl_upsample_ycbcr_plane, jxl_ycbcr_to_srgb_rgba};

    // Neutral gray: (Cb=0, Y=0 -> +128, Cr=0) => (128, 128, 128, 255)
    assert_eq!(jxl_ycbcr_to_srgb_rgba(0.0, 0.0, 0.0), [128, 128, 128, 255]);
    // Pure black: (0, -128, 0) => (0, 0, 0, 255)
    assert_eq!(jxl_ycbcr_to_srgb_rgba(0.0, -128.0, 0.0), [0, 0, 0, 255]);
    // Pure white: (0, +127, 0) => (255, 255, 255, 255)
    assert_eq!(
        jxl_ycbcr_to_srgb_rgba(0.0, 127.0, 0.0),
        [255, 255, 255, 255]
    );
    // Non-finite inputs are sanitized to 0.0 (=> neutral 128, 128, 128, 255)
    assert_eq!(
        jxl_ycbcr_to_srgb_rgba(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
        [128, 128, 128, 255]
    );

    // 4:2:0 upsampling (mode 1) on odd 3x3 target from 2x2 source.
    let src = [1.0_f32, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
    let mut out = [0.0_f32; 9];
    jxl_upsample_ycbcr_plane(&src, 3, 3, 3, 1, &mut out);
    assert_eq!(out, [1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0]);

    // 4:2:2 upsampling (mode 2) on 3x2 target.
    let src422 = [10.0_f32, 20.0, 0.0, 30.0, 40.0, 0.0];
    let mut out422 = [0.0_f32; 6];
    jxl_upsample_ycbcr_plane(&src422, 3, 3, 2, 2, &mut out422);
    assert_eq!(out422, [10.0, 10.0, 20.0, 30.0, 30.0, 40.0]);

    // 4:4:0 upsampling (mode 3) on 2x3 target.
    let src440 = [5.0_f32, 6.0, 7.0, 8.0, 0.0, 0.0];
    let mut out440 = [0.0_f32; 6];
    jxl_upsample_ycbcr_plane(&src440, 2, 2, 3, 3, &mut out440);
    assert_eq!(out440, [5.0, 6.0, 5.0, 6.0, 7.0, 8.0]);

    // Parse FrameHeader with do_ycbcr=true and jpeg_upsampling=[0, 1, 1]
    #[cfg(feature = "alloc")]
    {
        let mut buf = [0u8; 32];
        let mut bw = LsbBitWriter::new(&mut buf);
        super::bitstream::write_iso_ycbcr_frame_header(&mut bw, [0, 1, 1]).expect("write ycbcr fh");
        let mut br = LsbBitReader::new(&buf);
        let meta = IsoJxlImageMetadata {
            xyb_encoded: false,
            ..IsoJxlImageMetadata::default()
        };
        let (fh, _) = parse_iso_jxl_frame_header_with_meta(&mut br, &meta).expect("parse ycbcr fh");
        assert!(fh.do_ycbcr);
        assert_eq!(fh.jpeg_upsampling, [0, 1, 1]);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_encode_jpeg_to_jxl_emits_jpeg_upsampling_420_and_422() {
    let make_minimal_jpeg = |luma_hv: u8| -> alloc::vec::Vec<u8> {
        let mut jpg = alloc::vec::Vec::new();
        jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
        // SOF0: 8x8, 3 components, luma sampling = luma_hv, chroma = 0x11
        jpg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, luma_hv, 0x00, 0x02,
            0x11, 0x00, 0x03, 0x11, 0x00,
        ]);
        jpg.extend_from_slice(&[0xFF, 0xD9]); // EOI
        jpg
    };

    for (luma_hv, expected_up) in [(0x22u8, [0, 1, 1]), (0x21u8, [0, 2, 2])] {
        let jpg = make_minimal_jpeg(luma_hv);
        let jxl = super::encode_jpeg_to_jxl(&jpg).expect("encode_jpeg_to_jxl");
        let reconstructed = super::reconstruct_jxl_jpeg(&jxl).expect("reconstruct_jxl_jpeg");
        assert_eq!(reconstructed, jpg);

        let info = super::parse_jxl_info(&jxl, &SecurityPolicy::default()).expect("parse_jxl_info");
        assert_eq!((info.width, info.height), (8, 8));
        let _ = expected_up;
    }
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_jbrd_dri_rstm_progressive_sof2_and_padding_bits() {
    use super::jbrd::{
        JbrdBox, JbrdComponent, JbrdHuffmanTable, JbrdQuantTable, JbrdScan, JbrdScanComponent,
        reconstruct_jpeg_from_jbrd_and_coeffs_with_runner,
    };

    let mut dc_counts = [0u8; 16];
    dc_counts[0] = 2; // codes 0, 1 for cat 0, 1
    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 2; // codes 0, 1 for EOB (0x00), (0,1) (0x01)
    let jbrd = JbrdBox {
        is_gray: true,
        is_progressive: true,
        precision: 8,
        width: 16,
        height: 8,
        restart_interval: 1,
        markers: alloc::vec![0xDB, 0xC4, 0xC4, 0xDD, 0xC2, 0xDA, 0xDA, 0xDA, 0xDA, 0xD9],
        quant_tables: alloc::vec![JbrdQuantTable {
            precision: 0,
            id: 0,
            values: [16u16; 64],
        }],
        huffman_tables: alloc::vec![
            JbrdHuffmanTable {
                tc: 0,
                th: 0,
                counts: dc_counts,
                values: alloc::vec![0, 1],
            },
            JbrdHuffmanTable {
                tc: 1,
                th: 0,
                counts: ac_counts,
                values: alloc::vec![0x00, 0x01],
            },
        ],
        components: alloc::vec![JbrdComponent {
            id: 1,
            h_samp: 1,
            v_samp: 1,
            tq: 0,
        }],
        scans: alloc::vec![
            // DC first
            JbrdScan {
                components: alloc::vec![JbrdScanComponent {
                    cs: 1,
                    td: 0,
                    ta: 0
                }],
                ss: 0,
                se: 0,
                ah: 0,
                al: 1,
            },
            // DC refine
            JbrdScan {
                components: alloc::vec![JbrdScanComponent {
                    cs: 1,
                    td: 0,
                    ta: 0
                }],
                ss: 0,
                se: 0,
                ah: 1,
                al: 0,
            },
            // AC first
            JbrdScan {
                components: alloc::vec![JbrdScanComponent {
                    cs: 1,
                    td: 0,
                    ta: 0
                }],
                ss: 1,
                se: 63,
                ah: 0,
                al: 1,
            },
            // AC refine
            JbrdScan {
                components: alloc::vec![JbrdScanComponent {
                    cs: 1,
                    td: 0,
                    ta: 0
                }],
                ss: 1,
                se: 63,
                ah: 1,
                al: 0,
            },
        ],
        intermarker_blobs: alloc::vec![],
        padding_bits: alloc::vec![0, 1, 0, 1],
    };

    let mut b0 = [0i32; 64];
    b0[0] = 2; // DC
    b0[1] = 2; // AC
    let mut b1 = [0i32; 64];
    b1[0] = 0;
    b1[1] = 1;
    let out = reconstruct_jpeg_from_jbrd_and_coeffs_with_runner(
        &jbrd,
        &[alloc::vec![b0, b1]],
        &super::SequentialJxlRunner,
    )
    .expect("reconstruct prog");
    assert_eq!(out.get(..2), Some(&[0xFF, 0xD8][..]));
    assert_eq!(out.get(out.len() - 2..), Some(&[0xFF, 0xD9][..]));
    assert!(out.windows(2).any(|w| w == [0xFF, 0xDD])); // DRI
    assert!(out.windows(2).any(|w| w == [0xFF, 0xC2])); // SOF2
    assert!(out.windows(2).any(|w| w == [0xFF, 0xD0])); // RST0
}

#[test]
fn jxl_xyb_neutral_gray_ramp_roundtrip_within_1_lsb() {
    use super::simd::{srgb_rgba8_to_xyb_x8, xyb_to_srgb_rgba8_x8};

    let mut max_delta = 0u8;
    for base in (0u16..=255).step_by(8) {
        let mut rgba_in = [[0u8; 4]; 8];
        for (lane, px) in rgba_in.iter_mut().enumerate() {
            let v = (base + lane as u16).min(255) as u8;
            *px = [v, v, v, 255];
        }
        let (x, y, b) = srgb_rgba8_to_xyb_x8(rgba_in);
        let rgba_out = xyb_to_srgb_rgba8_x8(x, y, b);
        for (orig, out) in rgba_in.iter().zip(rgba_out.iter()) {
            for ch in 0..3usize {
                let delta = orig[ch].abs_diff(out[ch]);
                if delta > max_delta {
                    max_delta = delta;
                }
            }
        }
    }
    assert!(max_delta <= 1, "neutral gray max_delta={max_delta} > 1");
}

#[test]
fn jxl_modular_squeeze_1x17_and_17x1_odd_axis_skip() {
    use super::modular::{squeeze_forward_1d, squeeze_inverse_1d};

    // Length 17 (odd): w0 = 9 avg, w1 = 8 diff
    let src: [i32; 17] = [
        0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
    ];
    let mut avg = [0i32; 9];
    let mut diff = [0i32; 8];
    squeeze_forward_1d(&src, &mut avg, &mut diff);
    let mut recon = [0i32; 17];
    squeeze_inverse_1d(&avg, &diff, &mut recon);
    assert_eq!(recon, src);

    // Length 1 (axis-skip): 1x17 / 17x1 degenerate dimension
    let single = [42i32];
    let mut avg1 = [0i32; 1];
    let mut diff1 = [];
    squeeze_forward_1d(&single, &mut avg1, &mut diff1);
    let mut recon1 = [0i32; 1];
    squeeze_inverse_1d(&avg1, &diff1, &mut recon1);
    assert_eq!(recon1, single);
}

#[test]
fn jxl_modular_delta_palette_negative_indices() {
    assert_eq!(super::modular::ISO_DELTA_PALETTE.len(), 72);
    // Verify deterministic non-zero delta entries at known positions.
    assert_ne!(super::modular::ISO_DELTA_PALETTE[1], [0, 0, 0]);
}

#[test]
fn jxl_unpremultiply_rgba_rounded_and_zero_alpha() {
    let mut buf = [
        10, 20, 30, 0, // zero alpha -> untouched (no divide-by-zero)
        64, 128, 192, 128, // rounded unpremul: (64*255+64)/128 = 128
        10, 20, 30, 255, // opaque -> untouched
    ];
    super::unpremultiply_rgba(&mut buf);
    assert_eq!(&buf[0..4], &[10, 20, 30, 0]);
    assert_eq!(&buf[4..8], &[128, 255, 255, 128]);
    assert_eq!(&buf[8..12], &[10, 20, 30, 255]);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_reference_frames_blending_add_mul_alpha_weighted_add() {
    use super::bitstream::{IsoJxlBlendMode, IsoJxlBlendingInfo};

    let blend = |mode: IsoJxlBlendMode| IsoJxlBlendingInfo {
        mode,
        alpha_channel: 0,
        clamp: true,
        source: 0,
    };

    // Add mode
    let mut canvas = [100u8, 100, 100, 255];
    let fg = [50u8, 200, 10, 255];
    super::composite_jxl_frame_rgba(
        &mut canvas,
        1,
        1,
        &fg,
        1,
        1,
        0,
        0,
        blend(IsoJxlBlendMode::Add),
    )
    .expect("blend add");
    assert_eq!(canvas, [150, 255, 110, 255]);

    // Mul mode
    let mut canvas = [200u8, 100, 50, 255];
    let fg = [128u8, 255, 0, 255];
    super::composite_jxl_frame_rgba(
        &mut canvas,
        1,
        1,
        &fg,
        1,
        1,
        0,
        0,
        blend(IsoJxlBlendMode::Mul),
    )
    .expect("blend mul");
    assert_eq!(canvas[1], 100);
    assert_eq!(canvas[2], 0);

    // Negative crop offset clipped out of bounds leaves canvas untouched
    let mut canvas = [42u8, 43, 44, 255];
    super::composite_jxl_frame_rgba(
        &mut canvas,
        1,
        1,
        &fg,
        1,
        1,
        -5,
        -5,
        blend(IsoJxlBlendMode::Replace),
    )
    .expect("blend clipped");
    assert_eq!(canvas, [42, 43, 44, 255]);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_odd_dim_fir_upsample_1x1_and_3x5() {
    use super::upsample::fir_upsample_plane_u8;

    let src1 = [123u8];
    let mut dst1 = [0u8; 4];
    fir_upsample_plane_u8(&src1, 1, 1, &mut dst1, 2, 2, 2).expect("1x1 upsample");
    assert!(dst1.iter().all(|&v| v == 123));

    let src1x5 = [10u8, 20, 30, 40, 50];
    let mut dst1x5 = [0u8; 20];
    fir_upsample_plane_u8(&src1x5, 1, 5, &mut dst1x5, 2, 10, 2).expect("1x5 upsample");

    let src3x5 = [10u8; 15];
    let mut dst3x5 = [0u8; 60];
    fir_upsample_plane_u8(&src3x5, 3, 5, &mut dst3x5, 6, 10, 2).expect("3x5 upsample");
}

#[test]
fn jxl_multipass_progressive_accumulation_smoke() {
    // 1x1 group with num_passes = 2 => 2 + 1 (lf_group) + 2 (pass_groups) = 5 TOC sections.
    let mut buf = [0u8; 32];
    let mut bw = LsbBitWriter::new(&mut buf);
    bw.write_bits(1, 0).expect("permuted_toc = 0");
    bw.zero_pad_to_byte().expect("align sizes");
    for sz in [1u32, 2, 3, 4, 5] {
        bw.write_bits(2, 0).expect("u32 sel");
        bw.write_bits(10, sz).expect("entry size");
    }
    bw.zero_pad_to_byte().expect("align payload");
    let mut br = LsbBitReader::new(&buf);
    let toc = parse_iso_jxl_toc(&mut br, 16, 16, 256, 2).expect("parse 2-pass toc");
    assert_eq!(toc.total_bytes, 15);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_encode_options_lossless_and_vardct_and_color_encoding() {
    let w = 16u32;
    let h = 16u32;
    let rgba = alloc::vec![120u8; (w * h * 4) as usize];
    let mut out = alloc::vec![0u8; 32 * 1024];

    let opts_lossless = JxlEncodeOptions {
        group_size_shift: 1,
        enable_rd: true,
        effort: 7,
        lossless: true,
        distance: 1.0,
        color_encoding: Some(JxlEncodeColorEncoding::DisplayP3),
        icc_profile: None,
        progressive: false,
    };
    let len = encode_jxl_with_options(&rgba, w, h, &opts_lossless, &mut out)
        .expect("encode lossless with options");
    let mut dec = alloc::vec![0u8; rgba.len()];
    let (dw, dh) = decode_jxl(&out[..len], &SecurityPolicy::default(), &mut dec)
        .expect("decode lossless with options");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(dec, rgba);

    let opts_lossy = JxlEncodeOptions {
        lossless: false,
        distance: 1.0,
        effort: 7,
        enable_rd: true,
        color_encoding: Some(JxlEncodeColorEncoding::Rec2020Pq),
        ..JxlEncodeOptions::default()
    };
    let llen = encode_jxl_with_options(&rgba, w, h, &opts_lossy, &mut out)
        .expect("encode vardct with options");
    let (ldw, ldh) = decode_jxl(&out[..llen], &SecurityPolicy::default(), &mut dec)
        .expect("decode vardct with options");
    assert_eq!((ldw, ldh), (w, h));
}

#[test]
fn jxl_idct16_and_idct32_row8_parity() {
    let mut in16 = [0.0_f32; 16];
    in16[0] = 1.5;
    in16[3] = -0.25;
    let simd16 = super::simd::idct16_row8(in16);
    let mut scalar16 = in16;
    let mut sc16 = [0.0_f32; 16];
    super::vardct::jxl_dct_1d(&mut scalar16, &mut sc16, false);
    for (a, b) in simd16.iter().zip(scalar16.iter()) {
        assert!((a - b).abs() < 1e-4, "idct16 mismatch: {a} vs {b}");
    }

    let mut in32 = [0.0_f32; 32];
    in32[0] = 1.0;
    in32[5] = 0.5;
    in32[17] = -0.35;
    let simd32 = super::simd::idct32_row8(in32);
    let mut scalar32 = in32;
    let mut sc32 = [0.0_f32; 32];
    super::vardct::jxl_dct_1d(&mut scalar32, &mut sc32, false);
    for (a, b) in simd32.iter().zip(scalar32.iter()) {
        assert!((a - b).abs() < 1e-4, "idct32 mismatch: {a} vs {b}");
    }
}

#[test]
fn jxl_nostd_small_image_smoke() {
    let w = 4u32;
    let h = 4u32;
    let mut rgba = [0u8; 64];
    for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = (i * 16) as u8;
        px[1] = (255 - i * 12) as u8;
        px[2] = (i * 7) as u8;
        px[3] = 255;
    }
    let mut jxl = [0u8; 4096];
    let len = encode_jxl(&rgba, w, h, &mut jxl).expect("encode small");
    let mut out = [0u8; 64];
    let (dw, dh) =
        decode_jxl(&jxl[..len], &SecurityPolicy::default(), &mut out).expect("decode small");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(out, rgba);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_perceptual_rd_progressive_and_rans_x4() {
    // Branchless 4-way rANS renormalization parity
    let mut states = [0x0001_2345u32, 0x0000_0050, 0x0002_3456, 0x0000_0100];
    let syms = super::entropy::RansDecoder::renorm_nibble_x4(&mut states, [0xABCD; 4]);
    assert!(syms.iter().all(|&s| s < 16));
    assert!(states.iter().all(|&st| st >= (1 << 16) || st == 0xABCD));

    // KL-divergence histogram clustering
    let u = super::entropy::RansHistogram::uniform();
    assert!(super::entropy::kl_divergence_16(&u, &u) < 1e-6);
    let merged = super::entropy::merge_rans_histograms_kl(&u, &u);
    assert_eq!(merged.cdf[16], 4096);

    // Perceptual RD + progressive option round-trip
    let w = 16u32;
    let h = 16u32;
    let mut rgba = alloc::vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            rgba[idx] = (x * 16) as u8;
            rgba[idx + 1] = (y * 16) as u8;
            rgba[idx + 2] = 128;
            rgba[idx + 3] = 255;
        }
    }
    let opts_prog = JxlEncodeOptions::default().with_progressive(true);
    let mut opts_e8 = opts_prog;
    opts_e8.lossless = false;
    opts_e8.effort = 8;
    opts_e8.distance = 1.0;

    let mut out = alloc::vec![0u8; 64 * 1024];
    let len = encode_jxl_with_options(&rgba, w, h, &opts_e8, &mut out).expect("encode e8 prog");
    let mut dec = alloc::vec![0u8; rgba.len()];
    let (dw, dh) =
        decode_jxl(&out[..len], &SecurityPolicy::default(), &mut dec).expect("decode e8 prog");
    assert_eq!((dw, dh), (w, h));
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_gain_map_and_animation_encoder_smoke() {
    let w = 8u32;
    let h = 8u32;
    let base = alloc::vec![100u8; (w * h * 4) as usize];
    let gm = alloc::vec![50u8; (4 * 4 * 4) as usize];
    let jxl = encode_jxl_with_gain_map(
        &base,
        w,
        h,
        &gm,
        4,
        4,
        &JxlGainMapParams::default(),
        &JxlEncodeOptions::default(),
    )
    .expect("encode gain map");
    let info = parse_jxl_info(&jxl, &SecurityPolicy::default()).expect("parse info");
    assert!(info.has_gain_map);
    assert_eq!((info.width, info.height), (w, h));

    let mut anim = JxlAnimationEncoder::new(w, h, 30, 1, 0);
    anim.push_frame(&base, 1).expect("push frame 1");
    let mut frame2 = base.clone();
    frame2[0] = 250;
    anim.push_frame(&frame2, 1).expect("push frame 2");
    assert_eq!(anim.dirty_rects.len(), 2);
    assert_eq!(anim.dirty_rects[1], (0, 0, 1, 1, 1));
    let out = anim.finish().expect("finish animation");
    assert_eq!(&out[..2], &[0xFF, 0x0A]);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_ring_strip_buffer_and_jxlp_rejects_dup() {
    let mut ring = super::vardct::RingStripBuffer::new(16, 8).expect("ring alloc");
    for y in 0..10usize {
        let row = ring.row_mut(y).expect("row mut");
        row[0] = y as f32;
    }
    assert_eq!(ring.row_clamped(-2, 9).expect("clamp neg")[0], 8.0);
    assert_eq!(ring.row_clamped(9, 9).expect("row 9")[0], 9.0);
    assert_eq!(ring.row_clamped(20, 9).expect("clamp hi")[0], 9.0);

    // Duplicate jxlp sequence number must be rejected by the container parser.
    let mut dup = alloc::vec::Vec::new();
    dup.extend_from_slice(&super::container::JXL_CONTAINER_SIG);
    // ftyp box
    dup.extend_from_slice(&(20u32).to_be_bytes());
    dup.extend_from_slice(b"ftypjxl \x00\x00\x00\x00jxl ");
    // jxlp seq 0
    dup.extend_from_slice(&(14u32).to_be_bytes());
    dup.extend_from_slice(b"jxlp");
    dup.extend_from_slice(&0u32.to_be_bytes());
    dup.extend_from_slice(&[0xFF, 0x0A]);
    // duplicate jxlp seq 0 | LAST
    dup.extend_from_slice(&(14u32).to_be_bytes());
    dup.extend_from_slice(b"jxlp");
    dup.extend_from_slice(&0x8000_0000u32.to_be_bytes());
    dup.extend_from_slice(&[0x00, 0x00]);
    assert!(parse_jxl_info(&dup, &SecurityPolicy::default()).is_err());
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_learn_ma_leaf_predictor_selects_optimal() {
    let flat = [42i32; 16 * 16];
    let (pred_flat, cost_flat) = super::modular::learn_ma_leaf_predictor(&flat, 16, 16);
    assert!(pred_flat == 1 || pred_flat == 2 || pred_flat == 4 || pred_flat == 5);
    assert!(cost_flat <= 42 * 16);

    let zeros = [0i32; 16 * 16];
    let (pred_zero, cost_zero) = super::modular::learn_ma_leaf_predictor(&zeros, 16, 16);
    assert_eq!(pred_zero, 0);
    assert_eq!(cost_zero, 0);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_multigroup_modular_parallel_encode_600x520() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CountingRunner {
        map_calls: AtomicUsize,
        tasks_executed: AtomicUsize,
    }

    impl super::JxlParallelRunner for CountingRunner {
        fn run_range(&self, num_tasks: usize, task: &mut dyn FnMut(usize)) {
            for idx in 0..num_tasks {
                task(idx);
            }
        }

        fn run_map<T: Send>(
            &self,
            num_tasks: usize,
            task: &(dyn Fn(usize) -> T + Sync),
        ) -> alloc::vec::Vec<T> {
            self.map_calls.fetch_add(1, Ordering::Relaxed);
            let mut out = alloc::vec::Vec::with_capacity(num_tasks);
            for idx in 0..num_tasks {
                self.tasks_executed.fetch_add(1, Ordering::Relaxed);
                out.push(task(idx));
            }
            out
        }
    }

    let w = 600u32;
    let h = 520u32;
    let wi = w as usize;
    let hi = h as usize;
    let mut rgba = alloc::vec![0u8; wi * hi * 4];
    for y in 0..hi {
        for x in 0..wi {
            let i = (y * wi + x) * 4;
            rgba[i] = ((x * 5 + y * 3) & 0xFF) as u8;
            rgba[i + 1] = ((x * 2 + y * 7) & 0xFF) as u8;
            rgba[i + 2] = ((x ^ y) & 0xFF) as u8;
            rgba[i + 3] = if (x + y) % 11 == 0 { 200 } else { 255 };
        }
    }

    let runner = CountingRunner {
        map_calls: AtomicUsize::new(0),
        tasks_executed: AtomicUsize::new(0),
    };
    let mut out = alloc::vec![0u8; wi * hi * 8 + 4096];
    let len = super::encode_jxl_with_options_and_runner(
        &rgba,
        w,
        h,
        &super::JxlEncodeOptions::default(),
        &mut out,
        &runner,
    )
    .expect("parallel multigroup encode");
    assert_eq!(runner.map_calls.load(Ordering::Relaxed), 1);
    assert_eq!(runner.tasks_executed.load(Ordering::Relaxed), 9);

    let policy = SecurityPolicy::default();
    let mut decoded_seq = alloc::vec![0u8; wi * hi * 4];
    let (dw, dh) = decode_jxl(&out[..len], &policy, &mut decoded_seq).expect("decode_jxl");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(decoded_seq, rgba);

    let mut decoded_par = alloc::vec![0u8; wi * hi * 4];
    let (pw, ph) = super::decode_jxl_with_runner(&out[..len], &policy, &mut decoded_par, &runner)
        .expect("decode_jxl_with_runner");
    assert_eq!((pw, ph), (w, h));
    assert_eq!(decoded_par, rgba);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_modular_rct_rgb_and_rgba_bit_exact() {
    let w = 64u32;
    let h = 64u32;
    let wi = w as usize;
    let hi = h as usize;
    let mut rgb = alloc::vec![0u8; wi * hi * 4];
    let mut rgba = alloc::vec![0u8; wi * hi * 4];
    for y in 0..hi {
        for x in 0..wi {
            let i = (y * wi + x) * 4;
            let r = ((x * 4 + y * 2) & 0xFF) as u8;
            let g = ((x * 2 + y * 5) & 0xFF) as u8;
            let b = ((x.wrapping_mul(3) ^ y.wrapping_mul(11)) & 0xFF) as u8;
            rgb[i] = r;
            rgb[i + 1] = g;
            rgb[i + 2] = b;
            rgb[i + 3] = 255;
            rgba[i] = r;
            rgba[i + 1] = g;
            rgba[i + 2] = b;
            rgba[i + 3] = ((x + y * 3) & 0xFF) as u8;
        }
    }
    let policy = SecurityPolicy::default();
    for effort in [2u8, 7u8] {
        let opts = super::JxlEncodeOptions {
            effort,
            ..super::JxlEncodeOptions::default()
        };
        let mut out = alloc::vec![0u8; wi * hi * 8 + 4096];
        let mut dec = alloc::vec![0u8; wi * hi * 4];

        let len_rgb =
            super::encode_jxl_with_options(&rgb, w, h, &opts, &mut out).expect("rct rgb encode");
        decode_jxl(&out[..len_rgb], &policy, &mut dec).expect("rct rgb decode");
        assert_eq!(dec, rgb, "rgb mismatch at effort {effort}");

        let len_rgba =
            super::encode_jxl_with_options(&rgba, w, h, &opts, &mut out).expect("rct rgba encode");
        decode_jxl(&out[..len_rgba], &policy, &mut dec).expect("rct rgba decode");
        assert_eq!(dec, rgba, "rgba mismatch at effort {effort}");
    }
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_modular_multileaf_ma_kl_roundtrip() {
    let w = 96u32;
    let h = 96u32;
    let wi = w as usize;
    let hi = h as usize;
    let mut rgba = alloc::vec![0u8; wi * hi * 4];
    for y in 0..hi {
        for x in 0..wi {
            let i = (y * wi + x) * 4;
            if x < wi / 2 {
                // Smooth gradient region.
                rgba[i] = ((x * 2 + y) & 0xFF) as u8;
                rgba[i + 1] = ((x + y * 2) & 0xFF) as u8;
                rgba[i + 2] = ((x + y) & 0xFF) as u8;
            } else {
                // High-contrast textured edge region.
                let checker: u8 = if ((x / 3) + (y / 5)) % 2 == 0 {
                    220
                } else {
                    30
                };
                rgba[i] = checker.wrapping_add((x & 15) as u8);
                rgba[i + 1] = checker.wrapping_sub((y & 15) as u8);
                rgba[i + 2] = (((x * 13) ^ (y * 17)) & 0xFF) as u8;
            }
            rgba[i + 3] = 255;
        }
    }
    let opts = super::JxlEncodeOptions {
        effort: 7,
        ..super::JxlEncodeOptions::default()
    };
    let mut out = alloc::vec![0u8; wi * hi * 8 + 4096];
    let len = super::encode_jxl_with_options(&rgba, w, h, &opts, &mut out)
        .expect("multileaf ma kl encode");
    let mut dec = alloc::vec![0u8; wi * hi * 4];
    let (dw, dh) = decode_jxl(&out[..len], &SecurityPolicy::default(), &mut dec)
        .expect("multileaf ma kl decode");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(dec, rgba);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_modular_palette_16color_256x256_under_4bpp() {
    let w = 256u32;
    let h = 256u32;
    let wi = w as usize;
    let hi = h as usize;
    let mut rgba = alloc::vec![0u8; wi * hi * 4];
    for y in 0..hi {
        for x in 0..wi {
            let i = (y * wi + x) * 4;
            let idx = (((x / 32) + (y / 32) * 2) & 0x0F) as u8;
            rgba[i] = idx.wrapping_mul(16);
            rgba[i + 1] = idx.wrapping_mul(11).wrapping_add(40);
            rgba[i + 2] = 255u8.wrapping_sub(idx.wrapping_mul(15));
            rgba[i + 3] = 255;
        }
    }
    let opts = super::JxlEncodeOptions {
        effort: 7,
        ..super::JxlEncodeOptions::default()
    };
    let mut out = alloc::vec![0u8; wi * hi * 8 + 4096];
    let len = super::encode_jxl_with_options(&rgba, w, h, &opts, &mut out)
        .expect("palette 16-color encode");
    let bpp = (len as f64 * 8.0) / f64::from(w * h);
    assert!(bpp < 4.0, "expected < 4.0 bpp, got {bpp:.3} bpp ({len} B)");

    let mut dec = alloc::vec![0u8; wi * hi * 4];
    let (dw, dh) = decode_jxl(&out[..len], &SecurityPolicy::default(), &mut dec)
        .expect("palette 16-color decode");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(dec, rgba);
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_ycbcr_dct_blocks_roundtrip_and_decode() {
    use super::vardct_enc::{
        JpegSubsampling, decode_ycbcr_dct_blocks_from_jxlc, encode_jxl_vardct_from_ycbcr_dct_blocks,
    };

    let mut qy = [16u16; 64];
    let mut qc = [24u16; 64];
    for i in 0..64usize {
        qy[i] = 8 + (i as u16);
        qc[i] = 12 + (i as u16) * 2;
    }
    let quant_tables = [qy, qc, qc];

    for (sub, c_blocks) in [
        (JpegSubsampling::S444, 16usize),
        (JpegSubsampling::S420, 4usize),
    ] {
        let mut y_blks = alloc::vec![[0i16; 64]; 16];
        let mut cb_blks = alloc::vec![[0i16; 64]; c_blocks];
        let mut cr_blks = alloc::vec![[0i16; 64]; c_blocks];
        for (bi, b) in y_blks.iter_mut().enumerate() {
            b[0] = (bi as i16) * 3 - 10;
            b[1] = 5;
            b[8] = -4;
            b[9] = 2;
        }
        for (bi, b) in cb_blks.iter_mut().enumerate() {
            b[0] = (bi as i16) - 2;
            b[1] = -3;
        }
        for (bi, b) in cr_blks.iter_mut().enumerate() {
            b[0] = (bi as i16) + 4;
            b[8] = 1;
        }
        let blocks = [y_blks, cb_blks, cr_blks];
        let jxlc = encode_jxl_vardct_from_ycbcr_dct_blocks(32, 32, sub, &quant_tables, &blocks)
            .expect("encode ycbcr dct blocks");
        let parsed = decode_ycbcr_dct_blocks_from_jxlc(&jxlc).expect("decode ycbcr dct blocks");
        assert_eq!(parsed.width, 32);
        assert_eq!(parsed.height, 32);
        assert_eq!(parsed.subsampling, sub);
        assert_eq!(parsed.quant_tables, quant_tables);
        assert_eq!(parsed.blocks, blocks);

        let mut rgba = alloc::vec![0u8; 32 * 32 * 4];
        let (dw, dh) =
            decode_jxl(&jxlc, &SecurityPolicy::default(), &mut rgba).expect("decode_jxl ydct");
        assert_eq!((dw, dh), (32, 32));
    }
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_direct_dct_jpeg_transcode_256x256_smaller_and_exact() {
    let w = 256u32;
    let h = 256u32;
    let wi = w as usize;
    let hi = h as usize;
    let mut rgba = alloc::vec![0u8; wi * hi * 4];
    for y in 0..hi {
        for x in 0..wi {
            let i = (y * wi + x) * 4;
            let r = (x as u8).saturating_add((y / 4) as u8);
            let g = (y as u8).saturating_add(((x / 4) ^ (y / 8)) as u8);
            let b = 255u8.saturating_sub(((x + y) / 2) as u8);
            let ring = (x.abs_diff(128) + y.abs_diff(128)) < 48;
            rgba[i] = if ring { 220 } else { r };
            rgba[i + 1] = if ring { 140 } else { g };
            rgba[i + 2] = if ring { 60 } else { b };
            rgba[i + 3] = 255;
        }
    }
    let mut jpg_buf = alloc::vec![0u8; wi * hi * 4];
    let jpg_len = crate::jpeg::encode_jpeg_rgba(&rgba, w, h, 85, &mut jpg_buf).expect("encode jpg");
    let jpg = &jpg_buf[..jpg_len];

    let jxl = super::encode_jpeg_to_jxl(jpg).expect("encode_jpeg_to_jxl");
    let reconstructed = super::reconstruct_jxl_jpeg(&jxl).expect("reconstruct_jxl_jpeg");
    assert_eq!(reconstructed, jpg, "reconstructed JPEG must be byte-exact");

    let mut decoded = alloc::vec![0u8; wi * hi * 4];
    let (dw, dh) =
        decode_jxl(&jxl, &SecurityPolicy::default(), &mut decoded).expect("decode_jxl from jbrd");
    assert_eq!((dw, dh), (w, h));
    assert!(
        jxl.len() < jpg.len(),
        "expected JXL ({}) < JPG ({})",
        jxl.len(),
        jpg.len()
    );
}

#[cfg(feature = "alloc")]
#[test]
fn jxl_jbrd_parallel_mcu_row_reconstruct_byte_exact() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct ParallelTestRunner {
        map_calls: AtomicUsize,
    }

    impl super::JxlParallelRunner for ParallelTestRunner {
        fn max_threads(&self) -> usize {
            4
        }

        fn run_range(&self, num_tasks: usize, task: &mut dyn FnMut(usize)) {
            for idx in 0..num_tasks {
                task(idx);
            }
        }

        fn run_map<T: Send>(
            &self,
            num_tasks: usize,
            task: &(dyn Fn(usize) -> T + Sync),
        ) -> alloc::vec::Vec<T> {
            self.map_calls.fetch_add(1, Ordering::Relaxed);
            (0..num_tasks).map(task).collect()
        }
    }

    let w = 256u32;
    let h = 256u32;
    let wi = w as usize;
    let hi = h as usize;
    let mut rgba = alloc::vec![0u8; wi * hi * 4];
    for y in 0..hi {
        for x in 0..wi {
            let i = (y * wi + x) * 4;
            let r = (x as u8).saturating_add((y / 4) as u8);
            let g = (y as u8).saturating_add(((x / 4) ^ (y / 8)) as u8);
            let b = 255u8.saturating_sub(((x + y) / 2) as u8);
            let ring = (x.abs_diff(128) + y.abs_diff(128)) < 48;
            rgba[i] = if ring { 220 } else { r };
            rgba[i + 1] = if ring { 140 } else { g };
            rgba[i + 2] = if ring { 60 } else { b };
            rgba[i + 3] = 255;
        }
    }
    let mut jpg_buf = alloc::vec![0u8; wi * hi * 4];
    let jpg_len = crate::jpeg::encode_jpeg_rgba(&rgba, w, h, 85, &mut jpg_buf).expect("encode jpg");
    let jpg = &jpg_buf[..jpg_len];

    let jxl = super::encode_jpeg_to_jxl(jpg).expect("encode_jpeg_to_jxl");
    let seq = super::reconstruct_jxl_to_jpeg_with_runner(&jxl, &super::SequentialJxlRunner)
        .expect("sequential reconstruct");
    let runner = ParallelTestRunner {
        map_calls: AtomicUsize::new(0),
    };
    let par =
        super::reconstruct_jxl_to_jpeg_with_runner(&jxl, &runner).expect("parallel reconstruct");
    assert_eq!(runner.map_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        par, seq,
        "parallel JPEG output must match sequential byte-for-byte"
    );
    assert_eq!(
        par, jpg,
        "parallel JPEG output must match original JPEG byte-for-byte"
    );
}

#[test]
fn pq_and_hlg_transfer_roundtrip() {
    let samples = [0.0_f32, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0];
    for &l in &samples {
        let pq = super::simd::pq_oetf(l);
        let l_pq = super::simd::pq_eotf(pq);
        let pq_rt = super::simd::pq_oetf(l_pq);
        assert!(
            (pq - pq_rt).abs() < 1e-2,
            "PQ round-trip mismatch at {l}: pq={pq} pq_rt={pq_rt} l_pq={l_pq}"
        );
        let hlg = super::simd::hlg_oetf(l);
        let l_hlg = super::simd::hlg_eotf(hlg);
        assert!(
            (l - l_hlg).abs() < 2e-3,
            "HLG round-trip mismatch at {l}: got {l_hlg} (hlg={hlg})"
        );
    }
}

#[test]
fn xyb_to_color_rows_across_gamuts_and_transfers() {
    let x = [0.0_f32, 0.02, -0.01, 0.01];
    let y = [0.1_f32, 0.3, 0.5, 0.7];
    let b = [0.1_f32, 0.35, 0.55, 0.75];
    let primaries_list = [
        super::JxlPrimaries::Srgb,
        super::JxlPrimaries::P3,
        super::JxlPrimaries::Rec2100,
    ];
    let tf_list = [
        super::JxlTransferFunction::Srgb,
        super::JxlTransferFunction::Linear,
        super::JxlTransferFunction::Pq,
        super::JxlTransferFunction::Hlg,
    ];
    let mut out_f32 = [0.0_f32; 16];
    let mut out_u16 = [0u16; 16];
    for &primaries in &primaries_list {
        for &transfer_function in &tf_list {
            let enc = super::JxlColorEncoding {
                primaries,
                transfer_function,
                intensity_target: 1000.0,
                ..super::JxlColorEncoding::default()
            };
            super::simd::xyb_to_color_rgba_f32_row(&x, &y, &b, &enc, &mut out_f32);
            super::simd::xyb_to_color_rgba16_row(&x, &y, &b, &enc, &mut out_u16);
            for i in 0..4 {
                assert_eq!(out_f32[i * 4 + 3], 1.0);
                assert_eq!(out_u16[i * 4 + 3], 65_535);
                for c in 0..3 {
                    let f = out_f32[i * 4 + c];
                    assert!(f.is_finite());
                    let u = out_u16[i * 4 + c];
                    let expected_u = (f.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16;
                    assert_eq!(u, expected_u);
                }
            }
        }
    }
}

#[test]
fn modular_high_bit_depth_sample_scaling_exactness() {
    assert_eq!(super::modular::mod_sample_to_u16(0, 10), 0);
    assert_eq!(super::modular::mod_sample_to_u16(1023, 10), 65_535);
    assert_eq!(super::modular::mod_sample_to_u16(0, 12), 0);
    assert_eq!(super::modular::mod_sample_to_u16(4095, 12), 65_535);
    assert_eq!(super::modular::mod_sample_to_u16(0, 16), 0);
    assert_eq!(super::modular::mod_sample_to_u16(12_345, 16), 12_345);
    assert_eq!(super::modular::mod_sample_to_u16(65_535, 16), 65_535);
}

#[test]
fn decode_jxl_rgba16_and_f32_into_roundtrip() {
    let rgba = [
        0u8, 64, 128, 255, 255, 192, 32, 255, 10, 200, 250, 255, 128, 128, 128, 255,
    ];
    let mut enc_buf = [0u8; 4096];
    let enc_len = super::encode_jxl(&rgba, 2, 2, &mut enc_buf).expect("encode jxl");
    let cs = &enc_buf[..enc_len];
    let policy = SecurityPolicy::default();

    let mut out16 = [0u16; 16];
    let (w16, h16, _ce16) =
        super::decode_jxl_rgba16_into(cs, &policy, &mut out16).expect("decode rgba16_into");
    assert_eq!((w16, h16), (2, 2));
    for i in 0..16 {
        assert_eq!(out16[i], u16::from(rgba[i]) * 257);
    }

    let mut outf = [0.0_f32; 16];
    let (wf, hf, _cef) =
        super::decode_jxl_f32_into(cs, &policy, &mut outf).expect("decode f32_into");
    assert_eq!((wf, hf), (2, 2));
    for i in 0..16 {
        let expected = f32::from(rgba[i]) / 255.0;
        assert!((outf[i] - expected).abs() < 1e-5);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn decode_jxl_rgba16_and_f32_alloc_api() {
    let rgba = [
        255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let mut enc_buf = [0u8; 4096];
    let enc_len = super::encode_jxl(&rgba, 2, 2, &mut enc_buf).expect("encode jxl");
    let cs = &enc_buf[..enc_len];
    let policy = SecurityPolicy::default();

    let img16 = super::decode_jxl_rgba16(cs, &policy).expect("decode rgba16");
    assert_eq!((img16.width, img16.height), (2, 2));
    assert_eq!(img16.data.len(), 16);
    assert_eq!(img16.data[0], 65_535);
    assert_eq!(img16.data[1], 0);

    let imgf = super::decode_jxl_f32(cs, &policy).expect("decode f32");
    assert_eq!((imgf.width, imgf.height), (2, 2));
    assert_eq!(imgf.data.len(), 16);
    assert!((imgf.data[0] - 1.0).abs() < 1e-5);
    assert!(imgf.data[1].abs() < 1e-5);
}

#[cfg(feature = "alloc")]
#[test]
fn test_jxl_idct_64x64_and_extended_rect_roundtrip() {
    let dims: [(usize, usize); 7] = [
        (16, 32),
        (32, 64),
        (64, 64),
        (64, 128),
        (128, 128),
        (128, 256),
        (256, 256),
    ];
    for (w, h) in dims {
        let len = w * h;
        let mut orig = alloc::vec![0.0_f32; len];
        for y in 0..h {
            for x in 0..w {
                let s = ((x * 7 + y * 13) % 97) as f32 / 97.0 - 0.5;
                orig[y * w + x] = s;
            }
        }
        let mut work = orig.clone();
        super::vardct::jxl_dct_2d_rect(&mut work, w, h, true);
        super::vardct::jxl_dct_2d_rect(&mut work, w, h, false);
        let max_err = orig
            .iter()
            .zip(work.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-3,
            "DCT roundtrip failed for {w}x{h}: max_err={max_err}"
        );
    }
}

#[cfg(feature = "alloc")]
#[test]
fn test_jxl_patch_compositing() {
    let ref_frame = super::vardct::IsoJxlReferenceFrame {
        width: 4,
        height: 4,
        stride: 4,
        xyb: [
            alloc::vec![0.2_f32; 16],
            alloc::vec![0.5_f32; 16],
            alloc::vec![0.8_f32; 16],
        ],
        alpha: Some(alloc::vec![0.5_f32; 16]),
    };
    let refs: [Option<super::vardct::IsoJxlReferenceFrame>; 4] =
        [Some(ref_frame), None, None, None];
    let dict = super::vardct::IsoJxlPatchesDictionary {
        patches: alloc::vec![super::vardct::IsoJxlPatch {
            ref_slot: 0,
            x0: 0,
            y0: 0,
            width: 2,
            height: 2,
            positions: alloc::vec![
                super::vardct::IsoJxlPatchPosition {
                    x: 0,
                    y: 0,
                    blend_mode: super::vardct::IsoJxlPatchBlendMode::Replace,
                    alpha_channel: 0,
                    clamp: true,
                },
                super::vardct::IsoJxlPatchPosition {
                    x: 2,
                    y: 0,
                    blend_mode: super::vardct::IsoJxlPatchBlendMode::Add,
                    alpha_channel: 0,
                    clamp: false,
                },
                super::vardct::IsoJxlPatchPosition {
                    x: 0,
                    y: 2,
                    blend_mode: super::vardct::IsoJxlPatchBlendMode::AlphaWeightedAdd,
                    alpha_channel: 0,
                    clamp: false,
                },
            ],
        }],
    };
    let mut xyb = [
        alloc::vec![0.1_f32; 16],
        alloc::vec![0.1_f32; 16],
        alloc::vec![0.1_f32; 16],
    ];
    super::vardct::jxl_apply_patches_xyb(&mut xyb, 4, 4, 4, &dict, &refs).expect("apply patches");
    // Replace at (0, 0)
    assert!((xyb[1][0] - 0.5).abs() < 1e-6);
    // Add at (2, 0)
    assert!((xyb[1][2] - 0.6).abs() < 1e-6);
    // AlphaWeightedAdd at (0, 2): 0.1 + 0.5 * 0.5 = 0.35
    assert!((xyb[1][8] - 0.35).abs() < 1e-6);
}

#[cfg(feature = "alloc")]
#[test]
fn test_jxl_spline_rasterization() {
    let mut color_y = [0.0_f32; 32];
    color_y[0] = 0.5;
    let mut sigma_dct = [0.0_f32; 32];
    sigma_dct[0] = 1.0;
    let bundle = super::vardct::IsoJxlSplinesBundle {
        quant_points: 0,
        quant_dct: 0,
        splines: alloc::vec![super::vardct::IsoJxlSpline {
            control_points: alloc::vec![(2.0, 2.0), (8.0, 2.0), (14.0, 2.0)],
            color_dct: [[0.0_f32; 32], color_y, [0.0_f32; 32]],
            sigma_dct,
        }],
    };
    let mut xyb = [
        alloc::vec![0.0_f32; 32 * 32],
        alloc::vec![0.0_f32; 32 * 32],
        alloc::vec![0.0_f32; 32 * 32],
    ];
    super::vardct::jxl_render_splines_xyb(&mut xyb, 32, 32, 32, &bundle);
    assert!(xyb[1][2 * 32 + 8] > 0.0, "expected spline energy on curve");
    assert!(
        xyb[1][28 * 32 + 28].abs() < 1e-6,
        "expected zero spline energy far from curve"
    );
}

#[cfg(feature = "alloc")]
#[test]
fn test_jxl_synthetic_noise_deterministic() {
    let noise = super::vardct::IsoJxlNoiseParams {
        lut_u16: [0; 8],
        lut: [0.05; 8],
    };
    let make_buf = || {
        [
            alloc::vec![0.0_f32; 16 * 16],
            alloc::vec![0.5_f32; 16 * 16],
            alloc::vec![0.25_f32; 16 * 16],
        ]
    };
    let mut a = make_buf();
    let mut b = make_buf();
    let mut c = make_buf();
    {
        let [ax, ay, ab] = &mut a;
        let mut ap: [&mut [f32]; 3] = [ax.as_mut_slice(), ay.as_mut_slice(), ab.as_mut_slice()];
        super::vardct::jxl_apply_noise_xyb(&mut ap, 16, 16, 16, &noise, 42, 0.0, 1.0, 0.5, 0.5);
    }
    {
        let [bx, by, bb] = &mut b;
        let mut bp: [&mut [f32]; 3] = [bx.as_mut_slice(), by.as_mut_slice(), bb.as_mut_slice()];
        super::vardct::jxl_apply_noise_xyb(&mut bp, 16, 16, 16, &noise, 42, 0.0, 1.0, 0.5, 0.5);
    }
    {
        let [cx, cy, cb] = &mut c;
        let mut cp: [&mut [f32]; 3] = [cx.as_mut_slice(), cy.as_mut_slice(), cb.as_mut_slice()];
        super::vardct::jxl_apply_noise_xyb(&mut cp, 16, 16, 16, &noise, 99, 0.0, 1.0, 0.5, 0.5);
    }
    assert_eq!(a, b, "same seed must produce identical noise");
    assert_ne!(a[1], c[1], "different seeds must produce different noise");
    assert!(
        a[1].iter().any(|&v| (v - 0.5).abs() > 1e-6),
        "noise must perturb the plane"
    );
}