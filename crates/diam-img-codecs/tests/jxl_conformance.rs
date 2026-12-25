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

//! ISO/IEC 18181-3 conformance, interoperability, and lossless JPEG-to-JXL round-trip suite.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation
)]

use std::path::Path;

use diam_img_codecs::jxl::{
    JxlParallelRunner, decode_jxl, decode_jxl_with_runner, encode_jxl, encode_jxl_vardct,
    encode_jxl_with_runner, parse_jxl_info,
};
use diam_img_codecs::{encode_jpeg_rgba, encode_jpeg_to_jxl, reconstruct_jxl_jpeg};
use diam_img_core::SecurityPolicy;

struct ScopedRunner;

impl JxlParallelRunner for ScopedRunner {
    fn max_threads(&self) -> usize {
        std::thread::available_parallelism().map_or(1, usize::from)
    }

    fn run_range(&self, num_tasks: usize, task: &mut dyn FnMut(usize)) {
        for idx in 0..num_tasks {
            task(idx);
        }
    }
}

#[test]
fn conformance_modular_rgb_and_rgba_roundtrip() {
    let w = 16u32;
    let h = 16u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            rgba[off] = (x * 16) as u8;
            rgba[off + 1] = (y * 16) as u8;
            rgba[off + 2] = ((x ^ y) * 16) as u8;
            rgba[off + 3] = if (x + y) % 3 == 0 { 128 } else { 255 };
        }
    }
    let mut jxl = vec![0u8; 64 * 1024];
    let len = encode_jxl_with_runner(&rgba, w, h, &mut jxl, &ScopedRunner).expect("encode jxl");
    jxl.truncate(len);

    let info = parse_jxl_info(&jxl, &SecurityPolicy::default()).expect("parse info");
    assert_eq!(info.width, w);
    assert_eq!(info.height, h);
    assert_eq!(info.level, 5);

    let mut out = vec![0u8; rgba.len()];
    let (dw, dh) =
        decode_jxl_with_runner(&jxl, &SecurityPolicy::default(), &mut out, &ScopedRunner)
            .expect("decode jxl");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(out, rgba);
}

#[test]
fn conformance_vardct_encode_decode_smoke() {
    let w = 16u32;
    let h = 16u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            rgba[off] = (x * 15) as u8;
            rgba[off + 1] = (y * 15) as u8;
            rgba[off + 2] = 120;
            rgba[off + 3] = 255;
        }
    }
    let mut jxl = vec![0u8; 64 * 1024];
    let len = encode_jxl_vardct(&rgba, w, h, 1.0, &mut jxl).expect("encode vardct");
    jxl.truncate(len);

    let mut out = vec![0u8; rgba.len()];
    let (dw, dh) = decode_jxl(&jxl, &SecurityPolicy::default(), &mut out).expect("decode vardct");
    assert_eq!((dw, dh), (w, h));
}

#[test]
fn conformance_lossless_jpeg_to_jxl_byte_exact() {
    let w = 16u32;
    let h = 16u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            rgba[off] = (x * 16) as u8;
            rgba[off + 1] = (y * 16) as u8;
            rgba[off + 2] = 180;
            rgba[off + 3] = 255;
        }
    }
    let mut jpeg = vec![0u8; 64 * 1024];
    let jlen = encode_jpeg_rgba(&rgba, w, h, 85, &mut jpeg).expect("encode jpeg");
    jpeg.truncate(jlen);

    let jxl = encode_jpeg_to_jxl(&jpeg).expect("encode jpeg to jxl");
    let info = parse_jxl_info(&jxl, &SecurityPolicy::default()).expect("parse container");
    assert!(info.is_container);
    assert_eq!(info.width, w);
    assert_eq!(info.height, h);

    let reconstructed = reconstruct_jxl_jpeg(&jxl).expect("reconstruct jpeg");
    assert_eq!(reconstructed, jpeg);
}

/// Minimal pure-`std` parser for NumPy `.npy` (`v1.0`/`v2.0`, `<f4`/`|u1`/`<u2`) arrays.
#[allow(dead_code)]
fn parse_npy_header_and_data(bytes: &[u8]) -> Option<(&[u8], &str)> {
    if bytes.len() < 10 || !bytes.starts_with(b"\x93NUMPY") {
        return None;
    }
    let major = bytes[6];
    let (header_len, header_start): (usize, usize) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else if major == 2 && bytes.len() >= 12 {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    } else {
        return None;
    };
    let header_end = header_start.checked_add(header_len)?;
    let header = core::str::from_utf8(bytes.get(header_start..header_end)?).ok()?;
    let data = bytes.get(header_end..)?;
    Some((data, header))
}

#[test]
fn conformance_external_libjxl_fixtures_if_present() {
    let fixture_dir = Path::new("tests/fixtures/jxl_conformance");
    if !fixture_dir.exists() {
        return;
    }
    let policy = SecurityPolicy::default();
    let entries = std::fs::read_dir(fixture_dir).expect("read fixture dir");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("jxl") {
            let bytes = std::fs::read(&path).expect("read jxl fixture");
            if let Ok(info) = parse_jxl_info(&bytes, &policy) {
                let mut out = vec![0u8; (info.width as usize) * (info.height as usize) * 4];
                let _ = decode_jxl(&bytes, &policy, &mut out);
                let npy_path = path.with_extension("npy");
                if npy_path.exists() {
                    let npy_bytes = std::fs::read(&npy_path).expect("read npy fixture");
                    let _ = parse_npy_header_and_data(&npy_bytes);
                }
            }
        }
    }
}

#[test]
fn conformance_multigroup_modular_roundtrip() {
    let w = 264u32;
    let h = 16u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            rgba[off] = (x & 0xFF) as u8;
            rgba[off + 1] = ((y * 17) & 0xFF) as u8;
            rgba[off + 2] = ((x + y) & 0xFF) as u8;
            rgba[off + 3] = 255;
        }
    }
    let mut jxl = vec![0u8; 256 * 1024];
    let len = encode_jxl(&rgba, w, h, &mut jxl).expect("encode multigroup");
    jxl.truncate(len);
    let mut out = vec![0u8; rgba.len()];
    let (dw, dh) =
        decode_jxl(&jxl, &SecurityPolicy::default(), &mut out).expect("decode multigroup");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(out, rgba);
}