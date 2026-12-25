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

//! Generates the `fuzz/corpus/fuzz_jxl/` seed corpus from `tests/fixtures/jxl_conformance/`
//! plus synthesized edge-case JXL containers and codestreams.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::pedantic,
    clippy::unwrap_used,
    missing_docs
)]

use std::fs;
use std::path::Path;

use diam_img_codecs::jpeg::encode_jpeg_rgba;
use diam_img_codecs::jxl::{
    JxlEncodeColorEncoding, JxlEncodeOptions, encode_jpeg_to_jxl, encode_jxl_with_options,
};

const JXL_SIG_BOX: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn make_ftyp_box() -> Vec<u8> {
    let mut payload = Vec::with_capacity(12);
    payload.extend_from_slice(b"jxl ");
    payload.extend_from_slice(&0u32.to_be_bytes());
    payload.extend_from_slice(b"jxl ");
    make_box(b"ftyp", &payload)
}

fn wrap_jxlp_container(codestream: &[u8], chunk_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&JXL_SIG_BOX);
    out.extend_from_slice(&make_ftyp_box());
    let chunks: Vec<&[u8]> = codestream.chunks(chunk_size.max(1)).collect();
    for (i, chunk) in chunks.iter().enumerate() {
        let is_last = i + 1 == chunks.len();
        let seq = (i as u32) | if is_last { 0x8000_0000 } else { 0 };
        let mut payload = Vec::with_capacity(4 + chunk.len());
        payload.extend_from_slice(&seq.to_be_bytes());
        payload.extend_from_slice(chunk);
        out.extend_from_slice(&make_box(b"jxlp", &payload));
    }
    out
}

fn make_gradient_rgba(w: u32, h: u32, with_alpha: bool) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255) / w.max(1)) as u8;
            let g = ((y * 255) / h.max(1)) as u8;
            let b = (((x + y) * 127) / (w + h).max(1)) as u8;
            let a = if with_alpha {
                ((x * 255) / w.max(1)) as u8
            } else {
                255
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    rgba
}

fn make_palette_rgba(w: u32, h: u32) -> Vec<u8> {
    const PALETTE: [[u8; 4]; 8] = [
        [24, 24, 37, 255],
        [243, 139, 168, 255],
        [166, 227, 161, 255],
        [137, 180, 250, 255],
        [249, 226, 175, 255],
        [203, 166, 247, 255],
        [148, 226, 213, 255],
        [205, 214, 244, 255],
    ];
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let idx = (((x / 4) + (y / 4)) as usize) % PALETTE.len();
            rgba.extend_from_slice(&PALETTE[idx]);
        }
    }
    rgba
}

fn write_seed(dir: &Path, name: &str, bytes: &[u8]) {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

fn main() {
    let corpus_dir = Path::new("fuzz/corpus/fuzz_jxl");
    fs::create_dir_all(corpus_dir).expect("create fuzz/corpus/fuzz_jxl");

    let mut copied = 0usize;
    let conf_dir = Path::new("tests/fixtures/jxl_conformance");
    if conf_dir.is_dir() {
        for entry in fs::read_dir(conf_dir).expect("read conformance dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("jxl")
                && let Some(fname) = path.file_name()
            {
                let dst = corpus_dir.join(fname);
                if fs::copy(&path, &dst).is_ok() {
                    copied += 1;
                }
            }
        }
    }

    let mut out = vec![0u8; 256 * 1024];

    // 1. Bare Modular lossless codestream + jxlp fragmented container
    let grad = make_gradient_rgba(32, 32, false);
    let mod_opts = JxlEncodeOptions::default();
    if let Ok(len) = encode_jxl_with_options(&grad, 32, 32, &mod_opts, &mut out) {
        let cs = &out[..len];
        write_seed(corpus_dir, "seed_modular_32x32.jxl", cs);
        let jxlp = wrap_jxlp_container(cs, 64);
        write_seed(corpus_dir, "seed_container_jxlp.jxl", &jxlp);

        // 2. Container with brob metadata box (uncompressed Exif payload)
        let mut brob = Vec::new();
        brob.extend_from_slice(&JXL_SIG_BOX);
        brob.extend_from_slice(&make_ftyp_box());
        let mut brob_payload = Vec::from(&b"Exif"[..]);
        brob_payload.extend_from_slice(b"Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0");
        brob.extend_from_slice(&make_box(b"brob", &brob_payload));
        brob.extend_from_slice(&make_box(b"jxlc", cs));
        write_seed(corpus_dir, "seed_container_brob.jxl", &brob);

        // 3. Container with jhgm gain-map metadata box
        let mut jhgm = Vec::new();
        jhgm.extend_from_slice(&JXL_SIG_BOX);
        jhgm.extend_from_slice(&make_ftyp_box());
        let mut jhgm_payload = vec![0u8; 2];
        jhgm_payload.extend_from_slice(&(cs.len() as u16).to_be_bytes());
        jhgm_payload.extend_from_slice(cs);
        jhgm.extend_from_slice(&make_box(b"jhgm", &jhgm_payload));
        jhgm.extend_from_slice(&make_box(b"jxlc", cs));
        write_seed(corpus_dir, "seed_container_jhgm.jxl", &jhgm);
    }

    // 4. Lossless JPEG-to-JXL (jbrd) container
    let mut jpg_buf = vec![0u8; 64 * 1024];
    if let Ok(jlen) = encode_jpeg_rgba(&grad, 32, 32, 85, &mut jpg_buf)
        && let Ok(jbrd) = encode_jpeg_to_jxl(&jpg_buf[..jlen])
    {
        write_seed(corpus_dir, "seed_container_jbrd.jxl", &jbrd);
    }

    // 5. VarDCT lossy codestream (YCbCr / XYB exercise)
    let mut vardct_opts = JxlEncodeOptions::default();
    vardct_opts.lossless = false;
    vardct_opts.distance = 1.0;
    vardct_opts.color_encoding = Some(JxlEncodeColorEncoding::DisplayP3);
    if let Ok(len) = encode_jxl_with_options(&grad, 32, 32, &vardct_opts, &mut out) {
        write_seed(corpus_dir, "seed_vardct_display_p3.jxl", &out[..len]);
    }

    // 6. Palette UI image
    let pal = make_palette_rgba(32, 32);
    if let Ok(len) = encode_jxl_with_options(&pal, 32, 32, &mod_opts, &mut out) {
        write_seed(corpus_dir, "seed_palette_ui.jxl", &out[..len]);
    }

    // 7. Alpha-associated RGBA image
    let alpha_rgba = make_gradient_rgba(32, 32, true);
    if let Ok(len) = encode_jxl_with_options(&alpha_rgba, 32, 32, &mod_opts, &mut out) {
        write_seed(corpus_dir, "seed_alpha_rgba.jxl", &out[..len]);
    }

    // 8. Minimal orientation=6 synthetic header seed
    let mut orient6 = Vec::from([0xFFu8, 0x0A]);
    // 1-bit div8=1, 5-bit h=(8*1), 3-bit ratio=1 (square 8x8), then metadata bits with orientation=6
    orient6.extend_from_slice(&[0x01, 0x02, 0x06, 0x00, 0x00, 0x00]);
    write_seed(corpus_dir, "seed_orientation_6.jxl", &orient6);

    println!(
        "Seeded fuzz/corpus/fuzz_jxl/ ({copied} conformance fixtures + 9 synthesized edge-case seeds)"
    );
}