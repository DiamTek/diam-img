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

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    missing_docs
)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use diam_img_codecs::{encode_png_rgba, png_crc32};
use diam_img_core::OwnedArena;

fn temp_path(name: &str) -> PathBuf {
    let pid = std::process::id();
    std::env::temp_dir().join(format!("diam_img_cli_e2e_{pid}_{name}"))
}

fn push_png_chunk(dst: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
    dst.extend_from_slice(&chunk_type);
    dst.extend_from_slice(data);
    dst.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

fn make_hostile_png(secret: &[u8]) -> Vec<u8> {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();
    let mut rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16u32 {
        for x in 0..16u32 {
            let idx = ((y * 16 + x) as usize) * 4;
            rgba[idx] = (x * 16) as u8;
            rgba[idx + 1] = (y * 16) as u8;
            rgba[idx + 2] = 128;
            rgba[idx + 3] = 255;
        }
    }
    let mut buf = vec![0u8; 64 * 1024];
    let len = encode_png_rgba(&rgba, 16, 16, &mut arena, &mut buf).expect("encode png");
    let png = &buf[..len];
    let iend = png.len() - 12;

    let mut hostile = Vec::with_capacity(png.len() + secret.len() + 64);
    hostile.extend_from_slice(&png[..iend]);
    let mut text = b"Author\0".to_vec();
    text.extend_from_slice(secret);
    push_png_chunk(&mut hostile, *b"tEXt", &text);
    hostile.extend_from_slice(&png[iend..]);
    hostile.extend_from_slice(b"<script>alert(1)</script>");
    hostile
}

fn make_png_bomb() -> Vec<u8> {
    let mut bomb = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut bomb, *b"IHDR", &ihdr);
    push_png_chunk(&mut bomb, *b"IEND", &[]);
    bomb
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn cli_sanitize_clean_inspect_paranoid_and_bomb_rejection() {
    let bin = env!("CARGO_BIN_EXE_diam-img");
    let secret = b"SECRET_EXIF_GPS_COORD";

    let in_hostile = temp_path("hostile.png");
    let out_sanitized = temp_path("sanitized.webp");
    let out_clean = temp_path("clean.png");
    let out_paranoid = temp_path("paranoid.png");
    let in_bomb = temp_path("bomb.png");
    let out_bomb = temp_path("bomb_out.webp");

    fs::write(&in_hostile, make_hostile_png(secret)).expect("write hostile");
    fs::write(&in_bomb, make_png_bomb()).expect("write bomb");

    // 1. sanitize -> WebP with --json
    let st1 = Command::new(bin)
        .args(["sanitize", "--in"])
        .arg(&in_hostile)
        .arg("--out")
        .arg(&out_sanitized)
        .args(["--json", "--no-sandbox"])
        .output()
        .expect("run sanitize");
    assert_eq!(st1.status.code(), Some(0));
    let stdout1 = String::from_utf8_lossy(&st1.stdout);
    assert!(stdout1.contains("\"input_format\":\"png\""));
    assert!(stdout1.contains("\"output_format\":\"webp\""));
    assert!(stdout1.contains("\"status\":\"ok\""));
    let clean_webp = fs::read(&out_sanitized).expect("read webp");
    assert!(clean_webp.starts_with(b"RIFF"));
    assert!(!contains_bytes(&clean_webp, secret));
    assert!(!contains_bytes(&clean_webp, b"alert(1)"));

    // 2. clean shorthand -> PNG
    let st2 = Command::new(bin)
        .arg("clean")
        .arg(&in_hostile)
        .arg(&out_clean)
        .args(["--format", "png", "--no-sandbox"])
        .output()
        .expect("run clean");
    assert_eq!(st2.status.code(), Some(0));
    let clean_png = fs::read(&out_clean).expect("read clean png");
    assert!(clean_png.starts_with(&[0x89, b'P', b'N', b'G']));
    assert!(!contains_bytes(&clean_png, secret));
    assert!(!contains_bytes(&clean_png, b"alert(1)"));

    // 3. inspect with --json (no pixel decode)
    let st3 = Command::new(bin)
        .arg("inspect")
        .arg(&in_hostile)
        .args(["--json", "--no-sandbox"])
        .output()
        .expect("run inspect");
    assert_eq!(st3.status.code(), Some(0));
    let stdout3 = String::from_utf8_lossy(&st3.stdout);
    assert!(stdout3.contains("\"input_width\":16"));
    assert!(stdout3.contains("\"stripped_trailing_bytes\":25"));

    // 4. --profile paranoid triggers micro-resampling (16x16 -> 15x15)
    let st4 = Command::new(bin)
        .args(["sanitize", "--in"])
        .arg(&in_hostile)
        .arg("--out")
        .arg(&out_paranoid)
        .args(["--profile", "paranoid", "--json", "--no-sandbox"])
        .output()
        .expect("run paranoid");
    assert_eq!(st4.status.code(), Some(0));
    let stdout4 = String::from_utf8_lossy(&st4.stdout);
    assert!(stdout4.contains("\"output_width\":15"));
    assert!(stdout4.contains("\"output_height\":15"));

    // 5. Decompression bomb must be rejected with exit code 2 (security policy)
    let st5 = Command::new(bin)
        .args(["sanitize", "--in"])
        .arg(&in_bomb)
        .arg("--out")
        .arg(&out_bomb)
        .arg("--no-sandbox")
        .output()
        .expect("run bomb");
    assert_eq!(st5.status.code(), Some(2));
    assert!(!out_bomb.exists());

    // Cleanup temporary test files
    for p in [
        &in_hostile,
        &out_sanitized,
        &out_clean,
        &out_paranoid,
        &in_bomb,
        &out_bomb,
    ] {
        let _ = fs::remove_file(p);
    }
}

#[test]
fn cli_jxl_flags_recompress_reconstruct_and_encode_options() {
    let bin = env!("CARGO_BIN_EXE_diam-img");

    // Synthesize a 16x16 JPEG for lossless jbrd recompress/reconstruct round-trip.
    let mut rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16u32 {
        for x in 0..16u32 {
            let idx = ((y * 16 + x) as usize) * 4;
            rgba[idx] = (x * 16) as u8;
            rgba[idx + 1] = (y * 16) as u8;
            rgba[idx + 2] = ((x ^ y) * 16) as u8;
            rgba[idx + 3] = 255;
        }
    }
    let mut jpg_buf = vec![0u8; 64 * 1024];
    let jpg_len = diam_img_codecs::jpeg::encode_jpeg_rgba(&rgba, 16, 16, 90, &mut jpg_buf)
        .expect("encode jpeg");
    let orig_jpg = &jpg_buf[..jpg_len];

    let in_jpg = temp_path("in.jpg");
    let out_jxl_jbrd = temp_path("recomp.jxl");
    let out_jpg_rt = temp_path("reconst.jpg");
    let out_jxl_strip = temp_path("stripped.jxl");

    fs::write(&in_jpg, orig_jpg).expect("write in.jpg");

    let st1 = Command::new(bin)
        .args(["sanitize", "--in"])
        .arg(&in_jpg)
        .arg("--out")
        .arg(&out_jxl_jbrd)
        .args(["--jxl-recompress-jpeg", "--no-sandbox"])
        .output()
        .expect("run jxl recompress");
    assert_eq!(st1.status.code(), Some(0));

    let st2 = Command::new(bin)
        .args(["sanitize", "--in"])
        .arg(&out_jxl_jbrd)
        .arg("--out")
        .arg(&out_jpg_rt)
        .args(["--jxl-reconstruct-jpeg", "--no-sandbox"])
        .output()
        .expect("run jxl reconstruct");
    assert_eq!(st2.status.code(), Some(0));
    let rt_jpg = fs::read(&out_jpg_rt).expect("read reconstructed jpg");
    assert_eq!(rt_jpg.as_slice(), orig_jpg);

    // Encode a real 16x16 Modular JXL for --jxl-strip-metadata / encode-options E2E check.
    let in_jxl = temp_path("in_mod.jxl");
    let mut jxl_buf = vec![0u8; 64 * 1024];
    let jxl_len =
        diam_img_codecs::jxl::encode_jxl(&rgba, 16, 16, &mut jxl_buf).expect("encode jxl");
    fs::write(&in_jxl, &jxl_buf[..jxl_len]).expect("write in_mod.jxl");

    let st3 = Command::new(bin)
        .args(["sanitize", "--in"])
        .arg(&in_jxl)
        .arg("--out")
        .arg(&out_jxl_strip)
        .args([
            "--jxl-strip-metadata",
            "--jxl-effort",
            "8",
            "--jxl-distance",
            "1.5",
            "--jxl-progressive",
            "--jxl-color-space",
            "srgb",
            "--no-sandbox",
        ])
        .output()
        .expect("run jxl strip/encode");
    assert_eq!(st3.status.code(), Some(0));
    let stripped = fs::read(&out_jxl_strip).expect("read stripped jxl");
    assert_ne!(stripped, [] as [u8; 0]);
    assert!(diam_img_codecs::jxl::is_jxl(&stripped));

    for p in [&in_jpg, &out_jxl_jbrd, &out_jpg_rt, &in_jxl, &out_jxl_strip] {
        let _ = fs::remove_file(p);
    }
}