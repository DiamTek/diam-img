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

//! External cross-decoder interop test and browser gallery generator (`target/jxl_interop/`).
//!
//! Generates a matrix of `diam-img`-encoded `.jxl` files (Modular, Palette, VarDCT, wide-gamut/HDR,
//! custom ICC, and lossless JPEG→JXL `jbrd`) plus an `index.html` comparison page. When `DJXL_BIN`
//! or `djxl` on `PATH` is installed, each `.jxl` file is also decoded externally and checked.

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

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use diam_img_codecs::jpeg::encode_jpeg_rgba;
use diam_img_codecs::jxl::{
    JxlEncodeColorEncoding, JxlEncodeOptions, decode_jxl, encode_jpeg_to_jxl,
    encode_jxl_with_options, reconstruct_jxl_jpeg,
};
use diam_img_core::SecurityPolicy;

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
            let idx = (((x / 8) + (y / 8)) as usize) % PALETTE.len();
            rgba.extend_from_slice(&PALETTE[idx]);
        }
    }
    rgba
}

fn compute_error_metrics(src: &[u8], dst: &[u8]) -> (u8, f64) {
    let mut max_delta = 0u8;
    let mut mse_sum = 0.0_f64;
    let n = src.len().min(dst.len()).max(1);
    for (&a, &b) in src.iter().zip(dst.iter()) {
        let d = a.abs_diff(b);
        if d > max_delta {
            max_delta = d;
        }
        let df = f64::from(d);
        mse_sum += df * df;
    }
    let mse = mse_sum / (n as f64);
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    };
    (max_delta, psnr)
}

fn detect_djxl() -> Option<PathBuf> {
    let candidate = std::env::var_os("DJXL_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("djxl"));
    let ok = Command::new(&candidate)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if ok { Some(candidate) } else { None }
}

struct GalleryEntry {
    file: String,
    mode: String,
    bytes: usize,
    bpp: f64,
    max_delta: u8,
    psnr_str: String,
}

#[test]
fn jxl_interop_matrix_and_gallery() {
    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("jxl_interop");
    fs::create_dir_all(&out_dir).expect("create target/jxl_interop");

    let w = 64u32;
    let h = 64u32;
    let pixels = f64::from(w) * f64::from(h);
    let rgb_grad = make_gradient_rgba(w, h, false);
    let rgba_grad = make_gradient_rgba(w, h, true);
    let palette_ui = make_palette_rgba(w, h);
    let policy = SecurityPolicy::default();

    let mut enc_buf = vec![0u8; 512 * 1024];
    let mut dec_buf = vec![0u8; (w * h * 4) as usize];
    let mut entries: Vec<GalleryEntry> = Vec::new();
    let mut jxl_paths: Vec<(PathBuf, bool, Option<Vec<u8>>)> = Vec::new();

    let mut record = |name: &str, mode: &str, jxl: &[u8], expected: &[u8], is_jbrd: bool| {
        let path = out_dir.join(name);
        fs::write(&path, jxl).expect("write jxl");
        let (max_delta, psnr) = if is_jbrd {
            (0, f64::INFINITY)
        } else {
            let (dw, dh) = decode_jxl(jxl, &policy, &mut dec_buf).expect("self-decode jxl");
            assert_eq!((dw, dh), (w, h), "dims mismatch for {name}");
            compute_error_metrics(expected, &dec_buf[..(dw * dh * 4) as usize])
        };
        let psnr_str = if psnr.is_infinite() {
            "∞".to_string()
        } else {
            format!("{psnr:.2} dB")
        };
        entries.push(GalleryEntry {
            file: name.to_string(),
            mode: mode.to_string(),
            bytes: jxl.len(),
            bpp: (jxl.len() as f64 * 8.0) / pixels,
            max_delta,
            psnr_str,
        });
        jxl_paths.push((
            path,
            is_jbrd,
            if is_jbrd {
                Some(expected.to_vec())
            } else {
                None
            },
        ));
    };

    // 1. Modular lossless RGB & RGBA at effort 1, 5, 9
    for effort in [1u8, 5, 9] {
        let mut opts = JxlEncodeOptions::default();
        opts.effort = effort;
        opts.lossless = true;

        let len = encode_jxl_with_options(&rgb_grad, w, h, &opts, &mut enc_buf)
            .expect("encode modular rgb");
        record(
            &format!("modular_rgb_e{effort}.jxl"),
            &format!("Modular RGB (effort={effort})"),
            &enc_buf[..len],
            &rgb_grad,
            false,
        );

        let len = encode_jxl_with_options(&rgba_grad, w, h, &opts, &mut enc_buf)
            .expect("encode modular rgba");
        record(
            &format!("modular_rgba_e{effort}.jxl"),
            &format!("Modular RGBA (effort={effort})"),
            &enc_buf[..len],
            &rgba_grad,
            false,
        );
    }

    // 2. Palette UI image
    let pal_opts = JxlEncodeOptions::default();
    let len = encode_jxl_with_options(&palette_ui, w, h, &pal_opts, &mut enc_buf)
        .expect("encode palette");
    record(
        "modular_palette_ui.jxl",
        "Modular Palette UI (lossless)",
        &enc_buf[..len],
        &palette_ui,
        false,
    );

    // 3. VarDCT lossy at distance 0.5, 1.0, 3.0 and effort 1, 5, 9
    for distance in [0.5_f32, 1.0, 3.0] {
        for effort in [1u8, 5, 9] {
            let mut opts = JxlEncodeOptions::default();
            opts.lossless = false;
            opts.distance = distance;
            opts.effort = effort;
            let len = encode_jxl_with_options(&rgb_grad, w, h, &opts, &mut enc_buf)
                .expect("encode vardct");
            let dtag = format!("{distance:.1}").replace('.', "p");
            record(
                &format!("vardct_d{dtag}_e{effort}.jxl"),
                &format!("VarDCT (d={distance:.1}, e={effort})"),
                &enc_buf[..len],
                &rgb_grad,
                false,
            );
        }
    }

    // 4. Wide-gamut / HDR / custom ICC
    for (tag, ce) in [
        ("display_p3", JxlEncodeColorEncoding::DisplayP3),
        ("rec2020_pq", JxlEncodeColorEncoding::Rec2020Pq),
        ("rec2020_hlg", JxlEncodeColorEncoding::Rec2020Hlg),
    ] {
        let mut opts = JxlEncodeOptions::default();
        opts.lossless = false;
        opts.distance = 1.0;
        opts.color_encoding = Some(ce);
        let len = encode_jxl_with_options(&rgb_grad, w, h, &opts, &mut enc_buf)
            .expect("encode wide gamut");
        record(
            &format!("vardct_{tag}.jxl"),
            &format!("VarDCT ({tag})"),
            &enc_buf[..len],
            &rgb_grad,
            false,
        );
    }

    // Custom minimal ICC header slice
    let mut custom_icc = vec![0u8; 128];
    custom_icc[..4].copy_from_slice(&(128u32).to_be_bytes());
    custom_icc[36..40].copy_from_slice(b"acsp");
    let mut icc_opts = JxlEncodeOptions::default();
    icc_opts.lossless = true;
    icc_opts.icc_profile = Some(&custom_icc);
    let len = encode_jxl_with_options(&rgb_grad, w, h, &icc_opts, &mut enc_buf)
        .expect("encode custom icc");
    record(
        "modular_custom_icc.jxl",
        "Modular (custom ICC)",
        &enc_buf[..len],
        &rgb_grad,
        false,
    );

    // 5. Lossless JPEG -> JXL (jbrd)
    let mut jpg_buf = vec![0u8; 64 * 1024];
    let jpg_len =
        encode_jpeg_rgba(&rgb_grad, w, h, 85, &mut jpg_buf).expect("encode baseline jpeg");
    let jpg_slice = &jpg_buf[..jpg_len];
    let jbrd = encode_jpeg_to_jxl(jpg_slice).expect("encode_jpeg_to_jxl");
    let roundtrip_jpg = reconstruct_jxl_jpeg(&jbrd).expect("reconstruct_jxl_jpeg");
    assert_eq!(
        roundtrip_jpg.as_slice(),
        jpg_slice,
        "jbrd reconstruction must match original JPEG byte-for-byte"
    );
    record(
        "jbrd_lossless_jpeg.jxl",
        "Lossless JPEG→JXL (jbrd)",
        &jbrd,
        jpg_slice,
        true,
    );

    // Write HTML gallery
    let mut html = String::from(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>diam-img JXL Interop Gallery</title>\
         <style>body{font-family:system-ui,sans-serif;background:#181825;color:#cdd6f4;padding:1rem}\
         .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:1rem}\
         .card{background:#1e1e2e;border:1px solid #313244;border-radius:8px;padding:0.75rem}\
         img{width:100%;image-rendering:pixelated;border-radius:4px;background:#11111b}\
         small{color:#a6adc8;display:block;margin-top:0.25rem}</style></head>\n\
         <body><h1>diam-img JXL Interop Gallery</h1><div class=\"grid\">\n",
    );
    for e in &entries {
        let _ = writeln!(
            html,
            "<div class=\"card\"><img src=\"{}\" alt=\"{}\"><strong>{}</strong>\
             <small>{} bytes · {:.2} bpp · max Δ={} · PSNR={}</small></div>",
            e.file, e.mode, e.mode, e.bytes, e.bpp, e.max_delta, e.psnr_str
        );
    }
    html.push_str("</div></body></html>");
    fs::write(out_dir.join("index.html"), html).expect("write index.html");

    // Optional external djxl cross-decoder verification
    let Some(djxl) = detect_djxl() else {
        println!(
            "jxl_interop: djxl not found on PATH (set DJXL_BIN to enable external verification); \
             generated {} files + index.html in {}",
            entries.len(),
            out_dir.display()
        );
        return;
    };

    for (path, is_jbrd, expected_jpg) in &jxl_paths {
        let ext = if *is_jbrd { "jpg" } else { "png" };
        let decoded_path = path.with_extension(format!("djxl.{ext}"));
        let status = Command::new(&djxl)
            .arg(path)
            .arg(&decoded_path)
            .status()
            .expect("run djxl");
        assert!(
            status.success(),
            "djxl failed on {} with status {status}",
            path.display()
        );
        if let Some(orig) = expected_jpg {
            let got = fs::read(&decoded_path).expect("read djxl jpg");
            assert_eq!(
                &got,
                orig,
                "djxl JPEG reconstruction mismatch on {}",
                path.display()
            );
        }
    }
}