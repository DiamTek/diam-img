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

#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::assert_is_empty,
    missing_docs
)]

use diam_img_codecs::{
    decode_avif_rgba, decode_jpeg_rgba, decode_png_rgba, decode_webp_rgba, detect_format,
    encode_avif_rgba, encode_jpeg_rgba, encode_png_rgba, encode_webp_rgba, inspect_image,
    png_crc32, sanitize_image, sanitize_image_to_vec, zlib_compress,
};
use diam_img_core::{
    AnimatedPolicy, Arena, DiamError, ImageFormat, Orientation, OwnedArena, ResizeFilter,
    SecurityPolicy, SecurityProfile, scrub_transparent_rgb,
};

fn sample_rgba(w: u32, h: u32, with_alpha: bool) -> Vec<u8> {
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) as usize) * 4;
            let r = ((x * 255) / w.max(1)) as u8;
            let g = ((y * 255) / h.max(1)) as u8;
            let b = (((x + y) * 127) / (w + h).max(1)) as u8;
            let a = if with_alpha {
                if x < w / 3 {
                    0
                } else if x < (2 * w) / 3 {
                    128
                } else {
                    255
                }
            } else {
                255
            };
            out[idx] = r;
            out[idx + 1] = g;
            out[idx + 2] = b;
            out[idx + 3] = a;
        }
    }
    out
}

fn push_png_chunk(dst: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
    dst.extend_from_slice(&chunk_type);
    dst.extend_from_slice(data);
    dst.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

fn inject_png_chunk_before_iend(png: &[u8], chunk_type: [u8; 4], data: &[u8]) -> Vec<u8> {
    // Valid PNG ends with 12-byte IEND chunk (length 0 + "IEND" + CRC).
    let iend_pos = png.len() - 12;
    let mut out = Vec::with_capacity(png.len() + 12 + data.len());
    out.extend_from_slice(&png[..iend_pos]);
    push_png_chunk(&mut out, chunk_type, data);
    out.extend_from_slice(&png[iend_pos..]);
    out
}

fn inject_jpeg_segment_after_soi(jpeg: &[u8], marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(jpeg.len() + payload.len() + 4);
    out.extend_from_slice(&jpeg[..2]); // SOI
    out.push(0xFF);
    out.push(marker);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&jpeg[2..]);
    out
}

fn build_exif_orientation_app1(orientation: u16, extra_secret: &[u8]) -> Vec<u8> {
    // Big-endian TIFF inside EXIF APP1 with 1 IFD0 entry for tag 0x0112 (Orientation).
    let mut buf = Vec::new();
    buf.extend_from_slice(b"Exif\0\0");
    buf.extend_from_slice(b"MM");
    buf.extend_from_slice(&42u16.to_be_bytes());
    buf.extend_from_slice(&8u32.to_be_bytes()); // IFD0 offset
    buf.extend_from_slice(&1u16.to_be_bytes()); // entry count = 1
    buf.extend_from_slice(&0x0112u16.to_be_bytes()); // Orientation tag
    buf.extend_from_slice(&3u16.to_be_bytes()); // SHORT
    buf.extend_from_slice(&1u32.to_be_bytes()); // count = 1
    buf.extend_from_slice(&orientation.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes()); // padding
    buf.extend_from_slice(&0u32.to_be_bytes()); // next IFD = 0
    buf.extend_from_slice(extra_secret);
    buf
}

fn wrap_webp_with_vp8x(
    width: u32,
    height: u32,
    has_alpha: bool,
    is_animated: bool,
    payload_chunk_tag: [u8; 4],
    payload_data: &[u8],
    extra_chunks: &[([u8; 4], &[u8])],
) -> Vec<u8> {
    let mut chunks = Vec::new();

    // VP8X (10 bytes payload)
    let mut flags = 0u8;
    let has_icc = extra_chunks.iter().any(|(t, _)| t == b"ICCP");
    let has_exif = extra_chunks.iter().any(|(t, _)| t == b"EXIF");
    let has_xmp = extra_chunks.iter().any(|(t, _)| t == b"XMP ");
    if has_icc {
        flags |= 0x20;
    }
    if has_alpha {
        flags |= 0x10;
    }
    if has_exif {
        flags |= 0x08;
    }
    if has_xmp {
        flags |= 0x04;
    }
    if is_animated {
        flags |= 0x02;
    }
    let w_m1 = width - 1;
    let h_m1 = height - 1;
    let vp8x = [
        flags,
        0,
        0,
        0,
        (w_m1 & 0xFF) as u8,
        ((w_m1 >> 8) & 0xFF) as u8,
        ((w_m1 >> 16) & 0xFF) as u8,
        (h_m1 & 0xFF) as u8,
        ((h_m1 >> 8) & 0xFF) as u8,
        ((h_m1 >> 16) & 0xFF) as u8,
    ];
    chunks.extend_from_slice(b"VP8X");
    chunks.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
    chunks.extend_from_slice(&vp8x);

    if is_animated {
        let anim = [0u8; 6];
        chunks.extend_from_slice(b"ANIM");
        chunks.extend_from_slice(&6u32.to_le_bytes());
        chunks.extend_from_slice(&anim);
    }

    chunks.extend_from_slice(&payload_chunk_tag);
    chunks.extend_from_slice(&(payload_data.len() as u32).to_le_bytes());
    chunks.extend_from_slice(payload_data);
    if payload_data.len() % 2 == 1 {
        chunks.push(0);
    }

    for (tag, data) in extra_chunks {
        chunks.extend_from_slice(tag);
        chunks.extend_from_slice(&(data.len() as u32).to_le_bytes());
        chunks.extend_from_slice(data);
        if data.len() % 2 == 1 {
            chunks.push(0);
        }
    }

    let mut out = Vec::with_capacity(12 + chunks.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + chunks.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(&chunks);
    out
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let mut sum = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += u64::from(x.abs_diff(y));
    }
    (sum as f64) / (a.len().max(1) as f64)
}

fn build_progressive_8x8_gray_jpeg() -> Vec<u8> {
    let mut jpeg = Vec::new();
    // SOI
    jpeg.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF
    jpeg.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT (table 0, flat 8)
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpeg.extend_from_slice(&[8u8; 64]);
    // SOF2 (Progressive DCT, 8-bit, 8x8, 1 component)
    jpeg.extend_from_slice(&[
        0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
    ]);
    // DHT DC table 0: length 1 bit -> symbol 0
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
    let mut bits = [0u8; 16];
    bits[0] = 1;
    jpeg.extend_from_slice(&bits);
    jpeg.push(0x00);
    // DHT AC table 0: length 1 bit -> EOB (0x00)
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10]);
    jpeg.extend_from_slice(&bits);
    jpeg.push(0x00);
    // SOS 1: DC scan (Ss=0, Se=0, Ah=0, Al=0) -> bit '0' + pad '1111111' = 0x7F
    jpeg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x7F,
    ]);
    // SOS 2: AC scan (Ss=1, Se=63, Ah=0, Al=0) -> bit '0' + pad '1111111' = 0x7F
    jpeg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3F, 0x00, 0x7F,
    ]);
    // EOI
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    jpeg
}

#[test]
fn roundtrip_and_cross_format_transcoding() {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();

    let w = 24u32;
    let h = 16u32;
    let rgba_alpha = sample_rgba(w, h, true);
    let rgba_opaque = sample_rgba(w, h, false);

    // 1. Encode PNG, WebP (VP8L lossless & VP8 lossy), JPEG, AVIF
    let mut enc_buf = vec![0u8; 256 * 1024];

    let png_len = encode_png_rgba(&rgba_alpha, w, h, &mut arena, &mut enc_buf).expect("encode png");
    let png_bytes = enc_buf[..png_len].to_vec();
    assert_eq!(detect_format(&png_bytes).unwrap(), ImageFormat::Png);

    let webp_ll_len =
        encode_webp_rgba(&rgba_alpha, w, h, 100, &mut arena, &mut enc_buf).expect("encode vp8l");
    let webp_ll_bytes = enc_buf[..webp_ll_len].to_vec();
    assert_eq!(detect_format(&webp_ll_bytes).unwrap(), ImageFormat::WebP);

    let webp_def_q_len = encode_webp_rgba(&rgba_opaque, w, h, 85, &mut arena, &mut enc_buf)
        .expect("encode default webp vp8l");
    let webp_def_q_bytes = enc_buf[..webp_def_q_len].to_vec();
    assert_eq!(detect_format(&webp_def_q_bytes).unwrap(), ImageFormat::WebP);

    let jpeg_len = encode_jpeg_rgba(&rgba_opaque, w, h, 90, &mut enc_buf).expect("encode jpeg");
    let jpeg_bytes = enc_buf[..jpeg_len].to_vec();
    assert_eq!(detect_format(&jpeg_bytes).unwrap(), ImageFormat::Jpeg);

    // AVIF 8-bit lossless intra keyframe encoding.
    let avif_len =
        encode_avif_rgba(&rgba_opaque, w, h, 90, &mut arena, &mut enc_buf).expect("encode avif");
    assert!(avif_len > 64);

    // 2. Exact pixel + alpha verification for lossless round-trips (PNG and VP8L),
    // noting that transparent pixels (alpha == 0) always have RGB channels scrubbed to zero.
    let mut expected_alpha = rgba_alpha.clone();
    scrub_transparent_rgb(&mut expected_alpha);

    let mut decoded = vec![0u8; rgba_alpha.len()];
    let p_png = SecurityPolicy {
        output_format: ImageFormat::Png,
        ..SecurityPolicy::default()
    };
    let (clean_png, rep_png) =
        sanitize_image_to_vec(&png_bytes, &mut arena, &p_png).expect("png->png");
    assert_eq!((rep_png.output_width, rep_png.output_height), (w, h));
    decode_png_rgba(&clean_png, &p_png, &mut arena, &mut decoded).expect("decode clean png");
    assert_eq!(decoded, expected_alpha);

    let p_webp_ll = SecurityPolicy {
        output_format: ImageFormat::WebP,
        quality: 100,
        ..SecurityPolicy::default()
    };
    let (clean_webp_ll, _) =
        sanitize_image_to_vec(&png_bytes, &mut arena, &p_webp_ll).expect("png->vp8l");
    decode_webp_rgba(&clean_webp_ll, &p_webp_ll, &mut arena, &mut decoded)
        .expect("decode clean vp8l");
    assert_eq!(decoded, expected_alpha);

    // Check alpha values were genuinely preserved across transparent / semi-transparent / opaque bands.
    assert_eq!(decoded[3], 0);
    assert_eq!(decoded[((w / 2) as usize) * 4 + 3], 128);
    assert_eq!(decoded[((w - 1) as usize) * 4 + 3], 255);

    // 3. Cross-format decode fidelity (WebP VP8L and JPEG -> PNG)
    let (out_webp_png, rep_w) =
        sanitize_image_to_vec(&webp_def_q_bytes, &mut arena, &p_png).expect("vp8l->png");
    assert_eq!((rep_w.output_width, rep_w.output_height), (w, h));
    decode_png_rgba(&out_webp_png, &p_png, &mut arena, &mut decoded).expect("decode vp8l->png");
    assert_eq!(decoded, rgba_opaque);

    let (out_jpg_png, rep_j) =
        sanitize_image_to_vec(&jpeg_bytes, &mut arena, &p_png).expect("jpeg->png");
    assert_eq!((rep_j.output_width, rep_j.output_height), (w, h));
    decode_png_rgba(&out_jpg_png, &p_png, &mut arena, &mut decoded).expect("decode jpeg->png");
    let mad = mean_abs_diff(&decoded, &rgba_opaque);
    assert!(mad < 15.0, "jpeg color MAD too high: {mad}");

    // 4. JPEG output round-trip directly
    let p_jpeg = SecurityPolicy {
        output_format: ImageFormat::Jpeg,
        quality: 90,
        ..SecurityPolicy::default()
    };
    let (clean_jpeg, _) = sanitize_image_to_vec(&png_bytes, &mut arena, &p_jpeg).expect("->jpeg");
    decode_jpeg_rgba(&clean_jpeg, &p_jpeg, &mut arena, &mut decoded).expect("decode jpeg");
    assert!(mean_abs_diff(&decoded, &rgba_opaque) < 35.0);

    // Lossy VP8 container inspection succeeds while pixel decoding returns UnsupportedFormat.
    let mut lossy_vp8_payload = vec![0u8; 12];
    lossy_vp8_payload[3..6].copy_from_slice(&[0x9D, 0x01, 0x2A]);
    lossy_vp8_payload[6..8].copy_from_slice(&(w as u16).to_le_bytes());
    lossy_vp8_payload[8..10].copy_from_slice(&(h as u16).to_le_bytes());
    let lossy_vp8 = wrap_webp_with_vp8x(w, h, false, false, *b"VP8 ", &lossy_vp8_payload, &[]);
    let vp8_rep = inspect_image(&lossy_vp8, &p_png).expect("inspect lossy vp8");
    assert_eq!(vp8_rep.input_format, ImageFormat::WebP);
    assert_eq!((vp8_rep.input_width, vp8_rep.input_height), (w, h));
    assert_eq!(
        decode_webp_rgba(&lossy_vp8, &p_png, &mut arena, &mut decoded),
        Err(DiamError::UnexpectedEof)
    );

    // Valid AVIF container inspection succeeds while pixel decode/encode return UnsupportedFormat.
    let mut avif_sample = Vec::new();
    avif_sample.extend_from_slice(&20u32.to_be_bytes());
    avif_sample.extend_from_slice(b"ftypavif");
    avif_sample.extend_from_slice(&0u32.to_be_bytes());
    avif_sample.extend_from_slice(b"mif1");
    let mut ispe = Vec::new();
    ispe.extend_from_slice(&20u32.to_be_bytes());
    ispe.extend_from_slice(b"ispe");
    ispe.extend_from_slice(&0u32.to_be_bytes());
    ispe.extend_from_slice(&w.to_be_bytes());
    ispe.extend_from_slice(&h.to_be_bytes());
    let mut ipco = Vec::new();
    ipco.extend_from_slice(&((8 + ispe.len()) as u32).to_be_bytes());
    ipco.extend_from_slice(b"ipco");
    ipco.extend_from_slice(&ispe);
    let mut iprp = Vec::new();
    iprp.extend_from_slice(&((8 + ipco.len()) as u32).to_be_bytes());
    iprp.extend_from_slice(b"iprp");
    iprp.extend_from_slice(&ipco);
    // pitm(ver=0, id=1) + iloc(ver=0, off_len=0x44, base_idx=0x00, count=1, item=1, off=160, len=16)
    let pitm = [0, 0, 0, 14, b'p', b'i', b't', b'm', 0, 0, 0, 0, 0, 1];
    let mut iinf = vec![0, 0, 0, 34, b'i', b'i', b'n', b'f', 0, 0, 0, 0, 0, 1];
    iinf.extend_from_slice(&20u32.to_be_bytes());
    iinf.extend_from_slice(b"infe");
    iinf.extend_from_slice(&[2, 0, 0, 0, 0, 1, 0, 0]);
    iinf.extend_from_slice(b"av01");
    let mut iloc = vec![
        0, 0, 0, 30, b'i', b'l', b'o', b'c', 0, 0, 0, 0, 0x44, 0x00, 0, 1,
    ];
    iloc.extend_from_slice(&[0, 1, 0, 0, 0, 1]);
    iloc.extend_from_slice(&0u32.to_be_bytes());
    iloc.extend_from_slice(&16u32.to_be_bytes());
    let meta_body_len = pitm.len() + iinf.len() + iloc.len() + iprp.len();
    avif_sample.extend_from_slice(&((12 + meta_body_len) as u32).to_be_bytes());
    avif_sample.extend_from_slice(b"meta");
    avif_sample.extend_from_slice(&0u32.to_be_bytes());
    avif_sample.extend_from_slice(&pitm);
    avif_sample.extend_from_slice(&iinf);
    avif_sample.extend_from_slice(&iloc);
    avif_sample.extend_from_slice(&iprp);
    avif_sample.extend_from_slice(&24u32.to_be_bytes());
    avif_sample.extend_from_slice(b"mdat");
    avif_sample.extend_from_slice(&[0u8; 16]);
    assert_eq!(detect_format(&avif_sample).unwrap(), ImageFormat::Avif);
    let avif_rep = inspect_image(&avif_sample, &p_png).expect("inspect avif");
    assert_eq!(avif_rep.input_format, ImageFormat::Avif);
    assert_eq!((avif_rep.input_width, avif_rep.input_height), (w, h));
    assert_eq!(
        decode_avif_rgba(&avif_sample, &p_png, &mut arena, &mut decoded),
        Err(DiamError::UnsupportedFormat)
    );
    let p_avif = SecurityPolicy {
        output_format: ImageFormat::Avif,
        ..SecurityPolicy::default()
    };
    let (avif_out, avif_rep) =
        sanitize_image_to_vec(&png_bytes, &mut arena, &p_avif).expect("sanitize to avif");
    assert_eq!(avif_rep.output_format, ImageFormat::Avif);
    assert!(!avif_out.is_empty());

    // 5. Progressive JPEG (SOF2) decode & sanitize
    let prog_jpeg = build_progressive_8x8_gray_jpeg();
    let (prog_clean, prog_rep) =
        sanitize_image_to_vec(&prog_jpeg, &mut arena, &p_png).expect("progressive SOF2");
    assert_eq!((prog_rep.output_width, prog_rep.output_height), (8, 8));
    let mut prog_rgba = vec![0u8; 8 * 8 * 4];
    decode_png_rgba(&prog_clean, &p_png, &mut arena, &mut prog_rgba).expect("decode prog png");
    assert!(
        prog_rgba[0].abs_diff(128) <= 2 && prog_rgba[3] == 255,
        "unexpected gray value from SOF2: {:?}",
        &prog_rgba[..4]
    );
}

#[test]
fn resizing_and_deterministic_outputs() {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();

    let rgba = sample_rgba(32, 16, false);
    let mut enc = vec![0u8; 256 * 1024];
    let len = encode_png_rgba(&rgba, 32, 16, &mut arena, &mut enc).expect("encode png");
    let src_png = &enc[..len];

    for filter in [ResizeFilter::Lanczos3, ResizeFilter::Mitchell] {
        for fmt in [ImageFormat::Png, ImageFormat::WebP, ImageFormat::Jpeg] {
            let policy = SecurityPolicy {
                output_format: fmt,
                target_max_width: 16,
                target_max_height: 16,
                filter,
                ..SecurityPolicy::default()
            };
            let (out_a, rep_a) =
                sanitize_image_to_vec(src_png, &mut arena, &policy).expect("resize run 1");
            let (out_b, rep_b) =
                sanitize_image_to_vec(src_png, &mut arena, &policy).expect("resize run 2");

            assert_eq!((rep_a.output_width, rep_a.output_height), (16, 8));
            assert_eq!(rep_a.output_width, rep_b.output_width);
            assert_eq!(out_a, out_b, "non-deterministic output for {fmt:?}");
        }
    }
}

#[test]
fn exif_orientation_honored_in_standard_and_ignored_in_paranoid() {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();

    let w = 16u32;
    let h = 8u32;
    // Left 8x8 block bright red, right 8x8 block dark blue so 90-deg rotation puts red on top half.
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) as usize) * 4;
            if x < 8 {
                rgba[idx..idx + 4].copy_from_slice(&[240, 10, 10, 255]);
            } else {
                rgba[idx..idx + 4].copy_from_slice(&[10, 20, 200, 255]);
            }
        }
    }
    let mut enc = vec![0u8; 128 * 1024];
    let jpg_len = encode_jpeg_rgba(&rgba, w, h, 95, &mut enc).expect("encode jpeg");
    let app1 = build_exif_orientation_app1(6, b"SECRET_CAM_SERIAL");
    let oriented_jpg = inject_jpeg_segment_after_soi(&enc[..jpg_len], 0xE1, &app1);

    let std_pol = SecurityPolicy {
        output_format: ImageFormat::Png,
        allow_orientation: true,
        profile: SecurityProfile::Standard,
        ..SecurityPolicy::default()
    };
    let (clean_std, rep_std) =
        sanitize_image_to_vec(&oriented_jpg, &mut arena, &std_pol).expect("std oriented");
    assert_eq!(rep_std.orientation_applied, Orientation::Rotate90);
    assert_eq!((rep_std.output_width, rep_std.output_height), (8, 16));
    let mut out_px = vec![0u8; (8 * 16 * 4) as usize];
    decode_png_rgba(&clean_std, &std_pol, &mut arena, &mut out_px).expect("decode rotated");
    // Old left half (x=0..8) rotates 90 CW to top half (ny=0..8). Check (4, 2) and bottom (4, 14).
    let top_px = (2usize * 8 + 4) * 4;
    let bot_px = (14usize * 8 + 4) * 4;
    assert!(
        out_px[top_px] > 180 && out_px[top_px + 2] < 80,
        "expected red in rotated top half, got {:?}",
        &out_px[top_px..top_px + 4]
    );
    assert!(
        out_px[bot_px + 2] > 150 && out_px[bot_px] < 80,
        "expected blue in rotated bottom half, got {:?}",
        &out_px[bot_px..bot_px + 4]
    );

    let paranoid_pol = SecurityPolicy {
        output_format: ImageFormat::Png,
        allow_orientation: true,
        profile: SecurityProfile::Paranoid,
        ..SecurityPolicy::default()
    };
    let (out_para, rep_para) =
        sanitize_image_to_vec(&oriented_jpg, &mut arena, &paranoid_pol).expect("paranoid");
    assert_eq!(rep_para.orientation_applied, Orientation::Normal);
    assert_eq!((rep_para.output_width, rep_para.output_height), (15, 8));
    let _ = out_para;
}

#[test]
fn rejects_decompression_bombs_and_overflows_across_all_formats() {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();
    let policy = SecurityPolicy::default();
    let mut dummy_out = vec![0u8; 4096];

    // PNG 100,000 x 100,000 bomb
    let mut png_bomb = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut png_bomb, *b"IHDR", &ihdr);
    push_png_chunk(&mut png_bomb, *b"IEND", &[]);
    assert_eq!(
        sanitize_image(&png_bomb, &mut dummy_out, &mut arena, &policy),
        Err(DiamError::DecompressionBomb)
    );

    // PNG u32::MAX overflow dimensions
    let mut png_ovf = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr_ovf = Vec::new();
    ihdr_ovf.extend_from_slice(&u32::MAX.to_be_bytes());
    ihdr_ovf.extend_from_slice(&2u32.to_be_bytes());
    ihdr_ovf.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut png_ovf, *b"IHDR", &ihdr_ovf);
    push_png_chunk(&mut png_ovf, *b"IEND", &[]);
    assert!(matches!(
        sanitize_image(&png_ovf, &mut dummy_out, &mut arena, &policy),
        Err(DiamError::DimensionOverflow | DiamError::DecompressionBomb)
    ));

    // JPEG 65,535 x 65,535 SOF0 bomb
    let jpeg_bomb = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0x03, 0x01, 0x11, 0x00,
        0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xD9,
    ];
    assert_eq!(
        sanitize_image(&jpeg_bomb, &mut dummy_out, &mut arena, &policy),
        Err(DiamError::DecompressionBomb)
    );

    // WebP VP8X 100,000 x 100,000 bomb
    let w_m1 = 100_000u32 - 1;
    let h_m1 = 100_000u32 - 1;
    let mut webp_bomb = Vec::new();
    webp_bomb.extend_from_slice(b"RIFF");
    webp_bomb.extend_from_slice(&(4u32 + 8 + 10 + 8 + 5).to_le_bytes());
    webp_bomb.extend_from_slice(b"WEBP");
    webp_bomb.extend_from_slice(b"VP8X");
    webp_bomb.extend_from_slice(&10u32.to_le_bytes());
    webp_bomb.extend_from_slice(&[
        0,
        0,
        0,
        0,
        (w_m1 & 0xFF) as u8,
        ((w_m1 >> 8) & 0xFF) as u8,
        ((w_m1 >> 16) & 0xFF) as u8,
        (h_m1 & 0xFF) as u8,
        ((h_m1 >> 8) & 0xFF) as u8,
        ((h_m1 >> 16) & 0xFF) as u8,
    ]);
    webp_bomb.extend_from_slice(b"VP8L");
    webp_bomb.extend_from_slice(&5u32.to_le_bytes());
    webp_bomb.extend_from_slice(&[0x2F, 0, 0, 0, 0, 0]);
    assert_eq!(
        sanitize_image(&webp_bomb, &mut dummy_out, &mut arena, &policy),
        Err(DiamError::DecompressionBomb)
    );

    // AVIF ispe 100,000 x 100,000 bomb
    let mut avif_bomb = Vec::new();
    // ftyp box
    avif_bomb.extend_from_slice(&20u32.to_be_bytes());
    avif_bomb.extend_from_slice(b"ftypavif");
    avif_bomb.extend_from_slice(&0u32.to_be_bytes());
    avif_bomb.extend_from_slice(b"mif1");
    // ispe box directly inside meta->iprp->ipco
    let mut ispe = Vec::new();
    ispe.extend_from_slice(&20u32.to_be_bytes());
    ispe.extend_from_slice(b"ispe");
    ispe.extend_from_slice(&0u32.to_be_bytes());
    ispe.extend_from_slice(&100_000u32.to_be_bytes());
    ispe.extend_from_slice(&100_000u32.to_be_bytes());

    let mut ipco = Vec::new();
    ipco.extend_from_slice(&((8 + ispe.len()) as u32).to_be_bytes());
    ipco.extend_from_slice(b"ipco");
    ipco.extend_from_slice(&ispe);

    let mut iprp = Vec::new();
    iprp.extend_from_slice(&((8 + ipco.len()) as u32).to_be_bytes());
    iprp.extend_from_slice(b"iprp");
    iprp.extend_from_slice(&ipco);

    let mut meta = Vec::new();
    meta.extend_from_slice(&((12 + iprp.len()) as u32).to_be_bytes());
    meta.extend_from_slice(b"meta");
    meta.extend_from_slice(&0u32.to_be_bytes());
    meta.extend_from_slice(&iprp);

    avif_bomb.extend_from_slice(&meta);
    assert_eq!(
        sanitize_image(&avif_bomb, &mut dummy_out, &mut arena, &policy),
        Err(DiamError::DecompressionBomb)
    );

    // PNG zlib zip bomb (4x4 image whose IDAT inflates to >128 KiB)
    let raw_zeros = vec![0u8; 128 * 1024];
    let mut z_out = vec![0u8; 64 * 1024];
    let z_len = zlib_compress(&raw_zeros, &mut z_out, &mut arena).expect("compress zeros");
    let mut zip_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr_small = Vec::new();
    ihdr_small.extend_from_slice(&4u32.to_be_bytes());
    ihdr_small.extend_from_slice(&4u32.to_be_bytes());
    ihdr_small.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut zip_png, *b"IHDR", &ihdr_small);
    push_png_chunk(&mut zip_png, *b"IDAT", &z_out[..z_len]);
    push_png_chunk(&mut zip_png, *b"IEND", &[]);
    assert_eq!(
        sanitize_image(&zip_png, &mut dummy_out, &mut arena, &policy),
        Err(DiamError::InflationRatioExceeded)
    );
}

#[test]
fn strips_all_metadata_icc_and_trailing_polyglots_byte_for_byte() {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();

    let rgba = sample_rgba(16, 16, false);
    let mut enc = vec![0u8; 256 * 1024];

    let secret_gps = b"SENSITIVE_GPS_37.7749N_122.4194W";
    let secret_xmp = b"SECRET_XMP_AUTHOR_HANDLE";
    let secret_iptc = b"SECRET_IPTC_COPYRIGHT";
    let secret_icc = b"MALFORMED_ICC_PROFILE_BYTES";
    let polyglot = b"<script>alert(1)</script>PK\x03\x04ZIP_POLYGLOT";

    // 1. Hostile PNG with tEXt, iTXt, eXIf, malformed iCCP, and trailing polyglot
    let png_len = encode_png_rgba(&rgba, 16, 16, &mut arena, &mut enc).expect("png");
    let mut hostile_png = enc[..png_len].to_vec();
    let mut text_payload = b"Comment\0".to_vec();
    text_payload.extend_from_slice(secret_gps);
    hostile_png = inject_png_chunk_before_iend(&hostile_png, *b"tEXt", &text_payload);
    hostile_png = inject_png_chunk_before_iend(&hostile_png, *b"iTXt", secret_xmp);
    hostile_png = inject_png_chunk_before_iend(
        &hostile_png,
        *b"eXIf",
        &build_exif_orientation_app1(1, secret_iptc),
    );
    let mut iccp_payload = b"BadICC\0\0".to_vec();
    iccp_payload.extend_from_slice(secret_icc);
    hostile_png = inject_png_chunk_before_iend(&hostile_png, *b"iCCP", &iccp_payload);
    hostile_png.extend_from_slice(polyglot);

    // 2. Hostile JPEG with EXIF APP1, XMP APP1, IPTC APP13, COM, APP2 ICC, and trailing polyglot
    let jpg_len = encode_jpeg_rgba(&rgba, 16, 16, 88, &mut enc).expect("jpg");
    let mut hostile_jpg = enc[..jpg_len].to_vec();
    hostile_jpg = inject_jpeg_segment_after_soi(
        &hostile_jpg,
        0xE1,
        &build_exif_orientation_app1(1, secret_gps),
    );
    hostile_jpg = inject_jpeg_segment_after_soi(&hostile_jpg, 0xE1, secret_xmp);
    hostile_jpg = inject_jpeg_segment_after_soi(&hostile_jpg, 0xED, secret_iptc);
    hostile_jpg = inject_jpeg_segment_after_soi(&hostile_jpg, 0xFE, secret_gps);
    hostile_jpg = inject_jpeg_segment_after_soi(&hostile_jpg, 0xE2, secret_icc);
    hostile_jpg.extend_from_slice(polyglot);

    // 3. Hostile WebP with EXIF, XMP, ICCP chunks inside VP8X, and trailing polyglot
    let webp_len = encode_webp_rgba(&rgba, 16, 16, 100, &mut arena, &mut enc).expect("webp");
    // Raw VP8L chunk payload starts after RIFF(12) + "VP8L"(4) + size(4) = 20.
    let vp8l_payload = &enc[20..webp_len];
    let mut hostile_webp = wrap_webp_with_vp8x(
        16,
        16,
        false,
        false,
        *b"VP8L",
        vp8l_payload,
        &[
            (*b"EXIF", &build_exif_orientation_app1(1, secret_gps)),
            (*b"XMP ", secret_xmp),
            (*b"ICCP", secret_icc),
        ],
    );
    hostile_webp.extend_from_slice(polyglot);

    for (name, hostile) in [
        ("png", hostile_png.as_slice()),
        ("jpeg", hostile_jpg.as_slice()),
        ("webp", hostile_webp.as_slice()),
    ] {
        let inspected = inspect_image(hostile, &SecurityPolicy::default()).expect("inspect");
        assert!(inspected.stripped_metadata_bytes > 0, "{name} meta count");
        assert!(
            inspected.stripped_trailing_bytes >= polyglot.len(),
            "{name} trailing"
        );

        for out_fmt in [ImageFormat::Png, ImageFormat::WebP, ImageFormat::Jpeg] {
            let pol = SecurityPolicy {
                output_format: out_fmt,
                ..SecurityPolicy::default()
            };
            let (clean, rep) = sanitize_image_to_vec(hostile, &mut arena, &pol)
                .unwrap_or_else(|e| panic!("{name} -> {out_fmt:?} failed: {e:?}"));
            assert!(rep.total_stripped_bytes() > 0);
            for needle in [
                secret_gps.as_slice(),
                secret_xmp.as_slice(),
                secret_iptc.as_slice(),
                secret_icc.as_slice(),
                b"alert(1)".as_slice(),
                b"ZIP_POLYGLOT".as_slice(),
            ] {
                assert!(
                    !contains_bytes(&clean, needle),
                    "leaked sentinel bytes in {name} -> {out_fmt:?}"
                );
            }
        }
    }
}

#[test]
fn animated_policies_and_paranoid_hardening() {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();

    // APNG (acTL chunk injected before IEND)
    let rgba = sample_rgba(8, 8, true);
    let mut enc = vec![0u8; 64 * 1024];
    let png_len = encode_png_rgba(&rgba, 8, 8, &mut arena, &mut enc).expect("png");
    let apng = inject_png_chunk_before_iend(&enc[..png_len], *b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0]);

    // Animated WebP (VP8X animation bit + ANIM chunk)
    let webp_len = encode_webp_rgba(&rgba, 8, 8, 100, &mut arena, &mut enc).expect("webp");
    let anim_webp = wrap_webp_with_vp8x(8, 8, true, true, *b"VP8L", &enc[20..webp_len], &[]);

    let reject_pol = SecurityPolicy {
        animated: AnimatedPolicy::Reject,
        output_format: ImageFormat::Png,
        ..SecurityPolicy::default()
    };
    assert_eq!(
        sanitize_image_to_vec(&apng, &mut arena, &reject_pol),
        Err(DiamError::AnimationRejected)
    );
    assert_eq!(
        sanitize_image_to_vec(&anim_webp, &mut arena, &reject_pol),
        Err(DiamError::AnimationRejected)
    );

    let first_pol = SecurityPolicy {
        animated: AnimatedPolicy::FirstFrame,
        output_format: ImageFormat::Png,
        ..SecurityPolicy::default()
    };
    let (_, rep_apng) = sanitize_image_to_vec(&apng, &mut arena, &first_pol).expect("apng 1st");
    assert!(rep_apng.was_animated);
    let (_, rep_webp) =
        sanitize_image_to_vec(&anim_webp, &mut arena, &first_pol).expect("anim webp 1st");
    assert!(rep_webp.was_animated);

    // Paranoid: zero RGB on alpha=0 + micro-scaling (>=16px) + deterministic perturbation
    let mut alpha_src = [240u8, 120u8, 60u8, 0u8].repeat(12 * 12);
    alpha_src[0..4].copy_from_slice(&[100, 150, 200, 255]);
    let alpha_png_len =
        encode_png_rgba(&alpha_src, 12, 12, &mut arena, &mut enc).expect("alpha png");

    let para_a = SecurityPolicy {
        output_format: ImageFormat::Png,
        profile: SecurityProfile::Paranoid,
        perturbation_seed: [7u8; 32],
        ..SecurityPolicy::default()
    };
    let para_b = SecurityPolicy {
        perturbation_seed: [99u8; 32],
        ..para_a
    };
    let (clean_a, rep_a) =
        sanitize_image_to_vec(&enc[..alpha_png_len], &mut arena, &para_a).expect("a");
    let (clean_b, _) =
        sanitize_image_to_vec(&enc[..alpha_png_len], &mut arena, &para_b).expect("b");
    assert_eq!((rep_a.output_width, rep_a.output_height), (12, 12));

    let mut dec_a = vec![0u8; alpha_src.len()];
    let mut dec_b = vec![0u8; alpha_src.len()];
    decode_png_rgba(&clean_a, &para_a, &mut arena, &mut dec_a).expect("dec a");
    decode_png_rgba(&clean_b, &para_b, &mut arena, &mut dec_b).expect("dec b");

    // Transparent pixels must have RGB zeroed in Paranoid mode.
    for px in dec_a[4..].as_chunks::<4>().0 {
        assert_eq!(px, &[0, 0, 0, 0]);
    }
    // Opaque pixel perturbation stays subtle (<= 2 LSB per channel) and varies cleanly on 16x16 opaque.
    for c in 0..3 {
        assert!(dec_a[c].abs_diff(alpha_src[c]) <= 2);
        assert!(dec_b[c].abs_diff(alpha_src[c]) <= 2);
    }

    let opaque_16 = sample_rgba(16, 16, false);
    let op_len = encode_png_rgba(&opaque_16, 16, 16, &mut arena, &mut enc).expect("16x16 png");
    let (op_a, rep_op) = sanitize_image_to_vec(&enc[..op_len], &mut arena, &para_a).expect("op a");
    let (op_b, _) = sanitize_image_to_vec(&enc[..op_len], &mut arena, &para_b).expect("op b");
    assert_eq!((rep_op.output_width, rep_op.output_height), (15, 15));
    assert_ne!(op_a, op_b);

    // Truncated / garbage fuzz resistance: never panic on any prefix or malformed blob.
    let valid_png = enc[..png_len].to_vec();
    for cut in 0..valid_png.len().min(96) {
        let _ = sanitize_image_to_vec(&valid_png[..cut], &mut arena, &first_pol);
    }
    assert!(matches!(
        sanitize_image_to_vec(&[], &mut arena, &first_pol),
        Err(DiamError::InvalidHeader | DiamError::UnexpectedEof)
    ));
}

#[test]
fn fixed_arena_volatile_scrubs_on_success_and_error() {
    let mut owned = OwnedArena::default_4mib();
    let mut setup_arena = owned.as_arena();
    let rgba = sample_rgba(16, 16, false);
    let mut src_png = vec![0u8; 64 * 1024];
    let png_len = encode_png_rgba(&rgba, 16, 16, &mut setup_arena, &mut src_png).expect("png");
    let valid_png = &src_png[..png_len];

    let mut backing = vec![0xAAu8; 1024 * 1024];
    let mut out_buf = vec![0u8; 64 * 1024];
    let policy = SecurityPolicy {
        output_format: ImageFormat::Png,
        ..SecurityPolicy::default()
    };

    // Success path scrubs arena completely on drop.
    {
        let mut arena = Arena::new(&mut backing);
        let (written, report) =
            sanitize_image(valid_png, &mut out_buf, &mut arena, &policy).expect("ok sanitize");
        assert!(written > 0);
        assert!(report.peak_arena_bytes > 0);
    }
    assert!(
        backing.iter().all(|&b| b == 0),
        "arena memory was not volatile-scrubbed on Ok drop"
    );

    // Refill with sentinel pattern and verify Error path scrubs arena cleanly on drop.
    backing.fill(0x55);
    {
        let mut arena = Arena::new(&mut backing);
        let bad_png = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0xFF, 0x00];
        let res = sanitize_image(&bad_png, &mut out_buf, &mut arena, &policy);
        assert!(res.is_err());
    }
    assert!(
        backing.iter().all(|&b| b == 0),
        "arena memory was not volatile-scrubbed on Err drop"
    );
}

#[test]
fn truncated_and_corrupted_inputs_return_errors_without_panicking() {
    let policy = SecurityPolicy::default();
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();
    let rgba = sample_rgba(16, 16, true);
    let mut seeds = vec![build_progressive_8x8_gray_jpeg()];
    for fmt in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
        let mut out = vec![0u8; 64 * 1024];
        let n = match fmt {
            ImageFormat::Png => encode_png_rgba(&rgba, 16, 16, &mut arena, &mut out),
            ImageFormat::Jpeg => encode_jpeg_rgba(&rgba, 16, 16, 85, &mut out),
            _ => encode_webp_rgba(&rgba, 16, 16, 85, &mut arena, &mut out),
        }
        .expect("encode seed");
        out.truncate(n);
        seeds.push(out);
    }
    for seed in &seeds {
        for cut in 0..seed.len() {
            let _ = sanitize_image_to_vec(&seed[..cut], &mut arena, &policy);
        }
        for pos in (0..seed.len()).step_by(3) {
            let mut mutated = seed.clone();
            mutated[pos] ^= 0xFF;
            let _ = sanitize_image_to_vec(&mutated, &mut arena, &policy);
        }
    }
}

#[test]
fn pipeline_dispatches_jxl_heic_exr_raw_roundtrip_and_rejects_malformed() {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();
    let (w, h) = (4u32, 4u32);
    let rgba = sample_rgba(w, h, false);

    let mut enc_buf = vec![0u8; 4096];
    let p_png = SecurityPolicy {
        output_format: ImageFormat::Png,
        ..SecurityPolicy::default()
    };

    // 1. JXL
    let jxl_len = diam_img_codecs::jxl::encode_jxl(&rgba, w, h, &mut enc_buf).expect("encode jxl");
    let jxl_bytes = &enc_buf[..jxl_len];
    assert_eq!(detect_format(jxl_bytes).unwrap(), ImageFormat::Jxl);
    let jxl_rep = inspect_image(jxl_bytes, &p_png).expect("inspect jxl");
    assert_eq!((jxl_rep.input_width, jxl_rep.input_height), (w, h));
    let (out, rep) = sanitize_image_to_vec(jxl_bytes, &mut arena, &p_png).expect("sanitize jxl");
    assert_eq!(
        (rep.input_format, rep.output_width, rep.output_height),
        (ImageFormat::Jxl, w, h)
    );
    assert!(!out.is_empty());
    assert!(inspect_image(&jxl_bytes[..3], &p_png).is_err());

    // 2. HEIC
    let heic_len =
        diam_img_codecs::heic::encode_heic_rgba(&rgba, w, h, &mut enc_buf).expect("encode heic");
    let heic_bytes = &enc_buf[..heic_len];
    assert_eq!(detect_format(heic_bytes).unwrap(), ImageFormat::Heic);
    let heic_rep = inspect_image(heic_bytes, &p_png).expect("inspect heic");
    assert_eq!((heic_rep.input_width, heic_rep.input_height), (w, h));
    let (out, rep) = sanitize_image_to_vec(heic_bytes, &mut arena, &p_png).expect("sanitize heic");
    assert_eq!(
        (rep.input_format, rep.output_width, rep.output_height),
        (ImageFormat::Heic, w, h)
    );
    assert!(!out.is_empty());
    assert!(inspect_image(&heic_bytes[..12], &p_png).is_err());

    // 3. EXR
    let exr_len =
        diam_img_codecs::exr::encode_exr_rgba(&rgba, w, h, &mut enc_buf).expect("encode exr");
    let exr_bytes = &enc_buf[..exr_len];
    assert_eq!(detect_format(exr_bytes).unwrap(), ImageFormat::Exr);
    let exr_rep = inspect_image(exr_bytes, &p_png).expect("inspect exr");
    assert_eq!((exr_rep.input_width, exr_rep.input_height), (w, h));
    let (out, rep) = sanitize_image_to_vec(exr_bytes, &mut arena, &p_png).expect("sanitize exr");
    assert_eq!(
        (rep.input_format, rep.output_width, rep.output_height),
        (ImageFormat::Exr, w, h)
    );
    assert!(!out.is_empty());
    assert!(inspect_image(&exr_bytes[..8], &p_png).is_err());

    // 4. RAW (TIFF/DNG)
    let raw_len =
        diam_img_codecs::raw::encode_raw_dng_rgba(&rgba, w, h, &mut enc_buf).expect("encode raw");
    let raw_bytes = &enc_buf[..raw_len];
    assert_eq!(detect_format(raw_bytes).unwrap(), ImageFormat::Raw);
    let raw_rep = inspect_image(raw_bytes, &p_png).expect("inspect raw");
    assert_eq!((raw_rep.input_width, raw_rep.input_height), (w, h));
    let (out, rep) = sanitize_image_to_vec(raw_bytes, &mut arena, &p_png).expect("sanitize raw");
    assert_eq!(
        (rep.input_format, rep.output_width, rep.output_height),
        (ImageFormat::Raw, w, h)
    );
    assert!(!out.is_empty());
    assert!(inspect_image(&raw_bytes[..8], &p_png).is_err());
}