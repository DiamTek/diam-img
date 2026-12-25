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

#![no_main]

use diam_img_codecs::jxl::{
    JxlStreamDecoder, decode_jxl, encode_jpeg_to_jxl, encode_jxl, encode_jxl_vardct,
    extract_jxl_metadata_boxes, is_jxl, parse_jxl_info, reconstruct_jxl_jpeg,
};
use diam_img_core::SecurityPolicy;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut policy = SecurityPolicy::default();
    policy.max_width = 512;
    policy.max_height = 512;
    policy.max_pixels = 512 * 512;

    let _ = is_jxl(data);
    let _ = parse_jxl_info(data, &policy);
    let _ = extract_jxl_metadata_boxes(data, &policy);
    let _ = reconstruct_jxl_jpeg(data);
    let mut stream = JxlStreamDecoder::new(policy);
    for chunk in data.chunks(16) {
        if stream.push(chunk).is_err() {
            break;
        }
    }
    let _ = stream.take_preview();
    if let Ok(jxl) = encode_jpeg_to_jxl(data) {
        let _ = reconstruct_jxl_jpeg(&jxl);
    }

    let mut dst_rgba = vec![0u8; 512 * 512 * 4];
    let _ = decode_jxl(data, &policy, &mut dst_rgba);

    // Round-trip encode/decode invariants on small fuzzed images.
    if data.len() >= 2 {
        let w = u32::from(data[0] % 32) + 1;
        let h = u32::from(data[1] % 32) + 1;
        let need = (w as usize) * (h as usize) * 4;
        if let Some(rgba) = data.get(2..2 + need) {
            let mut out = vec![0u8; need.saturating_add(4096)];
            if let Ok(len) = encode_jxl(rgba, w, h, &mut out) {
                let mut rt = vec![0u8; need];
                if let Ok((rw, rh)) = decode_jxl(&out[..len], &policy, &mut rt) {
                    assert_eq!((rw, rh), (w, h));
                    assert_eq!(&rt[..], rgba);
                }
            }
            if let Ok(vlen) = encode_jxl_vardct(rgba, w, h, 85, &mut out) {
                let mut rt = vec![0u8; need];
                let _ = decode_jxl(&out[..vlen], &policy, &mut rt);
            }
        }
    }
});