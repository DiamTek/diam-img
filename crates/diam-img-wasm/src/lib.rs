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

//! Zero-dependency WebAssembly (`wasm32`) bindings for client-side image sanitization.

#![allow(unsafe_code)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        missing_docs
    )
)]

use diam_img_codecs::sanitize_image_to_vec;
use diam_img_core::{
    DEFAULT_ARENA_BYTES, ImageFormat, OwnedArena, SecurityPolicy, SecurityProfile,
};

/// Sanitizes an untrusted image buffer into a clean `Vec<u8>` in WebAssembly or host Rust.
pub fn sanitize_bytes(
    input: &[u8],
    output_format: u8,
    quality: u8,
    paranoid: bool,
) -> Result<Vec<u8>, u32> {
    let policy = SecurityPolicy {
        output_format: ImageFormat::from_u8(output_format)
            .map_err(diam_img_core::DiamError::status_code)?,
        quality: quality.clamp(1, 100),
        profile: if paranoid {
            SecurityProfile::Paranoid
        } else {
            SecurityProfile::Standard
        },
        ..SecurityPolicy::default()
    };
    let mut owned = OwnedArena::try_new(DEFAULT_ARENA_BYTES).ok_or(6u32)?;
    let mut arena = owned.as_arena();
    let (out, _) = sanitize_image_to_vec(input, &mut arena, &policy)
        .map_err(diam_img_core::DiamError::status_code)?;
    Ok(out)
}

/// Losslessly transcodes a JPEG bitstream into an ISOBMFF JXL (`jbrd` + `jxlc`) container.
pub fn encode_jpeg_to_jxl_bytes(jpeg: &[u8]) -> Result<Vec<u8>, u32> {
    diam_img_codecs::jxl::encode_jpeg_to_jxl(jpeg).map_err(diam_img_core::DiamError::status_code)
}

/// Reconstructs the exact original JPEG bytes from a `jbrd` ISOBMFF JXL container.
pub fn reconstruct_jxl_jpeg_bytes(jxl: &[u8]) -> Result<Vec<u8>, u32> {
    diam_img_codecs::jxl::reconstruct_jxl_jpeg(jxl).map_err(diam_img_core::DiamError::status_code)
}

/// Extracts metadata box lengths (`exif_len`, `xml_len`, `jumb_len`) from a JXL container.
pub fn extract_jxl_metadata_lengths(jxl: &[u8]) -> Result<(usize, usize, usize), u32> {
    let policy = SecurityPolicy::default();
    let boxes = diam_img_codecs::jxl::extract_jxl_metadata_boxes(jxl, &policy)
        .map_err(diam_img_core::DiamError::status_code)?;
    Ok((
        boxes.exif.as_ref().map_or(0, Vec::len),
        boxes.xml.as_ref().map_or(0, Vec::len),
        boxes.jumbf.as_ref().map_or(0, Vec::len),
    ))
}

/// Allocates `len` bytes in linear memory for host/JS callers.
#[unsafe(no_mangle)]
pub extern "C" fn diam_wasm_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

/// Frees a buffer previously allocated by [`diam_wasm_alloc`].
///
/// # Safety
/// `ptr` and `len` must match a prior [`diam_wasm_alloc`] call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diam_wasm_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        // SAFETY: Caller guarantees `ptr` was allocated by `diam_wasm_alloc(len)`.
        unsafe {
            drop(Vec::from_raw_parts(ptr, 0, len));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use diam_img_codecs::encode_png_rgba;

    #[test]
    fn wasm_sanitize_bytes_round_trip() {
        let pixels = [255u8; 4 * 4 * 4];
        let mut owned = OwnedArena::try_new(DEFAULT_ARENA_BYTES).expect("arena");
        let mut arena = owned.as_arena();
        let mut png = vec![0u8; 4096];
        let n = encode_png_rgba(&pixels, 4, 4, &mut arena, &mut png).expect("encode png");
        let clean = sanitize_bytes(&png[..n], 2, 85, false).expect("sanitize");
        assert!(clean.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}