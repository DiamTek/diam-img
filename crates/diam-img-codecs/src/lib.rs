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

//! Pure-Rust `#![no_std]` `#![forbid(unsafe_code)]` streaming image codecs and
//! sanitization pipeline.
//!
//! Supports decoding and canonical metadata-free re-encoding across PNG, JPEG (Baseline &
//! Progressive), and lossless WebP (`VP8L`), plus header and container security inspection for
//! lossy WebP (`VP8`/`VP8X`/`ALPH`) and AVIF (ISOBMFF).
//!
//! # Examples
//!
//! ```
//! use diam_img_codecs::{encode_png_rgba, inspect_image, sanitize_image};
//! use diam_img_core::{Arena, ImageFormat, SecurityPolicy};
//!
//! let mut backing = [0u8; 512 * 1024];
//! let mut arena = Arena::new(&mut backing);
//!
//! let rgba = [255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
//! let mut png_buf = [0u8; 4096];
//! let png_len = encode_png_rgba(&rgba, 2, 2, &mut arena, &mut png_buf).expect("encode png");
//!
//! let mut policy = SecurityPolicy::default();
//! policy.output_format = ImageFormat::Png;
//! let report = inspect_image(&png_buf[..png_len], &policy).expect("inspect png");
//! assert_eq!(report.input_width, 2);
//!
//! let mut clean_buf = [0u8; 4096];
//! let (clean_len, _) = sanitize_image(&png_buf[..png_len], &mut clean_buf, &mut arena, &policy)
//!     .expect("sanitize png");
//! assert!(clean_len > 0);
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic
    )
)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        clippy::large_stack_arrays,
        missing_docs
    )
)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(any(test, feature = "std"))]
extern crate std;

pub mod av1;
pub mod avif;
pub mod bitstream;
pub mod bmp;
pub mod dds;
pub mod deflate;
pub mod exr;
pub mod gif;
pub mod hdr;
pub mod heic;
pub mod ico;
pub mod jpeg;
pub mod jxl;
pub mod ktx2;
pub mod pipeline;
pub mod png;
pub mod pnm;
pub mod qoi;
pub mod raw;
pub mod svg;
pub mod tga;
pub mod tiff;
pub mod vp8;
pub mod webp;

pub use avif::{decode_avif_rgba, encode_avif_rgba, inspect_avif};
pub use deflate::{adler32, zlib_compress, zlib_decompress, zlib_decompress_streaming};
pub use jpeg::{decode_jpeg_rgba, encode_jpeg_rgba, inspect_jpeg};
#[cfg(feature = "alloc")]
pub use jxl::encode_jpeg_to_jxl;
#[cfg(feature = "alloc")]
pub use jxl::encode_jxl_vardct;
#[cfg(feature = "alloc")]
pub use jxl::reconstruct_jxl_jpeg;
pub use jxl::{
    JxlParallelRunner, SequentialJxlRunner, decode_jxl_with_runner,
    encode_jxl_with_options_and_runner, encode_jxl_with_runner,
};
pub use pipeline::{detect_format, inspect_image, sanitize_image, sanitize_image_with_jxl_runner};
#[cfg(feature = "std")]
pub use pipeline::{sanitize_image_to_vec, sanitize_image_to_vec_with_jxl_runner};
pub use png::{decode_png_rgba, encode_png_rgba, inspect_png, png_crc32};
pub use webp::{decode_webp_rgba, encode_webp_rgba, inspect_webp};