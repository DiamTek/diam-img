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

#[cfg(feature = "std")]
extern crate std;

pub mod avif;
pub mod bitstream;
pub mod deflate;
pub mod jpeg;
pub mod pipeline;
pub mod png;
pub mod webp;

pub use avif::{decode_avif_rgba, encode_avif_rgba, inspect_avif};
pub use deflate::{adler32, zlib_compress, zlib_decompress, zlib_decompress_streaming};
pub use jpeg::{decode_jpeg_rgba, encode_jpeg_rgba, inspect_jpeg};
#[cfg(feature = "std")]
pub use pipeline::sanitize_image_to_vec;
pub use pipeline::{detect_format, inspect_image, sanitize_image};
pub use png::{decode_png_rgba, encode_png_rgba, inspect_png, png_crc32};
pub use webp::{decode_webp_rgba, encode_webp_rgba, inspect_webp};