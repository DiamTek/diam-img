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

//! Pure-Rust `#![no_std]` security core for `diam-img`.
//!
//! Provides fixed-RAM arena allocation, volatile memory scrubbing, cryptographic hashing
//! (`SHA-256` and `BLAKE3`), hash-verified canonical color profile matching, bounded EXIF
//! orientation transforms, anti-steganography defenses, and separable SIMD image resampling.
//!
//! # Examples
//!
//! ```
//! use diam_img_core::{Arena, SecurityPolicy};
//!
//! let mut backing = [0u8; 4096];
//! let mut arena = Arena::new(&mut backing);
//! let policy = SecurityPolicy::default();
//!
//! assert!(policy.validate_dimensions(1920, 1080).is_ok());
//! let scratch = arena.alloc_bytes(256).expect("arena capacity");
//! assert_eq!(scratch.len(), 256);
//! ```

#![no_std]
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

#[forbid(unsafe_code)]
pub mod arena;
#[forbid(unsafe_code)]
pub mod error;
#[forbid(unsafe_code)]
pub mod hash;
#[forbid(unsafe_code)]
pub mod icc;
#[forbid(unsafe_code)]
pub mod ops;
#[forbid(unsafe_code)]
pub mod orientation;
#[forbid(unsafe_code)]
pub mod policy;
pub mod simd;
#[forbid(unsafe_code)]
pub mod stego;
pub mod zeroize;

#[cfg(feature = "std")]
pub use arena::OwnedArena;
pub use arena::{Arena, ArenaCheckpoint, DEFAULT_ARENA_BYTES};
pub use error::DiamError;
pub use hash::{Blake3, Sha256, encode_hex_32};
pub use icc::{
    CanonicalColorSpace, canonical_profile_digest, convert_linear_to_srgb, identify_icc_profile,
    linear_to_srgb_u8, normalize_rgba_pixel, srgb_u8_to_linear,
};
pub use orientation::{Orientation, apply_orientation, parse_exif_orientation};
pub use policy::{
    AnimatedPolicy, ImageFormat, ImageMetadataReport, ResizeFilter, SecurityPolicy,
    SecurityProfile, checked_pixel_count, checked_rgba_bytes, compute_target_dimensions,
};
pub use simd::{
    accumulate_weighted_row, linear_premul_to_srgb_row, required_ring_rows,
    resample_row_horizontal, resize_rgba_in_arena,
};
pub use stego::{
    ChaCha20Rng, apply_paranoid_perturbation, paranoid_target_dimensions, scrub_transparent_rgb,
};
pub use zeroize::{ZeroizeGuard, volatile_zero, volatile_zero_f32};

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::large_stack_arrays,
    missing_docs
)]
mod tests {
    use super::*;

    #[test]
    fn arena_enforces_hard_ceiling_and_volatile_scrubs() {
        let mut backing = [0xAAu8; 512];
        {
            let mut arena = Arena::new(&mut backing);
            assert_eq!(arena.capacity(), 512);
            let res = arena.with_alloc(128, |buf, sub| {
                buf.fill(0x55);
                let inner = sub.alloc_bytes(64)?;
                inner.fill(0x33);
                assert!(sub.alloc_bytes(400).is_err());
                Ok(())
            });
            assert!(res.is_ok());
            assert!(arena.peak() >= 192);
        }
        assert!(backing.iter().all(|&b| b == 0));
    }

    #[test]
    fn decompression_bomb_and_overflow_rejected() {
        let policy = SecurityPolicy::default();
        assert_eq!(
            policy.validate_dimensions(100_000, 100_000),
            Err(DiamError::DecompressionBomb)
        );
        assert_eq!(
            policy.validate_dimensions(0, 100),
            Err(DiamError::InvalidHeader)
        );
        assert_eq!(
            checked_rgba_bytes(u32::MAX, u32::MAX, 4),
            Err(DiamError::DimensionOverflow)
        );
    }

    #[test]
    fn sha256_official_vectors() {
        let empty = encode_hex_32(&Sha256::digest(b""));
        assert_eq!(
            &empty,
            b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let abc = encode_hex_32(&Sha256::digest(b"abc"));
        assert_eq!(
            &abc,
            b"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn blake3_official_vectors() {
        let empty = encode_hex_32(&Blake3::digest(b""));
        assert_eq!(
            &empty,
            b"af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        let abc = encode_hex_32(&Blake3::digest(b"abc"));
        assert_eq!(
            &abc,
            b"6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
    }

    #[test]
    fn blake3_multi_chunk_streaming_matches_oneshot() {
        let mut data = [0u8; 2500];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let oneshot = Blake3::digest(&data);
        let mut h = Blake3::new();
        h.update(&data[..777]);
        h.update(&data[777..1500]);
        h.update(&data[1500..]);
        assert_eq!(oneshot, h.finalize());
    }

    #[test]
    fn simd_accumulate_matches_scalar() {
        let mut dst_simd = [1.0f32; 37];
        let mut dst_scalar = [1.0f32; 37];
        let mut src = [0.0f32; 37];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i as f32) * 0.25 - 2.0;
        }
        accumulate_weighted_row(&mut dst_simd, &src, 0.375);
        simd::scalar::accumulate_weighted_row_scalar(&mut dst_scalar, &src, 0.375);
        for (a, b) in dst_simd.iter().zip(dst_scalar.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn resize_in_arena_preserves_solid_color() {
        let src_w = 16u32;
        let src_h = 16u32;
        let dst_w = 8u32;
        let dst_h = 8u32;
        let mut src = [0u8; 16 * 16 * 4];
        for px in src.as_chunks_mut::<4>().0 {
            *px = [40, 140, 220, 255];
        }
        let mut dst = [0u8; 8 * 8 * 4];
        let mut backing = [0u8; 256 * 1024];
        let mut arena = Arena::new(&mut backing);
        resize_rgba_in_arena(
            &src,
            src_w,
            src_h,
            dst_w,
            dst_h,
            ResizeFilter::Lanczos3,
            &mut arena,
            &mut dst,
        )
        .expect("resize succeeds");

        for px in dst.as_chunks::<4>().0 {
            assert!((i16::from(px[0]) - 40).abs() <= 1);
            assert!((i16::from(px[1]) - 140).abs() <= 1);
            assert!((i16::from(px[2]) - 220).abs() <= 1);
            assert_eq!(px[3], 255);
        }
    }

    #[test]
    fn exif_orientation_bounded_parser_handles_malicious_ifd() {
        let mut malformed = [0u8; 24];
        malformed[..6].copy_from_slice(b"Exif\0\0");
        malformed[6..8].copy_from_slice(b"II");
        malformed[8..10].copy_from_slice(&42u16.to_le_bytes());
        malformed[10..14].copy_from_slice(&8u32.to_le_bytes());
        malformed[14..16].copy_from_slice(&65000u16.to_le_bytes());
        assert_eq!(parse_exif_orientation(&malformed), Orientation::Normal);

        let mut valid = [0u8; 32];
        valid[..6].copy_from_slice(b"Exif\0\0");
        valid[6..8].copy_from_slice(b"MM");
        valid[8..10].copy_from_slice(&42u16.to_be_bytes());
        valid[10..14].copy_from_slice(&8u32.to_be_bytes());
        valid[14..16].copy_from_slice(&1u16.to_be_bytes());
        valid[16..18].copy_from_slice(&0x0112u16.to_be_bytes());
        valid[18..20].copy_from_slice(&3u16.to_be_bytes());
        valid[20..24].copy_from_slice(&1u32.to_be_bytes());
        valid[24..26].copy_from_slice(&6u16.to_be_bytes());
        assert_eq!(parse_exif_orientation(&valid), Orientation::Rotate90);
    }

    #[test]
    fn icc_canonical_matching_rejects_arbitrary_blobs() {
        assert_eq!(identify_icc_profile(b"malicious-icc-bytecode"), None);
        assert_eq!(
            identify_icc_profile(b"DIAM-CANONICAL-ICC-DISPLAY-P3-V1"),
            Some(CanonicalColorSpace::DisplayP3)
        );
    }

    #[test]
    fn paranoid_transparent_scrub_kills_hidden_rgb() {
        let mut px = [12, 34, 56, 0, 12, 34, 56, 255];
        scrub_transparent_rgb(&mut px);
        assert_eq!(&px[..4], &[0, 0, 0, 0]);
        assert_eq!(&px[4..], &[12, 34, 56, 255]);
    }
}