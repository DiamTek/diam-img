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

//! Zero-allocation C-ABI boundary for `diam-img`.
//!
//! Exposes [`diam_ctx_create`], [`diam_sanitize_buffer`], [`diam_ctx_destroy`],
//! [`diam_policy_default`], and [`diam_version`] matching `include/diam_img.h`.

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

use core::ffi::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};

use diam_img_codecs::sanitize_image;
use diam_img_core::{
    DEFAULT_ARENA_BYTES, DiamError, ImageFormat, OwnedArena, SecurityPolicy, SecurityProfile,
};

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// C-ABI status codes returned by `diam-img-ffi` functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiamStatus {
    /// Operation succeeded cleanly.
    DiamOk = 0,
    /// Invalid magic bytes or container header.
    DiamErrInvalidHeader = 1,
    /// Dimensions, pixel count, or byte budget exceeded security limits.
    DiamErrDecompressionBomb = 2,
    /// Unsupported input or output format.
    DiamErrUnsupportedFormat = 3,
    /// Corrupt bitstream, Huffman table, or checksum.
    DiamErrCorruptBitstream = 4,
    /// Caller output buffer lacked capacity for the sanitized image.
    DiamErrOutputBufferTooSmall = 5,
    /// Fixed arena capacity exhausted.
    DiamErrArenaExhausted = 6,
    /// Processing timeout exceeded.
    DiamErrTimeout = 7,
    /// Arithmetic overflow in image dimensions or stride.
    DiamErrDimensionOverflow = 8,
    /// Input stream truncated unexpectedly.
    DiamErrUnexpectedEof = 9,
    /// Progressive or interlaced frame exceeded `max_progressive_pixels`.
    DiamErrProgressiveTooLarge = 10,
    /// Animated image rejected by policy.
    DiamErrAnimationRejected = 11,
    /// Decompressed payload inflation ratio exceeded limit.
    DiamErrInflationRatioExceeded = 12,
    /// Invalid policy configuration.
    DiamErrInvalidPolicy = 13,
    /// OS sandbox initialization failed.
    DiamErrSandboxError = 14,
    /// Host I/O error.
    DiamErrIoError = 15,
    /// Null pointer or invalid slice argument passed across C-ABI.
    DiamErrNullPointer = 16,
}

impl From<DiamError> for DiamStatus {
    fn from(err: DiamError) -> Self {
        match err {
            DiamError::InvalidHeader => Self::DiamErrInvalidHeader,
            DiamError::DecompressionBomb => Self::DiamErrDecompressionBomb,
            DiamError::UnsupportedFormat => Self::DiamErrUnsupportedFormat,
            DiamError::CorruptBitstream => Self::DiamErrCorruptBitstream,
            DiamError::OutputBufferTooSmall => Self::DiamErrOutputBufferTooSmall,
            DiamError::ArenaExhausted => Self::DiamErrArenaExhausted,
            DiamError::Timeout => Self::DiamErrTimeout,
            DiamError::DimensionOverflow => Self::DiamErrDimensionOverflow,
            DiamError::UnexpectedEof => Self::DiamErrUnexpectedEof,
            DiamError::ProgressiveTooLarge => Self::DiamErrProgressiveTooLarge,
            DiamError::AnimationRejected => Self::DiamErrAnimationRejected,
            DiamError::InflationRatioExceeded => Self::DiamErrInflationRatioExceeded,
            DiamError::InvalidPolicy => Self::DiamErrInvalidPolicy,
            DiamError::SandboxError => Self::DiamErrSandboxError,
            DiamError::IoError => Self::DiamErrIoError,
        }
    }
}

/// C-ABI security profile selector.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiamSecurityProfile {
    /// Standard metadata stripping and canonical re-encoding.
    DiamProfileStandard = 0,
    /// Anti-steganography perturbation, transparent RGB scrub, and sub-pixel resampling.
    DiamProfileParanoid = 1,
}

/// C-ABI policy configuration mirroring `DiamPolicy` in `include/diam_img.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiamPolicy {
    /// Maximum input width in pixels.
    pub max_width: u32,
    /// Maximum input height in pixels.
    pub max_height: u32,
    /// Maximum input pixel count (`width * height`).
    pub max_pixels: u64,
    /// Target bounding width (`0` = preserve aspect/width).
    pub target_max_width: u32,
    /// Target bounding height (`0` = preserve aspect/height).
    pub target_max_height: u32,
    /// Output format (`0=WebP`, `1=AVIF`, `2=PNG`, `3=JPEG`).
    pub output_format: u8,
    /// Output quality (`1..=100`).
    pub quality: u8,
    /// Security profile (`0=Standard`, `1=Paranoid`).
    pub profile: u8,
    /// `0` = ignore EXIF orientation, `1` = apply bounded 12-byte EXIF orientation in Standard mode.
    pub allow_orientation: u8,
}

impl TryFrom<&DiamPolicy> for SecurityPolicy {
    type Error = DiamError;

    fn try_from(p: &DiamPolicy) -> Result<Self, Self::Error> {
        let policy = Self {
            max_width: p.max_width,
            max_height: p.max_height,
            max_pixels: p.max_pixels,
            target_max_width: p.target_max_width,
            target_max_height: p.target_max_height,
            output_format: ImageFormat::from_u8(p.output_format)?,
            quality: p.quality,
            profile: SecurityProfile::from_u8(p.profile)?,
            allow_orientation: p.allow_orientation != 0,
            ..Self::default()
        };
        policy.validate()?;
        Ok(policy)
    }
}

/// Opaque reusable worker context holding a fixed-size [`OwnedArena`].
pub struct DiamContext {
    arena: OwnedArena,
}

/// Returns the default [`DiamPolicy`] configuration.
#[unsafe(no_mangle)]
pub extern "C" fn diam_policy_default() -> DiamPolicy {
    catch_unwind(AssertUnwindSafe(|| {
        let def = SecurityPolicy::default();
        DiamPolicy {
            max_width: def.max_width,
            max_height: def.max_height,
            max_pixels: def.max_pixels,
            target_max_width: def.target_max_width,
            target_max_height: def.target_max_height,
            output_format: def.output_format as u8,
            quality: def.quality,
            profile: def.profile as u8,
            allow_orientation: u8::from(def.allow_orientation),
        }
    }))
    .unwrap_or(DiamPolicy {
        max_width: 16384,
        max_height: 16384,
        max_pixels: 67_108_864,
        target_max_width: 0,
        target_max_height: 0,
        output_format: 0,
        quality: 85,
        profile: 0,
        allow_orientation: 1,
    })
}

/// Returns a NUL-terminated static UTF-8 version string.
#[unsafe(no_mangle)]
pub extern "C" fn diam_version() -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| VERSION_CSTR.as_ptr().cast::<c_char>()))
        .unwrap_or(c"0.0.0".as_ptr())
}

/// Returns a static NUL-terminated human-readable description of a [`DiamStatus`] code.
#[unsafe(no_mangle)]
pub extern "C" fn diam_status_str(status: DiamStatus) -> *const c_char {
    let s = match status {
        DiamStatus::DiamOk => c"ok",
        DiamStatus::DiamErrInvalidHeader => c"invalid header",
        DiamStatus::DiamErrDecompressionBomb => c"decompression bomb",
        DiamStatus::DiamErrUnsupportedFormat => c"unsupported format",
        DiamStatus::DiamErrCorruptBitstream => c"corrupt bitstream",
        DiamStatus::DiamErrOutputBufferTooSmall => c"output buffer too small",
        DiamStatus::DiamErrArenaExhausted => c"arena exhausted",
        DiamStatus::DiamErrTimeout => c"timeout",
        DiamStatus::DiamErrDimensionOverflow => c"dimension overflow",
        DiamStatus::DiamErrUnexpectedEof => c"unexpected eof",
        DiamStatus::DiamErrProgressiveTooLarge => c"progressive frame too large",
        DiamStatus::DiamErrAnimationRejected => c"animation rejected",
        DiamStatus::DiamErrInflationRatioExceeded => c"inflation ratio exceeded",
        DiamStatus::DiamErrInvalidPolicy => c"invalid policy",
        DiamStatus::DiamErrSandboxError => c"sandbox error",
        DiamStatus::DiamErrIoError => c"io error",
        DiamStatus::DiamErrNullPointer => c"null pointer",
    };
    s.as_ptr()
}

/// Allocates a new [`DiamContext`] backed by a fixed arena of `arena_bytes` bytes
/// (defaults to 4 MiB when `arena_bytes == 0`). Returns `NULL` on failure.
#[unsafe(no_mangle)]
pub extern "C" fn diam_ctx_create(arena_bytes: usize) -> *mut DiamContext {
    let res = catch_unwind(|| {
        let cap = if arena_bytes == 0 {
            DEFAULT_ARENA_BYTES
        } else {
            arena_bytes
        };
        let Some(arena) = OwnedArena::try_new(cap) else {
            return core::ptr::null_mut();
        };
        let boxed = Box::new(DiamContext { arena });
        Box::into_raw(boxed)
    });
    res.unwrap_or(core::ptr::null_mut())
}

/// Sanitizes `in_ptr[..in_len]` into `out_ptr[..out_cap]` without heap allocation on the
/// hot path, writing the produced byte count to `out_written` and volatile-scrubbing the arena.
///
/// # Safety
/// - `ctx` must be a valid non-null pointer returned by [`diam_ctx_create`] and not concurrently
///   accessed from another thread.
/// - `policy` and `out_written` must be valid, aligned, non-null pointers.
/// - `in_ptr` must be valid for `in_len` readable bytes.
/// - `out_ptr` must be valid for `out_cap` writable bytes and must not overlap `in_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diam_sanitize_buffer(
    ctx: *mut DiamContext,
    policy: *const DiamPolicy,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_written: *mut usize,
) -> DiamStatus {
    if ctx.is_null()
        || policy.is_null()
        || in_ptr.is_null()
        || out_ptr.is_null()
        || out_written.is_null()
    {
        return DiamStatus::DiamErrNullPointer;
    }

    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `ctx` is a unique valid `DiamContext` pointer.
        let ctx_ref = unsafe { &mut *ctx };
        // SAFETY: Caller guarantees `policy` is valid for reading `DiamPolicy`.
        let pol_val = unsafe { core::ptr::read_unaligned(policy) };
        // SAFETY: Caller guarantees `out_written` is valid for writing `usize`.
        unsafe { core::ptr::write_unaligned(out_written, 0) };

        // Reject oversized lengths and overlapping input/output regions.
        if in_len > isize::MAX as usize || out_cap > isize::MAX as usize {
            return DiamStatus::DiamErrInvalidPolicy;
        }
        let in_start = in_ptr as usize;
        let out_start = out_ptr as usize;
        let (Some(in_end), Some(out_end)) =
            (in_start.checked_add(in_len), out_start.checked_add(out_cap))
        else {
            return DiamStatus::DiamErrInvalidPolicy;
        };
        if in_start < out_end && out_start < in_end {
            return DiamStatus::DiamErrInvalidPolicy;
        }

        // SAFETY: `in_ptr` is non-null and caller guarantees `in_len` readable bytes.
        let in_slice = unsafe { core::slice::from_raw_parts(in_ptr, in_len) };
        // SAFETY: `out_ptr` is non-null and caller guarantees `out_cap` writable bytes.
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out_ptr, out_cap) };

        let sec_policy = match SecurityPolicy::try_from(&pol_val) {
            Ok(p) => p,
            Err(e) => return DiamStatus::from(e),
        };

        let mut arena = ctx_ref.arena.as_arena();
        match sanitize_image(in_slice, out_slice, &mut arena, &sec_policy) {
            Ok((written, _report)) => {
                // SAFETY: `out_written` is non-null and valid for writing `usize`.
                unsafe { core::ptr::write_unaligned(out_written, written) };
                DiamStatus::DiamOk
            }
            Err(e) => DiamStatus::from(e),
        }
    }));

    res.unwrap_or(DiamStatus::DiamErrCorruptBitstream)
}

/// Volatile-scrubs the context's arena and frees `ctx`. Passing `NULL` is a safe no-op.
///
/// # Safety
/// `ctx` must either be `NULL` or a valid pointer previously returned by [`diam_ctx_create`]
/// that has not yet been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn diam_ctx_destroy(ctx: *mut DiamContext) {
    if ctx.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `ctx` came from `diam_ctx_create` and is destroyed once.
        let mut boxed = unsafe { Box::from_raw(ctx) };
        boxed.arena.scrub_all();
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use diam_img_codecs::{encode_png_rgba, inspect_image};

    #[test]
    fn c_abi_round_trip_and_error_paths() {
        let mut arena_buf = [0u8; 256 * 1024];
        let mut arena = diam_img_core::Arena::new(&mut arena_buf);
        let rgba = [
            200u8, 40, 20, 255, 20, 200, 40, 255, 20, 40, 200, 255, 240, 240, 240, 255,
        ];
        let mut png_in = [0u8; 4096];
        let png_len = encode_png_rgba(&rgba, 2, 2, &mut arena, &mut png_in).expect("encode");

        let ctx = diam_ctx_create(512 * 1024);
        assert!(!ctx.is_null());

        let mut policy = diam_policy_default();
        policy.output_format = ImageFormat::WebP as u8;
        let mut out = [0u8; 64 * 1024];
        let mut written = 0usize;

        // SAFETY: Valid pointers and disjoint buffers.
        let st = unsafe {
            diam_sanitize_buffer(
                ctx,
                &raw const policy,
                png_in.as_ptr(),
                png_len,
                out.as_mut_ptr(),
                out.len(),
                &raw mut written,
            )
        };
        assert_eq!(st, DiamStatus::DiamOk);
        assert!(written > 12);

        let inspected =
            inspect_image(&out[..written], &SecurityPolicy::default()).expect("valid webp");
        assert_eq!(inspected.input_format, ImageFormat::WebP);
        assert_eq!(inspected.input_width, 2);
        assert_eq!(inspected.input_height, 2);

        // Null pointer check
        // SAFETY: Intentional null pointer test handled by guard.
        let null_st = unsafe {
            diam_sanitize_buffer(
                core::ptr::null_mut(),
                &raw const policy,
                png_in.as_ptr(),
                png_len,
                out.as_mut_ptr(),
                out.len(),
                &raw mut written,
            )
        };
        assert_eq!(null_st, DiamStatus::DiamErrNullPointer);

        // Small buffer check
        let mut tiny = [0u8; 8];
        // SAFETY: Valid pointers, tiny output capacity triggers OutputBufferTooSmall.
        let small_st = unsafe {
            diam_sanitize_buffer(
                ctx,
                &raw const policy,
                png_in.as_ptr(),
                png_len,
                tiny.as_mut_ptr(),
                tiny.len(),
                &raw mut written,
            )
        };
        assert_eq!(small_st, DiamStatus::DiamErrOutputBufferTooSmall);

        // SAFETY: `ctx` is valid and destroyed once.
        unsafe { diam_ctx_destroy(ctx) };
    }
}