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

//! End-to-end streaming image inspection and sanitization pipeline.

#[cfg(feature = "std")]
use diam_img_core::volatile_zero;
use diam_img_core::{
    Arena, CanonicalColorSpace, ChaCha20Rng, DiamError, ImageFormat, ImageMetadataReport,
    Orientation, SecurityPolicy, SecurityProfile, apply_orientation, apply_paranoid_perturbation,
    checked_rgba_bytes, compute_target_dimensions, normalize_rgba_pixel,
    paranoid_target_dimensions, resize_rgba_in_arena, scrub_transparent_rgb,
};

use crate::avif::{decode_avif_rgba, encode_avif_rgba, inspect_avif};
use crate::bmp::{decode_bmp_rgba, encode_bmp_rgba, inspect_bmp};
use crate::exr::{decode_exr_rgba, encode_exr_rgba, inspect_exr_dims, is_exr};
use crate::gif::{decode_gif_rgba, encode_gif_rgba, inspect_gif};
use crate::heic::{decode_heic, encode_heic_rgba, is_heic, parse_heic_container};
use crate::ico::{decode_ico_rgba, encode_ico_rgba, inspect_ico};
use crate::jpeg::{decode_jpeg_rgba, encode_jpeg_rgba, inspect_jpeg};
use crate::jxl::{
    JxlParallelRunner, SequentialJxlRunner, decode_jxl_with_runner, encode_jxl_with_runner, is_jxl,
    parse_jxl_info,
};
use crate::png::{decode_png_rgba, encode_png_rgba, inspect_png};
use crate::qoi::{decode_qoi_rgba, encode_qoi_rgba, inspect_qoi};
use crate::raw::{decode_raw_rgba, encode_raw_dng_rgba, inspect_raw_dims};
use crate::tga::{decode_tga_rgba, encode_tga_rgba, inspect_tga};
use crate::tiff::is_tiff;
use crate::webp::{decode_webp_rgba, encode_webp_rgba, inspect_webp};

/// Detects the image container format strictly from magic header bytes.
pub fn detect_format(input: &[u8]) -> Result<ImageFormat, DiamError> {
    if input.len() >= 8 && input.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Ok(ImageFormat::Png);
    }
    if input.len() >= 3 && input.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok(ImageFormat::Jpeg);
    }
    if input.len() >= 12 && input.get(..4) == Some(b"RIFF") && input.get(8..12) == Some(b"WEBP") {
        return Ok(ImageFormat::WebP);
    }
    if is_jxl(input) {
        return Ok(ImageFormat::Jxl);
    }
    if input.len() >= 12 && input.get(4..8) == Some(b"ftyp") {
        let major = input.get(8..12).unwrap_or(&[]);
        if major == b"avif" || major == b"avis" || major == b"mif1" {
            return Ok(ImageFormat::Avif);
        }
        if is_heic(input) {
            return Ok(ImageFormat::Heic);
        }
    }
    if is_exr(input) {
        return Ok(ImageFormat::Exr);
    }
    if is_tiff(input) {
        return Ok(ImageFormat::Raw);
    }
    if input.len() >= 2 && input.get(..2) == Some(b"BM") {
        return Ok(ImageFormat::Bmp);
    }
    if input.len() >= 6 && (input.get(..6) == Some(b"GIF87a") || input.get(..6) == Some(b"GIF89a"))
    {
        return Ok(ImageFormat::Gif);
    }
    if input.len() >= 6 && input.get(..4) == Some(&[0x00, 0x00, 0x01, 0x00]) {
        return Ok(ImageFormat::Ico);
    }
    if input.len() >= 14 && input.get(..4) == Some(b"qoif") {
        return Ok(ImageFormat::Qoi);
    }
    if input.len() >= 18
        && matches!(input.get(2).copied(), Some(2 | 10))
        && matches!(input.get(16).copied(), Some(24 | 32))
    {
        return Ok(ImageFormat::Tga);
    }
    Err(DiamError::UnsupportedFormat)
}

fn simple_report(
    input_format: ImageFormat,
    output_format: ImageFormat,
    width: u32,
    height: u32,
    peak_arena_bytes: usize,
) -> ImageMetadataReport {
    ImageMetadataReport {
        input_format,
        output_format,
        input_width: width,
        input_height: height,
        output_width: width,
        output_height: height,
        color_space: CanonicalColorSpace::Srgb,
        orientation_applied: Orientation::Normal,
        stripped_metadata_bytes: 0,
        stripped_chunk_count: 0,
        stripped_icc_bytes: 0,
        stripped_trailing_bytes: 0,
        was_animated: false,
        peak_arena_bytes,
    }
}

/// Inspects untrusted image headers and metadata bounds without allocating pixel buffers.
pub fn inspect_image(
    input: &[u8],
    policy: &SecurityPolicy,
) -> Result<ImageMetadataReport, DiamError> {
    policy.validate()?;
    policy.validate_input_len(input.len())?;
    let fmt = detect_format(input)?;
    match fmt {
        ImageFormat::Png => inspect_png(input, policy),
        ImageFormat::Jpeg => inspect_jpeg(input, policy),
        ImageFormat::WebP => inspect_webp(input, policy),
        ImageFormat::Avif => inspect_avif(input, policy),
        ImageFormat::Bmp => inspect_bmp(input, policy),
        ImageFormat::Gif => inspect_gif(input, policy),
        ImageFormat::Ico => inspect_ico(input, policy),
        ImageFormat::Qoi => inspect_qoi(input, policy),
        ImageFormat::Tga => inspect_tga(input, policy),
        ImageFormat::Jxl => {
            let info = parse_jxl_info(input, policy)?;
            Ok(simple_report(
                ImageFormat::Jxl,
                policy.output_format,
                info.width,
                info.height,
                0,
            ))
        }
        ImageFormat::Heic => {
            let info = parse_heic_container(input, policy)?;
            Ok(simple_report(
                ImageFormat::Heic,
                policy.output_format,
                info.width,
                info.height,
                0,
            ))
        }
        ImageFormat::Exr => {
            let (w, h) = inspect_exr_dims(input, policy)?;
            Ok(simple_report(
                ImageFormat::Exr,
                policy.output_format,
                w,
                h,
                0,
            ))
        }
        ImageFormat::Raw => {
            let (w, h) = inspect_raw_dims(input, policy)?;
            Ok(simple_report(
                ImageFormat::Raw,
                policy.output_format,
                w,
                h,
                0,
            ))
        }
    }
}

/// Sanitizes an untrusted input image into `out_buf` using only the caller-supplied `arena`.
///
/// Guarantees that:
/// 1. Dimensions and decompression ratios are validated prior to pixel allocation.
/// 2. All untrusted metadata, ICC profiles, and trailing polyglot bytes are discarded.
/// 3. All working pixel buffers in `arena` are volatile-scrubbed on both success and error.
pub fn sanitize_image(
    input: &[u8],
    out_buf: &mut [u8],
    arena: &mut Arena<'_>,
    policy: &SecurityPolicy,
) -> Result<(usize, ImageMetadataReport), DiamError> {
    sanitize_image_with_jxl_runner(input, out_buf, arena, policy, &SequentialJxlRunner)
}

/// Sanitizes an untrusted input image into `out_buf` using the caller-supplied `arena`
/// and a custom [`JxlParallelRunner`] for multi-group JPEG XL transcodes.
pub fn sanitize_image_with_jxl_runner<R: JxlParallelRunner>(
    input: &[u8],
    out_buf: &mut [u8],
    arena: &mut Arena<'_>,
    policy: &SecurityPolicy,
    runner: &R,
) -> Result<(usize, ImageMetadataReport), DiamError> {
    let result = sanitize_image_inner(input, out_buf, arena, policy, runner);
    arena.scrub();
    result
}

fn sanitize_image_inner<R: JxlParallelRunner>(
    input: &[u8],
    out_buf: &mut [u8],
    arena: &mut Arena<'_>,
    policy: &SecurityPolicy,
    runner: &R,
) -> Result<(usize, ImageMetadataReport), DiamError> {
    let header_report = inspect_image(input, policy)?;
    let in_w = header_report.input_width;
    let in_h = header_report.input_height;

    let effective_orientation = if policy.profile == SecurityProfile::Paranoid {
        Orientation::Normal
    } else if policy.allow_orientation {
        header_report.orientation_applied
    } else {
        Orientation::Normal
    };

    let (oriented_w, oriented_h) = effective_orientation.output_dimensions(in_w, in_h);
    let (mut dst_w, mut dst_h) = compute_target_dimensions(
        oriented_w,
        oriented_h,
        policy.target_max_width,
        policy.target_max_height,
    )?;

    if policy.profile == SecurityProfile::Paranoid {
        (dst_w, dst_h) = paranoid_target_dimensions(dst_w, dst_h);
    }

    let in_rgba_bytes = checked_rgba_bytes(in_w, in_h, 4)?;
    let dst_rgba_bytes = checked_rgba_bytes(dst_w, dst_h, 4)?;
    let need_orient = effective_orientation != Orientation::Normal;
    let orient_bytes = if need_orient { in_rgba_bytes } else { 0 };
    let total_pixel_arena = in_rgba_bytes
        .checked_add(orient_bytes)
        .and_then(|v| v.checked_add(dst_rgba_bytes))
        .ok_or(DiamError::DimensionOverflow)?;

    let reserve_for_codec = 256 * 1024;
    if total_pixel_arena.saturating_add(reserve_for_codec) <= arena.remaining() {
        return arena.with_alloc(total_pixel_arena, |pixel_mem, sub_arena| {
            let (in_rgba, rest) = pixel_mem
                .split_at_mut_checked(in_rgba_bytes)
                .ok_or(DiamError::ArenaExhausted)?;
            let (oriented_buf, dst_rgba) = rest
                .split_at_mut_checked(orient_bytes)
                .ok_or(DiamError::ArenaExhausted)?;

            let mut report = decode_by_format(
                header_report.input_format,
                input,
                policy,
                sub_arena,
                in_rgba,
                runner,
            )?;

            // Color normalization & transparent-channel scrubbing before resampling.
            normalize_pixels(in_rgba, report.color_space);

            let (src_w, src_h, src_pixels): (u32, u32, &[u8]) = if need_orient {
                let (ow, oh) =
                    apply_orientation(in_rgba, in_w, in_h, effective_orientation, oriented_buf)?;
                (ow, oh, oriented_buf)
            } else {
                (in_w, in_h, in_rgba)
            };

            resize_rgba_in_arena(
                src_pixels,
                src_w,
                src_h,
                dst_w,
                dst_h,
                policy.filter,
                sub_arena,
                dst_rgba,
            )?;

            if policy.profile == SecurityProfile::Paranoid {
                let mut rng = ChaCha20Rng::from_seed(policy.perturbation_seed, u64::from(dst_w));
                apply_paranoid_perturbation(dst_rgba, &mut rng);
            } else {
                scrub_transparent_rgb(dst_rgba);
            }

            let written = encode_by_format(
                policy.output_format,
                dst_rgba,
                dst_w,
                dst_h,
                policy.quality,
                sub_arena,
                out_buf,
                runner,
            )?;

            report.output_width = dst_w;
            report.output_height = dst_h;
            report.orientation_applied = effective_orientation;
            report.peak_arena_bytes = sub_arena.peak();
            Ok((written, report))
        });
    }

    // Large-image fallback when `std` is available: still volatile-zeroes every pixel buffer on exit.
    #[cfg(feature = "std")]
    {
        sanitize_large_std(
            input,
            out_buf,
            arena,
            policy,
            &header_report,
            effective_orientation,
            dst_w,
            dst_h,
            runner,
        )
    }
    #[cfg(not(feature = "std"))]
    {
        Err(DiamError::ArenaExhausted)
    }
}

fn decode_by_format<R: JxlParallelRunner>(
    fmt: ImageFormat,
    input: &[u8],
    policy: &SecurityPolicy,
    arena: &mut Arena<'_>,
    dst_rgba: &mut [u8],
    runner: &R,
) -> Result<ImageMetadataReport, DiamError> {
    match fmt {
        ImageFormat::Png => decode_png_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Jpeg => decode_jpeg_rgba(input, policy, arena, dst_rgba),
        ImageFormat::WebP => decode_webp_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Avif => decode_avif_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Bmp => decode_bmp_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Gif => decode_gif_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Ico => decode_ico_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Qoi => decode_qoi_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Tga => decode_tga_rgba(input, policy, arena, dst_rgba),
        ImageFormat::Jxl => {
            let (w, h) = decode_jxl_with_runner(input, policy, dst_rgba, runner)?;
            Ok(simple_report(
                ImageFormat::Jxl,
                policy.output_format,
                w,
                h,
                arena.peak(),
            ))
        }
        ImageFormat::Heic => {
            let (w, h) = decode_heic(input, policy, dst_rgba)?;
            Ok(simple_report(
                ImageFormat::Heic,
                policy.output_format,
                w,
                h,
                arena.peak(),
            ))
        }
        ImageFormat::Exr => {
            let (w, h) = decode_exr_rgba(input, policy, dst_rgba)?;
            Ok(simple_report(
                ImageFormat::Exr,
                policy.output_format,
                w,
                h,
                arena.peak(),
            ))
        }
        ImageFormat::Raw => {
            let (w, h) = decode_raw_rgba(input, policy, arena, dst_rgba)?;
            Ok(simple_report(
                ImageFormat::Raw,
                policy.output_format,
                w,
                h,
                arena.peak(),
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_by_format<R: JxlParallelRunner>(
    fmt: ImageFormat,
    rgba: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    arena: &mut Arena<'_>,
    out_buf: &mut [u8],
    runner: &R,
) -> Result<usize, DiamError> {
    match fmt {
        ImageFormat::Png => encode_png_rgba(rgba, width, height, arena, out_buf),
        ImageFormat::Jpeg => encode_jpeg_rgba(rgba, width, height, quality, out_buf),
        ImageFormat::WebP => encode_webp_rgba(rgba, width, height, quality, arena, out_buf),
        ImageFormat::Avif => encode_avif_rgba(rgba, width, height, quality, arena, out_buf),
        ImageFormat::Bmp => encode_bmp_rgba(rgba, width, height, out_buf),
        ImageFormat::Gif => encode_gif_rgba(rgba, width, height, out_buf),
        ImageFormat::Ico => encode_ico_rgba(rgba, width, height, arena, out_buf),
        ImageFormat::Qoi => encode_qoi_rgba(rgba, width, height, out_buf),
        ImageFormat::Tga => encode_tga_rgba(rgba, width, height, out_buf),
        ImageFormat::Jxl => encode_jxl_with_runner(rgba, width, height, out_buf, runner),
        ImageFormat::Heic => encode_heic_rgba(rgba, width, height, out_buf),
        ImageFormat::Exr => encode_exr_rgba(rgba, width, height, out_buf),
        ImageFormat::Raw => encode_raw_dng_rgba(rgba, width, height, out_buf),
    }
}

fn normalize_pixels(rgba: &mut [u8], color_space: CanonicalColorSpace) {
    if matches!(
        color_space,
        CanonicalColorSpace::Srgb | CanonicalColorSpace::Gray
    ) {
        return;
    }
    for arr in rgba.as_chunks_mut::<4>().0 {
        normalize_rgba_pixel(color_space, arr);
    }
}

#[cfg(feature = "std")]
struct ScrubbedVec(std::vec::Vec<u8>);

#[cfg(feature = "std")]
impl Drop for ScrubbedVec {
    fn drop(&mut self) {
        volatile_zero(&mut self.0);
    }
}

#[cfg(feature = "std")]
#[allow(clippy::too_many_arguments)]
fn sanitize_large_std<R: JxlParallelRunner>(
    input: &[u8],
    out_buf: &mut [u8],
    arena: &mut Arena<'_>,
    policy: &SecurityPolicy,
    header_report: &ImageMetadataReport,
    effective_orientation: Orientation,
    dst_w: u32,
    dst_h: u32,
    runner: &R,
) -> Result<(usize, ImageMetadataReport), DiamError> {
    let in_w = header_report.input_width;
    let in_h = header_report.input_height;
    let in_rgba_bytes = checked_rgba_bytes(in_w, in_h, 4)?;
    let dst_rgba_bytes = checked_rgba_bytes(dst_w, dst_h, 4)?;

    let mut in_rgba = ScrubbedVec(std::vec![0u8; in_rgba_bytes]);
    let mut report = decode_by_format(
        header_report.input_format,
        input,
        policy,
        arena,
        &mut in_rgba.0,
        runner,
    )?;

    normalize_pixels(&mut in_rgba.0, report.color_space);

    let (src_w, src_h, oriented_guard): (u32, u32, Option<ScrubbedVec>) =
        if effective_orientation != Orientation::Normal {
            let mut obuf = ScrubbedVec(std::vec![0u8; in_rgba_bytes]);
            let (ow, oh) =
                apply_orientation(&in_rgba.0, in_w, in_h, effective_orientation, &mut obuf.0)?;
            (ow, oh, Some(obuf))
        } else {
            (in_w, in_h, None)
        };

    let src_pixels: &[u8] = match &oriented_guard {
        Some(o) => &o.0,
        None => &in_rgba.0,
    };

    let mut dst_rgba = ScrubbedVec(std::vec![0u8; dst_rgba_bytes]);
    resize_rgba_in_arena(
        src_pixels,
        src_w,
        src_h,
        dst_w,
        dst_h,
        policy.filter,
        arena,
        &mut dst_rgba.0,
    )?;

    drop(oriented_guard);
    drop(in_rgba);

    if policy.profile == SecurityProfile::Paranoid {
        let mut rng = ChaCha20Rng::from_seed(policy.perturbation_seed, u64::from(dst_w));
        apply_paranoid_perturbation(&mut dst_rgba.0, &mut rng);
    } else {
        scrub_transparent_rgb(&mut dst_rgba.0);
    }

    let written = encode_by_format(
        policy.output_format,
        &dst_rgba.0,
        dst_w,
        dst_h,
        policy.quality,
        arena,
        out_buf,
        runner,
    )?;

    report.output_width = dst_w;
    report.output_height = dst_h;
    report.orientation_applied = effective_orientation;
    report.peak_arena_bytes = arena.peak();
    Ok((written, report))
}

/// Convenience wrapper for `std` callers that allocates an appropriately sized output `Vec<u8>`.
#[cfg(feature = "std")]
pub fn sanitize_image_to_vec(
    input: &[u8],
    arena: &mut Arena<'_>,
    policy: &SecurityPolicy,
) -> Result<(std::vec::Vec<u8>, ImageMetadataReport), DiamError> {
    sanitize_image_to_vec_with_jxl_runner(input, arena, policy, &SequentialJxlRunner)
}

/// Convenience wrapper for `std` callers that allocates an appropriately sized output `Vec<u8>`
/// and forwards a custom [`JxlParallelRunner`] for multi-group JPEG XL transcodes.
#[cfg(feature = "std")]
pub fn sanitize_image_to_vec_with_jxl_runner<R: JxlParallelRunner>(
    input: &[u8],
    arena: &mut Arena<'_>,
    policy: &SecurityPolicy,
    runner: &R,
) -> Result<(std::vec::Vec<u8>, ImageMetadataReport), DiamError> {
    let info = inspect_image(input, policy)?;
    let (tw, th) = compute_target_dimensions(
        info.input_width,
        info.input_height,
        policy.target_max_width,
        policy.target_max_height,
    )?;
    let max_out = checked_rgba_bytes(tw, th, 4)?
        .saturating_add(65_536)
        .max(128 * 1024);
    let mut out = std::vec![0u8; max_out];
    let (written, report) = sanitize_image_with_jxl_runner(input, &mut out, arena, policy, runner)?;
    out.truncate(written);
    Ok((out, report))
}