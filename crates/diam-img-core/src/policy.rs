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

//! Security policies, format enums, dimension guards, and sanitization reports.

use crate::error::DiamError;
use crate::icc::CanonicalColorSpace;
use crate::orientation::Orientation;

/// Supported image container and codec formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ImageFormat {
    /// WebP container (`VP8L` lossless decode/encode; `VP8`/`VP8X`/`ALPH` header inspection).
    WebP = 0,
    /// AVIF container (ISOBMFF header and security inspection).
    Avif = 1,
    /// Portable Network Graphics (8/16-bit gray, RGB, RGBA, indexed, Adam7 interlaced).
    Png = 2,
    /// JPEG / JFIF (Baseline `SOF0`, Extended `SOF1`, and Progressive `SOF2`).
    Jpeg = 3,
    /// Windows Bitmap (uncompressed 24/32-bit).
    Bmp = 4,
    /// Graphics Interchange Format (87a/89a LZW).
    Gif = 5,
    /// Windows Icon (`.ico` container).
    Ico = 6,
    /// Quite OK Image Format (`.qoi`).
    Qoi = 7,
    /// Truevision TGA (`.tga` uncompressed 24/32-bit).
    Tga = 8,
    /// JPEG XL (`.jxl` bare codestream or ISOBMFF container).
    Jxl = 9,
    /// HEIC / HEIF (`.heic` / `.heif` ISOBMFF container).
    Heic = 10,
    /// OpenEXR (`.exr` scanline/tiled floating-point container).
    Exr = 11,
    /// TIFF-backed camera RAW (`.dng` / `.cr2` / `.nef` / `.arw`).
    Raw = 12,
}

impl ImageFormat {
    /// Converts a numeric FFI format discriminant into [`ImageFormat`].
    pub const fn from_u8(val: u8) -> Result<Self, DiamError> {
        match val {
            0 => Ok(Self::WebP),
            1 => Ok(Self::Avif),
            2 => Ok(Self::Png),
            3 => Ok(Self::Jpeg),
            4 => Ok(Self::Bmp),
            5 => Ok(Self::Gif),
            6 => Ok(Self::Ico),
            7 => Ok(Self::Qoi),
            8 => Ok(Self::Tga),
            9 => Ok(Self::Jxl),
            10 => Ok(Self::Heic),
            11 => Ok(Self::Exr),
            12 => Ok(Self::Raw),
            _ => Err(DiamError::UnsupportedFormat),
        }
    }

    /// Returns the canonical lowercase file extension for this format.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::WebP => "webp",
            Self::Avif => "avif",
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Bmp => "bmp",
            Self::Gif => "gif",
            Self::Ico => "ico",
            Self::Qoi => "qoi",
            Self::Tga => "tga",
            Self::Jxl => "jxl",
            Self::Heic => "heic",
            Self::Exr => "exr",
            Self::Raw => "dng",
        }
    }

    /// Returns the canonical IANA media type for this format.
    #[must_use]
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::WebP => "image/webp",
            Self::Avif => "image/avif",
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Bmp => "image/bmp",
            Self::Gif => "image/gif",
            Self::Ico => "image/x-icon",
            Self::Qoi => "image/qoi",
            Self::Tga => "image/x-tga",
            Self::Jxl => "image/jxl",
            Self::Heic => "image/heic",
            Self::Exr => "image/x-exr",
            Self::Raw => "image/x-adobe-dng",
        }
    }

    /// Parses a case-insensitive format name (`"webp"`, `"avif"`, `"png"`, `"jpg"`, `"jpeg"`, `"jxl"`, `"heic"`, `"exr"`, `"dng"`, `"raw"`).
    pub fn from_name(name: &str) -> Result<Self, DiamError> {
        if name.eq_ignore_ascii_case("webp") {
            Ok(Self::WebP)
        } else if name.eq_ignore_ascii_case("avif") {
            Ok(Self::Avif)
        } else if name.eq_ignore_ascii_case("png") {
            Ok(Self::Png)
        } else if name.eq_ignore_ascii_case("jpg") || name.eq_ignore_ascii_case("jpeg") {
            Ok(Self::Jpeg)
        } else if name.eq_ignore_ascii_case("bmp") {
            Ok(Self::Bmp)
        } else if name.eq_ignore_ascii_case("gif") {
            Ok(Self::Gif)
        } else if name.eq_ignore_ascii_case("ico") {
            Ok(Self::Ico)
        } else if name.eq_ignore_ascii_case("qoi") {
            Ok(Self::Qoi)
        } else if name.eq_ignore_ascii_case("tga") {
            Ok(Self::Tga)
        } else if name.eq_ignore_ascii_case("jxl") {
            Ok(Self::Jxl)
        } else if name.eq_ignore_ascii_case("heic") || name.eq_ignore_ascii_case("heif") {
            Ok(Self::Heic)
        } else if name.eq_ignore_ascii_case("exr") {
            Ok(Self::Exr)
        } else if name.eq_ignore_ascii_case("raw") || name.eq_ignore_ascii_case("dng") {
            Ok(Self::Raw)
        } else {
            Err(DiamError::UnsupportedFormat)
        }
    }
}

/// Sanitization security profile controlling covert-channel neutralization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SecurityProfile {
    /// Strips all metadata, untrusted ICC profiles, and trailing bytes, then re-encodes
    /// cleanly from decoded pixel planes.
    #[default]
    Standard = 0,
    /// Applies Standard sanitization plus anti-steganography defenses: zeros RGB on
    /// transparent pixels, applies deterministic ChaCha20 ±1 LSB micro-perturbation in
    /// linear space, performs sub-pixel resampling, and strips EXIF orientation.
    Paranoid = 1,
}

impl SecurityProfile {
    /// Converts a numeric FFI profile discriminant into [`SecurityProfile`].
    pub const fn from_u8(val: u8) -> Result<Self, DiamError> {
        match val {
            0 => Ok(Self::Standard),
            1 => Ok(Self::Paranoid),
            _ => Err(DiamError::InvalidPolicy),
        }
    }
}

/// Handling policy for multi-frame animated images (APNG / animated WebP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AnimatedPolicy {
    /// Reject any multi-frame animated image immediately with [`DiamError::AnimationRejected`].
    #[default]
    Reject = 0,
    /// Decode and sanitize frame 0 only, discarding all subsequent frames.
    FirstFrame = 1,
}

/// Resampling kernel used during resizing and paranoid sub-pixel resampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResizeFilter {
    /// 6-tap Lanczos windowed sinc kernel (sharp, high-accuracy downsampling).
    #[default]
    Lanczos3,
    /// 4-tap Mitchell-Netravali cubic kernel (`B = 1/3, C = 1/3`).
    Mitchell,
}

/// Security and transcoding policy governing every image sanitization call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SecurityPolicy {
    /// Maximum accepted input width in pixels.
    pub max_width: u32,
    /// Maximum accepted input height in pixels.
    pub max_height: u32,
    /// Maximum accepted input pixel count (`width * height`).
    pub max_pixels: u64,
    /// Maximum pixel count permitted for progressive JPEG or interlaced Adam7 PNG inputs.
    pub max_progressive_pixels: u64,
    /// Maximum accepted input byte length.
    pub max_input_bytes: usize,
    /// Optional target bounding width (`0` preserves input width unless constrained by height).
    pub target_max_width: u32,
    /// Optional target bounding height (`0` preserves input height unless constrained by width).
    pub target_max_height: u32,
    /// Output container format.
    pub output_format: ImageFormat,
    /// Output quality in `1..=100` (applies to JPEG encoding).
    pub quality: u8,
    /// Security sanitization profile.
    pub profile: SecurityProfile,
    /// Multi-frame animation policy.
    pub animated: AnimatedPolicy,
    /// Resampling kernel.
    pub filter: ResizeFilter,
    /// When `true` in `Standard` mode, reads at most the 12-byte EXIF orientation entry and
    /// applies the physical rotation/flip to the output pixels. Always ignored in `Paranoid` mode.
    pub allow_orientation: bool,
    /// Hard CPU time budget in milliseconds (`0` disables wall-clock checks).
    pub max_decode_ms: u64,
    /// Optional 32-byte seed for deterministic `Paranoid` perturbation.
    pub perturbation_seed: [u8; 32],
}

impl Default for SecurityPolicy {
    fn default() -> Self {
        Self {
            max_width: 16_384,
            max_height: 16_384,
            max_pixels: 100_000_000,
            max_progressive_pixels: 16_777_216,
            max_input_bytes: 64 * 1024 * 1024,
            target_max_width: 0,
            target_max_height: 0,
            output_format: ImageFormat::WebP,
            quality: 85,
            profile: SecurityProfile::Standard,
            animated: AnimatedPolicy::Reject,
            filter: ResizeFilter::Lanczos3,
            allow_orientation: false,
            max_decode_ms: 500,
            perturbation_seed: *b"diam-img-deterministic-stego-key",
        }
    }
}

impl SecurityPolicy {
    /// Validates that policy bounds and quality settings are internally consistent.
    pub const fn validate(&self) -> Result<(), DiamError> {
        if self.max_width == 0
            || self.max_height == 0
            || self.max_pixels == 0
            || self.max_input_bytes == 0
        {
            return Err(DiamError::InvalidPolicy);
        }
        if self.quality == 0 || self.quality > 100 {
            return Err(DiamError::InvalidPolicy);
        }
        Ok(())
    }

    /// Validates an input byte length against `max_input_bytes`.
    pub const fn validate_input_len(&self, len: usize) -> Result<(), DiamError> {
        if len == 0 {
            return Err(DiamError::UnexpectedEof);
        }
        if len > self.max_input_bytes {
            return Err(DiamError::DecompressionBomb);
        }
        Ok(())
    }

    /// Validates parsed image dimensions against `max_width`, `max_height`, and `max_pixels`
    /// before allocating any decode buffers.
    pub fn validate_dimensions(&self, width: u32, height: u32) -> Result<u64, DiamError> {
        if width == 0 || height == 0 {
            return Err(DiamError::InvalidHeader);
        }
        if width > self.max_width || height > self.max_height {
            return Err(DiamError::DecompressionBomb);
        }
        let pixels = checked_pixel_count(width, height)?;
        if pixels > self.max_pixels {
            return Err(DiamError::DecompressionBomb);
        }
        Ok(pixels)
    }

    /// Validates that a progressive or interlaced frame stays within `max_progressive_pixels`
    /// and `max_pixels`.
    pub fn validate_progressive_dimensions(
        &self,
        width: u32,
        height: u32,
    ) -> Result<u64, DiamError> {
        let pixels = self.validate_dimensions(width, height)?;
        let cap = self.max_progressive_pixels.min(self.max_pixels);
        if pixels > cap {
            return Err(DiamError::ProgressiveTooLarge);
        }
        Ok(pixels)
    }
}

/// Summary of detected input properties and destroyed untrusted payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageMetadataReport {
    /// Detected input container format.
    pub input_format: ImageFormat,
    /// Output container format produced.
    pub output_format: ImageFormat,
    /// Input width in pixels.
    pub input_width: u32,
    /// Input height in pixels.
    pub input_height: u32,
    /// Output width in pixels.
    pub output_width: u32,
    /// Output height in pixels.
    pub output_height: u32,
    /// Recognized canonical color space, or `Srgb` fallback if untrusted/absent.
    pub color_space: CanonicalColorSpace,
    /// Orientation read from EXIF IFD0 when `allow_orientation` was enabled.
    pub orientation_applied: Orientation,
    /// Total bytes of stripped metadata chunks (EXIF, XMP, IPTC, comments, text chunks).
    pub stripped_metadata_bytes: usize,
    /// Number of stripped metadata chunks.
    pub stripped_chunk_count: u32,
    /// Non-canonical ICC profile bytes discarded.
    pub stripped_icc_bytes: usize,
    /// Trailing polyglot bytes detected after container end-of-stream and discarded.
    pub stripped_trailing_bytes: usize,
    /// `true` if the input contained multiple frames.
    pub was_animated: bool,
    /// Peak arena byte usage observed during sanitization.
    pub peak_arena_bytes: usize,
}

impl ImageMetadataReport {
    /// Returns total untrusted ancillary bytes stripped across metadata, ICC, and trailing payloads.
    #[must_use]
    pub const fn total_stripped_bytes(&self) -> usize {
        self.stripped_metadata_bytes
            .saturating_add(self.stripped_icc_bytes)
            .saturating_add(self.stripped_trailing_bytes)
    }
}

/// Computes `width * height` using checked 64-bit arithmetic.
pub fn checked_pixel_count(width: u32, height: u32) -> Result<u64, DiamError> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(DiamError::DimensionOverflow)
}

/// Computes `width * height * channels` using checked `usize` arithmetic.
pub fn checked_rgba_bytes(width: u32, height: u32, channels: usize) -> Result<usize, DiamError> {
    let w = usize::try_from(width).map_err(|_| DiamError::DimensionOverflow)?;
    let h = usize::try_from(height).map_err(|_| DiamError::DimensionOverflow)?;
    w.checked_mul(h)
        .and_then(|px| px.checked_mul(channels))
        .ok_or(DiamError::DimensionOverflow)
}

/// Computes aspect-preserving target dimensions bounded by `max_w` and `max_h`.
///
/// When `max_w == 0` and `max_h == 0`, returns `(src_w, src_h)` unchanged.
pub fn compute_target_dimensions(
    src_w: u32,
    src_h: u32,
    max_w: u32,
    max_h: u32,
) -> Result<(u32, u32), DiamError> {
    if src_w == 0 || src_h == 0 {
        return Err(DiamError::InvalidHeader);
    }
    if max_w == 0 && max_h == 0 {
        return Ok((src_w, src_h));
    }
    let bound_w = if max_w == 0 { src_w } else { max_w };
    let bound_h = if max_h == 0 { src_h } else { max_h };
    if src_w <= bound_w && src_h <= bound_h {
        return Ok((src_w, src_h));
    }

    let sw = u64::from(src_w);
    let sh = u64::from(src_h);
    let bw = u64::from(bound_w);
    let bh = u64::from(bound_h);

    let (out_w, out_h) = if bw.saturating_mul(sh) <= bh.saturating_mul(sw) {
        let scaled_h = (sh.saturating_mul(bw) + sw / 2) / sw;
        (bw, scaled_h.max(1))
    } else {
        let scaled_w = (sw.saturating_mul(bh) + sh / 2) / sh;
        (scaled_w.max(1), bh)
    };

    let ow = u32::try_from(out_w).map_err(|_| DiamError::DimensionOverflow)?;
    let oh = u32::try_from(out_h).map_err(|_| DiamError::DimensionOverflow)?;
    Ok((ow, oh))
}