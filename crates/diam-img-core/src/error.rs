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

//! Typed errors and status codes for image sanitization pipelines.

use core::fmt;

/// All failure modes produced by `diam-img` validation, decoding, sanitization, and encoding.
///
/// Variants are deterministic and intentionally omit host paths, stack traces, or raw pointers
/// so untrusted callers never receive internal memory or filesystem details.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiamError {
    /// Magic bytes or container header syntax failed validation.
    InvalidHeader,
    /// Image dimensions, pixel count, or compression metadata violated policy limits.
    DecompressionBomb,
    /// Checked stride, offset, or pixel-count arithmetic overflowed.
    DimensionOverflow,
    /// Input or output format is not supported by this build or policy.
    UnsupportedFormat,
    /// Bitstream syntax, Huffman tables, or CRC/Adler checksums failed verification.
    CorruptBitstream,
    /// Input stream terminated before the container or pixel stream completed.
    UnexpectedEof,
    /// Caller-supplied output buffer lacked capacity for the canonical output image.
    OutputBufferTooSmall,
    /// Fixed-size working arena could not satisfy a tile or filter allocation.
    ArenaExhausted,
    /// Progressive or interlaced frame exceeded `max_progressive_pixels`.
    ProgressiveTooLarge,
    /// Multi-frame animation encountered while policy forbids animations.
    AnimationRejected,
    /// Compressed stream exceeded `max_inflated_bytes` ratio protection.
    InflationRatioExceeded,
    /// Processing exceeded the configured CPU time budget.
    Timeout,
    /// Caller-supplied [`crate::SecurityPolicy`] contained invalid parameters.
    InvalidPolicy,
    /// OS sandboxing or memory-locking call failed.
    SandboxError,
    /// Host filesystem or network I/O operation failed.
    IoError,
}

impl DiamError {
    /// Returns the stable numeric C-ABI status code corresponding to this error.
    #[must_use]
    pub const fn status_code(self) -> u32 {
        match self {
            Self::InvalidHeader => 1,
            Self::DecompressionBomb => 2,
            Self::UnsupportedFormat => 3,
            Self::CorruptBitstream => 4,
            Self::OutputBufferTooSmall => 5,
            Self::ArenaExhausted => 6,
            Self::Timeout => 7,
            Self::DimensionOverflow => 8,
            Self::UnexpectedEof => 9,
            Self::ProgressiveTooLarge => 10,
            Self::AnimationRejected => 11,
            Self::InflationRatioExceeded => 12,
            Self::InvalidPolicy => 13,
            Self::SandboxError => 14,
            Self::IoError => 15,
        }
    }

    /// Returns a concise, static diagnostic string suitable for logs and C callers.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidHeader => "invalid image header",
            Self::DecompressionBomb => "decompression bomb policy limit exceeded",
            Self::DimensionOverflow => "image dimension or stride overflow",
            Self::UnsupportedFormat => "unsupported image format",
            Self::CorruptBitstream => "corrupt image bitstream",
            Self::UnexpectedEof => "unexpected end of input stream",
            Self::OutputBufferTooSmall => "output buffer capacity too small",
            Self::ArenaExhausted => "fixed working arena exhausted",
            Self::ProgressiveTooLarge => "progressive or interlaced image exceeds pixel limit",
            Self::AnimationRejected => "animated image rejected by policy",
            Self::InflationRatioExceeded => "compressed payload inflation ratio exceeded",
            Self::Timeout => "processing time budget exceeded",
            Self::InvalidPolicy => "invalid security policy configuration",
            Self::SandboxError => "os sandbox initialization failed",
            Self::IoError => "i/o operation failed",
        }
    }

    /// Returns `true` when the error represents a security-policy rejection rather than
    /// malformed syntax or caller buffer sizing.
    #[must_use]
    pub const fn is_security_rejection(self) -> bool {
        matches!(
            self,
            Self::DecompressionBomb
                | Self::DimensionOverflow
                | Self::ProgressiveTooLarge
                | Self::AnimationRejected
                | Self::InflationRatioExceeded
                | Self::Timeout
        )
    }
}

impl fmt::Display for DiamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DiamError {}
