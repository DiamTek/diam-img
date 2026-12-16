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

//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]` SVG (XML) detection and active-content rejection.

use diam_img_core::DiamError;

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

/// Returns `true` when `input` appears to be an SVG/XML document.
#[must_use]
pub fn is_svg(input: &[u8]) -> bool {
    let head = input.get(..input.len().min(512)).unwrap_or(&[]);
    contains_ascii_ci(head, b"<svg")
}

/// Validates an SVG payload, rejecting XXE (`<!DOCTYPE`, `<!ENTITY`), `<script>`,
/// `<foreignObject>`, and `javascript:` / `vbscript:` active-content vectors.
pub fn inspect_svg_security(input: &[u8]) -> Result<(), DiamError> {
    if !is_svg(input) {
        return Err(DiamError::InvalidHeader);
    }
    let blocked: [&[u8]; 14] = [
        b"<!entity",
        b"<!doctype",
        b"<script",
        b"<foreignobject",
        b"<iframe",
        b"<object",
        b"<embed",
        b"javascript:",
        b"vbscript:",
        b"data:text/html",
        b"onload=",
        b"onerror=",
        b"onclick=",
        b"onmouseover=",
    ];
    for pat in blocked {
        if contains_ascii_ci(input, pat) {
            return Err(DiamError::CorruptBitstream);
        }
    }
    Ok(())
}

/// Validates an SVG payload and strips XML comments (`<!-- ... -->`) and processing
/// instructions (`<?...?>`) into `out_buf`, returning the sanitized byte count.
pub fn sanitize_svg_xml(input: &[u8], out_buf: &mut [u8]) -> Result<usize, DiamError> {
    inspect_svg_security(input)?;
    let mut out_len = 0usize;
    let mut i = 0usize;
    while i < input.len() {
        if input.get(i..i + 4) == Some(b"<!--") {
            if let Some(end) = input
                .get(i + 4..)
                .and_then(|s| s.windows(3).position(|w| w == b"-->"))
            {
                i += 4 + end + 3;
                continue;
            }
            return Err(DiamError::UnexpectedEof);
        }
        if input.get(i..i + 2) == Some(b"<?") {
            if let Some(end) = input
                .get(i + 2..)
                .and_then(|s| s.windows(2).position(|w| w == b"?>"))
            {
                i += 2 + end + 2;
                continue;
            }
            return Err(DiamError::UnexpectedEof);
        }
        let b = input.get(i).copied().ok_or(DiamError::UnexpectedEof)?;
        let slot = out_buf
            .get_mut(out_len)
            .ok_or(DiamError::OutputBufferTooSmall)?;
        *slot = b;
        out_len += 1;
        i += 1;
    }
    Ok(out_len)
}