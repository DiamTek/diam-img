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

//! Anti-steganography defenses: transparent RGB scrubbing, ChaCha20 perturbation, and micro-scaling.

use crate::zeroize::volatile_zero;

/// Zeros RGB channels wherever `alpha == 0` in an RGBA8 scanline or buffer so invisible
/// transparent pixels cannot smuggle steganographic payloads.
pub fn scrub_transparent_rgb(rgba: &mut [u8]) {
    for [r, g, b, a] in rgba.as_chunks_mut::<4>().0 {
        if *a == 0 {
            *r = 0;
            *g = 0;
            *b = 0;
        }
    }
}

/// Pure-Rust ChaCha20 stream cipher PRNG (RFC 8439) for deterministic paranoid dither perturbation.
pub struct ChaCha20Rng {
    state: [u32; 16],
    keystream: [u8; 64],
    idx: usize,
}

impl ChaCha20Rng {
    /// Initializes a ChaCha20 generator from a 256-bit `seed` and 64-bit `nonce`.
    #[must_use]
    pub fn from_seed(seed: [u8; 32], nonce: u64) -> Self {
        let mut key_words = [0u32; 8];
        for (i, w) in key_words.iter_mut().enumerate() {
            let base = i * 4;
            if let Some(slice) = seed.get(base..base + 4)
                && let Ok(arr) = <[u8; 4]>::try_from(slice)
            {
                *w = u32::from_le_bytes(arr);
            }
        }
        let state = [
            0x61707865,
            0x3320646e,
            0x79622d32,
            0x6b206574,
            key_words[0],
            key_words[1],
            key_words[2],
            key_words[3],
            key_words[4],
            key_words[5],
            key_words[6],
            key_words[7],
            0,
            0,
            nonce as u32,
            (nonce >> 32) as u32,
        ];
        Self {
            state,
            keystream: [0u8; 64],
            idx: 64,
        }
    }

    #[inline]
    fn qr(x: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        let mut va = x.get(a).copied().unwrap_or(0);
        let mut vb = x.get(b).copied().unwrap_or(0);
        let mut vc = x.get(c).copied().unwrap_or(0);
        let mut vd = x.get(d).copied().unwrap_or(0);

        va = va.wrapping_add(vb);
        vd = (vd ^ va).rotate_left(16);
        vc = vc.wrapping_add(vd);
        vb = (vb ^ vc).rotate_left(12);
        va = va.wrapping_add(vb);
        vd = (vd ^ va).rotate_left(8);
        vc = vc.wrapping_add(vd);
        vb = (vb ^ vc).rotate_left(7);

        if let Some(s) = x.get_mut(a) {
            *s = va;
        }
        if let Some(s) = x.get_mut(b) {
            *s = vb;
        }
        if let Some(s) = x.get_mut(c) {
            *s = vc;
        }
        if let Some(s) = x.get_mut(d) {
            *s = vd;
        }
    }

    fn refill(&mut self) {
        let mut x = self.state;
        for _ in 0..10 {
            Self::qr(&mut x, 0, 4, 8, 12);
            Self::qr(&mut x, 1, 5, 9, 13);
            Self::qr(&mut x, 2, 6, 10, 14);
            Self::qr(&mut x, 3, 7, 11, 15);
            Self::qr(&mut x, 0, 5, 10, 15);
            Self::qr(&mut x, 1, 6, 11, 12);
            Self::qr(&mut x, 2, 7, 8, 13);
            Self::qr(&mut x, 3, 4, 9, 14);
        }
        for (i, w) in self.state.iter().enumerate() {
            let word = x.get(i).copied().unwrap_or(0).wrapping_add(*w);
            if let Some(dst) = self.keystream.get_mut(i * 4..i * 4 + 4) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
        }
        self.state[12] = self.state[12].wrapping_add(1);
        if self.state[12] == 0 {
            self.state[13] = self.state[13].wrapping_add(1);
        }
        self.idx = 0;
    }

    /// Returns the next pseudorandom byte from the ChaCha20 keystream.
    pub fn next_u8(&mut self) -> u8 {
        if self.idx >= 64 {
            self.refill();
        }
        let b = self.keystream.get(self.idx).copied().unwrap_or(0);
        self.idx += 1;
        b
    }
}

impl Drop for ChaCha20Rng {
    fn drop(&mut self) {
        volatile_zero(&mut self.keystream);
        self.state.fill(0);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Applies bounded ±1 LSB sRGB-space perturbation to visible RGB channels in `rgba` using
/// `rng`, destroying LSB spatial watermarks while remaining visually imperceptible.
pub fn apply_paranoid_perturbation(rgba: &mut [u8], rng: &mut ChaCha20Rng) {
    for [r, g, b, a] in rgba.as_chunks_mut::<4>().0 {
        if *a == 0 {
            *r = 0;
            *g = 0;
            *b = 0;
            continue;
        }
        let r_byte = rng.next_u8();
        for ch in [r, g, b] {
            let bits = (r_byte >> 2) ^ rng.next_u8();
            let delta: i8 = match bits & 0x03 {
                0 => -1,
                1 => 1,
                _ => 0,
            };
            if delta != 0 {
                *ch = ch.saturating_add_signed(delta);
            }
        }
    }
}

/// Computes sub-pixel resampling dimensions (`99.8%` scale, reduced by at least 1px when
/// dimensions are >= 16) to disrupt spatial/DCT watermark grids in `Paranoid` mode.
#[must_use]
pub const fn paranoid_target_dimensions(w: u32, h: u32) -> (u32, u32) {
    let nw = if w >= 16 {
        let scaled = (w as u64 * 998) / 1000;
        let clamped = if scaled >= w as u64 {
            (w - 1) as u64
        } else {
            scaled
        };
        if clamped == 0 { 1 } else { clamped as u32 }
    } else {
        w
    };
    let nh = if h >= 16 {
        let scaled = (h as u64 * 998) / 1000;
        let clamped = if scaled >= h as u64 {
            (h - 1) as u64
        } else {
            scaled
        };
        if clamped == 0 { 1 } else { clamped as u32 }
    } else {
        h
    };
    (nw, nh)
}
