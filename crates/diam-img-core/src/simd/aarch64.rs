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

//! ARMv8 NEON-accelerated weighted scanline accumulation for `aarch64`.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};

use super::scalar::accumulate_weighted_row_scalar;

/// Accumulates `dst[i] += src[i] * weight` using 128-bit NEON registers (`4 x f32`).
///
/// # Safety
/// Caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
pub unsafe fn accumulate_weighted_row_neon(dst: &mut [f32], src: &[f32], weight: f32) {
    let len = dst.len().min(src.len());
    let w_vec = vdupq_n_f32(weight);
    let mut i = 0usize;
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();

    while i + 4 <= len {
        // SAFETY: `i + 4 <= len <= dst.len()` and `src.len()`, so both 4-float accesses are
        // within valid slice bounds. NEON is guaranteed by caller invariant.
        #[allow(unsafe_code)]
        unsafe {
            let d = vld1q_f32(dst_ptr.add(i));
            let s = vld1q_f32(src_ptr.add(i));
            let sum = vfmaq_f32(d, s, w_vec);
            vst1q_f32(dst_ptr.add(i), sum);
        }
        i += 4;
    }

    if let (Some(d_tail), Some(s_tail)) = (dst.get_mut(i..len), src.get(i..len)) {
        accumulate_weighted_row_scalar(d_tail, s_tail, weight);
    }
}