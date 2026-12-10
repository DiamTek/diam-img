//! AVX2-accelerated weighted scanline accumulation for `x86_64`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
};

use super::scalar::accumulate_weighted_row_scalar;

/// Accumulates `dst[i] += src[i] * weight` using 256-bit AVX2 registers (`8 x f32`).
///
/// # Safety
/// Caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn accumulate_weighted_row_avx2(dst: &mut [f32], src: &[f32], weight: f32) {
    let len = dst.len().min(src.len());
    let w_vec = _mm256_set1_ps(weight);
    let mut i = 0usize;
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();

    while i + 8 <= len {
        // SAFETY: `i + 8 <= len <= dst.len()` and `src.len()`, so both 8-float unaligned
        // accesses are within valid slice bounds. AVX2 is guaranteed by caller invariant.
        unsafe {
            let d = _mm256_loadu_ps(dst_ptr.add(i));
            let s = _mm256_loadu_ps(src_ptr.add(i));
            let prod = _mm256_mul_ps(s, w_vec);
            let sum = _mm256_add_ps(d, prod);
            _mm256_storeu_ps(dst_ptr.add(i), sum);
        }
        i += 8;
    }

    if let (Some(d_tail), Some(s_tail)) = (dst.get_mut(i..len), src.get(i..len)) {
        accumulate_weighted_row_scalar(d_tail, s_tail, weight);
    }
}