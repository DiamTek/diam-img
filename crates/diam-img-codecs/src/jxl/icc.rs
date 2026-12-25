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

//! Pure-Rust `#![no_std]` `#![forbid(unsafe_code)]` wide-gamut, HDR, high-bit-depth,
//! RFC 7932 Brotli, and ICCv4 color management for JPEG XL (`ISO/IEC 18181-1` Annex C).

#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use diam_img_core::DiamError;

// ---------------------------------------------------------------------------
// `#![no_std]` floating-point math helpers
// ---------------------------------------------------------------------------

/// Approximates `log2(x)` for positive `f32` in `#![no_std]`.
#[inline]
#[must_use]
pub fn log2_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return -126.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    // Minimax polynomial for log2(m) on [1, 2).
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let p = 2.885_39 * t
        + 0.961_796_7 * t * t2
        + 0.577_078 * t * t2 * t2
        + 0.412_198_6 * t * t2 * t2 * t2;
    exp as f32 + p
}

/// Approximates `2^x` for `f32` in `#![no_std]`.
#[inline]
#[must_use]
pub fn exp2_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { f32::MAX };
    }
    let xc = x.clamp(-126.0, 126.0);
    let trunc = xc as i32;
    let xi = if xc < trunc as f32 { trunc - 1 } else { trunc };
    let xf = xc - xi as f32;
    // Polynomial approximation for 2^xf on [0, 1].
    let p = 1.0
        + xf * (core::f32::consts::LN_2
            + xf * (0.240_226_5
                + xf * (0.055_504_11 + xf * (0.009_618_129 + xf * 0.001_333_355_8))));
    f32::from_bits(((xi + 127) as u32) << 23) * p
}

/// Approximates `base^exp` for non-negative `base` in `#![no_std]`.
#[inline]
#[must_use]
pub fn pow_f32(base: f32, exp: f32) -> f32 {
    if base <= 0.0 {
        return 0.0;
    }
    if (base - 1.0).abs() < 1e-7 {
        return 1.0;
    }
    exp2_f32(log2_f32(base) * exp)
}

/// Multiplies a 3×3 row-major matrix by a 3-vector.
#[inline]
#[must_use]
pub fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Multiplies two 3×3 row-major matrices.
#[inline]
#[must_use]
pub fn mat3_mul(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ],
        [
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ],
    ]
}

/// Inverts a 3×3 row-major matrix, returning `None` if singular.
#[must_use]
pub fn mat3_inv(m: &[[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            c00 * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            c01 * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            c02 * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

/// Converts CIE `(x, y)` chromaticity to normalized XYZ with `Y = 1.0`.
#[inline]
#[must_use]
pub fn xy_to_xyz(x: f32, y: f32) -> [f32; 3] {
    if y.abs() < 1e-6 {
        return [0.0, 1.0, 0.0];
    }
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Computes the Bradford chromatic adaptation 3×3 matrix from `src_wp` to `dst_wp` (in XYZ).
#[must_use]
pub fn bradford_adapt(src_wp: [f32; 3], dst_wp: [f32; 3]) -> [[f32; 3]; 3] {
    const M_BRAD: [[f32; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const M_BRAD_INV: [[f32; 3]; 3] = [
        [0.986_992_9, -0.147_054_3, 0.159_962_7],
        [0.432_305_3, 0.518_360_3, 0.049_291_2],
        [-0.008_528_7, 0.040_042_8, 0.968_486_7],
    ];
    let s = mat3_mul_vec(&M_BRAD, src_wp);
    let d = mat3_mul_vec(&M_BRAD, dst_wp);
    let diag = [
        [if s[0].abs() > 1e-6 { d[0] / s[0] } else { 1.0 }, 0.0, 0.0],
        [0.0, if s[1].abs() > 1e-6 { d[1] / s[1] } else { 1.0 }, 0.0],
        [0.0, 0.0, if s[2].abs() > 1e-6 { d[2] / s[2] } else { 1.0 }],
    ];
    mat3_mul(&M_BRAD_INV, &mat3_mul(&diag, &M_BRAD))
}

/// D65 white point in XYZ (`Y = 1.0`).
pub const D65_XYZ: [f32; 3] = [0.950_47, 1.0, 1.088_83];
/// D50 white point in XYZ (`Y = 1.0`).
#[cfg(any(feature = "alloc", test))]
pub const D50_XYZ: [f32; 3] = [0.964_22, 1.0, 0.825_21];

/// XYZ (D65) -> Linear sRGB (D65) 3×3 matrix.
pub const XYZ_D65_TO_SRGB: [[f32; 3]; 3] = [
    [3.240_454_2, -1.537_138_5, -0.498_531_4],
    [-0.969_266, 1.876_010_8, 0.041_556],
    [0.055_643_4, -0.204_025_9, 1.057_225_2],
];

/// Converts an ICC PCS XYZ (D50) triplet to linear sRGB (D65).
#[cfg(any(feature = "alloc", test))]
#[inline]
#[must_use]
pub fn xyz_d50_to_linear_srgb(xyz: [f32; 3]) -> [f32; 3] {
    let adapt = bradford_adapt(D50_XYZ, D65_XYZ);
    let d65 = mat3_mul_vec(&adapt, xyz);
    mat3_mul_vec(&XYZ_D65_TO_SRGB, d65)
}

/// Converts CIE `L*a*b*` (D50) to linear sRGB (D65).
#[cfg(any(feature = "alloc", test))]
#[must_use]
pub fn lab_d50_to_linear_srgb(lab: [f32; 3]) -> [f32; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let f_inv = |t: f32| {
        if t > 6.0 / 29.0 {
            t * t * t
        } else {
            3.0 * (6.0 / 29.0) * (6.0 / 29.0) * (t - 4.0 / 29.0)
        }
    };
    let xyz = [
        D50_XYZ[0] * f_inv(fx),
        D50_XYZ[1] * f_inv(fy),
        D50_XYZ[2] * f_inv(fz),
    ];
    xyz_d50_to_linear_srgb(xyz)
}

// ---------------------------------------------------------------------------
// ISO/IEC 18181-1 Annex C enumerated colour encoding
// ---------------------------------------------------------------------------

/// ISO/IEC 18181-1 Annex C.1 `ColorSpace` enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum JxlColorSpace {
    /// RGB tri-stimulus space (`0`).
    #[default]
    Rgb,
    /// Single-channel greyscale (`1`).
    Grey,
    /// Perceptual XYB (`2`).
    Xyb,
    /// Unknown (`3`).
    Unknown,
}

/// ISO/IEC 18181-1 Annex C.2 `WhitePoint` enum.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum JxlWhitePoint {
    /// CIE Standard Illuminant D65 (`1`).
    #[default]
    D65,
    /// Custom chromaticity `(x, y)` (`2`).
    Custom(f32, f32),
    /// Equal-energy illuminant E (`10`).
    E,
    /// DCI-P3 theater white point (`11`).
    Dci,
}

impl JxlWhitePoint {
    /// Returns the XYZ coordinates (`Y = 1.0`) of this white point.
    #[must_use]
    pub fn to_xyz(self) -> [f32; 3] {
        match self {
            Self::D65 => D65_XYZ,
            Self::Custom(x, y) => xy_to_xyz(x, y),
            Self::E => [1.0, 1.0, 1.0],
            Self::Dci => xy_to_xyz(0.314, 0.351),
        }
    }
}

/// ISO/IEC 18181-1 Annex C.3 `Primaries` enum.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum JxlPrimaries {
    /// sRGB / Rec. 709 (`1`).
    #[default]
    Srgb,
    /// Custom RGB chromaticities (`2`).
    Custom {
        /// Red `(x, y)`.
        r: (f32, f32),
        /// Green `(x, y)`.
        g: (f32, f32),
        /// Blue `(x, y)`.
        b: (f32, f32),
    },
    /// Rec. ITU-R BT.2100 / BT.2020 (`9`).
    Rec2100,
    /// Display P3 / DCI-P3 (`11`).
    P3,
}

impl JxlPrimaries {
    /// Returns the RGB `(x, y)` chromaticity coordinates.
    #[must_use]
    pub fn chromaticities(self) -> [(f32, f32); 3] {
        match self {
            Self::Srgb => [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)],
            Self::Custom { r, g, b } => [r, g, b],
            Self::Rec2100 => [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)],
            Self::P3 => [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)],
        }
    }
}

/// ISO/IEC 18181-1 Annex C.4 `TransferFunction` enum.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum JxlTransferFunction {
    /// Custom pure power-law gamma (`have_gamma == true`).
    Gamma(f32),
    /// Rec. ITU-R BT.709 (`1`).
    Bt709,
    /// Unknown (`2`).
    Unknown,
    /// Linear (`8`).
    Linear,
    /// sRGB (`13`).
    #[default]
    Srgb,
    /// Perceptual Quantizer — SMPTE ST 2084 / Rec. 2100 PQ (`16`).
    Pq,
    /// DCI 2.6 gamma (`17`).
    Dci,
    /// Hybrid Log-Gamma — ARIB STD-B67 / Rec. 2100 HLG (`18`).
    Hlg,
}

/// Parsed ISO/IEC 18181-1 `ColourEncoding` plus `ToneMapping` parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JxlColourEncoding {
    /// Whether an embedded Brotli-compressed ICCv4 profile follows `ImageMetadata`.
    pub want_icc: bool,
    /// Color space.
    pub color_space: JxlColorSpace,
    /// White point.
    pub white_point: JxlWhitePoint,
    /// Primaries.
    pub primaries: JxlPrimaries,
    /// Transfer function.
    pub transfer_function: JxlTransferFunction,
    /// Rendering intent (`0..=3`).
    pub rendering_intent: u32,
    /// Target peak luminance in nits (from `ToneMapping`, default `255.0`).
    pub intensity_target: f32,
    /// Minimum luminance in nits (from `ToneMapping`, default `0.0`).
    pub min_nits: f32,
}

impl Default for JxlColourEncoding {
    fn default() -> Self {
        Self {
            want_icc: false,
            color_space: JxlColorSpace::Rgb,
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::Srgb,
            transfer_function: JxlTransferFunction::Srgb,
            rendering_intent: 1,
            intensity_target: 255.0,
            min_nits: 0.0,
        }
    }
}

impl JxlColourEncoding {
    /// Returns `true` when this encoding uses an HDR transfer function (`PQ` or `HLG`).
    #[must_use]
    pub const fn is_hdr(&self) -> bool {
        matches!(
            self.transfer_function,
            JxlTransferFunction::Pq | JxlTransferFunction::Hlg
        )
    }

    /// Returns `true` when this encoding is standard SDR sRGB (D65).
    #[must_use]
    pub fn is_default_srgb(&self) -> bool {
        !self.want_icc
            && matches!(self.color_space, JxlColorSpace::Rgb | JxlColorSpace::Grey)
            && matches!(self.white_point, JxlWhitePoint::D65)
            && matches!(self.primaries, JxlPrimaries::Srgb)
            && matches!(self.transfer_function, JxlTransferFunction::Srgb)
    }

    /// Computes the 3×3 linear RGB-to-linear-sRGB (D65) matrix with Bradford adaptation.
    #[must_use]
    pub fn to_linear_srgb_matrix(self) -> [[f32; 3]; 3] {
        if matches!(self.primaries, JxlPrimaries::Srgb)
            && matches!(self.white_point, JxlWhitePoint::D65)
        {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        let prims = self.primaries.chromaticities();
        let wp_xyz = self.white_point.to_xyz();
        let r_xyz = xy_to_xyz(prims[0].0, prims[0].1);
        let g_xyz = xy_to_xyz(prims[1].0, prims[1].1);
        let b_xyz = xy_to_xyz(prims[2].0, prims[2].1);
        let m_prim = [
            [r_xyz[0], g_xyz[0], b_xyz[0]],
            [r_xyz[1], g_xyz[1], b_xyz[1]],
            [r_xyz[2], g_xyz[2], b_xyz[2]],
        ];
        let Some(m_inv) = mat3_inv(&m_prim) else {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        };
        let s = mat3_mul_vec(&m_inv, wp_xyz);
        let rgb_to_xyz = [
            [r_xyz[0] * s[0], g_xyz[0] * s[1], b_xyz[0] * s[2]],
            [r_xyz[1] * s[0], g_xyz[1] * s[1], b_xyz[1] * s[2]],
            [r_xyz[2] * s[0], g_xyz[2] * s[1], b_xyz[2] * s[2]],
        ];
        let adapted = if matches!(self.white_point, JxlWhitePoint::D65) {
            rgb_to_xyz
        } else {
            let brad = bradford_adapt(wp_xyz, D65_XYZ);
            mat3_mul(&brad, &rgb_to_xyz)
        };
        mat3_mul(&XYZ_D65_TO_SRGB, &adapted)
    }

    /// Evaluates the EOTF for a single encoded sample in `[0, 1]` (or extended HDR range).
    #[must_use]
    pub fn eotf(&self, v: f32) -> f32 {
        match self.transfer_function {
            JxlTransferFunction::Linear => v,
            JxlTransferFunction::Srgb | JxlTransferFunction::Unknown => {
                if v <= 0.0 {
                    0.0
                } else if v <= 0.040_45 {
                    v / 12.92
                } else {
                    pow_f32((v + 0.055) / 1.055, 2.4)
                }
            }
            JxlTransferFunction::Bt709 => {
                if v <= 0.0 {
                    0.0
                } else if v < 0.081 {
                    v / 4.5
                } else {
                    pow_f32((v + 0.099) / 1.099, 1.0 / 0.45)
                }
            }
            JxlTransferFunction::Gamma(g) => {
                if v <= 0.0 {
                    0.0
                } else {
                    let inv_g = if g > 1e-4 { 1.0 / g } else { 1.0 };
                    pow_f32(v, inv_g)
                }
            }
            JxlTransferFunction::Dci => pow_f32(v.max(0.0), 2.6),
            JxlTransferFunction::Pq => pq_eotf_normalized(v, self.intensity_target),
            JxlTransferFunction::Hlg => hlg_eotf_normalized(v),
        }
    }

    /// Converts an encoded RGB triplet to linear sRGB (D65), applying HDR tone-mapping if needed.
    #[must_use]
    pub fn to_linear_srgb(self, rgb: [f32; 3], mat: &[[f32; 3]; 3]) -> [f32; 3] {
        let lin = [self.eotf(rgb[0]), self.eotf(rgb[1]), self.eotf(rgb[2])];
        let mut srgb = mat3_mul_vec(mat, lin);
        if self.is_hdr() {
            srgb = tone_map_hdr_to_sdr(srgb);
        }
        srgb
    }
}

/// SMPTE ST 2084 PQ EOTF returning display-referred linear value normalized to `1.0 = 203 nits`
/// (reference SDR diffuse white). Peak input `1.0` maps to `10_000 / 203 ≈ 49.26` linear units.
#[inline]
#[must_use]
pub fn pq_eotf_normalized(v: f32, intensity_target: f32) -> f32 {
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 4096.0 * 128.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 4096.0 * 32.0;
    const C3: f32 = 2392.0 / 4096.0 * 32.0;
    if v <= 0.0 {
        return 0.0;
    }
    let vp = pow_f32(v.min(1.0), 1.0 / M2);
    let num = (vp - C1).max(0.0);
    let den = (C2 - C3 * vp).max(1e-6);
    let nits = 10_000.0 * pow_f32(num / den, 1.0 / M1);
    let scale = if intensity_target > 0.0 && intensity_target.is_finite() {
        1.0 / intensity_target.clamp(80.0, 10_000.0)
    } else {
        1.0 / 203.0
    };
    nits * scale
}

/// ARIB STD-B67 / Rec. 2100 HLG inverse OETF scaled to diffuse white (`1.0`).
#[inline]
#[must_use]
pub fn hlg_eotf_normalized(v: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    if v <= 0.0 {
        return 0.0;
    }
    let e = v.min(1.0);
    let scene = if e <= 0.5 {
        (e * e) / 3.0
    } else {
        (exp2_f32((e - C) / A * core::f32::consts::LOG2_E) + B) / 12.0
    };
    // Approximate OOTF gamma = 1.2 for 1000-nit reference display normalized to 203 nits.
    pow_f32(scene.max(0.0), 1.2) * (1000.0 / 203.0)
}

/// Luminance-preserving Reinhard/BT.2390 soft roll-off from HDR linear to SDR `[0, 1]`.
#[inline]
#[must_use]
pub fn tone_map_hdr_to_sdr(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if lum <= 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    // Extended Reinhard with soft shoulder preserving SDR diffuse white <= 1.0.
    let mapped_lum = lum / (1.0 + lum);
    let scale = mapped_lum / lum;
    [
        (r * scale).clamp(0.0, 1.0),
        (g * scale).clamp(0.0, 1.0),
        (b * scale).clamp(0.0, 1.0),
    ]
}

/// Converts a linear sRGB `[0, 1]` float to an `sRGB` `u8`.
#[inline]
#[must_use]
pub fn linear_srgb_to_u8(v: f32) -> u8 {
    let vc = v.clamp(0.0, 1.0);
    let srgb = if vc <= 0.003_130_8 {
        12.92 * vc
    } else {
        1.055 * pow_f32(vc, 1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Converts an IEEE-754 half-precision (`fp16`) bit pattern to `f32`.
#[inline]
#[must_use]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half-float.
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
}

/// Normalizes a decoded Modular sample (`raw`) with `bits_per_sample` and `exp_bits` into `f32`.
#[inline]
#[must_use]
pub fn normalize_sample_to_f32(raw: i32, bits_per_sample: u32, exp_bits: u32) -> f32 {
    if exp_bits == 0 {
        let max_in = (1i32 << bits_per_sample.min(24)).saturating_sub(1).max(1);
        raw.clamp(0, max_in) as f32 / max_in as f32
    } else if exp_bits == 5 && bits_per_sample == 16 {
        fp16_to_f32(raw as u16)
    } else if exp_bits == 8 && bits_per_sample == 32 {
        f32::from_bits(raw as u32)
    } else {
        // Generic signed float decoding for non-standard exp_bits.
        let mant_bits = bits_per_sample.saturating_sub(exp_bits + 1);
        let sign_bit = (raw as u32) >> bits_per_sample.saturating_sub(1);
        let exp_mask = (1u32 << exp_bits.min(8)).saturating_sub(1);
        let mant_mask = (1u32 << mant_bits.min(23)).saturating_sub(1);
        let exp = ((raw as u32) >> mant_bits) & exp_mask;
        let mant = (raw as u32) & mant_mask;
        let bias = (1i32 << exp_bits.saturating_sub(1)).saturating_sub(1);
        if exp == 0 && mant == 0 {
            return 0.0;
        }
        let val = (1.0 + mant as f32 / (1u32 << mant_bits.min(23)) as f32)
            * exp2_f32(exp as f32 - bias as f32);
        if (sign_bit & 1) != 0 { -val } else { val }
    }
}

/// Normalizes an alpha sample to `u8`.
#[inline]
#[must_use]
pub fn normalize_alpha_to_u8(raw: i32, bits_per_sample: u32, exp_bits: u32) -> u8 {
    let f = normalize_sample_to_f32(raw, bits_per_sample, exp_bits);
    (f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

// ---------------------------------------------------------------------------
// `#![no_std]` RFC 7932 Brotli decompressor (for JXL `want_icc` profiles)
// ---------------------------------------------------------------------------

#[cfg(feature = "alloc")]
const MAX_ICC_PROFILE_BYTES: usize = 4 * 1024 * 1024;

#[cfg(feature = "alloc")]
struct BrotliBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

#[cfg(feature = "alloc")]
impl<'a> BrotliBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, n: usize) -> Result<u32, DiamError> {
        let mut val = 0u32;
        for i in 0..n {
            let bp = self.bit_pos + i;
            let byte = self
                .data
                .get(bp >> 3)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            val |= u32::from((byte >> (bp & 7)) & 1) << i;
        }
        self.bit_pos += n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        self.bit_pos = self.bit_pos.next_multiple_of(8);
    }

    fn byte_pos(&self) -> usize {
        self.bit_pos >> 3
    }
}

/// Minimal canonical Huffman tree for RFC 7932 Brotli decoding.
#[cfg(feature = "alloc")]
struct BrotliHuffman {
    max_len: usize,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

#[cfg(feature = "alloc")]
impl BrotliHuffman {
    fn single(sym: u16) -> Self {
        Self {
            max_len: 0,
            counts: [0; 16],
            symbols: vec![sym],
        }
    }

    fn from_code_lengths(lens: &[u8]) -> Result<Self, DiamError> {
        let mut counts = [0u16; 16];
        let mut max_len = 0usize;
        for &l in lens {
            if l > 15 {
                return Err(DiamError::InvalidHeader);
            }
            if l > 0 {
                if let Some(c) = counts.get_mut(usize::from(l)) {
                    *c += 1;
                }
                max_len = max_len.max(usize::from(l));
            }
        }
        if max_len == 0 {
            return Ok(Self::single(0));
        }
        let mut offsets = [0usize; 16];
        let mut sum = 0usize;
        for l in 1..=15 {
            if let Some(o) = offsets.get_mut(l) {
                *o = sum;
            }
            sum += usize::from(counts.get(l).copied().unwrap_or(0));
        }
        let mut symbols = vec![0u16; sum];
        for (sym, &l) in lens.iter().enumerate() {
            if l > 0 {
                let idx = offsets.get(usize::from(l)).copied().unwrap_or(0);
                if let Some(slot) = symbols.get_mut(idx) {
                    *slot = sym as u16;
                }
                if let Some(o) = offsets.get_mut(usize::from(l)) {
                    *o = idx + 1;
                }
            }
        }
        Ok(Self {
            max_len,
            counts,
            symbols,
        })
    }

    fn decode(&self, br: &mut BrotliBitReader<'_>) -> Result<u16, DiamError> {
        if self.max_len == 0 {
            return self
                .symbols
                .first()
                .copied()
                .ok_or(DiamError::InvalidHeader);
        }
        let mut code = 0u32;
        let mut first = 0u32;
        let mut index = 0usize;
        for len in 1..=self.max_len {
            code = (code << 1) | br.read_bits(1)?;
            let count = u32::from(self.counts.get(len).copied().unwrap_or(0));
            if code < first + count {
                return self
                    .symbols
                    .get(index + (code - first) as usize)
                    .copied()
                    .ok_or(DiamError::InvalidHeader);
            }
            index += count as usize;
            first = (first + count) << 1;
        }
        Err(DiamError::InvalidHeader)
    }
}

#[cfg(feature = "alloc")]
fn read_brotli_huffman(
    br: &mut BrotliBitReader<'_>,
    alphabet_size: usize,
) -> Result<BrotliHuffman, DiamError> {
    let hskip = br.read_bits(2)?;
    if hskip == 1 {
        // Simple prefix code.
        let nsym = br.read_bits(2)? as usize + 1;
        let sym_bits = alphabet_size.saturating_sub(1).bit_width() as usize;
        let mut syms = [0u16; 4];
        for s in syms.iter_mut().take(nsym) {
            *s = br.read_bits(sym_bits)? as u16;
            if usize::from(*s) >= alphabet_size {
                return Err(DiamError::InvalidHeader);
            }
        }
        let mut lens = vec![0u8; alphabet_size];
        match nsym {
            1 => return Ok(BrotliHuffman::single(syms[0])),
            2 => {
                if let Some(slot) = lens.get_mut(usize::from(syms[0])) {
                    *slot = 1;
                }
                if let Some(slot) = lens.get_mut(usize::from(syms[1])) {
                    *slot = 1;
                }
            }
            3 => {
                if let Some(slot) = lens.get_mut(usize::from(syms[0])) {
                    *slot = 1;
                }
                if let Some(slot) = lens.get_mut(usize::from(syms[1])) {
                    *slot = 2;
                }
                if let Some(slot) = lens.get_mut(usize::from(syms[2])) {
                    *slot = 2;
                }
            }
            _ => {
                let tree_select = br.read_bits(1)?;
                if tree_select == 0 {
                    if let Some(slot) = lens.get_mut(usize::from(syms[0])) {
                        *slot = 2;
                    }
                    if let Some(slot) = lens.get_mut(usize::from(syms[1])) {
                        *slot = 2;
                    }
                    if let Some(slot) = lens.get_mut(usize::from(syms[2])) {
                        *slot = 2;
                    }
                    if let Some(slot) = lens.get_mut(usize::from(syms[3])) {
                        *slot = 2;
                    }
                } else {
                    if let Some(slot) = lens.get_mut(usize::from(syms[0])) {
                        *slot = 1;
                    }
                    if let Some(slot) = lens.get_mut(usize::from(syms[1])) {
                        *slot = 2;
                    }
                    if let Some(slot) = lens.get_mut(usize::from(syms[2])) {
                        *slot = 3;
                    }
                    if let Some(slot) = lens.get_mut(usize::from(syms[3])) {
                        *slot = 3;
                    }
                }
            }
        }
        return BrotliHuffman::from_code_lengths(&lens);
    }

    // Complex prefix code.
    const CL_ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut cl_lens = [0u8; 18];
    let mut space = 32i32;
    let mut num_codes = 0usize;
    for &idx in CL_ORDER.iter().skip(hskip as usize) {
        let v = read_cl_symbol(br)?;
        if let Some(slot) = cl_lens.get_mut(idx) {
            *slot = v;
        }
        if v > 0 {
            space -= 32 >> v;
            num_codes += 1;
            if space <= 0 {
                break;
            }
        }
    }
    if num_codes == 0 || (num_codes > 1 && space != 0) {
        return Err(DiamError::InvalidHeader);
    }
    let cl_tree = if num_codes == 1 {
        let sym = cl_lens.iter().position(|&l| l > 0).unwrap_or(0) as u16;
        BrotliHuffman::single(sym)
    } else {
        BrotliHuffman::from_code_lengths(&cl_lens)?
    };
    let mut lens = vec![0u8; alphabet_size];
    let mut i = 0usize;
    let mut prev_nonzero = 8u8;
    let mut prev_sym = 0u16;
    let mut repeat = 0usize;
    let mut space = 32768i32;
    while i < alphabet_size && space > 0 {
        let sym = cl_tree.decode(br)?;
        if sym < 16 {
            if let Some(slot) = lens.get_mut(i) {
                *slot = sym as u8;
            }
            i += 1;
            if sym > 0 {
                prev_nonzero = sym as u8;
                space -= 32768 >> sym;
            }
            repeat = 0;
        } else if sym == 16 {
            let extra = br.read_bits(2)? as usize;
            let count = if prev_sym == 16 && repeat > 0 {
                let n = ((repeat - 2) << 2) + extra + 3;
                let add = n - repeat;
                repeat = n;
                add
            } else {
                repeat = extra + 3;
                repeat
            };
            for _ in 0..count {
                if i >= alphabet_size {
                    break;
                }
                if let Some(slot) = lens.get_mut(i) {
                    *slot = prev_nonzero;
                }
                space -= 32768 >> prev_nonzero;
                i += 1;
            }
        } else {
            let extra = br.read_bits(3)? as usize;
            let count = if prev_sym == 17 && repeat > 0 {
                let n = ((repeat - 2) << 3) + extra + 3;
                let add = n - repeat;
                repeat = n;
                add
            } else {
                repeat = extra + 3;
                repeat
            };
            i = i.saturating_add(count).min(alphabet_size);
        }
        prev_sym = sym;
    }
    BrotliHuffman::from_code_lengths(&lens)
}

#[cfg(feature = "alloc")]
fn read_cl_symbol(br: &mut BrotliBitReader<'_>) -> Result<u8, DiamError> {
    // RFC 7932 Table: 0->00, 3->01, 4->10, 2->110, 1->1110, 5->1111
    let b0 = br.read_bits(1)?;
    let b1 = br.read_bits(1)?;
    match (b0, b1) {
        (0, 0) => Ok(0),
        (1, 0) => Ok(4),
        (0, 1) => Ok(3),
        _ => {
            let b2 = br.read_bits(1)?;
            if b2 == 0 {
                Ok(2)
            } else {
                let b3 = br.read_bits(1)?;
                Ok(if b3 == 0 { 1 } else { 5 })
            }
        }
    }
}

/// Decompresses an RFC 7932 Brotli stream into `Vec<u8>`, returning `(data, bytes_consumed)`.
///
/// Supports uncompressed meta-blocks and single-block-type compressed literal/LZ77 meta-blocks
/// bounded by `max_out`.
#[cfg(feature = "alloc")]
pub fn brotli_decompress(src: &[u8], max_out: usize) -> Result<(Vec<u8>, usize), DiamError> {
    if src.is_empty() {
        return Err(DiamError::UnexpectedEof);
    }
    let mut br = BrotliBitReader::new(src);
    // Parse WBITS (RFC 7932 Section 9.1).
    let _wbits = if br.read_bits(1)? == 0 {
        16u32
    } else {
        let n = br.read_bits(3)?;
        if n != 0 {
            17 + n
        } else {
            let m = br.read_bits(3)?;
            if m != 0 { 8 + m } else { 17 }
        }
    };

    let mut out = Vec::new();
    let mut dist_ring = [4usize, 11, 15, 16];
    let mut ring_idx = 0usize;

    loop {
        let is_last = br.read_bits(1)? == 1;
        if is_last && br.read_bits(1)? == 1 {
            // ISLASTEMPTY
            break;
        }
        let mnibbles_raw = br.read_bits(2)?;
        if mnibbles_raw == 3 {
            // Metadata block: skip.
            let _reserved = br.read_bits(1)?;
            let mskipbytes = br.read_bits(2)? as usize;
            let mut mlen = 0usize;
            for i in 0..mskipbytes {
                mlen |= (br.read_bits(8)? as usize) << (i * 8);
            }
            if mskipbytes > 0 {
                mlen += 1;
            }
            br.align_byte();
            let pos = br.byte_pos();
            let end = pos.checked_add(mlen).ok_or(DiamError::InvalidHeader)?;
            if end > src.len() {
                return Err(DiamError::UnexpectedEof);
            }
            br.bit_pos = end * 8;
            if is_last {
                break;
            }
            continue;
        }
        let mnibbles = (mnibbles_raw as usize) + 4;
        let mut mlen = 0usize;
        for i in 0..mnibbles {
            mlen |= (br.read_bits(4)? as usize) << (i * 4);
        }
        mlen += 1;
        if out.len().saturating_add(mlen) > max_out {
            return Err(DiamError::InvalidHeader);
        }

        let is_uncompressed = if is_last {
            false
        } else {
            br.read_bits(1)? == 1
        };

        if is_uncompressed {
            br.align_byte();
            let pos = br.byte_pos();
            let end = pos.checked_add(mlen).ok_or(DiamError::InvalidHeader)?;
            let slice = src.get(pos..end).ok_or(DiamError::UnexpectedEof)?;
            out.extend_from_slice(slice);
            br.bit_pos = end * 8;
        } else {
            // Compressed meta-block (RFC 7932 Section 9.2).
            let _nbltypes_l = read_brotli_varlen(&mut br)?;
            let _nbltypes_i = read_brotli_varlen(&mut br)?;
            let _nbltypes_d = read_brotli_varlen(&mut br)?;
            let npostfix = br.read_bits(2)?;
            let ndirect = br.read_bits(4)? << npostfix;
            let _cmodes = br.read_bits(2)?;
            let _ntrees_l = read_brotli_varlen(&mut br)?;
            let _ntrees_d = read_brotli_varlen(&mut br)?;

            let lit_tree = read_brotli_huffman(&mut br, 256)?;
            let iac_tree = read_brotli_huffman(&mut br, 704)?;
            let dist_alphabet = 16usize + ndirect as usize + (48usize << npostfix);
            let dist_tree = read_brotli_huffman(&mut br, dist_alphabet)?;

            let mut remaining = mlen;
            while remaining > 0 {
                let iac = iac_tree.decode(&mut br)?;
                let (insert_len, copy_len, dist_is_zero) = decode_insert_and_copy(iac, &mut br)?;
                for _ in 0..insert_len {
                    if remaining == 0 {
                        break;
                    }
                    let lit = lit_tree.decode(&mut br)? as u8;
                    out.push(lit);
                    remaining -= 1;
                }
                if remaining == 0 {
                    break;
                }
                let dist = if dist_is_zero {
                    dist_ring.get(ring_idx & 3).copied().unwrap_or(1)
                } else {
                    let dcode = dist_tree.decode(&mut br)? as usize;
                    let d = decode_brotli_distance(
                        dcode, npostfix, ndirect, &dist_ring, ring_idx, &mut br,
                    )?;
                    if dcode >= 16 || dcode > 0 {
                        ring_idx = ring_idx.wrapping_add(1);
                        if let Some(slot) = dist_ring.get_mut(ring_idx & 3) {
                            *slot = d;
                        }
                    }
                    d
                };
                if dist == 0 || dist > out.len() {
                    return Err(DiamError::InvalidHeader);
                }
                let copy_n = copy_len.min(remaining);
                for _ in 0..copy_n {
                    let b = out
                        .get(out.len() - dist)
                        .copied()
                        .ok_or(DiamError::InvalidHeader)?;
                    out.push(b);
                }
                remaining -= copy_n;
            }
        }

        if is_last {
            break;
        }
    }

    br.align_byte();
    Ok((out, br.byte_pos()))
}

#[cfg(feature = "alloc")]
fn read_brotli_varlen(br: &mut BrotliBitReader<'_>) -> Result<usize, DiamError> {
    if br.read_bits(1)? == 0 {
        return Ok(1);
    }
    let n = br.read_bits(3)? as usize;
    if n == 0 {
        return Ok(2);
    }
    Ok(1 + (1usize << n) + br.read_bits(n)? as usize)
}

#[cfg(feature = "alloc")]
fn decode_insert_and_copy(
    code: u16,
    br: &mut BrotliBitReader<'_>,
) -> Result<(usize, usize, bool), DiamError> {
    const INS_BASE: [usize; 24] = [
        0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114,
        6210, 22594,
    ];
    const INS_EXTRA: [usize; 24] = [
        0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
    ];
    const CPY_BASE: [usize; 24] = [
        2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094,
        2118,
    ];
    const CPY_EXTRA: [usize; 24] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
    ];
    let c = usize::from(code);
    let range = c >> 6;
    let dist_is_zero = range < 2;
    let (ir, cr) = match range {
        0 => ((c >> 3) & 7, c & 7),
        1 => ((c >> 3) & 7, 8 + (c & 7)),
        2 => ((c >> 3) & 7, c & 7),
        3 => ((c >> 3) & 7, 8 + (c & 7)),
        4 => (8 + ((c >> 3) & 7), c & 7),
        5 => (8 + ((c >> 3) & 7), 8 + (c & 7)),
        6 => ((c >> 3) & 7, 16 + (c & 7)),
        7 => (8 + ((c >> 3) & 7), 16 + (c & 7)),
        8 => (16 + ((c >> 3) & 7), c & 7),
        9 => (16 + ((c >> 3) & 7), 8 + (c & 7)),
        _ => (16 + ((c >> 3) & 7), 16 + (c & 7)),
    };
    let ins = INS_BASE.get(ir).copied().ok_or(DiamError::InvalidHeader)?
        + br.read_bits(INS_EXTRA.get(ir).copied().ok_or(DiamError::InvalidHeader)?)? as usize;
    let cpy = CPY_BASE.get(cr).copied().ok_or(DiamError::InvalidHeader)?
        + br.read_bits(CPY_EXTRA.get(cr).copied().ok_or(DiamError::InvalidHeader)?)? as usize;
    Ok((ins, cpy, dist_is_zero))
}

#[cfg(feature = "alloc")]
fn decode_brotli_distance(
    dcode: usize,
    npostfix: u32,
    ndirect: u32,
    ring: &[usize; 4],
    ring_idx: usize,
    br: &mut BrotliBitReader<'_>,
) -> Result<usize, DiamError> {
    match dcode {
        0 => Ok(ring.get(ring_idx & 3).copied().unwrap_or(1)),
        1 => Ok(ring.get(ring_idx.wrapping_sub(1) & 3).copied().unwrap_or(1)),
        2 => Ok(ring.get(ring_idx.wrapping_sub(2) & 3).copied().unwrap_or(1)),
        3 => Ok(ring.get(ring_idx.wrapping_sub(3) & 3).copied().unwrap_or(1)),
        4..=9 => {
            let delta = (dcode - 4) / 2 + 1;
            let base = ring.get(ring_idx & 3).copied().unwrap_or(1);
            Ok(if (dcode & 1) == 0 {
                base.saturating_sub(delta)
            } else {
                base.saturating_add(delta)
            })
        }
        10..=15 => {
            let delta = (dcode - 10) / 2 + 1;
            let base = ring.get(ring_idx.wrapping_sub(1) & 3).copied().unwrap_or(1);
            Ok(if (dcode & 1) == 0 {
                base.saturating_sub(delta)
            } else {
                base.saturating_add(delta)
            })
        }
        _ => {
            let d = dcode - 16;
            if d < ndirect as usize {
                Ok(d + 1)
            } else {
                let d = d - ndirect as usize;
                let hcode = d >> npostfix;
                let lcode = d & ((1usize << npostfix) - 1);
                let nbits = 1 + (hcode >> 1);
                let offset = ((2 + (hcode & 1)) << nbits) - 4;
                let extra = br.read_bits(nbits)? as usize;
                Ok(((offset + extra) << npostfix) + lcode + ndirect as usize + 1)
            }
        }
    }
}

/// Decodes a JXL-framed Brotli-compressed ICCv4 profile stream (`uncompressed_size` varint + Brotli).
#[cfg(feature = "alloc")]
pub fn decode_jxl_icc_stream(data: &[u8]) -> Result<(Vec<u8>, usize), DiamError> {
    let mut br = BrotliBitReader::new(data);
    // JXL ReadU64(br) for uncompressed ICC size.
    let expected_size = match br.read_bits(2)? {
        0 => 0usize,
        1 => 1 + br.read_bits(4)? as usize,
        2 => 17 + br.read_bits(8)? as usize,
        _ => {
            let mut val = br.read_bits(12)? as usize;
            let mut shift = 12usize;
            while br.read_bits(1)? == 1 {
                if shift >= 60 {
                    val |= (br.read_bits(4)? as usize) << 60;
                    break;
                }
                val |= (br.read_bits(8)? as usize) << shift;
                shift += 8;
            }
            val
        }
    };
    if expected_size == 0 || expected_size > MAX_ICC_PROFILE_BYTES {
        return Err(DiamError::InvalidHeader);
    }
    br.align_byte();
    let start = br.byte_pos();
    let payload = data.get(start..).ok_or(DiamError::UnexpectedEof)?;
    let (icc, consumed) = brotli_decompress(payload, expected_size)?;
    if icc.len() != expected_size {
        return Err(DiamError::InvalidHeader);
    }
    Ok((icc, start.saturating_add(consumed)))
}

// ---------------------------------------------------------------------------
// `#![no_std]` ICCv4 Profile Evaluator
// ---------------------------------------------------------------------------

/// A parsed ICCv4 tone reproduction curve (`curv` or `para` types `0..=4`).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
enum IccCurve {
    Identity,
    Gamma(f32),
    Lut(Vec<f32>),
    Para { ty: u16, params: [f32; 7] },
}

#[cfg(feature = "alloc")]
impl IccCurve {
    fn parse(data: &[u8]) -> Result<Self, DiamError> {
        let sig = data.get(..4).ok_or(DiamError::InvalidHeader)?;
        match sig {
            b"curv" => {
                let count = read_be_u32(data, 8)? as usize;
                if count == 0 {
                    return Ok(Self::Identity);
                }
                if count == 1 {
                    let g = read_be_u16(data, 12)?;
                    return Ok(Self::Gamma(f32::from(g) / 256.0));
                }
                if count > 65_536 || data.len() < 12 + count * 2 {
                    return Err(DiamError::InvalidHeader);
                }
                let mut lut = Vec::with_capacity(count);
                for i in 0..count {
                    let v = read_be_u16(data, 12 + i * 2)?;
                    lut.push(f32::from(v) / 65_535.0);
                }
                Ok(Self::Lut(lut))
            }
            b"para" => {
                let ty = read_be_u16(data, 8)?;
                let nparams = match ty {
                    0 => 1usize,
                    1 => 3,
                    2 => 4,
                    3 => 5,
                    4 => 7,
                    _ => return Err(DiamError::UnsupportedFormat),
                };
                if data.len() < 12 + nparams * 4 {
                    return Err(DiamError::InvalidHeader);
                }
                let mut params = [0.0f32; 7];
                for (i, slot) in params.iter_mut().take(nparams).enumerate() {
                    *slot = read_s15fixed16(data, 12 + i * 4)?;
                }
                Ok(Self::Para { ty, params })
            }
            _ => Err(DiamError::UnsupportedFormat),
        }
    }

    fn eval(&self, x: f32) -> f32 {
        let xc = x.clamp(0.0, 1.0);
        match self {
            Self::Identity => xc,
            Self::Gamma(g) => pow_f32(xc, *g),
            Self::Lut(lut) => {
                if lut.is_empty() {
                    return xc;
                }
                let pos = xc * (lut.len() - 1) as f32;
                let idx = (pos as usize).min(lut.len() - 1);
                let next = (idx + 1).min(lut.len() - 1);
                let frac = pos - idx as f32;
                let a = lut.get(idx).copied().unwrap_or(xc);
                let b = lut.get(next).copied().unwrap_or(a);
                a * (1.0 - frac) + b * frac
            }
            Self::Para { ty, params } => {
                let [g, a, b, c, d, e, f] = *params;
                match ty {
                    0 => pow_f32(xc, g),
                    1 => {
                        if a.abs() > 1e-6 && xc >= -b / a {
                            pow_f32(a * xc + b, g)
                        } else {
                            0.0
                        }
                    }
                    2 => {
                        if a.abs() > 1e-6 && xc >= -b / a {
                            pow_f32(a * xc + b, g) + c
                        } else {
                            c
                        }
                    }
                    3 => {
                        if xc >= d {
                            pow_f32(a * xc + b, g)
                        } else {
                            c * xc
                        }
                    }
                    4 => {
                        if xc >= d {
                            pow_f32(a * xc + b, g) + e
                        } else {
                            c * xc + f
                        }
                    }
                    _ => xc,
                }
            }
        }
    }
}

/// Parsed ICCv4 `A2B0` 3D lookup table (`mft1`, `mft2`, or `mAB `).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
struct IccLut3D {
    grid: usize,
    /// Row-major flattened `grid^3 * 3` normalized output entries in `[0, 1]`.
    clut: Vec<f32>,
    is_lab_pcs: bool,
    a_curves: Option<[IccCurve; 3]>,
    b_curves: Option<[IccCurve; 3]>,
}

#[cfg(feature = "alloc")]
impl IccLut3D {
    fn eval(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut x = rgb;
        if let Some(ref ac) = self.a_curves {
            x = [ac[0].eval(x[0]), ac[1].eval(x[1]), ac[2].eval(x[2])];
        }
        let g = self.grid;
        let max_g = (g - 1) as f32;
        let gx = (x[0].clamp(0.0, 1.0) * max_g).clamp(0.0, max_g);
        let gy = (x[1].clamp(0.0, 1.0) * max_g).clamp(0.0, max_g);
        let gz = (x[2].clamp(0.0, 1.0) * max_g).clamp(0.0, max_g);
        let x0 = (gx as usize).min(g - 1);
        let y0 = (gy as usize).min(g - 1);
        let z0 = (gz as usize).min(g - 1);
        let x1 = (x0 + 1).min(g - 1);
        let y1 = (y0 + 1).min(g - 1);
        let z1 = (z0 + 1).min(g - 1);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let fz = gz - z0 as f32;

        let sample = |ix: usize, iy: usize, iz: usize| -> [f32; 3] {
            let off = ((ix * g + iy) * g + iz) * 3;
            [
                self.clut.get(off).copied().unwrap_or(0.0),
                self.clut.get(off + 1).copied().unwrap_or(0.0),
                self.clut.get(off + 2).copied().unwrap_or(0.0),
            ]
        };
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };

        let c00 = lerp3(sample(x0, y0, z0), sample(x0, y0, z1), fz);
        let c01 = lerp3(sample(x0, y1, z0), sample(x0, y1, z1), fz);
        let c10 = lerp3(sample(x1, y0, z0), sample(x1, y0, z1), fz);
        let c11 = lerp3(sample(x1, y1, z0), sample(x1, y1, z1), fz);
        let c0 = lerp3(c00, c01, fy);
        let c1 = lerp3(c10, c11, fy);
        let mut out = lerp3(c0, c1, fx);
        if let Some(ref bc) = self.b_curves {
            out = [bc[0].eval(out[0]), bc[1].eval(out[1]), bc[2].eval(out[2])];
        }
        if self.is_lab_pcs {
            let lab = [
                out[0] * 100.0,
                out[1] * 255.0 - 128.0,
                out[2] * 255.0 - 128.0,
            ];
            lab_d50_to_linear_srgb(lab)
        } else {
            // XYZ PCS normalized so 1.0 -> 32768/65535 ≈ 1.99997 max.
            let xyz = [out[0] * 1.999_97, out[1] * 1.999_97, out[2] * 1.999_97];
            xyz_d50_to_linear_srgb(xyz)
        }
    }
}

/// Parsed ICCv4 `A2B0` 4-channel (CMYK) lookup table (`mft1`, `mft2`, or `mAB `).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
struct IccLut4D {
    grid: [usize; 4],
    /// Row-major flattened `g0 * g1 * g2 * g3 * 3` normalized output entries in `[0, 1]`.
    clut: Vec<f32>,
    is_lab_pcs: bool,
}

#[cfg(feature = "alloc")]
impl IccLut4D {
    fn eval(&self, cmyk: [f32; 4]) -> [f32; 3] {
        let g = self.grid;
        let axis_calc = |val: f32, dim: usize| -> (usize, usize, f32) {
            let max_i = dim.saturating_sub(1);
            let max_g = max_i as f32;
            let pos = (val.clamp(0.0, 1.0) * max_g).clamp(0.0, max_g);
            let i0 = (pos as usize).min(max_i);
            let i1 = (i0 + 1).min(max_i);
            (i0, i1, pos - i0 as f32)
        };
        let (a0, b0, f0) = axis_calc(cmyk[0], g[0]);
        let (a1, b1, f1) = axis_calc(cmyk[1], g[1]);
        let (a2, b2, f2) = axis_calc(cmyk[2], g[2]);
        let (a3, b3, f3) = axis_calc(cmyk[3], g[3]);
        let idx0 = [a0, a1, a2, a3];
        let idx1 = [b0, b1, b2, b3];
        let frac = [f0, f1, f2, f3];
        let s3 = g[3] * 3;
        let s2 = g[2] * s3;
        let s1 = g[1] * s2;
        let sample = |i0: usize, i1: usize, i2: usize, i3: usize| -> [f32; 3] {
            let off = i0 * s1 + i1 * s2 + i2 * s3 + i3 * 3;
            [
                self.clut.get(off).copied().unwrap_or(0.0),
                self.clut.get(off + 1).copied().unwrap_or(0.0),
                self.clut.get(off + 2).copied().unwrap_or(0.0),
            ]
        };
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        // Quadrilinear interpolation over the 16 corners of the 4D hypercube.
        let mut acc = [0.0_f32; 3];
        for corner in 0..16usize {
            let i0 = if (corner & 8) != 0 { idx1[0] } else { idx0[0] };
            let i1 = if (corner & 4) != 0 { idx1[1] } else { idx0[1] };
            let i2 = if (corner & 2) != 0 { idx1[2] } else { idx0[2] };
            let i3 = if (corner & 1) != 0 { idx1[3] } else { idx0[3] };
            let w0 = if (corner & 8) != 0 {
                frac[0]
            } else {
                1.0 - frac[0]
            };
            let w1 = if (corner & 4) != 0 {
                frac[1]
            } else {
                1.0 - frac[1]
            };
            let w2 = if (corner & 2) != 0 {
                frac[2]
            } else {
                1.0 - frac[2]
            };
            let w3 = if (corner & 1) != 0 {
                frac[3]
            } else {
                1.0 - frac[3]
            };
            let w = w0 * w1 * w2 * w3;
            let v = sample(i0, i1, i2, i3);
            acc = lerp3(acc, [acc[0] + v[0], acc[1] + v[1], acc[2] + v[2]], w);
        }
        if self.is_lab_pcs {
            let lab = [
                acc[0] * 100.0,
                acc[1] * 255.0 - 128.0,
                acc[2] * 255.0 - 128.0,
            ];
            lab_d50_to_linear_srgb(lab)
        } else {
            let xyz = [acc[0] * 1.999_97, acc[1] * 1.999_97, acc[2] * 1.999_97];
            xyz_d50_to_linear_srgb(xyz)
        }
    }
}

/// Fallback CMYK `[0, 1]^4` to linear sRGB conversion when no 4-channel ICC `A2B0` CLUT is present.
#[cfg(any(feature = "alloc", test))]
#[inline]
#[must_use]
pub fn cmyk_fallback_to_linear_srgb(cmyk: [f32; 4]) -> [f32; 3] {
    let k_inv = 1.0 - cmyk[3].clamp(0.0, 1.0);
    let sr = (1.0 - cmyk[0].clamp(0.0, 1.0)) * k_inv;
    let sg = (1.0 - cmyk[1].clamp(0.0, 1.0)) * k_inv;
    let sb = (1.0 - cmyk[2].clamp(0.0, 1.0)) * k_inv;
    let to_lin = |c: f32| {
        if c <= 0.040_45 {
            c / 12.92
        } else {
            pow_f32((c + 0.055) / 1.055, 2.4)
        }
    };
    [to_lin(sr), to_lin(sg), to_lin(sb)]
}

/// Parsed ICCv4 profile supporting Matrix/TRC (`rXYZ`/`gXYZ`/`bXYZ`/`rTRC`/`gTRC`/`bTRC`/`wtpt`)
/// and 3-channel RGB or 4-channel CMYK `A2B0` LUT (`mft1`, `mft2`, `mAB `) evaluation to linear sRGB (D65).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct IccProfile {
    a2b0: Option<IccLut3D>,
    a2b0_4d: Option<IccLut4D>,
    matrix: Option<[[f32; 3]; 3]>,
    trc: [IccCurve; 3],
}

#[cfg(feature = "alloc")]
impl IccProfile {
    /// Parses and validates an ICCv4 profile byte slice without panicking on malformed tags.
    pub fn parse(data: &[u8]) -> Result<Self, DiamError> {
        if data.len() < 132 {
            return Err(DiamError::InvalidHeader);
        }
        let pcs = data.get(20..24).ok_or(DiamError::InvalidHeader)?;
        let is_lab_pcs = pcs == b"Lab ";
        let tag_count = read_be_u32(data, 128)? as usize;
        if tag_count > 256 {
            return Err(DiamError::InvalidHeader);
        }
        let table_end = 132usize
            .checked_add(tag_count.checked_mul(12).ok_or(DiamError::InvalidHeader)?)
            .ok_or(DiamError::InvalidHeader)?;
        if table_end > data.len() {
            return Err(DiamError::UnexpectedEof);
        }

        let mut tags: Vec<([u8; 4], &[u8])> = Vec::with_capacity(tag_count);
        for i in 0..tag_count {
            let base = 132 + i * 12;
            let sig_s = data.get(base..base + 4).ok_or(DiamError::UnexpectedEof)?;
            let sig: [u8; 4] = sig_s.try_into().map_err(|_| DiamError::InvalidHeader)?;
            let off = read_be_u32(data, base + 4)? as usize;
            let len = read_be_u32(data, base + 8)? as usize;
            let end = off.checked_add(len).ok_or(DiamError::InvalidHeader)?;
            let payload = data.get(off..end).ok_or(DiamError::InvalidHeader)?;
            tags.push((sig, payload));
        }
        let find_tag = |name: &[u8; 4]| tags.iter().find(|(s, _)| s == name).map(|(_, p)| *p);

        // Parse optional A2B0 LUT (3-channel RGB or 4-channel CMYK).
        let (a2b0, a2b0_4d) = if let Some(p) = find_tag(b"A2B0") {
            (
                parse_a2b0_tag(p, is_lab_pcs).ok(),
                parse_a2b0_4d_tag(p, is_lab_pcs).ok(),
            )
        } else {
            (None, None)
        };

        // Parse optional Matrix/TRC.
        let matrix = if let (Some(rx), Some(gx), Some(bx)) =
            (find_tag(b"rXYZ"), find_tag(b"gXYZ"), find_tag(b"bXYZ"))
        {
            let r = parse_xyz_tag(rx)?;
            let g = parse_xyz_tag(gx)?;
            let b = parse_xyz_tag(bx)?;
            let rgb_to_xyz = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
            let adapt = bradford_adapt(D50_XYZ, D65_XYZ);
            Some(mat3_mul(&XYZ_D65_TO_SRGB, &mat3_mul(&adapt, &rgb_to_xyz)))
        } else {
            None
        };

        let r_trc = find_tag(b"rTRC")
            .and_then(|p| IccCurve::parse(p).ok())
            .unwrap_or(IccCurve::Identity);
        let g_trc = find_tag(b"gTRC")
            .and_then(|p| IccCurve::parse(p).ok())
            .unwrap_or_else(|| r_trc.clone());
        let b_trc = find_tag(b"bTRC")
            .and_then(|p| IccCurve::parse(p).ok())
            .unwrap_or_else(|| r_trc.clone());

        if a2b0.is_none() && a2b0_4d.is_none() && matrix.is_none() {
            return Err(DiamError::InvalidHeader);
        }

        Ok(Self {
            a2b0,
            a2b0_4d,
            matrix,
            trc: [r_trc, g_trc, b_trc],
        })
    }

    /// Evaluates an encoded CMYK sample in `[0, 1]^4` to linear sRGB (D65).
    /// Uses the parsed 4-channel `A2B0` CLUT if present, otherwise [`cmyk_fallback_to_linear_srgb`].
    #[must_use]
    pub fn eval_cmyk_to_linear_srgb(&self, cmyk: [f32; 4]) -> [f32; 3] {
        if let Some(ref lut4) = self.a2b0_4d {
            return lut4.eval(cmyk);
        }
        cmyk_fallback_to_linear_srgb(cmyk)
    }

    /// Evaluates an encoded RGB sample in `[0, 1]` to linear sRGB (D65).
    #[must_use]
    pub fn eval_to_linear_srgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        if let Some(ref lut) = self.a2b0 {
            return lut.eval(rgb);
        }
        if let Some(ref mat) = self.matrix {
            let lin = [
                self.trc[0].eval(rgb[0]),
                self.trc[1].eval(rgb[1]),
                self.trc[2].eval(rgb[2]),
            ];
            return mat3_mul_vec(mat, lin);
        }
        rgb
    }
}

#[cfg(feature = "alloc")]
fn parse_xyz_tag(data: &[u8]) -> Result<[f32; 3], DiamError> {
    if data.get(..4) != Some(b"XYZ ") || data.len() < 20 {
        return Err(DiamError::InvalidHeader);
    }
    Ok([
        read_s15fixed16(data, 8)?,
        read_s15fixed16(data, 12)?,
        read_s15fixed16(data, 16)?,
    ])
}

#[cfg(feature = "alloc")]
fn parse_a2b0_tag(data: &[u8], is_lab_pcs: bool) -> Result<IccLut3D, DiamError> {
    let sig = data.get(..4).ok_or(DiamError::InvalidHeader)?;
    match sig {
        b"mft1" => {
            if data.len() < 52 {
                return Err(DiamError::InvalidHeader);
            }
            let in_ch = data.get(8).copied().ok_or(DiamError::UnexpectedEof)?;
            let out_ch = data.get(9).copied().ok_or(DiamError::UnexpectedEof)?;
            let grid = usize::from(data.get(10).copied().ok_or(DiamError::UnexpectedEof)?);
            if in_ch != 3 || out_ch != 3 || !(2..=65).contains(&grid) {
                return Err(DiamError::UnsupportedFormat);
            }
            let clut_entries = grid * grid * grid * 3;
            let clut_off = 52 + 3 * 256;
            let clut_bytes = data
                .get(clut_off..clut_off + clut_entries)
                .ok_or(DiamError::UnexpectedEof)?;
            let clut = clut_bytes.iter().map(|&b| f32::from(b) / 255.0).collect();
            Ok(IccLut3D {
                grid,
                clut,
                is_lab_pcs,
                a_curves: None,
                b_curves: None,
            })
        }
        b"mft2" => {
            if data.len() < 52 {
                return Err(DiamError::InvalidHeader);
            }
            let in_ch = data.get(8).copied().ok_or(DiamError::UnexpectedEof)?;
            let out_ch = data.get(9).copied().ok_or(DiamError::UnexpectedEof)?;
            let grid = usize::from(data.get(10).copied().ok_or(DiamError::UnexpectedEof)?);
            if in_ch != 3 || out_ch != 3 || !(2..=65).contains(&grid) {
                return Err(DiamError::UnsupportedFormat);
            }
            let in_ent = usize::from(read_be_u16(data, 48)?);
            let clut_entries = grid * grid * grid * 3;
            let clut_off = 52 + 3 * in_ent * 2;
            let end = clut_off + clut_entries * 2;
            if end > data.len() {
                return Err(DiamError::UnexpectedEof);
            }
            let mut clut = Vec::with_capacity(clut_entries);
            for i in 0..clut_entries {
                clut.push(f32::from(read_be_u16(data, clut_off + i * 2)?) / 65_535.0);
            }
            Ok(IccLut3D {
                grid,
                clut,
                is_lab_pcs,
                a_curves: None,
                b_curves: None,
            })
        }
        b"mAB " => {
            if data.len() < 32 {
                return Err(DiamError::InvalidHeader);
            }
            let in_ch = data.get(8).copied().ok_or(DiamError::UnexpectedEof)?;
            let out_ch = data.get(9).copied().ok_or(DiamError::UnexpectedEof)?;
            if in_ch != 3 || out_ch != 3 {
                return Err(DiamError::UnsupportedFormat);
            }
            let clut_off = read_be_u32(data, 24)? as usize;
            if clut_off == 0 || data.len() < clut_off + 20 {
                return Err(DiamError::InvalidHeader);
            }
            let grid = usize::from(
                data.get(clut_off)
                    .copied()
                    .ok_or(DiamError::UnexpectedEof)?,
            );
            if !(2..=65).contains(&grid) {
                return Err(DiamError::UnsupportedFormat);
            }
            let precision = data
                .get(clut_off + 16)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            let clut_entries = grid * grid * grid * 3;
            let start = clut_off + 20;
            let clut = if precision == 1 {
                let bytes = data
                    .get(start..start + clut_entries)
                    .ok_or(DiamError::UnexpectedEof)?;
                bytes.iter().map(|&b| f32::from(b) / 255.0).collect()
            } else if precision == 2 {
                let end = start + clut_entries * 2;
                if end > data.len() {
                    return Err(DiamError::UnexpectedEof);
                }
                let mut v = Vec::with_capacity(clut_entries);
                for i in 0..clut_entries {
                    v.push(f32::from(read_be_u16(data, start + i * 2)?) / 65_535.0);
                }
                v
            } else {
                return Err(DiamError::UnsupportedFormat);
            };
            Ok(IccLut3D {
                grid,
                clut,
                is_lab_pcs,
                a_curves: None,
                b_curves: None,
            })
        }
        _ => Err(DiamError::UnsupportedFormat),
    }
}

#[cfg(feature = "alloc")]
fn parse_a2b0_4d_tag(data: &[u8], is_lab_pcs: bool) -> Result<IccLut4D, DiamError> {
    let sig = data.get(..4).ok_or(DiamError::InvalidHeader)?;
    match sig {
        b"mft1" => {
            if data.len() < 52 {
                return Err(DiamError::InvalidHeader);
            }
            let in_ch = data.get(8).copied().ok_or(DiamError::UnexpectedEof)?;
            let out_ch = data.get(9).copied().ok_or(DiamError::UnexpectedEof)?;
            let g = usize::from(data.get(10).copied().ok_or(DiamError::UnexpectedEof)?);
            if in_ch != 4 || out_ch != 3 || !(2..=33).contains(&g) {
                return Err(DiamError::UnsupportedFormat);
            }
            let clut_entries = g
                .checked_mul(g)
                .and_then(|v| v.checked_mul(g))
                .and_then(|v| v.checked_mul(g))
                .and_then(|v| v.checked_mul(3))
                .ok_or(DiamError::InvalidHeader)?;
            let clut_off = 52 + 4 * 256;
            let clut_bytes = data
                .get(clut_off..clut_off + clut_entries)
                .ok_or(DiamError::UnexpectedEof)?;
            let clut = clut_bytes.iter().map(|&b| f32::from(b) / 255.0).collect();
            Ok(IccLut4D {
                grid: [g, g, g, g],
                clut,
                is_lab_pcs,
            })
        }
        b"mft2" => {
            if data.len() < 52 {
                return Err(DiamError::InvalidHeader);
            }
            let in_ch = data.get(8).copied().ok_or(DiamError::UnexpectedEof)?;
            let out_ch = data.get(9).copied().ok_or(DiamError::UnexpectedEof)?;
            let g = usize::from(data.get(10).copied().ok_or(DiamError::UnexpectedEof)?);
            if in_ch != 4 || out_ch != 3 || !(2..=33).contains(&g) {
                return Err(DiamError::UnsupportedFormat);
            }
            let in_ent = usize::from(read_be_u16(data, 48)?);
            let clut_entries = g
                .checked_mul(g)
                .and_then(|v| v.checked_mul(g))
                .and_then(|v| v.checked_mul(g))
                .and_then(|v| v.checked_mul(3))
                .ok_or(DiamError::InvalidHeader)?;
            let clut_off = 52 + 4 * in_ent * 2;
            let end = clut_off
                .checked_add(
                    clut_entries
                        .checked_mul(2)
                        .ok_or(DiamError::InvalidHeader)?,
                )
                .ok_or(DiamError::InvalidHeader)?;
            if end > data.len() {
                return Err(DiamError::UnexpectedEof);
            }
            let mut clut = Vec::with_capacity(clut_entries);
            for i in 0..clut_entries {
                clut.push(f32::from(read_be_u16(data, clut_off + i * 2)?) / 65_535.0);
            }
            Ok(IccLut4D {
                grid: [g, g, g, g],
                clut,
                is_lab_pcs,
            })
        }
        b"mAB " => {
            if data.len() < 32 {
                return Err(DiamError::InvalidHeader);
            }
            let in_ch = data.get(8).copied().ok_or(DiamError::UnexpectedEof)?;
            let out_ch = data.get(9).copied().ok_or(DiamError::UnexpectedEof)?;
            if in_ch != 4 || out_ch != 3 {
                return Err(DiamError::UnsupportedFormat);
            }
            let clut_off = read_be_u32(data, 24)? as usize;
            if clut_off == 0 || data.len() < clut_off + 20 {
                return Err(DiamError::InvalidHeader);
            }
            let grid = [
                usize::from(
                    data.get(clut_off)
                        .copied()
                        .ok_or(DiamError::UnexpectedEof)?,
                ),
                usize::from(
                    data.get(clut_off + 1)
                        .copied()
                        .ok_or(DiamError::UnexpectedEof)?,
                ),
                usize::from(
                    data.get(clut_off + 2)
                        .copied()
                        .ok_or(DiamError::UnexpectedEof)?,
                ),
                usize::from(
                    data.get(clut_off + 3)
                        .copied()
                        .ok_or(DiamError::UnexpectedEof)?,
                ),
            ];
            if grid.iter().any(|&g| !(2..=33).contains(&g)) {
                return Err(DiamError::UnsupportedFormat);
            }
            let precision = data
                .get(clut_off + 16)
                .copied()
                .ok_or(DiamError::UnexpectedEof)?;
            let clut_entries = grid[0]
                .checked_mul(grid[1])
                .and_then(|v| v.checked_mul(grid[2]))
                .and_then(|v| v.checked_mul(grid[3]))
                .and_then(|v| v.checked_mul(3))
                .ok_or(DiamError::InvalidHeader)?;
            let start = clut_off + 20;
            let clut = if precision == 1 {
                let bytes = data
                    .get(start..start + clut_entries)
                    .ok_or(DiamError::UnexpectedEof)?;
                bytes.iter().map(|&b| f32::from(b) / 255.0).collect()
            } else if precision == 2 {
                let end = start
                    .checked_add(
                        clut_entries
                            .checked_mul(2)
                            .ok_or(DiamError::InvalidHeader)?,
                    )
                    .ok_or(DiamError::InvalidHeader)?;
                if end > data.len() {
                    return Err(DiamError::UnexpectedEof);
                }
                let mut v = Vec::with_capacity(clut_entries);
                for i in 0..clut_entries {
                    v.push(f32::from(read_be_u16(data, start + i * 2)?) / 65_535.0);
                }
                v
            } else {
                return Err(DiamError::UnsupportedFormat);
            };
            Ok(IccLut4D {
                grid,
                clut,
                is_lab_pcs,
            })
        }
        _ => Err(DiamError::UnsupportedFormat),
    }
}

#[cfg(feature = "alloc")]
fn read_be_u16(data: &[u8], off: usize) -> Result<u16, DiamError> {
    let b = data.get(off..off + 2).ok_or(DiamError::UnexpectedEof)?;
    Ok(u16::from_be_bytes(
        b.try_into().map_err(|_| DiamError::UnexpectedEof)?,
    ))
}

#[cfg(feature = "alloc")]
fn read_be_u32(data: &[u8], off: usize) -> Result<u32, DiamError> {
    let b = data.get(off..off + 4).ok_or(DiamError::UnexpectedEof)?;
    Ok(u32::from_be_bytes(
        b.try_into().map_err(|_| DiamError::UnexpectedEof)?,
    ))
}

#[cfg(feature = "alloc")]
fn read_s15fixed16(data: &[u8], off: usize) -> Result<f32, DiamError> {
    let v = read_be_u32(data, off)? as i32;
    Ok(v as f32 / 65_536.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_gamut_and_hdr_eotf_conversions() {
        let p3 = JxlColourEncoding {
            primaries: JxlPrimaries::P3,
            white_point: JxlWhitePoint::D65,
            transfer_function: JxlTransferFunction::Srgb,
            ..JxlColourEncoding::default()
        };
        let m = p3.to_linear_srgb_matrix();
        // Pure P3 white (1,1,1) maps to sRGB white (1,1,1).
        let w = p3.to_linear_srgb([1.0, 1.0, 1.0], &m);
        assert!((w[0] - 1.0).abs() < 0.02);
        assert!((w[1] - 1.0).abs() < 0.02);
        assert!((w[2] - 1.0).abs() < 0.02);

        // PQ and HLG EOTFs are monotonic and tone-map to [0, 1].
        let pq = JxlColourEncoding {
            primaries: JxlPrimaries::Rec2100,
            transfer_function: JxlTransferFunction::Pq,
            ..JxlColourEncoding::default()
        };
        assert!(pq.is_hdr());
        let mpq = pq.to_linear_srgb_matrix();
        let lo = pq.to_linear_srgb([0.2, 0.2, 0.2], &mpq);
        let hi = pq.to_linear_srgb([0.8, 0.8, 0.8], &mpq);
        assert!(hi[0] > lo[0] && hi[0] <= 1.0);

        let hlg = JxlColourEncoding {
            primaries: JxlPrimaries::Rec2100,
            transfer_function: JxlTransferFunction::Hlg,
            ..JxlColourEncoding::default()
        };
        assert!(hlg.is_hdr());
        assert!(hlg_eotf_normalized(0.75) > hlg_eotf_normalized(0.25));
    }

    #[test]
    fn high_bit_depth_and_float_normalization() {
        assert!((normalize_sample_to_f32(1023, 10, 0) - 1.0).abs() < 1e-5);
        assert!((normalize_sample_to_f32(4095, 12, 0) - 1.0).abs() < 1e-5);
        assert!((normalize_sample_to_f32(65535, 16, 0) - 1.0).abs() < 1e-5);
        // IEEE-754 fp16 1.0 = 0x3C00
        assert!((normalize_sample_to_f32(0x3C00, 16, 5) - 1.0).abs() < 1e-5);
        // IEEE-754 fp32 0.5 = 0x3F00_0000
        assert!((normalize_sample_to_f32(0x3F00_0000, 32, 8) - 0.5).abs() < 1e-5);
    }

    #[test]
    #[cfg(feature = "alloc")]
    fn icc_matrix_trc_and_a2b0_eval() {
        // Minimal ICCv4 profile with rXYZ/gXYZ/bXYZ and rTRC (para type 0, gamma 2.2).
        let mut prof = vec![0u8; 256];
        prof[20..24].copy_from_slice(b"XYZ ");
        prof[128..132].copy_from_slice(&4u32.to_be_bytes());
        let write_tag = |buf: &mut [u8], idx: usize, sig: &[u8; 4], off: u32, len: u32| {
            let b = 132 + idx * 12;
            buf[b..b + 4].copy_from_slice(sig);
            buf[b + 4..b + 8].copy_from_slice(&off.to_be_bytes());
            buf[b + 8..b + 12].copy_from_slice(&len.to_be_bytes());
        };
        write_tag(&mut prof, 0, b"rXYZ", 180, 20);
        write_tag(&mut prof, 1, b"gXYZ", 200, 20);
        write_tag(&mut prof, 2, b"bXYZ", 220, 20);
        write_tag(&mut prof, 3, b"rTRC", 240, 16);

        let write_xyz = |buf: &mut [u8], off: usize, x: f32, y: f32, z: f32| {
            buf[off..off + 4].copy_from_slice(b"XYZ ");
            buf[off + 8..off + 12].copy_from_slice(&((x * 65536.0) as i32).to_be_bytes());
            buf[off + 12..off + 16].copy_from_slice(&((y * 65536.0) as i32).to_be_bytes());
            buf[off + 16..off + 20].copy_from_slice(&((z * 65536.0) as i32).to_be_bytes());
        };
        // Approximate sRGB D50 XYZ primaries
        write_xyz(&mut prof, 180, 0.4360, 0.2225, 0.0139);
        write_xyz(&mut prof, 200, 0.3851, 0.7169, 0.0971);
        write_xyz(&mut prof, 220, 0.1431, 0.0606, 0.7141);
        // para type 0, gamma = 2.2
        prof[240..244].copy_from_slice(b"para");
        prof[248..250].copy_from_slice(&0u16.to_be_bytes());
        prof[252..256].copy_from_slice(&((2.2 * 65536.0) as i32).to_be_bytes());

        let parsed = IccProfile::parse(&prof).expect("valid ICC profile");
        let white = parsed.eval_to_linear_srgb([1.0, 1.0, 1.0]);
        assert!((white[0] - 1.0).abs() < 0.05);
        assert!((white[1] - 1.0).abs() < 0.05);
        assert!((white[2] - 1.0).abs() < 0.05);

        // Malformed ICC input must return Err without panicking.
        assert!(IccProfile::parse(&[0u8; 10]).is_err());
        assert!(decode_jxl_icc_stream(&[0xFF, 0xFF]).is_err());
    }

    #[test]
    #[cfg(feature = "alloc")]
    fn brotli_uncompressed_roundtrip() {
        // WBITS=16 (bit 0 = 0), ISLAST=0 (bit 1 = 0), MNIBBLES=4 (bits 2..4 = 0),
        // MLEN-1=3 -> 4 bytes (bits 4..20 = 3), ISUNCOMPRESSED=1 (bit 20 = 1), pad to byte.
        let mut raw = vec![0x30, 0x00, 0x10];
        raw.extend_from_slice(b"TEST");
        // Terminating empty last block: ISLAST=1, ISLASTEMPTY=1 (bits = 0b11).
        raw.push(0x03);
        let (out, consumed) = brotli_decompress(&raw, 64).expect("brotli uncompressed");
        assert_eq!(out, b"TEST");
        assert_eq!(consumed, raw.len());
    }

    #[test]
    fn cmyk_fallback_conversion() {
        let white = cmyk_fallback_to_linear_srgb([0.0, 0.0, 0.0, 0.0]);
        assert!((white[0] - 1.0).abs() < 0.01);
        assert!((white[1] - 1.0).abs() < 0.01);
        assert!((white[2] - 1.0).abs() < 0.01);

        let black = cmyk_fallback_to_linear_srgb([0.0, 0.0, 0.0, 1.0]);
        assert!(black[0].abs() < 0.01 && black[1].abs() < 0.01 && black[2].abs() < 0.01);

        let cyan = cmyk_fallback_to_linear_srgb([1.0, 0.0, 0.0, 0.0]);
        assert!(
            cyan[0].abs() < 0.01 && (cyan[1] - 1.0).abs() < 0.01 && (cyan[2] - 1.0).abs() < 0.01
        );
    }

    #[test]
    #[cfg(feature = "alloc")]
    fn icc_cmyk_a2b0_mft1_eval() {
        // Minimal ICCv4 profile with a 4-in 3-out mft1 (grid=2) A2B0 Lab CLUT.
        let grid = 2usize;
        let clut_len = grid * grid * grid * grid * 3;
        let a2b0_off = 148usize;
        let a2b0_len = 52 + 4 * 256 + clut_len;
        let mut prof = vec![0u8; a2b0_off + a2b0_len];
        let prof_len = prof.len() as u32;
        prof[..4].copy_from_slice(&prof_len.to_be_bytes());
        prof[16..20].copy_from_slice(b"CMYK");
        prof[20..24].copy_from_slice(b"Lab ");
        prof[128..132].copy_from_slice(&1u32.to_be_bytes());
        prof[132..136].copy_from_slice(b"A2B0");
        prof[136..140].copy_from_slice(&(a2b0_off as u32).to_be_bytes());
        prof[140..144].copy_from_slice(&(a2b0_len as u32).to_be_bytes());

        prof[a2b0_off..a2b0_off + 4].copy_from_slice(b"mft1");
        prof[a2b0_off + 8] = 4; // in_ch
        prof[a2b0_off + 9] = 3; // out_ch
        prof[a2b0_off + 10] = grid as u8;
        // Fill CLUT with neutral white Lab (L=100 -> 255, a=0 -> 128, b=0 -> 128).
        let clut_start = a2b0_off + 52 + 4 * 256;
        for i in 0..(clut_len / 3) {
            prof[clut_start + i * 3] = 255;
            prof[clut_start + i * 3 + 1] = 128;
            prof[clut_start + i * 3 + 2] = 128;
        }
        let parsed = IccProfile::parse(&prof).expect("valid 4D CMYK A2B0 ICC profile");
        let srgb = parsed.eval_cmyk_to_linear_srgb([0.0, 0.0, 0.0, 0.0]);
        assert!((srgb[0] - 1.0).abs() < 0.08);
        assert!((srgb[1] - 1.0).abs() < 0.08);
        assert!((srgb[2] - 1.0).abs() < 0.08);
    }
}