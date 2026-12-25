# `diam-img-codecs`

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]` streaming image codecs and sanitization pipeline.

## Supported Formats

- **PNG:** 1/2/4/8/16-bit Grayscale, GrayAlpha, RGB, RGBA, Indexed (`PLTE` + `tRNS`), Adam7 interlaced, APNG first-frame/reject, and canonical metadata-free encoder (`None`/`Sub`/`Up` adaptive filters).
- **JPEG:** Baseline (`SOF0`), Extended (`SOF1`), and Progressive (`SOF2`) decoder (`4:4:4`, `4:2:2`, `4:2:0`, restart markers), and canonical Baseline JFIF encoder.
- **WebP:** Lossless `VP8L` decoder and encoder (LZ77 + canonical Huffman), plus lossy `VP8` keyframe decode/encode (`encode_vp8_webp`).
- **AVIF:** ISOBMFF container inspection and 8-bit lossless intra `KEY_FRAME` (`OBU_FRAME = 6`) decode/encode (`av1.rs`; inter/10-bit/CDEF unsupported).
- **HEIC / HEIF:** ISOBMFF container inspection and intra IDR subset (`IDR_W_RADL = 19`) CABAC decode/encode (`heic.rs`; P/B, Main10, CTU quad-tree, 35-mode angular, SAO/deblocking unsupported).
- **JPEG XL (JXL):**
  - **Modular Architecture (`src/jxl/`):** Organized into `mod.rs` (public API, frame loop, canvas compositing, `JxlParallelRunner` / `SequentialJxlRunner`, `JxlStreamDecoder`, `extract_jxl_metadata_boxes`), `bitstream.rs`, `container.rs`, `entropy.rs`, `modular.rs`, `upsample.rs`, `vardct.rs` (with reusable `VarDctGroupScratch` per-worker buffers), `vardct_enc.rs`, `icc.rs`, `jbrd.rs`, `simd.rs`, and `tests.rs` (unit test suite), plus the `ISO/IEC 18181-3` `.npy` (`v1.0`/`v2.0`) conformance test suite (`tests/jxl_conformance.rs`).
  - **Decoding (`ISO/IEC 18181-1` & `18181-2`):** Bare `0xFF 0x0A` codestreams and ISOBMFF container unwrapping (`JXL ` signature, `ftyp` check, contiguous `jxlc`, sequential `jxlp` reassembly with `0x8000_0000` last-fragment enforcement, `jxll` level parsing, bounded `brob` Brotli metadata decompression/validation, `jhgm` gain-map dimension/codestream inspection, and CDR stripping of `Exif`, `xml `, `jumb`, `brob`, `jxll`, `jbrd`); lossless EXIF `orientation` (`1..=8`) auto-rotation, `alpha_associated` premultiplied alpha unpremultiplication, `kBlack` / `SpotColor` extra channel parsing with 4-channel CMYK `A2B0` (`mft1`/`mft2`/`mAB `) quadrilinear CLUT evaluation + `#![no_std]` fallback, dynamic `group_size_shift` (`0..=3`, `128×128`..`1024×1024`), single-group (`<= 64×64` zero-heap `--no-default-features`) and multi-group (`alloc` via `JxlParallelRunner` / `SequentialJxlRunner`, wired via `sanitize_image_with_jxl_runner` / `sanitize_image_to_vec_with_jxl_runner`) Modular (`YCoCg`/`SubGreen`/`Subtract` RCTs, `Palette`, `DeltaPalette`, multi-level odd-dimension `Squeeze`, custom `wp_header` weighted predictor, MA context trees, ANS/prefix entropy) and VarDCT (`Dct2..256`, `Hornuss`, `Afv0..3`, CfL, inverse Gaborish, 3-step EPF, XYB → sRGB), FIR upsampling (`upsampling`/`ec_upsampling` `2×/4×/8×`), progressive LF frames (`lf_level = 1..=4`), safe 8-lane auto-vectorized kernels (`dct8_row8`/`idct8_row8`, `idct16_row8`/`idct32_row8`, `xyb_to_srgb_rgba8_x8`, `srgb_rgba8_to_xyb_x8`, `ycocg_to_rgb_x8`, `rgb_to_ycocg_x8`, `epf_step_x8` in `jxl/simd.rs`), high-bit-depth & float pipelines (`10`/`12`/`16`-bit integer and IEEE-754 `fp16`/`fp32` samples), wide-gamut color spaces (`DisplayP3`, `Rec.2100` / `Rec.2020`, `XYZ`, custom primaries with Bradford chromatic adaptation), HDR transfer functions (`PQ` ST 2084 with tone-mapping roll-off, `HLG` ARIB STD-B67, `Linear`, `Gamma`, `DCI`, `Rec.709`), self-contained `#![no_std]` RFC 7932 Brotli decompression + ICCv4 evaluation (`Matrix/TRC` + `A2B0` `lut8`/`lut16`/`mAB` grids for `want_icc = true`), multi-frame animation and layer blending (Clause 11: `RegularFrame`/`ReferenceOnly`, `have_crop`, `save_as_reference`, and `Replace`/`Add`/`Blend`/`AlphaWeightedAdd`/`Mul` compositing), plus auxiliary coding tools (`has_patches`, `has_splines`, `has_noise`), progressive multi-pass VarDCT decoding (`num_passes > 1`, `num_ds`, `pass_shifts`, `downsample`, `last_pass`, `PassGroup` AC accumulation), and lossless JPEG bitstream reconstruction (`jbrd` Annex B via `reconstruct_jxl_jpeg`).
  - **Encoding (`ISO/IEC 18181-1` & `18181-2`):** Unified `JxlEncodeOptions<'a>` (`effort`, `lossless`, `distance`, `color_encoding` via `JxlEncodeColorEncoding::{Srgb, DisplayP3, Rec2020Pq, Rec2020Hlg, LinearSrgb}`, optional `icc_profile`) with `encode_jxl_with_options`; spec-compliant `0xFF 0x0A` Modular lossless (`encode_jxl` / `encode_jxl_with_runner` / `encode_jxl_with_group_size_shift`: `SizeHeader`, `ImageMetadata` for 8-bit sRGB RGB and RGBA with `Alpha`, `FrameHeader`, byte-aligned `TOC`, multi-RCT / `Palette` / MA-tree helpers, forward YCoCg RCT, gradient predictor, ANS + LZ77 and prefix-coded hybrid-integer entropy streams in zero-heap single-group `<= 256×256` and multi-group `alloc` modes), VarDCT lossy (`encode_jxl_vardct` / `encode_jxl_vardct_with_options` under `alloc`: sRGB → Linear → XYB Annex C, forward Gaborish, multi-`AcStrategy`, forward `8×8` `Dct8`, Butteraugli-distance adaptive perceptual `quant_field`, per-tile `64×64` CfL, optional `Alpha` extra channel, `LfGlobal`, `LfGroup`s, `HfGlobal`, and `PassGroup`s), and lossless JPEG → JXL transcoding (`encode_jpeg_to_jxl` with byte-exact `reconstruct_jxl_jpeg` round-trip).
- **OpenEXR:** Uncompressed, RLE, ZIPS, ZIP, PIZ, PXR24, and B44/B44A scanline & tiled decode; uncompressed `HALF` RGBA encode.
- **Camera RAW (CR2/DNG/NEF/ARW):** TIFF/`SOF3` lossless JPEG (`Compression = 7`, `P = 2..=16`) single-strip/multi-strip/tiled/`SubIFDs` DNG + RGGB Bayer demosaicing decode; uncompressed DNG encode (`raw.rs`; compressed NEF/ARW/CR3 unsupported).
- **Additional Formats:** BMP, GIF (`87a`/`89a` LZW, interlaced), ICO (PNG + 24/32-bit DIB), QOI, TGA, Netpbm (`P1`–`P3`, `P5`–`P6`), TIFF (uncompressed, PackBits, Deflate, JPEG, LZW, tiled), Radiance HDR, DDS (BC1–BC7), KTX2 (BC1–BC7), and SVG (XML security validation and stripping).

## Memory Behavior

Feature flags:
- `default = ["std"]`: Enables `std` and bounded `ScrubbedVec` buffers capped by `SecurityPolicy` (`max_pixels`, `max_width`, `max_height`) for images exceeding the caller-supplied `Arena` (default `4 MiB`).
- `alloc`: Enables `#![no_std]` growable buffers (such as `IsoModBuffer` for multi-group JXL Modular and VarDCT frames `> 64×64`).
- `--no-default-features`: Zero-`alloc` `#![no_std]` mode using the fixed `<= 64×64` JXL Modular stack fast path; exceeding the arena returns `DiamError::ArenaExhausted`.

Images fitting within the caller-supplied `Arena` execute with zero heap allocations.

## Security Guarantees

- `#![no_std]`, `#![forbid(unsafe_code)]`, and zero external dependencies across every parser, decoder, and encoder.
- Compiler-enforced panic-free library builds via workspace `[workspace.lints]` (`clippy::pedantic`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::indexing_slicing`, and `unused_must_use` denied in non-test library code; malformed or adversarial inputs return typed `DiamError` values).
- Strict header dimension and inflation-ratio caps before pixel allocation.
- Discards all `EXIF`, `XMP`, `IPTC`, text chunks, non-canonical ICC profiles, and trailing polyglot bytes.

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.