# `diam-img-codecs`

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]` streaming image codecs and sanitization pipeline.

## Supported Formats

- **PNG:** 1/2/4/8/16-bit Grayscale, GrayAlpha, RGB, RGBA, Indexed (`PLTE` + `tRNS`), Adam7 interlaced, APNG first-frame/reject, and canonical metadata-free encoder (`None`/`Sub`/`Up` adaptive filters).
- **JPEG:** Baseline (`SOF0`), Extended (`SOF1`), and Progressive (`SOF2`) decoder (`4:4:4`, `4:2:2`, `4:2:0`, restart markers), and canonical Baseline JFIF encoder.
- **WebP:** Lossless `VP8L` decoder and encoder (LZ77 + canonical Huffman), plus lossy `VP8` keyframe decode/encode (`encode_vp8_webp`).
- **AVIF:** ISOBMFF container inspection and 8-bit lossless intra `KEY_FRAME` (`OBU_FRAME = 6`) decode/encode (`av1.rs`; inter/10-bit/CDEF unsupported).
- **HEIC / HEIF:** ISOBMFF container inspection and intra IDR subset (`IDR_W_RADL = 19`) CABAC decode/encode (`heic.rs`; P/B, Main10, CTU quad-tree, 35-mode angular, SAO/deblocking unsupported).
- **JPEG XL (JXL):** Under `alloc`, supports full ISO/IEC 18181-1 (`0xFF 0x0A`) decoding for both **multi-group Modular** lossless (bit-exact, `max_delta == 0`: MA tree, WP, 14 predictors, RCT, Palette, Squeeze, ANS, LZ77) and **multi-group VarDCT** (`LfGlobal`, `LfGroup`, `HfGlobal`, `PassGroup` AC entropy decoding, `Dct2..256` / `Hornuss` / `Afv0..3` inverse transforms, Chroma-from-Luma, inverse Gaborish, 3-step Edge-Preserving Filter, and XYB → sRGB), plus legacy Modular/VarDCT round-trip (`jxl.rs`). Under `--no-default-features`, preserves the zero-heap `<= 64×64` subset. `encode_jxl` still emits the internal format ahead of standard ISO Modular encoding.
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

- `#![forbid(unsafe_code)]` across every parser, decoder, and encoder.
- Compiler-enforced panic-free library builds via workspace `[workspace.lints]` (`clippy::pedantic`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::indexing_slicing`, and `unused_must_use` denied; malformed or adversarial inputs return typed `DiamError` values).
- Strict header dimension and inflation-ratio caps before pixel allocation.
- Discards all `EXIF`, `XMP`, `IPTC`, text chunks, non-canonical ICC profiles, and trailing polyglot bytes.

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.