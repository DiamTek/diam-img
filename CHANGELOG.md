# Changelog

All notable changes to `diam-img` are documented in this file.

## [0.2.0] - 2026-12-16

### Security & Hardening
- **HTTP Daemon (`diam-img-serve`):** Added bounded worker thread pool (`--workers`) with pre-allocated per-worker `OwnedArena`s, 8 KiB header-line caps (`431`), `Transfer-Encoding` (`501`) and duplicate `Content-Length` (`400`) smuggling rejection, `POST /v1/inspect`, optional constant-time Bearer token auth (`--auth-token`), and persistent `--audit-log` option.
- **CLI (`diam-img`):** Added parallel recursive `batch` subcommand (`diam-img batch --in DIR --out DIR [--jobs N]`).
- **WebAssembly (`diam-img-wasm`):** Added zero-dependency `diam-img-wasm` (`v0.1.0`) crate + `diam-img.mjs` for client-side browser sanitization (`pnpm`/`npm` ready).
- **Codecs & Formats (`diam-img-codecs`):**
  - Added pure-Rust WebP VP8L LZ77 + canonical Huffman compression (`0..=231` 8-bit, `232..=279` 9-bit, 0-bit distance codes).
  - Added JPEG `SOF1` support and adaptive PNG row-filter selection (`None`/`Sub`/`Up`).
  - Added pure-Rust **BMP** (`1/4/8/16/24/32-bit` + `RLE4`/`RLE8` decode, 32-bit encode), **GIF** (`87a`/`89a` LZW + 4-pass interlaced decode, GIF89a encode), **ICO** (PNG + `24/32-bit` DIB decode, single & multi-size `16`–`256` PNG-backed encode), **QOI** (full round-trip), **TGA** (`24/32-bit` + type-10 RLE decode, 32-bit encode), **Netpbm** (ASCII `P1`–`P3` & binary `P5`–`P6` decode, `P6` encode), **TIFF** (8-bit RGB/RGBA uncompressed, PackBits, Deflate, JPEG, LZW, and tiled decode; baseline encode), **Radiance HDR** (`#?RADIANCE`/`#?RGBE` uncompressed + adaptive RLE decode with `±Y`/`±X` orientation, encode), **OpenEXR** (uncompressed, RLE, ZIPS, and ZIP scanline & tiled decode; uncompressed `HALF` RGBA encode), **DDS** (uncompressed 32-bit RGBA + BC1–BC5 + DX10 BC6H/BC7 decode, 32-bit encode), **KTX2** (uncompressed `R8G8B8A8` + BC1–BC7 decode, RGBA8 encode), **VP8** (lossy keyframe decode/encode with `Vp8BoolReader`/`Vp8BoolWriter`, `fdct4x4`, `B_PRED` 4×4 intra modes, `iwht4x4`, `idct4x4_add`, loop filter, and `encode_vp8_webp`), **Camera RAW** (`demosaic_rggb_u8` Bayer demosaicing + TIFF-backed `decode_raw_rgba`), and **SVG** (XXE/`<script>`/`<iframe>`/`<object>`/`<embed>`/`data:text/html`/`on*=` rejection + comment/PI stripping).
  - Added pure-Rust header/container/NAL inspection modules for **HEIC/HEIF** (`parse_heic_container`, `parse_hevc_nal_units`), **JPEG XL (JXL)** (`parse_jxl_info` ISOBMFF `jxlc` + `SizeHeader`), and **AV1** (`parse_av1_sequence_header`, `parse_av1_obus`).
- **Core (`diam-img-core`):** Added `#![no_std]` image manipulation primitives (`crop_rgba`, `alpha_composite_rgba`, `box_blur_rgba`).
- **Windows Sandbox (`diam-img-sandbox`):** Expand process working set (`SetProcessWorkingSetSize`) prior to `VirtualLock`.
- **Licensing:** Added `Copyright (C) 2026 DiamTek / Alexéy Shishkin` and GNU AGPL v3 headers across all source files.

### Distribution, Bindings & Verification
- **Container & Kubernetes:** Added non-root `distroless` `Dockerfile` and hardened `deploy/k8s.yaml` (`runAsNonRoot`, `readOnlyRootFilesystem`, `drop: ["ALL"]`, `RuntimeDefault` seccomp).
- **Python FFI:** Added `ctypes` binding (`crates/diam-img-ffi/bindings/python/diam_img.py`).
- **Fuzzing & CI:** Added `fuzz/fuzz_targets/fuzz_sanitize.rs`, `cargo-llvm-cov` LCOV coverage job, and `miri` UB checks in CI.

## [0.1.0] - 2026-12-13

### Added
- Initial release of `diam-img-core`, `diam-img-codecs`, `diam-img-sandbox`, `diam-img-ffi`, `diam-img-serve`, and `diam-img` (`diam-img-cli`).
- Pure-Rust, zero-C-dependency image sanitization pipeline (PNG, JPEG, WebP, AVIF inspection) with fixed-RAM volatile-scrubbed `Arena` and `Paranoid` anti-stego mode.