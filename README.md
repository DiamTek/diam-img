# diam-img

[![CI](https://github.com/DiamTek/diam-img/actions/workflows/ci.yml/badge.svg)](https://github.com/DiamTek/diam-img/actions/workflows/ci.yml)
[![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-blue.svg)](#license)

**`diam-img`** is a pure-Rust, zero-C-dependency image sanitizing transcoder designed as a drop-in, security-hardened replacement for legacy ImageMagick and `libvips` image-ingestion pipelines.

It treats every incoming image bitstream as potentially adversarial: decoding into a fixed, caller-bounded memory arena, discarding all untrusted metadata, ancillary chunks, ICC profiles, and trailing polyglot payloads, optionally applying anti-steganography hardening, and reconstructing a canonical, metadata-free output bitstream from decoded pixels alone.

## Why `diam-img` Exists

Legacy media pipelines link millions of lines of C/C++ codec code (`libjpeg`, `libpng`, `libwebp`, `zlib`, `libheif`, `lcms2`) inside unsandboxed worker processes where a single crafted upload can trigger buffer overflows, integer-overflow allocations, decompression bombs, polyglot storage attacks, or EXIF/GPS/XMP data leaks.

`diam-img` eliminates that entire attack surface:

- **100% Pure Rust, Zero C/C++ Bindings:** Zero external crates.io dependencies and zero linked C/C++ libraries. All parsers, DEFLATE/zlib, PNG, JPEG, lossless WebP (`VP8L`), ISOBMFF AVIF container inspection, SHA-256, BLAKE3, ChaCha20, and SIMD resamplers are implemented natively in Rust.
- **No-std Core & Bounded Memory Model:** `diam-img-core` and `diam-img-codecs` compile under `#![no_std]` with a deterministic fixed-RAM bump arena (`Arena` / `OwnedArena`, default `4 MiB`) that processes images fitting within the arena with zero heap allocations. `diam-img-codecs` supports `--no-default-features` (`#![no_std]`, zero-`alloc` fixed-stack fast path), `--features alloc` (growable `#![no_std]` buffers such as JXL Modular `> 64×64`), and `std` (default). Under `std`, larger images use bounded, volatile-scrubbed `ScrubbedVec` buffers strictly capped by `SecurityPolicy` (`max_width = 16,384`, `max_height = 16,384`, `max_pixels = 100,000,000`, `max_progressive_pixels = 16,777,216`, `max_input_bytes = 64 MiB`). Under `#![no_std]`, exceeding the fixed arena returns `DiamError::ArenaExhausted`. Every scratch buffer is volatile-scrubbed (`volatile_zero`) on both success and error paths.
- **Zero `unsafe` in Parsers & Codecs:** Compiler-enforced `#![no_std]`, `#![forbid(unsafe_code)]`, zero external dependencies, and workspace-wide panic-free lints (`clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::indexing_slicing`, `unused_must_use`, `clippy::pedantic` denied in non-test library code) across decoders, encoders, CLI, and HTTP daemon. `unsafe` is isolated solely to verified AVX2/NEON SIMD intrinsics, OS sandbox syscalls, and the `diam-img-ffi` C-ABI boundary.
- **Metadata & Polyglot Annihilation:** Strips EXIF, GPS, XMP, IPTC, comments, embedded thumbnails, unverified ICC profiles, and trailing polyglot data (`<script>`, ZIP archives, extra containers) by re-encoding solely from sanitized RGBA pixels.
- **Decompression Bomb & Resource Guards:** Header dimensions, pixel counts, progressive scan ceilings, and streaming zlib inflation ratios are verified before allocating pixel buffers.
- **Defense-in-Depth OS Sandboxing:** `diam-img-sandbox` applies Linux `seccomp-bpf` + `Landlock`, Windows Job Objects + `VirtualLock` + ACG (`ProcessDynamicCodePolicy`), and macOS `setrlimit` memory/core-dump limits.

## Workspace Crates

| Crate | Path | Purpose |
| --- | --- | --- |
| `diam-img-core` | [`crates/diam-img-core`](crates/diam-img-core) | `#![no_std]` fixed-RAM arena, volatile zeroizer, security policy, ICC hash allowlist, SIMD Lanczos-3/Mitchell resampler, SHA-256, BLAKE3, ChaCha20 steganography scrubber |
| `diam-img-codecs` | [`crates/diam-img-codecs`](crates/diam-img-codecs) | `#![no_std]`, `#![forbid(unsafe_code)]` pure-Rust PNG/JPEG/WebP-`VP8L`/BMP/GIF/ICO/QOI/TGA/Netpbm codecs, container/security inspectors (AVIF/TIFF/HEIC/JXL/SVG/RAW/HDR/EXR/DDS/KTX2), and streaming pipeline |
| `diam-img-sandbox` | [`crates/diam-img-sandbox`](crates/diam-img-sandbox) | Cross-platform OS sandbox and `mlock`/`VirtualLock` pinning hooks (Linux, Windows, macOS) |
| `diam-img-ffi` | [`crates/diam-img-ffi`](crates/diam-img-ffi) | Caller-owned C-ABI dynamic/static library ([`include/diam_img.h`](crates/diam-img-ffi/include/diam_img.h)) and Java 22+ Panama binding ([`DiamImg.java`](crates/diam-img-ffi/bindings/java/DiamImg.java)) |
| `diam-img` | [`crates/diam-img-cli`](crates/diam-img-cli) | Hardened CLI binary (`diam-img`) supporting `sanitize`, `clean`, `inspect`, and parallel `batch` |
| `diam-img-serve` | [`crates/diam-img-serve`](crates/diam-img-serve) | Bounded HTTP/1.1 sanitization microservice (`diam-img-serve`) with Prometheus metrics, Bearer auth, and hash-chained audit logging |
| `diam-img-wasm` | [`crates/diam-img-wasm`](crates/diam-img-wasm) | Zero-dependency WebAssembly (`wasm32`) bindings for client-side browser sanitization |

## Supported Formats

| Format | Inspect / Header Check | Full Pixel Decode | Re-encode (Sanitized) | Notes |
| --- | --- | --- | --- | --- |
| **PNG** | Yes | Yes | Yes | Adaptive `None`/`Sub`/`Up` row filters |
| **JPEG** | Yes | Yes | Yes | `SOF0`, `SOF1`, `SOF2` progressive |
| **WebP (`VP8L`)** | Yes | Yes | Yes | Pure-Rust LZ77 + canonical Huffman |
| **WebP (`VP8` lossy)** | Yes | Yes (keyframe) | Yes (keyframe) | `Vp8BoolReader`/`Writer`, `fdct4x4`, `B_PRED`, `iwht4x4`, `idct4x4_add`, `encode_vp8_webp` |
| **BMP** | Yes | Yes | Yes | 1/4/8/16/24/32-bit + RLE4/RLE8 |
| **QOI** | Yes | Yes | Yes | Full RGBA8 round-trip |
| **GIF** | Yes | Yes (first frame, interlaced) | Yes | `87a`/`89a` LZW |
| **ICO** | Yes | Yes (PNG + 24/32-bit DIB) | Yes | Single & multi-size (`16`–`256`) PNG-backed `.ico` |
| **TGA** | Yes | Yes | Yes | 24/32-bit uncompressed + RLE (type 10) |
| **Netpbm (`P1`–`P3`, `P5`–`P6`)** | Yes | Yes | Yes | ASCII & binary PBM/PGM/PPM (`pnm.rs`) |
| **AVIF** | Yes | Yes (8-bit lossless intra) | Yes (8-bit lossless intra) | ISOBMFF + `av1.rs` Daala CDF 8-bit 4:4:4 `KEY_FRAME` (`OBU_FRAME=6`; inter/10-bit/CDEF pending) |
| **SVG** | Yes | N/A (XML) | Yes (XML strip) | Rejects XXE/`<script>`/`<iframe>`/`on*=`/`data:text/html`; strips comments/PIs |
| **TIFF** | Yes | Yes (uncompressed + PackBits + Deflate + JPEG + LZW + tiles) | Yes | 8-bit RGB/RGBA + PackBits/Deflate/JPEG/LZW + tiled |
| **HEIC / HEIF** | Yes | Yes (intra IDR subset) | Yes (intra IDR subset) | ISOBMFF `ftyp`/`meta`/`ispe`/`mdat` (`IDR_W_RADL = 19`) + `CabacEncoder`/`CabacDecoder` (`DC`/`Planar`/`H`/`V` intra; P/B, Main10, CTU quad-tree, 35-mode angular, SAO/deblocking unsupported) |
| **JPEG XL (JXL)** | Yes | Yes (ISO/IEC 18181-1 & 18181-2) | Yes (ISO/IEC 18181-1 `0xFF 0x0A` Modular lossless, VarDCT lossy & lossless JPEG→JXL) | Modular `src/jxl/` architecture (`mod.rs`, `bitstream.rs`, `container.rs`, `entropy.rs`, `modular.rs`, `upsample.rs`, `vardct.rs`, `vardct_enc.rs`, `icc.rs`, `jbrd.rs`, `simd.rs`, `tests.rs`), `JxlParallelRunner` / `SequentialJxlRunner` multi-group dispatch (wired via `StdJxlParallelRunner` in `diam-img-cli` and `diam-img-serve`), safe 8-lane auto-vectorized kernels (`dct8_row8`/`idct8_row8`, `xyb_to_srgb_rgba8_x8`, `srgb_rgba8_to_xyb_x8`, `ycocg_to_rgb_x8`, `rgb_to_ycocg_x8`, `epf_step_x8`), `ISO/IEC 18181-3` conformance test suite (`tests/jxl_conformance.rs`), and `fuzz_jxl` fuzz target. **Decoding (`ISO/IEC 18181-1` & `18181-2`):** Bare `0xFF 0x0A` codestreams and ISOBMFF container unwrapping (`JXL ` signature, `ftyp` check, contiguous `jxlc`, sequential `jxlp` reassembly with `0x8000_0000` last-fragment enforcement, `jxll` level parsing, bounded `brob` Brotli metadata decompression/validation, `jhgm` gain-map dimension/codestream inspection, and CDR stripping of `Exif`, `xml `, `jumb`, `brob`, `jxll`, `jbrd`); single-group (`<= 64×64` zero-heap `--no-default-features`) and multi-group (`256×256` with `alloc`) Modular (`YCoCg`/`SubGreen`/`Subtract` RCTs, `Palette`, `DeltaPalette`, multi-level odd-dimension `Squeeze`, custom `wp_header` weighted predictor, MA context trees, ANS/prefix entropy) and VarDCT (`Dct2..256`, `Hornuss`, `Afv0..3`, CfL, inverse Gaborish, 3-step EPF, XYB → sRGB), FIR upsampling (`upsampling`/`ec_upsampling` `2×/4×/8×`), progressive LF frames (`lf_level = 1..=4`), high-bit-depth & float pipelines (`10`/`12`/`16`-bit integer and IEEE-754 `fp16`/`fp32` samples), wide-gamut color spaces (`DisplayP3`, `Rec.2100` / `Rec.2020`, `XYZ`, custom primaries with Bradford chromatic adaptation), HDR transfer functions (`PQ` ST 2084 with tone-mapping roll-off, `HLG` ARIB STD-B67, `Linear`, `Gamma`, `DCI`, `Rec.709`), self-contained `#![no_std]` RFC 7932 Brotli decompression + ICCv4 evaluation (`Matrix/TRC` + `A2B0` `lut8`/`lut16`/`mAB` grids for `want_icc = true`), multi-frame animation and layer blending (Clause 11: `RegularFrame`/`ReferenceOnly`, `have_crop`, `save_as_reference`, and `Replace`/`Add`/`Blend`/`AlphaWeightedAdd`/`Mul` compositing), plus auxiliary coding tools (`has_patches`, `has_splines`, `has_noise`), progressive multi-pass VarDCT decoding (`num_passes > 1`, `num_ds`, `pass_shifts`, `downsample`, `last_pass`, `PassGroup` AC accumulation), and lossless JPEG bitstream reconstruction (`jbrd` Annex B via `reconstruct_jxl_jpeg`). **Encoding (`ISO/IEC 18181-1` & `18181-2`):** Spec-compliant `0xFF 0x0A` Modular lossless (`encode_jxl`: `SizeHeader`, `ImageMetadata` for 8-bit sRGB RGB and RGBA with `Alpha`, `FrameHeader`, byte-aligned `TOC`, multi-RCT / `Palette` / MA-tree helpers, forward YCoCg RCT, gradient predictor, ANS + LZ77 and prefix-coded hybrid-integer entropy streams in zero-heap single-group `<= 256×256` and multi-group `alloc` modes), VarDCT lossy (`encode_jxl_vardct` under `alloc`: sRGB → Linear → XYB Annex C, forward Gaborish, multi-`AcStrategy`, forward `8×8` `Dct8`, Butteraugli-distance adaptive perceptual `quant_field`, per-tile `64×64` CfL, optional `Alpha` extra channel, `LfGlobal`, `LfGroup`s, `HfGlobal`, and `PassGroup`s), and lossless JPEG → JXL transcoding (`encode_jpeg_to_jxl` with byte-exact `reconstruct_jxl_jpeg` round-trip). |
| **Camera RAW (CR2/DNG/NEF/ARW)** | Yes | Yes (TIFF/SOF3/Bayer) | Yes (uncompressed DNG) | CR2/TIFF-RAW detection, `Compression = 7` (`SOF3` lossless JPEG, `DHT`, `P = 2..=16`) single-strip/multi-strip/tiled/`SubIFDs` DNG + RGGB Bayer demosaicing (`raw.rs`; compressed NEF/ARW/CR3 unsupported) |
| **Radiance HDR** | Yes | Yes (RGBE) | Yes | `#?RADIANCE` / `#?RGBE` decode (uncompressed + adaptive RLE, `±Y`/`±X`) & encode (`hdr.rs`) |
| **OpenEXR** | Yes | Yes (scanline/tiled) | Yes | Uncompressed, RLE, ZIPS, ZIP, PIZ, PXR24, B44/B44A scanline & tiled decoding; uncompressed `HALF` RGBA encoding |
| **DDS** | Yes | Yes | Yes | Uncompressed 32-bit RGBA + BC1–BC5 + DX10 BC6H/BC7 block decompression |
| **KTX2** | Yes | Yes | Yes | Uncompressed `R8G8B8A8` + BC1–BC7 (`VK_FORMAT_BC1_*`–`BC7_*`) decoding; RGBA8 encoding |

## Installation

### From Source

Requires Rust nightly `1.102` or newer (Edition 2024, configured automatically via [`rust-toolchain.toml`](rust-toolchain.toml)):

```sh
git clone https://github.com/DiamTek/diam-img.git
cd diam-img
cargo build --release -p diam-img
```

### Via Cargo

```sh
cargo install diam-img
```

To install the HTTP sanitization daemon as well:

```sh
cargo install diam-img-serve
```

## CLI Usage

```sh
# Sanitize an untrusted upload into clean WebP (default)
diam-img sanitize --in upload.jpg --out sanitized.webp --max-dim 2048 --quality 85 --json

# Shorthand transcode to PNG
diam-img clean input.png output.png --format png

# Maximum paranoia: ignore EXIF orientation, scrub alpha RGB, micro-scale >= 16px, and perturb LSBs
diam-img sanitize --in photo.jpg --out clean.webp --profile paranoid

# Inspect headers, dimensions, and stripped payload sizes without allocating pixel buffers
diam-img inspect suspect.png --json

# Stream via stdin/stdout inside a pipeline
cat upload.png | diam-img sanitize --in - --out - --format webp > clean.webp
```

Exit codes:
- `0`: Success
- `1`: CLI usage, sandbox setup, or I/O error
- `2`: Security policy rejection (decompression bomb, dimension overflow, animation rejected, inflation ratio exceeded)
- `3`: Corrupt or unsupported input bitstream

## Rust Library Usage

Add `diam-img-core` and `diam-img-codecs` to `Cargo.toml`:

```rust
use diam_img_codecs::sanitize_image;
use diam_img_core::{ImageFormat, OwnedArena, SecurityPolicy};

fn sanitize_upload(raw_bytes: &[u8], out_buf: &mut [u8]) -> Result<usize, diam_img_core::DiamError> {
    let mut owned = OwnedArena::default_4mib();
    let mut arena = owned.as_arena();

    let policy = SecurityPolicy {
        output_format: ImageFormat::WebP,
        target_max_width: 2048,
        target_max_height: 2048,
        quality: 85,
        ..SecurityPolicy::default()
    };

    let (written, _report) = sanitize_image(raw_bytes, out_buf, &mut arena, &policy)?;
    Ok(written)
}
```

## C / FFI Integration

Build the shared and static libraries:

```sh
cargo build --release -p diam-img-ffi
```

Caller-owned memory guarantees no library heap pointers cross the FFI boundary (`include/diam_img.h`):

```c
#include "diam_img.h"

DiamContext *ctx = diam_ctx_create(4 * 1024 * 1024);
DiamPolicy policy = diam_policy_default();
policy.output_format = 0; // WebP
policy.quality = 85;

size_t written = 0;
DiamStatus st = diam_sanitize_buffer(ctx, &policy, in_buf, in_len, out_buf, out_cap, &written);
if (st == DIAM_OK) {
    // Use out_buf[0..written]
}
diam_ctx_destroy(ctx);
```

See [docs/FFI.md](docs/FFI.md) for C and Java 22+ Project Panama (`DiamImg.java`) integration details. `diam-img-ffi` does not invoke process-wide OS sandboxes or Windows Arbitrary Code Guard (`ProcessDynamicCodePolicy`), making it safe inside JIT host runtimes such as the JVM.

## HTTP Microservice Usage

```sh
cargo run --release -p diam-img-serve -- --bind 127.0.0.1:8080 --workers 4 --audit-log audit.log --auth-token "$DIAM_TOKEN"
```

Endpoints:
- `POST /v1/sanitize` — accepts raw image body (`<= 25 MiB`), optional headers `X-Diam-Format`, `X-Diam-Max-Dim`, `X-Diam-Profile`, returning sanitized bytes and `X-Diam-Processing-Us`, `X-Diam-Input-Sha256`, `X-Diam-Output-Sha256`.
- `GET /v1/health` — JSON worker and sandbox readiness report.
- `GET /v1/metrics` — Prometheus text telemetry (`diam_img_requests_total`, `diam_img_rejections_total`, `diam_img_arena_peak_bytes`).

## Security Guarantees & Defaults

Default [`SecurityPolicy`](crates/diam-img-core/src/policy.rs):
- Max input stream size: `64 MiB` (`25 MiB` in `diam-img-serve` HTTP body limit)
- Max dimensions: `16,384 x 16,384`
- Max total pixel count: `100,000,000` (`16,777,216` for progressive JPEG scans)
- Default fixed arena: `4 MiB` (configurable)
- All metadata, unknown chunks, ICC LUTs, and trailing bytes stripped unconditionally
- `Paranoid` profile: disables EXIF orientation, scrubs transparent RGB channels, applies `99.8%` micro-resampling on dimensions `>= 16px`, and applies deterministic linear-space LSB perturbation keyed by `ChaCha20Rng`

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full threat-model and design details.

## License

`diam-img` is licensed under the GNU Affero General Public License v3.0 (`AGPL-3.0-only`). See [LICENSE](LICENSE) for full license terms.

Commercial licenses are available from DiamTek for proprietary or closed-source deployments — contact Alexéy Shishkin (salexey09@gmail.com) for licensing inquiries.