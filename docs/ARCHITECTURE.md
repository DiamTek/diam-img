# Architecture Overview

`diam-img` separates untrusted bitstream parsing, deterministic memory management, pixel sanitization, OS sandboxing, and external FFI/CLI/HTTP surfaces into six focused crates.

## Crate Dependency Topology

```text
                +------------------+       +----------------+
                | diam-img (CLI)   |       | diam-img-serve |
                +--------+---------+       +--------+-------+
                         |                          |
         +---------------+---------------+----------+
         |                               |
         v                               v
+--------+---------+           +---------+--------+      +--------------+
| diam-img-codecs  |           | diam-img-sandbox |      | diam-img-ffi |
+--------+---------+           +---------+--------+      +------+-------+
         |                               |                      |
         +---------------+---------------+----------------------+
                         |
                         v
                 +-------+-------+
                 | diam-img-core |
                 +---------------+
```

## 1. Fixed-RAM Arena & Memory Scrubbing (`diam-img-core`)

`Arena<'a>` operates as a scoped LIFO bump allocator over a caller-supplied mutable byte slice (with `OwnedArena` providing a heap-backed 4 MiB default buffer when `std` or `alloc` is used).

- **Hierarchical Scoping (`with_alloc`):** Every scratch allocation returns a mutable slice and a child sub-arena (`&mut Arena<'_>`). When the closure exits — whether returning `Ok` or `Err` — the allocated slice is scrubbed via volatile byte writes (`volatile_zero`) and the bump cursor rewinds.
- **Peak Tracking:** `arena.peak()` records the true byte high-water mark across nested codec and resampling stages.
- **Zero-Allocation Fast Path vs. Bounded `std` Spill:** Images that fit inside the configured fixed arena (default `4 MiB`) decode, sanitize, and re-encode with zero heap allocations. Under `std`, larger images allocate bounded, volatile-scrubbed `ScrubbedVec` buffers strictly capped by `SecurityPolicy` (`max_width = 16,384`, `max_height = 16,384`, `max_pixels = 100,000,000`, `max_progressive_pixels = 16,777,216`, `max_input_bytes = 67,108,864`). Under `#![no_std]`, exceeding the fixed arena returns `DiamError::ArenaExhausted`.

## 2. Streaming Resampling & SIMD Kernel Dispatch (`diam-img-core::simd`)

To minimize live pixel storage during large downscales, `resize_rgba_in_arena` performs **horizontal-first separable resampling**:

1. Input scanlines (`src_w` RGBA8 pixels) are converted into linear premultiplied space using fast sRGB lookup tables (`srgb_u8_to_linear`).
2. Each scanline is immediately resampled horizontally to `dst_w` pixels before entering the vertical filter ring buffer (up to `MAX_RING_ROWS = 32` rows).
3. Vertical accumulation delegates `dst[i] += src[i] * weight` to:
   - `x86_64::accumulate_weighted_row_avx2` (runtime-detected via `is_x86_feature_detected!("avx2")` on `std`, or compile-time `target_feature = "avx2"`)
   - `aarch64::accumulate_weighted_row_neon`
   - `#![forbid(unsafe_code)]` scalar fallback on all other targets or tail lanes
4. Supported kernels are `ResizeFilter::Lanczos3` (high-detail sharpness) and `ResizeFilter::Mitchell` (ringing-free smoothness).

## 3. Metadata Elimination & Codec Pipeline (`diam-img-codecs`)

`diam-img-codecs` enforces `#![no_std]` and `#![forbid(unsafe_code)]` across all bitstream parsers and encoders:

1. **Header Inspection (`inspect_image`):** Parses only container magic signatures and dimensional bounds (`IHDR`, `SOF0`/`SOF2`, `VP8L`/`VP8`/`VP8X`, ISOBMFF `ftyp`/`meta`/`ispe`). Enforces dimension limits, `max_pixels`, `max_progressive_pixels`, and animation rejection before any pixel buffer is allocated.
2. **Digest-Matched Color Profiles (`diam-img-core::icc`):** Instead of running a complex C ICC parser on attacker-controlled color lookup tables, raw ICC bytes are hashed with BLAKE3 and checked against known canonical digests (`sRGB`, `DisplayP3`, `AdobeRgb`). Unrecognized ICC payloads are discarded without parsing; recognized wide-gamut profiles are converted to canonical sRGB during pixel normalization.
3. **Bounded EXIF Orientation (`diam-img-core::orientation`):** When `allow_orientation` is `true` and `profile == SecurityProfile::Standard`, `parse_exif_orientation` reads at most 64 IFD0 tags directly within the segment without following sub-IFD pointers (`MakerNote`, `GPSInfo`, `IFD1`).
4. **Canonical Re-Encoding:** Output streams are constructed from scratch containing strictly minimal headers (`IHDR`+`IDAT`+`IEND` for PNG; JFIF+`DQT`+`SOF0`+`DHT`+`SOS`+`EOI` for JPEG; `RIFF`+`VP8L` for lossless WebP). The pure-Rust codec pipeline supports all `ImageFormat` variants (including `Jxl`, `Heic`, `Exr`, and `Raw`). `diam-img-codecs` separates zero-`alloc` `#![no_std]` (`<= 64×64` fixed-stack JXL Modular path) from `--features alloc` (growable `IsoModBuffer` for single-group JXL Modular frames). Unsupported or multi-group ISO JXL streams return `DiamError::UnsupportedFormat`. Ancillary chunks, comments, thumbnails, and trailing polyglot bytes never survive.

## 4. OS Sandboxing (`diam-img-sandbox`)

`diam-img-sandbox` is designed for standalone CLI (`diam-img`) and worker (`diam-img-serve`) processes rather than in-process FFI callers (`diam-img-ffi`).

| Platform | Mechanism (`Strict` / `Worker`) |
| --- | --- |
| **Linux** | `PR_SET_NO_NEW_PRIVS`, `RLIMIT_AS` virtual memory ceiling, `RLIMIT_CORE = 0`, `seccomp-bpf` BPF filter, and `Landlock` ABI ruleset (`Strict` mode) |
| **Windows** | `CreateJobObjectW` (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, active process limit = 1, basic UI restrictions), `SetProcessMitigationPolicy` Arbitrary Code Guard (`Strict` mode), and `VirtualLock` |
| **macOS** | `setrlimit` `RLIMIT_AS` + `RLIMIT_CORE = 0` and `mlock` memory pinning |
| **WASM / Other** | Bounds-checked pure-Rust software isolation fallback (`PortableFallback`) |

## 5. Microservice & Audit Log (`diam-img-serve`)

`diam-img-serve` exposes a bounded-worker HTTP/1.1 daemon with a hard 25 MiB body limit (`MAX_BODY_BYTES`), per-worker pre-allocated arenas scrubbed after every request, Prometheus telemetry (`/v1/metrics`), readiness telemetry (`/v1/health`), and an append-only tamper-evident `AuditChain` linking every processed request digest via chained SHA-256 hashes.