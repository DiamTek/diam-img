# Security Policy & Threat Model

`diam-img` is engineered specifically for ingesting untrusted, potentially malicious image files across security boundaries (user uploads, messaging attachments, email previews, CDN origins, and automated pipelines).

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Threat Boundaries & Guarantees

1. **Memory Safety & Zero C/C++ Surface:**
   - All image container parsers, entropy decoders, DEFLATE engines, and encoders are written in `#![forbid(unsafe_code)]` Rust with explicit bounds checks and checked arithmetic (`clippy::indexing_slicing`, `clippy::unwrap_used`, `clippy::expect_used`, and `clippy::panic` denied in non-test builds).
   - No `libjpeg`, `libpng`, `libwebp`, `zlib`, or `lcms2` C libraries are linked.

2. **Resource Exhaustion & Decompression-Bomb Protection:**
   - Header dimensions, pixel counts, scan progressive bounds, and integer byte sizes are validated before allocating scanline or pixel buffers.
   - Streaming zlib decompression caps total inflated bytes strictly at the expected uncompressed PNG scanline payload size and terminates immediately with `DiamError::InflationRatioExceeded`.
   - Fixed-capacity `Arena` / `OwnedArena` handles compact images with zero heap allocations; when `std` is enabled and larger images exceed the fixed arena, `ScrubbedVec` buffers remain strictly capped by `SecurityPolicy` (`max_width = 16,384`, `max_height = 16,384`, `max_pixels = 100,000,000`, `max_progressive_pixels = 16,777,216`, `max_input_bytes = 64 MiB`). Under `#![no_std]`, exceeding the fixed arena returns `DiamError::ArenaExhausted`.

3. **Metadata, Polyglot, and ICC Profile Elimination:**
   - Clean output files are synthesized solely from decoded pixels and canonical minimal headers.
   - EXIF (`APP1`, `eXIf`, WebP `EXIF`, AVIF `Exif`), XMP, IPTC, text comments (`tEXt`/`iTXt`/`zTXt`/`COM`), unknown chunks, and trailing post-EOF polyglot bytes are stripped unconditionally.
   - Arbitrary ICC profiles are never parsed through dynamic color engines; instead, embedded profiles are hashed with BLAKE3 and checked against an allowlist of known canonical primaries (`sRGB`, `DisplayP3`, `AdobeRgb`).
   - When `allow_orientation` is enabled in `Standard` profile, only the 12-byte IFD0 orientation entry is read with a strict 64-entry cap and no pointer chasing into GPS or MakerNote IFDs.

4. **Residual Secrets & Anti-Steganography (`Paranoid` Mode):**
   - Scratch buffers, working pixel arenas, and temporary `std` resize buffers are scrubbed using volatile writes (`volatile_zero`) on both `Ok` and `Err` drop paths, and optionally pinned with `mlock` / `VirtualLock` via `diam-img-sandbox`.
   - `SecurityProfile::Standard` scrubs RGB channels on fully transparent pixels (`alpha == 0`).
   - `SecurityProfile::Paranoid` additionally disables EXIF orientation, applies `99.8%` sub-pixel micro-resampling on dimensions `>= 16px`, and injects deterministic ±1 LSB linear-space noise via `ChaCha20Rng`.

5. **OS-Level Process Containment (`diam-img-sandbox`):**
   - Intended for standalone CLI (`diam-img`) and daemon worker (`diam-img-serve`) processes rather than in-process FFI host runtimes (`diam-img-ffi`).
   - **Linux:** `PR_SET_NO_NEW_PRIVS`, `RLIMIT_AS` memory ceiling, `RLIMIT_CORE = 0`, seccomp-bpf syscall allowlist, and Landlock filesystem restrictions in strict mode.
   - **Windows:** Job Object (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, active process limit, basic UI restrictions), `SetProcessMitigationPolicy` for Arbitrary Code Guard (`ProcessDynamicCodePolicy`), and `VirtualLock`.
   - **macOS:** `setrlimit` address-space (`RLIMIT_AS`) and core-dump (`RLIMIT_CORE = 0`) bounds plus `mlock`.

## Reporting a Vulnerability

If you discover a security vulnerability, panic on malformed input, metadata leak, or sandbox bypass:

- **Do not** open a public GitHub issue with exploit details.
- Submit a private vulnerability report via GitHub Security Advisories at **https://github.com/DiamTek/diam-img/security** with:
  - Affected crate and version
  - Minimal reproducing input or proof-of-concept (base64 or test harness snippet)
  - Observed panic, leak, or policy bypass behavior and expected `DiamError` variant
- Reports are acknowledged within 48 hours, with coordinated patch and advisory disclosure after verification.