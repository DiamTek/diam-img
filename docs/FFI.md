# C ABI and FFI Integration Guide

`diam-img-ffi` provides a caller-owned memory C ABI (`rlib`, `cdylib`, and `staticlib`) with zero heap pointer handoffs across language boundaries.

Header path: [`crates/diam-img-ffi/include/diam_img.h`](../crates/diam-img-ffi/include/diam_img.h)
Java 22+ Panama wrapper: [`crates/diam-img-ffi/bindings/java/DiamImg.java`](../crates/diam-img-ffi/bindings/java/DiamImg.java)

## Ownership Contract

1. The caller allocates input and output byte buffers in host-managed memory (`in_ptr[0..in_len]`, `out_ptr[0..out_cap]`).
2. `diam_ctx_create(arena_bytes)` initializes a reusable `DiamContext` containing a fixed `OwnedArena`. Pass `0` to select the default 4 MiB arena.
3. `diam_sanitize_buffer(...)` borrows input and output slices synchronously, returns a `DiamStatus` code, writes the emitted byte count into `*out_written`, and volatile-scrubs the internal arena before returning.
4. No library-allocated output buffer ever escapes the call, eliminating cross-allocator `free` mismatches and double-free risks.
5. `diam_ctx_destroy(ctx)` scrubs and frees the context.

## `DiamPolicy` Fields & Output Format Codes

- `max_width`, `max_height`: Maximum accepted input pixel dimensions (`16384` default).
- `max_pixels`: Maximum total pixels (`100000000` default).
- `target_max_width`, `target_max_height`: Aspect-preserving downscale ceiling (`0` disables resize).
- `output_format`:
  - `0` — WebP (canonical lossless `VP8L`)
  - `1` — AVIF (reserved; returns `DIAM_ERR_UNSUPPORTED_FORMAT`)
  - `2` — PNG
  - `3` — JPEG
- `quality`: Compression quality `1..=100` (`85` default; applies to JPEG).
- `profile`: `0` (`DIAM_PROFILE_STANDARD`) or `1` (`DIAM_PROFILE_PARANOID`).
- `allow_orientation`: `0` (ignore EXIF orientation) or `1` (apply bounded 12-byte EXIF orientation in Standard profile).

## Process & JIT Runtime Safety

`diam-img-ffi` does **not** link `diam-img-sandbox` and never installs process-wide OS sandboxes, syscall filters, or Windows Arbitrary Code Guard (`ProcessDynamicCodePolicy`). Loading `diam_img_ffi` inside dynamic JIT runtimes such as the JVM will not disrupt JIT code emission; use `diam-img-sandbox` only inside dedicated standalone CLI or worker processes (`diam-img`, `diam-img-serve`).

## C Example

```c
#include <stdint.h>
#include <stdio.h>
#include "diam_img.h"

int sanitize_in_place(const uint8_t *raw, size_t raw_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    DiamContext *ctx = diam_ctx_create(4 * 1024 * 1024);
    if (!ctx) {
        return -1;
    }

    DiamPolicy policy = diam_policy_default();
    policy.output_format = 0; /* WebP */
    policy.target_max_width = 2048;
    policy.target_max_height = 2048;
    policy.quality = 85;
    policy.profile = DIAM_PROFILE_STANDARD;

    DiamStatus st = diam_sanitize_buffer(ctx, &policy, raw, raw_len, dst, dst_cap, out_len);
    diam_ctx_destroy(ctx);
    return (st == DIAM_OK) ? 0 : (int)st;
}
```

## Java 22+ Project Panama (`DiamImg.java`)

Load the compiled shared library (`diam_img_ffi.dll` on Windows, `libdiam_img_ffi.so` on Linux, `libdiam_img_ffi.dylib` on macOS) and call `DiamImg.sanitize`:

```java
try (DiamImg diam = new DiamImg(Path.of("target/release/diam_img_ffi.dll"), 4L * 1024 * 1024)) {
    byte[] cleanWebp = diam.sanitize(untrustedUploadBytes, 0, 85, 0);
}
```