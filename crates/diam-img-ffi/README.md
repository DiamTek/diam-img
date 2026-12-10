# `diam-img-ffi`

Zero-allocation C-ABI (`cdylib`, `staticlib`) and Java Project Panama FFM bindings for `diam-img`.

## Artifacts

- `include/diam_img.h`: Standard C99/C++ header defining `DiamStatus`, `DiamPolicy`, `DiamContext`, and entrypoints.
- `bindings/java/DiamImg.java`: Java 22+ `java.lang.foreign` FFM wrapper.

## Memory Ownership

- `diam_ctx_create(arena_bytes)` allocates a reusable fixed-size arena per worker thread.
- `diam_sanitize_buffer(...)` executes inside the fixed arena with zero heap allocations for small/medium images (and uses bounded, volatile-scrubbed `ScrubbedVec` buffers capped by `DiamPolicy` for larger images under `std`), writes into the caller's output buffer, and volatile-scrubs the arena before returning.
- `diam_ctx_destroy(ctx)` volatile-scrubs and releases the context.

## In-Process JIT Safety

`diam-img-ffi` does not link `diam-img-sandbox` or enable process-wide OS sandboxes or Windows Arbitrary Code Guard (`ProcessDynamicCodePolicy`), making it safe to load into JIT runtimes such as the JVM. Use `diam-img-sandbox` only for standalone worker processes.

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.