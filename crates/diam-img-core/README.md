# `diam-img-core`

Pure-Rust `#![no_std]` core primitives for the `diam-img` image sanitizing transcoder.

## Capabilities

- **Fixed-RAM Bump Arena & Bounded `std` Scrubbing:** `Arena` / `OwnedArena` provide a fixed-memory fast path (default `4 MiB`) with zero heap allocations for compact images, automatic volatile zeroization on drop or error, and `#![no_std]` deterministic `DiamError::ArenaExhausted` bounds. When `std` is enabled, larger images may use volatile-scrubbed `ScrubbedVec` buffers strictly capped by `SecurityPolicy` (`16,384 x 16,384`, `100,000,000` pixels).
- **Anti-Forensic Scrubbing (`volatile_zero`):** Uses `core::ptr::write_volatile` and a `SeqCst` compiler fence so sensitive pixel buffers cannot linger in RAM.
- **Dimension & Ratio Guards (`SecurityPolicy`):** Checked arithmetic and header limits rejecting decompression bombs before pixel allocation.
- **Cryptographic Hashing (`Sha256`, `Blake3`):** Zero-dependency `#![no_std]` implementations for audit digests and canonical ICC verification.
- **Separable SIMD Resampling (`simd`):** Horizontal-first Lanczos-3 and Mitchell-Netravali resampling with runtime AVX2 (`x86_64`), NEON (`aarch64`), and scalar fallback.
- **Anti-Steganography (`stego`):** Transparent RGB scrubbing, ChaCha20 linear-space micro-perturbation, and sub-pixel micro-resampling.
- **Formats & Pixel Operations (`policy`, `ops`):** `ImageFormat` covering 13 formats (`WebP`, `Avif`, `Png`, `Jpeg`, `Bmp`, `Gif`, `Ico`, `Qoi`, `Tga`, `Jxl`, `Heic`, `Exr`, `Raw`) and `#![no_std]` pixel transforms (`flip_*`, `rotate_*`, `invert_rgba`, `grayscale_rgba`, `premultiply_alpha_rgba`, `unpremultiply_alpha_rgba`, `crop_rgba`, `alpha_composite_rgba`, `box_blur_rgba`).

## Usage

```toml
[dependencies]
diam-img-core = "0.1.0"
```

For `#![no_std]` targets without the standard library:

```toml
[dependencies]
diam-img-core = { version = "0.1.0", default-features = false }
```

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.