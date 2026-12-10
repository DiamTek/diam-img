# `diam-img-codecs`

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]` streaming image codecs and sanitization pipeline.

## Supported Formats

- **PNG:** 1/2/4/8/16-bit Grayscale, GrayAlpha, RGB, RGBA, Indexed (`PLTE` + `tRNS`), Adam7 interlaced, APNG first-frame/reject, and canonical metadata-free encoder.
- **JPEG:** Baseline (`SOF0`) and Progressive (`SOF2`) decoder (`4:4:4`, `4:2:2`, `4:2:0`, restart markers), and canonical Baseline JFIF encoder.
- **WebP:** Lossless `VP8L` decoder (transforms, color cache, `VP8X`/`ANIM`/`ANMF` handling) and canonical `VP8L` encoder; lossy `VP8` containers are validated during `inspect_image` while pixel decoding returns `DiamError::UnsupportedFormat`.
- **AVIF:** ISOBMFF container, `ispe` dimension, animation, and `Exif`/trailing-data inspection via `inspect_image`; pixel decoding and encoding return `DiamError::UnsupportedFormat`.

## Memory Behavior

Images fitting within the caller-supplied `Arena` (default `4 MiB`) execute with zero heap allocations. With the `std` feature enabled, larger images use bounded `ScrubbedVec` buffers capped by `SecurityPolicy` (`max_pixels`, `max_width`, `max_height`); with `--no-default-features` (`#![no_std]`), exceeding the arena returns `DiamError::ArenaExhausted`.

## Security Guarantees

- `#![forbid(unsafe_code)]` across every parser, decoder, and encoder.
- Strict header dimension and inflation-ratio caps before pixel allocation.
- Discards all `EXIF`, `XMP`, `IPTC`, text chunks, non-canonical ICC profiles, and trailing polyglot bytes.

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.