# `diam-img`

Pure-Rust, zero-C-dependency, sandboxed image sanitizing transcoder CLI.

## Installation

```sh
cargo install diam-img
```

## Quick Start

```sh
# Sanitize an untrusted JPEG to canonical WebP (strips all metadata and polyglots)
diam-img sanitize --in untrusted.jpg --out clean.webp --max-dim 2048

# Paranoid mode with anti-steganography perturbation and JSON audit output
diam-img clean untrusted.png clean.webp --profile paranoid --json

# Inspect headers and untrusted payload sizes without decoding pixels
diam-img inspect untrusted.png --json

# Recursively sanitize a directory in parallel
diam-img batch --in ./uploads --out ./clean
```

`batch` recursively scans files matching: `png`, `jpg`, `jpeg`, `webp`, `avif`, `bmp`, `gif`, `ico`, `qoi`, `tga`, `jxl`, `heic`, `heif`, `exr`, `dng`, `raw`.

## License

Licensed under `AGPL-3.0-only`. See [LICENSE](LICENSE) for full terms.