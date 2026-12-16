# diam-img-wasm

Zero-dependency WebAssembly (`wasm32`) bindings for `diam-img`, enabling client-side image sanitization in the browser before upload.

## Usage

```bash
pnpm add @diamtek/diam-img
# or: npm install @diamtek/diam-img
```

```rust
use diam_img_wasm::sanitize_bytes;

let clean_png = sanitize_bytes(&untrusted_bytes, 2, 85, false)?;
```

## License

Licensed under `AGPL-3.0-only` (see [`LICENSE`](LICENSE)).