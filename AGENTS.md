# Agent & Contributor Engineering Guide

This repository contains `diam-img`, a security-hardened, pure-Rust image sanitizing transcoder. Every contributor and automated coding agent working in this workspace must follow the invariants below without exception.

## 1. Repository Layout & Crate Boundaries

```text
crates/
  diam-img-core/     # #![no_std] arena, volatile zeroize, policy, ICC allowlist, SIMD resampler, crypto/hash, anti-stego
  diam-img-codecs/   # #![no_std], #![forbid(unsafe_code)] PNG, JPEG, WebP (VP8L), AVIF inspection, DEFLATE, streaming pipeline
  diam-img-sandbox/  # OS isolation hooks (Linux seccomp/Landlock, Windows Job/ACG, macOS setrlimit, mlock/VirtualLock)
  diam-img-ffi/      # C-ABI library (`rlib`/`cdylib`/`staticlib`) + C header (`include/diam_img.h`) + Java Panama (`DiamImg.java`)
  diam-img-cli/      # Package `diam-img`, hardened CLI binary (`#![forbid(unsafe_code)]`)
  diam-img-serve/    # Bounded HTTP/1.1 sanitization daemon + SHA-256 hash-chained audit log (`#![forbid(unsafe_code)]`)
```

Cross-crate architectural invariants:
- **Zero C/C++ Dependencies:** Never link `libjpeg`, `libpng`, `libwebp`, `zlib`, `libheif`, `lcms2`, or any C/C++ FFI codec library.
- **Zero External Supply Chain Bloat:** Keep workspace dependencies pure Rust (`core` / `std` only unless explicitly approved).
- **`#![no_std]` Core & Fixed-RAM Arena:** `diam-img-core` and `diam-img-codecs` must compile cleanly under `--no-default-features`. Use `Arena` / `OwnedArena` scoped bump slices (`with_alloc`, `alloc_slice`) and streaming scanline/tile loops instead of unbounded heap allocations in pixel hot paths.

## 2. Toolchain & Licensing

- **Toolchain Pin:** The workspace requires the latest Rust nightly (currently `1.103`; `rust-version = "1.103"`, `edition = "2024"` in root `Cargo.toml`, pinned via [`rust-toolchain.toml`](rust-toolchain.toml) on the `nightly` channel with `rustfmt` and `clippy`).
- **License:** All crates and documentation in this repository are licensed under `AGPL-3.0-only` (see [`LICENSE`](LICENSE) at the repository root and in every crate directory). Commercial licenses are available from DiamTek for proprietary deployments. Never reintroduce `MIT` or `Apache-2.0` license files or SPDX identifiers. Every source file (`.rs`, `.h`, `.java`, `.py`, `.yml`, `Dockerfile`) must start with the `Copyright (C) 2026 DiamTek / Alexéy Shishkin` and GNU AGPL v3 license notice header (`//` for C-style files, `#` for `#`-commented files).

## 3. Security, `unsafe`, and Panic Discipline

- **No `unsafe` in Parsers, Codecs, CLI, or Server:** `#![forbid(unsafe_code)]` must remain intact on `diam-img-codecs`, `diam-img-cli` (`diam-img`), and `diam-img-serve`.
- **Isolated `unsafe` Only:** `unsafe` is permitted solely inside SIMD intrinsics (`diam-img-core::simd::x86_64`, `diam-img-core::simd::aarch64`), volatile scrubbing (`diam-img-core::zeroize`), OS sandbox syscalls (`diam-img-sandbox`), and the C-ABI boundary (`diam-img-ffi`). Every `unsafe` block must carry an explicit `// SAFETY:` comment proving the upheld invariant.
- **Zero Panics on Untrusted Inputs:** Root `Cargo.toml` configures `[workspace.lints]` inherited by all member crates (`[lints] workspace = true`), denying `clippy::pedantic`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::indexing_slicing`, `clippy::panic`, and `unused_must_use`, and warning on `missing_docs`. `unsafe_code = "deny"` is enforced workspace-wide with `#![forbid(unsafe_code)]` on `diam-img-codecs`, `diam-img-cli` (`diam-img`), `diam-img-serve`, and all safe modules of `diam-img-core`. Use `.get()`, `.get_mut()`, checked arithmetic (`checked_*` / `saturating_*`), and typed `DiamError` returns.
- **Volatile Scrubbing:** All scratch and working pixel buffers must be scrubbed via `volatile_zero` (or dropped `Arena` / `ScrubbedVec` scopes) on both `Ok` and `Err` paths.
- **Bomb Defense & Zero Metadata Preservation:** Enforce header dimension, pixel-count, progressive scan, and zlib inflation-ratio caps prior to pixel allocation. Reconstruct canonical output bitstreams strictly from decoded pixels — never forward EXIF, XMP, IPTC, text chunks, unverified ICC profiles, or trailing polyglot bytes.

## 4. Formatting & EOF Rule (Mandatory)

- **Zero Trailing Newlines or Blank Lines at EOF:** Every tracked file in this repository (`git ls-files`, including `.rs`, `.md`, `.toml`, `.yml`, `.c`, `.h`, `.java`, `.inc`, `.gitignore`, `Cargo.lock`, and `LICENSE`) must end directly on the final non-empty character with **no trailing newline (`\n` or `\r\n`) or blank lines at EOF**, and **zero trailing whitespace** on any line.
- Run `cargo fmt --all` when reformatting Rust code, then strip the final trailing `\n` byte added by `rustfmt` from every `.rs` file before verification and staging.

## 5. Git, Copy, and Release Discipline (Mandatory)

- **NEVER run `git commit`, `git tag`, `git push`, live `cargo publish`, or `cargo release --execute`.** All commits and release tags require manual SSH-key signing by the maintainer (`release.toml` enforces `sign-commit = true` and `sign-tag = true`).
- When finishing a task, verify every check passes and stage changes only (`git add -A`), leaving the working tree clean and ready for manual signing.
- Keep comments, docstrings, READMEs, CLI text, and error strings strictly release-ready and timeless: never write `MVP`, `Phase 1`, `WIP`, `TODO`, `FIXME`, internal milestone labels, or placeholder comments.

## 6. Verification Checklist

Every change must pass all of the following commands cleanly before staging with `git add -A`:

```powershell
rustc --version
python -c "import pathlib, subprocess, sys; bin_ext = {'.png', '.jpg', '.jpeg', '.webp', '.avif', '.gif', '.ico', '.pdf', '.wasm', '.dll', '.so', '.dylib', '.exe', '.bin', '.jxl', '.rgba', '.exr'}; files = [f for f in subprocess.check_output(['git', 'ls-files'], text=True, encoding='utf-8').splitlines() if pathlib.Path(f).exists() and pathlib.Path(f).suffix.lower() not in bin_ext]; bad = [f for f in files if (not (d := pathlib.Path(f).read_text(encoding='utf-8')) or d.endswith(('\n', '\r')) or any(l.endswith((' ', '\t')) for l in d.splitlines()) or (f.endswith('.rs') and d.replace('\r\n', '\n') != subprocess.check_output(['rustfmt', '--edition', '2024'], input=d, text=True, encoding='utf-8').replace('\r\n', '\n').rstrip('\r\n')))]; sys.exit(print('\n'.join(bad)) or 1) if bad else print(f'OK: {len(files)} files')"
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --release
cargo check -p diam-img-core --no-default-features
cargo check -p diam-img-codecs --no-default-features
$env:RUSTDOCFLAGS = "-D warnings"; cargo doc --workspace --no-deps
```