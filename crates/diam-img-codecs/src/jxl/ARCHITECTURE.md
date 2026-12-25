# `diam-img-codecs::jxl` Architecture

Pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, zero-dependency JPEG XL (ISO/IEC 18181-1 / 18181-2 / 18181-3) decoder, encoder, streaming parser, animation encoder, gain-map container handler, and lossless JPEG (`jbrd`) transcoder.

## Module Map

| Module | Responsibility |
| --- | --- |
| `mod.rs` | Public API surface (`is_jxl`, `parse_jxl_info`, `decode_jxl`, `decode_jxl_with_runner`, `decode_jxl_rgba16`, `decode_jxl_rgba16_into`, `decode_jxl_f32`, `decode_jxl_f32_into`, `encode_jxl`, `encode_jxl_with_runner`, `encode_jxl_with_options`, `encode_jxl_vardct`, `encode_jxl_vardct_with_options`, `encode_jxl_with_gain_map`, `JxlEncodeOptions`, `JxlStreamingDecoder`, `JxlStreamDecoder`, `JxlAnimationEncoder`, `JxlParallelRunner`, `RingStripBuffer`), orientation auto-rotation, rounded alpha unpremultiplication, 4-slot reference frame blending, and metadata stripping. |
| `bitstream.rs` | LSB bit reader/writer, `ImageMetadata`, `FrameHeader`, `ExtraChannelInfo`, `ZeroPadToByte()` TOC alignment, Lehmer-code `permuted_toc` reconstruction, signed `have_crop` bounds, and bit-shift guards. |
| `container.rs` | ISOBMFF `.jxl` container framing (`JXL `, `ftyp`, `jxlc`, `jxlp`, `jbrd`, `jhgm`, `brob`, `Exif`, `xml `, `jumb`), 64-bit `largesize` / size-0 handling, out-of-order `jxlp` sequence reassembly with gap/duplicate rejection, and bounded `brob` Brotli decompression. |
| `entropy.rs` | Prefix-code Huffman and 4-way interleaved rANS decoding, `HybridUint` decoding, dynamic `ReadHistogram`, MTF context map decoding, KL histogram divergence clustering (`merge_rans_histograms_kl`), and bounded LZ77 token decoding. |
| `modular.rs` | Modular global/group decoder & encoder, iterative MA context tree evaluation, `Squeeze` odd-dimension transforms, `Palette` + negative `DeltaPalette` (`nb_deltas`) decoding, `RCT`, lowest-SAD leaf predictor selection (`learn_ma_leaf_predictor`), and multi-node gradient-split MA decision-tree learning (`learn_ma_decision_tree`). |
| `vardct.rs` | VarDCT multi-group decoder (up to `256×256` DCTs), `RingStripBuffer` cache-resident sliding row-strip pipeline (`IDCT -> CfL -> Inverse Gaborish -> 3-step EPF -> XYB-to-sRGB / YCbCr-to-RGB`), Patches, Splines, Synthetic Noise synthesis, `ColorTransform::YCbCr` + `4:2:0`/`4:2:2` `jpeg_upsampling`, odd-dimension padding/cropping, and `quant_field` zero/negative guards. |
| `vardct_enc.rs` | VarDCT encoder with `JxlEncodeOptions` (`effort` 1..=9, `distance`, `progressive`), adaptive `AcStrategy` block-size selection (`16×16` / `32×32` on smooth regions, `8×8` on edges via `select_adaptive_ac_strategy`), psychovisual XYB contrast-masking `quant_field` refinement (`effort >= 5`), Lagrangian RDO (`J = D + λR`), least-squares `CfL` slope optimization, and multi-pass progressive `PassGroup` emission (`num_passes = 2`). |
| `simd.rs` | Auto-vectorization-friendly 8-lane kernels (`idct8x8_simd`, `epf_step_row`, `idct8_row8`, `idct16_row8`, `idct32_row8`, `srgb_rgba8_to_xyb_row`, `xyb_to_srgb_rgba8_row`, `xyb_to_srgb_rgba8_x8`, `srgb_rgba8_to_xyb_x8`) with full-precision IEEE-754 constants and zero `unsafe`. |
| `upsample.rs` | Modular/VarDCT upsampling helpers and boundary clamping. |
| `icc.rs` | `#![no_std]` `log2_f32` / `exp2_f32` / `pow_f32` math, `ColorEncoding` EOTFs (`sRGB`, `PQ`, `HLG` + OOTF, custom gamma), gamut conversion (`Rec.2020`, `Display P3`, `DCI` -> `sRGB`), 4-channel CMYK `A2B0` ICCv4 CLUT evaluation, bounded Brotli compress/decompress, and `jhgm` gain-map metadata helpers. |
| `jbrd.rs` | ISO/IEC 18181-2 Annex B `jbrd` lossless JPEG transcoder (`encode_jpeg_to_jxl` / `reconstruct_jxl_jpeg`), emitting standard ISOBMFF containers (`ftyp` + `jbrd` + `jxlc`) with `DRI`/`RSTm` restart intervals, progressive `SOF2` scan preservation, `4:4:4`/`4:2:2`/`4:2:0` `jpeg_upsampling`, and byte-exact trailing `padding_bits` reconstruction. |

## End-to-End Dataflow

### Decode
1. **Framing (`container.rs`):** Detect bare codestream (`0xFF 0x0A`) or ISOBMFF container. Reassemble `jxlp` boxes in sequence order (rejecting duplicates, gaps, or `SecurityPolicy::max_input_bytes` overflows). Optionally extract `Exif` / `xml ` / `jumb` / `jhgm` boxes only via explicit `extract_jxl_metadata_boxes`.
2. **Headers & TOC (`bitstream.rs`):** Parse `ImageMetadata`, `FrameHeader`, `ZeroPadToByte()`, and `TOC` (with Lehmer `permuted_toc` reconstruction). Validate `width * height * bpp` against `SecurityPolicy` before allocating.
3. **Incremental Streaming (`JxlStreamDecoder`):** State machine (`AwaitingHeader -> AwaitingToc -> DecodingSections -> Complete`) tracks `consumed_sections` and decodes newly completed TOC entries into a persistent RGBA canvas, yielding `PreviewReady` on progressive updates.
4. **Entropy & Frame Decode (`entropy.rs`, `modular.rs`, `vardct.rs`):**
   - **Modular:** Forwarded `runner` into `decode_iso_jxl_modular_frame` for fused per-group entropy decode, inverse `RCT`, and `RGBA8` packing without intermediate full-frame `i32` plane allocations. Uses right-sized `1 << max_len.min(11)` Brotli prefix LUTs (`entropy.rs`), immutable `global_ma` tree sharing across parallel group workers, single-pass stack `[u32; 256]` packed `RGBA8` LUT emission (`as_chunks_mut::<16>()`), channel-invariant and 2-leaf gradient-split branch-free row fast paths (`eval_channel_invariant` / `eval_gradient_split`), plus inverse `Squeeze`, `RCT`, and `Palette`/`DeltaPalette` transforms.
   - **VarDCT:** Forwarded `runner` into `decode_iso_jxl_vardct_multigroup` for parallel per-group entropy decode, dequantization, `CfL`, and `idct8x8_simd`. Streams `LfGlobal`, `LfGroup`, `HfGlobal`, and `PassGroup` sections through `RingStripBuffer` (`24`–`32` row sliding window) for fused `Inverse Gaborish -> 3-step EPF (epf_step_row) -> XYB-to-sRGB / YCbCr-to-RGB`.
5. **Post-Processing (`mod.rs`, `icc.rs`):** Apply 4-slot reference frame `BlendingInfo`, optional ICCv4 / CMYK `A2B0` conversion, rounded `alpha_associated` unpremultiplication, and lossless `orientation = 1..=8` auto-rotation.

### Encode
- **Modular (`encode_jxl_with_options`, `encode_jxl_with_options_and_runner`, `encode_jxl_with_group_size_shift_and_runner`):** Partitions frames larger than `256×256` into `256×256` edge-clamped `PassGroup` tiles dispatched across `JxlParallelRunner::run_map` while keeping `<= 256×256` frames on the zero-alloc single-section fast path. Applies YCoCg-R Reversible Color Transform (`RCT`, `rct_type = 6`) for `effort >= 2`, 4-leaf gradient-adaptive MA context trees (`ch_idx` + `W - NW > 8` split with `learn_ma_leaf_predictor` and KL-divergence rANS histogram clustering `kl_divergence_16` / `merge_rans_histograms_kl`) for `effort >= 5`, and compact index-mapped `Palette` coding (`tr_id = 1`, `<= 256` unique colors) with channel-invariant and 2-leaf gradient-split branch-free row fast paths (`eval_channel_invariant` / `eval_gradient_split`).
- **VarDCT (`encode_jxl_vardct_with_options`):** Uses 8-lane row-batch auto-vectorized color conversion (`srgb_rgba8_to_xyb_row` / `xyb_to_srgb_rgba8_row` under `#![forbid(unsafe_code)]`), runs 2-pass XYB contrast-masking refinement (`effort >= 7`), Lagrangian `AcStrategy` selection (`effort >= 6`), least-squares `CfL` slopes (`effort >= 5`), and 2-pass progressive `PassGroup` streams when `progressive` is enabled.
- **Animation (`JxlAnimationEncoder`):** Records all frames and encodes dirty-rectangle `have_crop` + `BlendingInfo` delta frames with `have_animation = true`.
- **Gain Map (`encode_jxl_with_gain_map`):** Packages SDR base codestream + gain-map codestream + ISO/IEC 21496-1 metadata in a `jhgm` container box.
- **Lossless JPEG (`encode_jpeg_to_jxl` / `reconstruct_jxl_jpeg`):** Uses `extract_baseline_jpeg_dct_with_runner` (`u64` MSB bit-buffer JPEG Huffman decoder with 8-bit fast LUT, precomputed `min_code`, and parallel restart-interval `DRI > 0` scan decoding) and compact Annex B `serialize_jbrd_box` (preserving non-scan markers, `DHT`/`DQT` tables, and exact scan/restart `padding_bits` without duplicating entropy scan bytes) paired with `encode_jxl_vardct_from_ycbcr_dct_blocks` / `decode_ycbcr_dct_blocks_from_jxlc` / `decode_ycbcr_dct_blocks_to_rgba` (`YDCT` codestream with `do_ycbcr = 1`, `jpeg_upsampling`, DPCM DC, and image-adapted canonical prefix coding over zig-zag AC `(run, cat)` symbols). Reconstruction (`reconstruct_jpeg_from_jbrd_and_coeffs_with_runner`) computes each strip's starting DC predictor in O(1) directly from the preceding MCU block (no sequential DC pre-pass), encodes strips in parallel into `RawJpegBitWriter`, and splices them sequentially with 8-byte SWAR `0xFF`-free detection for bit-exact `reconstruct_jxl_jpeg` output.

## Adversarial & CDR Security Model
- **Zero `unsafe` & Zero External Crates:** Enforced via `#![forbid(unsafe_code)]` and empty `[dependencies]` / `[dev-dependencies]`.
- **Zero Panics:** Workspace lints deny `unwrap_used`, `expect_used`, `panic`, `indexing_slicing`, `unused_must_use`, and `pedantic`.
- **Bounded Resources:** Checked pixel/byte arithmetic against `SecurityPolicy`, `brob` decompression capped at `min(max_metadata_bytes, 4 MiB)`, ANS histogram sum verification (`== 1 << log_alpha_size`), alphabet bound (`<= 4096`), LZ77 distance/amplification caps, `quant_field` / `global_scale` / `quant_dc` zero guards, and `bit_depth` / `group_size_shift` shift guards.
- **Zero Metadata Leakage:** Canonical reconstruction discards EXIF, XMP, IPTC, unverified ICC profiles, and trailing polyglot bytes during sanitization.

## Benchmarks & Conformance (`v0.2.0`)

Measured with `cargo bench -p diam-img-codecs --bench jxl_bench`:

### Compression & Quality (`bpp` / `PSNR`)

| Resolution | Modular | Palette | VarDCT |
| --- | --- | --- | --- |
| `1024×1024` (1 MP) | `1,574,572 B` (`12.013 bpp`, `PSNR = inf`) | `139,537 B` (`1.065 bpp`, `PSNR = inf`) | `413,986 B` (`3.158 bpp`, `PSNR = 50.27 dB`) |
| `2048×2048` (4 MP) | `6,329,238 B` (`12.072 bpp`, `PSNR = inf`) | `558,097 B` (`1.064 bpp`, `PSNR = inf`) | `1,008,757 B` (`1.924 bpp`, `PSNR = 53.50 dB`) |

### Throughput (median `ms` / `MP/s`)

| Benchmark | `1024×1024` (1 MP) | `2048×2048` (4 MP) |
| --- | --- | --- |
| `encode_modular_seq` | `881.48 ms` (`1.19 MP/s`) | `3524.98 ms` (`1.19 MP/s`) |
| `encode_modular_par` | `265.18 ms` (`3.95 MP/s`) | `951.94 ms` (`4.41 MP/s`) |
| `decode_modular_seq` | `59.34 ms` (`17.67 MP/s`) | `231.63 ms` (`18.11 MP/s`) |
| `decode_modular_par` | `21.21 ms` (`49.43 MP/s`) | `76.22 ms` (`55.03 MP/s`, `72.06 ms` min) |
| `decode_palette_par` | `6.22 ms` (`168.71 MP/s`) | `20.52 ms` (`204.35 MP/s`) |
| `decode_vardct_par` | `25.38 ms` (`41.32 MP/s`, `24.20 ms` min) | `108.90 ms` (`38.52 MP/s`, `107.65 ms` min) |
| `transcode_jpeg_to_jxl` | `5.57 ms` (`188.22 MP/s`) | `20.09 ms` (`208.82 MP/s`) |
| `reconstruct_jxl_to_jpeg` | `3.67 ms` (`285.72 MP/s`) | `12.71 ms` (`330.01 MP/s`) |

### Test & Conformance Stats

- `169` unit tests passing in `diam-img-codecs` (`0` failed, `2` ignored; `111` passing under `--no-default-features`)
- `40` `libjxl` conformance vectors (`tests/jxl_conformance.rs`)
- `21`-file interop gallery (`tests/jxl_interop.rs`)
- `49` fuzz corpus seeds (`seed_fuzz_jxl`)
- `0` external dependencies, `0` `unsafe` blocks (`#![forbid(unsafe_code)]`), `0` warnings across `--no-default-features`, `--all-features`, `clippy -D warnings`, and `RUSTDOCFLAGS="-D warnings" cargo doc`, and `0` `allow(dead_code)` suppressions in `src/jxl/`

## Verification
Run the full verification suite:
```powershell
cargo check -p diam-img-codecs --no-default-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test -p diam-img-codecs --release
cargo bench -p diam-img-codecs --bench jxl_bench
```