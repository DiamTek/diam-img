// diam-img
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

//! Self-contained, zero-dependency throughput benchmark suite for 1 MP (`1024×1024`) and
//! 4 MP (`2048×2048`) JXL decode and encode workloads comparing single-threaded
//! (`SequentialJxlRunner`) vs. parallel-runner execution.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::pedantic,
    clippy::unwrap_used,
    missing_docs
)]

use std::hint::black_box;
use std::time::{Duration, Instant};

use diam_img_codecs::jpeg::encode_jpeg_rgba;
use diam_img_codecs::jxl::{
    JxlEncodeOptions, JxlParallelRunner, SequentialJxlRunner, decode_jxl_with_runner,
    encode_jpeg_to_jxl, encode_jxl_with_options, encode_jxl_with_runner,
    reconstruct_jxl_to_jpeg_with_runner, transcode_jpeg_to_jxl_with_runner,
};
use diam_img_core::SecurityPolicy;

struct StdThreadJxlRunner {
    workers: usize,
}

impl StdThreadJxlRunner {
    fn new() -> Self {
        Self {
            workers: std::thread::available_parallelism().map_or(1, usize::from),
        }
    }
}

impl JxlParallelRunner for StdThreadJxlRunner {
    fn max_threads(&self) -> usize {
        self.workers
    }

    fn run_range(&self, count: usize, f: &mut dyn FnMut(usize)) {
        for i in 0..count {
            f(i);
        }
    }

    fn run_map<T: Send>(&self, num_tasks: usize, task: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
        if num_tasks <= 1 {
            let mut out = Vec::with_capacity(num_tasks);
            for idx in 0..num_tasks {
                out.push(task(idx));
            }
            return out;
        }
        let workers = self.workers.min(num_tasks);
        if workers <= 1 {
            return (0..num_tasks).map(task).collect();
        }
        let chunk_size = num_tasks.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers.saturating_sub(1));
            let mut start = 0usize;
            while start.saturating_add(chunk_size) < num_tasks {
                let end = start.saturating_add(chunk_size);
                handles.push(scope.spawn(move || (start..end).map(task).collect::<Vec<T>>()));
                start = end;
            }
            let tail: Vec<T> = (start..num_tasks).map(task).collect();
            let mut out = Vec::with_capacity(num_tasks);
            for handle in handles {
                if let Ok(part) = handle.join() {
                    out.extend(part);
                }
            }
            out.extend(tail);
            out
        })
    }

    fn run_chunks_mut(
        &self,
        dst: &mut [u8],
        chunk_len: usize,
        task: &(dyn Fn(usize, &mut [u8]) -> Result<(), diam_img_core::DiamError> + Sync),
    ) -> Result<(), diam_img_core::DiamError> {
        if chunk_len == 0 {
            return Ok(());
        }
        let mut chunks: Vec<(usize, &mut [u8])> = dst.chunks_mut(chunk_len).enumerate().collect();
        let tail = chunks.pop();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunks.len());
            for (idx, chunk) in chunks {
                handles.push(scope.spawn(move || task(idx, chunk)));
            }
            let mut err = tail.and_then(|(idx, chunk)| task(idx, chunk).err());
            for handle in handles {
                if let Ok(Err(e)) = handle.join()
                    && err.is_none()
                {
                    err = Some(e);
                }
            }
            err.map_or(Ok(()), Err)
        })
    }
}

fn make_photo_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255) / w.max(1)) as u8;
            let g = ((y * 255) / h.max(1)) as u8;
            let b = (((x ^ y) * 255) / w.max(1)) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

fn make_palette_rgba(w: u32, h: u32) -> Vec<u8> {
    const PAL: [[u8; 4]; 8] = [
        [24, 24, 37, 255],
        [243, 139, 168, 255],
        [166, 227, 161, 255],
        [137, 180, 250, 255],
        [249, 226, 175, 255],
        [203, 166, 247, 255],
        [148, 226, 213, 255],
        [205, 214, 244, 255],
    ];
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let idx = (((x / 16) + (y / 16)) as usize) % PAL.len();
            out.extend_from_slice(&PAL[idx]);
        }
    }
    out
}

fn psnr_db(src: &[u8], dst: &[u8]) -> f64 {
    let n = src.len().min(dst.len()).max(1);
    let mut mse_sum = 0.0_f64;
    for (&a, &b) in src.iter().zip(dst.iter()) {
        let d = f64::from(a.abs_diff(b));
        mse_sum += d * d;
    }
    let mse = mse_sum / (n as f64);
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    }
}

fn print_summary(label: &str, w: u32, h: u32, bytes: usize, src: &[u8], dec: &[u8]) {
    let bpp = (bytes as f64 * 8.0) / (f64::from(w) * f64::from(h));
    let psnr = psnr_db(src, dec);
    let psnr_s = if psnr.is_infinite() {
        "inf".to_string()
    } else {
        format!("{psnr:.2} dB")
    };
    println!("[jxl_bench] {label} ({w}x{h}): {bytes} bytes, {bpp:.3} bpp, PSNR={psnr_s}");
}

fn bench<F>(name: &str, pixels: u64, warmup: usize, iters: usize, mut f: F)
where
    F: FnMut(),
{
    let warm_start = Instant::now();
    for _ in 0..warmup {
        f();
    }
    while warm_start.elapsed() < Duration::from_millis(500) {
        f();
    }
    let mut samples: Vec<Duration> = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed());
    }
    samples.sort();
    let min = samples[0].as_secs_f64();
    let med = samples[samples.len() / 2].as_secs_f64();
    let mean = samples.iter().map(Duration::as_secs_f64).sum::<f64>() / (samples.len() as f64);
    let mp = (pixels as f64) / 1_000_000.0;
    println!(
        "  {name:<30} min={:.2} ms  med={:.2} ms ({:.2} MP/s)  mean={:.2} ms ({:.2} MP/s)",
        min * 1000.0,
        med * 1000.0,
        if med > 0.0 { mp / med } else { 0.0 },
        mean * 1000.0,
        if mean > 0.0 { mp / mean } else { 0.0 },
    );
}

fn should_run(name: &str, filters: &[String]) -> bool {
    filters.is_empty() || filters.iter().any(|f| name.contains(f.as_str()))
}

fn main() {
    let filters: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let policy = SecurityPolicy::default();
    let seq = SequentialJxlRunner;
    let par = StdThreadJxlRunner::new();
    let warmup = 1usize;
    let iters = 5usize;

    for &(label, w, h) in &[("1mp", 1024u32, 1024u32), ("4mp", 2048u32, 2048u32)] {
        let pixels = u64::from(w) * u64::from(h);
        let photo = make_photo_rgba(w, h);
        let palette = make_palette_rgba(w, h);
        let mut enc_buf = vec![0u8; (w * h * 4) as usize + 64 * 1024];
        let mut dec_buf = vec![0u8; (w * h * 4) as usize];

        println!("=== jxl_{label} ({w}x{h}) ===");

        let mod_len =
            encode_jxl_with_runner(&photo, w, h, &mut enc_buf, &seq).expect("encode modular");
        let mod_jxl = enc_buf[..mod_len].to_vec();
        let _ =
            decode_jxl_with_runner(&mod_jxl, &policy, &mut dec_buf, &seq).expect("decode modular");
        print_summary("modular", w, h, mod_jxl.len(), &photo, &dec_buf);

        let pal_len =
            encode_jxl_with_runner(&palette, w, h, &mut enc_buf, &seq).expect("encode palette");
        let pal_jxl = enc_buf[..pal_len].to_vec();
        let _ =
            decode_jxl_with_runner(&pal_jxl, &policy, &mut dec_buf, &seq).expect("decode palette");
        print_summary("palette", w, h, pal_jxl.len(), &palette, &dec_buf);

        let mut vd_opts = JxlEncodeOptions::default();
        vd_opts.lossless = false;
        vd_opts.distance = 1.0;
        let vd_len =
            encode_jxl_with_options(&photo, w, h, &vd_opts, &mut enc_buf).expect("encode vardct");
        let vd_jxl = enc_buf[..vd_len].to_vec();
        let _ =
            decode_jxl_with_runner(&vd_jxl, &policy, &mut dec_buf, &seq).expect("decode vardct");
        print_summary("vardct", w, h, vd_jxl.len(), &photo, &dec_buf);

        let mut jpg_buf = vec![0u8; (w * h * 2) as usize + 64 * 1024];
        let jpg_len = encode_jpeg_rgba(&photo, w, h, 85, &mut jpg_buf).expect("encode jpeg");
        let jpg_bytes = jpg_buf[..jpg_len].to_vec();
        let jbrd_jxl = encode_jpeg_to_jxl(&jpg_bytes).expect("encode_jpeg_to_jxl");

        if should_run("encode_modular_seq", &filters) {
            bench("encode_modular_seq", pixels, warmup, iters, || {
                let n =
                    encode_jxl_with_runner(black_box(&photo), w, h, black_box(&mut enc_buf), &seq)
                        .expect("enc");
                black_box(n);
            });
        }
        if should_run("encode_modular_par", &filters) {
            bench("encode_modular_par", pixels, warmup, iters, || {
                let n =
                    encode_jxl_with_runner(black_box(&photo), w, h, black_box(&mut enc_buf), &par)
                        .expect("enc");
                black_box(n);
            });
        }
        if should_run("decode_modular_seq", &filters) {
            bench("decode_modular_seq", pixels, warmup, iters, || {
                let d = decode_jxl_with_runner(
                    black_box(&mod_jxl),
                    &policy,
                    black_box(&mut dec_buf),
                    &seq,
                )
                .expect("dec");
                black_box(d);
            });
        }
        if should_run("decode_modular_par", &filters) {
            bench("decode_modular_par", pixels, warmup, iters, || {
                let d = decode_jxl_with_runner(
                    black_box(&mod_jxl),
                    &policy,
                    black_box(&mut dec_buf),
                    &par,
                )
                .expect("dec");
                black_box(d);
            });
        }
        if should_run("decode_palette_par", &filters) {
            bench("decode_palette_par", pixels, warmup, iters, || {
                let d = decode_jxl_with_runner(
                    black_box(&pal_jxl),
                    &policy,
                    black_box(&mut dec_buf),
                    &par,
                )
                .expect("dec");
                black_box(d);
            });
        }
        if should_run("decode_vardct_par", &filters) {
            bench("decode_vardct_par", pixels, warmup, iters, || {
                let d = decode_jxl_with_runner(
                    black_box(&vd_jxl),
                    &policy,
                    black_box(&mut dec_buf),
                    &par,
                )
                .expect("dec");
                black_box(d);
            });
        }
        if should_run("transcode_jpeg_to_jxl", &filters) {
            bench("transcode_jpeg_to_jxl", pixels, warmup, iters, || {
                let out =
                    transcode_jpeg_to_jxl_with_runner(black_box(&jpg_bytes), &par).expect("j2jxl");
                black_box(out);
            });
        }
        if should_run("reconstruct_jxl_to_jpeg", &filters) {
            bench("reconstruct_jxl_to_jpeg", pixels, warmup, iters, || {
                let out = reconstruct_jxl_to_jpeg_with_runner(black_box(&jbrd_jxl), &par)
                    .expect("jxl2j");
                black_box(out);
            });
        }
    }
}