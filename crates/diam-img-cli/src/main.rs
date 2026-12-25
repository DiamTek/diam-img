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

//! `diam-img` CLI entrypoint: engages OS sandboxing, validates untrusted streams, and
//! produces clean, metadata-free output images.

#![forbid(unsafe_code)]

mod cli;

use std::fs;
use std::io::{Read, Write};
use std::process::ExitCode;
use std::time::Instant;

use diam_img_codecs::jxl::{
    JxlEncodeColorEncoding, JxlEncodeOptions, decode_jxl_with_runner, encode_jpeg_to_jxl,
    encode_jxl_with_options, reconstruct_jxl_jpeg,
};
use diam_img_codecs::{JxlParallelRunner, inspect_image, sanitize_image_to_vec_with_jxl_runner};

/// Lightweight `std::thread::scope`-backed parallel runner for multi-group JPEG XL transcodes.
struct StdJxlParallelRunner;

impl JxlParallelRunner for StdJxlParallelRunner {
    fn max_threads(&self) -> usize {
        std::thread::available_parallelism().map_or(1, usize::from)
    }

    fn run_range(&self, num_tasks: usize, task: &mut dyn FnMut(usize)) {
        for idx in 0..num_tasks {
            task(idx);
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
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(num_tasks);
        if workers <= 1 {
            return (0..num_tasks).map(task).collect();
        }
        let chunk_size = num_tasks.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for start in (0..num_tasks).step_by(chunk_size) {
                let end = start.saturating_add(chunk_size).min(num_tasks);
                handles.push(scope.spawn(move || (start..end).map(task).collect::<Vec<T>>()));
            }
            let mut out = Vec::with_capacity(num_tasks);
            for handle in handles {
                if let Ok(part) = handle.join() {
                    out.extend(part);
                }
            }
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
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (idx, chunk) in dst.chunks_mut(chunk_len).enumerate() {
                handles.push(scope.spawn(move || task(idx, chunk)));
            }
            for handle in handles {
                if let Ok(res) = handle.join() {
                    res?;
                }
            }
            Ok(())
        })
    }
}
use diam_img_core::{DiamError, OwnedArena, Sha256, encode_hex_32, volatile_zero};
use diam_img_sandbox::{SandboxProfile, apply_sandbox, lock_memory, unlock_memory};

use cli::{Command, format_report_json, help_text, parse_args};

const EXIT_OK: u8 = 0;
const EXIT_USAGE_OR_IO: u8 = 1;
const EXIT_SECURITY_POLICY: u8 = 2;
const EXIT_CORRUPT_INPUT: u8 = 3;

fn exit_code_for_error(err: DiamError) -> ExitCode {
    if err.is_security_rejection() {
        ExitCode::from(EXIT_SECURITY_POLICY)
    } else if err == DiamError::IoError || err == DiamError::SandboxError {
        ExitCode::from(EXIT_USAGE_OR_IO)
    } else {
        ExitCode::from(EXIT_CORRUPT_INPUT)
    }
}

fn read_input_bytes(path: &str, max_bytes: usize) -> Result<Vec<u8>, DiamError> {
    let mut buf = Vec::new();
    if path == "-" {
        let stdin = std::io::stdin();
        let mut handle = stdin.lock().take((max_bytes as u64).saturating_add(1));
        handle
            .read_to_end(&mut buf)
            .map_err(|_| DiamError::IoError)?;
    } else {
        let file = fs::File::open(path).map_err(|_| DiamError::IoError)?;
        let mut handle = file.take((max_bytes as u64).saturating_add(1));
        handle
            .read_to_end(&mut buf)
            .map_err(|_| DiamError::IoError)?;
    }
    if buf.len() > max_bytes {
        volatile_zero(&mut buf);
        return Err(DiamError::DecompressionBomb);
    }
    Ok(buf)
}

/// Output destination opened before the sandbox is engaged.
enum Sink {
    Stdout,
    File(fs::File),
}

fn open_sink(path: &str) -> Result<Sink, DiamError> {
    if path == "-" {
        Ok(Sink::Stdout)
    } else {
        fs::File::create(path)
            .map(Sink::File)
            .map_err(|_| DiamError::IoError)
    }
}

fn write_output_bytes(sink: &mut Sink, data: &[u8]) -> Result<(), DiamError> {
    match sink {
        Sink::Stdout => {
            let stdout = std::io::stdout();
            let mut handle = stdout.lock();
            handle.write_all(data).map_err(|_| DiamError::IoError)?;
            handle.flush().map_err(|_| DiamError::IoError)?;
        }
        Sink::File(file) => file.write_all(data).map_err(|_| DiamError::IoError)?,
    }
    Ok(())
}

/// Input buffer that is volatile-zeroed when dropped.
struct Scrubbed(Vec<u8>);

impl std::ops::Deref for Scrubbed {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Scrubbed {
    fn drop(&mut self) {
        volatile_zero(&mut self.0);
    }
}

fn parse_jxl_color_space(name: &str) -> Option<JxlEncodeColorEncoding> {
    match name.to_ascii_lowercase().as_str() {
        "srgb" => Some(JxlEncodeColorEncoding::Srgb),
        "display-p3" | "p3" => Some(JxlEncodeColorEncoding::DisplayP3),
        "rec2020-pq" | "pq" => Some(JxlEncodeColorEncoding::Rec2020Pq),
        "rec2020-hlg" | "hlg" => Some(JxlEncodeColorEncoding::Rec2020Hlg),
        "linear-srgb" | "linear" => Some(JxlEncodeColorEncoding::LinearSrgb),
        _ => None,
    }
}

fn build_jxl_encode_options(opts: &cli::SanitizeOpts) -> JxlEncodeOptions<'static> {
    let lossless = opts.jxl_distance <= 0.0;
    let color_encoding = opts
        .jxl_color_space
        .as_deref()
        .and_then(parse_jxl_color_space);
    JxlEncodeOptions {
        group_size_shift: 1,
        enable_rd: opts.jxl_effort >= 5,
        effort: opts.jxl_effort.clamp(1, 9),
        lossless,
        distance: opts.jxl_distance.clamp(0.0, 25.0),
        color_encoding,
        icc_profile: None,
        progressive: opts.jxl_progressive,
    }
}

fn handle_jxl_special_modes(
    input: &[u8],
    opts: &cli::SanitizeOpts,
) -> Option<Result<Vec<u8>, DiamError>> {
    if opts.jxl_recompress_jpeg {
        return Some(encode_jpeg_to_jxl(input));
    }
    if opts.jxl_reconstruct_jpeg {
        return Some(reconstruct_jxl_jpeg(input));
    }
    if opts.jxl_strip_metadata
        || (opts.policy.output_format == diam_img_core::ImageFormat::Jxl
            && diam_img_codecs::jxl::is_jxl(input))
    {
        let jxl_opts = build_jxl_encode_options(opts);
        let info = match diam_img_codecs::jxl::parse_jxl_info(input, &opts.policy) {
            Ok(i) => i,
            Err(e) => return Some(Err(e)),
        };
        let rgba_len = match (info.width as usize)
            .checked_mul(info.height as usize)
            .and_then(|px| px.checked_mul(4))
        {
            Some(n) => n,
            None => return Some(Err(DiamError::DecompressionBomb)),
        };
        let mut rgba = vec![0u8; rgba_len];
        let decoded = decode_jxl_with_runner(input, &opts.policy, &mut rgba, &StdJxlParallelRunner);
        return Some(decoded.and_then(|(w, h)| {
            let cap = rgba_len.saturating_add(65_536);
            let mut out = vec![0u8; cap];
            let res = encode_jxl_with_options(&rgba, w, h, &jxl_opts, &mut out).map(|n| {
                out.truncate(n);
                out
            });
            volatile_zero(&mut rgba);
            res
        }));
    }
    None
}

fn emit(to_stderr: bool, line: &str) {
    if to_stderr {
        eprintln!("{line}");
    } else {
        println!("{line}");
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let hex = encode_hex_32(&Sha256::digest(data));
    String::from_utf8_lossy(&hex).into_owned()
}

fn main() -> ExitCode {
    let cmd = match parse_args(std::env::args()) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(EXIT_USAGE_OR_IO);
        }
    };

    match cmd {
        Command::Help => {
            println!("{}", help_text());
            ExitCode::from(EXIT_OK)
        }
        Command::Version => {
            println!("diam-img {} (AGPL-3.0-only)", env!("CARGO_PKG_VERSION"));
            ExitCode::from(EXIT_OK)
        }
        Command::Batch(opts) => run_batch(&opts),
        Command::Inspect(opts) => {
            let start = Instant::now();
            let input = match read_input_bytes(&opts.input_path, opts.policy.max_input_bytes) {
                Ok(b) => Scrubbed(b),
                Err(e) => {
                    if !opts.quiet {
                        eprintln!("rejected: {e}");
                    }
                    return exit_code_for_error(e);
                }
            };

            let sandbox_profile = if opts.no_sandbox {
                SandboxProfile::Disabled
            } else {
                SandboxProfile::Strict
            };
            let sandbox_guard = match apply_sandbox(sandbox_profile, 256 * 1024 * 1024) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(EXIT_USAGE_OR_IO);
                }
            };

            match inspect_image(&input, &opts.policy) {
                Ok(report) => {
                    let us = start.elapsed().as_micros();
                    if !opts.quiet {
                        if opts.json {
                            let in_hex = sha256_hex(&input);
                            println!(
                                "{}",
                                format_report_json(
                                    &report,
                                    &in_hex,
                                    None,
                                    input.len(),
                                    0,
                                    us,
                                    sandbox_guard.report().kind.as_str(),
                                )
                            );
                        } else {
                            let label = if opts.privacy_log {
                                "<redacted>"
                            } else {
                                opts.input_path.as_str()
                            };
                            println!(
                                "{label}: {} {}x{}, stripped={} B (metadata={} B, icc={} B, trailing={} B)",
                                report.input_format.extension(),
                                report.input_width,
                                report.input_height,
                                report.total_stripped_bytes(),
                                report.stripped_metadata_bytes,
                                report.stripped_icc_bytes,
                                report.stripped_trailing_bytes,
                            );
                        }
                    }
                    ExitCode::from(EXIT_OK)
                }
                Err(e) => {
                    if !opts.quiet {
                        eprintln!("rejected: {e}");
                    }
                    exit_code_for_error(e)
                }
            }
        }
        Command::Sanitize(opts) => {
            let arena_bytes = opts.arena_mib * 1024 * 1024;
            let start = Instant::now();
            let input = match read_input_bytes(&opts.input_path, opts.policy.max_input_bytes) {
                Ok(b) => Scrubbed(b),
                Err(e) => {
                    if !opts.quiet {
                        eprintln!("rejected: {e}");
                    }
                    return exit_code_for_error(e);
                }
            };
            let mut sink = match open_sink(&opts.output_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(EXIT_USAGE_OR_IO);
                }
            };

            let sandbox_profile = if opts.no_sandbox {
                SandboxProfile::Disabled
            } else {
                SandboxProfile::Strict
            };
            let sandbox_guard = match apply_sandbox(
                sandbox_profile,
                arena_bytes.saturating_add(512 * 1024 * 1024),
            ) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(EXIT_USAGE_OR_IO);
                }
            };

            let mut owned_arena = OwnedArena::new(arena_bytes);
            let mut arena_view = owned_arena.as_arena();
            let to_err = opts.output_path == "-";
            let _ = lock_memory(&input);

            let special = handle_jxl_special_modes(&input, &opts);
            if let Some(special_res) = special {
                drop(arena_view);
                owned_arena.scrub_all();
                let _ = unlock_memory(&input);
                return match special_res {
                    Ok(out_bytes) => {
                        if let Err(e) = write_output_bytes(&mut sink, &out_bytes) {
                            if !opts.quiet {
                                eprintln!("error: {e}");
                            }
                            return ExitCode::from(EXIT_USAGE_OR_IO);
                        }
                        let us = start.elapsed().as_micros();
                        if !opts.quiet {
                            if opts.json {
                                let in_hex = sha256_hex(&input);
                                let out_hex = sha256_hex(&out_bytes);
                                emit(
                                    to_err,
                                    &format!(
                                        "{{\"status\":\"ok\",\"input_bytes\":{},\"output_bytes\":{},\"input_sha256\":\"{in_hex}\",\"output_sha256\":\"{out_hex}\",\"elapsed_us\":{us}}}",
                                        input.len(),
                                        out_bytes.len()
                                    ),
                                );
                            } else {
                                emit(
                                    to_err,
                                    &format!("jxl mode complete: {} B in {us} us", out_bytes.len()),
                                );
                            }
                        }
                        ExitCode::from(EXIT_OK)
                    }
                    Err(e) => {
                        if !to_err {
                            let _ = fs::remove_file(&opts.output_path);
                        }
                        if !opts.quiet {
                            eprintln!("rejected: {e}");
                        }
                        exit_code_for_error(e)
                    }
                };
            }

            let res = sanitize_image_to_vec_with_jxl_runner(
                &input,
                &mut arena_view,
                &opts.policy,
                &StdJxlParallelRunner,
            );
            drop(arena_view);
            owned_arena.scrub_all();
            let _ = unlock_memory(&input);

            match res {
                Ok((out_bytes, report)) => {
                    if let Err(e) = write_output_bytes(&mut sink, &out_bytes) {
                        if !opts.quiet {
                            eprintln!("error: {e}");
                        }
                        return ExitCode::from(EXIT_USAGE_OR_IO);
                    }

                    let us = start.elapsed().as_micros();
                    if !opts.quiet {
                        if opts.json {
                            let in_hex = sha256_hex(&input);
                            let out_hex = sha256_hex(&out_bytes);
                            emit(
                                to_err,
                                &format_report_json(
                                    &report,
                                    &in_hex,
                                    Some(&out_hex),
                                    input.len(),
                                    out_bytes.len(),
                                    us,
                                    sandbox_guard.report().kind.as_str(),
                                ),
                            );
                        } else if !opts.privacy_log {
                            emit(
                                to_err,
                                &format!(
                                    "sanitized {} ({}x{}) -> {} ({}x{}, {} B, stripped {} B) in {} us",
                                    report.input_format.extension(),
                                    report.input_width,
                                    report.input_height,
                                    report.output_format.extension(),
                                    report.output_width,
                                    report.output_height,
                                    out_bytes.len(),
                                    report.total_stripped_bytes(),
                                    us
                                ),
                            );
                        } else {
                            emit(
                                to_err,
                                &format!(
                                    "sanitized {}x{} -> {}x{} ({} B, stripped {} B) in {} us",
                                    report.input_width,
                                    report.input_height,
                                    report.output_width,
                                    report.output_height,
                                    out_bytes.len(),
                                    report.total_stripped_bytes(),
                                    us
                                ),
                            );
                        }
                    }
                    ExitCode::from(EXIT_OK)
                }
                Err(e) => {
                    if !to_err {
                        let _ = fs::remove_file(&opts.output_path);
                    }
                    if !opts.quiet {
                        eprintln!("rejected: {e}");
                    }
                    exit_code_for_error(e)
                }
            }
        }
    }
}

fn collect_images(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_images(&path, out)?;
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(
                ext.to_ascii_lowercase().as_str(),
                "png"
                    | "jpg"
                    | "jpeg"
                    | "webp"
                    | "avif"
                    | "bmp"
                    | "gif"
                    | "ico"
                    | "qoi"
                    | "tga"
                    | "jxl"
                    | "heic"
                    | "heif"
                    | "exr"
                    | "dng"
                    | "raw"
            )
        {
            out.push(path);
        }
    }
    Ok(())
}

fn run_batch(opts: &cli::BatchOpts) -> ExitCode {
    let in_root = std::path::Path::new(&opts.input_dir);
    let out_root = std::path::Path::new(&opts.output_dir);
    let mut files = Vec::new();
    if let Err(e) = collect_images(in_root, &mut files) {
        if !opts.quiet {
            eprintln!("batch scan failed: {e}");
        }
        return ExitCode::from(2);
    }
    if fs::create_dir_all(out_root).is_err() {
        return ExitCode::from(4);
    }

    let workers = if opts.jobs == 0 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(files.len().max(1))
    } else {
        opts.jobs.min(files.len().max(1))
    };
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let ok_count = std::sync::atomic::AtomicUsize::new(0);
    let err_count = std::sync::atomic::AtomicUsize::new(0);
    let arena_bytes = opts.arena_mib.saturating_mul(1024 * 1024).max(64 * 1024);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let Some(mut arena) = OwnedArena::try_new(arena_bytes) else {
                    return;
                };
                loop {
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(src_path) = files.get(idx) else {
                        break;
                    };
                    let Ok(rel) = src_path.strip_prefix(in_root) else {
                        err_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    };
                    let mut dst_path = out_root.join(rel);
                    let out_ext = opts.policy.output_format.extension();
                    if dst_path.extension().and_then(|e| e.to_str()) != Some(out_ext) {
                        let orig_name = dst_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("image");
                        dst_path.set_file_name(format!("{orig_name}.{out_ext}"));
                    }
                    if let Some(parent) = dst_path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let Ok(raw) =
                        read_input_bytes(&src_path.to_string_lossy(), opts.policy.max_input_bytes)
                    else {
                        err_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    };
                    let raw = Scrubbed(raw);
                    let mut a = arena.as_arena();
                    match diam_img_codecs::sanitize_image_to_vec_with_jxl_runner(
                        &raw.0,
                        &mut a,
                        &opts.policy,
                        &StdJxlParallelRunner,
                    ) {
                        Ok((out_bytes, _)) => {
                            if fs::write(&dst_path, &out_bytes).is_ok() {
                                ok_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                err_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        Err(_) => {
                            err_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    drop(a);
                    arena.scrub_all();
                }
            });
        }
    });

    let ok = ok_count.load(std::sync::atomic::Ordering::Relaxed);
    let err = err_count.load(std::sync::atomic::Ordering::Relaxed);
    if !opts.quiet {
        if opts.json {
            println!("{{\"ok\":{ok},\"failed\":{err},\"total\":{}}}", files.len());
        } else {
            println!(
                "batch complete: {ok} sanitized, {err} failed (total {})",
                files.len()
            );
        }
    }
    if err > 0 {
        ExitCode::from(3)
    } else {
        ExitCode::from(EXIT_OK)
    }
}