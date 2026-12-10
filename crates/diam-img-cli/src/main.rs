//! `diam-img` CLI entrypoint: engages OS sandboxing, validates untrusted streams, and
//! produces clean, metadata-free output images.

#![forbid(unsafe_code)]

mod cli;

use std::fs;
use std::io::{Read, Write};
use std::process::ExitCode;
use std::time::Instant;

use diam_img_codecs::{inspect_image, sanitize_image_to_vec};
use diam_img_core::{DiamError, OwnedArena, Sha256, encode_hex_32};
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
        let meta = fs::metadata(path).map_err(|_| DiamError::IoError)?;
        if meta.len() > max_bytes as u64 {
            return Err(DiamError::DecompressionBomb);
        }
        buf = fs::read(path).map_err(|_| DiamError::IoError)?;
    }
    if buf.len() > max_bytes {
        return Err(DiamError::DecompressionBomb);
    }
    Ok(buf)
}

fn write_output_bytes(path: &str, data: &[u8]) -> Result<(), DiamError> {
    if path == "-" {
        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        handle.write_all(data).map_err(|_| DiamError::IoError)?;
        handle.flush().map_err(|_| DiamError::IoError)?;
    } else {
        fs::write(path, data).map_err(|_| DiamError::IoError)?;
    }
    Ok(())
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
        Command::Inspect(opts) => {
            let sandbox_profile = if opts.no_sandbox {
                SandboxProfile::Disabled
            } else {
                SandboxProfile::Worker
            };
            let sandbox_guard = match apply_sandbox(sandbox_profile, 256 * 1024 * 1024) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(EXIT_USAGE_OR_IO);
                }
            };

            let start = Instant::now();
            let input = match read_input_bytes(&opts.input_path, opts.policy.max_input_bytes) {
                Ok(b) => b,
                Err(e) => {
                    if !opts.quiet {
                        eprintln!("rejected: {e}");
                    }
                    return exit_code_for_error(e);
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
            let sandbox_profile = if opts.no_sandbox {
                SandboxProfile::Disabled
            } else {
                SandboxProfile::Worker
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

            let start = Instant::now();
            let input = match read_input_bytes(&opts.input_path, opts.policy.max_input_bytes) {
                Ok(b) => b,
                Err(e) => {
                    if !opts.quiet {
                        eprintln!("rejected: {e}");
                    }
                    return exit_code_for_error(e);
                }
            };

            let mut owned_arena = OwnedArena::new(arena_bytes);
            let mut arena_view = owned_arena.as_arena();
            let locked = lock_memory(&[]).is_ok();
            let _ = locked;

            let res = sanitize_image_to_vec(&input, &mut arena_view, &opts.policy);
            drop(arena_view);
            owned_arena.scrub_all();
            let _ = unlock_memory(&[]);

            match res {
                Ok((out_bytes, report)) => {
                    if let Err(e) = write_output_bytes(&opts.output_path, &out_bytes) {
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
                            println!(
                                "{}",
                                format_report_json(
                                    &report,
                                    &in_hex,
                                    Some(&out_hex),
                                    input.len(),
                                    out_bytes.len(),
                                    us,
                                    sandbox_guard.report().kind.as_str(),
                                )
                            );
                        } else if !opts.privacy_log {
                            println!(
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
                            );
                        } else {
                            println!(
                                "sanitized {}x{} -> {}x{} ({} B, stripped {} B) in {} us",
                                report.input_width,
                                report.input_height,
                                report.output_width,
                                report.output_height,
                                out_bytes.len(),
                                report.total_stripped_bytes(),
                                us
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
    }
}