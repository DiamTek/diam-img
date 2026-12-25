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

//! Command-line argument parsing and structured formatting for `diam-img`.

use diam_img_core::{
    AnimatedPolicy, ImageFormat, ImageMetadataReport, SecurityPolicy, SecurityProfile,
};

/// Parsed CLI subcommand.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Prints help text and exits cleanly.
    Help,
    /// Prints version string and exits cleanly.
    Version,
    /// Sanitizes an untrusted image into a clean canonical output file.
    Sanitize(SanitizeOpts),
    /// Inspects an image header and reports detected untrusted payloads without pixel decode.
    Inspect(InspectOpts),
    /// Recursively sanitizes all supported images in a directory across worker threads.
    Batch(BatchOpts),
}

/// Options for `batch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchOpts {
    pub input_dir: String,
    pub output_dir: String,
    pub policy: SecurityPolicy,
    pub arena_mib: usize,
    pub jobs: usize,
    pub no_sandbox: bool,
    pub json: bool,
    pub quiet: bool,
}

/// Options for `sanitize` / `clean`.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct SanitizeOpts {
    pub input_path: String,
    pub output_path: String,
    pub policy: SecurityPolicy,
    pub arena_mib: usize,
    pub no_sandbox: bool,
    pub json: bool,
    pub quiet: bool,
    pub privacy_log: bool,
    pub jxl_effort: u8,
    pub jxl_distance: f32,
    pub jxl_progressive: bool,
    pub jxl_color_space: Option<String>,
    pub jxl_recompress_jpeg: bool,
    pub jxl_reconstruct_jpeg: bool,
    pub jxl_strip_metadata: bool,
}

/// Options for `inspect`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct InspectOpts {
    pub input_path: String,
    pub policy: SecurityPolicy,
    pub no_sandbox: bool,
    pub json: bool,
    pub quiet: bool,
    pub privacy_log: bool,
}

/// Returns the static CLI usage text.
#[must_use]
pub fn help_text() -> &'static str {
    "\
diam-img - Pure-Rust, sandboxed image sanitizing transcoder (AGPL-3.0-only)

USAGE:
    diam-img sanitize --in <INPUT> --out <OUTPUT> [OPTIONS]
    diam-img clean <INPUT> <OUTPUT> [OPTIONS]
    diam-img inspect <INPUT> [OPTIONS]

SUBCOMMANDS:
    sanitize, clean    Decode, strip metadata/polyglots, optionally perturb, and re-encode
    inspect            Validate header limits and report stripped payload sizes

OPTIONS:
    --in <PATH>              Input image path (or '-' for stdin)
    --out <PATH>             Output image path (or '-' for stdout)
    --format <FMT>           Output format: webp, png, jpeg (default: from --out or webp)
    --max-dim <PX>           Max output width and height preserving aspect ratio
    --max-input-dim <PX>     Max accepted input width and height (default: 16384)
    --quality <1..100>       Output encoder quality (default: 85)
    --profile <MODE>         Security profile: standard, paranoid (default: standard)
    --animated <POLICY>      Animation handling: reject, first-frame (default: reject)
    --auto-orient            Apply bounded 12-byte EXIF orientation in standard mode
    --arena-mib <MIB>        Fixed RAM arena size in MiB (default: 4)
    --no-sandbox             Disable OS sandbox hooks
    --json                   Emit structured JSON report
    --quiet                  Suppress non-error output
    --privacy-log            Omit filenames and filesystem paths from output
    --jxl-effort <1..9>      JPEG XL encoder effort (default: 7)
    --jxl-distance <FLOAT>   JPEG XL Butteraugli distance (default: 1.0)
    --jxl-progressive        Emit multi-pass progressive JXL streams
    --jxl-color-space <CS>   JXL color space: srgb, display-p3, rec2020-pq, rec2020-hlg, linear-srgb
    --jxl-recompress-jpeg    Losslessly transcode JPEG to JXL (`jbrd`)
    --jxl-reconstruct-jpeg   Reconstruct byte-exact JPEG from JXL (`jbrd`)
    --jxl-strip-metadata     Strip JXL container metadata boxes
    -h, --help               Print help information
    -V, --version            Print version information

EXIT CODES:
    0    Success
    1    CLI usage or I/O error
    2    Security policy rejection (bomb, overflow, animation, ratio cap)
    3    Corrupt or unsupported input bitstream"
}

/// Parses command-line arguments into a [`Command`].
pub fn parse_args<I>(args: I) -> Result<Command, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let _bin = iter.next();
    let Some(first) = iter.next() else {
        return Ok(Command::Help);
    };

    match first.as_str() {
        "-h" | "--help" | "help" => return Ok(Command::Help),
        "-V" | "--version" | "version" => return Ok(Command::Version),
        _ => {}
    }

    let (is_inspect, is_batch) = match first.as_str() {
        "sanitize" | "clean" => (false, false),
        "inspect" => (true, false),
        "batch" => (false, true),
        other => return Err(format!("unknown subcommand '{other}'; run with --help")),
    };

    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut explicit_format: Option<ImageFormat> = None;
    let mut policy = SecurityPolicy::default();
    let mut arena_mib: usize = 4;
    let mut jobs: usize = 0;
    let mut no_sandbox = false;
    let mut json = false;
    let mut quiet = false;
    let mut privacy_log = false;
    let mut jxl_effort: u8 = 7;
    let mut jxl_distance: f32 = 1.0;
    let mut jxl_progressive = false;
    let mut jxl_color_space: Option<String> = None;
    let mut jxl_recompress_jpeg = false;
    let mut jxl_reconstruct_jpeg = false;
    let mut jxl_strip_metadata = false;

    let mut positionals: Vec<String> = Vec::new();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--in" => {
                input_path = Some(next_val(&mut iter, "--in")?);
            }
            "--out" => {
                output_path = Some(next_val(&mut iter, "--out")?);
            }
            "--format" => {
                let v = next_val(&mut iter, "--format")?;
                explicit_format = Some(
                    ImageFormat::from_name(&v).map_err(|_| format!("unsupported format '{v}'"))?,
                );
            }
            "--max-dim" => {
                let v = next_val(&mut iter, "--max-dim")?;
                let px: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid --max-dim value '{v}'"))?;
                policy.target_max_width = px;
                policy.target_max_height = px;
            }
            "--max-input-dim" => {
                let v = next_val(&mut iter, "--max-input-dim")?;
                let px: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid --max-input-dim value '{v}'"))?;
                if px == 0 {
                    return Err("--max-input-dim must be > 0".to_string());
                }
                policy.max_width = px;
                policy.max_height = px;
            }
            "--quality" => {
                let v = next_val(&mut iter, "--quality")?;
                let q: u8 = v
                    .parse()
                    .map_err(|_| format!("invalid --quality value '{v}'"))?;
                if q == 0 || q > 100 {
                    return Err("--quality must be in 1..=100".to_string());
                }
                policy.quality = q;
            }
            "--profile" => {
                let v = next_val(&mut iter, "--profile")?;
                policy.profile = if v.eq_ignore_ascii_case("standard") {
                    SecurityProfile::Standard
                } else if v.eq_ignore_ascii_case("paranoid") {
                    SecurityProfile::Paranoid
                } else {
                    return Err(format!(
                        "invalid --profile '{v}' (expected standard|paranoid)"
                    ));
                };
            }
            "--jobs" | "-j" => {
                let v = next_val(&mut iter, "--jobs")?;
                jobs = v.parse::<usize>().map_err(|_| "invalid --jobs")?;
            }
            "--animated" => {
                let v = next_val(&mut iter, "--animated")?;
                policy.animated = if v.eq_ignore_ascii_case("reject") {
                    AnimatedPolicy::Reject
                } else if v.eq_ignore_ascii_case("first-frame") {
                    AnimatedPolicy::FirstFrame
                } else {
                    return Err(format!(
                        "invalid --animated '{v}' (expected reject|first-frame)"
                    ));
                };
            }
            "--auto-orient" => policy.allow_orientation = true,
            "--arena-mib" => {
                let v = next_val(&mut iter, "--arena-mib")?;
                arena_mib = v
                    .parse()
                    .map_err(|_| format!("invalid --arena-mib value '{v}'"))?;
                if arena_mib == 0 || arena_mib > 256 {
                    return Err("--arena-mib must be in 1..=256".to_string());
                }
            }
            "--no-sandbox" => no_sandbox = true,
            "--json" => json = true,
            "--quiet" => quiet = true,
            "--privacy-log" => privacy_log = true,
            "--jxl-effort" => {
                let v = next_val(&mut iter, "--jxl-effort")?;
                jxl_effort = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --jxl-effort value '{v}'"))?
                    .clamp(1, 9);
            }
            "--jxl-distance" => {
                let v = next_val(&mut iter, "--jxl-distance")?;
                jxl_distance = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --jxl-distance value '{v}'"))?;
            }
            "--jxl-progressive" => jxl_progressive = true,
            "--jxl-color-space" => {
                jxl_color_space = Some(next_val(&mut iter, "--jxl-color-space")?);
            }
            "--jxl-recompress-jpeg" => jxl_recompress_jpeg = true,
            "--jxl-reconstruct-jpeg" => jxl_reconstruct_jpeg = true,
            "--jxl-strip-metadata" => jxl_strip_metadata = true,
            s if s.starts_with("--") => return Err(format!("unknown option '{s}'")),
            _ => positionals.push(arg),
        }
    }

    if input_path.is_none() && !positionals.is_empty() {
        input_path = Some(positionals.remove(0));
    }
    if !is_inspect && output_path.is_none() && !positionals.is_empty() {
        output_path = Some(positionals.remove(0));
    }
    if let Some(extra) = positionals.first() {
        return Err(format!("unexpected argument '{extra}'"));
    }

    let in_path = input_path.ok_or_else(|| "missing input path (--in)".to_string())?;

    if is_inspect {
        return Ok(Command::Inspect(InspectOpts {
            input_path: in_path,
            policy,
            no_sandbox,
            json,
            quiet,
            privacy_log,
        }));
    }

    let out_path = output_path.ok_or_else(|| "missing output path (--out)".to_string())?;
    if is_batch {
        if let Some(fmt) = explicit_format {
            policy.output_format = fmt;
        }
        return Ok(Command::Batch(BatchOpts {
            input_dir: in_path,
            output_dir: out_path,
            policy,
            arena_mib,
            jobs,
            no_sandbox,
            json,
            quiet,
        }));
    }
    policy.output_format = if let Some(fmt) = explicit_format {
        fmt
    } else if let Some(ext) = out_path.rsplit('.').next()
        && out_path.contains('.')
        && let Ok(fmt) = ImageFormat::from_name(ext)
    {
        fmt
    } else {
        ImageFormat::WebP
    };

    Ok(Command::Sanitize(SanitizeOpts {
        input_path: in_path,
        output_path: out_path,
        policy,
        arena_mib,
        no_sandbox,
        json,
        quiet,
        privacy_log,
        jxl_effort,
        jxl_distance,
        jxl_progressive,
        jxl_color_space,
        jxl_recompress_jpeg,
        jxl_reconstruct_jpeg,
        jxl_strip_metadata,
    }))
}

fn next_val(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

/// Formats a sanitization or inspection report as single-line JSON.
#[must_use]
pub fn format_report_json(
    report: &ImageMetadataReport,
    in_hash_hex: &str,
    out_hash_hex: Option<&str>,
    in_bytes: usize,
    out_bytes: usize,
    elapsed_us: u128,
    sandbox_kind: &str,
) -> String {
    let out_hash_json = match out_hash_hex {
        Some(h) => format!("\"{h}\""),
        None => "null".to_string(),
    };
    format!(
        "{{\"status\":\"ok\",\"input_format\":\"{}\",\"output_format\":\"{}\",\"input_width\":{},\"input_height\":{},\"output_width\":{},\"output_height\":{},\"input_bytes\":{},\"output_bytes\":{},\"stripped_metadata_bytes\":{},\"stripped_icc_bytes\":{},\"stripped_trailing_bytes\":{},\"stripped_chunk_count\":{},\"was_animated\":{},\"peak_arena_bytes\":{},\"processing_us\":{},\"sandbox\":\"{}\",\"input_sha256\":\"{}\",\"output_sha256\":{}}}",
        report.input_format.extension(),
        report.output_format.extension(),
        report.input_width,
        report.input_height,
        report.output_width,
        report.output_height,
        in_bytes,
        out_bytes,
        report.stripped_metadata_bytes,
        report.stripped_icc_bytes,
        report.stripped_trailing_bytes,
        report.stripped_chunk_count,
        report.was_animated,
        report.peak_arena_bytes,
        elapsed_us,
        sandbox_kind,
        in_hash_hex,
        out_hash_json,
    )
}