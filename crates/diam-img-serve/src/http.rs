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

//! Bounded-worker HTTP/1.1 sanitization server implementation.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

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
use diam_img_core::{
    DEFAULT_ARENA_BYTES, DiamError, ImageFormat, OwnedArena, SecurityPolicy, SecurityProfile,
    Sha256, encode_hex_32,
};

use crate::audit::{AuditChain, AuditRecordInput};

/// Hard maximum request payload size (25 MiB).
pub const MAX_BODY_BYTES: usize = 25 * 1024 * 1024;

/// Shared server telemetry and audit chain.
pub struct ServeState {
    /// Count of successfully sanitized requests.
    pub requests_ok: AtomicU64,
    /// Count of rejected requests.
    pub requests_rejected: AtomicU64,
    /// High-water mark of arena memory usage in bytes.
    pub peak_arena_bytes: AtomicUsize,
    /// Number of initialized worker threads.
    pub workers_ready: usize,
    /// Active OS sandbox backend label.
    pub sandbox_label: &'static str,
    /// Optional constant-time bearer authentication token.
    pub auth_token: Option<String>,
    /// Optional path to the persistent audit log file.
    pub audit_log_path: Option<std::path::PathBuf>,
    /// Mutex-protected SHA-256 hash-chained audit log.
    pub audit: Mutex<AuditChain>,
}

impl ServeState {
    /// Creates a fresh server state.
    #[must_use]
    pub fn new(workers_ready: usize, sandbox_label: &'static str) -> Self {
        Self {
            requests_ok: AtomicU64::new(0),
            requests_rejected: AtomicU64::new(0),
            peak_arena_bytes: AtomicUsize::new(0),
            workers_ready,
            sandbox_label,
            auth_token: None,
            audit_log_path: None,
            audit: Mutex::new(AuditChain::new()),
        }
    }
}

/// Configuration for [`ServeInstance`].
#[derive(Debug, Clone)]
pub struct ServeConfig {
    /// Socket bind address (e.g. `127.0.0.1:8080`).
    pub bind_addr: String,
    /// Number of worker threads.
    pub workers: usize,
    /// Per-worker arena capacity in bytes.
    pub arena_bytes: usize,
    /// Optional Bearer token required for `POST /v1/sanitize` and `POST /v1/inspect`.
    pub auth_token: Option<String>,
    /// Optional path to append tamper-evident JSONL audit records.
    pub audit_log_path: Option<std::path::PathBuf>,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_string(),
            workers: 4,
            arena_bytes: DEFAULT_ARENA_BYTES,
            auth_token: None,
            audit_log_path: None,
        }
    }
}

/// Bound HTTP server handle for embedding and integration tests.
pub struct ServeInstance {
    listener: TcpListener,
    addr: SocketAddr,
    state: Arc<ServeState>,
    arena_bytes: usize,
}

impl ServeInstance {
    /// Binds the TCP listener and initializes server state.
    pub fn bind(cfg: &ServeConfig, sandbox_label: &'static str) -> std::io::Result<Self> {
        let listener = TcpListener::bind(&cfg.bind_addr)?;
        let addr = listener.local_addr()?;
        let mut state = ServeState::new(cfg.workers.max(1), sandbox_label);
        state.auth_token.clone_from(&cfg.auth_token);
        state.audit_log_path.clone_from(&cfg.audit_log_path);
        let state = Arc::new(state);
        Ok(Self {
            listener,
            addr,
            state,
            arena_bytes: cfg.arena_bytes.max(64 * 1024),
        })
    }

    /// Returns the actual bound socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns shared telemetry/audit state.
    #[must_use]
    pub fn state(&self) -> Arc<ServeState> {
        Arc::clone(&self.state)
    }

    /// Serves up to `max_requests` connections (`None` runs indefinitely) across a bounded
    /// worker thread pool, each with its own pre-allocated [`OwnedArena`].
    pub fn serve_loop(&self, max_requests: Option<usize>) -> std::io::Result<()> {
        let workers = self.state.workers_ready.max(1);
        let queue_cap = workers.saturating_mul(8).max(8);
        let queue = Arc::new((
            Mutex::new((VecDeque::<TcpStream>::with_capacity(queue_cap), false)),
            Condvar::new(),
        ));

        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let q = Arc::clone(&queue);
            let st = Arc::clone(&self.state);
            let arena_bytes = self.arena_bytes;
            handles.push(std::thread::spawn(move || {
                let mut owned_arena = OwnedArena::new(arena_bytes);
                loop {
                    let stream = {
                        let (lock, cv) = &*q;
                        let mut guard = match lock.lock() {
                            Ok(g) => g,
                            Err(e) => e.into_inner(),
                        };
                        while guard.0.is_empty() && !guard.1 {
                            guard = match cv.wait(guard) {
                                Ok(g) => g,
                                Err(e) => e.into_inner(),
                            };
                        }
                        if let Some(s) = guard.0.pop_front() {
                            cv.notify_all();
                            s
                        } else {
                            break;
                        }
                    };
                    let _ = handle_connection(stream, &st, &mut owned_arena);
                    owned_arena.scrub_all();
                }
            }));
        }

        let mut handled = 0usize;
        let stop = AtomicBool::new(false);
        for stream_res in self.listener.incoming() {
            let stream = match stream_res {
                Ok(s) => s,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::Interrupted
                            | std::io::ErrorKind::ConnectionAborted
                    ) =>
                {
                    continue;
                }
                Err(e) => {
                    stop.store(true, Ordering::Relaxed);
                    let (lock, cv) = &*queue;
                    if let Ok(mut g) = lock.lock() {
                        g.1 = true;
                        cv.notify_all();
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(e);
                }
            };

            {
                let (lock, cv) = &*queue;
                let mut guard = match lock.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                while guard.0.len() >= queue_cap && !guard.1 {
                    guard = match cv.wait(guard) {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                }
                guard.0.push_back(stream);
                cv.notify_one();
            }

            handled += 1;
            if let Some(limit) = max_requests
                && handled >= limit
            {
                break;
            }
        }

        {
            let (lock, cv) = &*queue;
            if let Ok(mut g) = lock.lock() {
                g.1 = true;
                cv.notify_all();
            }
        }
        for h in handles {
            let _ = h.join();
        }
        Ok(())
    }
}

/// Handles one HTTP/1.1 request over `stream`.
pub fn handle_connection(
    mut stream: TcpStream,
    state: &ServeState,
    owned_arena: &mut OwnedArena,
) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if (&mut reader).take(8192).read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    if request_line.len() >= 8192 && !request_line.ends_with('\n') {
        return write_response(
            &mut stream,
            "431 Request Header Fields Too Large",
            "text/plain",
            b"header too large",
            &[],
        );
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_length: Option<usize> = None;
    let mut has_transfer_encoding = false;
    let mut x_format: Option<String> = None;
    let mut x_max_dim: Option<u32> = None;
    let mut x_profile: Option<String> = None;
    let mut auth_header: Option<String> = None;

    for _ in 0..128 {
        let mut line = String::new();
        let n = (&mut reader).take(8192).read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if line.len() >= 8192 && !line.ends_with('\n') {
            return write_response(
                &mut stream,
                "431 Request Header Fields Too Large",
                "text/plain",
                b"header too large",
                &[],
            );
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                let parsed = val.parse::<usize>().ok();
                if parsed.is_none() || content_length.is_some() {
                    return write_response(
                        &mut stream,
                        "400 Bad Request",
                        "text/plain",
                        b"invalid content-length",
                        &[],
                    );
                }
                content_length = parsed;
            } else if key.eq_ignore_ascii_case("transfer-encoding") {
                has_transfer_encoding = true;
            } else if key.eq_ignore_ascii_case("x-diam-format") {
                x_format = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("x-diam-max-dim") {
                x_max_dim = val.parse().ok();
            } else if key.eq_ignore_ascii_case("x-diam-profile") {
                x_profile = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("authorization") {
                auth_header = Some(val.to_string());
            }
        }
    }

    if has_transfer_encoding {
        return write_response(
            &mut stream,
            "501 Not Implemented",
            "text/plain",
            b"transfer-encoding not supported",
            &[],
        );
    }
    let content_length = content_length.unwrap_or(0);

    match (method, path) {
        ("GET", "/v1/health") => {
            let body = format!(
                "{{\"status\":\"ok\",\"workers_ready\":{},\"sandbox\":\"{}\"}}",
                state.workers_ready, state.sandbox_label
            );
            write_response(
                &mut stream,
                "200 OK",
                "application/json",
                body.as_bytes(),
                &[],
            )
        }
        ("GET", "/v1/metrics") => {
            let ok = state.requests_ok.load(Ordering::Relaxed);
            let rej = state.requests_rejected.load(Ordering::Relaxed);
            let peak = state.peak_arena_bytes.load(Ordering::Relaxed);
            let body = format!(
                "# TYPE diam_img_requests_total counter\ndiam_img_requests_total {ok}\n# TYPE diam_img_rejections_total counter\ndiam_img_rejections_total {rej}\n# TYPE diam_img_arena_peak_bytes gauge\ndiam_img_arena_peak_bytes {peak}\n"
            );
            write_response(
                &mut stream,
                "200 OK",
                "text/plain; version=0.0.4",
                body.as_bytes(),
                &[],
            )
        }
        ("POST", "/v1/inspect") => {
            if !check_bearer_auth(state.auth_token.as_deref(), auth_header.as_deref()) {
                return write_error(&mut stream, "401 Unauthorized", "unauthorized");
            }
            if content_length == 0 {
                return write_error(&mut stream, "400 Bad Request", "empty body");
            }
            if content_length > MAX_BODY_BYTES {
                state.requests_rejected.fetch_add(1, Ordering::Relaxed);
                return write_error(
                    &mut stream,
                    "413 Payload Too Large",
                    "payload exceeds 25 MiB",
                );
            }
            let mut body = vec![0u8; content_length];
            if reader.read_exact(&mut body).is_err() {
                return write_error(&mut stream, "400 Bad Request", "incomplete request body");
            }
            let policy = SecurityPolicy::default();
            let res = inspect_image(&body, &policy);
            diam_img_core::volatile_zero(&mut body);
            match res {
                Ok(report) => {
                    let json = format!(
                        "{{\"format\":\"{}\",\"width\":{},\"height\":{},\"stripped_bytes\":{},\"is_animated\":{}}}",
                        report.input_format.extension(),
                        report.input_width,
                        report.input_height,
                        report.total_stripped_bytes(),
                        report.was_animated
                    );
                    write_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        json.as_bytes(),
                        &[],
                    )
                }
                Err(e) => write_error(&mut stream, "422 Unprocessable Entity", &e.to_string()),
            }
        }
        ("POST", "/v1/sanitize") => {
            if !check_bearer_auth(state.auth_token.as_deref(), auth_header.as_deref()) {
                return write_error(&mut stream, "401 Unauthorized", "unauthorized");
            }
            if content_length == 0 {
                return write_error(&mut stream, "400 Bad Request", "empty body");
            }
            if content_length > MAX_BODY_BYTES {
                state.requests_rejected.fetch_add(1, Ordering::Relaxed);
                return write_error(
                    &mut stream,
                    "413 Payload Too Large",
                    "payload exceeds 25 MiB",
                );
            }

            let mut body = vec![0u8; content_length];
            if reader.read_exact(&mut body).is_err() {
                return write_error(&mut stream, "400 Bad Request", "incomplete request body");
            }

            let mut policy = SecurityPolicy::default();
            if let Some(fmt_str) = x_format
                && let Ok(fmt) = ImageFormat::from_name(&fmt_str)
            {
                policy.output_format = fmt;
            }
            if let Some(dim) = x_max_dim
                && dim > 0
            {
                policy.target_max_width = dim;
                policy.target_max_height = dim;
            }
            if let Some(prof_str) = x_profile
                && prof_str.eq_ignore_ascii_case("paranoid")
            {
                policy.profile = SecurityProfile::Paranoid;
            }

            let started = Instant::now();
            let in_sha = Sha256::digest(&body);
            let in_hex = String::from_utf8_lossy(&encode_hex_32(&in_sha)).into_owned();

            let mut arena = owned_arena.as_arena();
            let res = sanitize_image_to_vec_with_jxl_runner(
                &body,
                &mut arena,
                &policy,
                &StdJxlParallelRunner,
            );
            drop(arena);
            owned_arena.scrub_all();

            let us = started.elapsed().as_micros() as u64;
            match res {
                Ok((clean, report)) => {
                    state.requests_ok.fetch_add(1, Ordering::Relaxed);
                    state
                        .peak_arena_bytes
                        .fetch_max(report.peak_arena_bytes, Ordering::Relaxed);
                    let out_sha = Sha256::digest(&clean);
                    let out_hex = String::from_utf8_lossy(&encode_hex_32(&out_sha)).into_owned();

                    record_audit(
                        state,
                        AuditRecordInput {
                            input_sha256: in_sha,
                            output_sha256: Some(out_sha),
                            status_code: 0,
                            input_bytes: body.len() as u64,
                            output_bytes: clean.len() as u64,
                            processing_us: us,
                            profile_used: policy.profile as u8,
                        },
                    );

                    let us_str = us.to_string();
                    let extra = [
                        ("X-Diam-Processing-Us", us_str.as_str()),
                        ("X-Diam-Input-Sha256", in_hex.as_str()),
                        ("X-Diam-Output-Sha256", out_hex.as_str()),
                        ("Content-Disposition", "attachment"),
                    ];
                    write_response(
                        &mut stream,
                        "200 OK",
                        policy.output_format.mime_type(),
                        &clean,
                        &extra,
                    )
                }
                Err(err) => {
                    state.requests_rejected.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut guard) = state.audit.lock() {
                        guard.record(AuditRecordInput {
                            input_sha256: in_sha,
                            output_sha256: None,
                            status_code: err.status_code(),
                            input_bytes: body.len() as u64,
                            output_bytes: 0,
                            processing_us: us,
                            profile_used: policy.profile as u8,
                        });
                    }
                    let status = if err == DiamError::DecompressionBomb
                        || err == DiamError::InflationRatioExceeded
                    {
                        "422 Unprocessable Entity"
                    } else {
                        "400 Bad Request"
                    };
                    write_error(&mut stream, status, err.as_str())
                }
            }
        }
        _ => write_error(&mut stream, "404 Not Found", "not found"),
    }
}

fn write_error(stream: &mut TcpStream, status: &str, msg: &str) -> std::io::Result<()> {
    let body = format!("{{\"error\":\"{msg}\"}}");
    write_response(stream, status, "application/json", body.as_bytes(), &[])
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    extra_headers: &[(&str, &str)],
) -> std::io::Result<()> {
    let mut hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nContent-Security-Policy: sandbox\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        hdr.push_str(k);
        hdr.push_str(": ");
        hdr.push_str(v);
        hdr.push_str("\r\n");
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn record_audit(state: &ServeState, input: AuditRecordInput) {
    if let Ok(mut guard) = state.audit.lock() {
        let entry = guard.record(input);
        if let Some(path) = &state.audit_log_path
            && let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
        {
            let line = format!(
                "{{\"seq\":{},\"ts_ms\":{},\"status\":{},\"in_bytes\":{},\"out_bytes\":{},\"us\":{},\"profile\":{}}}\n",
                entry.seq_id,
                entry.timestamp_utc_ms,
                entry.status_code,
                entry.input_bytes,
                entry.output_bytes,
                entry.processing_us,
                entry.profile_used
            );
            let _ = file.write_all(line.as_bytes());
            let _ = file.sync_data();
        }
    }
}

fn check_bearer_auth(expected: Option<&str>, header: Option<&str>) -> bool {
    let Some(exp) = expected else {
        return true;
    };
    let Some(hdr) = header else {
        return false;
    };
    let Some(token) = hdr.strip_prefix("Bearer ") else {
        return false;
    };
    let a = exp.as_bytes();
    let b = token.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}