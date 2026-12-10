//! Bounded-worker HTTP/1.1 sanitization server implementation.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use diam_img_codecs::sanitize_image_to_vec;
use diam_img_core::{
    DEFAULT_ARENA_BYTES, DiamError, ImageFormat, OwnedArena, SecurityPolicy, SecurityProfile,
    Sha256, encode_hex_32,
};

use crate::audit::{AuditChain, AuditRecordInput};

/// Hard maximum request payload size (25 MiB).
pub const MAX_BODY_BYTES: usize = 25 * 1024 * 1024;

/// Shared server telemetry and audit chain.
pub struct ServeState {
    pub requests_ok: AtomicU64,
    pub requests_rejected: AtomicU64,
    pub peak_arena_bytes: AtomicUsize,
    pub workers_ready: usize,
    pub sandbox_label: &'static str,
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
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_string(),
            workers: 4,
            arena_bytes: DEFAULT_ARENA_BYTES,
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
        let state = Arc::new(ServeState::new(cfg.workers.max(1), sandbox_label));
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

    /// Serves up to `max_requests` connections (`None` runs indefinitely).
    pub fn serve_loop(&self, max_requests: Option<usize>) -> std::io::Result<()> {
        let mut handled = 0usize;
        for stream_res in self.listener.incoming() {
            let stream = stream_res?;
            let mut owned_arena = OwnedArena::new(self.arena_bytes);
            let _ = handle_connection(stream, &self.state, &mut owned_arena);
            owned_arena.scrub_all();
            handled += 1;
            if let Some(limit) = max_requests
                && handled >= limit
            {
                break;
            }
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
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_length: usize = 0;
    let mut x_format: Option<String> = None;
    let mut x_max_dim: Option<u32> = None;
    let mut x_profile: Option<String> = None;

    for _ in 0..128 {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse().unwrap_or(usize::MAX);
            } else if key.eq_ignore_ascii_case("x-diam-format") {
                x_format = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("x-diam-max-dim") {
                x_max_dim = val.parse().ok();
            } else if key.eq_ignore_ascii_case("x-diam-profile") {
                x_profile = Some(val.to_string());
            }
        }
    }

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
        ("POST", "/v1/sanitize") => {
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
            let res = sanitize_image_to_vec(&body, &mut arena, &policy);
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

                    if let Ok(mut guard) = state.audit.lock() {
                        guard.record(AuditRecordInput {
                            input_sha256: in_sha,
                            output_sha256: Some(out_sha),
                            status_code: 0,
                            input_bytes: body.len() as u64,
                            output_bytes: clean.len() as u64,
                            processing_us: us,
                            profile_used: policy.profile as u8,
                        });
                    }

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
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}