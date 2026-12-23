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

//! Hardened pure-Rust HTTP image sanitization microservice library.

#![forbid(unsafe_code)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        missing_docs
    )
)]

pub mod audit;
pub mod http;

pub use audit::{AuditChain, AuditEntry, AuditRecordInput};
pub use http::{MAX_BODY_BYTES, ServeConfig, ServeInstance, ServeState};

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::thread;

    use diam_img_codecs::encode_png_rgba;
    use diam_img_core::OwnedArena;

    #[test]
    fn audit_chain_detects_tampering() {
        let mut chain = AuditChain::new();
        chain.record(AuditRecordInput {
            input_sha256: [1u8; 32],
            output_sha256: Some([2u8; 32]),
            status_code: 0,
            input_bytes: 100,
            output_bytes: 80,
            processing_us: 150,
            profile_used: 0,
        });
        chain.record(AuditRecordInput {
            input_sha256: [3u8; 32],
            output_sha256: None,
            status_code: 2,
            input_bytes: 50,
            output_bytes: 0,
            processing_us: 12,
            profile_used: 1,
        });
        assert!(chain.verify_integrity());
    }

    #[test]
    fn http_server_sanitizes_and_reports_health() {
        let cfg = ServeConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            workers: 2,
            arena_bytes: 512 * 1024,
            auth_token: None,
            audit_log_path: None,
        };
        let srv = ServeInstance::bind(&cfg, "portable").expect("bind");
        let addr = srv.local_addr();

        let handle = thread::spawn(move || {
            srv.serve_loop(Some(3)).expect("serve 3 requests");
            srv.state().audit.lock().expect("lock").verify_integrity()
        });

        // 1. Health check
        let mut s1 = TcpStream::connect(addr).expect("connect");
        s1.write_all(b"GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write");
        let mut resp1 = String::new();
        s1.read_to_string(&mut resp1).expect("read");
        assert!(resp1.contains("200 OK"));
        assert!(resp1.contains("\"status\":\"ok\""));

        // 2. Sanitize PNG -> WebP
        let mut arena_owner = OwnedArena::new(512 * 1024);
        let mut arena = arena_owner.as_arena();
        let rgba = [
            255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let mut png_buf = [0u8; 4096];
        let png_len = encode_png_rgba(&rgba, 2, 2, &mut arena, &mut png_buf).expect("png");
        let mut s2 = TcpStream::connect(addr).expect("connect");
        let req2 = format!(
            "POST /v1/sanitize HTTP/1.1\r\nHost: localhost\r\nContent-Length: {png_len}\r\nX-Diam-Format: webp\r\n\r\n"
        );
        s2.write_all(req2.as_bytes()).expect("write hdr");
        s2.write_all(&png_buf[..png_len]).expect("write body");
        let mut resp2 = Vec::new();
        s2.read_to_end(&mut resp2).expect("read");
        assert!(resp2.starts_with(b"HTTP/1.1 200 OK"));
        assert!(resp2.windows(4).any(|w| w == b"WEBP"));

        // 3. Metrics
        let mut s3 = TcpStream::connect(addr).expect("connect");
        s3.write_all(b"GET /v1/metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write");
        let mut resp3 = String::new();
        s3.read_to_string(&mut resp3).expect("read");
        assert!(resp3.contains("diam_img_requests_total 1"));

        let chain_ok = handle.join().expect("server thread");
        assert!(chain_ok);
    }
}