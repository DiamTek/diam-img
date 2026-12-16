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

//! Privacy-preserving, tamper-evident BLAKE3 Merkle-chained audit log.
//!
//! Never records raw image bytes, filenames, or client IP addresses.

use std::time::{SystemTime, UNIX_EPOCH};

use diam_img_core::{Blake3, encode_hex_32};

/// A single cryptographically chained audit log record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditEntry {
    /// Monotonic sequence number starting at `1`.
    pub seq_id: u64,
    /// UTC Unix timestamp in milliseconds.
    pub timestamp_utc_ms: u64,
    /// SHA-256 digest of the untrusted input image.
    pub input_sha256: [u8; 32],
    /// SHA-256 digest of the sanitized output image (`None` when rejected).
    pub output_sha256: Option<[u8; 32]>,
    /// Numeric `DiamStatus` / `DiamError::status_code()` (`0` for success).
    pub status_code: u32,
    /// Input byte count.
    pub input_bytes: u64,
    /// Output byte count (`0` when rejected).
    pub output_bytes: u64,
    /// Processing duration in microseconds.
    pub processing_us: u64,
    /// Security profile discriminant (`0` = Standard, `1` = Paranoid).
    pub profile_used: u8,
    /// Previous entry's `entry_hash` (`[0u8; 32]` for entry 1).
    pub prev_entry_hash: [u8; 32],
    /// `BLAKE3(prev_entry_hash || row_fields)`.
    pub entry_hash: [u8; 32],
}

impl AuditEntry {
    /// Computes the deterministic BLAKE3 chain hash for this record's fields.
    #[must_use]
    pub fn compute_hash(&self) -> [u8; 32] {
        let mut h = Blake3::new();
        h.update(&self.prev_entry_hash);
        h.update(&self.seq_id.to_le_bytes());
        h.update(&self.timestamp_utc_ms.to_le_bytes());
        h.update(&self.input_sha256);
        match &self.output_sha256 {
            Some(out) => {
                h.update(&[1u8]);
                h.update(out);
            }
            None => {
                h.update(&[0u8]);
                h.update(&[0u8; 32]);
            }
        }
        h.update(&self.status_code.to_le_bytes());
        h.update(&self.input_bytes.to_le_bytes());
        h.update(&self.output_bytes.to_le_bytes());
        h.update(&self.processing_us.to_le_bytes());
        h.update(&[self.profile_used]);
        h.finalize()
    }

    /// Formats the record as a single-line JSON audit object.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let in_hex = encode_hex_32(&self.input_sha256);
        let prev_hex = encode_hex_32(&self.prev_entry_hash);
        let entry_hex = encode_hex_32(&self.entry_hash);
        let out_json = match &self.output_sha256 {
            Some(d) => format!("\"{}\"", String::from_utf8_lossy(&encode_hex_32(d))),
            None => "null".to_string(),
        };
        format!(
            "{{\"seq_id\":{},\"timestamp_utc_ms\":{},\"input_sha256\":\"{}\",\"output_sha256\":{},\"status_code\":{},\"input_bytes\":{},\"output_bytes\":{},\"processing_us\":{},\"profile_used\":{},\"prev_entry_hash\":\"{}\",\"entry_hash\":\"{}\"}}",
            self.seq_id,
            self.timestamp_utc_ms,
            String::from_utf8_lossy(&in_hex),
            out_json,
            self.status_code,
            self.input_bytes,
            self.output_bytes,
            self.processing_us,
            self.profile_used,
            String::from_utf8_lossy(&prev_hex),
            String::from_utf8_lossy(&entry_hex),
        )
    }
}

/// Append-only in-memory BLAKE3 Merkle-chained audit log.
pub struct AuditChain {
    entries: Vec<AuditEntry>,
    last_hash: [u8; 32],
}

impl Default for AuditChain {
    fn default() -> Self {
        Self::new()
    }
}

/// Input parameters for recording a sanitization event in an [`AuditChain`].
#[derive(Debug, Clone, Copy)]
pub struct AuditRecordInput {
    /// SHA-256 of the raw incoming payload.
    pub input_sha256: [u8; 32],
    /// SHA-256 of the clean emitted payload, or `None` when rejected.
    pub output_sha256: Option<[u8; 32]>,
    /// Numeric [`diam_img_core::DiamError::status_code`] (`0` on success).
    pub status_code: u32,
    /// Input payload byte length.
    pub input_bytes: u64,
    /// Output payload byte length (`0` on rejection).
    pub output_bytes: u64,
    /// Processing elapsed time in microseconds.
    pub processing_us: u64,
    /// Security profile identifier (`0=Standard`, `1=Paranoid`).
    pub profile_used: u8,
}

impl AuditChain {
    /// Creates an empty audit chain rooted at `[0u8; 32]`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            last_hash: [0u8; 32],
        }
    }

    /// Appends a new sanitization outcome to the chain and returns a clone of the entry.
    pub fn record(&mut self, input: AuditRecordInput) -> AuditEntry {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let seq_id = (self.entries.len() as u64) + 1;
        let mut entry = AuditEntry {
            seq_id,
            timestamp_utc_ms: now_ms,
            input_sha256: input.input_sha256,
            output_sha256: input.output_sha256,
            status_code: input.status_code,
            input_bytes: input.input_bytes,
            output_bytes: input.output_bytes,
            processing_us: input.processing_us,
            profile_used: input.profile_used,
            prev_entry_hash: self.last_hash,
            entry_hash: [0u8; 32],
        };
        entry.entry_hash = entry.compute_hash();
        self.last_hash = entry.entry_hash;
        self.entries.push(entry.clone());
        entry
    }

    /// Returns all recorded entries.
    #[must_use]
    pub fn entries(&self) -> &[AuditEntry] {
        &self.entries
    }

    /// Verifies the cryptographic integrity of every link in the chain.
    #[must_use]
    pub fn verify_integrity(&self) -> bool {
        let mut expected_prev = [0u8; 32];
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.seq_id != (idx as u64) + 1 {
                return false;
            }
            if entry.prev_entry_hash != expected_prev {
                return false;
            }
            if entry.entry_hash != entry.compute_hash() {
                return false;
            }
            expected_prev = entry.entry_hash;
        }
        true
    }
}
