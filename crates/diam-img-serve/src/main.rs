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

//! Hardened HTTP microservice binary (`diam-img-serve`).

#![forbid(unsafe_code)]

use std::process::ExitCode;

use diam_img_core::DEFAULT_ARENA_BYTES;
use diam_img_sandbox::{SandboxProfile, apply_sandbox};
use diam_img_serve::{ServeConfig, ServeInstance};

fn main() -> ExitCode {
    let mut cfg = ServeConfig::default();
    let mut no_sandbox = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bind" => {
                if let Some(v) = args.next() {
                    cfg.bind_addr = v;
                }
            }
            "--workers" => {
                if let Some(v) = args.next()
                    && let Ok(n) = v.parse()
                {
                    cfg.workers = n;
                }
            }
            "--arena-mib" => {
                if let Some(v) = args.next()
                    && let Ok(mib) = v.parse::<usize>()
                    && mib > 0
                {
                    cfg.arena_bytes = mib * 1024 * 1024;
                } else {
                    cfg.arena_bytes = DEFAULT_ARENA_BYTES;
                }
            }
            "--no-sandbox" => no_sandbox = true,
            "--auth-token" => {
                if let Some(v) = args.next()
                    && !v.is_empty()
                {
                    cfg.auth_token = Some(v);
                }
            }
            "--audit-log" => {
                if let Some(v) = args.next()
                    && !v.is_empty()
                {
                    cfg.audit_log_path = Some(std::path::PathBuf::from(v));
                }
            }
            "-h" | "--help" => {
                println!(
                    "diam-img-serve [--bind ADDR] [--workers N] [--arena-mib N] [--auth-token TOKEN] [--audit-log PATH] [--no-sandbox]"
                );
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!("diam-img-serve {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown option: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let sandbox_profile = if no_sandbox {
        SandboxProfile::Disabled
    } else {
        SandboxProfile::Worker
    };
    let guard = match apply_sandbox(sandbox_profile, 1024 * 1024 * 1024) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("sandbox error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let srv = match ServeInstance::bind(&cfg, guard.report().kind.as_str()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("bind error: {e}");
            return ExitCode::FAILURE;
        }
    };

    eprintln!(
        "diam-img-serve listening on {} (sandbox={})",
        srv.local_addr(),
        guard.report().kind.as_str()
    );
    if let Err(e) = srv.serve_loop(None) {
        eprintln!("server error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
