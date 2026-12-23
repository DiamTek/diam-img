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

//! macOS resource limits (`RLIMIT_CORE = 0`, `RLIMIT_AS`) and `mlock` memory pinning.

#![allow(unsafe_code, clippy::borrow_as_ptr)]

use core::ffi::{c_int, c_void};
use diam_img_core::DiamError;

use crate::{SandboxKind, SandboxProfile, SandboxReport};

const RLIMIT_CORE: c_int = 4;
const RLIMIT_AS: c_int = 5;

#[repr(C)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}

unsafe extern "C" {
    fn setrlimit(resource: c_int, rlim: *const RLimit) -> c_int;
    fn mlock(addr: *const c_void, len: usize) -> c_int;
    fn munlock(addr: *const c_void, len: usize) -> c_int;
}

/// Active macOS resource-limit sandbox guard.
pub struct PlatformGuard;

/// Applies macOS `RLIMIT_CORE = 0` and optional `RLIMIT_AS` memory limit.
pub fn apply_macos_sandbox(
    profile: SandboxProfile,
    max_memory_bytes: usize,
) -> Result<(SandboxReport, PlatformGuard), DiamError> {
    if profile == SandboxProfile::Disabled {
        return Ok((
            SandboxReport {
                kind: SandboxKind::Disabled,
                memory_capped: false,
                network_isolated: false,
                filesystem_restricted: false,
            },
            PlatformGuard,
        ));
    }

    let core_lim = RLimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `core_lim` is a valid initialized `RLimit` structure.
    unsafe {
        let _ = setrlimit(RLIMIT_CORE, &raw const core_lim);
    }

    let mut memory_capped = false;
    if max_memory_bytes > 0 {
        let as_lim = RLimit {
            rlim_cur: max_memory_bytes as u64,
            rlim_max: max_memory_bytes as u64,
        };
        // SAFETY: `as_lim` is a valid initialized `RLimit` structure.
        if unsafe { setrlimit(RLIMIT_AS, &raw const as_lim) } == 0 {
            memory_capped = true;
        }
    }

    Ok((
        SandboxReport {
            kind: SandboxKind::MacOsResourceLimit,
            memory_capped,
            network_isolated: false,
            filesystem_restricted: false,
        },
        PlatformGuard,
    ))
}

/// Pins `buf` in physical RAM via POSIX `mlock`.
pub fn lock_memory_macos(buf: &[u8]) -> Result<(), DiamError> {
    if buf.is_empty() {
        return Ok(());
    }
    // SAFETY: `buf.as_ptr()` is valid for `buf.len()` bytes.
    if unsafe { mlock(buf.as_ptr().cast::<c_void>(), buf.len()) } != 0 {
        return Err(DiamError::SandboxError);
    }
    Ok(())
}

/// Unpins `buf` from physical RAM via POSIX `munlock`.
pub fn unlock_memory_macos(buf: &[u8]) -> Result<(), DiamError> {
    if buf.is_empty() {
        return Ok(());
    }
    // SAFETY: `buf.as_ptr()` is valid for `buf.len()` bytes.
    unsafe {
        let _ = munlock(buf.as_ptr().cast::<c_void>(), buf.len());
    }
    Ok(())
}