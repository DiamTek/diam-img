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

//! Cross-platform OS sandboxing and memory-pinning abstraction.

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

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

use diam_img_core::DiamError;

/// Isolation strength requested by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SandboxProfile {
    /// Engages full OS isolation (syscall/filesystem/dynamic-code restrictions and memory cap).
    #[default]
    Strict,
    /// Engages worker-compatible OS memory and UI restrictions while permitting open I/O descriptors.
    Worker,
    /// Disables OS sandbox hooks (for example, inside an already-isolated container or WASM).
    Disabled,
}

/// Active OS sandbox backend selected at compile/runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxKind {
    /// Linux `seccomp-bpf` + `Landlock` + `PR_SET_NO_NEW_PRIVS`.
    LinuxSeccompLandlock,
    /// Linux `seccomp-bpf` + `PR_SET_NO_NEW_PRIVS`.
    LinuxSeccomp,
    /// Linux `PR_SET_NO_NEW_PRIVS` and resource limits only (no syscall filter).
    LinuxNoNewPrivs,
    /// Windows Job Object memory/UI restrictions and optional ACG.
    WindowsJobObject,
    /// macOS `setrlimit` memory and core-dump restrictions.
    MacOsResourceLimit,
    /// WASM / portable software fault isolation fallback.
    PortableFallback,
    /// Sandboxing explicitly disabled.
    Disabled,
}

impl SandboxKind {
    /// Returns a static diagnostic identifier for health endpoints and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LinuxSeccompLandlock => "seccomp+landlock",
            Self::LinuxSeccomp => "seccomp",
            Self::LinuxNoNewPrivs => "no-new-privs",
            Self::WindowsJobObject => "windows-job",
            Self::MacOsResourceLimit => "macos-rlimit",
            Self::PortableFallback => "portable",
            Self::Disabled => "disabled",
        }
    }
}

/// Summary of OS restrictions engaged by [`apply_sandbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxReport {
    /// Active backend kind.
    pub kind: SandboxKind,
    /// Whether an OS process memory limit was enforced.
    pub memory_capped: bool,
    /// Whether network access was restricted by the OS sandbox.
    pub network_isolated: bool,
    /// Whether filesystem access was restricted by the OS sandbox.
    pub filesystem_restricted: bool,
}

/// RAII handle keeping platform sandbox resources alive until dropped.
pub struct SandboxGuard {
    report: SandboxReport,
    #[cfg(target_os = "windows")]
    _inner: windows::PlatformGuard,
    #[cfg(target_os = "linux")]
    _inner: linux::PlatformGuard,
    #[cfg(target_os = "macos")]
    _inner: macos::PlatformGuard,
}

impl SandboxGuard {
    /// Returns the report describing restrictions applied when this guard was created.
    #[must_use]
    pub const fn report(&self) -> SandboxReport {
        self.report
    }
}

/// Engages OS-level sandboxing for the current process or worker thread.
pub fn apply_sandbox(
    profile: SandboxProfile,
    max_memory_bytes: usize,
) -> Result<SandboxGuard, DiamError> {
    #[cfg(target_os = "windows")]
    {
        let (report, inner) = windows::apply_windows_sandbox(profile, max_memory_bytes)?;
        Ok(SandboxGuard {
            report,
            _inner: inner,
        })
    }
    #[cfg(target_os = "linux")]
    {
        let (report, inner) = linux::apply_linux_sandbox(profile, max_memory_bytes)?;
        Ok(SandboxGuard {
            report,
            _inner: inner,
        })
    }
    #[cfg(target_os = "macos")]
    {
        let (report, inner) = macos::apply_macos_sandbox(profile, max_memory_bytes)?;
        Ok(SandboxGuard {
            report,
            _inner: inner,
        })
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = max_memory_bytes;
        let kind = if profile == SandboxProfile::Disabled {
            SandboxKind::Disabled
        } else {
            SandboxKind::PortableFallback
        };
        Ok(SandboxGuard {
            report: SandboxReport {
                kind,
                memory_capped: false,
                network_isolated: false,
                filesystem_restricted: false,
            },
        })
    }
}

/// Locks `buf` in physical RAM (`VirtualLock` on Windows, `mlock` on Unix) so sensitive
/// pixel buffers are not paged to disk swap.
pub fn lock_memory(buf: &[u8]) -> Result<(), DiamError> {
    #[cfg(target_os = "windows")]
    {
        windows::lock_memory_windows(buf)
    }
    #[cfg(target_os = "linux")]
    {
        linux::lock_memory_linux(buf)
    }
    #[cfg(target_os = "macos")]
    {
        return macos::lock_memory_macos(buf);
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = buf;
        Ok(())
    }
}

/// Unlocks previously locked memory pages.
pub fn unlock_memory(buf: &[u8]) -> Result<(), DiamError> {
    #[cfg(target_os = "windows")]
    {
        windows::unlock_memory_windows(buf)
    }
    #[cfg(target_os = "linux")]
    {
        linux::unlock_memory_linux(buf)
    }
    #[cfg(target_os = "macos")]
    {
        return macos::unlock_memory_macos(buf);
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        let _ = buf;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_sandbox_and_memory_lock_round_trip() {
        let guard = apply_sandbox(SandboxProfile::Worker, 512 * 1024 * 1024)
            .expect("worker sandbox initializes");
        assert_ne!(guard.report().kind, SandboxKind::Disabled);

        let buf = [0u8; 4096];
        let _ = lock_memory(&buf);
        let _ = unlock_memory(&buf);
    }
}