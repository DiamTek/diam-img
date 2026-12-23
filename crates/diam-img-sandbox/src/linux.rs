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

//! Linux `PR_SET_NO_NEW_PRIVS`, `seccomp-bpf` syscall filter, `Landlock`, and `mlock`.

#![allow(unsafe_code, clippy::borrow_as_ptr)]

use core::ffi::{c_int, c_long, c_ulong, c_void};
use diam_img_core::DiamError;

use crate::{SandboxKind, SandboxProfile, SandboxReport};

const PR_SET_NO_NEW_PRIVS: c_int = 38;
const SECCOMP_SET_MODE_FILTER: c_ulong = 1;
const SECCOMP_FILTER_FLAG_TSYNC: c_ulong = 1;
#[cfg(target_arch = "x86_64")]
const SYS_SECCOMP: c_long = 317;
#[cfg(target_arch = "aarch64")]
const SYS_SECCOMP: c_long = 277;

const BPF_LD: u16 = 0x00;
const BPF_W: u16 = 0x00;
const BPF_ABS: u16 = 0x20;
const BPF_JMP: u16 = 0x05;
const BPF_JEQ: u16 = 0x10;
const BPF_K: u16 = 0x00;
const BPF_RET: u16 = 0x06;

const SECCOMP_RET_ALLOW: u32 = 0x7FFF_0000;
const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
const BPF_JGE: u16 = 0x30;
const X32_SYSCALL_BIT: u32 = 0x4000_0000;
#[cfg(target_arch = "x86_64")]
const AUDIT_ARCH_CURRENT: u32 = 0xC000_003E;
#[cfg(target_arch = "aarch64")]
const AUDIT_ARCH_CURRENT: u32 = 0xC000_00B7;
const PROLOGUE_LEN: usize = 6;

const RLIMIT_CORE: c_int = 4;
const RLIMIT_AS: c_int = 9;

#[repr(C)]
#[derive(Clone, Copy)]
struct SockFilter {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}

#[repr(C)]
struct SockFprog {
    len: u16,
    filter: *const SockFilter,
}

#[repr(C)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}

#[repr(C)]
struct LandlockRulesetAttr {
    handled_access_fs: u64,
}

#[cfg(target_arch = "x86_64")]
const SYS_LANDLOCK_CREATE_RULESET: c_long = 444;
#[cfg(target_arch = "x86_64")]
const SYS_LANDLOCK_RESTRICT_SELF: c_long = 446;

#[cfg(target_arch = "aarch64")]
const SYS_LANDLOCK_CREATE_RULESET: c_long = 444;
#[cfg(target_arch = "aarch64")]
const SYS_LANDLOCK_RESTRICT_SELF: c_long = 446;

unsafe extern "C" {
    fn prctl(option: c_int, arg2: c_ulong, arg3: c_ulong, arg4: c_ulong, arg5: c_ulong) -> c_int;
    fn setrlimit(resource: c_int, rlim: *const RLimit) -> c_int;
    fn syscall(number: c_long, ...) -> c_long;
    fn close(fd: c_int) -> c_int;
    fn mlock(addr: *const c_void, len: usize) -> c_int;
    fn munlock(addr: *const c_void, len: usize) -> c_int;
}

/// Active Linux sandbox guard.
pub struct PlatformGuard;

#[cfg(target_arch = "x86_64")]
const ALLOWED_SYSCALLS: &[u32] = &[
    0,   // read
    1,   // write
    3,   // close
    5,   // fstat
    9,   // mmap
    10,  // mprotect
    11,  // munmap
    12,  // brk
    15,  // rt_sigreturn
    60,  // exit
    202, // futex
    228, // clock_gettime
    231, // exit_group
    318, // getrandom
    262, // newfstatat
    332, // statx
    149, // mlock
    150, // munlock
    25,  // mremap
    28,  // madvise
    20,  // writev
    14,  // rt_sigprocmask
    131, // sigaltstack
];

#[cfg(target_arch = "aarch64")]
const ALLOWED_SYSCALLS: &[u32] = &[
    57,  // close
    63,  // read
    64,  // write
    80,  // fstat
    93,  // exit
    94,  // exit_group
    98,  // futex
    113, // clock_gettime
    139, // rt_sigreturn
    214, // brk
    215, // munmap
    222, // mmap
    226, // mprotect
    278, // getrandom
    79,  // newfstatat
    291, // statx
    228, // mlock
    229, // munlock
    216, // mremap
    233, // madvise
    66,  // writev
    135, // rt_sigprocmask
    132, // sigaltstack
];

/// Applies `PR_SET_NO_NEW_PRIVS`, `RLIMIT_CORE = 0`, optional `Landlock`, and `seccomp-bpf`.
pub fn apply_linux_sandbox(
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

    // SAFETY: `PR_SET_NO_NEW_PRIVS` requires no pointer arguments.
    if unsafe { prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        return Err(DiamError::SandboxError);
    }

    // Attempt Landlock filesystem restriction (zero paths allowed) when strict.
    let mut fs_restricted = false;
    if profile == SandboxProfile::Strict {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let attr = LandlockRulesetAttr {
                handled_access_fs: 0x1FFF,
            };
            // SAFETY: `attr` points to a valid `LandlockRulesetAttr` with matching size.
            let fd = unsafe {
                syscall(
                    SYS_LANDLOCK_CREATE_RULESET,
                    &raw const attr,
                    core::mem::size_of::<LandlockRulesetAttr>(),
                    0u32,
                )
            } as c_int;
            if fd >= 0 {
                // SAFETY: `fd` is a valid Landlock ruleset file descriptor.
                if unsafe { syscall(SYS_LANDLOCK_RESTRICT_SELF, fd, 0u32) } == 0 {
                    fs_restricted = true;
                }
                // SAFETY: `fd` is open and owned locally.
                unsafe {
                    let _ = close(fd);
                }
            }
        }
    }

    // Apply seccomp-bpf syscall filter in Strict profile.
    let mut seccomp_installed = false;
    if profile == SandboxProfile::Strict {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut filters = [SockFilter {
                code: 0,
                jt: 0,
                jf: 0,
                k: 0,
            }; 64];
            let count = ALLOWED_SYSCALLS.len();
            if PROLOGUE_LEN + count + 2 > filters.len() {
                return Err(DiamError::SandboxError);
            }
            let kill = SockFilter {
                code: BPF_RET | BPF_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_KILL_PROCESS,
            };
            // Reject foreign architectures: load seccomp_data.arch (offset 4).
            filters[0] = SockFilter {
                code: BPF_LD | BPF_W | BPF_ABS,
                jt: 0,
                jf: 0,
                k: 4,
            };
            filters[1] = SockFilter {
                code: BPF_JMP | BPF_JEQ | BPF_K,
                jt: 1,
                jf: 0,
                k: AUDIT_ARCH_CURRENT,
            };
            filters[2] = kill;
            // Load seccomp_data.nr (offset 0) and reject x32-style syscall numbers.
            filters[3] = SockFilter {
                code: BPF_LD | BPF_W | BPF_ABS,
                jt: 0,
                jf: 0,
                k: 0,
            };
            filters[4] = SockFilter {
                code: BPF_JMP | BPF_JGE | BPF_K,
                jt: 0,
                jf: 1,
                k: X32_SYSCALL_BIT,
            };
            filters[5] = kill;
            for (idx, &nr) in ALLOWED_SYSCALLS.iter().enumerate() {
                let jump_to_allow = (count - idx) as u8;
                if let Some(slot) = filters.get_mut(PROLOGUE_LEN + idx) {
                    *slot = SockFilter {
                        code: BPF_JMP | BPF_JEQ | BPF_K,
                        jt: jump_to_allow,
                        jf: 0,
                        k: nr,
                    };
                }
            }
            if let Some(slot) = filters.get_mut(PROLOGUE_LEN + count) {
                *slot = kill;
            }
            if let Some(slot) = filters.get_mut(PROLOGUE_LEN + 1 + count) {
                *slot = SockFilter {
                    code: BPF_RET | BPF_K,
                    jt: 0,
                    jf: 0,
                    k: SECCOMP_RET_ALLOW,
                };
            }

            let prog = SockFprog {
                len: (PROLOGUE_LEN + 2 + count) as u16,
                filter: filters.as_ptr(),
            };
            // SAFETY: `prog` points to a valid BPF program with valid length and instructions.
            if unsafe {
                syscall(
                    SYS_SECCOMP,
                    SECCOMP_SET_MODE_FILTER,
                    SECCOMP_FILTER_FLAG_TSYNC,
                    (&raw const prog) as c_ulong,
                )
            } != 0
            {
                return Err(DiamError::SandboxError);
            }
            seccomp_installed = true;
        }
    }

    Ok((
        SandboxReport {
            kind: match (seccomp_installed, fs_restricted) {
                (true, true) => SandboxKind::LinuxSeccompLandlock,
                (true, false) => SandboxKind::LinuxSeccomp,
                (false, _) => SandboxKind::LinuxNoNewPrivs,
            },
            memory_capped,
            network_isolated: seccomp_installed,
            filesystem_restricted: fs_restricted,
        },
        PlatformGuard,
    ))
}

/// Pins `buf` in physical RAM via POSIX `mlock`.
pub fn lock_memory_linux(buf: &[u8]) -> Result<(), DiamError> {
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
pub fn unlock_memory_linux(buf: &[u8]) -> Result<(), DiamError> {
    if buf.is_empty() {
        return Ok(());
    }
    // SAFETY: `buf.as_ptr()` is valid for `buf.len()` bytes.
    unsafe {
        let _ = munlock(buf.as_ptr().cast::<c_void>(), buf.len());
    }
    Ok(())
}