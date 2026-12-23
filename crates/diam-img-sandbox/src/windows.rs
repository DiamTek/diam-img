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

//! Windows Job Object, dynamic-code mitigation, and `VirtualLock` memory pinning.

#![allow(unsafe_code, clippy::struct_field_names, clippy::borrow_as_ptr)]

use core::ffi::c_void;
use diam_img_core::DiamError;

use crate::{SandboxKind, SandboxProfile, SandboxReport};

const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
const JOB_OBJECT_BASIC_UI_RESTRICTIONS_CLASS: u32 = 4;
const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0008;
const JOB_OBJECT_UILIMIT_ALL: u32 = 0x0000_00FF;
const PROCESS_DYNAMIC_CODE_POLICY: u32 = 2;

#[repr(C)]
struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

#[repr(C)]
struct IoCounters {
    read_operation_count: u64,
    write_operation_count: u64,
    other_operation_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[repr(C)]
struct JobObjectExtendedLimitInformation {
    basic_limit_information: JobObjectBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[repr(C)]
struct JobObjectBasicUiRestrictions {
    ui_restrictions_class: u32,
}

#[repr(C)]
struct ProcessMitigationDynamicCodePolicy {
    flags: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> *mut c_void;
    fn SetInformationJobObject(
        h_job: *mut c_void,
        job_object_information_class: u32,
        lp_job_object_information: *const c_void,
        cb_job_object_information_length: u32,
    ) -> i32;
    fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn CloseHandle(h_object: *mut c_void) -> i32;
    fn SetProcessMitigationPolicy(
        mitigation_policy: u32,
        lp_buffer: *const c_void,
        dw_length: usize,
    ) -> i32;
    fn VirtualLock(lp_address: *const c_void, dw_size: usize) -> i32;
    fn VirtualUnlock(lp_address: *const c_void, dw_size: usize) -> i32;
    fn GetProcessWorkingSetSize(
        h_process: *mut c_void,
        lp_minimum_working_set_size: *mut usize,
        lp_maximum_working_set_size: *mut usize,
    ) -> i32;
    fn SetProcessWorkingSetSize(
        h_process: *mut c_void,
        dw_minimum_working_set_size: usize,
        dw_maximum_working_set_size: usize,
    ) -> i32;
}

/// Active Windows Job Object guard releasing its kernel handle on drop.
pub struct PlatformGuard {
    job_handle: *mut c_void,
}

// SAFETY: A Win32 Job Object HANDLE is process-wide and safe to send across threads for closing.
unsafe impl Send for PlatformGuard {}
// SAFETY: Shared references to `PlatformGuard` do not mutate the underlying handle.
unsafe impl Sync for PlatformGuard {}

impl Drop for PlatformGuard {
    fn drop(&mut self) {
        if !self.job_handle.is_null() {
            // SAFETY: `self.job_handle` was obtained from `CreateJobObjectW` and has not been closed.
            unsafe {
                let _ = CloseHandle(self.job_handle);
            }
            self.job_handle = core::ptr::null_mut();
        }
    }
}

/// Applies Windows Job Object memory/UI restrictions and optional dynamic-code policy.
pub fn apply_windows_sandbox(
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
            PlatformGuard {
                job_handle: core::ptr::null_mut(),
            },
        ));
    }

    // SAFETY: Null pointers request an unnamed private Job Object with default security.
    let job = unsafe { CreateJobObjectW(core::ptr::null(), core::ptr::null()) };
    if job.is_null() {
        return Err(DiamError::SandboxError);
    }

    let mut limit_flags = JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
    if max_memory_bytes > 0 {
        limit_flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    }

    let ext = JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation {
            per_process_user_time_limit: 0,
            per_job_user_time_limit: 0,
            limit_flags,
            minimum_working_set_size: 0,
            maximum_working_set_size: 0,
            active_process_limit: 1,
            affinity: 0,
            priority_class: 0,
            scheduling_class: 0,
        },
        io_info: IoCounters {
            read_operation_count: 0,
            write_operation_count: 0,
            other_operation_count: 0,
            read_transfer_count: 0,
            write_transfer_count: 0,
            other_transfer_count: 0,
        },
        process_memory_limit: max_memory_bytes,
        job_memory_limit: max_memory_bytes,
        peak_process_memory_used: 0,
        peak_job_memory_used: 0,
    };

    // SAFETY: `ext` is stack-allocated with exact `JobObjectExtendedLimitInformation` size.
    let ok_limits = unsafe {
        SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            (&raw const ext).cast::<c_void>(),
            core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
        )
    };
    if ok_limits == 0 {
        // SAFETY: `job` is a valid handle created above.
        unsafe {
            let _ = CloseHandle(job);
        }
        return Err(DiamError::SandboxError);
    }

    let ui = JobObjectBasicUiRestrictions {
        ui_restrictions_class: JOB_OBJECT_UILIMIT_ALL,
    };
    // SAFETY: `ui` is a valid `JobObjectBasicUiRestrictions` struct.
    let ok_ui = unsafe {
        SetInformationJobObject(
            job,
            JOB_OBJECT_BASIC_UI_RESTRICTIONS_CLASS,
            (&raw const ui).cast::<c_void>(),
            core::mem::size_of::<JobObjectBasicUiRestrictions>() as u32,
        )
    };
    if ok_ui == 0 {
        // SAFETY: `job` is a valid handle created above.
        unsafe {
            let _ = CloseHandle(job);
        }
        return Err(DiamError::SandboxError);
    }

    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle to the current process, and `job` is valid.
    let assigned = unsafe { AssignProcessToJobObject(job, GetCurrentProcess()) };
    if assigned == 0 {
        // SAFETY: `job` is valid.
        unsafe {
            let _ = CloseHandle(job);
        }
        return Err(DiamError::SandboxError);
    }

    if profile == SandboxProfile::Strict {
        let acg = ProcessMitigationDynamicCodePolicy { flags: 0x0000_0001 };
        // SAFETY: `acg` is a valid `ProcessMitigationDynamicCodePolicy` struct.
        let ok_acg = unsafe {
            SetProcessMitigationPolicy(
                PROCESS_DYNAMIC_CODE_POLICY,
                (&raw const acg).cast::<c_void>(),
                core::mem::size_of::<ProcessMitigationDynamicCodePolicy>(),
            )
        };
        if ok_acg == 0 {
            // SAFETY: `job` is valid.
            unsafe {
                let _ = CloseHandle(job);
            }
            return Err(DiamError::SandboxError);
        }
    }

    Ok((
        SandboxReport {
            kind: SandboxKind::WindowsJobObject,
            memory_capped: max_memory_bytes > 0,
            network_isolated: false,
            filesystem_restricted: false,
        },
        PlatformGuard { job_handle: job },
    ))
}

/// Pins `buf` in physical RAM via Win32 `VirtualLock`.
pub fn lock_memory_windows(buf: &[u8]) -> Result<(), DiamError> {
    if buf.is_empty() {
        return Ok(());
    }
    // Ensure the process working set can accommodate `buf.len()` before `VirtualLock`.
    let mut min_ws = 0usize;
    let mut max_ws = 0usize;
    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle; pointers are valid stack locals.
    if unsafe { GetProcessWorkingSetSize(GetCurrentProcess(), &mut min_ws, &mut max_ws) } != 0 {
        let needed_min = min_ws.saturating_add(buf.len()).saturating_add(64 * 1024);
        let needed_max = max_ws.max(needed_min.saturating_mul(2));
        // SAFETY: Best-effort working set expansion before `VirtualLock`.
        let _ = unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), needed_min, needed_max) };
    }
    // SAFETY: `buf.as_ptr()` is valid for `buf.len()` readable bytes.
    let ok = unsafe { VirtualLock(buf.as_ptr().cast::<c_void>(), buf.len()) };
    if ok == 0 {
        return Err(DiamError::SandboxError);
    }
    Ok(())
}

/// Unpins `buf` from physical RAM via Win32 `VirtualUnlock`.
pub fn unlock_memory_windows(buf: &[u8]) -> Result<(), DiamError> {
    if buf.is_empty() {
        return Ok(());
    }
    // SAFETY: `buf.as_ptr()` is valid for `buf.len()` readable bytes.
    let _ = unsafe { VirtualUnlock(buf.as_ptr().cast::<c_void>(), buf.len()) };
    Ok(())
}