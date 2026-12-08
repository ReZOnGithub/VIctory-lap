//! The title's waits and signals with a record around each (`LARP_WAKE_TRACE`,
//! `larp_gpu::waketrace`): nothing of this is in the title's way without it.
#![allow(non_snake_case)]

use windows_sys::Win32::Foundation::HANDLE;

use larp_gpu::waketrace::{RELEASE, SET, WAIT, WOKE, event};

use crate::{HleModule, hle_export, runtime};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn RtlCaptureStackBackTrace(skip: u32, count: u32, trace: *mut *mut core::ffi::c_void, hash: *mut u32) -> u16;
}

/// The call's place: the three return addresses above this module's function, as offsets in the
/// title's image (0: outside it), the innermost in the handle's upper half and the two above it in
/// the place word. (The title waits and signals through small functions of its own: the address that
/// called the layer says which of those, the ones above say who.)
#[inline(always)]
fn place(handle: HANDLE) -> (usize, usize) {
    let base = runtime::main_image().unwrap_or(0);
    let mut frames = [std::ptr::null_mut::<core::ffi::c_void>(); 3];
    // SAFETY: a buffer of ours of the length given.
    let got = unsafe { RtlCaptureStackBackTrace(1, 3, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let rva = |i: usize| match frames.get(i).filter(|_| i < got).and_then(|&f| (f as usize).checked_sub(base)) {
        Some(rva) if rva < 0x1000_0000 => rva,
        _ => 0,
    };
    ((handle as usize & 0xffff_ffff) | rva(0) << 32, rva(1) | rva(2) << 32)
}

/// `WaitForSingleObject(handle, ms)`: the return address is on the stack only here.
#[unsafe(naked)]
extern "system" fn WaitForSingleObject(_handle: HANDLE, _ms: u32) -> u32 {
    core::arch::naked_asm!("mov r8, [rsp]", "jmp {from}", from = sym wait_from)
}

extern "system" fn wait_from(handle: HANDLE, ms: u32, _caller: usize) -> u32 {
    let (h, at) = place(handle);
    event(WAIT, h, at);
    // SAFETY: the title's own arguments.
    let result = unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(handle, ms) };
    event(WOKE, h, at);
    result
}

#[unsafe(naked)]
extern "system" fn WaitForSingleObjectEx(_handle: HANDLE, _ms: u32, _alertable: i32) -> u32 {
    core::arch::naked_asm!("mov r9, [rsp]", "jmp {from}", from = sym wait_ex_from)
}

extern "system" fn wait_ex_from(handle: HANDLE, ms: u32, alertable: i32, _caller: usize) -> u32 {
    let (h, at) = place(handle);
    event(WAIT, h, at);
    // SAFETY: the title's own arguments.
    let result = unsafe { windows_sys::Win32::System::Threading::WaitForSingleObjectEx(handle, ms, alertable) };
    event(WOKE, h, at);
    result
}

#[unsafe(naked)]
extern "system" fn ReleaseSemaphore(_handle: HANDLE, _count: i32, _previous: *mut i32) -> i32 {
    core::arch::naked_asm!("mov r9, [rsp]", "jmp {from}", from = sym release_from)
}

extern "system" fn release_from(handle: HANDLE, count: i32, previous: *mut i32, _caller: usize) -> i32 {
    let (h, at) = place(handle);
    event(RELEASE, h, at);
    // SAFETY: the title's own arguments.
    unsafe { windows_sys::Win32::System::Threading::ReleaseSemaphore(handle, count, previous) }
}

#[unsafe(naked)]
extern "system" fn SetEvent(_handle: HANDLE) -> i32 {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym set_from)
}

extern "system" fn set_from(handle: HANDLE, _caller: usize) -> i32 {
    let (h, at) = place(handle);
    event(SET, h, at);
    // SAFETY: the title's own argument.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(handle) }
}

pub(crate) fn module() -> HleModule {
    let exports = if larp_gpu::waketrace::on() {
        vec![
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(ReleaseSemaphore),
            hle_export!(SetEvent),
        ]
    } else {
        Vec::new()
    };
    HleModule { name: "waketrace", dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"], exports }
}
