//! The console's ray-tracing structure builder, `XboxBvhBuilder.dll`: a
//! library that ships with the title and runs as it is.
//!
//! The title hands it a list and the structures to build, and the library
//! records the build on that list: compute dispatches, stage after stage.
//! Its stages run here only with `VICTORY_BVH_BUILDER=1`
//! (`victory_gpu::pipeline`, "all or none"); without it every one of those
//! dispatches is dropped when the list is translated, 1,000 to 2,600 of
//! them a frame inside a house (run au1). The library had recorded them all
//! the same, on the title's threads, and the threads that translate lists
//! had gone through their state. So while the builder is off the calls that
//! record builds do nothing here: the structures are as unwritten as before.
//! (`VICTORY_BVH_CALLS=1`: they go to the library as they did.)
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::{HleExport, HleModule};

const BUILD: &CStr = c"?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const COPY: &CStr = c"?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
const REHYDRATE: &CStr = c"?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";

/// Calls and structures since the last line: builds, copies, rehydrations.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// Whether the calls go to the library: the builder is asked for, or
/// `VICTORY_BVH_CALLS=1`.
fn passed() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = victory_gpu::switched("VICTORY_BVH_CALLS") {
        return on;
    }
    static PASSED: OnceLock<bool> = OnceLock::new();
    *PASSED.get_or_init(|| {
        let is = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
        is("VICTORY_BVH_BUILDER") || is("VICTORY_BVH_CALLS")
    })
}

/// The library's own function of that name (0: not found, and then the call
/// does nothing whatever is asked).
fn real(name: &'static CStr, slot: &'static OnceLock<usize>) -> usize {
    *slot.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        // SAFETY: the library as it is loaded with the title, and a
        // NUL-terminated name.
        let found = crate::runtime::image_named("xboxbvhbuilder.dll")
            .and_then(|base| unsafe { GetProcAddress(base as _, name.as_ptr().cast()) });
        let address = found.map_or(0, |f| f as usize);
        if address == 0 {
            tracing::warn!(name = %name.to_string_lossy(), "the ray-tracing structure builder's function was not found: calls of it do nothing");
        }
        address
    })
}

/// Counts a call, and says every five seconds what was called.
fn count(kind: usize, structures: u64, left_out: bool) {
    COUNTS[kind * 2].fetch_add(1, Relaxed);
    COUNTS[kind * 2 + 1].fetch_add(structures, Relaxed);
    if left_out {
        LEFT_OUT.fetch_add(1, Relaxed);
    }
    static SINCE: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Ok(mut since) = SINCE.try_lock() else { return };
    let secs = since.get_or_insert_with(std::time::Instant::now).elapsed().as_secs_f64();
    if secs >= 5.0 {
        *since = Some(std::time::Instant::now());
        let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / secs).collect();
        tracing::info!(
            "ray-tracing structure builder, a second: {:.0} build calls for {:.0} structures, {:.0} copies, {:.0} rehydration calls for {:.0}; {:.0} of the calls did nothing here (the builder is off; VICTORY_BVH_CALLS=1: they go to the library)",
            c[0],
            c[1],
            c[2],
            c[4],
            c[5],
            LEFT_OUT.swap(0, Relaxed) as f64 / secs
        );
    }
}

extern "system" fn build(this: *mut c_void, list: *mut c_void, structures: u32, descs: *const c_void) {
    static REAL: OnceLock<usize> = OnceLock::new();
    let real = real(BUILD, &REAL);
    let passed = passed() && real != 0;
    count(0, u64::from(structures), !passed);
    // Diagnostics (`VICTORY_RT_PREP_CENSUS=1`): the vertex buffers of what
    // is to be built, for the census of the dispatches that fill them. A
    // description is 80 bytes (the fourth word: its geometries; the low half
    // of the third: how many), a geometry 56 (vertex count in the high half
    // of its fourth word, the vertex buffer its sixth, the stride its
    // seventh); run e32.
    #[cfg(feature = "diagnostics")]
    if !descs.is_null() && victory_gpu::rt_census_on() {
        let mut ranges = Vec::new();
        for i in 0..structures.min(4096) as usize {
            let mut desc = [0u64; 10];
            if !victory_gpu::read_title(descs as usize + i * 80, bytemuck_bytes(&mut desc)) {
                break;
            }
            let (geometries, n) = (desc[3] as usize, (desc[2] & 0xffff_ffff).min(64) as usize);
            for g in 0..n {
                let mut geometry = [0u64; 7];
                if geometries == 0 || !victory_gpu::read_title(geometries + g * 56, bytemuck_bytes(&mut geometry)) {
                    break;
                }
                ranges.push((geometry[5], (geometry[3] >> 32) * geometry[6].min(256)));
            }
        }
        victory_gpu::rt_inputs_note(&ranges);
    }
    // Diagnostics (`VICTORY_BVH_DESCS=1`): the first words of what a few
    // build calls were handed.
    #[cfg(feature = "diagnostics")]
    {
        static LEFT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
        if LEFT.load(Relaxed) == -1 {
            LEFT.store(if std::env::var_os("VICTORY_BVH_DESCS").is_some() { 400 } else { 0 }, Relaxed);
        }
        // (Not the first calls: those of a world that stands.)
        if !descs.is_null() && LEFT.load(Relaxed) > 0 && LEFT.fetch_sub(1, Relaxed) <= 12 {
            let mut words = [0u64; 24];
            if victory_gpu::read_title(descs as usize, bytemuck_bytes(&mut words)) {
                let mut text = format!("build call for {structures} structures, descs at {descs:p}: {words:x?}");
                // (Whatever looks like a pointer into the PC's own memory is followed once.)
                for w in words {
                    if (0x1_0000_0000..0x7fff_0000_0000).contains(&w) && w % 8 == 0 {
                        let mut more = [0u64; 12];
                        if victory_gpu::read_title(w as usize, bytemuck_bytes(&mut more)) {
                            use std::fmt::Write;
                            let _ = write!(text, " | at {w:#x}: {more:x?}");
                        }
                    }
                }
                tracing::info!("{text}");
            }
        }
    }
    if passed {
        // SAFETY: the library's own function, with the title's arguments.
        let f: extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void) = unsafe { std::mem::transmute(real) };
        f(this, list, structures, descs);
    } else if !descs.is_null() {
        // The host's own structures (`victory_gpu::rt`, where it is on).
        victory_gpu::rt::built(list as usize, structures, descs.cast());
    }
}

extern "system" fn copy(this: *mut c_void, list: *mut c_void, to: u64, from: u64, mode: i32) {
    static REAL: OnceLock<usize> = OnceLock::new();
    let real = real(COPY, &REAL);
    let passed = passed() && real != 0;
    count(1, 1, !passed);
    if passed {
        // SAFETY: as in `build`.
        let f: extern "system" fn(*mut c_void, *mut c_void, u64, u64, i32) = unsafe { std::mem::transmute(real) };
        f(this, list, to, from, mode);
    } else {
        victory_gpu::rt::copied(to, from);
    }
}

extern "system" fn rehydrate(this: *mut c_void, list: *mut c_void, structures: u32, descs: *const c_void, sizes: *const u64) -> i32 {
    static REAL: OnceLock<usize> = OnceLock::new();
    let real = real(REHYDRATE, &REAL);
    let passed = passed() && real != 0;
    count(2, u64::from(structures), !passed);
    if passed {
        // SAFETY: as in `build`.
        let f: extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const u64) -> i32 = unsafe { std::mem::transmute(real) };
        return f(this, list, structures, descs, sizes);
    }
    if !descs.is_null() {
        victory_gpu::rt::rehydrated(list as usize, structures, descs.cast());
    }
    0
}

/// The bytes of `words`.
#[cfg(feature = "diagnostics")]
fn bytemuck_bytes(words: &mut [u64]) -> &mut [u8] {
    // SAFETY: plain words, read as bytes.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), words.len() * 8) }
}

fn name(name: &'static CStr) -> &'static str {
    name.to_str().unwrap_or_default()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "bvh",
        dlls: &["xboxbvhbuilder.dll"],
        exports: vec![
            HleExport { name: name(BUILD), address: build as *const () as usize },
            HleExport { name: name(COPY), address: copy as *const () as usize },
            HleExport { name: name(REHYDRATE), address: rehydrate as *const () as usize },
        ],
    }
}
