//! Host ray-tracing structures: the title's calls into the console's
//! structure builder (`XboxBvhBuilder.dll`: build, rehydrate, copy;
//! `victory-hle` `modules/bvh.rs` hands them here) answered with D3D12
//! acceleration structures the card builds, for the replacement shaders that
//! trace them with ray queries (`crate::shader_replace`, the `.views`
//! files).
//!
//! After larp's `larp-gpu/src/rt.rs` (gamingwithhomie/larp,
//! GPL-3.0-or-later): the layouts of the title's descriptions, the formats
//! the builder takes and the two decoding passes ([`DECODE`], [`POSITIONS`])
//! are its reading of the console's builder. What is not larp's way: larp
//! builds each structure in the title's own structure memory, which it makes
//! the card's (it answers the title's size asks with the host's and replaces
//! the title's allocator of that memory); here a structure lies in a buffer
//! of ours and is found by the title's address ([`MAP`]), so the title keeps
//! its sizes and its memory, in which nothing is written.
//!
//! - A bottom level is built from the vertex and index buffers its
//!   geometries name, read in their host copies (`crate::shadow`) on the
//!   title's list, where the title's call stands: what shaders wrote before
//!   it on that list (skinned positions) is what the build reads. The
//!   console's packed indices (format 53) and quantised positions (vertex
//!   format 16) are decoded first, by a pass each.
//! - A top level is built from the title's instance descriptions as they
//!   are at the call, each bottom level's title address replaced by its host
//!   structure's.
//! - An update (the title's refits, source and destination the same) is an
//!   update in place of the host structure.
//! - A copy makes the destination name the source's host structure.
//!
//! Not done: the title's asks for compacted sizes are not answered (as
//! while the builder is off), and nothing tells when the title frees a
//! structure: one that no top level named for [`IDLE_FRAMES`] frames is let
//! go.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::HostList;

/// Whether the host builds the title's structures: asked for
/// (`VICTORY_RT_NATIVE=1`), with replacement shaders to trace them, on a
/// device with inline ray tracing (tier 1.1).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var_os("VICTORY_RT_NATIVE").is_some_and(|v| v == "1") {
            return false;
        }
        if !crate::descriptor::host::larp_heap() {
            tracing::info!("host ray tracing: off, the replacement shaders need a view heap of 1,000,000 views");
            return false;
        }
        let ready = ready().is_some();
        tracing::info!("host ray tracing: {}", if ready { "on: the title's structures are built by the card" } else { "off" });
        ready
    })
}

/// A compute pass of ours.
struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// What the builds need of the device.
struct Ready {
    device: ID3D12Device5,
    decode: Pass,
    positions: Pass,
    fill: Pass,
}

// SAFETY: D3D12 objects, free-threaded.
unsafe impl Send for Ready {}
// SAFETY: as above.
unsafe impl Sync for Ready {}

fn ready() -> Option<&'static Ready> {
    static READY: OnceLock<Option<Ready>> = OnceLock::new();
    READY
        .get_or_init(|| {
            let host = crate::host::host()?;
            let device: ID3D12Device5 = host.device.cast().ok()?;
            let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            // SAFETY: the feature query writes the structure of the given size.
            unsafe {
                device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32).ok()?;
            }
            if o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
                tracing::info!(tier = o5.RaytracingTier.0, "host ray tracing: the device has no inline ray tracing");
                return None;
            }
            let pass = |source: &str, what: &str| -> Option<Pass> {
                let code = crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
                // SAFETY: the code lives through the calls; the root
                // signature is inside it.
                unsafe {
                    let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).ok()?;
                    let pso: ID3D12PipelineState = device
                        .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            pRootSignature: std::mem::transmute_copy(&root),
                            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                            ..Default::default()
                        })
                        .ok()?;
                    crate::host::name(&pso, || format!("victory: host ray tracing, {what}"));
                    Some(Pass { root, pso })
                }
            };
            Some(Ready {
                decode: pass(DECODE, "packed indices decoded")?,
                positions: pass(POSITIONS, "quantised positions decoded")?,
                fill: pass(FILL, "the instance array that names no copy")?,
                device,
            })
        })
        .as_ref()
}

/// A host structure.
#[derive(Clone)]
struct Structure {
    buffer: ID3D12Resource,
    gpu: u64,
    /// The bytes of `buffer`.
    room: u64,
    top: bool,
    /// Built with `ALLOW_UPDATE`.
    updatable: bool,
    /// The frame it was last built or updated in, or named by a top level's
    /// instances.
    used: Arc<AtomicU64>,
    /// The frame its buffer was first built in.
    first: u64,
    /// A top level's: the bottom levels its instances name, as it was last
    /// built. They live as long as it stands as that: the map may let go of
    /// one (rebuilt elsewhere, or idle: [`sweep`]) while a top level built
    /// before still names it, and tracing that top level reads it.
    holds: Option<Arc<Vec<ID3D12Resource>>>,
}

// SAFETY: a D3D12 object (free-threaded) and plain data.
unsafe impl Send for Structure {}

/// The host structures, by the title's address of each.
static MAP: Mutex<BTreeMap<u64, Structure>> = Mutex::new(BTreeMap::new());

fn map() -> std::sync::MutexGuard<'static, BTreeMap<u64, Structure>> {
    MAP.lock().unwrap_or_else(|e| e.into_inner())
}

/// Frames after which a structure nothing built, updated or named is let go.
const IDLE_FRAMES: u64 = 900;

/// The bytes of a top level's buffer: it is never made again, so that a
/// title slot that shows it ([`shown`]) shows it for good. Room for some
/// 100,000 instances; a build that needs more is not made.
const TOP_ROOM: u64 = 16 << 20;

/// Frames from a top level's first build to its being shown in the title's
/// slots: the lists sent before that build have run by then.
const SETTLE: u64 = 4;

/// A title slot whose view names a structure the host had not built when
/// the slot was made: the host heap, the slot, the title's record and its
/// key, the structure's address.
struct Slot {
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    address: u64,
}

static SLOTS: Mutex<Vec<Slot>> = Mutex::new(Vec::new());

/// The host top level a title slot's view of the structure at `address`
/// shows: one built [`SETTLE`] frames ago or more.
pub(crate) fn shown(address: u64) -> Option<(ID3D12Resource, u64)> {
    let frame = crate::frame::current();
    map().get(&address).filter(|s| s.top && s.first + SETTLE <= frame).map(|s| (s.buffer.clone(), s.gpu))
}

/// Title slot `index` of host heap `heap` was made from the record at
/// `handle` (its `key`), a view of the structure at `address`: made again
/// when the host has that structure, if it shows none yet.
pub(crate) fn slot_shows(heap: usize, index: u32, handle: u64, key: u64, address: u64) {
    if shown(address).is_some() {
        return;
    }
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    slots.retain(|s| (s.heap, s.index) != (heap, index));
    if slots.len() < 4096 {
        slots.push(Slot { heap, index, handle, key, address });
    }
}

/// Makes the title slots again whose structure the host has built since
/// ([`slot_shows`]).
fn settle() {
    let ready: Vec<Slot> = {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if slots.is_empty() {
            return;
        }
        let (ready, wait): (Vec<Slot>, Vec<Slot>) = std::mem::take(&mut *slots).into_iter().partition(|s| shown(s.address).is_some());
        *slots = wait;
        ready
    };
    for s in ready {
        // SAFETY: a title's view heap's host heap, which lives as long as
        // the title's heap does (the title keeps its view heap).
        let heap = unsafe { &*(s.heap as *const crate::descriptor::host::HostHeap) };
        heap.remake_structure(s.index, s.handle, s.key);
        count(SLOTS_SHOWN);
    }
}

/// Counters since the last line ([`log`]).
static C: [AtomicU64; 26] = [const { AtomicU64::new(0) }; 26];
const BUILD_CALLS: usize = 0;
const REHYDRATE_CALLS: usize = 1;
const COPY_CALLS: usize = 2;
const BOTTOMS: usize = 3;
const UPDATES: usize = 4;
const TOPS: usize = 5;
const INSTANCES: usize = 6;
const INSTANCES_MISSED: usize = 7;
const DECODED: usize = 8;
const QUANTISED: usize = 9;
const NO_LIST: usize = 10;
const NO_BUFFER: usize = 11;
const LET_GO: usize = 12;
const R_UNREADABLE: usize = 13;
const R_LAYOUT: usize = 14;
const R_PROCEDURAL: usize = 15;
const R_VERTEX_FORMAT: usize = 16;
const R_INDEX_FORMAT: usize = 17;
const R_ALIGNMENT: usize = 18;
const R_NO_COPY: usize = 19;
const R_HEADER: usize = 20;
const UPDATE_WITHOUT: usize = 21;
const COPIED: usize = 22;
const COPY_WITHOUT: usize = 23;
const TOP_TOO_LARGE: usize = 24;
const SLOTS_SHOWN: usize = 25;

/// Structure views bound for dispatches since the last line: with a host
/// top level, and without one (a null structure).
static BOUND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A structure view was bound for a dispatch: `found` a host top level.
pub(crate) fn bound(found: bool) {
    BOUND[usize::from(!found)].fetch_add(1, Relaxed);
}

fn count(i: usize) {
    C[i].fetch_add(1, Relaxed);
}

/// Reads a `T` of title memory.
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

/// One structure of a call, as the host builds it.
struct Job {
    dest: u64,
    top: bool,
    flags: u32,
    count: u32,
    geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// Packed index buffers to decode: geometry, host address on 16 bytes
    /// and the bias from it, triangles, corner swap.
    decodes: Vec<(usize, (u64, u64), u32, bool)>,
    /// Quantised positions to decode: geometry, host address of the header
    /// on 16 bytes and the bias, vertices, stride.
    positions: Vec<(usize, (u64, u64), u32, u32)>,
    /// Each geometry's 3x4 transform as read at the call.
    transforms: Vec<(usize, [u32; 12])>,
    /// A top level's instance descriptions as read at the call, the bottom
    /// levels' addresses the host's ([`instances`]).
    instances: Vec<[u32; 16]>,
    /// What the instances name, kept while the list may run.
    named: Vec<ID3D12Resource>,
}

// SAFETY: plain data and D3D12 objects; the geometry descriptions hold
// addresses, no pointers of ours.
unsafe impl Send for Job {}

/// Host copies the jobs being made read, with the title range: brought up
/// to date on the list the jobs are recorded on.
type Copies = Vec<(Arc<crate::shadow::Shadow>, u64, u64)>;

/// The component bytes of a vertex format the host builds from, `None` for
/// others.
fn component(format: u32) -> Option<u64> {
    match format {
        6 | 16 | 24 => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// Bytes of vertex format 16's header before the vertex buffer.
const HEADER: u64 = 32;

/// The bytes of an index buffer in the console's packed format (format 53)
/// at `ib`: a 12-byte header whose first dword's low 17 bits count 16-byte
/// block records after it, then a dword per triangle (the second header
/// dword counts them), then 16-bit indices, which a block record places at
/// up to 2 x 0x1FFFF bytes and a triangle's dword up to 254 bytes further.
/// 0 if the header cannot be read.
fn packed_indices(ib: u64) -> u64 {
    let (Some(d0), Some(d1)) = (read::<u32>(ib), read::<u32>(ib + 4)) else {
        return 0;
    };
    let blocks = u64::from(d0 & 0x1FFFF);
    let triangles = 12 + 16 * blocks;
    let indices = triangles + 4 * u64::from(d1);
    let mut furthest = 0u64;
    let mut records = vec![0u8; (blocks.min(4096) * 16) as usize];
    if !records.is_empty() && crate::host::read_into((ib + 12) as *const u8, &mut records) {
        for r in records.chunks_exact(16) {
            let x = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
            let y = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
            furthest = furthest.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xFFFF)));
        }
    } else {
        furthest = 0x1FFFF;
    }
    indices + 2 * furthest + 256 + 4
}

/// The 56-byte geometry description at `g` (type, flags, transform, index
/// format, vertex format, index count, vertex count, index buffer, vertex
/// buffer, stride) in host form, into `job`.
fn geometry(g: u64, job: &mut Job, copies: &mut Copies) -> Result<(), usize> {
    let r = |at: u64| read::<u32>(at).ok_or(R_UNREADABLE);
    let r64 = |at: u64| read::<u64>(at).ok_or(R_UNREADABLE);
    if r(g)? != 0 {
        return Err(R_PROCEDURAL);
    }
    let flags = r(g + 4)?;
    let transform = r64(g + 8)?;
    let (index_format, vertex_format) = (r(g + 16)?, r(g + 20)?);
    let (indices, vertices) = (r(g + 24)?, r(g + 28)?);
    let (ib, vb) = (r64(g + 32)?, r64(g + 40)?);
    let stride_word = r64(g + 48)?;
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2
    // of a packed index buffer's triangles.
    let stride = stride_word & 0x7FFF;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format).ok_or(R_VERTEX_FORMAT)?;
    if vertices > 0 && stride % comp != 0 {
        return Err(R_ALIGNMENT);
    }
    let mut copy_of = |at: u64, len: u64| -> Result<u64, usize> {
        let c = crate::shadow::find(at, len).ok_or(R_NO_COPY)?;
        if c.in_place() || c.left(at) < len {
            return Err(R_NO_COPY);
        }
        let gpu = c.gpu(at);
        copies.push((c, at, len));
        Ok(gpu)
    };
    let index = job.geometries.len();
    if transform != 0 {
        job.transforms.push((index, read::<[u32; 12]>(transform).ok_or(R_UNREADABLE)?));
    }
    let quantised = vertex_format == 16;
    let vertex_gpu = if vertices > 0 {
        let len = u64::from(vertices - 1) * stride + vertex_bytes(vertex_format);
        if quantised {
            let header = vb.checked_sub(HEADER).ok_or(R_HEADER)?;
            read::<[u32; 8]>(header).ok_or(R_HEADER)?;
            let gpu = copy_of(header, HEADER + len)?;
            if gpu % comp != 0 {
                return Err(R_ALIGNMENT);
            }
            job.positions.push((index, (gpu & !15, gpu & 15), vertices, stride as u32));
            0
        } else {
            let gpu = copy_of(vb, len)?;
            if gpu % comp != 0 {
                return Err(R_ALIGNMENT);
            }
            gpu
        }
    } else {
        0
    };
    let (index_host, count_host, index_gpu) = match index_format {
        0 => (DXGI_FORMAT_UNKNOWN, indices, 0),
        57 | 42 => {
            let size = if index_format == 57 { 2 } else { 4 };
            let gpu = copy_of(ib, u64::from(indices) * size)?;
            if gpu % size != 0 {
                return Err(R_ALIGNMENT);
            }
            (DXGI_FORMAT(index_format as i32), indices, gpu)
        }
        53 => {
            let len = packed_indices(ib);
            if len == 0 {
                return Err(R_UNREADABLE);
            }
            let gpu = copy_of(ib, len)?;
            if gpu % 4 != 0 {
                return Err(R_ALIGNMENT);
            }
            job.decodes.push((index, (gpu & !15, gpu & 15), indices / 3, swap));
            (DXGI_FORMAT_R16_UINT, indices / 3 * 3, 0)
        }
        _ => return Err(R_INDEX_FORMAT),
    };
    // What the build reads: the decoded positions of format 16, else the
    // title's vertices.
    let (vertex_host, stride_host) =
        if quantised { (DXGI_FORMAT_R32G32B32_FLOAT, 12) } else { (DXGI_FORMAT(vertex_format as i32), stride) };
    job.geometries.push(D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: index_host,
                VertexFormat: vertex_host,
                IndexCount: count_host,
                VertexCount: vertices,
                IndexBuffer: index_gpu,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertex_gpu, StrideInBytes: stride_host },
            },
        },
    });
    Ok(())
}

/// A top level's `count` instance descriptions at `at` (64 bytes each, the
/// bottom level's title address at +56) as read now, with that address the
/// host structure's and the flags byte cut to D3D12's four; an instance
/// whose bottom level has no host structure gets mask 0 and none (it keeps
/// its place: instance indices do not move). The structures named, to keep.
fn instances(at: u64, count: u32) -> Option<(Vec<[u32; 16]>, Vec<ID3D12Resource>)> {
    let mut d = vec![[0u32; 16]; count as usize];
    // SAFETY: plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
    if !crate::host::read_into(at as *const u8, bytes) {
        return None;
    }
    let frame = crate::frame::current();
    let m = map();
    let mut named: Vec<ID3D12Resource> = Vec::new();
    let mut last = 0u64;
    for i in &mut d {
        // Of the flags byte only the four D3D12 instance flags: the title's
        // can hold 0xC0.
        i[13] &= 0x0FFF_FFFF;
        let blas = u64::from(i[14]) | u64::from(i[15]) << 32;
        if blas == 0 {
            continue;
        }
        C[INSTANCES].fetch_add(1, Relaxed);
        match m.get(&blas).filter(|s| !s.top) {
            Some(s) => {
                i[14] = s.gpu as u32;
                i[15] = (s.gpu >> 32) as u32;
                s.used.store(frame, Relaxed);
                // (Instances of one mesh come on end.)
                if s.gpu != last {
                    last = s.gpu;
                    named.push(s.buffer.clone());
                }
            }
            None => {
                i[12] &= 0x00FF_FFFF;
                i[14] = 0;
                i[15] = 0;
                count_miss();
            }
        }
    }
    Some((d, named))
}

fn count_miss() {
    C[INSTANCES_MISSED].fetch_add(1, Relaxed);
}

/// The host form of the D3D12 inputs at `inputs` (type, flags, count,
/// layout, pointer) for a structure at `dest`; `None` (counted by why) when
/// refused, and the structure then loses any host structure it had.
fn job(dest: u64, inputs: u64, copies: &mut Copies) -> Option<Job> {
    let refuse = |why: usize| -> Option<Job> {
        count(why);
        map().remove(&dest).map(|s| crate::host::retire(s.buffer));
        None
    };
    let (Some(kind), Some(flags), Some(count), Some(layout), Some(at)) =
        (read::<u32>(inputs), read::<u32>(inputs + 4), read::<u32>(inputs + 8), read::<u32>(inputs + 12), read::<u64>(inputs + 16))
    else {
        return refuse(R_UNREADABLE);
    };
    if count > 0 && layout != 0 {
        return refuse(R_LAYOUT);
    }
    let mut job = Job {
        dest,
        top: kind == 0,
        flags: flags & 0x3F,
        count,
        geometries: Vec::new(),
        decodes: Vec::new(),
        positions: Vec::new(),
        transforms: Vec::new(),
        instances: Vec::new(),
        named: Vec::new(),
    };
    if count == 0 {
        return Some(job);
    }
    if job.top {
        let Some((d, named)) = instances(at, count.min(1 << 20)) else {
            return refuse(R_UNREADABLE);
        };
        job.instances = d;
        job.named = named;
        return Some(job);
    }
    let mut read = Vec::new();
    for i in 0..u64::from(count.min(1 << 16)) {
        if let Err(why) = geometry(at + i * 56, &mut job, &mut read) {
            return refuse(why);
        }
    }
    copies.extend(read);
    Some(job)
}

/// In place of the builder's `BuildRaytracingAccelerationStructureBatched2X(
/// list, count, descs)`: 80-byte descriptions, the destination first, the
/// D3D12 inputs at +8.
pub fn built(list: usize, count: u32, descs: *const u8) {
    if !on() {
        return;
    }
    count_calls(BUILD_CALLS);
    let mut copies = Vec::new();
    let mut jobs = Vec::new();
    for i in 0..u64::from(count.min(4096)) {
        let d = descs as u64 + i * 80;
        let Some(dest) = read::<u64>(d).filter(|&a| a != 0) else { continue };
        if let Some(job) = job(dest, d + 8, &mut copies) {
            jobs.push(job);
        }
    }
    record(list, jobs, copies);
}

/// In place of the builder's `RehydrateRaytracingAccelerationStructureBatched2X(
/// list, count, descs, cpu)`: 48-byte descriptions; full builds from the
/// descriptions' inputs (the prebuilt console structure is not read).
pub fn rehydrated(list: usize, count: u32, descs: *const u8) {
    if !on() {
        return;
    }
    count_calls(REHYDRATE_CALLS);
    let mut copies = Vec::new();
    let mut jobs = Vec::new();
    for i in 0..u64::from(count.min(4096)) {
        let d = descs as u64 + i * 48;
        let Some(dest) = read::<u64>(d).filter(|&a| a != 0) else { continue };
        if let Some(mut job) = job(dest, d + 8, &mut copies) {
            job.flags &= !0x20;
            jobs.push(job);
        }
    }
    record(list, jobs, copies);
}

/// In place of the builder's `CopyRaytracingAccelerationStructure(list,
/// dest, source, mode)` (the title compacts with it): the destination names
/// the source's host structure.
pub fn copied(dest: u64, source: u64) {
    if !on() {
        return;
    }
    count_calls(COPY_CALLS);
    let mut m = map();
    match m.get(&source).cloned() {
        Some(s) => {
            count(COPIED);
            s.used.store(crate::frame::current(), Relaxed);
            m.insert(dest, s);
        }
        None => count(COPY_WITHOUT),
    }
}

fn count_calls(i: usize) {
    count(i);
    log();
}

/// A buffer of ours of `size` bytes with unordered access, in `state`.
fn buffer(size: u64, state: D3D12_RESOURCE_STATES, what: &str) -> Option<ID3D12Resource> {
    let device = &ready()?.device;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation; out pointer ours.
    let result = unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            state,
            None,
            &mut made,
        )
    };
    if result.is_err() || made.is_none() {
        count(NO_BUFFER);
        return None;
    }
    let made = made?;
    crate::host::name(&made, || format!("victory: host ray tracing, {what}"));
    Some(made)
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

/// The bytes [`DECODE`] writes for `triangles` triangles, on 256 bytes: 12
/// a pair.
fn decoded_indices(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// Records `jobs` on the host list of the title's list `list`, at the place
/// of the title's call.
fn record(list: usize, jobs: Vec<Job>, copies: Copies) {
    if jobs.is_empty() {
        return;
    }
    let ran = crate::list::external(
        list as crate::object::This,
        Box::new(move |l| {
            for (copy, at, len) in &copies {
                copy.refresh(l, *at, *len);
            }
            record_jobs(l, jobs)
        }),
    );
    if !ran {
        count(NO_LIST);
    }
}

/// [`record`] on the host list `l`; whether a pass of ours ran (the list's
/// compute state is then ours).
fn record_jobs(l: &HostList, mut jobs: Vec<Job>) -> bool {
    let Some(ready) = ready() else { return false };
    let Ok(l4) = l.list.cast::<ID3D12GraphicsCommandList4>() else { return false };
    let frame = crate::frame::current();
    let mut passes = false;
    // Once: the instance array that names no copy is filled ([`positions`]).
    if let Some(stub) = stub()
        && FILLED.compare_exchange(0, frame.max(1), Relaxed, Relaxed).is_ok()
    {
        // SAFETY: an open list and a live buffer of ours, in unordered access.
        unsafe {
            l.list.SetComputeRootSignature(&ready.fill.root);
            l.list.SetPipelineState(&ready.fill.pso);
            let constants = [NO_COPIES, 0, 0, 0];
            l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list.SetComputeRootUnorderedAccessView(1, stub.none.GetGPUVirtualAddress());
            l.list.Dispatch(NO_COPIES.div_ceil(64), 1, 1);
            l.list.ResourceBarrier(&[uav_barrier()]);
        }
        l.keep(&stub.none);
        passes = true;
    }
    // The transforms, 48 bytes each in the list's upload memory, on 16 bytes.
    let transforms: usize = jobs.iter().map(|j| j.transforms.len()).sum();
    if transforms > 0 {
        let Some((gpu, data)) = l.scratch(48 * transforms as u64 + 16) else {
            count(NO_BUFFER);
            return false;
        };
        let pad = (16 - gpu % 16) % 16;
        let mut at = pad;
        for job in &mut jobs {
            for &(g, bytes) in &job.transforms {
                // SAFETY: `data` maps the bytes asked for, which the list
                // holds until its reset; `at + 48` stays inside them.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<u8>(), data.add(at as usize), 48) };
                job.geometries[g].Anonymous.Triangles.Transform3x4 = gpu + at;
                at += 48;
            }
        }
    }
    // Decoded indices and positions (12 bytes a vertex): one buffer for the
    // call.
    let decoded: u64 = jobs
        .iter()
        .flat_map(|j| {
            let indices = j.decodes.iter().map(|d| decoded_indices(d.2));
            indices.chain(j.positions.iter().map(|p| (u64::from(p.2) * 12).next_multiple_of(256)))
        })
        .sum();
    if decoded > 0 {
        let Some(out) = buffer(decoded, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "decoded inputs") else {
            return false;
        };
        // SAFETY: a live buffer.
        let base = unsafe { out.GetGPUVirtualAddress() };
        let mut at = 0u64;
        // SAFETY: an open list, live buffers (the copies are held by the
        // list from their refresh on, `out` below).
        unsafe {
            if jobs.iter().any(|j| !j.decodes.is_empty()) {
                l.list.SetComputeRootSignature(&ready.decode.root);
                l.list.SetPipelineState(&ready.decode.pso);
            }
            for job in &mut jobs {
                for &(g, (source, bias), triangles, swap) in &job.decodes {
                    let constants = [triangles, u32::from(swap), bias as u32, 0];
                    l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    l.list.SetComputeRootShaderResourceView(1, source);
                    l.list.SetComputeRootUnorderedAccessView(2, base + at);
                    l.list.Dispatch(triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                    job.geometries[g].Anonymous.Triangles.IndexBuffer = base + at;
                    at += decoded_indices(triangles);
                    count(DECODED);
                }
            }
            if jobs.iter().any(|j| !j.positions.is_empty()) {
                l.list.SetComputeRootSignature(&ready.positions.root);
                l.list.SetPipelineState(&ready.positions.pso);
            }
            for job in &mut jobs {
                for &(g, (source, bias), vertices, stride) in &job.positions {
                    let constants = [vertices, stride, bias as u32, 0];
                    l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    l.list.SetComputeRootShaderResourceView(1, source);
                    l.list.SetComputeRootUnorderedAccessView(2, base + at);
                    l.list.Dispatch(vertices.div_ceil(64).max(1), 1, 1);
                    job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = base + at;
                    at += (u64::from(vertices) * 12).next_multiple_of(256);
                    count(QUANTISED);
                }
            }
            l.list.ResourceBarrier(&[
                uav_barrier(),
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::transmute_copy(&out),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                },
            ]);
        }
        l.keep(&out);
        passes = true;
    }
    // The builds: each one's sizes, its structure's buffer (the one there
    // where it has the room, an update's always), its scratch.
    struct Build {
        job: usize,
        buffer: ID3D12Resource,
        gpu: u64,
        update: bool,
        scratch: u64,
        instances: u64,
    }
    let mut builds: Vec<Build> = Vec::new();
    let mut scratch_len = 0u64;
    for (k, job) in jobs.iter().enumerate() {
        let instances = if job.top && job.count > 0 {
            let bytes = job.instances.len() as u64 * 64;
            let Some((gpu, data)) = l.scratch(bytes + 16) else {
                count(NO_BUFFER);
                continue;
            };
            let pad = (16 - gpu % 16) % 16;
            // SAFETY: `data` maps `bytes + 16` bytes of upload memory the
            // list holds until its reset.
            unsafe { std::ptr::copy_nonoverlapping(job.instances.as_ptr().cast::<u8>(), data.add(pad as usize), bytes as usize) };
            for named in &job.named {
                l.keep(named);
            }
            gpu + pad
        } else {
            0
        };
        let standing = map().get(&job.dest).filter(|s| s.top == job.top).cloned();
        let mut flags = job.flags;
        if flags & 0x20 != 0 && !standing.as_ref().is_some_and(|s| s.updatable) {
            count(UPDATE_WITHOUT);
            flags &= !0x20;
        }
        let update = flags & 0x20 != 0;
        let inputs = host_inputs(job.top, flags, job.count, &job.geometries, instances);
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs whose descriptions live through the call.
        unsafe { ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        if info.ResultDataMaxSizeInBytes == 0 {
            // (Nothing to build: no host structure.)
            map().remove(&job.dest).map(|s| crate::host::retire(s.buffer));
            continue;
        }
        let (buffer, gpu, room, used, first) = match standing {
            Some(s) if update || s.room >= info.ResultDataMaxSizeInBytes => (s.buffer, s.gpu, s.room, s.used, s.first),
            // (A top level keeps its buffer: [`TOP_ROOM`].)
            Some(_) if job.top => {
                count(TOP_TOO_LARGE);
                continue;
            }
            _ => {
                let room = if job.top {
                    TOP_ROOM.max(info.ResultDataMaxSizeInBytes.next_multiple_of(64 << 10))
                } else {
                    (info.ResultDataMaxSizeInBytes + info.ResultDataMaxSizeInBytes / 64).next_multiple_of(64 << 10)
                };
                let Some(b) = buffer(room, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, "a structure") else {
                    map().remove(&job.dest).map(|s| crate::host::retire(s.buffer));
                    continue;
                };
                // SAFETY: a live buffer.
                let gpu = unsafe { b.GetGPUVirtualAddress() };
                (b, gpu, room, Arc::new(AtomicU64::new(frame)), frame)
            }
        };
        used.store(frame, Relaxed);
        l.keep(&buffer);
        let need = if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
        let scratch = scratch_len;
        scratch_len += need.max(1).next_multiple_of(256);
        let holds = job.top.then(|| Arc::new(job.named.clone()));
        let structure = Structure { buffer: buffer.clone(), gpu, room, top: job.top, updatable: flags & 1 != 0, used, first, holds };
        if let Some(old) = map().insert(job.dest, structure) {
            // What the top level named before: let go once the lists sent
            // before this build have run.
            if let Some(holds) = old.holds {
                crate::host::retire(holds);
            }
            if old.gpu != gpu {
                crate::host::retire(old.buffer);
            }
        }
        count(if job.top {
            TOPS
        } else if update {
            UPDATES
        } else {
            BOTTOMS
        });
        builds.push(Build { job: k, buffer, gpu, update, scratch, instances });
    }
    if builds.is_empty() {
        return passes;
    }
    let Some(scratch) = buffer(scratch_len, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "scratch") else {
        let mut m = map();
        for b in &builds {
            m.remove(&jobs[b.job].dest);
        }
        return passes;
    };
    // SAFETY: a live buffer.
    let base = unsafe { scratch.GetGPUVirtualAddress() };
    // SAFETY: an open list; the structures, scratch and inputs live while
    // the list holds them; the geometry descriptions live through the calls.
    unsafe {
        // The builds read what shaders wrote earlier on this list (skinned
        // vertices).
        l4.ResourceBarrier(&[uav_barrier()]);
        for b in &builds {
            let job = &jobs[b.job];
            let flags = if b.update { job.flags } else { job.flags & !0x20 };
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: b.gpu,
                Inputs: host_inputs(job.top, flags, job.count, &job.geometries, b.instances),
                SourceAccelerationStructureData: if b.update { b.gpu } else { 0 },
                ScratchAccelerationStructureData: base + b.scratch,
            };
            l4.BuildRaytracingAccelerationStructure(&desc, None);
        }
        l4.ResourceBarrier(&[uav_barrier()]);
    }
    l.keep(&scratch);
    for b in builds {
        drop(b.buffer);
    }
    sweep(frame);
    settle();
    passes
}

/// What a replacement that reads the hit triangle's positions binds beside
/// its structure views (larp's `rt.rs`: per top level an instance array, a
/// dword an instance, the offset of its bottom level's copy of its
/// triangles' positions in the pool or `0xFFFFFFFF` for none; the pool; the
/// counters it adds to). No copies of positions are kept here: every
/// instance of every top level reads "none", which the replacements take
/// as larp's own "no room for its copy".
struct Stub {
    /// [`NO_COPIES`] dwords of `0xFFFFFFFF` ([`FILL`]).
    none: ID3D12Resource,
    /// The pool: nothing reads it.
    pool: ID3D12Resource,
    /// The counters: 64 KiB the replacements add to, never read.
    counts: ID3D12Resource,
}

// SAFETY: D3D12 objects, free-threaded.
unsafe impl Send for Stub {}
// SAFETY: as above.
unsafe impl Sync for Stub {}

/// Instances the array that names no copy has dwords for.
const NO_COPIES: u32 = 1 << 20;

/// The frame the array was filled in (0: not yet).
static FILLED: AtomicU64 = AtomicU64::new(0);

fn stub() -> Option<&'static Stub> {
    static STUB: OnceLock<Option<Stub>> = OnceLock::new();
    STUB.get_or_init(|| {
        Some(Stub {
            none: buffer(u64::from(NO_COPIES) * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "the instance array that names no copy")?,
            pool: buffer(64 << 10, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "the pool of positions (none kept)")?,
            counts: buffer(64 << 10, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "the replacements' counters")?,
        })
    })
    .as_ref()
}

/// For a dispatch of a replacement that reads positions: the host
/// addresses of the instance array, the pool and the counters; `None`
/// until the array has been filled and the lists sent before that have run.
pub(crate) fn positions() -> Option<[u64; 3]> {
    let filled = FILLED.load(Relaxed);
    if filled == 0 || filled + SETTLE > crate::frame::current() {
        return None;
    }
    let stub = stub()?;
    // SAFETY: live buffers, kept for the process's life.
    Some(unsafe { [stub.none.GetGPUVirtualAddress(), stub.pool.GetGPUVirtualAddress(), stub.counts.GetGPUVirtualAddress()] })
}

/// `count` dwords of `0xFFFFFFFF` from the start of u0.
const FILL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer C : register(b0) { uint count; uint unused0; uint unused1; uint unused2; };
RWByteAddressBuffer outb : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < count) outb.Store(4u * id.x, 0xFFFFFFFFu);
}
"#;

/// D3D12 inputs of a structure: `count` instances at `instances` for a top
/// level, `geometries` for a bottom level.
fn host_inputs(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: if top {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
        },
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
        NumDescs: if top { count } else { geometries.len() as u32 },
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: if top {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances }
        } else {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() }
        },
    }
}

/// Lets go of the structures nothing built, updated or named for
/// [`IDLE_FRAMES`] frames (nothing says when the title frees one), every 256
/// frames.
fn sweep(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let last = LAST.load(Relaxed);
    if frame < last + 256 || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let mut gone = Vec::new();
    map().retain(|_, s| {
        // (A top level stays: title slots may show it.)
        let keep = s.top || s.used.load(Relaxed) + IDLE_FRAMES >= frame;
        if !keep {
            gone.push(s.buffer.clone());
        }
        keep
    });
    C[LET_GO].fetch_add(gone.len() as u64, Relaxed);
    for b in gone {
        crate::host::retire(b);
    }
}

/// The host top level the title's structure view at `address` names: its
/// host address for a root view, 0 (a null structure: every ray misses)
/// without one. For a dispatch of a replacement shader that traces it, on
/// `l`, which keeps it.
pub(crate) fn structure(l: &HostList, address: u64) -> u64 {
    if address == 0 {
        return 0;
    }
    let found = map().get(&address).filter(|s| s.top).map(|s| {
        s.used.store(crate::frame::current(), Relaxed);
        (s.buffer.clone(), s.gpu, s.holds.clone())
    });
    match found {
        Some((buffer, gpu, holds)) => {
            l.keep(&buffer);
            // (And what it names, while this list may run.)
            if let Some(holds) = holds {
                // (Held by the list's step until its reset: the step does nothing.)
                l.defer_host(move || {
                    let _ = &holds;
                });
            }
            gpu
        }
        None => 0,
    }
}

/// Every five seconds: what was built.
fn log() {
    static SINCE: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let Ok(mut since) = SINCE.try_lock() else { return };
    let secs = since.get_or_insert_with(std::time::Instant::now).elapsed().as_secs_f64();
    if secs < 5.0 {
        return;
    }
    *since = Some(std::time::Instant::now());
    let c: Vec<u64> = C.iter().map(|c| c.swap(0, Relaxed)).collect();
    let (structures, bytes, tops) = {
        let m = map();
        (m.len(), m.values().map(|s| s.room).sum::<u64>(), m.values().filter(|s| s.top).count())
    };
    let s = |i: usize| c[i] as f64 / secs;
    tracing::info!(
        "host ray tracing, a second: {:.0} build calls, {:.0} rehydrations, {:.0} copies ({:.0} of a structure not there); built: {:.0} bottom \
         levels, {:.0} updates ({:.0} of them full builds: nothing to update), {:.0} top levels with {:.0} instances ({:.0} of them of a \
         bottom level not there); {:.0} packed index buffers and {:.0} quantised vertex buffers decoded; refused: {:.0} unreadable, {:.0} \
         layout, {:.0} procedural, {:.0} vertex format, {:.0} index format, {:.0} alignment, {:.0} no host copy, {:.0} no header; {:.0} \
         calls on a list that records nowhere, {:.0} buffers not made, {:.0} structures let go as idle; there are {structures} host \
         structures ({tops} top levels) in {} MB; structure views bound for dispatches: {:.0} with a host top level, {:.0} without; {:.0} top-level builds past their buffer's room, {:.0} title slots made to show a top level",
        s(BUILD_CALLS),
        s(REHYDRATE_CALLS),
        s(COPY_CALLS),
        s(COPY_WITHOUT),
        s(BOTTOMS),
        s(UPDATES),
        s(UPDATE_WITHOUT),
        s(TOPS),
        s(INSTANCES),
        s(INSTANCES_MISSED),
        s(DECODED),
        s(QUANTISED),
        s(R_UNREADABLE),
        s(R_LAYOUT),
        s(R_PROCEDURAL),
        s(R_VERTEX_FORMAT),
        s(R_INDEX_FORMAT),
        s(R_ALIGNMENT),
        s(R_NO_COPY),
        s(R_HEADER),
        s(NO_LIST),
        s(NO_BUFFER),
        s(LET_GO),
        bytes >> 20,
        BOUND[0].swap(0, Relaxed) as f64 / secs,
        BOUND[1].swap(0, Relaxed) as f64 / secs,
        s(TOP_TOO_LARGE),
        s(SLOTS_SHOWN),
    );
    let _ = c[COPIED];
}

/// The console's packed index buffer (format 53) as 16-bit indices, one
/// pair of triangles a thread (larp's pass, `rt.rs` `DECODE`): at `bias`
/// bytes into t0, a 12-byte header (dword 0 bits 16:0 the block records,
/// dword 1 the triangle dwords), the 16-byte block records, a dword per
/// triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the
/// 16-bit indices; a block's base in indices is its record's dword 0 bit 14
/// << 16 | dword 1 bits 15:0. `swap`: corners 0 and 2 change places.
const DECODE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"
cbuffer C : register(b0) { uint triangles; uint swap; uint bias; uint unused; };
ByteAddressBuffer ib : register(t0);
RWByteAddressBuffer outb : register(u0);
uint u16at(uint o) {
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}
uint3 corners(uint t, uint first, uint words) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    uint tri = ib.Load(bias + first + 4u * t);
    uint2 rec = ib.Load2(bias + 12u + 16u * (tri >> 21));
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = first + 4u * words;
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    return uint3(u16at(at + 2u * (base + c0)), u16at(at + 2u * (base + c1)), u16at(at + 2u * (base + c2)));
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (2u * p >= triangles) return;
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    uint first = 12u + 16u * blocks;
    uint3 a = corners(2u * p, first, words);
    uint3 b = corners(2u * p + 1u, first, words);
    outb.Store3(12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
"#;

/// The console's vertex format 16, a quantised position of 8 bytes, as
/// R32G32B32_FLOAT, one vertex a thread (larp's pass, `rt.rs` `POSITIONS`).
/// [`HEADER`] bytes before the vertex buffer (at `bias` bytes into t0): the
/// offset (3 floats) and a mode dword, then the scale (3 floats). A vertex
/// is two dwords d0, d1 at the stride's step: a = d0 bits 31:8, b = d1 bits
/// 15:0 << 8 | d0 bits 7:0, c = d1 bits 31:16; p = (a, b, c) * scale +
/// offset. The mode orders p's components: 0 (p2, p1, p0), 1 (p1, p2, p0),
/// any other (p0, p1, p2).
const POSITIONS: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"
cbuffer C : register(b0) { uint vertices; uint stride; uint bias; uint unused; };
ByteAddressBuffer vb : register(t0);
RWByteAddressBuffer outb : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    outb.Store3(12u * v, asuint(o));
}
"#;
