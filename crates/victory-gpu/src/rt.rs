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

#[cfg(feature = "diagnostics")]
mod view;

/// Whether the host builds the title's structures: asked for
/// (`VICTORY_RT_NATIVE=1`), with replacement shaders to trace them, on a
/// device with inline ray tracing (tier 1.1).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !asked() {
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

/// Whether host ray tracing is asked for (`VICTORY_RT_NATIVE=1`), whatever
/// the device then allows ([`on`]): for what is laid out before the host is
/// there to ask (a view heap's dynamic slots).
pub(crate) fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_RT_NATIVE").is_some_and(|v| v == "1"))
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
    triangles: Pass,
    copy: Pass,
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
                triangles: pass(TRIANGLES, "triangles' positions copied")?,
                copy: pass(COPY, "an instance array written")?,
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
    holds: Option<Arc<Vec<Held>>>,
    /// A bottom level's: the copy of its triangles' positions in the pool
    /// ([`Pool`]); none where the pool had no room.
    range: Option<Arc<Range>>,
    /// A top level's: its instance array's place among the pool's
    /// ([`ARRAYS`]); none past them.
    array: Option<u32>,
}

// SAFETY: a D3D12 object (free-threaded) and plain data.
unsafe impl Send for Structure {}

/// A bottom level a top level's instances name: its buffer and its copy of
/// positions.
type Held = (ID3D12Resource, Option<Arc<Range>>);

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
static C: [AtomicU64; 29] = [const { AtomicU64::new(0) }; 29];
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
const COPIES_WRITTEN: usize = 26;
const COPY_TRIANGLES: usize = 27;
const POOL_FULL: usize = 28;

/// In an instance array: the instance's bottom level has no copy of its
/// triangles' positions.
const NONE: u32 = u32::MAX;

/// Diagnostics: for each tracing program (its number, [`tracer`]) and
/// structure view of it, the title address last bound and the dispatches
/// with and without a host top level since the last line.
static VIEWS_BOUND: Mutex<BTreeMap<(usize, u8), (u64, u64, u64)>> = Mutex::new(BTreeMap::new());

/// Tracing program `n` bound its structure view `k`, the title's structure
/// at `address`: `found` a host top level.
pub(crate) fn bound_for(n: usize, k: u8, address: u64, found: bool) {
    let mut v = VIEWS_BOUND.lock().unwrap_or_else(|e| e.into_inner());
    let e = v.entry((n, k)).or_insert((0, 0, 0));
    e.0 = address;
    if found {
        e.1 += 1;
    } else {
        e.2 += 1;
    }
}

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

/// Diagnostics: the replaced programs that trace, in the order of their
/// translation.
static TRACERS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The number of the replaced program `hash`, which traces.
pub(crate) fn tracer(hash: &str) -> usize {
    let mut t = TRACERS.lock().unwrap_or_else(|e| e.into_inner());
    match t.iter().position(|h| h == hash) {
        Some(n) => n,
        None => {
            t.push(hash.to_owned());
            t.len() - 1
        }
    }
}

/// Diagnostics (`VICTORY_RT_MISS_CYCLE=<frames>`): whether the rays of the
/// tracing program `n` miss now. The programs take turns of that many
/// frames, with a turn of none between two rounds; each turn is said.
pub(crate) fn missing(n: usize) -> bool {
    static EVERY: OnceLock<u64> = OnceLock::new();
    let every = *EVERY.get_or_init(|| std::env::var("VICTORY_RT_MISS_CYCLE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if every == 0 {
        return false;
    }
    let frame = crate::frame::current();
    let t = TRACERS.lock().unwrap_or_else(|e| e.into_inner());
    let turn = (frame / every) as usize % (t.len() + 1);
    static SAID: AtomicU64 = AtomicU64::new(u64::MAX);
    if SAID.swap(frame / every, Relaxed) != frame / every {
        tracing::info!(frame, until = (frame / every + 1) * every, program = turn.checked_sub(1).and_then(|k| t.get(k)).map_or("none", |h| h.as_str()), "host ray tracing: the rays of one program miss");
    }
    turn == n + 1
}

/// Programs of our own translation that walk a structure, with their
/// dispatches since the last line and the groups of the last one: they have
/// no replacement shader, and the title's structure memory holds nothing.
static WALKERS: Mutex<BTreeMap<String, (u64, [u32; 3])>> = Mutex::new(BTreeMap::new());

/// A dispatch of `groups` of such a program.
pub(crate) fn walker(hash: &str, groups: [u32; 3]) {
    let mut w = WALKERS.lock().unwrap_or_else(|e| e.into_inner());
    match w.get_mut(hash) {
        Some(e) => *e = (e.0 + 1, groups),
        None => {
            w.insert(hash.to_owned(), (1, groups));
        }
    }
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
    named: Vec<Held>,
    /// A top level's instance array: for each instance the place in the
    /// pool of its bottom level's copy of positions, or [`NONE`].
    offsets: Vec<u32>,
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
#[allow(clippy::type_complexity)]
fn instances(at: u64, count: u32) -> Option<(Vec<[u32; 16]>, Vec<Held>, Vec<u32>)> {
    let mut d = vec![[0u32; 16]; count as usize];
    // SAFETY: plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
    if !crate::host::read_into(at as *const u8, bytes) {
        return None;
    }
    let frame = crate::frame::current();
    let m = map();
    let mut named: Vec<Held> = Vec::new();
    let mut offsets = vec![NONE; d.len()];
    let mut last = 0u64;
    for (n, i) in d.iter_mut().enumerate() {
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
                    named.push((s.buffer.clone(), s.range.clone()));
                }
                offsets[n] = s.range.as_ref().map_or(NONE, |r| r.at as u32);
            }
            None => {
                i[12] &= 0x00FF_FFFF;
                i[14] = 0;
                i[15] = 0;
                count_miss();
            }
        }
    }
    Some((d, named, offsets))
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
        map().remove(&dest).map(crate::host::retire);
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
        offsets: Vec::new(),
    };
    if count == 0 {
        return Some(job);
    }
    if job.top {
        let Some((d, named, offsets)) = instances(at, count.min(1 << 20)) else {
            return refuse(R_UNREADABLE);
        };
        job.instances = d;
        job.named = named;
        job.offsets = offsets;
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
    // The bottom levels' copies of their triangles' positions, from what
    // the builds read ([`Pool`]): in its own range again where the structure
    // has one that is large enough, else in a new one; none without room.
    let mut ranges: Vec<Option<Arc<Range>>> = vec![None; jobs.len()];
    // The top levels' instance arrays, each at its place.
    let mut arrays: Vec<Option<u32>> = vec![None; jobs.len()];
    if let Some(pool) = pool() {
        let align = |a: u64| (a & !15, (a & 15) as u32);
        let mut bound = false;
        for (k, job) in jobs.iter().enumerate().filter(|(_, j)| !j.top) {
            let (len, triangles) = copy_len(&job.geometries);
            if triangles == 0 {
                continue;
            }
            let own = map().get(&job.dest).filter(|s| !s.top).and_then(|s| s.range.clone()).filter(|r| r.len >= len);
            let Some(range) = own.or_else(|| pool.take(len)) else {
                count(POOL_FULL);
                continue;
            };
            // SAFETY: an open list; the inputs live while the list holds
            // them (their copies, the call's decode buffer), the pool as
            // long as the process.
            unsafe {
                if !bound {
                    l.list.SetComputeRootSignature(&ready.triangles.root);
                    l.list.SetPipelineState(&ready.triangles.pso);
                    // (They read what shaders wrote earlier on this list.)
                    l.list.ResourceBarrier(&[uav_barrier()]);
                    bound = true;
                }
                let geometries = job.geometries.len() as u32;
                let mut first = 0u32;
                for (g, d) in job.geometries.iter().enumerate() {
                    let triangles = triangles_of(d);
                    let t = d.Anonymous.Triangles;
                    let index_size = match t.IndexFormat {
                        DXGI_FORMAT_R16_UINT => 2,
                        DXGI_FORMAT_R32_UINT => 4,
                        _ => 0,
                    };
                    // (A view nothing reads, where a geometry has no such
                    // buffer: the vertices', or the pool's.)
                    let any = if t.VertexBuffer.StartAddress != 0 { t.VertexBuffer.StartAddress } else { pool.gpu };
                    let (vb, vbias) = align(any);
                    let (ib, ibias) = align(if index_size != 0 && t.IndexBuffer != 0 { t.IndexBuffer } else { any });
                    let (tf, tbias) = align(if t.Transform3x4 != 0 { t.Transform3x4 } else { any });
                    let groups = triangles.div_ceil(64).clamp(1, 65535);
                    let constants = [
                        triangles,
                        first,
                        g as u32,
                        geometries,
                        t.VertexFormat.0 as u32,
                        t.VertexBuffer.StrideInBytes as u32,
                        t.VertexCount,
                        vbias,
                        index_size,
                        ibias,
                        u32::from(t.Transform3x4 != 0),
                        tbias,
                        groups * 64,
                        0,
                        0,
                        0,
                    ];
                    l.list.SetComputeRoot32BitConstants(0, 16, constants.as_ptr().cast(), 0);
                    l.list.SetComputeRootShaderResourceView(1, vb);
                    l.list.SetComputeRootShaderResourceView(2, ib);
                    l.list.SetComputeRootShaderResourceView(3, tf);
                    l.list.SetComputeRootUnorderedAccessView(4, pool.gpu + range.at);
                    l.list.Dispatch(groups, 1, 1);
                    first += triangles;
                }
                C[COPY_TRIANGLES].fetch_add(u64::from(first), Relaxed);
            }
            count(COPIES_WRITTEN);
            ranges[k] = Some(range);
        }
        let mut copying = false;
        for (k, job) in jobs.iter().enumerate().filter(|(_, j)| j.top && j.count > 0) {
            // Its place: the one it has, else the next.
            let place = map().get(&job.dest).filter(|s| s.top).and_then(|s| s.array).or_else(|| pool.array());
            let Some(place) = place else { continue };
            let dwords = (job.offsets.len() as u32).min(ARRAY_DWORDS);
            let Some((gpu, data)) = l.scratch(u64::from(dwords) * 4 + 16) else { continue };
            let pad = (16 - gpu % 16) % 16;
            // SAFETY: `data` maps the bytes asked for, which the list holds
            // until its reset; an open list and live buffers.
            unsafe {
                std::ptr::copy_nonoverlapping(job.offsets.as_ptr().cast::<u8>(), data.add(pad as usize), dwords as usize * 4);
                if !copying {
                    l.list.SetComputeRootSignature(&ready.copy.root);
                    l.list.SetPipelineState(&ready.copy.pso);
                    l.list.ResourceBarrier(&[uav_barrier()]);
                    copying = true;
                }
                let constants = [dwords, 0, 0, 0];
                l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                l.list.SetComputeRootShaderResourceView(1, gpu + pad);
                l.list.SetComputeRootUnorderedAccessView(2, pool.arrays_gpu + u64::from(place) * u64::from(ARRAY_DWORDS) * 4);
                l.list.Dispatch(dwords.div_ceil(64).max(1), 1, 1);
            }
            arrays[k] = Some(place);
        }
        if bound || copying {
            // SAFETY: an open list.
            unsafe { l.list.ResourceBarrier(&[uav_barrier()]) };
            passes = true;
        }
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
                l.keep(&named.0);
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
            map().remove(&job.dest).map(crate::host::retire);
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
                    map().remove(&job.dest).map(crate::host::retire);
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
        let structure = Structure {
            buffer: buffer.clone(),
            gpu,
            room,
            top: job.top,
            updatable: flags & 1 != 0,
            used,
            first,
            holds,
            range: ranges[k].clone(),
            array: arrays[k],
        };
        // What stood there (its buffer, what a top level named, a bottom
        // level's copy of positions): let go once the lists sent before
        // this build have run.
        if let Some(old) = map().insert(job.dest, structure) {
            crate::host::retire(old);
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
    #[cfg(feature = "diagnostics")]
    {
        let built: Vec<(usize, u64)> = builds.iter().map(|b| (b.job, b.gpu)).collect();
        passes |= view::record(l, &l4, &jobs, &built);
    }
    for b in builds {
        drop(b.buffer);
    }
    sweep(frame);
    settle();
    passes
}

/// What a replacement that reads the hit triangle's positions binds beside
/// its structure views (larp's `rt.rs`): per top level an instance array
/// (`u248+k`), a dword an instance, the offset of its bottom level's copy of
/// its triangles' positions in the pool or [`NONE`]; the pool (`u254`); the
/// counters it adds to (`u252`).
///
/// A copy: dword 0 the geometries G, dwords 1 to G the first triangle of
/// each geometry, dword G + 1 the triangles; from byte 4 (G + 2) 36 bytes a
/// triangle, its three vertices' `float3` in the order of the triangle's
/// indices, after the geometry's transform ([`TRIANGLES`] writes it from
/// what the build reads).
struct Pool {
    /// The copies.
    buffer: ID3D12Resource,
    gpu: u64,
    bytes: u64,
    /// The free ranges of `buffer`, in order (first fit).
    free: Mutex<Vec<(u64, u64)>>,
    /// The instance arrays: [`ARRAYS`] places of [`ARRAY_DWORDS`] dwords.
    arrays: ID3D12Resource,
    arrays_gpu: u64,
    /// Places handed out.
    places: std::sync::atomic::AtomicU32,
    /// [`ARRAY_DWORDS`] dwords of [`NONE`] ([`FILL`]): the array of a top
    /// level that has no place.
    none: ID3D12Resource,
    /// The counters: 64 KiB the replacements add to, never read.
    counts: ID3D12Resource,
}

// SAFETY: D3D12 objects, free-threaded, and plain data behind a lock.
unsafe impl Send for Pool {}
// SAFETY: as above.
unsafe impl Sync for Pool {}

/// Instances an instance array has dwords for; a top level's instances past
/// them have no entry (a replacement reads only at an index a hit gives:
/// none such is committed in a house or a street).
const ARRAY_DWORDS: u32 = 1 << 17;
/// Top levels with an instance array of their own.
const ARRAYS: u32 = 16;
/// Dwords of the array that names no copy.
const NO_COPIES: u32 = ARRAY_DWORDS;

/// The frame the array that names no copy was filled in (0: not yet).
static FILLED: AtomicU64 = AtomicU64::new(0);

/// A range of the pool, free again when nothing holds it.
struct Range {
    at: u64,
    len: u64,
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(pool) = pool() {
            pool.give(self.at, self.len);
        }
    }
}

impl Pool {
    /// `len` bytes of the pool (on 16), the first that fit.
    fn take(&self, len: u64) -> Option<Arc<Range>> {
        let len = len.next_multiple_of(16);
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let i = free.iter().position(|r| r.1 >= len)?;
        let at = free[i].0;
        if free[i].1 == len {
            free.remove(i);
        } else {
            free[i] = (at + len, free[i].1 - len);
        }
        Some(Arc::new(Range { at, len }))
    }

    fn give(&self, at: u64, len: u64) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let i = free.partition_point(|r| r.0 < at);
        free.insert(i, (at, len));
        if i + 1 < free.len() && free[i].0 + free[i].1 == free[i + 1].0 {
            free[i].1 += free[i + 1].1;
            free.remove(i + 1);
        }
        if i > 0 && free[i - 1].0 + free[i - 1].1 == free[i].0 {
            free[i - 1].1 += free[i].1;
            free.remove(i);
        }
    }

    /// The bytes taken.
    fn taken(&self) -> u64 {
        self.bytes - self.free.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|r| r.1).sum::<u64>()
    }

    /// A place for a top level's instance array, while there are any.
    fn array(&self) -> Option<u32> {
        let n = self.places.fetch_add(1, Relaxed);
        (n < ARRAYS).then_some(n)
    }
}

fn stub() -> Option<&'static Pool> {
    pool()
}

/// The pool: `VICTORY_RT_POSITIONS_MB` megabytes of the card's memory (256
/// unless set, 16 to 2048).
fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let mb = std::env::var("VICTORY_RT_POSITIONS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256);
        let bytes = mb.clamp(16, 2048) << 20;
        let unordered = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let buffer = buffer(bytes, unordered, "the pool of triangles' positions")?;
        let arrays = buffer_of(u64::from(ARRAYS) * u64::from(ARRAY_DWORDS) * 4, unordered, "the top levels' instance arrays")?;
        // SAFETY: live buffers.
        let (gpu, arrays_gpu) = unsafe { (buffer.GetGPUVirtualAddress(), arrays.GetGPUVirtualAddress()) };
        Some(Pool {
            buffer,
            gpu,
            bytes,
            free: Mutex::new(vec![(0, bytes)]),
            arrays,
            arrays_gpu,
            places: std::sync::atomic::AtomicU32::new(0),
            none: buffer_of(u64::from(NO_COPIES) * 4, unordered, "the instance array that names no copy")?,
            counts: buffer_of(64 << 10, unordered, "the replacements' counters")?,
        })
    })
    .as_ref()
}

/// [`buffer`] under another name (a field of the same name is in scope where
/// the pool is made).
fn buffer_of(size: u64, state: D3D12_RESOURCE_STATES, what: &str) -> Option<ID3D12Resource> {
    buffer(size, state, what)
}

/// For a dispatch of a replacement that reads positions: the host
/// addresses of the array that names no copy, the pool and the counters;
/// `None` until that array has been filled and the lists sent before that
/// have run.
pub(crate) fn positions() -> Option<[u64; 3]> {
    let filled = FILLED.load(Relaxed);
    if filled == 0 || filled + SETTLE > crate::frame::current() {
        return None;
    }
    let pool = pool()?;
    // SAFETY: live buffers, kept for the process's life.
    Some(unsafe { [pool.none.GetGPUVirtualAddress(), pool.gpu, pool.counts.GetGPUVirtualAddress()] })
}

/// The host address of the instance array of the top level the title's
/// structure view at `address` names, if it has one.
pub(crate) fn instance_array(address: u64) -> Option<u64> {
    let place = map().get(&address).filter(|s| s.top).and_then(|s| s.array)?;
    Some(pool()?.arrays_gpu + u64::from(place) * u64::from(ARRAY_DWORDS) * 4)
}

/// The triangles of a geometry as the host builds it (D3D12's primitive
/// indices run below it).
fn triangles_of(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: triangle descriptions (`geometry` makes only those).
    let t = unsafe { d.Anonymous.Triangles };
    if t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0 {
        0
    } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

/// The bytes of a copy of `geometries`, and their triangles.
fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let triangles: u64 = geometries.iter().map(|g| u64::from(triangles_of(g))).sum();
    (4 * (geometries.len() as u64 + 2) + 36 * triangles, triangles)
}

/// A bottom level's copy of its triangles' positions, one geometry a
/// dispatch, from the inputs its build reads (larp's pass, `rt.rs`
/// `TRIANGLES`): vertices at `vbias` bytes into t0 (stride, count, the DXGI
/// format the build takes), indices at `ibias` into t1 (2 or 4 bytes; 0:
/// none, the vertices in threes), the Transform3x4 at `tbias` into t2 (when
/// `transform`), into u0 from the range's start. A vertex is decoded as
/// D3D12 reads it. Thread 0 writes the geometry's dword of the header; the
/// threads step by `threads`.
const TRIANGLES: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0)"
cbuffer C : register(b0) {
    uint triangles; uint first; uint geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint unused0; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
uint byte_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }
uint half_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xFFFFu; }
float unorm16(uint h) { return float(h) / 65535.0; }
float snorm16(uint h) { return max(float(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float unorm8(uint b) { return float(b) / 255.0; }
float snorm8(uint b) { return max(float(asint(b << 24u) >> 24) / 127.0, -1.0); }
float3 vertex(uint v) {
    uint a = vbias + stride * min(v, vertices - 1u);
    if (format == 6u) return asfloat(vb.Load3(a));
    if (format == 10u) return f16tof32(uint3(half_at(a), half_at(a + 2u), half_at(a + 4u)));
    if (format == 34u) return float3(f16tof32(uint2(half_at(a), half_at(a + 2u))), 0.0);
    if (format == 13u) return float3(snorm16(half_at(a)), snorm16(half_at(a + 2u)), snorm16(half_at(a + 4u)));
    if (format == 37u) return float3(snorm16(half_at(a)), snorm16(half_at(a + 2u)), 0.0);
    if (format == 11u) return float3(unorm16(half_at(a)), unorm16(half_at(a + 2u)), unorm16(half_at(a + 4u)));
    if (format == 35u) return float3(unorm16(half_at(a)), unorm16(half_at(a + 2u)), 0.0);
    if (format == 24u) {
        uint w = vb.Load(a);
        return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0;
    }
    if (format == 28u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), unorm8(byte_at(a + 2u)));
    if (format == 31u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), snorm8(byte_at(a + 2u)));
    if (format == 49u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), 0.0);
    if (format == 51u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), 0.0);
    return float3(0.0, 0.0, 0.0);
}
uint index_of(uint k) {
    if (index_size == 0u) return k;
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        return (ib.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xFFFFu;
    }
    return ib.Load(ibias + 4u * k);
}
float3 placed(float3 p) {
    if (transform == 0u) return p;
    float4 r0 = asfloat(tf.Load4(tbias));
    float4 r1 = asfloat(tf.Load4(tbias + 16u));
    float4 r2 = asfloat(tf.Load4(tbias + 32u));
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    uint area = 4u * (geometries + 2u);
    for (uint t = id.x; t < triangles; t += threads) {
        float3 p0 = placed(vertex(index_of(3u * t)));
        float3 p1 = placed(vertex(index_of(3u * t + 1u)));
        float3 p2 = placed(vertex(index_of(3u * t + 2u)));
        uint at = area + 36u * (first + t);
        outb.Store3(at, asuint(p0));
        outb.Store3(at + 12u, asuint(p1));
        outb.Store3(at + 24u, asuint(p2));
    }
}
"#;

/// `count` dwords from the start of t0 to the start of u0 (an instance
/// array, from the list's upload memory).
const COPY: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"
cbuffer C : register(b0) { uint count; uint unused0; uint unused1; uint unused2; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer outb : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < count) outb.Store(4u * id.x, src.Load(4u * id.x));
}
"#;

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
            gone.push(s.clone());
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
         structures ({tops} top levels) in {} MB; structure views bound for dispatches: {:.0} with a host top level, {:.0} without; {:.0} top-level builds past their buffer's room, {:.0} title slots made to show a top level; copies of positions: {:.0} written ({:.0} triangles), {:.0} without room in the pool, {} of {} MB of the pool taken",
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
        s(COPIES_WRITTEN),
        s(COPY_TRIANGLES),
        s(POOL_FULL),
        pool().map_or(0, |p| p.taken() >> 20),
        pool().map_or(0, |p| p.bytes >> 20),
    );
    let _ = c[COPIED];
    let walkers: Vec<String> = {
        let mut w = WALKERS.lock().unwrap_or_else(|e| e.into_inner());
        let said = w.iter().filter(|(_, e)| e.0 > 0).map(|(h, e)| format!("{h} {:.0} ({}x{}x{})", e.0 as f64 / secs, e.1[0], e.1[1], e.1[2])).collect();
        w.values_mut().for_each(|e| e.0 = 0);
        said
    };
    {
        let names = TRACERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut v = VIEWS_BOUND.lock().unwrap_or_else(|e| e.into_inner());
        let said: Vec<String> = v
            .iter()
            .map(|(&(n, k), &(address, with, without))| {
                format!("{}/{k} {address:#x} {with}+{without}", names.get(n).map_or("?", |h| &h[..8]))
            })
            .collect();
        v.values_mut().for_each(|e| (e.1, e.2) = (0, 0));
        if !said.is_empty() {
            tracing::info!("host ray tracing: structure views by program/view: title address, dispatches with + without a host top level: {}", said.join(", "));
        }
    }
    if !walkers.is_empty() {
        tracing::info!("host ray tracing: dispatches a second of programs that walk a structure with no replacement shader: {}", walkers.join(", "));
    }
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
