//! The longest recording task's host calls, made by a second thread.
//!
//! One task of the title's ends the frame: its ordered passes, some 1,400 binds on one thread, 18
//! of a frame's 24 milliseconds at the house. A quarter of that is inside the host: the D3D12
//! runtime and the card driver recording what the layer asks of the host list (4.9 of 18.7 ms in
//! one profile). Those calls return nothing the layer reads, and a host list may be recorded
//! from any thread, one at a time. So a host list is handed to the layer behind a proxy: an
//! object with the list's interface whose methods, while the thread that calls them is marked as
//! running such a task ([`task`]), write the call into a ring that a companion thread reads and
//! makes on the list, in the order written. The task's thread goes on with the layer's own work
//! meanwhile.
//!
//! The render thread is marked too, through a frame's phases: as it hands the tasks' lists on it
//! opens, writes and closes a list of barriers for each, between the last task's end and the
//! frame's (0.95 +-0.23 ms a frame at the house's heavy view, word against word). And a marked
//! thread leaves the copies of the transient pages it announces to its relay ([`job`]).
//!
//! What keeps this the list it was:
//! - Every method the proxy does not write down is made as before, on the caller's thread, once
//!   the ring is empty (and the caller's own ring, whichever list it wrote for): the queries of
//!   interfaces, everything with a result, and whatever is rare. So is every call from a thread
//!   that is not marked. `Close` and `Reset` are written down, their result taken to be success
//!   and looked at by the relay's thread (0.88 +-0.17 ms at the heavy view).
//! - Memory an argument points at is copied into the ring with the call (viewports, rectangles,
//!   barrier groups and their barriers, constants); objects are named by their pointers, which
//!   the layer keeps alive until the list is reset, as the host asks of whoever records.
//! - Whoever needs the list itself gets it with the ring empty: a submission ([`real_list`]),
//!   the scaler's libraries ([`real_raw`]).
//! - When the task ends, the ring is emptied and its lists go back to plain calls, so the thread
//!   that hands the lists on finds them as it always did.
//!
//! `LARP_LIST_RELAY=0`: no proxies, the lists as the host made them.

use std::cell::{Cell, UnsafeCell};
use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The methods of `ID3D12GraphicsCommandList7`.
const SLOTS: usize = size_of::<ID3D12GraphicsCommandList7_Vtbl>() / size_of::<usize>();
const _: () = assert!(SLOTS == 81);

macro_rules! slot {
    ($method:ident) => {
        offset_of!(ID3D12GraphicsCommandList_Vtbl, $method) / size_of::<usize>()
    };
    ($table:ident, $method:ident) => {
        offset_of!($table, $method) / size_of::<usize>()
    };
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_LIST_RELAY").is_none_or(|v| v != "0"))
}

/// A host list as the layer holds it.
#[repr(C)]
struct Proxy {
    table: *const Table,
    /// The list, one reference of which is the proxy's.
    real: *mut c_void,
    refs: AtomicU32,
    /// The relay its calls are written to now, if any.
    relay: AtomicPtr<Relay>,
}

#[repr(C)]
struct Table([*const c_void; SLOTS]);
// SAFETY: function addresses, never written.
unsafe impl Sync for Table {}

type Call7 = unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, u64, u64, u64) -> u64;
type Call11 = unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;

/// Method `slot` of the host list `real`.
///
/// # Safety
/// `real` is a live `ID3D12GraphicsCommandList7`.
unsafe fn method(real: *mut c_void, slot: usize) -> *const c_void {
    // SAFETY: by the contract: an interface pointer is a pointer to its table of `SLOTS` methods.
    unsafe { *(*real.cast::<*const *const c_void>()).add(slot) }
}

impl Proxy {
    /// The ring this proxy's calls are in is emptied: the list is the caller's to call.
    fn settle(&self) {
        let relay = self.relay.load(Ordering::Acquire);
        if !relay.is_null() {
            // SAFETY: a relay is a static.
            unsafe { (*relay).drain() };
        }
        // What the calling thread wrote for its other lists is made first too: a list's
        // `Reset` takes an allocator whose list before must be closed by then.
        let mine = MINE.get();
        if !mine.is_null() && mine != relay.cast_const() {
            // SAFETY: as above.
            unsafe { (*mine).drain() };
        }
    }

    /// The relay the calling thread writes this list's calls to, if it is marked: the list
    /// joins it at its first call from such a thread.
    fn relaying(&self) -> Option<&'static Relay> {
        let mine = MINE.get();
        let at = self.relay.load(Ordering::Acquire);
        if !mine.is_null() && at.cast_const() == mine {
            // SAFETY: a relay is a static.
            return Some(unsafe { &*mine });
        }
        if !at.is_null() {
            // SAFETY: as above.
            unsafe { (*at).drain() };
        }
        if mine.is_null() {
            return None;
        }
        // SAFETY: as above.
        let mine = unsafe { &*mine };
        self.relay.store(std::ptr::from_ref(mine).cast_mut(), Ordering::Release);
        mine.lists.lock().unwrap_or_else(|e| e.into_inner()).push(std::ptr::from_ref(self) as usize);
        Some(mine)
    }

    /// The call made here, with the ring empty.
    ///
    /// # Safety
    /// `slot` is a method of at most six arguments besides the list, none a floating-point value.
    unsafe fn direct(&self, slot: usize, a: [u64; 6]) -> u64 {
        // SAFETY: by the contract; the host's method reads the arguments it has.
        unsafe {
            let call: Call7 = std::mem::transmute(method(self.real, slot));
            call(self.real, a[0], a[1], a[2], a[3], a[4], a[5], 0)
        }
    }
}

/// A method the proxy does not write down: made on the list by the caller, once the ring is
/// empty. (Eleven arguments, as many as any method has; none of these takes a floating-point
/// value, [`clear_depth`] and [`depth_bounds`] do.)
unsafe extern "system" fn forward<const S: usize>(
    this: *mut Proxy,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
    i: u64,
    j: u64,
    k: u64,
) -> u64 {
    // SAFETY: the host's method with the caller's arguments; a proxy lives while it is called.
    unsafe {
        let p = &*this;
        p.settle();
        let call: Call11 = std::mem::transmute(method(p.real, S));
        call(p.real, a, b, c, d, e, f, g, h, i, j, k)
    }
}

unsafe extern "system" fn clear_depth(this: *mut Proxy, view: u64, flags: u32, depth: f32, stencil: u8, count: u32, rects: *const c_void) {
    type Call = unsafe extern "system" fn(*mut c_void, u64, u32, f32, u8, u32, *const c_void);
    // SAFETY: as `forward`.
    unsafe {
        let p = &*this;
        p.settle();
        let call: Call = std::mem::transmute(method(p.real, slot!(ClearDepthStencilView)));
        call(p.real, view, flags, depth, stencil, count, rects);
    }
}

unsafe extern "system" fn depth_bounds(this: *mut Proxy, min: f32, max: f32) {
    type Call = unsafe extern "system" fn(*mut c_void, f32, f32);
    // SAFETY: as `forward`.
    unsafe {
        let p = &*this;
        p.settle();
        let call: Call = std::mem::transmute(method(p.real, slot!(ID3D12GraphicsCommandList1_Vtbl, OMSetDepthBounds)));
        call(p.real, min, max);
    }
}

/// The interfaces a proxy answers for itself: the list's own and their bases.
const OURS: [GUID; 12] = [
    IUnknown::IID,
    ID3D12Object::IID,
    ID3D12DeviceChild::IID,
    ID3D12CommandList::IID,
    ID3D12GraphicsCommandList::IID,
    ID3D12GraphicsCommandList1::IID,
    ID3D12GraphicsCommandList2::IID,
    ID3D12GraphicsCommandList3::IID,
    ID3D12GraphicsCommandList4::IID,
    ID3D12GraphicsCommandList5::IID,
    ID3D12GraphicsCommandList6::IID,
    ID3D12GraphicsCommandList7::IID,
];

unsafe extern "system" fn query(this: *mut Proxy, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: the caller's pointers, as `QueryInterface` has them.
    unsafe {
        let p = &*this;
        if !iid.is_null() && !out.is_null() && OURS.contains(&*iid) {
            p.refs.fetch_add(1, Ordering::AcqRel);
            *out = this.cast();
            return HRESULT(0);
        }
        p.settle();
        let call: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(method(p.real, 0));
        call(p.real, iid, out)
    }
}

unsafe extern "system" fn add_ref(this: *mut Proxy) -> u32 {
    // SAFETY: a live proxy.
    unsafe { (*this).refs.fetch_add(1, Ordering::AcqRel) + 1 }
}

unsafe extern "system" fn release(this: *mut Proxy) -> u32 {
    // SAFETY: a live proxy; at its last reference the ring holds none of its calls any more, no
    // relay names it, and the list's reference is given back.
    unsafe {
        let left = (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let p = Box::from_raw(this);
            p.settle();
            let relay = p.relay.load(Ordering::Acquire);
            if !relay.is_null() {
                (*relay).lists.lock().unwrap_or_else(|e| e.into_inner()).retain(|&l| l != this as usize);
            }
            let call: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(method(p.real, 2));
            call(p.real);
        }
        left
    }
}

/// A method of `N` arguments, none a pointer to memory the call reads: written down.
unsafe extern "system" fn plain<const S: usize, const N: usize>(this: *mut Proxy, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    // SAFETY: a live proxy; the method has `N` arguments of integer class.
    unsafe {
        let p = &*this;
        let args = [a, b, c, d, e, f];
        match p.relaying() {
            Some(relay) => {
                relay.write(p.real, S, &args[..N], &[]);
                0
            }
            None => p.direct(S, args),
        }
    }
}

/// `Close` and `Reset`, written down like the rest for a marked thread: their result is taken to
/// be success there, and the relay's thread says so in the log if it was not (a list that
/// failed to close or to open is as lost either way; nothing recovers from it).
unsafe extern "system" fn opened_or_closed<const S: usize, const N: usize>(this: *mut Proxy, a: u64, b: u64) -> u64 {
    // SAFETY: a live proxy; `Close()` and `Reset(allocator, state)`.
    unsafe {
        let p = &*this;
        if study_sync_ends() {
            p.settle();
            return p.direct(S, [a, b, 0, 0, 0, 0]);
        }
        match p.relaying() {
            Some(relay) => {
                relay.write(p.real, S | CHECKED, &[a, b][..N], &[]);
                0
            }
            None => p.direct(S, [a, b, 0, 0, 0, 0]),
        }
    }
}

/// Study "ends": `Close` and `Reset` made by the caller, as every method not written down.
fn study_sync_ends() -> bool {
    crate::ab::study("ends") == Some(false)
}

/// A record's mark: the method answers with a result, which is looked at.
const CHECKED: usize = 0x8000;

/// A method written down with the memory its pointer arguments name: `copies` gives, for each,
/// the argument's place and the bytes behind it (none for a null pointer).
///
/// # Safety
/// As [`plain`]; each pointer named is null or good for its bytes.
unsafe fn copied<const N: usize>(this: *mut Proxy, slot: usize, args: [u64; 6], copies: &[(usize, usize)]) -> u64 {
    // SAFETY: by the contract.
    unsafe {
        let p = &*this;
        match p.relaying() {
            Some(relay) => {
                relay.write(p.real, slot, &args[..N], copies);
                0
            }
            None => p.direct(slot, args),
        }
    }
}

unsafe extern "system" fn viewports(this: *mut Proxy, count: u64, at: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<2>(this, slot!(RSSetViewports), [count, at, 0, 0, 0, 0], &[(1, count as u32 as usize * size_of::<D3D12_VIEWPORT>())]) }
}

unsafe extern "system" fn scissors(this: *mut Proxy, count: u64, at: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<2>(this, slot!(RSSetScissorRects), [count, at, 0, 0, 0, 0], &[(1, count as u32 as usize * 16)]) }
}

unsafe extern "system" fn blend_factor(this: *mut Proxy, at: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<1>(this, slot!(OMSetBlendFactor), [at, 0, 0, 0, 0, 0], &[(0, 16)]) }
}

unsafe extern "system" fn heaps(this: *mut Proxy, count: u64, at: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<2>(this, slot!(SetDescriptorHeaps), [count, at, 0, 0, 0, 0], &[(1, count as u32 as usize * 8)]) }
}

unsafe extern "system" fn constants<const S: usize>(this: *mut Proxy, index: u64, count: u64, at: u64, offset: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<4>(this, S, [index, count, at, offset, 0, 0], &[(2, count as u32 as usize * 4)]) }
}

unsafe extern "system" fn index_buffer(this: *mut Proxy, at: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<1>(this, slot!(IASetIndexBuffer), [at, 0, 0, 0, 0, 0], &[(0, size_of::<D3D12_INDEX_BUFFER_VIEW>())]) }
}

unsafe extern "system" fn vertex_buffers(this: *mut Proxy, start: u64, count: u64, at: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe {
        copied::<3>(this, slot!(IASetVertexBuffers), [start, count, at, 0, 0, 0], &[(2, count as u32 as usize * size_of::<D3D12_VERTEX_BUFFER_VIEW>())])
    }
}

unsafe extern "system" fn targets(this: *mut Proxy, count: u64, at: u64, one_range: u64, depth: u64) -> u64 {
    let handles = if count as u32 == 0 {
        0
    } else if one_range as u32 != 0 {
        1
    } else {
        count as u32 as usize
    };
    // SAFETY: the method's arguments.
    unsafe { copied::<4>(this, slot!(OMSetRenderTargets), [count, at, one_range, depth, 0, 0], &[(1, handles * 8), (3, 8)]) }
}

unsafe extern "system" fn clear_target(this: *mut Proxy, view: u64, colour: u64, count: u64, rects: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<4>(this, slot!(ClearRenderTargetView), [view, colour, count, rects, 0, 0], &[(1, 16), (3, count as u32 as usize * 16)]) }
}

unsafe extern "system" fn copy_texture(this: *mut Proxy, to: u64, x: u64, y: u64, z: u64, from: u64, part: u64) -> u64 {
    const PLACE: usize = size_of::<D3D12_TEXTURE_COPY_LOCATION>();
    // SAFETY: the method's arguments.
    unsafe { copied::<6>(this, slot!(CopyTextureRegion), [to, x, y, z, from, part], &[(0, PLACE), (4, PLACE), (5, size_of::<D3D12_BOX>())]) }
}

unsafe extern "system" fn marked<const S: usize>(this: *mut Proxy, kind: u64, at: u64, len: u64) -> u64 {
    // SAFETY: the method's arguments.
    unsafe { copied::<3>(this, S, [kind, at, len, 0, 0, 0], &[(1, len as u32 as usize)]) }
}

/// `D3D12_BARRIER_GROUP`: its kind, its count, where its barriers are.
#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    at: u64,
}

unsafe extern "system" fn barrier(this: *mut Proxy, count: u64, at: u64) -> u64 {
    const S: usize = slot!(ID3D12GraphicsCommandList7_Vtbl, Barrier);
    // SAFETY: the method's arguments: `count` groups, each naming its barriers; a group's
    // barriers are copied behind the groups, and the copy of the group names them there.
    unsafe {
        let p = &*this;
        // With `LARP_CARD_TIMES`: the calls, and their barriers by kind ([`line`]).
        if crate::cardzones::times() && at != 0 {
            BARRIERS[0].fetch_add(1, Ordering::Relaxed);
            for g in std::slice::from_raw_parts(at as *const Group, count as u32 as usize) {
                BARRIERS[1 + (g.kind as usize).min(2)].fetch_add(u64::from(g.count), Ordering::Relaxed);
            }
        }
        let Some(relay) = p.relaying() else {
            return p.direct(S, [count, at, 0, 0, 0, 0]);
        };
        let groups = std::slice::from_raw_parts(at as *const Group, if at == 0 { 0 } else { count as u32 as usize });
        let each = |g: &Group| match g.kind {
            0 => size_of::<D3D12_GLOBAL_BARRIER>(),
            1 => size_of::<D3D12_TEXTURE_BARRIER>(),
            _ => size_of::<D3D12_BUFFER_BARRIER>(),
        };
        let bytes = groups.iter().map(|g| 16 + (g.count as usize * each(g)).next_multiple_of(8)).sum();
        let (args, room) = relay.begin(p.real, S, 2, bytes);
        args.write(count);
        args.add(1).write(room as u64);
        let mut behind = room.add(groups.len() * 16);
        for (i, g) in groups.iter().enumerate() {
            let len = g.count as usize * each(g);
            if g.at != 0 {
                std::ptr::copy_nonoverlapping(g.at as *const u8, behind, len);
            }
            room.add(i * 16).cast::<Group>().write(Group { at: behind as u64, ..*g });
            behind = behind.add(len.next_multiple_of(8));
        }
        relay.end();
        0
    }
}

static TABLE: Table = Table(table());

const fn table() -> [*const c_void; SLOTS] {
    type L = ID3D12GraphicsCommandList_Vtbl;
    type Two = unsafe extern "system" fn(*mut Proxy, u64, u64) -> u64;
    let mut t = [std::ptr::null::<c_void>(); SLOTS];
    macro_rules! forwarded {
        ($($n:literal)*) => { $( t[$n] = forward::<$n> as Call11Of as *const c_void; )* };
    }
    forwarded!(3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43
        44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80);
    t[0] = query as unsafe extern "system" fn(*mut Proxy, *const GUID, *mut *mut c_void) -> HRESULT as *const c_void;
    t[1] = add_ref as unsafe extern "system" fn(*mut Proxy) -> u32 as *const c_void;
    t[2] = release as unsafe extern "system" fn(*mut Proxy) -> u32 as *const c_void;
    t[offset_of!(L, ClearDepthStencilView) / 8] =
        clear_depth as unsafe extern "system" fn(*mut Proxy, u64, u32, f32, u8, u32, *const c_void) as *const c_void;
    t[offset_of!(ID3D12GraphicsCommandList1_Vtbl, OMSetDepthBounds) / 8] = depth_bounds as unsafe extern "system" fn(*mut Proxy, f32, f32) as *const c_void;
    macro_rules! plainly {
        ($($method:ident $n:literal)*) => { $( t[offset_of!(L, $method) / 8] = plain::<{ offset_of!(L, $method) / 8 }, $n> as PlainOf as *const c_void; )* };
    }
    const CLOSE: usize = offset_of!(L, Close) / 8;
    const RESET: usize = offset_of!(L, Reset) / 8;
    t[CLOSE] = opened_or_closed::<CLOSE, 0> as Two as *const c_void;
    t[RESET] = opened_or_closed::<RESET, 2> as Two as *const c_void;
    plainly!(DrawInstanced 4 DrawIndexedInstanced 5 Dispatch 3 CopyBufferRegion 5 CopyResource 2 IASetPrimitiveTopology 1
        OMSetStencilRef 1 SetPipelineState 1 SetComputeRootSignature 1 SetGraphicsRootSignature 1 SetComputeRootDescriptorTable 2
        SetGraphicsRootDescriptorTable 2 SetComputeRoot32BitConstant 3 SetGraphicsRoot32BitConstant 3
        SetComputeRootConstantBufferView 2 SetGraphicsRootConstantBufferView 2 SetComputeRootShaderResourceView 2
        SetGraphicsRootShaderResourceView 2 SetComputeRootUnorderedAccessView 2 SetGraphicsRootUnorderedAccessView 2
        BeginQuery 3 EndQuery 3 ResolveQueryData 6 EndEvent 0 ExecuteIndirect 6);
    const MESH: usize = offset_of!(ID3D12GraphicsCommandList6_Vtbl, DispatchMesh) / 8;
    t[MESH] = plain::<MESH, 3> as PlainOf as *const c_void;
    type One = unsafe extern "system" fn(*mut Proxy, u64) -> u64;
    type Three = unsafe extern "system" fn(*mut Proxy, u64, u64, u64) -> u64;
    type Four = unsafe extern "system" fn(*mut Proxy, u64, u64, u64, u64) -> u64;
    t[offset_of!(L, RSSetViewports) / 8] = viewports as Two as *const c_void;
    t[offset_of!(L, RSSetScissorRects) / 8] = scissors as Two as *const c_void;
    t[offset_of!(L, OMSetBlendFactor) / 8] = blend_factor as One as *const c_void;
    t[offset_of!(L, SetDescriptorHeaps) / 8] = heaps as Two as *const c_void;
    t[offset_of!(L, SetComputeRoot32BitConstants) / 8] = constants::<{ offset_of!(L, SetComputeRoot32BitConstants) / 8 }> as Four as *const c_void;
    t[offset_of!(L, SetGraphicsRoot32BitConstants) / 8] = constants::<{ offset_of!(L, SetGraphicsRoot32BitConstants) / 8 }> as Four as *const c_void;
    t[offset_of!(L, IASetIndexBuffer) / 8] = index_buffer as One as *const c_void;
    t[offset_of!(L, IASetVertexBuffers) / 8] = vertex_buffers as Three as *const c_void;
    t[offset_of!(L, OMSetRenderTargets) / 8] = targets as Four as *const c_void;
    t[offset_of!(L, ClearRenderTargetView) / 8] = clear_target as Four as *const c_void;
    t[offset_of!(L, CopyTextureRegion) / 8] = copy_texture as unsafe extern "system" fn(*mut Proxy, u64, u64, u64, u64, u64, u64) -> u64 as *const c_void;
    t[offset_of!(L, SetMarker) / 8] = marked::<{ offset_of!(L, SetMarker) / 8 }> as Three as *const c_void;
    t[offset_of!(L, BeginEvent) / 8] = marked::<{ offset_of!(L, BeginEvent) / 8 }> as Three as *const c_void;
    t[offset_of!(ID3D12GraphicsCommandList7_Vtbl, Barrier) / 8] = barrier as Two as *const c_void;
    t
}

type Call11Of = unsafe extern "system" fn(*mut Proxy, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
type PlainOf = unsafe extern "system" fn(*mut Proxy, u64, u64, u64, u64, u64, u64) -> u64;

/// The looks a relay's thread takes for a call before it sleeps.
const IDLE_SPINS: u32 = 3000;

/// Calls are made in batches: the reader looks for the next call for a few microseconds only
/// ([`BATCH_SPINS`]) before it sleeps, and the writer wakes it when [`BATCH`] words stand written
/// or the task ends. Looking without sleep through a task cost the two readers 5.8 ms of
/// processor time a frame at a heavy view, on a machine whose frame is bound by processor
/// throughput. Study "relaybatch": the old way while the word is clear.
const BATCH_SPINS: u32 = 200;
const BATCH: u64 = 512;

fn batched() -> bool {
    crate::ab::study("relaybatch") != Some(false)
}

/// The ring's words (1 MiB).
const WORDS: u64 = 1 << 17;
/// A record that only fills the ring to its end.
const FILL: u64 = 0xFFFF;
/// A record that is no call on a list: a function of the layer's and three words for it ([`job`]).
const JOB: u64 = 0x7FFF;

/// A ring of calls and the thread that makes them.
struct Relay {
    ring: Box<[UnsafeCell<u64>]>,
    /// The words written, and where the record being written ends (the writer's alone).
    written: Padded,
    writing: AtomicU64,
    /// The words whose calls are made.
    made: Padded,
    /// A marked thread writes to it (one at a time).
    busy: AtomicBool,
    /// Its thread sleeps: it found nothing to do for a while, and is woken for the next call.
    asleep: AtomicBool,
    thread: OnceLock<std::thread::Thread>,
    /// The proxies whose calls it has.
    lists: Mutex<Vec<usize>>,
}

#[repr(align(128))]
struct Padded(AtomicU64);

// SAFETY: the ring's words are written by the one marked thread ahead of `written` and read by
// the relay's thread behind it.
unsafe impl Sync for Relay {}
// SAFETY: as above.
unsafe impl Send for Relay {}

thread_local! {
    /// The relay the calling thread writes to: it runs a task marked for one.
    static MINE: Cell<*const Relay> = const { Cell::new(std::ptr::null()) };
}

/// The relays there are: the longest task's and the render thread's. (Three more for the other
/// long tasks gave nothing at the house's heavy view, where every processor is busy: +0.19
/// +-0.29 ms a frame, word against word.)
const RELAYS: usize = 2;

static ALL: [OnceLock<Option<&'static Relay>>; RELAYS] = [const { OnceLock::new() }; RELAYS];

fn relay(k: usize) -> Option<&'static Relay> {
    *ALL.get(k)?.get_or_init(|| {
        let relay: &'static Relay = Box::leak(Box::new(Relay {
            ring: (0..WORDS).map(|_| UnsafeCell::new(0)).collect(),
            written: Padded(AtomicU64::new(0)),
            writing: AtomicU64::new(0),
            made: Padded(AtomicU64::new(0)),
            busy: AtomicBool::new(false),
            asleep: AtomicBool::new(false),
            thread: OnceLock::new(),
            lists: Mutex::new(Vec::new()),
        }));
        let handle = std::thread::Builder::new().name(format!("larp-list-relay-{k}")).spawn(move || relay.run()).ok()?;
        let _ = relay.thread.set(handle.thread().clone());
        Some(relay)
    })
}

impl Relay {
    fn word(&self, at: u64) -> *mut u64 {
        self.ring[(at % WORDS) as usize].get()
    }

    /// Room in the ring for a call of method `slot` on `real` with `n` arguments and `bytes` of
    /// copied memory, in one piece: where its arguments go, and where the memory goes.
    ///
    /// # Safety
    /// The calling thread is the one marked for this relay; [`Relay::end`] follows.
    unsafe fn begin(&self, real: *mut c_void, slot: usize, n: usize, bytes: usize) -> (*mut u64, *mut u8) {
        let words = 2 + n as u64 + bytes.div_ceil(8) as u64;
        debug_assert!(words < WORDS / 2);
        let mut at = self.written.0.load(Ordering::Relaxed);
        loop {
            let to_end = WORDS - at % WORDS;
            let needs = if to_end < words { to_end + words } else { words };
            while at + needs - self.made.0.load(Ordering::Acquire) > WORDS {
                std::hint::spin_loop();
            }
            if to_end >= words {
                break;
            }
            // SAFETY: room the reader is past.
            unsafe { self.word(at).write(FILL | to_end << 32) };
            at += to_end;
            self.written.0.store(at, Ordering::Release);
        }
        self.writing.store(at + words, Ordering::Relaxed);
        // SAFETY: `words` words in one piece ahead of the reader.
        unsafe {
            self.word(at).write(slot as u64 | (n as u64) << 16 | words << 32);
            self.word(at + 1).write(real as u64);
            (self.word(at + 2), self.word(at + 2).add(n).cast())
        }
    }

    /// The record begun is the reader's.
    fn end(&self) {
        let written = self.writing.load(Ordering::Relaxed);
        self.written.0.store(written, Ordering::SeqCst);
        if self.asleep.load(Ordering::SeqCst) {
            // The reader sleeps: woken once a batch of calls stands written ([`BATCH`]), not for
            // each. Nothing waits for a single call: the task's end waits for all ([`drain`]).
            if !batched() || written - self.made.0.load(Ordering::Acquire) >= BATCH {
                self.wake();
            }
        }
    }

    fn wake(&self) {
        if let Some(thread) = self.thread.get() {
            thread.unpark();
        }
    }

    /// Writes a call down with the memory its pointer arguments name.
    ///
    /// # Safety
    /// As [`Relay::begin`]; each `(argument, bytes)` of `copies` names a pointer argument that is
    /// null or good for the bytes.
    unsafe fn write(&self, real: *mut c_void, slot: usize, args: &[u64], copies: &[(usize, usize)]) {
        let bytes = copies.iter().map(|&(arg, len)| if args[arg] == 0 { 0 } else { len.next_multiple_of(8) }).sum();
        // SAFETY: by the contract.
        unsafe {
            let (to, mut room) = self.begin(real, slot, args.len(), bytes);
            std::ptr::copy_nonoverlapping(args.as_ptr(), to, args.len());
            for &(arg, len) in copies {
                if args[arg] != 0 {
                    std::ptr::copy_nonoverlapping(args[arg] as *const u8, room, len);
                    to.add(arg).write(room as u64);
                    room = room.add(len.next_multiple_of(8));
                }
            }
        }
        self.end();
    }

    /// Waits until every call written is made.
    fn drain(&self) {
        let written = self.written.0.load(Ordering::SeqCst);
        if self.made.0.load(Ordering::Acquire) < written && self.asleep.load(Ordering::SeqCst) {
            self.wake();
        }
        while self.made.0.load(Ordering::Acquire) < written {
            std::hint::spin_loop();
        }
    }

    fn run(&self) {
        crate::host::frame_thread();
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        // SAFETY: a plain call on the current thread's pseudo handle (time critical, as the
        // threads that run the title's tasks).
        unsafe { SetThreadPriority(GetCurrentThread(), 15) };
        let mut at = 0u64;
        let mut idle = 0u32;
        loop {
            let written = self.written.0.load(Ordering::Acquire);
            if at == written {
                // It looks for calls without sleeping for a while (some 50 microseconds), then
                // sleeps until the next one is written.
                idle += 1;
                if idle < if batched() { BATCH_SPINS } else { IDLE_SPINS } {
                    std::hint::spin_loop();
                    continue;
                }
                self.asleep.store(true, Ordering::SeqCst);
                if self.written.0.load(Ordering::SeqCst) == at {
                    std::thread::park();
                }
                self.asleep.store(false, Ordering::SeqCst);
                idle = 0;
                continue;
            }
            idle = 0;
            // SAFETY: a record the writer finished: its method's arguments as its caller gave
            // them, the memory they name copied beside them.
            unsafe {
                let head = self.word(at).read();
                let (slot, n, words) = (head & 0xFFFF, (head >> 16 & 0xFFFF) as usize, head >> 32);
                if slot == JOB {
                    let run: unsafe extern "system" fn(u64, u64, u64) = std::mem::transmute(self.word(at + 1).read());
                    run(self.word(at + 2).read(), self.word(at + 3).read(), self.word(at + 4).read());
                } else if slot != FILL {
                    let real = self.word(at + 1).read() as *mut c_void;
                    let mut a = [0u64; 7];
                    std::ptr::copy_nonoverlapping(self.word(at + 2).cast_const(), a.as_mut_ptr(), n.min(7));
                    let checked = slot as usize & CHECKED != 0;
                    let slot = slot as usize & !CHECKED;
                    let call: Call7 = std::mem::transmute(method(real, slot));
                    let result = call(real, a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
                    if checked && (result as i32) < 0 {
                        tracing::error!(method = slot, result = format_args!("{:#x}", result as u32), "list relay: a list's Close or Reset failed");
                    }
                }
                at += words;
            }
            self.made.0.store(at, Ordering::Release);
        }
    }
}

/// The calling thread begins (or ends) a task whose host calls relay `k` makes (0: the frame's
/// longest). At its end the ring is emptied and the lists that joined it are plain again.
pub fn task(k: usize, begins: bool) -> bool {
    if !on() || crate::ab::study("relay") == Some(false) && begins {
        return false;
    }
    if begins {
        let Some(relay) = relay(k) else { return false };
        // One thread at a time writes to a relay: a second task marked for it while the first
        // runs (two of a kind at once, while the tasks' times are still being learned) goes
        // without.
        if !MINE.get().is_null() || relay.busy.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return false;
        }
        MINE.set(relay);
        return true;
    }
    let mine = MINE.replace(std::ptr::null());
    if mine.is_null() {
        return false;
    }
    // SAFETY: a relay is a static; a proxy in its list is alive (it leaves the list at its end).
    unsafe {
        let relay = &*mine;
        // With `LARP_CARD_TIMES`: how long the task waits here for its relay, and the words
        // that stood written and not made when it came ([`line`]).
        if crate::cardzones::times() {
            let k = ALL.iter().position(|r| r.get().copied().flatten().is_some_and(|r| std::ptr::eq(r, relay))).unwrap_or(0);
            let behind = relay.written.0.load(Ordering::Acquire) - relay.made.0.load(Ordering::Acquire);
            let began = std::time::Instant::now();
            relay.drain();
            ENDS[k][0].fetch_add(1, Ordering::Relaxed);
            ENDS[k][1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            ENDS[k][2].fetch_add(behind, Ordering::Relaxed);
            ENDS[k][3].fetch_max(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        } else {
            relay.drain();
        }
        for list in relay.lists.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
            let _ = (*(list as *const Proxy)).relay.compare_exchange(mine.cast_mut(), std::ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire);
        }
        relay.busy.store(false, Ordering::Release);
    }
    true
}

/// Per relay, since the log's last line: tasks ended, the microseconds they waited for the relay at
/// their end, the words that stood written then, the longest wait.
static ENDS: [[AtomicU64; 4]; RELAYS] = [const { [const { AtomicU64::new(0) }; 4] }; RELAYS];

/// Since the log's last line: `Barrier` calls on host lists, and their global, texture and buffer
/// barriers.
static BARRIERS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The log's line of the waits at the tasks' ends (`LARP_CARD_TIMES`).
pub(crate) fn line(frames: f64) {
    let b = [0, 1, 2, 3].map(|i| BARRIERS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if b[0] > 0.0 {
        tracing::info!(
            "host lists' barriers (LARP_CARD_TIMES), per frame: {:.0} calls with {:.0} global, {:.0} texture and {:.0} buffer barriers",
            b[0],
            b[1],
            b[2],
            b[3]
        );
    }
    let said: Vec<String> = ENDS
        .iter()
        .enumerate()
        .filter_map(|(k, e)| {
            let [n, us, words, longest] = [0, 1, 2, 3].map(|i| e[i].swap(0, Ordering::Relaxed));
            (n > 0).then(|| {
                format!(
                    "relay {k}: {:.1} tasks a frame, {:.2} ms a frame waited at their end (the longest {:.2} ms), {:.0} words behind then",
                    n as f64 / frames,
                    us as f64 / 1e3 / frames,
                    longest as f64 / 1e3,
                    words as f64 / n as f64
                )
            })
        })
        .collect();
    if !said.is_empty() {
        tracing::info!("list relays, the tasks' ends (LARP_CARD_TIMES), per frame: {}", said.join("; "));
    }
}

/// `run(a, b, c)` by the thread beside the calling one, behind the calls it has written; false
/// (and nothing done) where the calling thread has none.
pub(crate) fn job(run: unsafe extern "system" fn(u64, u64, u64), a: u64, b: u64, c: u64) -> bool {
    let mine = MINE.get();
    if mine.is_null() {
        return false;
    }
    // SAFETY: a relay is a static, and the calling thread the one marked for it.
    unsafe {
        let (args, _) = (*mine).begin(run as *mut c_void, JOB as usize, 3, 0);
        args.write(a);
        args.add(1).write(b);
        args.add(2).write(c);
        (*mine).end();
    }
    true
}

/// Everything written to every relay so far is done: for a reader of what their jobs leave.
/// What the calling thread wrote down for its relay is made. Before a list is made on one of
/// the thread's allocators: the list that recorded on it before must be closed by then, and its
/// `Close` may still stand written (a list made meanwhile failed with E_INVALIDARG and its title
/// list stayed without a host list: 12 to 16 of them at every start, 31 once calls were made in
/// batches).
pub(crate) fn settle_mine() {
    let mine = MINE.get();
    if !mine.is_null() {
        // SAFETY: a relay is a static.
        unsafe { (*mine).drain() };
    }
}

pub(crate) fn settle_all() {
    for relay in ALL.iter().filter_map(|r| r.get().copied().flatten()) {
        relay.drain();
    }
}

/// As [`settle_all`], from a thread that may be a relay's own (which cannot wait for itself: what
/// it has not made yet it is about to make).
pub(crate) fn settle_others() {
    let me = std::thread::current().id();
    for relay in ALL.iter().filter_map(|r| r.get().copied().flatten()) {
        if relay.thread.get().is_none_or(|t| t.id() != me) {
            relay.drain();
        }
    }
}

/// The host list `list7` as the layer holds it: behind a proxy, unless the relay is off.
pub(crate) fn wrap(list: ID3D12GraphicsCommandList, list7: ID3D12GraphicsCommandList7) -> (ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7) {
    if !on() {
        return (list, list7);
    }
    drop(list);
    let proxy = Box::into_raw(Box::new(Proxy {
        table: &raw const TABLE,
        real: list7.into_raw(),
        refs: AtomicU32::new(2),
        relay: AtomicPtr::new(std::ptr::null_mut()),
    }));
    // SAFETY: an object with the interfaces' table, two references of which these are.
    unsafe { (ID3D12GraphicsCommandList::from_raw(proxy.cast()), ID3D12GraphicsCommandList7::from_raw(proxy.cast())) }
}

/// The proxy `list` is, if it is one.
fn proxy_of(list: &ID3D12GraphicsCommandList) -> Option<&Proxy> {
    let raw = list.as_raw();
    // SAFETY: an interface pointer: its first word is its table; ours is a proxy's alone.
    unsafe { (*raw.cast::<*const Table>() == &raw const TABLE).then(|| &*raw.cast::<Proxy>()) }
}

/// The host's own list behind `list`, with every call written for it made: for code outside
/// the layer that records into it or names it (the scaler's libraries).
pub(crate) fn real_raw(list: &ID3D12GraphicsCommandList) -> *mut c_void {
    match proxy_of(list) {
        Some(p) => {
            p.settle();
            p.real
        }
        None => list.as_raw(),
    }
}

/// The host's own list behind `list`, as it is: to tell it from another, nothing else.
pub(crate) fn peek_raw(list: &ID3D12GraphicsCommandList) -> *mut c_void {
    proxy_of(list).map_or(list.as_raw(), |p| p.real)
}

/// The host's own list behind `list`, for a queue to run.
pub(crate) fn real_list(list: &ID3D12GraphicsCommandList) -> Option<ID3D12CommandList> {
    let raw = real_raw(list);
    // SAFETY: a live list of the host's, borrowed for the cast.
    unsafe { ID3D12GraphicsCommandList7::from_raw_borrowed(&raw)?.cast().ok() }
}
