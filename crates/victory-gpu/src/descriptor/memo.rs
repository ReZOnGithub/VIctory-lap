//! Host descriptors made once and copied after (`VICTORY_VIEW_MEMO`): the
//! first level of the shared view atlas of the translation redesign
//! (2026-11-30).
//!
//! A host view of a buffer copy is a pure function of the copy (its id,
//! unique for the run, and so its `ID3D12Resource`, which a copy keeps for
//! its life) and of the view's description. The translating threads, the
//! heap's mirror and the heap pass make the same views again and again: the
//! title writes ~84,000 records into its heap a frame at Jason's house and
//! every ring slot with a new record had its view made with
//! `Create*View`. Here the first making of a view goes into a slot of one
//! CPU-only heap of ours, and every later one is a `CopyDescriptorsSimple`
//! of that slot.
//!
//! Entries hold no reference: the key names the copy by id, which is never
//! used again once the copy is gone, so an entry of a copy let go is only
//! never asked for again. Slots are taken in turn and taken again after
//! [`SLOTS`] more views; each has a generation, odd while it is written,
//! looked at before and after a copy: a copy of a slot taken again meanwhile
//! is made afresh instead (into a slot the card does not read yet, so a torn
//! copy is overwritten before anything reads it).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Slots of the CPU-only heap (4 MiB of descriptors at 32 bytes).
const SLOTS: u32 = 1 << 17;
const SHARDS: usize = 64;

/// What a view is made from: the kind (0: buffer SRV, 1: buffer UAV), the
/// copy's id, and the description's fields that a buffer view has.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub kind: u8,
    pub id: u64,
    pub format: u32,
    pub first: u64,
    pub count: u32,
    pub stride: u32,
    pub flags: u32,
    pub extra: u64,
}

struct Memo {
    heap: ID3D12DescriptorHeap,
    base: usize,
    step: usize,
    generations: Vec<AtomicU32>,
    next: AtomicU32,
    shards: Vec<Mutex<HashMap<Key, (u32, u32)>>>,
}

// SAFETY: D3D12 objects are free-threaded; the rest is atomics and locks.
unsafe impl Send for Memo {}
// SAFETY: as above.
unsafe impl Sync for Memo {}

/// Since the last line: views copied, made afresh into the memo, made at
/// once for want of it (a slot taken again meanwhile, or no memo).
pub(crate) static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether views are made through the memo (`VICTORY_VIEW_MEMO=1`; off unless
/// set; A/B-able). Measured at Jason's house with the camera turning (A/B run
/// abj8, 7,600-12,300 draws): +0.30 +-1.44 ms, with 21,000 views copied and
/// 12,900 made a frame: no gain to tell, so off.
pub(super) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_VIEW_MEMO")) {
            return crate::ab::on(bit);
        }
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_MEMO").is_some_and(|v| v == "1"))
}

fn memo() -> Option<&'static Memo> {
    static MEMO: OnceLock<Option<Memo>> = OnceLock::new();
    MEMO.get_or_init(|| {
        let host = crate::host::host()?;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: plain object creation and queries.
        let (heap, base, step) = unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&desc).ok()?;
            let base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            (heap, base, step)
        };
        tracing::info!(slots = SLOTS, "host views made once and copied after (VICTORY_VIEW_MEMO)");
        Some(Memo {
            heap,
            base,
            step,
            generations: (0..SLOTS).map(|_| AtomicU32::new(0)).collect(),
            next: AtomicU32::new(0),
            shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
        })
    })
    .as_ref()
}

impl Memo {
    fn at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.base + slot as usize * self.step }
    }
}

fn copy(device: &ID3D12Device, to: D3D12_CPU_DESCRIPTOR_HANDLE, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: a slot of our CPU-only heap into a slot the caller makes.
    unsafe { device.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
}

/// Puts the view of `key` at `at`: copied from the memo if it was made
/// before, else made by `make` (into the memo, then copied).
pub(super) fn view(key: Key, at: D3D12_CPU_DESCRIPTOR_HANDLE, make: impl Fn(D3D12_CPU_DESCRIPTOR_HANDLE)) {
    let (Some(m), Some(host)) = (on().then(memo).flatten(), crate::host::host()) else {
        make(at);
        return;
    };
    let _ = &m.heap;
    let mut h = std::hash::DefaultHasher::new();
    key.hash(&mut h);
    let shard = &m.shards[(h.finish() as usize) % SHARDS];
    let found = shard.lock().unwrap_or_else(|e| e.into_inner()).get(&key).copied();
    if let Some((slot, generation)) = found {
        let g = &m.generations[slot as usize];
        if g.load(Ordering::Acquire) == generation {
            copy(&host.device, at, m.at(slot));
            if g.load(Ordering::Acquire) == generation {
                COUNTS[0].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        // Taken again since: made anew below, and the entry replaced.
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
    }
    let slot = m.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
    let g = &m.generations[slot as usize];
    // Odd while it is written.
    let writing = g.fetch_add(1, Ordering::AcqRel).wrapping_add(1) | 1;
    g.store(writing, Ordering::Release);
    make(m.at(slot));
    let generation = writing.wrapping_add(1);
    g.store(generation, Ordering::Release);
    copy(&host.device, at, m.at(slot));
    let mut map = shard.lock().unwrap_or_else(|e| e.into_inner());
    // (Entries of copies let go are never asked for again: a shard that grew
    // past twice its share of the slots starts over.)
    if map.len() >= 2 * SLOTS as usize / SHARDS {
        map.clear();
    }
    map.insert(key, (slot, generation));
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
}

/// For the log: views copied, made into the memo, made at once, per frame.
pub(crate) fn line(frames: f64) -> String {
    let [copied, made, direct] = [0, 1, 2].map(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    format!("host buffer views per frame (VICTORY_VIEW_MEMO): {copied:.0} copied, {made:.0} made into the memo, {direct:.0} of them because the slot was taken again")
}
