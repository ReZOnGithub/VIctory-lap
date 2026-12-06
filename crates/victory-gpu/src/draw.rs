//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use crate::descriptor::host::{TemplateMode, TemplateSlot};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Diagnostics (`VICTORY_DRAW_CENSUS=1`), for the frame-rate line: the draws
/// and mesh dispatches of a frame by what they draw into (the depth target
/// and the colour targets, by size and format): which passes the frame's
/// draws are.
#[cfg(feature = "diagnostics")]
pub(crate) mod draw_census {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    type Key = (usize, usize, usize);
    static SEEN: Mutex<Option<HashMap<Key, u64>>> = Mutex::new(None);
    thread_local! {
        static MINE: std::cell::RefCell<(HashMap<Key, u64>, u32)> = std::cell::RefCell::new((HashMap::new(), 0));
    }

    fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_DRAW_CENSUS").is_some())
    }

    pub(super) fn note(depth: usize, targets: &[usize]) {
        if !on() {
            return;
        }
        MINE.with_borrow_mut(|(map, n)| {
            *map.entry((depth, targets.first().copied().unwrap_or(0), targets.len())).or_default() += 1;
            *n += 1;
            if *n >= 256 {
                *n = 0;
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let seen = seen.get_or_insert_with(HashMap::new);
                for (key, count) in map.drain() {
                    *seen.entry(key).or_default() += count;
                }
            }
        });
    }

    fn says(resource: usize) -> String {
        if resource == 0 {
            return "none".into();
        }
        match crate::resource::host_made(resource as crate::object::This) {
            Some(t) => {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{}x{} f{}", d.Width, d.Height, d.DepthOrArraySize, d.Format.0)
            }
            None => "gone".into(),
        }
    }

    pub(crate) fn line(frames: f64) -> Option<String> {
        if !on() {
            return None;
        }
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        let mut by: HashMap<String, (u64, usize)> = HashMap::new();
        for ((depth, first, n), count) in seen {
            let e = by.entry(format!("depth {} colour {n}x {}", says(depth), says(first))).or_default();
            e.0 += count;
            e.1 += 1;
        }
        let all: u64 = by.values().map(|e| e.0).sum();
        let mut rows: Vec<_> = by.into_iter().collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.0));
        let text: Vec<String> = rows.iter().take(16).map(|(what, (count, targets))| format!("{:.0} into {targets} of [{what}]", *count as f64 / frames)).collect();
        Some(format!("draws per frame by what they draw into (VICTORY_DRAW_CENSUS): {:.0} in all: {}", all as f64 / frames, text.join("; ")))
    }
}

/// Draws dropped because the host heap had no free slots for a table made
/// afresh, and for a table's constant buffer, since the last line.
static NO_SLOTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
    /// The constant buffers of tables the shader reads through heap slots
    /// of their own (`victory_shader::emit::table_cbvs_apart`): root
    /// parameter, dword in the table, and the user-data dword that takes
    /// the slot ([`State::table_cbvs`]).
    cbvs: Vec<(u8, u32, u32)>,
    /// A program under larp's contract (`crate::shader_replace`): a
    /// table's constant buffer is no constant buffer view for it but its
    /// bytes, read through a raw view at the slot ([`constant_slot`]). Its
    /// tables that hold one are made afresh, and for it alone.
    raw_constants: bool,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    /// The shader reads none of the table's constant buffers through its
    /// base (they have slots of their own, `TablePlan::cbvs`), nor any slot
    /// its used-resource entries do not name: with a constant buffer, it is
    /// read where the title has it, as a table without one is
    /// (`victory_shader::emit::USER_TABLE_KEPT` says otherwise).
    apart: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    /// `user_data`: the translation's; `spilled`: a program with a spilled
    /// user-data table, which reads no constant buffer apart.
    pub(crate) fn new(
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        user_data: &[victory_shader::emit::UserData],
        spilled: bool,
        larp: bool,
    ) -> Self {
        use victory_shader::emit::{USER_TABLE_CBV, USER_TABLE_KEPT, table_cbvs_apart};
        // Translations are keyed by the switch (`shader_cache`): with it on,
        // every one was made with it on. (Larp's translator has no such
        // form: its programs read a table's constants through the table.)
        let apart = table_cbvs_apart() && !spilled && !larp;
        let kept = |slot: u8| {
            user_data
                .iter()
                .any(|u| u.root == RootType::Other(USER_TABLE_KEPT) && u.slot == slot)
        };
        let cbvs = user_data
            .iter()
            // (Whatever `apart` says: what the shader reads it gets.)
            .filter(|u| u.root == RootType::Other(USER_TABLE_CBV))
            .map(|u| (u.slot, u.dword, u.index))
            .collect();
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                apart: apart && !kept(slot),
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct, cbvs, raw_constants: larp }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While a stage's tables are made (`State::tables`): whether a
    /// table's constant buffer is made a raw view of its bytes
    /// ([`TablePlan::raw_constants`], [`constant_slot`]).
    static RAW_CONSTANTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// What the host list has of root arguments and vertex and index
    /// buffers (`crate::rootcache`).
    cache: crate::rootcache::Cache,
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Tables read in place that a reader had brought up to date, by a hash
    /// of where they are, what their entries hold and who reads
    /// ([`direct_once`]): the list's epoch then, and whether a view of the
    /// tested depth target was among them.
    direct_ready: std::collections::HashMap<u64, (u64, bool)>,
    /// The views of tables read in place that this list has brought up to
    /// date for a shader that reads them, by a hash of the record's words
    /// and the tested depth target ([`entry_once`]): the list's epoch then,
    /// and whether the view was of that depth target.
    entry_ready: std::collections::HashMap<u64, (u64, bool), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The keys of `entry_ready` written by the draw being bound: they get
    /// the epoch the list has when all its tables are gone through.
    entry_done: Vec<u64>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: crate::host::ByNumbers<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// Constant buffers of tables given slots of their own in this list
    /// ([`State::table_cbvs`]): (title heap, title address, bytes) → the
    /// dynamic slot, and the list's count of title writes when its bytes
    /// were asked for ([`HostList::title_writes`]): a later draw takes the
    /// same slot only while the list has written no title memory since, so
    /// it reads the bytes a copy at its own place would.
    table_cbv_slots: std::collections::HashMap<(usize, u64, u32), (u32, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// What the last bind gave the constant buffers of tables (root
    /// parameter, dword in the table, heap slot), for the reports of what a
    /// draw ran ([`State::host_word`]).
    #[cfg(feature = "diagnostics")]
    apart_bound: Vec<(u8, u32, u32)>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
}

impl Drop for State {
    fn drop(&mut self) {
        if crate::descriptor::host::dyn_batch() {
            give_back_dynamic(&mut self.dynamic);
        } else {
            for &(heap, first, n) in &self.dynamic {
                crate::descriptor::release_dynamic(heap, first, n);
            }
        }
        // Its tables of what the list made, emptied, for the next recording
        // to begin with (`VICTORY_STATE_POOL`).
        if state_pool() {
            Grown::give(self);
        }
    }
}

/// Whether a recording begins with the tables of what a list made (its
/// tables made afresh, views brought up to date, dynamic slots, root views'
/// slots) that an earlier recording grew, emptied, instead of new ones
/// (`VICTORY_STATE_POOL=1`; off: new ones, as before; A/B-able).
///
/// The title's lists begin anew at every reset (and their state is taken
/// whole when they are submitted): every one of some 290 recordings a frame
/// at the boat grew its eight hash tables and lists from nothing, each
/// through all its sizes, rehashing at each. Profile p16 found 1.7 ms a
/// frame of the translating threads rehashing the tables `State::bind` fills,
/// 1.0 ms growing its lists and 2.0 ms in the allocator under it (some of
/// that for other things it allocates). What a recording begins with is
/// empty either way; only the room differs.
///
/// Measured: frame +0.10 +-0.23 ms (A/B run ab_g57). Off.
fn state_pool() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        // (Asked at every reset and every state let go of: the number
        // looked up once.)
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_STATE_POOL")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STATE_POOL").is_some_and(|v| v == "1"))
}

/// The tables of a [`State`] that grow while its list records, emptied
/// ([`state_pool`]).
struct Grown {
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    direct_ready: std::collections::HashMap<u64, (u64, bool)>,
    entry_ready: std::collections::HashMap<u64, (u64, bool), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    entry_done: Vec<u64>,
    dynamic: Vec<(usize, u32, u32)>,
    root_srv_slots: crate::host::ByNumbers<(usize, u64), RootSlot>,
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    table_cbv_slots: std::collections::HashMap<(usize, u64, u32), (u32, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

/// Emptied tables of states let go of, for the next recordings.
static GROWN: std::sync::Mutex<Vec<Grown>> = std::sync::Mutex::new(Vec::new());

/// At most so many in [`GROWN`]; and a table that grew past so many entries
/// is not kept (a list of the frame's biggest few would hold its room).
const GROWN_MOST: usize = 32;
const GROWN_ENTRIES_MOST: usize = 8192;

/// [`state_pool`] since the last line: recordings begun, and those that
/// began with tables from [`GROWN`].
#[cfg(feature = "diagnostics")]
static GROWN_TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Grown {
    /// `state`'s tables, emptied (their entries dropped here, as they would
    /// have been with the state), into [`GROWN`] if they have room worth
    /// keeping. `state` keeps new, empty ones. Its dynamic slots are given
    /// back already (`Drop for State`).
    fn give(state: &mut State) {
        let mut grown = Grown {
            fresh_tables: std::mem::take(&mut state.fresh_tables),
            direct_ready: std::mem::take(&mut state.direct_ready),
            entry_ready: std::mem::take(&mut state.entry_ready),
            entry_done: std::mem::take(&mut state.entry_done),
            dynamic: std::mem::take(&mut state.dynamic),
            root_srv_slots: std::mem::take(&mut state.root_srv_slots),
            root_uav_slots: std::mem::take(&mut state.root_uav_slots),
            table_cbv_slots: std::mem::take(&mut state.table_cbv_slots),
        };
        let room = [
            grown.fresh_tables.capacity(),
            grown.direct_ready.capacity(),
            grown.entry_ready.capacity(),
            grown.root_srv_slots.capacity(),
            grown.root_uav_slots.capacity(),
            grown.table_cbv_slots.capacity(),
        ];
        // (A state that never recorded: nothing to keep.)
        if room.iter().all(|&r| r == 0) || room.iter().any(|&r| r > GROWN_ENTRIES_MOST) {
            return;
        }
        grown.fresh_tables.clear();
        grown.direct_ready.clear();
        grown.entry_ready.clear();
        grown.entry_done.clear();
        grown.dynamic.clear();
        grown.root_srv_slots.clear();
        grown.root_uav_slots.clear();
        grown.table_cbv_slots.clear();
        let mut pool = GROWN.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < GROWN_MOST {
            pool.push(grown);
        }
    }

    /// A recording begins on `state` (new, empty): it is given tables from
    /// [`GROWN`] if there are any.
    fn take(state: &mut State) {
        let taken = GROWN.lock().unwrap_or_else(|e| e.into_inner()).pop();
        #[cfg(feature = "diagnostics")]
        {
            GROWN_TAKEN[0].fetch_add(1, Ordering::Relaxed);
            GROWN_TAKEN[1].fetch_add(u64::from(taken.is_some()), Ordering::Relaxed);
        }
        let Some(grown) = taken else {
            return;
        };
        state.fresh_tables = grown.fresh_tables;
        state.direct_ready = grown.direct_ready;
        state.entry_ready = grown.entry_ready;
        state.entry_done = grown.entry_done;
        state.dynamic = grown.dynamic;
        state.root_srv_slots = grown.root_srv_slots;
        state.root_uav_slots = grown.root_uav_slots;
        state.table_cbv_slots = grown.table_cbv_slots;
    }
}

/// Gives back a list's dynamic slots (`VICTORY_DYN_BATCH`, on by default):
/// sorted by heap and first slot, runs that touch joined, then each heap's
/// runs under one look-up of the heaps and one lock of its slots. One at a
/// time, the relay gave back each of about 9,400 tables a frame under two
/// locks the threads that make tables wait on (rt4 9,395 tables, 7.8 ms
/// searching; bop2prof: 4.1 of `HostHeap::dynamic`'s 4.8 ms under the lock).
/// Empties `dynamic`.
fn give_back_dynamic(dynamic: &mut Vec<(usize, u32, u32)>) {
    dynamic.sort_unstable();
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let mut at = 0;
    while at < dynamic.len() {
        let heap = dynamic[at].0;
        runs.clear();
        while let Some(&(h, first, n)) = dynamic.get(at)
            && h == heap
        {
            match runs.last_mut() {
                Some((f, m)) if f.checked_add(*m) == Some(first) => *m += n,
                _ => runs.push((first, n)),
            }
            at += 1;
        }
        crate::descriptor::release_dynamic_many(heap, &runs);
    }
    dynamic.clear();
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        if crate::descriptor::host::dyn_batch() {
            give_back_dynamic(&mut self.dynamic);
        } else {
            for (heap, first, n) in self.dynamic.drain(..) {
                crate::descriptor::release_dynamic(heap, first, n);
            }
        }
        self.fresh_tables.clear();
        self.direct_ready.clear();
        self.entry_ready.clear();
        self.entry_done.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.table_cbv_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// Whether a texture a shader reads is looked up once for its upload, its
/// twin and its state (`VICTORY_HOST_PAIR_ONCE=0`: three times, as before).
fn host_pair_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HOST_PAIR_ONCE").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
///
/// Beside them, a bit for each slot that has one: the pass went over every
/// slot of the heap to find the few that do (about 2 ms a frame).
struct HeapRanges<T>(Vec<Option<(T, u64, u64)>>, Vec<u64>);

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self(Vec::new(), Vec::new())
    }
}

/// Whether the heap buffer pass lets go of what slots showed before on the
/// thread that drops lists' state, and asks its table of copies only where
/// the copy changes from one slot to the next (`VICTORY_HEAP_PASS_LEAN=0`:
/// as before; A/B-able).
///
/// A list's close waits for the pass, and once a frame the thread that
/// prepares submissions for that list (timeline n6: the pass 18 to 24 ms,
/// the close up to 15 ms of it). Of the pass's 17 ms of thread time 11 were
/// its own, one thread's (profile n8): the references to copies it replaced
/// slot by slot, counted down against every thread that uses those copies,
/// and a table asked once for each of some 100,000 views to sum their spans
/// per copy.
fn heap_pass_lean() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HEAP_PASS_LEAN") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_PASS_LEAN").is_none_or(|v| v != "0"))
}

/// Whether the heap buffer pass runs once a frame for each view heap a list
/// binds, not once for all of them, and a list holds each heap's table of
/// strides by its own key (`VICTORY_SWEEP_PER_HEAP=1`, from codec-d/cool_fox
/// c64fc9b4; off by default).
fn sweep_per_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PER_HEAP").is_some_and(|v| v == "1"))
}

/// What the heap buffer pass keeps of a view heap, on the heap
/// ([`crate::descriptor::host::HostHeap`]), so that a heap made where one was
/// let go starts afresh (codec-d/cool_fox c64fc9b4).
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
    /// Each copy's span over the slots that show it, kept with `ranges`
    /// (`VICTORY_HEAP_SPANS_KEPT`).
    book: SpanBook,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self { passes: 0, ranges: HeapRanges::default(), unwatched: Default::default(), book: SpanBook::default() }
    }
}

/// Whether the heap buffer pass keeps each host copy's span over the slots
/// that show it up to date slot by slot, as slots change, instead of going
/// over every slot's range to sum them at every pass
/// (`VICTORY_HEAP_SPANS_KEPT=1`; `check`: both, the pass's refreshes from
/// the sum as before, and the copies whose span differs counted on the
/// heap pass's frame line; off: the sum alone, as before; A/B-able; with
/// `VICTORY_HEAP_SPREAD` only, the default).
///
/// A list's close waits for the pass (7.5 ms a frame at the boat, run n17),
/// and in the longer frames that wait is on the frame's chain. Of the pass,
/// the look at the slots is spread over threads; what follows is one
/// thread's, and it was most of the pass's own time: in profile p16, of the
/// 10.9 ms a frame of `heap_buffer_pass` on its thread, 7.2 went over the
/// ranges of all of some 100,000 slots to sum each copy's span, and 1.9 put
/// the slots looked at back among them. A pass looks at the slots written
/// since the last one and a sixteenth of the others, and most of those show
/// what they showed: kept so, a span changes only with a slot that changed.
/// The spans come out in the order the sum gives them (by the first slot
/// that shows each copy).
///
/// Measured at the boat: `check` agreed in every pass of a whole run (chk1);
/// the frame +0.39 +-0.53 ms and +0.49 +-0.23 (A/B runs ab_g60, ab_g61).
/// Off.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SpansKept {
    Off,
    On,
    Check,
}

fn spans_kept() -> SpansKept {
    static MODE: std::sync::OnceLock<SpansKept> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_HEAP_SPANS_KEPT").as_deref().map(str::trim) {
        Ok("1") => SpansKept::On,
        Ok("check") => SpansKept::Check,
        _ => SpansKept::Off,
    });
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HEAP_SPANS_KEPT") {
        return match (on, mode) {
            (false, _) => SpansKept::Off,
            (true, SpansKept::Check) => SpansKept::Check,
            (true, _) => SpansKept::On,
        };
    }
    mode
}

/// [`spans_kept`] since the last frame line: passes that took their spans
/// from the book, copies whose span changed in them, books made anew from
/// all the slots, and (`check`) passes whose spans differed from the sum.
static SPANS_KEPT_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// For the heap pass's frame line: what [`spans_kept`] did.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn spans_kept_text(frames: f64) -> String {
    let [passes, changed, rebuilt, differed] = SPANS_KEPT_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let mode = match spans_kept() {
        SpansKept::Off => "off",
        SpansKept::On => "on",
        SpansKept::Check => "check",
    };
    format!(
        "copies' spans kept slot by slot (VICTORY_HEAP_SPANS_KEPT {mode}): {:.1} passes, {:.0} copies' spans changed, {rebuilt} made anew from all slots, check disagreements {differed}",
        passes as f64 / frames,
        changed as f64 / frames,
    )
}

/// One copy's part of a [`SpanBook`]: the copy, the slots that show it, and
/// the starts and ends of their ranges, each with how many slots have it.
struct CopySpans<T> {
    shadow: std::sync::Arc<T>,
    slots: std::collections::BTreeSet<u32>,
    froms: std::collections::BTreeMap<u64, u32>,
    tos: std::collections::BTreeMap<u64, u32>,
}

/// Per host copy, by its address, what the slots of [`HeapRanges`] that show
/// it make of its span ([`spans_kept`]), and the ranges counted. It holds a
/// copy only while a slot shows it.
struct SpanBook<T = crate::shadow::Shadow> {
    copies: crate::host::ByCopy<CopySpans<T>>,
    views: u32,
    /// The book is what `ranges` holds (a pass without it leaves it behind).
    good: bool,
}

impl<T> Default for SpanBook<T> {
    fn default() -> Self {
        Self { copies: Default::default(), views: 0, good: false }
    }
}

/// What a slot of [`HeapRanges`] shows: a copy, from, to.
type SlotRange<T = crate::shadow::Shadow> = (std::sync::Arc<T>, u64, u64);

impl<T> SpanBook<T> {
    fn clear(&mut self) {
        self.copies.clear();
        self.views = 0;
    }

    /// Made anew from all of `ranges`.
    fn rebuild(&mut self, ranges: &HeapRanges<std::sync::Arc<T>>) {
        self.clear();
        for (slot, range) in ranges.ranges_by_slot() {
            self.add(slot, range);
        }
        self.good = true;
    }

    fn add(&mut self, slot: u32, (shadow, from, to): &SlotRange<T>) {
        let copy = self.copies.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert_with(|| CopySpans {
            shadow: shadow.clone(),
            slots: Default::default(),
            froms: Default::default(),
            tos: Default::default(),
        });
        copy.slots.insert(slot);
        *copy.froms.entry(*from).or_insert(0) += 1;
        *copy.tos.entry(*to).or_insert(0) += 1;
        self.views += 1;
    }

    fn remove(&mut self, slot: u32, (shadow, from, to): &SlotRange<T>) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let Some(copy) = self.copies.get_mut(&key) else {
            return;
        };
        let less = |counts: &mut std::collections::BTreeMap<u64, u32>, at: u64| {
            if let Some(n) = counts.get_mut(&at) {
                *n -= 1;
                if *n == 0 {
                    counts.remove(&at);
                }
            }
        };
        copy.slots.remove(&slot);
        less(&mut copy.froms, *from);
        less(&mut copy.tos, *to);
        self.views = self.views.saturating_sub(1);
        if copy.slots.is_empty() {
            self.copies.remove(&key);
        }
    }

    /// Slot `slot` showed `before` and shows `after` now. Whether that
    /// changed a copy's part.
    fn change(&mut self, slot: u32, before: Option<&SlotRange<T>>, after: Option<&SlotRange<T>>) -> bool {
        let same = match (before, after) {
            (None, None) => true,
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(&a.0, &b.0) && a.1 == b.1 && a.2 == b.2,
            _ => false,
        };
        if same {
            return false;
        }
        if let Some(before) = before {
            self.remove(slot, before);
        }
        if let Some(after) = after {
            self.add(slot, after);
        }
        true
    }

    /// Per copy, the span its slots cover, in the order of the first slot
    /// that shows each (as the sum over the slots gives them).
    fn spans(&self) -> Vec<SlotRange<T>> {
        let mut spans: Vec<(u32, &CopySpans<T>)> =
            self.copies.values().filter_map(|c| Some((*c.slots.first()?, c))).collect();
        spans.sort_unstable_by_key(|s| s.0);
        spans
            .into_iter()
            .filter_map(|(_, c)| Some((c.shadow.clone(), *c.froms.first_key_value()?.0, *c.tos.last_key_value()?.0)))
            .collect()
    }
}

impl<T> HeapRanges<T> {
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        drop(self.replace(slot, range));
    }

    /// [`HeapRanges::set`], giving back what the slot had.
    fn replace(&mut self, slot: u32, range: Option<(T, u64, u64)>) -> Option<(T, u64, u64)> {
        let slot = slot as usize;
        if range.is_none() && slot >= self.0.len() {
            return None;
        }
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        let words = self.0.len().div_ceil(64);
        if self.1.len() < words {
            self.1.resize(words, 0);
        }
        let bit = 1u64 << (slot % 64);
        if range.is_some() {
            self.1[slot / 64] |= bit
        } else {
            self.1[slot / 64] &= !bit
        }
        std::mem::replace(&mut self.0[slot], range)
    }

    fn clear(&mut self) {
        self.0.clear();
        self.1.clear();
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        self.forget_part_into(part, parts, &mut Vec::new());
    }

    /// [`HeapRanges::forget_part`], what the slots had put into `old`.
    fn forget_part_into(&mut self, part: u32, parts: u32, old: &mut Vec<(T, u64, u64)>) {
        if parts > 0 && 64 % parts == 0 && part < parts {
            // The part's slots are the same bits of every word.
            let mask = (0..64 / parts).fold(0u64, |m, k| m | 1u64 << (part + k * parts));
            for (w, word) in self.1.iter_mut().enumerate() {
                let mut m = *word & mask;
                *word &= !mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    old.extend(self.0[w * 64 + b].take());
                }
            }
        } else {
            for (i, r) in self.0.iter_mut().enumerate().skip(part as usize).step_by(parts as usize) {
                old.extend(r.take());
                self.1[i / 64] &= !(1u64 << (i % 64));
            }
        }
    }

    /// What slot `slot` shows.
    fn get(&self, slot: u32) -> Option<&(T, u64, u64)> {
        self.0.get(slot as usize)?.as_ref()
    }

    /// [`HeapRanges::forget_part_into`], with the slot of each (in slot
    /// order).
    fn forget_part_slots(&mut self, part: u32, parts: u32, old: &mut Vec<(u32, (T, u64, u64))>) {
        if parts > 0 && 64 % parts == 0 && part < parts {
            // The part's slots are the same bits of every word.
            let mask = (0..64 / parts).fold(0u64, |m, k| m | 1u64 << (part + k * parts));
            for (w, word) in self.1.iter_mut().enumerate() {
                let mut m = *word & mask;
                *word &= !mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if let Some(r) = self.0[w * 64 + b].take() {
                        old.push(((w * 64 + b) as u32, r));
                    }
                }
            }
        } else {
            for (i, r) in self.0.iter_mut().enumerate().skip(part as usize).step_by(parts.max(1) as usize) {
                if let Some(r) = r.take() {
                    old.push((i as u32, r));
                }
                if let Some(word) = self.1.get_mut(i / 64) {
                    *word &= !(1u64 << (i % 64));
                }
            }
        }
    }

    /// [`HeapRanges::ranges`] with their slots.
    fn ranges_by_slot(&self) -> impl Iterator<Item = (u32, &(T, u64, u64))> {
        self.1
            .iter()
            .enumerate()
            .flat_map(|(w, &word)| {
                let mut m = word;
                std::iter::from_fn(move || {
                    (m != 0).then(|| {
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        w * 64 + b
                    })
                })
            })
            .filter_map(move |i| Some((i as u32, self.0[i].as_ref()?)))
    }

    /// The ranges, in slot order: only the slots that have one are looked at.
    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.1
            .iter()
            .enumerate()
            .flat_map(|(w, &word)| {
                let mut m = word;
                std::iter::from_fn(move || {
                    (m != 0).then(|| {
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        w * 64 + b
                    })
                })
            })
            .filter_map(move |i| self.0[i].as_ref())
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.0[slot as usize].is_none(), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = if srv { crate::shadow::find_stream(address)? } else { crate::shadow::find(address, 1)? };
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched, book } = &mut *kept;
    let changed = host.buffer_changes();
    // (`heap_pass_lean`: what the slots showed before is let go of beside.)
    let lean = heap_pass_lean();
    let mut old: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Vec::new();
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !heap_spread());
    // Each copy's span kept slot by slot (`spans_kept`): from the book as it
    // is if it is what `ranges` holds, else from one made anew after the
    // slots are looked at.
    let keep = spans_kept();
    let booked = keep != SpansKept::Off && heap_spread();
    if !booked {
        // (Off, it holds no copies: what it held goes.)
        if book.views > 0 || !book.copies.is_empty() {
            book.clear();
        }
        book.good = false;
    }
    let follow = booked && book.good && !all;
    // (With the book: the slots this pass forgets, with what they showed.)
    let mut forgotten: Vec<(u32, (std::sync::Arc<crate::shadow::Shadow>, u64, u64))> = Vec::new();
    let slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
        if follow {
            ranges.forget_part_slots(part, parts, &mut forgotten);
        } else if lean {
            ranges.forget_part_into(part, parts, &mut old);
        } else {
            ranges.forget_part(part, parts);
        }
        let mut slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror(index, heap.handle(index)?, true)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    });
    // (With the book, of the slots forgotten: whether each was looked at
    // again.)
    let mut again = vec![false; forgotten.len()];
    let mut copies_changed = 0u64;
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        if follow {
            // What the slot showed before this pass: forgotten by it, or
            // in `ranges` still.
            let before = match forgotten.binary_search_by_key(&index, |f| f.0) {
                Ok(i) if !again[i] => {
                    again[i] = true;
                    Some(&forgotten[i].1)
                }
                _ => ranges.get(index),
            };
            copies_changed += u64::from(book.change(index, before, range.as_ref()));
        }
        if lean {
            old.extend(ranges.replace(index, range));
        } else {
            ranges.set(index, range);
        }
    }
    if follow {
        // Forgotten and not looked at again: they show nothing now.
        for ((slot, range), looked) in forgotten.iter().zip(&again) {
            if !looked {
                copies_changed += u64::from(book.change(*slot, Some(range), None));
            }
        }
        old.extend(forgotten.into_iter().map(|(_, range)| range));
    }
    if !old.is_empty() {
        crate::host::drop_later_any(Box::new(old));
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let mut views = 0u32;
    if booked && !follow {
        book.rebuild(ranges);
        SPANS_KEPT_COUNTS[2].fetch_add(1, Ordering::Relaxed);
    }
    let from_book = (booked && keep == SpansKept::On).then(|| {
        SPANS_KEPT_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        SPANS_KEPT_COUNTS[1].fetch_add(copies_changed, Ordering::Relaxed);
        views = book.views;
        book.spans()
    });
    let spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = if let Some(spans) = from_book {
        spans
    } else if lean {
        // (Slots next to each other mostly show the same copy: the table
        // of copies is asked only where the copy changes.)
        let mut at: crate::host::ByCopy<usize> = Default::default();
        let mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Vec::new();
        let (mut last, mut last_key) = (usize::MAX, 0usize);
        for (shadow, from, to) in ranges.ranges() {
            views += 1;
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if key != last_key || last == usize::MAX {
                last = *at.entry(key).or_insert_with(|| {
                    spans.push((shadow.clone(), *from, *to));
                    spans.len() - 1
                });
                last_key = key;
            }
            let span = &mut spans[last];
            span.1 = span.1.min(*from);
            span.2 = span.2.max(*to);
        }
        spans
    } else {
        let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Default::default();
        for (shadow, from, to) in ranges.ranges() {
            views += 1;
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
            span.1 = span.1.min(*from);
            span.2 = span.2.max(*to);
        }
        spans.into_values().collect()
    };
    // `check`: the book against the sum, copy for copy.
    if booked && keep == SpansKept::Check {
        SPANS_KEPT_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        SPANS_KEPT_COUNTS[1].fetch_add(copies_changed, Ordering::Relaxed);
        let keyed = |s: &[(std::sync::Arc<crate::shadow::Shadow>, u64, u64)]| {
            let mut k: Vec<(usize, u64, u64)> = s.iter().map(|(c, f, t)| (std::sync::Arc::as_ptr(c) as usize, *f, *t)).collect();
            k.sort_unstable();
            k
        };
        if keyed(&book.spans()) != keyed(&spans) || book.views != views {
            let n = SPANS_KEPT_COUNTS[3].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(n, kept = book.copies.len(), summed = spans.len(), "the heap pass's spans kept slot by slot differ from their sum (VICTORY_HEAP_SPANS_KEPT=check)");
            }
            // (Made anew from the slots: the next pass follows that.)
            book.rebuild(ranges);
        }
    }
    let bytes: u64 = spans.iter().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(spans.len());
    let mut next_unwatched = std::collections::HashMap::new();
    for (shadow, from, to) in spans.iter() {
        if every > 1 && shadow.unwatched() {
            let id = shadow.id();
            if let Some(&(last, low, high)) = unwatched.get(&id)
                && frame >= last && frame - last < every && low <= *from && *to <= high
            {
                next_unwatched.insert(id, (last, low, high));
                continue;
            }
            next_unwatched.insert(id, (frame, *from, *to));
        }
        found.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
    }
    *unwatched = next_unwatched;
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies = spans.len(),
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        // The old state let go of on a thread of ours (`crate::host::drop_later_any`).
        crate::host::drop_later_any(Box::new(std::mem::take(self)));
        // With the room an earlier recording's tables grew (`VICTORY_STATE_POOL`).
        if state_pool() {
            Grown::take(self);
        }
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
        self.cache.clear();
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    /// Sets a root view (`kind`: constant buffer, shader resource or
    /// unordered access), unless the host list has that address there.
    fn put_view(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, kind: crate::rootcache::Kind, param: u32, gpu: u64) {
        use crate::rootcache::Kind;
        if !self.cache.descriptor(compute, kind, param, gpu) {
            return;
        }
        // SAFETY: an open list; the caller's address is in live memory.
        unsafe {
            match (compute, kind) {
                (false, Kind::Cbv) => l.SetGraphicsRootConstantBufferView(param, gpu),
                (false, Kind::Srv) => l.SetGraphicsRootShaderResourceView(param, gpu),
                (false, _) => l.SetGraphicsRootUnorderedAccessView(param, gpu),
                (true, Kind::Cbv) => l.SetComputeRootConstantBufferView(param, gpu),
                (true, Kind::Srv) => l.SetComputeRootShaderResourceView(param, gpu),
                (true, _) => l.SetComputeRootUnorderedAccessView(param, gpu),
            }
        }
    }

    /// Sets a root descriptor table, unless the host list has it there.
    fn put_table(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, param: u32, handle: D3D12_GPU_DESCRIPTOR_HANDLE) {
        if !self.cache.descriptor(compute, crate::rootcache::Kind::Table, param, handle.ptr) {
            return;
        }
        // SAFETY: an open list; the handle is in the bound view heap.
        unsafe {
            if compute {
                l.SetComputeRootDescriptorTable(param, handle);
            } else {
                l.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
    }

    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        // (Another host list, or one a pass of ours wrote in.)
        self.cache.clear();
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// What the title set that [`State::replay`] puts on a host list, noted
    /// with no host list there: for a state kept beside a recording that is
    /// translated in parts on several threads (`crate::list::thin`), which
    /// is replayed on each part's host list.
    pub(crate) fn forward_topology(&mut self, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
    }
    pub(crate) fn forward_targets(&mut self, handles: &[u64], depth: u64) {
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
    }
    pub(crate) fn forward_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
    }
    pub(crate) fn forward_scissors(&mut self, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
    }
    pub(crate) fn forward_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
    }
    pub(crate) fn forward_stencil_ref(&mut self, reference: u32) {
        self.stencil = Some(reference);
    }
    pub(crate) fn forward_depth_bounds(&mut self, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
    }

    /// A state with what the title set in this one and nothing of what a
    /// host list was given or what was made for its draws: the state a part
    /// of a recording begins with ([`State::replay`] then puts it on the
    /// part's host list). What the title sets is the pipeline, the heaps,
    /// the root arguments, the vertex and index buffers, and what `replay`
    /// names; everything else in a state is made by the draws of one host
    /// list for that list (its tables and slots, what it has bound).
    pub(crate) fn carried(&self) -> State {
        let mut state = State::default();
        state.pipeline = self.pipeline;
        state.heaps = self.heaps;
        state.graphics.clone_from(&self.graphics);
        state.compute.clone_from(&self.compute);
        state.vertex = self.vertex;
        state.index = self.index;
        state.topology = self.topology;
        state.topology_set = self.topology_set;
        state.target_handles.clone_from(&self.target_handles);
        state.depth_handle = self.depth_handle;
        state.targets_set = self.targets_set;
        state.viewports.clone_from(&self.viewports);
        state.scissors.clone_from(&self.scissors);
        state.blend = self.blend;
        state.stencil = self.stencil;
        state.depth_bounds = self.depth_bounds;
        state
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        // Read by nothing: says the table is made afresh as before.
        if kind == victory_shader::emit::USER_TABLE_KEPT {
            return 0;
        }
        // `bind` sets it (`State::table_cbvs`); for the reports, what it set.
        if kind == victory_shader::emit::USER_TABLE_CBV {
            #[cfg(feature = "diagnostics")]
            if let Some(&(_, _, index)) = self.apart_bound.iter().find(|a| (a.0, a.1) == (slot, dword)) {
                return index;
            }
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        draw_census::note(self.depth, &self.targets);
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        if count > 0 {
            let mut keys = [(0u64, 0u32, 0u32); 32];
            for (key, view) in keys.iter_mut().zip(&views[..count]) {
                *key = (view.BufferLocation, view.SizeInBytes, view.StrideInBytes);
            }
            if count > keys.len() || self.cache.vertex(&keys[..count]) {
                // SAFETY: an open list; the views name live host buffers.
                unsafe { l.IASetVertexBuffers(0, Some(&views[..count])) };
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            if self.cache.index((view.BufferLocation, view.SizeInBytes, view.Format.0)) {
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        // (Clears the cache if the switch changed since the last call.)
        self.cache.sync();
        // What the dynamic slots made from here on view is this list's to
        // keep (`crate::descriptor::host::keep_by_list`).
        let _keeping = crate::descriptor::host::keeping(list);
        let l = &list.list;
        #[cfg(feature = "diagnostics")]
        self.apart_bound.clear();
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VICTORY_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        let fallback = crate::host::fallback_heaps();
        if (fallback && !self.host_heaps_set) || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if fallback && view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if fallback && sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: Vec<Option<ID3D12DescriptorHeap>> = Vec::with_capacity(2);
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if !heaps.is_empty() {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
            self.cache.heaps_changed();
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            // A root signature set drops the arguments of its side.
            self.cache.side_changed(compute);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            // (The stand-in for the indirect light and the light probe find
            // views in the tables made here by themselves: theirs are made
            // whole, `VICTORY_TABLE_CBV_SKIP`.)
            let whole = stage.shader.ambient.is_some() || stage.shader.probe.is_some();
            let made = self.tables(list, &t.tables, compute, whole);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                NO_SLOTS[0].fetch_add(1, Ordering::Relaxed);
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            // The constant buffers of tables it reads through slots of
            // their own (`VICTORY_TABLE_CBV_APART=1`).
            let apart = self.table_cbvs(list, &t.tables, compute);
            if apart.iter().any(|a| a.1 == u32::MAX) {
                NO_SLOTS[1].fetch_add(1, Ordering::Relaxed);
                once!("a draw whose table's constant buffer found no free slot is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() || stage.shader.probe.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] = match kind {
                            victory_shader::emit::USER_TABLE_CBV => {
                                apart.iter().find(|a| a.0 == u.index).map_or(0, |a| a.1)
                            }
                            // Larp's contract: the first thread group of
                            // this part of a dispatch (none runs in parts
                            // here), and the dwords that name a structure
                            // view, which nothing reads.
                            k if t.larp
                                && (k == crate::shader_replace::USER_GROUP_BASE_OURS
                                    || (crate::shader_replace::USER_RTAS_OURS..crate::shader_replace::USER_RTAS_OURS + 4).contains(&k)) =>
                            {
                                0
                            }
                            _ => self.host_word(compute, kind, u.slot, u.dword, memory.as_ref()),
                        };
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                if stage.user_view {
                    // A root constant buffer for room (`fit_user_data`): the
                    // values in upload memory the list holds, as they are
                    // now (root constants are taken at this point too).
                    let Some((_, gpu, to)) = list.scratch_held(u64::from(dwords) * 4) else {
                        once!("a draw whose user data found no upload memory is dropped");
                        return false;
                    };
                    // SAFETY: `to` is mapped upload memory of at least
                    // `dwords` dwords the list holds until it is reset,
                    // written by nothing else; `values` has `dwords` dwords.
                    unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), to.cast::<u32>(), values.len()) };
                    self.put_view(l, compute, crate::rootcache::Kind::Cbv, param, gpu);
                } else if self.cache.constants(compute, param, values) {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // (The directory lives as long as the process
                            // and the list holds it.)
                            self.put_view(l, compute, crate::rootcache::Kind::Srv, param, m.directory);
                        }
                        continue;
                    }
                    if srv && t.larp && (crate::shader_replace::RTAS..crate::shader_replace::RTAS + 4).contains(&slot) {
                        // Larp's contract: the host top level of the
                        // structure view the program's ray queries trace,
                        // the view its user-data dword of that number names
                        // (a null structure without one: every ray misses).
                        let kind = RootType::Other(crate::shader_replace::USER_RTAS_OURS + u32::from(slot - crate::shader_replace::RTAS));
                        let address = t
                            .host
                            .user_data
                            .iter()
                            .find(|u| u.root == kind)
                            .map_or(0, |u| self.view_address(compute, u.slot, u.dword));
                        let gpu = if t.rays_miss || t.tracer.is_some_and(crate::rt::missing) { 0 } else { crate::rt::structure(list, address) };
                        crate::rt::bound(gpu != 0);
                        if let Some(n) = t.tracer {
                            crate::rt::bound_for(n, slot - crate::shader_replace::RTAS, address, gpu != 0);
                        }
                        self.put_view(l, compute, crate::rootcache::Kind::Srv, param, gpu);
                        continue;
                    }
                    if srv && t.larp && (slot == crate::shader_replace::TABLES || slot == crate::shader_replace::SHIFTS) {
                        // Larp's contract: the lists its tables are read
                        // through (each of our slots names itself) and the
                        // bytes a raw view begins early by (ours begin where
                        // the console's do).
                        match larp_tables() {
                            Some([lists, shifts]) => {
                                let gpu = if slot == crate::shader_replace::TABLES { lists } else { shifts };
                                self.put_view(l, compute, crate::rootcache::Kind::Srv, param, gpu);
                            }
                            None => {
                                once!("a replacement shader without its table lists: the draw is dropped");
                                return false;
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // (The table lives as long as the heap the list
                            // holds.)
                            // (A program of larp's translation: the strides
                            // alone, `descriptor::host::LARP_STRIDES`.)
                            Some(gpu) => {
                                let at = if t.larp { u64::from(crate::descriptor::host::LARP_STRIDES) } else { 0 };
                                self.put_view(l, compute, crate::rootcache::Kind::Srv, param, gpu + at)
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    let kind = if srv { crate::rootcache::Kind::Srv } else { crate::rootcache::Kind::Cbv };
                    self.put_view(l, compute, kind, param, gpu);
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if t.larp && slot >= crate::shader_replace::RTAS && slot != victory_shader::emit::SLOT_FAULTS {
                    // Larp's contract, for a replacement that reads the hit
                    // triangle's positions: its top levels' instance arrays
                    // (u248 to u251), the pool (u254) and the counters
                    // (u252): `crate::rt::positions`.
                    let Some([none, pool, counts]) = crate::rt::positions() else {
                        // (Not filled yet: the world's first frames.)
                        return false;
                    };
                    let gpu = match slot {
                        254 => pool,
                        252 => counts,
                        // The instance array of the top level bound at
                        // t<slot>: the structure view its user-data dword
                        // names.
                        _ => {
                            let kind = RootType::Other(crate::shader_replace::USER_RTAS_OURS + u32::from(slot - crate::shader_replace::RTAS));
                            let address = t
                                .host
                                .user_data
                                .iter()
                                .find(|u| u.root == kind)
                                .map_or(0, |u| self.view_address(compute, u.slot, u.dword));
                            crate::rt::instance_array(address).unwrap_or(none)
                        }
                    };
                    self.put_view(l, compute, crate::rootcache::Kind::Uav, param, gpu);
                    continue;
                }
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // (The buffer lives as long as the process and
                        // the list holds it.)
                        self.put_view(l, compute, crate::rootcache::Kind::Uav, param, m.faults);
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, self.pipeline);
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            self.put_view(&list.list, compute, crate::rootcache::Kind::Uav, param, gpu);
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        self.put_table(&list.list, compute, param, handle);
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find_stream(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        self.put_table(&list.list, compute, param, handle);
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        // (`VICTORY_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        let last = if per_heap { &host.buffer_frame } else { &FRAME };
        if last.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host()
                        .filter(|h| !per_heap || h.strides_gpu() == Some(gpu))
                        .map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        self.heap_textures(list, heap, host);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        self.heap_textures(list, heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        // Diagnostics: a known delay here in A/B phases that name
        // `VICTORY_PROBE_HEAP_TEXTURES` says whether this pass is on the frame's
        // path (redesign plan step 9).
        #[cfg(feature = "diagnostics")]
        crate::cores::probe("VICTORY_PROBE_HEAP_TEXTURES", 5000);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                // (`VICTORY_RESIDENCY=1` with 32 GiB of RAM or less: 128 MiB.)
                if crate::residency::limited_host_ram() { base.min(128 << 20) } else { base }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let baking = crate::texture::BAKING.get();
        let (mut due, census) = host.texture_slots_due(frame, if baking { 1 << 16 } else { 4096 });
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        // (`took` is since the last pass, of any heap and list: several a
        // frame, so this was often 256 frames, 13-18 s at 14-20 frames a
        // second; `VICTORY_TEXTURE_LOOK_MS` counts by the frame's time.)
        let most = match look_ms() {
            Some(ms) => (ms / frame_ms(frame, now)).clamp(1, 256),
            None => (4000 / took).clamp(16, 256),
        };
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        // How long, see [`stage_span`]; `VICTORY_TEXTURE_STAGE_MS=<n>` sets
        // it as before (250 was the rule, three times that with a backlog).
        static SPAN_MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked_ms = *SPAN_MS
            .get_or_init(|| std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()));
        // (Diagnostics: the old rule in the A/B phases that name the switch.)
        #[cfg(feature = "diagnostics")]
        let asked_ms = if crate::ab::pick("VICTORY_STAGE_OLD") == Some(true) { Some(250) } else { asked_ms };
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes (and, where the time
        // is set, the time) until it drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the
        // plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let backlog = catchup && on_time >= 1024;
        // The short time only once the world has been drawn for a while
        // ([`world_settled`]): while it loads, and in its first frames, the
        // pass has the time it always had.
        let settled = world_settled(frame);
        let span = match asked_ms {
            None if settled => stage_span(census[1]),
            asked => {
                let ms = asked.unwrap_or(250);
                std::time::Duration::from_millis(if backlog { ms * 3 } else { ms })
            }
        };
        let per_frame = if backlog { per_frame * 3 } else { per_frame };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox: the frame's ceiling while
        // the system is short of memory, after the catch-up and early budgets;
        // not for a bake, which samples its textures at once.)
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        let mut served = true;
        for (index, write) in due {
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                served = false;
                break;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => {
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks + 1, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(&desc);
                let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // (`VICTORY_RESIDENCY=1`: no new host texture or staging while
            // commit is short; after the unmapped slots above were let go.)
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let shows_other = !baking
                && crate::resource::held_only()
                && heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && crate::descriptor::host::show_after()
                && heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let view = heap.handle(index).and_then(|handle| {
                if shows_other || late { crate::descriptor::view(handle) } else { host.mirror(index, handle, true) }
            });
            let at_once = || {
                if late && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && crate::texture::unchanged(resource, first);
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if shows_other && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
                // Its bytes are in, or on the way there in a list before.
                if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_show_after(list, index, handle);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_ahead(job, index, handle);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                let _ = crate::residency::take_staging_deferred();
                readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            // A staging buffer refused or put off (`crate::residency`) leaves
            // the slot due: marking it served would lose its only retry.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if let Some((since, waited, away)) = host.texture_slot_since(index) {
                use crate::texlate::{Kind, note};
                note(if waited { Kind::Waited } else { Kind::Ready }, since);
                note(Kind::Noticed, away);
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                host.texture_slot_flip(list, index, handle);
            }
            if late && let Some(handle) = heap.handle(index) {
                host.texture_slot_show_after(list, index, handle);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::counts::add(&HEAP_PLACES[1][(index as usize >> 16).min(TABLE_PLACE_BUCKETS - 1)], 1);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::counts::add(&HEAP_PLACES[1][(index as usize >> 16).min(TABLE_PLACE_BUCKETS - 1)], 1);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
        if baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_dispatch(self.pipeline as This, [x, y, z]);
        // Diagnostics (`VICTORY_RT_PREP_CENSUS=1`): the unordered buffer
        // views in its tables' first sixteen slots, for the census.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::rt_census_on() {
            let mut stores: Vec<(u64, u64)> = Vec::new();
            for root in &self.compute {
                if let Root::Table(a) = root {
                    for k in 0..16u64 {
                        let Some(view) = crate::descriptor::view(a + k * 32) else { continue };
                        let unordered = matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..));
                        if unordered && let Some(range) = crate::descriptor::host::buffer_range(&view) {
                            stores.push(range);
                        }
                    }
                }
            }
            crate::pipeline::rt_census_dispatch(self.pipeline as This, &stores);
        }
        // Diagnostics (`VICTORY_DISPATCH_ROOTS=<shader hash>`): what the
        // first 48 dispatches of that shader after frame 3,000 were given:
        // root views with their buffers, and the first slots of its tables.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::dispatch_listed(self.pipeline as This) {
            use std::fmt::Write;
            let mut text = format!("dispatch {x}x{y}x{z} roots:");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " | {slot}=table {a:#x}:");
                        for k in 0..6u64 {
                            match crate::descriptor::view(a + k * 32) {
                                Some(view) => {
                                    let v = format!("{view:?}");
                                    let _ = write!(text, " [{k}] {}", &v[..v.len().min(150)]);
                                }
                                None => {
                                    let _ = write!(text, " [{k}] -");
                                }
                            }
                        }
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " | {slot}=constants {:x?}", &v[..v.len().min(16)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " | {slot}=view {a:#x}");
                        if let Some((start, len)) = crate::shadow::extent(*a) {
                            let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                        }
                    }
                }
            }
            tracing::info!("{text}");
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        // Host ray tracing: a program of our own translation that walks a
        // structure (it takes a structure view's address) has none to walk:
        // the title's structure memory holds nothing. Counted by program.
        if crate::rt::on()
            && let Some((hash, places)) = crate::pipeline::address_taker(self.pipeline as This)
        {
            let structure = places.iter().any(|&(slot, dword)| match self.roots_ref(true).get(usize::from(slot)) {
                Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                    .is_some_and(|v| matches!(v, crate::descriptor::View::Shader(_, Some(d)) if d[1] == 11)),
                _ => false,
            });
            if structure {
                crate::rt::walker(hash, [x, y, z]);
            }
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
                self.cache.constant_set(true, param);
            }
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.cache.side_changed(true);
        }
        if p.stages.first().is_some_and(|s| s.shader.probe.is_some()) {
            self.light_probe(list, p, true);
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let entry = |kind: ResourceType, at: (u8, u32)| self.table_view(t, true, kind, at);
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
        };
        let image = entry(ResourceType::Uav, at);
        let depth = match role {
            Role::Resolve => entry(ResourceType::Srv, DEPTH),
            Role::Radiance | Role::Air => image,
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || (seen.Width, seen.Height) != (of.Width, of.Height) || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        })
    }

    /// The view a shader of the bound pipeline reads through a table, at
    /// (root parameter, dwords into the table): its texture's or buffer's
    /// description and its place in the bound view heap. Tables made afresh
    /// for the draw are found where they were made (`ambient_tables`).
    fn table_view(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
            View::Shader(r, _) | View::Unordered(r, ..) => r,
            _ => return None,
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The place in the bound view heap of the view a shader of the bound
    /// pipeline reads through a table at (root parameter, dwords into the
    /// table), whatever it views (buffers too).
    fn table_handle(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some(heap.gpu_handle((start + offset * 4) / 32))
    }

    /// The light probe after a draw or dispatch (`crate::lightprobe`).
    fn light_probe(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        use crate::lightprobe::{AVERAGE, BEFORE, LUX_IN, LUX_OUT, Role};
        let Some(stage) = p.stages.iter().find(|s| s.shader.probe.is_some()) else {
            return;
        };
        let t = stage.translated();
        let done = match (stage.shader.probe, compute) {
            (Some(Role::Exposure), false) => match (
                self.table_handle(t, false, ResourceType::Srv, AVERAGE),
                self.table_handle(t, false, ResourceType::Srv, BEFORE),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_exposure(list, a, b),
                _ => {
                    once!("light probe: the exposure program's inputs are not where they were");
                    false
                }
            },
            (Some(Role::Lux), true) => match (
                self.table_handle(t, true, ResourceType::Srv, LUX_IN),
                self.table_handle(t, true, ResourceType::Uav, LUX_OUT),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_lux(list, a, b),
                _ => {
                    once!("light probe: the lux program's views are not where they were");
                    false
                }
            },
            _ => false,
        };
        if done {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.cache.side_changed(true);
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            // What the view shows was brought up to date in this list for a
            // shader that reads it, and nothing changed in the list since:
            // not again ([`entry_once`]). The host slot is made either way
            // (`mirror` above): the title has the table at a new address for
            // every draw, the views in it are the same few.
            let key = (u.kind == ResourceType::Srv && entry_once() && ready_once()).then(|| {
                // SAFETY: a descriptor slot in title memory, which `mirror`
                // read just now.
                let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let tested = TESTED_DEPTH.get().0;
                let mut h = RecordHash::default();
                h.add(words);
                h.add([tested as u32, (tested >> 32) as u32, u32::from(compute)]);
                h.0
            });
            let known = key.and_then(|key| self.entry_ready.get(&key).copied()).filter(|known| known.0 == list.epoch());
            #[cfg(feature = "diagnostics")]
            if key.is_some() {
                crate::counts::add(&ENTRY_ONCE[usize::from(known.is_some())], 1);
            }
            match (key, known) {
                (_, Some((_, depth))) => {
                    if depth {
                        let tested = TESTED_DEPTH.get();
                        TESTED_DEPTH.set((tested.0, true));
                    }
                }
                (Some(key), None) => {
                    let before = TESTED_DEPTH.get();
                    TESTED_DEPTH.set((before.0, false));
                    readable(list, u.kind, &view);
                    let depth = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((before.0, before.1 || depth));
                    if self.entry_ready.len() >= 16384 {
                        self.entry_ready.clear();
                        self.entry_done.clear();
                    }
                    self.entry_ready.insert(key, (list.epoch(), depth));
                    self.entry_done.push(key);
                }
                (None, None) => readable(list, u.kind, &view),
            }
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
    }

    /// The constant buffers of tables a shader reads through slots of their
    /// own (`TablePlan::cbvs`, `victory_shader::emit::table_cbvs_apart`): by
    /// user-data dword, the dynamic slot made for each (`u32::MAX`: none
    /// could be had, the draw must not run). Its bytes are copied at
    /// submission as those of a table made afresh are ([`constant_slot`]):
    /// one slot instead of the whole table's, whose other views the shader
    /// reads where the title has them ([`State::tables`]). Within a list the
    /// same constant buffer (heap, address, bytes) keeps its slot while the
    /// list writes no title memory.
    fn table_cbvs(&mut self, list: &HostList, plan: &TablePlan, compute: bool) -> Few<(u32, u32), 4> {
        let mut out = Few::default();
        if plan.cbvs.is_empty() {
            return out;
        }
        let writes = list.title_writes();
        for &(slot, dword, user) in &plan.cbvs {
            let index = self.table_cbv(list, compute, slot, dword, writes);
            #[cfg(feature = "diagnostics")]
            self.apart_bound.push((slot, dword, index));
            out.push((user, index));
        }
        out
    }

    /// One of [`State::table_cbvs`]: the slot for the constant buffer at
    /// dword `dword` of the table in root parameter `slot`; `writes` the
    /// list's [`HostList::title_writes`]. A record that names no constant
    /// buffer is made as a table made afresh makes it (any other view in
    /// place, a null view for none); without a table or a view heap the
    /// shader reads slot 0, as it read the title's offsets before.
    fn table_cbv(&mut self, list: &HostList, compute: bool, slot: u8, dword: u32, writes: u64) -> u32 {
        // The slot the shader read at the table's base plus its offset.
        let handle = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => Some(table + u64::from(dword / 8) * 32),
            _ => {
                once!(slot, "a shader reads a constant buffer of a table the title did not set: a null view");
                None
            }
        };
        let heap = handle
            .and_then(|h| self.heap_of(h))
            .filter(|h| !h.samplers())
            .or_else(|| (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This)));
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!(slot, "a shader reads a constant buffer of a table without a host view heap");
            return 0;
        };
        let at = std::ptr::from_ref(heap) as usize;
        let view = handle.and_then(crate::descriptor::view);
        if let Some(View::Constant(address, size)) = view {
            let key = (at, address, size);
            if let Some(&(index, made_at)) = self.table_cbv_slots.get(&key)
                && made_at == writes
            {
                #[cfg(feature = "diagnostics")]
                crate::counts::add(&APART[2], 1);
                return index;
            }
            let Some(index) = host.dynamic(1) else {
                return u32::MAX;
            };
            self.dynamic.push((at, index, 1));
            constant_slot(list, heap, host, address, size, index);
            self.table_cbv_slots.insert(key, (index, writes));
            #[cfg(feature = "diagnostics")]
            crate::counts::add(&APART[1], 1);
            return index;
        }
        let Some(index) = host.dynamic(1) else {
            return u32::MAX;
        };
        self.dynamic.push((at, index, 1));
        match view {
            Some(view) => {
                host.make_at(index, &view);
                readable(list, ResourceType::Cbv, &view);
            }
            None => {
                host.make_null(index);
                if handle.is_some() {
                    once!(slot, "a table entry without a view");
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::counts::add(&APART[1], 1);
        index
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    ///
    /// With `VICTORY_TABLE_CBV_APART=1` a table whose constant buffers the
    /// shader reads through slots of their own ([`State::table_cbvs`]) is
    /// not made afresh for them: its other entries are mirrored in the
    /// title's slots, as a table without a constant buffer's are.
    ///
    /// `whole`: the tables are made with all their slots whatever
    /// [`cbv_skip`] says (host code of ours reads views in them).
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        whole: bool,
    ) -> Few<(u8, u32), 16> {
        // (Until the tables are made: what a constant buffer's slot is.)
        struct Raw(bool);
        impl Drop for Raw {
            fn drop(&mut self) {
                RAW_CONSTANTS.set(self.0);
            }
        }
        let _raw = Raw(RAW_CONSTANTS.replace(plan.raw_constants));
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let past = || match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                    heap.host()
                        .is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                }),
                _ => false,
            };
            // A table whose constant buffers the shader reads through slots
            // of their own (`table_cbvs`) is read where the title has it, as
            // one without: unless it has unordered views or views picked by
            // a root constant (made afresh as before), or reaches past the
            // host's heap.
            let in_place = group.has_cbv && group.apart && !group.has_uav && group.indexed.is_empty();
            let needs_snapshot = if in_place {
                let past = past();
                #[cfg(feature = "diagnostics")]
                crate::counts::add(&APART[if past { 6 } else { 0 }], 1);
                past
            } else {
                #[cfg(feature = "diagnostics")]
                if group.has_cbv && victory_shader::emit::table_cbvs_apart() {
                    let why = if !group.apart {
                        3
                    } else if group.has_uav {
                        4
                    } else {
                        5
                    };
                    crate::counts::add(&APART[why], 1);
                }
                group.has_cbv || past()
            };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
            // Diagnostics: where in the title's heap the table lies, by 64 Ki
            // slots: read in place, made afresh past the host heap, made
            // afresh for other reasons ([`TABLE_PLACES`]).
            #[cfg(feature = "diagnostics")]
            if let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot))
                && let Some(heap) = self.heap_of(table)
                && !heap.samplers()
                && let Some(index) = heap.index(table)
            {
                let what = if !needs_snapshot { 0 } else if in_place || !group.has_cbv { 1 } else { 2 };
                let bucket = (index as usize >> 16).min(TABLE_PLACE_BUCKETS - 1);
                crate::counts::add(&TABLE_PLACES[what][bucket], 1);
            }
        }
        // What the tables read in place hold, for this reader: brought up to
        // date once while nothing in the list changes ([`direct_once`]).
        let mut direct_key = None;
        if direct_once() && ready_once() {
            let mut h = RecordHash::default();
            let mut any = false;
            let mut plain = true;
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if selected_slot(&fresh, group.slot) {
                    continue;
                }
                let u = &group.entries[e];
                if group.apart && u.kind == ResourceType::Cbv {
                    continue;
                }
                if group.has_uav || !group.indexed.is_empty() {
                    plain = false;
                    break;
                }
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                let at = table + u64::from(u.table_offset_dwords / 8) * 32;
                h.add([(at >> 32) as u32, at as u32, u.table_offset_dwords]);
                // SAFETY: a descriptor slot in title memory, as the tables
                // made afresh read theirs below.
                h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                any = true;
            }
            if plain && any {
                h.add([std::ptr::from_ref(plan) as usize as u32, (std::ptr::from_ref(plan) as usize >> 32) as u32, u32::from(STORES.get())]);
                let tested = TESTED_DEPTH.get().0;
                h.add([tested as u32, (tested >> 32) as u32, u32::from(compute)]);
                direct_key = Some(h.0);
            }
        }
        let direct_seen = direct_key.and_then(|key| self.direct_ready.get(&key).copied());
        let direct_known = direct_seen.filter(|known| known.0 == list.epoch());
        #[cfg(feature = "diagnostics")]
        if direct_key.is_some() {
            crate::counts::add(&DIRECT_ONCE[usize::from(direct_known.is_some())], 1);
            // (Looked through although the same tables were seen: only the
            // list's epoch had moved.)
            if direct_known.is_none() && direct_seen.is_some() {
                crate::counts::add(&DIRECT_ONCE[2], 1);
            }
        }
        if let Some((_, depth)) = direct_known {
            if depth {
                let tested = TESTED_DEPTH.get();
                TESTED_DEPTH.set((tested.0, true));
            }
        } else {
            let depth_before = TESTED_DEPTH.get();
            if direct_key.is_some() {
                TESTED_DEPTH.set((depth_before.0, false));
            }
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if !selected_slot(&fresh, group.slot) {
                    let u = &group.entries[e];
                    // (Its own slot, `table_cbvs`: the title's holds bytes on 16.)
                    if group.apart && u.kind == ResourceType::Cbv {
                        continue;
                    }
                    self.table_entry(list, u, compute);
                }
            }
            // What the entries gone through changed in the list themselves
            // they need not do again: theirs is the epoch as it is now (as
            // the tables' below).
            if !self.entry_done.is_empty() {
                let now = list.epoch();
                for key in self.entry_done.drain(..) {
                    if let Some(ready) = self.entry_ready.get_mut(&key) {
                        ready.0 = now;
                    }
                }
            }
            if let Some(key) = direct_key {
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                // (The epoch as it is now: what this changed itself it need
                // not do again.)
                if self.direct_ready.len() >= 8192 {
                    self.direct_ready.clear();
                }
                self.direct_ready.insert(key, (list.epoch(), depth));
            }
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = group
                .indexed
                .iter()
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // Whether a table made afresh here may be made from a template,
            // or made one of (`VICTORY_TABLE_TEMPLATES`, see
            // `crate::descriptor::host::TableTemplate`): only where a table
            // found made in the list may skip what its views read (`once`
            // below), its views are kept in the list, and it is not big.
            let templates = crate::descriptor::host::table_templates();
            if templates == TemplateMode::Off && crate::descriptor::host::table_templates_change() {
                crate::descriptor::host::templates_off();
            }
            let once = ready_once() && selected.is_empty() && !group.has_uav;
            let list_views = crate::descriptor::host::list_views();
            let templating = templates != TemplateMode::Off && once && list_views && n <= TEMPLATE_SLOTS_MOST;
            // The table and what its entries hold (record words); for a
            // template, the records but the constant buffers', and the
            // records themselves.
            let mut words: Few<[u32; 3], 16> = Few::default();
            let (key, shape) = {
                let mut h = RecordHash::default();
                let mut shape = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    let record = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    h.add(record);
                    if templating {
                        words.push(record);
                        shape.add(if crate::descriptor::record_is_constant(record) { [u32::MAX, 0, 0] } else { record });
                    }
                }
                // With [`table_by_content`]: whatever its address.
                ((if table_by_content() { heap.start } else { table }, n, h.0), shape.0)
            };
            // Diagnostics (`VICTORY_TABLE_CENSUS=1`): whether a table of
            // these records was made in an earlier frame.
            #[cfg(feature = "diagnostics")]
            if table_census::on() {
                let (mut all, mut views) = (RecordHash::default(), RecordHash::default());
                let mut constants = 0u32;
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory, as above.
                    let record = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    all.add(record);
                    let constant = crate::descriptor::record_is_constant(record);
                    constants += u32::from(constant);
                    views.add(if constant { [u32::MAX, 0, 0] } else { record });
                    if !constant {
                        table_census::note(2, record[0] as u64 ^ (u64::from(record[1]) << 32) ^ (u64::from(record[2]) << 17), 1);
                    }
                }
                table_census::note(0, all.0 ^ u64::from(n), n);
                table_census::note(1, views.0 ^ u64::from(n), n - constants);
            }
            // Whether its constant buffers' own slots are left out
            // ([`cbv_skip`]): a table whose constant buffers the shader reads
            // through slots of their own and nothing through the table's base
            // but the views its entries name, with no views picked by a root
            // constant (which slots those are changes from draw to draw).
            let skip = (!whole && group.apart && group.has_cbv && group.indexed.is_empty() && !templating)
                .then(cbv_skip)
                .filter(|m| *m != CbvSkip::Off);
            // A table made so is this program's only: known by the program
            // too. One made whole before in the list serves it as well.
            let key = match skip {
                Some(CbvSkip::On | CbvSkip::Poison) if !self.fresh_tables.contains_key(&key) => {
                    (key.0, key.1, key.2 ^ (std::ptr::from_ref(plan) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 1)
                }
                // (Larp's contract: its constants are raw views, no other
                // program's table.)
                _ if plan.raw_constants => {
                    (key.0, key.1, key.2 ^ (std::ptr::from_ref(plan) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 2)
                }
                _ => key,
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), TESTED_DEPTH.get().0);
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                #[cfg(feature = "diagnostics")]
                crate::counts::add(&TABLE_HITS, 1);
                // Another table of the same records: its own slots are a
                // table's too (as where it is made, below).
                if table_by_content()
                    && let Some(title) = heap.index(table).filter(|first| first + n <= host.count())
                {
                    for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                        host.slot_tabled(title + k);
                    }
                }
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                if once
                    && known.epoch == list.epoch()
                    && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
                {
                    if *depth {
                        TESTED_DEPTH.set((reader.3, true));
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for k in selected {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    if known.epoch != epoch {
                        known.epoch = epoch;
                        known.ready.clear();
                    }
                    if known.ready.len() < 16 {
                        known.ready.push((reader, depth));
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            // A template for it (see `templating`): of this recording, made
            // at this list epoch for this reader, the same records but the
            // constant buffers'.
            let template_key: Option<crate::descriptor::host::TemplateKey> = templating.then(|| {
                if self.recording == 0 {
                    self.recording = next_recording();
                }
                (std::ptr::from_ref(heap) as usize, n, shape, reader, self.recording)
            });
            let template = template_key.as_ref().and_then(|key| {
                crate::descriptor::host::template_find(key, &words, list.epoch(), templates == TemplateMode::Check)
            });
            // (Diagnostics: what the making of tables costs the frame, by
            // making each cost 10 us more in the phases that ask for it.)
            #[cfg(feature = "diagnostics")]
            crate::cores::probe("VICTORY_PROBE_TABLE", 10);
            let Some(first) = host.dynamic(n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            // Diagnostics: how many of the tables made afresh another list
            // made the same of in this frame already (a table kept across
            // lists would spare those), said every 5 s. Only with
            // `VICTORY_TABLE_SEEN=1` (see `table_seen`); otherwise just the
            // counts, with relaxed atomics.
            #[cfg(feature = "diagnostics")]
            if !table_seen() {
                static MADE: AtomicU64 = AtomicU64::new(0);
                static SLOTS: AtomicU64 = AtomicU64::new(0);
                let made_before = MADE.fetch_add(1, Ordering::Relaxed);
                SLOTS.fetch_add(u64::from(n), Ordering::Relaxed);
                // The clock is looked at every 1,024th table, and only by a
                // thread that finds the lock free.
                if made_before % 1024 == 0 {
                    static SINCE: std::sync::Mutex<Option<(std::time::Instant, u64)>> = std::sync::Mutex::new(None);
                    if let Ok(mut g) = SINCE.try_lock() {
                        let frame = crate::frame::current();
                        let (since, first_frame) = *g.get_or_insert((std::time::Instant::now(), frame));
                        if since.elapsed().as_secs() >= 5 {
                            let f = frame.saturating_sub(first_frame).max(1) as f64;
                            #[cfg(feature = "diagnostics")]
                            {
                                let [named, unnamed, views] = AFRESH_NAMED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / f);
                                tracing::info!(
                                    "slots of tables made afresh per frame, slot by slot: {named:.0} the reader's entries name, {unnamed:.0} they do not ({views:.0} of those hold a view)"
                                );
                            }
                            tracing::info!(
                                "tables made afresh per frame: {:.0} ({:.0} slots); {:.0} found made in their list (VICTORY_TABLE_BY_CONTENT {}; VICTORY_TABLE_SEEN=1 also counts those another list made); {}; {}",
                                MADE.swap(0, Ordering::Relaxed) as f64 / f,
                                SLOTS.swap(0, Ordering::Relaxed) as f64 / f,
                                TABLE_HITS.swap(0, Ordering::Relaxed) as f64 / f,
                                if table_by_content() { "on" } else { "off" },
                                template_text(f),
                                format!("{}; {}", apart_text(f), table_places_line(f))
                            );
                            tracing::info!(
                                "draws dropped per frame for want of free table slots: {:.2} (a table), {:.2} (a table's constant buffer); the highest title slot a view was made at so far: {}",
                                NO_SLOTS[0].swap(0, Ordering::Relaxed) as f64 / f,
                                NO_SLOTS[1].swap(0, Ordering::Relaxed) as f64 / f,
                                crate::descriptor::host::HIGHEST_SLOT.load(Ordering::Relaxed),
                            );
                            kept_line(f);
                            if table_census::on() {
                                tracing::info!("{}", table_census::line(f));
                            }
                            *g = Some((std::time::Instant::now(), frame));
                        }
                    }
                }
            } else {
                static SEEN: std::sync::Mutex<(u64, Option<std::collections::HashSet<(u64, u32, u64)>>, [u64; 4], Option<std::time::Instant>)> =
                    std::sync::Mutex::new((0, None, [0; 4], None));
                let frame = crate::frame::current();
                let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if g.0 != frame {
                    g.0 = frame;
                    g.1 = Some(Default::default());
                    g.2[3] += 1;
                }
                let again = !g.1.get_or_insert_with(Default::default).insert(key);
                g.2[0] += 1;
                g.2[1] += u64::from(again);
                g.2[2] += u64::from(n);
                let since = *g.3.get_or_insert_with(std::time::Instant::now);
                if since.elapsed().as_secs() >= 5 {
                    let [made, again, slots, frames] = g.2;
                    let f = frames.max(1) as f64;
                    tracing::info!(
                        "tables made afresh per frame: {:.0} ({:.0} slots), {:.0} of them the same as one another list made in the frame; {:.0} found made in their list (VICTORY_TABLE_BY_CONTENT {}); {}; {}",
                        made as f64 / f,
                        slots as f64 / f,
                        again as f64 / f,
                        TABLE_HITS.swap(0, Ordering::Relaxed) as f64 / f,
                        if table_by_content() { "on" } else { "off" },
                        template_text(f),
                        format!("{}; {}", apart_text(f), table_places_line(f))
                    );
                    kept_line(f);
                    g.2 = [0; 4];
                    g.3 = Some(std::time::Instant::now());
                }
            }
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            if self.recording == 0 {
                self.recording = next_recording();
            }
            let recording = self.recording;
            // Made from a template: its views' descriptors copied at once,
            // its constant buffers and the slots it does not have made as
            // below, and of its views only what depends on where this table
            // is in the title's heap (its slots are a table's).
            if let Some(template) = &template {
                let copied = host.make_from_template(first, template);
                #[cfg(feature = "diagnostics")]
                {
                    TEMPLATE_MADE.fetch_add(1, Ordering::Relaxed);
                    TEMPLATE_SLOTS.fetch_add(u64::from(copied), Ordering::Relaxed);
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = copied;
                for (k, &made_from) in (0..n).zip(template.slots.iter()) {
                    match made_from {
                        TemplateSlot::Listed { texture, read, .. } => {
                            // (As below for a view kept in the list, but
                            // for its title slot, which is this table's.)
                            if let Some(title) = title_first
                                && texture
                            {
                                host.texture_slot_tabled(title + k, read);
                                if read {
                                    host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                }
                            }
                        }
                        // (A record that names a constant buffer whole is no
                        // view kept in the list: made as below.)
                        TemplateSlot::Constant => {
                            slot_afresh(list, heap, host, group, &selected, table, title_first, recording, false, k, first + k);
                        }
                        TemplateSlot::Again => {
                            slot_afresh(list, heap, host, group, &selected, table, title_first, recording, list_views, k, first + k);
                        }
                    }
                }
                if template.depth {
                    TESTED_DEPTH.set((reader.3, true));
                }
                made.push((slot, first * 32));
                continue;
            }
            // Made slot by slot; and noted as a template if it may be one
            // (see `templating`), with whether a view it read is of the
            // tested depth target, as a table found made notes it.
            let generation = template_key.as_ref().and_then(|_| crate::descriptor::host::views_generation());
            let mut build: Option<Vec<TemplateSlot>> = generation.map(|_| Vec::with_capacity(n as usize));
            let depth_before = TESTED_DEPTH.get();
            if build.is_some() {
                TESTED_DEPTH.set((depth_before.0, false));
            }
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays). (But with
            // [`cbv_skip`] the constant buffers' own slots, which it does not
            // read: `skip` above.)
            #[cfg(feature = "diagnostics")]
            let mut skipped = [0u64; 2];
            for k in 0..n {
                if let Some(mode) = skip
                    && let Some(size) = unread_constant(group, table, k)
                {
                    #[cfg(feature = "diagnostics")]
                    {
                        skipped[0] += 1;
                        skipped[1] += u64::from(size);
                    }
                    match mode {
                        CbvSkip::On => {
                            host.make_null(first + k);
                            continue;
                        }
                        CbvSkip::Poison => {
                            poison_constant(list, host, size, first + k);
                            continue;
                        }
                        // (`count`: made as before.)
                        _ => {}
                    }
                }
                let listed = slot_afresh(list, heap, host, group, &selected, table, title_first, recording, list_views, k, first + k);
                #[cfg(feature = "diagnostics")]
                {
                    let named = group.entry(k).is_some();
                    crate::counts::add(&AFRESH_NAMED[usize::from(!named)], 1);
                    if !named && listed.is_some() {
                        crate::counts::add(&AFRESH_NAMED[2], 1);
                    }
                }
                let Some(slots) = build.as_mut() else {
                    continue;
                };
                let record = words.get(k as usize).copied();
                let made_from = match listed {
                    // (A view the draw reads otherwise than as a shader
                    // resource is gone through for each table: made as
                    // before. So is one whose record changed meanwhile.)
                    Some(l) if Some(l.words) == record && l.kind.is_none_or(|kind| kind == ResourceType::Srv) => {
                        TemplateSlot::Listed { at: l.at, twin: l.twin, texture: l.texture, read: l.kind.is_some() }
                    }
                    Some(_) => TemplateSlot::Again,
                    None if record.is_some_and(crate::descriptor::record_is_constant) => TemplateSlot::Constant,
                    None => TemplateSlot::Again,
                };
                slots.push(made_from);
            }
            #[cfg(feature = "diagnostics")]
            if skipped[0] > 0 {
                crate::counts::add(&CBV_SKIPPED[0], 1);
                crate::counts::add(&CBV_SKIPPED[1], skipped[0]);
                crate::counts::add(&CBV_SKIPPED[2], skipped[1]);
            }
            if let (Some(slots), Some(generation), Some(key)) = (build, generation, template_key) {
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                // (The list epoch as it is now, as for a table found made:
                // what this changed itself a table made from it need not do
                // again.)
                if slots.iter().any(|s| matches!(s, TemplateSlot::Listed { .. })) {
                    crate::descriptor::host::template_insert(key, &words, slots, depth, list.epoch(), generation);
                }
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if rects {
            // (It sets vertex buffers of its own.)
            self.cache.vertices_changed();
        }
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation. (From trustno1-coder/VIctory-NVIDIA.)
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
        if let Some(p) = p
            && p.stages.iter().any(|s| s.shader.probe.is_some())
        {
            self.light_probe(list, p, false);
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.cache.side_changed(true);
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        // Without a lock and without a reference taken, with
        // `VICTORY_SIGNATURE_QUICK` ([`host_signature_quick`]).
        let known = matches!(kind, DRAW | INDEXED | DISPATCH | MESH) && signature_quick();
        let quick = known.then(|| host_signature_quick(kind, stride)).flatten();
        let held;
        let Some(signature) = (match quick {
            Some(signature) => Some(signature),
            None => {
                held = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
                    .then(|| host_signature(kind, stride))
                    .flatten();
                held.as_ref()
            }
        }) else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.cache.side_changed(true);
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.buffers_written();
        } else {
            self.drew(list, Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Whether an indirect execution finds its host command signature without a
/// lock and without taking a reference to it ([`host_signature_quick`];
/// `VICTORY_SIGNATURE_QUICK=1`; off: [`host_signature`] for each, as before;
/// A/B-able).
///
/// Every one of the title's indirect executions, most of its draws (some
/// 3,500 a frame at the boat), took the one lock of [`host_signature`],
/// looked the signature up and took a counted reference to it (an atomic on
/// one object the eight translating threads share), and let go of it after.
/// Profile n8 (the boat) found those threads waiting 3.28 ms a frame for a
/// lock in `list::execute_indirect` itself, whose only locks of its own are
/// that one and the list's state (each list's, which nothing else holds while
/// it records): with threads that get a processor half the time they want
/// one, a lock whose holder is put aside is waited for by the others.
///
/// Measured: frame -0.05 +-0.20 ms (A/B run ab_g56). Off.
fn signature_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        // (Asked at every indirect execution: the number looked up once.)
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_SIGNATURE_QUICK")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SIGNATURE_QUICK").is_some_and(|v| v == "1"))
}

/// The signatures [`host_signature_quick`] has given, by (kind, stride),
/// each kept for the run: the title uses four or five.
static QUICK_SIGNATURES: [std::sync::OnceLock<((u32, u32), ID3D12CommandSignature)>; 16] =
    [const { std::sync::OnceLock::new() }; 16];

/// [`host_signature`], borrowed from [`QUICK_SIGNATURES`]: the first slot that
/// holds it, or the first free one, which is given it (made, or found in
/// [`host_signature`]'s, under its lock: once for each). Every thread looks in
/// the same order, so a signature is found in the first slot given it.
/// `None` if it cannot be made (nothing is kept then, as before) or the
/// slots are all taken by others (the caller asks [`host_signature`]).
fn host_signature_quick(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    for slot in &QUICK_SIGNATURES {
        if let Some((key, signature)) = slot.get() {
            if *key == (kind, stride) {
                return Some(signature);
            }
            continue;
        }
        let made = host_signature(kind, stride)?;
        // (Another thread may have given the slot another one meanwhile.)
        let (key, signature) = slot.get_or_init(|| ((kind, stride), made));
        if *key == (kind, stride) {
            return Some(signature);
        }
    }
    None
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Tables found made already in their list, since the last line.
#[cfg(feature = "diagnostics")]
static TABLE_HITS: AtomicU64 = AtomicU64::new(0);

/// Tables made from a template (`VICTORY_TABLE_TEMPLATES`) and the slots of
/// them copied in one call, since the last line.
#[cfg(feature = "diagnostics")]
static TEMPLATE_MADE: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static TEMPLATE_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Tables of more slots are not made from templates (nor made ones of).
const TEMPLATE_SLOTS_MOST: u32 = 64;

/// A new number for a recording of a list ([`State::recording`]).
fn next_recording() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// For the "tables made afresh" line, over `f` frames: what table
/// templates did (`VICTORY_TABLE_TEMPLATES`). The disagreements of `check`
/// must be 0.
#[cfg(feature = "diagnostics")]
fn template_text(f: f64) -> String {
    let [built, missed, stale, recording, cleared, view, full, off, making, disagreed] =
        crate::descriptor::host::template_counts();
    let per = |n: u64| n as f64 / f;
    let mode = match crate::descriptor::host::table_templates() {
        TemplateMode::Off => "off",
        TemplateMode::On => "on",
        TemplateMode::Check => "check",
    };
    format!(
        "templates (VICTORY_TABLE_TEMPLATES {mode}): {:.0} tables made from one, {:.0} slots of them copied by range; {:.0} made, {:.0} missed (none), {:.0} missed (another epoch or records); dropped: {:.0} another recording, {:.0} views cleared full, {:.0} a view let go, {:.0} too many, {:.0} switched off, {:.0} views changed while made; check disagreements {disagreed}",
        per(TEMPLATE_MADE.swap(0, Ordering::Relaxed)),
        per(TEMPLATE_SLOTS.swap(0, Ordering::Relaxed)),
        per(built),
        per(missed),
        per(stale),
        per(recording),
        per(cleared),
        per(view),
        per(full),
        per(off),
        per(making),
    )
}

/// A slot [`slot_afresh`] made from a view kept in the list
/// ([`crate::descriptor::host::HostHeap::make_listed`]): its record words,
/// where its descriptor is and whether it has a raw twin there, whether it
/// is a texture view, and as what the draw reads it (none: the shader does
/// not name it).
struct ListedSlot {
    words: [u32; 3],
    at: u32,
    twin: bool,
    texture: bool,
    kind: Option<ResourceType>,
}

/// Makes dynamic slot `index` from slot `k` of the title's table at `table`
/// ([`State::tables`]): a view this list made before copied, and what the
/// draw reads of it brought up to date unless nothing changed in the list
/// since; a constant buffer's data copied at submission; any other view
/// made in place. `title_first`: the title's slot of the table's first, if
/// its slots are all the host's. `listed`: views are kept in the list.
#[allow(clippy::too_many_arguments)]
fn slot_afresh(
    list: &HostList,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    group: &TableGroup,
    selected: &[u32],
    table: u64,
    title_first: Option<u32>,
    recording: u64,
    listed: bool,
    k: u32,
    index: u32,
) -> Option<ListedSlot> {
    let slot = group.slot;
    // A view this list has made before: its descriptor copied, and nothing
    // more if nothing changed in the list since.
    if listed
        && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
        // (A constant buffer named whole is never a listed view: make_listed
        // gives None for it, after a look at this thread's map and two
        // probes of it, about 1 ms a frame; the match below copies its data.)
        && !crate::descriptor::record_is_constant(words)
        && let Some((mut listed, at, twin)) = host.make_listed(recording, words, index)
    {
        let kind = group
            .entry(k)
            .map(|u| u.kind)
            .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
        let was = (listed.ready, listed.tabled);
        if let Some(kind) = kind {
            let tested = TESTED_DEPTH.get();
            if kind == ResourceType::Srv && listed.ready.0 == list.epoch() && listed.ready.1 == tested.0 {
                if listed.ready.2 {
                    TESTED_DEPTH.set((tested.0, true));
                }
            } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                TESTED_DEPTH.set((tested.0, false));
                readable(list, kind, &view);
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((tested.0, tested.1 || depth));
                if kind == ResourceType::Srv {
                    listed.ready = (list.epoch(), tested.0, depth);
                }
            }
        }
        if let Some(title) = title_first
            && listed.texture
            && listed.tabled != Some((title + k, kind.is_some()))
        {
            listed.tabled = Some((title + k, kind.is_some()));
            host.texture_slot_tabled(title + k, kind.is_some());
            if kind.is_some() {
                host.mirror_after(list, title + k, table + u64::from(k) * 32);
            }
        }
        if was != (listed.ready, listed.tabled) {
            crate::descriptor::host::note_listed(recording, words, listed);
        }
        return Some(ListedSlot { words, at, twin, texture: listed.texture, kind });
    }
    let used = group.entry(k);
    match crate::descriptor::view(table + u64::from(k) * 32) {
        Some(View::Constant(address, size)) => constant_slot(list, heap, host, address, size, index),
        Some(view) => {
            host.make_at(index, &view);
            let kind = used
                .map(|u| u.kind)
                .or_else(|| selected.binary_search(&k).ok().and_then(|_| view_kind(&view)));
            if let Some(kind) = kind {
                readable(list, kind, &view);
            }
            // The title's slot is a table's: out of the queue of textures
            // picked by index if the draw read it (its texture is up to date
            // now), and made in place as the texture pass would have made it,
            // for a shader that picks it by index all the same.
            if let Some(title) = title_first
                && crate::descriptor::host::is_texture_view(&view)
            {
                host.texture_slot_tabled(title + k, kind.is_some());
                if kind.is_some() {
                    host.mirror_after(list, title + k, table + u64::from(k) * 32);
                }
            }
        }
        None => {
            host.make_null(index);
            if used.is_some() {
                once!(slot, "a table entry without a view");
            }
        }
    }
    None
}

/// Diagnostics (`VICTORY_TABLE_CENSUS=1`): of the tables made afresh, how
/// many hold records a table of an earlier frame held: all of them alike
/// (0), alike but for their constant buffers (1); and of their views one by
/// one (2). What a table kept across frames could be found by.
#[cfg(feature = "diagnostics")]
pub(crate) mod table_census {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_CENSUS").is_some_and(|v| v == "1"))
    }

    const SHARDS: usize = 64;
    /// By kind: the hash and the frame it was last seen in.
    static SEEN: [[Mutex<Option<HashMap<u64, u64>>>; SHARDS]; 3] = [const { [const { Mutex::new(None) }; SHARDS] }; 3];
    /// By kind: seen in an earlier frame, seen in this frame before, never
    /// seen; and the slots of each.
    static COUNTS: [[AtomicU64; 6]; 3] = [const { [const { AtomicU64::new(0) }; 6] }; 3];

    pub(super) fn note(kind: usize, hash: u64, slots: u32) {
        let frame = crate::frame::current();
        let mut shard = SEEN[kind][(hash >> 7) as usize % SHARDS].lock().unwrap_or_else(|e| e.into_inner());
        let map = shard.get_or_insert_with(HashMap::new);
        // (Kept small: what was not seen for 600 frames goes.)
        if map.len() > 400_000 {
            map.retain(|_, last| frame.saturating_sub(*last) < 600);
        }
        let which = match map.insert(hash, frame) {
            Some(last) if last < frame => 0,
            Some(_) => 1,
            None => 2,
        };
        COUNTS[kind][which].fetch_add(1, Relaxed);
        COUNTS[kind][3 + which].fetch_add(u64::from(slots), Relaxed);
    }

    pub(super) fn line(f: f64) -> String {
        let names = ["whole tables", "tables but for their constant buffers", "views"];
        let mut out = Vec::new();
        for (kind, name) in names.iter().enumerate() {
            let c: [f64; 6] = std::array::from_fn(|i| COUNTS[kind][i].swap(0, Relaxed) as f64 / f);
            out.push(format!(
                "{name}: {:.0} as in an earlier frame ({:.0} slots), {:.0} as earlier in this frame ({:.0}), {:.0} new ({:.0})",
                c[0], c[3], c[1], c[4], c[2], c[5]
            ));
        }
        format!("table census per frame (VICTORY_TABLE_CENSUS): {}", out.join("; "))
    }
}

/// Buckets of 64 Ki title heap slots of [`TABLE_PLACES`].
#[cfg(feature = "diagnostics")]
pub(crate) const TABLE_PLACE_BUCKETS: usize = 24;

/// Diagnostics: by the same buckets, slots of the title's view heap marked
/// written (renderer port 2, title stores and our own calls), and textures
/// picked by index from the heap (the heap texture pass).
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_PLACES: [[AtomicU64; TABLE_PLACE_BUCKETS]; 2] =
    [const { [const { AtomicU64::new(0) }; TABLE_PLACE_BUCKETS] }; 2];

/// Diagnostics: tables bound, by where in the title's view heap they lie
/// (buckets of 64 Ki slots) and what was done: read in place, made afresh
/// because they reach past the host heap, made afresh for another reason.
#[cfg(feature = "diagnostics")]
static TABLE_PLACES: [[AtomicU64; TABLE_PLACE_BUCKETS]; 3] =
    [const { [const { AtomicU64::new(0) }; TABLE_PLACE_BUCKETS] }; 3];

/// For the log: [`TABLE_PLACES`] per frame, the buckets that have any.
#[cfg(feature = "diagnostics")]
pub(crate) fn table_places_line(f: f64) -> String {
    let names = ["in place", "past the heap", "afresh otherwise"];
    let mut out = Vec::new();
    for (what, row) in TABLE_PLACES.iter().enumerate() {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .filter_map(|(b, n)| {
                let n = n.swap(0, Ordering::Relaxed) as f64 / f;
                (n >= 1.0).then(|| format!("{}K:{n:.0}", b * 64))
            })
            .collect();
        out.push(format!("{} [{}]", names[what], cells.join(" ")));
    }
    for (what, row) in HEAP_PLACES.iter().enumerate() {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .filter_map(|(b, n)| {
                let n = n.swap(0, Ordering::Relaxed) as f64 / f;
                (n >= 1.0).then(|| format!("{}K:{n:.0}", b * 64))
            })
            .collect();
        out.push(format!("{} [{}]", ["slots marked written", "textures picked by index"][what], cells.join(" ")));
    }
    format!("tables by title heap slot per frame: {}", out.join("; "))
}

/// For the "tables made afresh" line (`VICTORY_TABLE_CBV_APART=1`, see
/// [`State::table_cbvs`]): tables with a constant buffer read where the title
/// has them; slots made for constant buffers apart, and found made in the
/// list; and the tables with one made afresh all the same: the shader may
/// reach one through the table's base (`USER_TABLE_KEPT`, or a spilled
/// program), unordered views, views picked by a root constant, past the host
/// heap.
#[cfg(feature = "diagnostics")]
static APART: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Beside the "tables made afresh" line, over `f` frames: [`APART`], and the
/// host pipelines whose user data went into a root constant buffer to fit
/// (since the start).
#[cfg(feature = "diagnostics")]
fn apart_text(f: f64) -> String {
    let [looked, known, moved] = std::array::from_fn(|i| DIRECT_ONCE[i].swap(0, Ordering::Relaxed) as f64 / f);
    let [by_list, by_list_first] =
        std::array::from_fn(|i| crate::descriptor::host::KEEP_BY_LIST[i].swap(0, Ordering::Relaxed) as f64 / f);
    let [entries, entries_known] = std::array::from_fn(|i| ENTRY_ONCE[i].swap(0, Ordering::Relaxed) as f64 / f);
    let [begun, pooled] = std::array::from_fn(|i| GROWN_TAKEN[i].swap(0, Ordering::Relaxed) as f64 / f);
    let pool = if state_pool() { "on" } else { "off" };
    let direct = format!("draws' tables read in place: {looked:.0} looked through ({moved:.0} of them seen before, the list's epoch moved), {known:.0} found up to date (VICTORY_DIRECT_ONCE); their entries: {entries:.0} brought up to date, {entries_known:.0} found so in the list (VICTORY_ENTRY_ONCE); dynamic slots whose resource their list keeps {by_list:.0}, {by_list_first:.0} of them the list's first of it (VICTORY_KEEP_BY_LIST); recordings begun with an earlier one's emptied tables {pooled:.0} of {begun:.0} (VICTORY_STATE_POOL {pool})");
    if !victory_shader::emit::table_cbvs_apart() {
        return format!("{direct}; constant buffers apart: off");
    }
    let [read_in_place, made, found, kept, uav, indexed, past] =
        std::array::from_fn(|i| APART[i].swap(0, Ordering::Relaxed) as f64 / f);
    let [skip_tables, skip_slots, skip_bytes] = std::array::from_fn(|i| CBV_SKIPPED[i].swap(0, Ordering::Relaxed) as f64 / f);
    let skip_mode = match cbv_skip() {
        CbvSkip::Off => "off",
        CbvSkip::On => "on",
        CbvSkip::Count => "count",
        CbvSkip::Poison => "poison",
    };
    format!(
        "{direct}; constant buffers apart: {read_in_place:.0} tables read in place, {made:.0} slots made for their constant buffers and {found:.0} found made in the list; made afresh all the same: {kept:.0} read through the base, {uav:.0} with unordered views, {indexed:.0} with views picked by a constant, {past:.0} past the host heap; their own slots in tables made afresh left out (VICTORY_TABLE_CBV_SKIP {skip_mode}; with count: would be): {skip_slots:.0} in {skip_tables:.0} tables, {:.1} KB of constant buffers not copied; {} pipelines' user data in a root constant buffer for room",
        skip_bytes / 1024.0,
        crate::pipeline::host::USER_DATA_BY_VIEW.load(Ordering::Relaxed)
    )
}

/// Makes dynamic slot `index` of `host` (`heap`'s) a constant buffer view of
/// the `size` bytes of title memory at `address` as they are when the list is
/// submitted: copied then into upload memory of the list's (the host wants
/// 256-byte alignment, the console 16), or with renderer port 5 shown in
/// place. A null view if no upload memory can be had. For a table made afresh
/// ([`slot_afresh`]) and for a constant buffer a shader reads through a slot
/// of its own ([`State::table_cbvs`]) alike.
fn constant_slot(
    list: &HostList,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    address: u64,
    size: u32,
    index: u32,
) {
    // Renderer port 5: title memory in place is the card's to read where it
    // is; nothing is copied.
    if crate::port_cbv::in_place_on() {
        match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
            Some(shadow) => {
                if host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size) {
                    crate::port_cbv::in_place(size);
                    return;
                }
                crate::port_cbv::copied(false);
            }
            None => crate::port_cbv::copied(true),
        }
    }
    // Larp's contract (`crate::shader_replace`): the program reads the
    // constants as raw bytes through the slot, from byte 0 of a raw view.
    if RAW_CONSTANTS.get() {
        // (All of them: a raw view has no limit of 64 KiB, and the program
        // reads what the console's view shows.)
        let view = u64::from(size).next_multiple_of(256);
        let Some((buffer, gpu, to)) = list.scratch_held(view) else {
            host.null_raw_at(index);
            return;
        };
        let slot = (std::ptr::from_ref(heap) as usize, index);
        list.defer_raw_constants(to, address as *const u8, size as usize, slot);
        // SAFETY: a live buffer.
        let base = unsafe { buffer.GetGPUVirtualAddress() };
        host.raw_at(index, &buffer, gpu - base, view);
        return;
    }
    let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
        host.make_null(index);
        return;
    };
    let slot = (std::ptr::from_ref(heap) as usize, index);
    list.defer_constants(to, address as *const u8, size as usize, slot);
    host.constant_at(index, &buffer, gpu, size);
}

/// The two buffers larp's contract adds for a program with a replacement
/// shader (`crate::shader_replace`), made once: their host addresses.
///
/// - The table lists (`t252`): the program reads the descriptor at byte `b`
///   of a table as the view at the heap slot in dword `(ud + b) / 32` of
///   this buffer, `ud` the table's user-data dword. Ours gives a table's
///   dword as its first host slot times 32, and the slots of one table lie
///   on end, so each dword of the buffer names its own slot.
/// - The shifts (`t253`): the bytes the raw view at a heap slot begins
///   before the console's view. Ours begin where the console's do (a view
///   not on 16 bytes has a copy of its own that does): all zeros.
fn larp_tables() -> Option<[u64; 2]> {
    static MADE: std::sync::OnceLock<Option<[u64; 2]>> = std::sync::OnceLock::new();
    *MADE.get_or_init(|| {
        let host = crate::host::host()?;
        let slots = u64::from(crate::descriptor::host::view_slots());
        let (lists, to) = host.upload_buffer(slots * 4)?;
        // SAFETY: the buffer's mapping, `slots` dwords of it.
        let dwords = unsafe { std::slice::from_raw_parts_mut(to.cast::<u32>(), slots as usize) };
        for (i, d) in dwords.iter_mut().enumerate() {
            *d = i as u32;
        }
        // (The program clamps the slot it asks the shift of to 2^21 - 1.)
        let (shifts, to) = host.upload_buffer(4 << 21)?;
        // SAFETY: the buffer's mapping, all of it.
        unsafe { std::ptr::write_bytes(to, 0, 4 << 21) };
        crate::host::name(&lists, || "larp contract: table lists (each slot names itself)".into());
        crate::host::name(&shifts, || "larp contract: raw views' shifts (none)".into());
        // SAFETY: live buffers, kept for the process's life below.
        let at = unsafe { [lists.GetGPUVirtualAddress(), shifts.GetGPUVirtualAddress()] };
        std::mem::forget(lists);
        std::mem::forget(shifts);
        Some(at)
    })
}

/// What a table made afresh does with the slots of its constant buffers when
/// the shader reads those through slots of their own
/// (`VICTORY_TABLE_CBV_SKIP`; with `VICTORY_TABLE_CBV_APART=1`): `0`, they
/// are made as before (their bytes copied at submission); `1` or unset,
/// they are made null; `count`, made as before, and counted on the "tables
/// made afresh" line as those that would be left out; `poison`, made to show
/// a constant buffer of NaNs (a check: any shader that did read one would
/// draw visibly wrong). Also one of the switches that change while the
/// title runs (`crate::ab`: `1`, or the mode the variable names, in the
/// phases that have its bit).
///
/// Why: with the constant buffers apart, a table that holds one is read in
/// place, and still made afresh, all of its slots, when it reaches past the
/// title slots the host heap has (4,582 tables a frame at the boat, run n17)
/// or holds unordered views (1,464): each of its constant buffers got a slot
/// of upload memory, its bytes copied at the list's submission, by the
/// thread that prepares submissions or a step on the card, and a constant
/// buffer view, though the shader reads that constant buffer through the
/// slot `State::table_cbvs` made for it (which a list makes once for the
/// same bytes: 13,951 of 16,717 found made a frame, n17). Such a table is a
/// shader's whose code reads nothing through the table's base but the views
/// its entries name (`victory_shader::emit::USER_TABLE_KEPT` marks one that
/// may, and then it is not `TableGroup::apart`): the table read in place has
/// its constant buffers' slots left as the title has them already, never
/// brought up to date for a draw, and draws right.
///
/// Measured at the boat: frame -0.39 +-0.20 ms and -0.41 +-0.28 (A/B runs
/// ab_g56 and ab_g58; the means -0.40 and -0.52), the thread that prepares
/// submissions working 1.1 ms a frame less. With `poison` through a whole run
/// with captures (ab_g57): the boat's frames as they are, no white ones; the
/// dark ones only the fades between the opening cutscene's shots.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CbvSkip {
    Off,
    On,
    Count,
    Poison,
}

fn cbv_skip() -> CbvSkip {
    static MODE: std::sync::OnceLock<CbvSkip> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_TABLE_CBV_SKIP").as_deref().map(str::trim) {
        Ok("0") => CbvSkip::Off,
        Ok("count") => CbvSkip::Count,
        Ok("poison") => CbvSkip::Poison,
        _ => CbvSkip::On,
    });
    // (Asked for every table made afresh: the switch's number is looked up
    // once, as `crate::ab::pick` would each time.)
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_TABLE_CBV_SKIP")) {
            return match (crate::ab::on(bit), mode) {
                (false, _) => CbvSkip::Off,
                (true, CbvSkip::Count | CbvSkip::Poison) => mode,
                (true, _) => CbvSkip::On,
            };
        }
    }
    mode
}

/// The bytes of the constant buffer that slot `k` of the title's table at
/// `table` names, if the shader reads it through a slot of its own and the
/// slot itself is none of its views ([`cbv_skip`]): no entry of `group`
/// names it as another kind of view. Only the slots that an entry names as a
/// constant buffer, or whose record names one whole, are looked up.
fn unread_constant(group: &TableGroup, table: u64, k: u32) -> Option<u32> {
    let mut constant = false;
    for u in group.entries.iter().filter(|u| u.table_offset_dwords / 8 == k) {
        if u.kind != ResourceType::Cbv {
            return None;
        }
        constant = true;
    }
    let handle = table + u64::from(k) * 32;
    if !constant && !crate::descriptor::record_at(handle).is_some_and(crate::descriptor::record_is_constant) {
        return None;
    }
    match crate::descriptor::view(handle) {
        Some(View::Constant(_, size)) => Some(size),
        _ => None,
    }
}

/// `VICTORY_TABLE_CBV_SKIP=poison`: dynamic slot `index` shows a constant
/// buffer of `size` bytes (256 at least) that are all NaN, written now into
/// upload memory the list holds; a null view if it has none.
fn poison_constant(list: &HostList, host: &crate::descriptor::host::HostHeap, size: u32, index: u32) {
    let bytes = size.clamp(256, 64 << 10).next_multiple_of(256);
    let Some((buffer, gpu, to)) = list.scratch_held(u64::from(bytes)) else {
        host.make_null(index);
        return;
    };
    // SAFETY: `to` is mapped upload memory of `bytes` bytes (a multiple of
    // 4) that the list holds until it is reset and nothing else writes.
    unsafe { std::slice::from_raw_parts_mut(to.cast::<u32>(), (bytes / 4) as usize).fill(0x7fc0_0000) };
    host.constant_at(index, &buffer, gpu, bytes);
}

/// [`cbv_skip`] since the last line: tables with slots left out (or that
/// would be, `count`), those slots, and their constant buffers' bytes.
#[cfg(feature = "diagnostics")]
static CBV_SKIPPED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics, since the last line: slots of tables made afresh that the
/// reader's used-resource entries name; those they do not name, made all the
/// same (a shader may index past its entries); and of these, the ones the
/// title has a view in.
#[cfg(feature = "diagnostics")]
static AFRESH_NAMED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Beside the "tables made afresh" line, over `f` frames: what the views a
/// thread keeps across recordings (`VICTORY_VIEWS_KEPT`) and the lock-free
/// keep of dynamic slots (`VICTORY_KEEP_FAST`) did. The disagreements of
/// `check` must be 0.
#[cfg(feature = "diagnostics")]
fn kept_line(f: f64) {
    let [same, kept, remade, dropped, made, cleared, differed] = crate::descriptor::host::views_kept_counts();
    let [held, not_held] = crate::descriptor::host::keep_fast_counts();
    let per = |n: u64| n as f64 / f;
    tracing::info!(
        "views per frame (VICTORY_VIEWS_KEPT {}): {:.0} found in their recording, {:.0} kept from an earlier one, {:.0} made anew for another basis, {:.0} dropped (the record names no view or another), {:.0} made first; {} maps cleared full; check disagreements {differed}; dynamic slots holding what they keep already (VICTORY_KEEP_FAST): {:.0} of {:.0}; {}",
        crate::descriptor::host::views_kept_mode(),
        per(same),
        per(kept),
        per(remade),
        per(dropped),
        per(made),
        cleared,
        per(held),
        per(held + not_held),
        crate::descriptor::host::basis_kept_text(f),
    );
}

/// Whether a list knows a table it made by its records alone, not by where
/// the title has it (`VICTORY_TABLE_BY_CONTENT=1`; off: measured no fewer tables, run bo12, they differ by their constant buffers). The title's
/// tables come from its frame allocator, a new address for every draw: 5,000
/// to 9,700 tables of 50,000 to 78,000 slots were made afresh a frame at the
/// boat (run bo11) for some 3,500 draws, each slot a view looked up, made or
/// copied and kept: most of what the threads that translate the title's list
/// calls did. Two tables of the same records show the same views.
fn table_by_content() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_BY_CONTENT").is_some_and(|v| v == "1"))
}

/// Whether the "tables made afresh" line also counts the tables another list
/// made the same of in the frame (`VICTORY_TABLE_SEEN=1`; off by default).
/// That count takes one process-wide lock and a set insert for every fresh
/// table: 10.2 ms a frame of the translating threads at the boat (bop3, about
/// 9,300 tables a frame on 8 threads), for a figure that was 36 a frame (fg2)
/// and has done its job. Off, the line keeps the made and slot counts.
#[cfg(feature = "diagnostics")]
fn table_seen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_SEEN").is_some_and(|v| v == "1"))
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
/// Whether the entries of tables read in place are brought up to date once
/// for a reader while nothing in the list changes, as the tables made afresh
/// are (`VICTORY_DIRECT_ONCE=0` turns it off; on by default). With the
/// constant buffers bound apart (`VICTORY_TABLE_CBV_APART=1`) 4,476 tables a
/// frame are read in place, and every draw mirrored and looked through each
/// entry again: the process ran 579 and 598 ms a frame against 507 without
/// (runs x1, x3 and x2).
fn direct_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_ONCE").is_none_or(|v| v != "0"))
}

/// Whether a view of a table read in place that the list has brought up to
/// date already, for a shader that reads it, is left at that while nothing
/// in the list changes (`VICTORY_ENTRY_ONCE=0`: every entry of a table not
/// seen before is brought up to date again, as before).
///
/// [`direct_once`] knows a draw's tables only as a whole: where they are,
/// what all their entries hold and who reads. The title has a draw's tables
/// at new addresses every time, so 1,066 of 3,621 draws a frame went through
/// all their entries (profile p13, the boat), and each entry looked up its
/// buffer's copy, its texture's host copy and state again: 21 ms a frame of
/// the translating threads, against 5 for the tables made afresh, whose
/// views the list knows one by one (`slot_afresh`).
fn entry_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ENTRY_ONCE").is_none_or(|v| v != "0"))
}

/// Diagnostics: entries of tables read in place asked about
/// ([`entry_once`]), by whether they were found brought up to date, since
/// the last line.
#[cfg(feature = "diagnostics")]
static ENTRY_ONCE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Diagnostics: draws whose tables read in place were looked through, and
/// those found brought up to date ([`direct_once`]), since the last line.
#[cfg(feature = "diagnostics")]
static DIRECT_ONCE: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            // The texture's host copy and twin, found once for the three
            // asks below (each looked the texture up again under its lock:
            // 1.2 ms a frame of the translating threads).
            // `VICTORY_HOST_PAIR_ONCE=0`: each asks, as before.
            let pair = if aliased || !host_pair_once() { None } else { crate::resource::host_pair(*resource as This) };
            let asked;
            let copy = if host_pair_once() {
                pair.as_ref().map(|(copy, _)| copy)
            } else {
                asked = if aliased { None } else { crate::resource::host_copy(*resource as This) };
                asked.as_ref()
            };
            if let Some(t) = copy
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            match &pair {
                Some((depth, twin)) => {
                    if let Some(twin) = twin {
                        list.twin_use_with(depth.clone(), twin.clone(), false, false);
                    }
                }
                None => {
                    list.twin_use(*resource as This, false, false);
                }
            }
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            match pair {
                Some((copy, _)) => crate::list::ensure_state_copy(list, copy, state),
                None => crate::list::ensure_state(list, *resource as This, state),
            }
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VICTORY_TEXTURE_LOOK_MS`; unset: about
/// four seconds counted in passes, as before). The looks back off 1, 2, 4,
/// ... frames up to it. Measured (run light-22, `crate::texlate`): from
/// the last look that found a slot's memory away to its upload, half under
/// 0.5 s but nine in ten under 32 s: the memory had come long before.
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = std::env::var("VICTORY_TEXTURE_LOOK_MS").ok()?.trim().parse::<u64>().ok().filter(|&ms| ms > 0)?;
        tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_MS)");
        Some(ms)
    })
}

/// The milliseconds of a frame lately (a mean over the last frames), from
/// the pass's frame number and clock.
fn frame_ms(frame: u64, now: u64) -> u64 {
    use std::sync::Mutex;
    static LAST: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 50.0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was_frame, was_ms, mean) = *last;
    if frame > was_frame {
        if was_frame != 0 {
            let each = now.saturating_sub(was_ms) as f64 / (frame - was_frame) as f64;
            last.2 = mean * 0.9 + each.clamp(1.0, 2000.0) * 0.1;
        }
        last.0 = frame;
        last.1 = now;
    }
    (last.2 as u64).max(1)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
/// How long one pass over the textures picked by index
/// ([`State::heap_textures`]) may take with `due` slots due: 6 ms, and a
/// millisecond more for every 1,024 slots past 4,096, 40 ms at most.
///
/// The pass runs once a frame inside the translation of the first list that
/// has a shader picking from the heap, and that list is among the first the
/// frame submits. It was allowed 250 ms, and 750 with 1,024 slots due, which
/// a turning camera has all the time (the title streams some 200 textures a
/// frame in and out): at Jason's house, indoors, the pass took 30 to 65 ms
/// of every frame, and the frame went with it (pass 28 ms, frame 70; pass
/// 66 ms, frame 92; run abj26).
///
/// Held to 6 ms in the phases of one run (abj28, 93 phases): the frame
/// -4.99 +-1.37 ms median and -9.92 +-1.65 mean of 65 and 72 (the long
/// frames go: mean and median of those phases are a millisecond apart, of
/// the others seven), the process's processors -59 +-18 ms a frame. What it
/// costs: the queue then holds 4,000 to 6,000 due slots, the oldest written
/// 15 to 18 frames before, against 500 to 1,000 and 8: a texture that
/// streams in shows about half a second later while the camera turns. The
/// slope lets a scene's first backlog (22,000 slots) have 23 ms a frame.
/// The rule as it is, against the old one by phases of one run (abj31, 91
/// phases; `VICTORY_STAGE_OLD` in `VICTORY_AB`): the old one +3.21 +-1.54 ms
/// median, +6.97 +-1.76 mean, nine frames in ten under 134 ms against 103.
///
/// Only once the world has been drawn for a while ([`world_settled`]): in a
/// run where the short time also held while the world loaded (abj29), the
/// picture came up with its colours in coarse steps and stayed so, from the
/// first frame of the world on. The title makes something of its picked
/// textures once, as the world comes up, and they must be there then.
fn stage_span(due: u64) -> std::time::Duration {
    std::time::Duration::from_millis((6 + due.saturating_sub(4096) / 1024).min(40))
}

/// Whether the world has been drawn for [`SETTLED_FRAMES`] frames on end
/// (frames of [`WORLD_DRAWS`] draws and more on average), asked once a frame by the
/// pass over the textures picked by index ([`stage_span`]). Loading screens,
/// menus and videos draw a few dozen things; they, and the world's first
/// frames after them, are not settled.
fn world_settled(frame: u64) -> bool {
    // The frame last asked for, what had been drawn by then, and the frames
    // of the world on end so far.
    static LAST: std::sync::Mutex<(u64, u64, u64)> = std::sync::Mutex::new((0, 0, 0));
    let drawn = DRAWN.load(Ordering::Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    // (Judged over 16 frames and more at a time: the pass comes early in
    // one frame's translation and late in another's, so what was drawn
    // between two passes says little of one frame.)
    let frames = frame.saturating_sub(last.0);
    if frames >= 16 {
        let (streak, _) = settle(last.2, frames, drawn.saturating_sub(last.1));
        *last = (frame, drawn, streak);
    }
    last.2 >= SETTLED_FRAMES
}

/// Draws a frame from which it is one of the world.
const WORLD_DRAWS: u64 = 2000;
/// Frames of the world on end after which it has settled.
const SETTLED_FRAMES: u64 = 120;

/// The frames of the world on end after `frames` more frames in which
/// `drawn` things were drawn, `streak` having come before; and whether
/// those frames were the world's.
fn settle(streak: u64, frames: u64, drawn: u64) -> (u64, bool) {
    let world = drawn / frames.max(1) >= WORLD_DRAWS;
    (if world { streak + frames } else { 0 }, world)
}

fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    #[test]
    fn the_world_settles_after_frames_of_it_on_end() {
        use super::{SETTLED_FRAMES, settle};
        // A loading screen: a few draws a frame.
        assert_eq!(settle(0, 1, 40), (0, false));
        // The world: its frames add up; a pass may be asked every other frame.
        assert_eq!(settle(0, 1, 7000), (1, true));
        assert_eq!(settle(50, 2, 14000), (52, true));
        assert!(settle(SETTLED_FRAMES - 1, 1, 7000).0 >= SETTLED_FRAMES);
        // A menu in between: from the start again.
        assert_eq!(settle(500, 1, 12), (0, false));
    }

    #[test]
    fn a_pass_over_picked_textures_is_short_and_longer_with_a_backlog() {
        let ms = |due| super::stage_span(due).as_millis();
        assert_eq!(ms(0), 6);
        assert_eq!(ms(4096), 6);
        assert_eq!(ms(4096 + 1024), 7);
        assert_eq!(ms(22_000), 23);
        assert_eq!(ms(1_000_000), 40);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }
}

#[cfg(test)]
mod span_book_tests {
    use super::{HeapRanges, SpanBook};
    use std::sync::Arc;

    /// The spans the heap pass sums over its slots (`heap_pass_lean`'s way):
    /// per copy, in the order of the first slot that shows it.
    fn summed(ranges: &HeapRanges<Arc<u64>>) -> Vec<(usize, u64, u64)> {
        let mut spans: Vec<(usize, u64, u64)> = Vec::new();
        for (copy, from, to) in ranges.ranges() {
            let key = Arc::as_ptr(copy) as usize;
            match spans.iter_mut().find(|s| s.0 == key) {
                Some(s) => (s.1, s.2) = (s.1.min(*from), s.2.max(*to)),
                None => spans.push((key, *from, *to)),
            }
        }
        spans
    }

    /// Slots changed at random, a sixteenth forgotten and looked at again,
    /// as passes do: the book kept change by change gives the sum's spans,
    /// in its order, and holds no copy no slot shows.
    #[test]
    fn spans_kept_slot_by_slot_are_their_sum() {
        let mut seed = 0x2545_f491_u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let copies: Vec<Arc<u64>> = (0..12).map(Arc::new).collect();
        let (mut ranges, mut book) = (HeapRanges::<Arc<u64>>::default(), SpanBook::<u64>::default());
        for pass in 0..400u32 {
            let mut forgotten = Vec::new();
            ranges.forget_part_slots(pass % 16, 16, &mut forgotten);
            let mut again = vec![false; forgotten.len()];
            let mut looked: Vec<u32> = (0..2048u32).filter(|s| s % 16 == pass % 16).collect();
            looked.extend((0..1 + next(40)).map(|_| next(2048) as u32));
            for slot in looked {
                // Mostly what it showed, now and then another range or none.
                let was = match forgotten.binary_search_by_key(&slot, |f: &(u32, _)| f.0) {
                    Ok(i) if !again[i] => Some(forgotten[i].1.clone()),
                    _ => ranges.get(slot).cloned(),
                };
                let now = match next(10) {
                    0 => None,
                    1 | 2 => {
                        let from = next(1000);
                        Some((copies[next(12) as usize].clone(), from, from + 1 + next(300)))
                    }
                    _ => was.clone().or_else(|| {
                        let from = next(1000);
                        Some((copies[next(12) as usize].clone(), from, from + 1 + next(300)))
                    }),
                };
                let before = match forgotten.binary_search_by_key(&slot, |f| f.0) {
                    Ok(i) if !again[i] => {
                        again[i] = true;
                        Some(&forgotten[i].1)
                    }
                    _ => ranges.get(slot),
                };
                book.change(slot, before, now.as_ref());
                ranges.set(slot, now);
            }
            for ((slot, range), looked) in forgotten.iter().zip(&again) {
                if !looked {
                    book.change(*slot, Some(range), None);
                }
            }
            let kept: Vec<(usize, u64, u64)> = book.spans().iter().map(|(c, f, t)| (Arc::as_ptr(c) as usize, *f, *t)).collect();
            assert_eq!(kept, summed(&ranges), "pass {pass}");
            assert_eq!(book.views as usize, ranges.ranges().count());
        }
        // Rebuilt from the slots: the same.
        let mut fresh = SpanBook::<u64>::default();
        fresh.rebuild(&ranges);
        let of = |b: &SpanBook<u64>| -> Vec<(usize, u64, u64)> { b.spans().iter().map(|(c, f, t)| (Arc::as_ptr(c) as usize, *f, *t)).collect() };
        assert_eq!(of(&fresh), of(&book));
        drop(fresh);
        // Nothing shown: nothing held.
        for slot in 0..2048 {
            let before = ranges.get(slot).cloned();
            book.change(slot, before.as_ref(), None);
            ranges.set(slot, None);
        }
        assert!(book.copies.is_empty() && book.views == 0);
        assert!(copies.iter().all(|c| Arc::strong_count(c) == 1));
    }
}

#[cfg(test)]
mod cbv_skip_tests {
    use super::{TableGroup, unread_constant};
    use victory_shader::{ResourceType, RootType, UsedResource};

    fn entry(kind: ResourceType, dword: u32) -> UsedResource {
        UsedResource { kind, root: RootType::Table, table_offset_dwords: dword, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 }
    }

    #[test]
    fn only_constant_buffers_no_other_entry_names_are_left_out() {
        // Five slots of 32 bytes: a constant buffer an entry names as one, a
        // view an entry names, a constant buffer no entry names, a constant
        // buffer an entry names as a shader resource, nothing.
        let constant = crate::descriptor::constant_record(0x1_2340_0000, 512).expect("a record");
        let mut table = [0u32; 8 * 5];
        table[0..3].copy_from_slice(&constant);
        table[8..11].copy_from_slice(&[crate::descriptor::VIEW_TAG, 7, 3]);
        table[16..19].copy_from_slice(&constant);
        table[24..27].copy_from_slice(&constant);
        let group = TableGroup {
            slot: 0,
            has_cbv: true,
            apart: true,
            has_uav: false,
            max_dword: 24,
            entries: vec![entry(ResourceType::Cbv, 0), entry(ResourceType::Srv, 8), entry(ResourceType::Srv, 24)],
            indexed: Vec::new(),
            by_descriptor: Vec::new(),
        };
        let base = table.as_ptr() as u64;
        assert_eq!(unread_constant(&group, base, 0), Some(512));
        assert_eq!(unread_constant(&group, base, 1), None);
        assert_eq!(unread_constant(&group, base, 2), Some(512));
        assert_eq!(unread_constant(&group, base, 3), None);
        assert_eq!(unread_constant(&group, base, 4), None);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}
