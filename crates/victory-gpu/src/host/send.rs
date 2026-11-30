//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Runs up to this many bytes go as pairs with `VICTORY_SEND_SHORT=1` (in an
/// A/B run that names it, as its phase says): a heavy frame (Jason's house,
/// replay listing of capture rec_jason) sent 789 runs as copies, 2.6 ms of
/// the card's copy commands, 633 of them of 2 KiB or less (0.42 MB).
/// Measured there (A/B run abj13): +0.59 +-0.89 ms, -0.12 +-1.15 mean: off.
const SHORT_LONG: usize = 2048;

/// The longest run that goes as pairs ([`SHORT`], or [`SHORT_LONG`]).
fn short_most() -> usize {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_SEND_SHORT")) {
            return if crate::ab::on(bit) { SHORT_LONG } else { SHORT };
        }
    }
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| if std::env::var_os("VICTORY_SEND_SHORT").is_some_and(|v| v == "1") { SHORT_LONG } else { SHORT })
}

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= short_most() && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

/// The least a submission's memory is made with (`VICTORY_SEND_MEMORY_KB`,
/// 8192 unless set).
///
/// Measured with 256: 16 buffers of 844 MB made in a run in all, 12 of
/// 331 MB waiting to be used again at its end (the big ones from the
/// world's loading); the PC had no more memory free for it and read as
/// many pages back from disk (runs n17 and n13). So few submissions hold
/// memory at a time that the least makes no difference: left as it was.
fn least() -> u64 {
    static LEAST: OnceLock<u64> = OnceLock::new();
    *LEAST.get_or_init(|| {
        std::env::var("VICTORY_SEND_MEMORY_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(8192, |kb| kb.clamp(64, 64 << 10)) << 10
    })
}

/// For the memory line: the memory submissions' sends come from that waits
/// to be used again, how many and their megabytes.
pub(super) fn spare() -> (usize, f64) {
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    (spare.len(), spare.iter().map(|m| m.size).sum::<u64>() as f64 / (1 << 20) as f64)
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(least()).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    MADE[0].fetch_add(1, Ordering::Relaxed);
    MADE[1].fetch_add(size, Ordering::Relaxed);
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Whether the long copies of [`take`] run on the kept threads while the
/// thread that prepares the submission records the list that sends them,
/// and are waited for before that list is closed ([`Own::settle`];
/// `VICTORY_SEND_TAKE_BESIDE=0`: waited for in `take`, as before; `check`:
/// the bytes are compared with where they came from when they are waited
/// for; A/B-able).
///
/// 17.6 MB a frame at the title's boat mission, 1.9 to 2.1 ms a frame of
/// the preparing thread in `take` (frame line of run ab_g11, timeline n6),
/// most of it one or two takes of several megabytes that it copied part of
/// itself; the list it records next (1.8 ms a frame) names offsets only.
fn take_beside() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SEND_TAKE_BESIDE") {
        return u8::from(on);
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SEND_TAKE_BESIDE").as_deref() {
        Ok("0") => 0,
        Ok("check") => 2,
        _ => 1,
    })
}

/// `VICTORY_SEND_TAKE_BESIDE=check`, since the start: takes compared when
/// they were waited for, bytes compared, and takes that were not the bytes
/// they came from (must be 0).
pub(super) static BESIDE_CHECK: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the frame line: the memory of sends that waits to be used again
/// ([`spare`]), and how much was made in all.
pub(super) fn memory_line() -> String {
    let (n, mb) = spare();
    format!(
        "memory submissions' sends come from (VICTORY_SEND_MEMORY_KB, {} KiB at least each): {n} waiting to be used again {mb:.0} MB; made since the start: {} of {} MB",
        least() >> 10,
        MADE[0].load(Ordering::Relaxed),
        MADE[1].load(Ordering::Relaxed) >> 20
    )
}

/// Buffers made by [`memory`] since the start, and their bytes.
static MADE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the frame line, with `VICTORY_SEND_TAKE_BESIDE=check`.
pub(super) fn beside_line() -> Option<String> {
    (take_beside() == 2).then(|| {
        format!(
            "submissions' own bytes copied beside (VICTORY_SEND_TAKE_BESIDE=check), since the start: {} takes compared when waited for, {} MB, {} that differed (must be 0)",
            BESIDE_CHECK[0].load(Ordering::Relaxed),
            BESIDE_CHECK[1].load(Ordering::Relaxed) >> 20,
            BESIDE_CHECK[2].load(Ordering::Relaxed)
        )
    })
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    /// The long copies into the memory, while they are not waited for
    /// ([`take_beside`]). (First: let go of, it waits, before the memory
    /// goes.)
    beside: Option<crate::shadow::Beside>,
    /// With `VICTORY_SEND_TAKE_BESIDE=check`: those copies.
    moved: Vec<(usize, usize, usize)>,
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of memory used.
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    // (The limit once for the whole take: its runs and pairs agree.)
    let most = short_most();
    let short = |&(a, b): &(usize, usize)| b - a <= most && a.is_multiple_of(4) && (b - a).is_multiple_of(4);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            runs.push((a, at, b - a));
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    let mode = take_beside();
    let moved = if mode == 2 { moves.clone() } else { Vec::new() };
    let beside = if mode == 0 {
        crate::shadow::copy_all(moves);
        None
    } else {
        Some(crate::shadow::copy_all_beside(moves))
    };
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { beside, moved, memory, copies, used: at })
}

impl Own {
    /// The bytes are all in the memory when this returns
    /// ([`take_beside`]): before anything reads the memory, the card
    /// included (the list that sends them goes to the queue), and before
    /// the CPU sides they came from are written again.
    pub(super) fn settle(&self) {
        let Some(beside) = &self.beside else {
            return;
        };
        let began = std::time::Instant::now();
        beside.join();
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if !self.moved.is_empty() {
            let mut bytes = 0;
            let same = self.moved.iter().all(|&(src, dst, len)| {
                bytes += len as u64;
                // SAFETY: both sides of a copy of `take`, live and not
                // written by anyone now.
                unsafe { std::slice::from_raw_parts(src as *const u8, len) == std::slice::from_raw_parts(dst as *const u8, len) }
            });
            BESIDE_CHECK[0].fetch_add(1, Ordering::Relaxed);
            BESIDE_CHECK[1].fetch_add(bytes, Ordering::Relaxed);
            if !same {
                let n = BESIDE_CHECK[2].fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::warn!(n, "a submission's own bytes, copied beside, are not the bytes they came from when waited for (VICTORY_SEND_TAKE_BESIDE=check)");
                }
            }
        }
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let source = from.unwrap_or(&self.memory.buffer);
        let hashed = |_: usize, shadow: &Shadow| shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
        // SAFETY: the caller's.
        unsafe { record_copies(&self.copies, source, host, list, dirty, looked, hashed) }
    }

    /// The memory, kept until the submission has run, and what records the
    /// sends from it on another thread ([`Sends`]): with
    /// `VICTORY_SYNC_RECORD_BESIDE` the list is recorded on the sending
    /// thread, while the plan keeps the memory.
    pub(super) fn record_parts(self) -> (Memory, Sends) {
        let sends = Sends {
            buffer: self.memory.buffer.clone(),
            copies: self.copies,
        };
        (self.memory, sends)
    }

    /// The memory and the bytes of it used.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

/// An [`Own`]'s sends without its memory (which its plan keeps): the
/// buffer they come from and what goes where.
pub(super) struct Sends {
    buffer: ID3D12Resource,
    copies: Vec<Copy>,
}

impl Sends {
    /// [`Own::record`] with no copy looked at (`upcheck` is off) and no copy
    /// queue (`upq` is off); `hashed(i, shadow)`: whether `dirty[i]` had a
    /// "before" when the sends were taken, as the caller saw it then.
    ///
    /// # Safety
    /// As [`Own::record`]; the memory is alive until the list has run.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        hashed: impl Fn(usize, &Shadow) -> bool,
    ) {
        // SAFETY: the caller's.
        unsafe { record_copies(&self.copies, &self.buffer, host, list, dirty, |_| false, hashed) }
    }
}

/// The body of [`Own::record`] and [`Sends::record`]: `copies` are
/// `dirty`'s, in its order, out of `source`.
///
/// # Safety
/// As [`Own::record`].
unsafe fn record_copies(
    copies: &[Copy],
    source: &ID3D12Resource,
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    looked: impl Fn(&Shadow) -> bool,
    hashed: impl Fn(usize, &Shadow) -> bool,
) {
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let (mut first, mut last) = (Vec::new(), Vec::new());
    for (i, ((shadow, _), copy)) in dirty.iter().zip(copies).enumerate() {
        for &(a, from, n) in &copy.runs {
            // SAFETY: the caller's; live buffers, ranges inside them.
            unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
        }
        let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
        if copy.pairs.1 > 0 {
            if let Some(was) = state {
                first.push(transition(&shadow.buffer, was, write));
            }
            state = Some(write);
        }
        if let Some(was) = state
            && hashed(i, shadow)
            && (!copy.runs.is_empty() || copy.pairs.1 > 0)
        {
            last.push(transition(&shadow.buffer, was, read));
        }
    }
    // SAFETY: the caller's; live objects.
    unsafe {
        if !first.is_empty() {
            list.ResourceBarrier(&first);
        }
        if let Some(pass) = pass(host)
            && copies.iter().any(|c| c.pairs.1 > 0)
        {
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
            for ((shadow, _), copy) in dirty.iter().zip(copies).filter(|(_, c)| c.pairs.1 > 0) {
                list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                let (at, words) = copy.pairs;
                let mut done = 0;
                while done < words {
                    let n = (words - done).min(MOST);
                    let constants = [at as u32 + done * 8, n];
                    list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                    list.Dispatch(n.div_ceil(64), 1, 1);
                    done += n;
                }
            }
        }
        if !last.is_empty() {
            list.ResourceBarrier(&last);
        }
    }
}
