//! The title's render phases, one by one (`LARP_PHASES=1`): which run as tasks on the recording
//! threads and which inline on the render thread behind a barrier, in what order, and how long
//! each takes. The frame's recording is that sequence: every serial phase waits for the tasks
//! before it and runs alone, so the frame is the sum of each batch's longest task and of the serial
//! phases, whatever the threads.
//!
//! For one exact executable (the offsets are its own): the thunk every phase is run through
//! (`title+0x43c3890`: function at +8, its arguments at +0x10 and +0x18, the phase's type at
//! +0x1c), called from the phase runner for a serial phase and from the recording threads' task
//! runner for the others; the runner's object holds the table of types at +0x530, a type's entry
//! being `0x8000_0000` where its phases are serial.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The thunk and its first two instructions.
const RUN: usize = 0x43C_3890;
const RUN_ENTRY: [u8; 7] = [0x8b, 0x51, 0x18, 0x48, 0x8b, 0x41, 0x08];
/// Where the thunk's two callers return to: the runner (a serial phase) and the task runner.
const FROM_RUNNER: usize = 0x43C_3F73;
const FROM_TASK: usize = 0x43C_4591;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
/// The runner's object, as its last call had it.
static LIST: AtomicUsize = AtomicUsize::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);

struct Ran {
    at_us: u64,
    us: u64,
    kind: u32,
    function: usize,
    thread: u32,
    serial: bool,
    /// The phase's gate object (0: none) and its first word when the phase began.
    gate: (usize, i32),
}

static FRAME: Mutex<(Option<Instant>, Vec<Ran>)> = Mutex::new((None, Vec::new()));

/// The title's count of transient pages its tasks may still take beyond their own (a task that
/// finds it 0 waits for a list to be handed on): the least and the most seen since the frame began.
const BUDGET: usize = 0x9C3_D7EC;
static BUDGET_SEEN: [std::sync::atomic::AtomicI32; 2] = [std::sync::atomic::AtomicI32::new(i32::MAX), std::sync::atomic::AtomicI32::new(i32::MIN)];

fn budget_now() -> i32 {
    // SAFETY: the title's own counter, a dword in its image.
    let now = unsafe { ((BASE.load(Ordering::Relaxed) + BUDGET) as *const i32).read_volatile() };
    BUDGET_SEEN[0].fetch_min(now, Ordering::Relaxed);
    BUDGET_SEEN[1].fetch_max(now, Ordering::Relaxed);
    now
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_PHASES").is_some_and(|v| v == "1"))
}

/// The runner begins a frame's phases on object `list`.
pub fn frame_begins(list: usize) {
    LIST.store(list, Ordering::Release);
    ranks_begin();
    // The runner works out the tasks' page budget from the title's configured page count, not
    // from the pool's own: with the pool given more pages ([`POOL_PAGES`]), the configured count
    // is made the pool's, before the runner reads it.
    let base = BASE.load(Ordering::Relaxed);
    if base != 0 && POOL_GROWN.load(Ordering::Relaxed) {
        // SAFETY: two dwords of the title's image: its pool's page count, written once at its
        // start, and its configured count, which only the runner and the start-up read.
        unsafe {
            let pages = ((base + 0x75D_F1C8) as *const u32).read();
            let configured = (base + POOL_PAGES_CONFIGURED) as *mut u32;
            if pages != 0 && configured.read() != pages {
                configured.write(pages);
            }
        }
    }
    if !on() {
        return;
    }
    let n = FRAMES.fetch_add(1, Ordering::Relaxed);
    let budget = (BUDGET_SEEN[0].swap(i32::MAX, Ordering::Relaxed), BUDGET_SEEN[1].swap(i32::MIN, Ordering::Relaxed), budget_now());
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let ran = std::mem::take(&mut frame.1);
    let began = frame.0.replace(Instant::now());
    drop(frame);
    if n % 300 == 150 && !ran.is_empty() {
        let mut ran = ran;
        ran.sort_by_key(|r| r.at_us);
        let all = began.map_or(0.0, |b| b.elapsed().as_secs_f64() * 1e3);
        let said: Vec<String> = ran
            .iter()
            .map(|r| {
                format!(
                    "{:.1}+{:.2} {}{} @{:x} t{}{}",
                    r.at_us as f64 / 1e3,
                    r.us as f64 / 1e3,
                    if r.serial { "S" } else { "p" },
                    r.kind,
                    r.function,
                    r.thread,
                    if r.gate.0 == 0 { String::new() } else { format!(" gate {:x}={:x}", r.gate.0 & 0xffff, r.gate.1) }
                )
            })
            .collect();
        // SAFETY: the title's globals of its transient pool, written once at its start.
        let (pages, page) = unsafe {
            let base = BASE.load(Ordering::Relaxed);
            (((base + 0x75D_F1C8) as *const u32).read(), ((base + 0x75D_F1CC) as *const u32).read())
        };
        tracing::info!("page budget in the frame before: least {} most {}, now {}; the pool has {pages} pages of {page} bytes", budget.0, budget.1, budget.2);
        tracing::info!("render phases of a frame of {all:.1} ms (ms after the runner began + ms taken, S serial or p task with the type, function, thread): {}", said.join("; "));
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentThread() -> isize;
    fn GetThreadPriority(thread: isize) -> i32;
    fn SetThreadPriority(thread: isize, priority: i32) -> i32;
}

/// The key of the task that took longest last time.
fn longest() -> u64 {
    let mut best = (0, 0);
    for at in 0..SLOTS {
        let us = TOOK[at].load(Ordering::Relaxed);
        if us > best.1 {
            best = (KEYS[at].load(Ordering::Relaxed), us);
        }
    }
    best.0
}

/// `THREAD_PRIORITY_TIME_CRITICAL`: what a thread runs a phase at. The title's update threads run
/// two steps above normal and its recording threads at normal, as on the console, where recording
/// is short; here the update has ten milliseconds to spare each frame and the recording ends the
/// frame (in one run, word against word: 1.20 +-0.10 ms a frame at 8,000 draws).
const TASK_PRIORITY: i32 = 15;

/// A study named by `LARP_STUDY`, and the word it compares by (`larp_gpu::ab`).
fn study(name: &str) -> Option<bool> {
    larp_gpu::ab::study(name)
}

fn long_us() -> i64 {
    static LONG: OnceLock<i64> = OnceLock::new();
    *LONG.get_or_init(|| std::env::var("LARP_STUDY_LONG_US").ok().and_then(|v| v.parse().ok()).unwrap_or(9_000))
}

thread_local! {
    /// The priority a phase left this thread at (`i32::MIN`: none, it is at its own) and the
    /// thread's own priority from before the first.
    static LIFTED: std::cell::Cell<(i32, i32)> = const { std::cell::Cell::new((i32::MIN, 0)) };
}

/// A task that took this long last time has its thread's priority raised while it runs.
const LIFT_US: u32 = 8_000;

extern "system" fn ran(phase: usize, from: usize) -> u64 {
    // SAFETY: the address the detour stored: the thunk as it was, one argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    let base = BASE.load(Ordering::Relaxed);
    let from = from.wrapping_sub(base);
    if from != FROM_RUNNER && from != FROM_TASK {
        return original(phase);
    }
    // SAFETY: a phase object, as the thunk itself reads it.
    let (function, kind) = unsafe { (((phase + 8) as *const usize).read().wrapping_sub(base), ((phase + 0x1c) as *const u32).read()) };
    // SAFETY: the phase's first word, as the task runner's caller reads it: its gate, or none.
    let gate = unsafe {
        let gate = (phase as *const usize).read();
        (gate, if gate == 0 { 0 } else { (gate as *const i32).read() })
    };
    // The longest tasks end the frame: their threads go ahead of the others while they run them.
    let lifted = from == FROM_TASK && ordered() && slot(key(function, kind), false).is_some_and(|s| TOOK[s].load(Ordering::Relaxed) >= LIFT_US);
    // Every phase's thread goes ahead of the title's update threads while it runs it (study
    // "priority": only the long tasks' threads, and those two steps up, while the word is clear).
    let lifted_to = if study("priority") == Some(false) { lifted.then_some(2) } else { ordered().then_some(TASK_PRIORITY) };
    // The priority stays where a phase put it until a phase wants another: these threads run
    // phases and wait for the next, and setting it at each phase's start and end cost the
    // recording threads 15 ms of processor time a frame in the kernel (NtSetInformationThread,
    // 5.5 % of their time in a heavy scene's profile). Study "sticky": per phase while clear.
    let sticky = study("sticky") != Some(false);
    let before = match lifted_to {
        Some(to) if sticky => {
            if LIFTED.get().0 != to {
                // SAFETY: plain calls on the current thread's pseudo handle.
                unsafe {
                    let thread = GetCurrentThread();
                    let before = if LIFTED.get().0 == i32::MIN { GetThreadPriority(thread) } else { LIFTED.get().1 };
                    SetThreadPriority(thread, to);
                    LIFTED.set((to, before));
                }
            }
            0
        }
        Some(to) => {
            // SAFETY: plain calls on the current thread's pseudo handle.
            unsafe {
                let thread = GetCurrentThread();
                let before = if LIFTED.get().0 == i32::MIN { GetThreadPriority(thread) } else { LIFTED.get().1 };
                LIFTED.set((i32::MIN, before));
                SetThreadPriority(thread, to);
                before
            }
        }
        None => {
            if LIFTED.get().0 != i32::MIN {
                // SAFETY: as above.
                unsafe { SetThreadPriority(GetCurrentThread(), LIFTED.get().1) };
                LIFTED.set((i32::MIN, 0));
            }
            0
        }
    };

    // The frame's longest task leaves the heap buffer views pass to another thread's bind.
    let longest_one = lifted && longest() == key(function, kind);
    if longest_one {
        larp_gpu::heap_pass_later(true);
        larp_gpu::long_task(0, true);
    }
    let began = Instant::now();
    let result = original(phase);
    let us = began.elapsed().as_micros() as u64;
    if longest_one {
        larp_gpu::long_task(0, false);
        larp_gpu::heap_pass_later(false);
    }
    if lifted_to.is_some() && !sticky {
        // SAFETY: as above.
        unsafe { SetThreadPriority(GetCurrentThread(), before) };
    }

    if from == FROM_TASK {
        took(key(function, kind), us as u32);
    }
    if !on() {
        return result;
    }
    // SAFETY: a plain query.
    let thread = unsafe { GetCurrentThreadId() };
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(start) = frame.0 {
        let at_us = (began.duration_since(start)).as_micros() as u64;
        frame.1.push(Ran { at_us, us, kind, function, thread, serial: from == FROM_RUNNER, gate });
    }
    result
}

/// The thunk's hook: the caller's return address is on the stack only here.
#[unsafe(naked)]
extern "system" fn ran_from(_phase: usize) -> u64 {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {ran}", ran = sym ran)
}

// ---------------------------------------------------------------------
// The longest task first.
// ---------------------------------------------------------------------
//
// The runner puts a frame's task phases on a ring in the order of its list, and the recording
// threads take them from its front, each when it is free. On this host a frame's tasks keep all
// the recording threads busy for some seventeen of its thirty-four milliseconds, and the two
// longest by far (the ordered passes behind the scene's draws: 12.6 and 9.0 ms in one frame) are
// the last on the ring: they begin when everything else has, and the frame ends when they do. A
// thread that takes a task now takes the one that took longest when it last ran, of those waiting
// (`LARP_PHASE_ORDER=0`: the ring's front, as the title has it). What is recorded where does not
// change, and the lists are handed on in the runner's order as before: the runner waits for each
// task by its place in its own list. A task whose gate is still shut is never taken out of turn.

/// The ring's lock call in the recording threads' loop, the lock function, and the ring: its
/// 128 task pointers, the index last taken and the count waiting.
const POP_LOCK_CALL: usize = 0x43C_42AC;
const POP_LOCK_BYTES: [u8; 5] = [0xe8, 0x8f, 0x73, 0xad, 0x00];
const LOCK: usize = 0x4E9_B640;
const RING: usize = 0x9C3_BA30;
const RING_LEN: usize = 0x80;
const RING_HEAD: usize = 0x9C3_BE4C;
const RING_COUNT: usize = 0x9C3_BE50;

/// How long a task's phase took, by the phase's function and type ([`key`]): a table probed
/// from the key's place, microseconds as a running mean.
const SLOTS: usize = 512;
static KEYS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static TOOK: [std::sync::atomic::AtomicU32; SLOTS] = [const { std::sync::atomic::AtomicU32::new(0) }; SLOTS];

fn key(function: usize, kind: u32) -> u64 {
    ((function as u64) << 16 | u64::from(kind & 0xffff)) | 1 << 63
}

fn slot(key: u64, claim: bool) -> Option<usize> {
    let mut at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize;
    for _ in 0..SLOTS {
        match KEYS[at].load(Ordering::Relaxed) {
            k if k == key => return Some(at),
            0 if claim => match KEYS[at].compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(at),
                Err(k) if k == key => return Some(at),
                Err(_) => {}
            },
            0 => return None,
            _ => {}
        }
        at = (at + 1) % SLOTS;
    }
    None
}

fn took(key: u64, us: u32) {
    if let Some(at) = slot(key, true) {
        let before = TOOK[at].load(Ordering::Relaxed);
        let now = if before == 0 { us } else { (before * 3 + us) / 4 };
        TOOK[at].store(now.max(1), Ordering::Relaxed);
    }
}

/// In place of the lock call before a recording thread takes the ring's front: the lock, then
/// the waiting task with the least time to spare is put at the front (see where its weight is
/// worked out), the others keeping their order.
extern "system" fn pop_locked(lock: usize) -> u64 {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the function the call named, with its argument.
    let locked: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(base + LOCK) };
    let result = locked(lock);
    budget_now();
    if !ordered() {
        return result;
    }
    // SAFETY: the ring and its words, under its lock as the title's own code reads and writes them
    // right after this call; a task is a pointer to its phase object, a null one the mark that
    // sends a thread back to wait.
    unsafe {
        let count = ((base + RING_COUNT) as *const i32).read();
        let taken = if count >= 1 { TAKEN.fetch_add(1, Ordering::Relaxed) } else { 0 };
        if (2..=RING_LEN as i32).contains(&count) {
            let ring = (base + RING) as *mut usize;
            let front = (((base + RING_HEAD) as *const i32).read() as usize + 1) % RING_LEN;
            let (mut best, mut most) = (front, -1i64);
            // (Study "slack": the long ones first and the rest in order while the word is clear.)
            let slack = study("slack") != Some(false);
            let span = i64::from(SPAN.load(Ordering::Relaxed));
            // The tasks of [`long_us`] and more go ahead, longest first; the others keep the ring's
            // order, so the render thread hands their lists on while the long ones still record
            // (study "order": every task by its length while the word is clear, as it was).
            let long_only = (study("order") != Some(false)).then(long_us);
            for i in 0..count as usize {
                let at = (front + i) % RING_LEN;
                let task = ring.add(at).read();
                if task == 0 {
                    continue;
                }
                let phase = (task as *const usize).read();
                if phase == 0 {
                    continue;
                }
                let rank = rank(phase, taken + i as u32);
                // A phase with a gate (its first word) waits at it before it runs, until another
                // phase or the update has opened it (the gate's count then has its top bit set).
                // One whose gate is shut is left where it is: taken ahead of the phase that opens
                // the gate, it would hold a thread, and eight such held them all (the title
                // stood still at its first frame of the world).
                let gate = (phase as *const usize).read();
                if gate != 0 && (gate as *const i32).read() >= 0 {
                    continue;
                }
                let function = ((phase + 8) as *const usize).read().wrapping_sub(base);
                let kind = ((phase + 0x1c) as *const u32).read();
                // One not yet timed goes before the timed ones: in its turn, as it would have.
                let mut weight = slot(key(function, kind), false).map_or(i64::MAX - i as i64, |s| i64::from(TOOK[s].load(Ordering::Relaxed)));
                // Study "order": only the tasks of LARP_STUDY_LONG_US and more go ahead; the others keep their turn.
                if let Some(least) = long_only
                    && weight < least
                {
                    weight = -1;
                }
                // The task with the least time to spare goes first: the render thread hands the
                // lists on in the ring's order, and is taken to reach a task's list at its
                // place's share of the span (the longest task's time). A long task late in that
                // order starts at once; a short one early in it starts early too, so its list is
                // handed on while the long ones record; a middling one late in it no longer
                // starts last (8 ms begun at 16.5 ms of a frame at the heavy view). In one run,
                // word against word: 0.67 +-0.17 ms a frame at 7,700 draws, nothing at 5,700.
                if slack {
                    let took = if weight > i64::MAX / 2 { 0 } else { slot(key(function, kind), false).map_or(0, |s| i64::from(TOOK[s].load(Ordering::Relaxed))) };
                    let total = i64::from(TASKS.load(Ordering::Relaxed).max(rank + 1));
                    weight = i64::MAX / 2 - (span * (i64::from(rank) + 1) / total - took);
                }
                if weight > most {
                    (best, most) = (at, weight);
                }
            }
            if best != front && most >= 0 {
                if long_only.is_some() || slack {
                    // The others keep their order: each moves back one place.
                    let ahead = ring.add(best).read();
                    let mut at = best;
                    while at != front {
                        let before = (at + RING_LEN - 1) % RING_LEN;
                        ring.add(at).write(ring.add(before).read());
                        at = before;
                    }
                    ring.add(front).write(ahead);
                } else {
                    let (a, b) = (ring.add(front).read(), ring.add(best).read());
                    ring.add(front).write(b);
                    ring.add(best).write(a);
                }
            }
        }
    }
    result
}

/// This frame: the tasks taken so far; the tasks of the frame before; the longest task's time.
static TAKEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static TASKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SPAN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The place each phase had among the frame's tasks when it was first seen in the ring.
static RANKS: [(AtomicUsize, std::sync::atomic::AtomicU32); 256] = [const { (AtomicUsize::new(0), std::sync::atomic::AtomicU32::new(0)) }; 256];

/// The place of `phase` among the frame's tasks: `guess` at its first sight (under the ring's lock).
fn rank(phase: usize, guess: u32) -> u32 {
    let mut at = (phase >> 4) & 255;
    for _ in 0..24 {
        let (key, place) = &RANKS[at];
        match key.load(Ordering::Relaxed) {
            p if p == phase => return place.load(Ordering::Relaxed),
            0 => {
                place.store(guess, Ordering::Relaxed);
                key.store(phase, Ordering::Relaxed);
                return guess;
            }
            _ => at = (at + 1) & 255,
        }
    }
    guess
}

fn ranks_begin() {
    TASKS.store(TAKEN.swap(0, Ordering::Relaxed), Ordering::Relaxed);
    SPAN.store((0..SLOTS).map(|at| TOOK[at].load(Ordering::Relaxed)).max().unwrap_or(0), Ordering::Relaxed);
    for (key, _) in &RANKS {
        key.store(0, Ordering::Relaxed);
    }
}

fn ordered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_PHASE_ORDER").is_none_or(|v| v != "0"))
}

/// Where the title loads its transient pool's page count from its configuration (216 pages of
/// 128 KiB for this console), and the load: `mov eax, [rip + ...]`.
const POOL_PAGES_LOAD: usize = 0x5C5_FF62;
const POOL_PAGES_BYTES: [u8; 6] = [0x8b, 0x05, 0xac, 0x39, 0xce, 0x04];
/// The pages the pool is given with the tasks out of the title's order. A task holds its pages
/// until its list is handed on, which the runner does in its list's order; the title lets tasks
/// take only so many spare pages (46 of the 216, some 25 of them used in a frame) and makes the
/// rest wait for a list to be handed on. Out of that order, the tasks at the list's end held the
/// spare pages and the one the runner waited for stood without: the frame never ended. With four
/// times the pages (108 MiB) the spare ones do not run out.
const POOL_PAGES: u32 = 864;
/// The configured page count, a dword of the title's data.
const POOL_PAGES_CONFIGURED: usize = 0xA94_3914;
static POOL_GROWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Detours the thunk in the image at `base` and, unless switched off, replaces the ring's lock
/// call in the recording threads' loop and gives the transient pool more pages. Before the title
/// runs.
pub fn install(base: usize) {
    if !on() && !ordered() {
        return;
    }
    BASE.store(base, Ordering::Relaxed);
    if ordered() || std::env::var_os("LARP_TRANSIENT_PAGES").is_some() {
        let pages = std::env::var("LARP_TRANSIENT_PAGES").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(POOL_PAGES);
        let mut new = [0xb8, 0, 0, 0, 0, 0x90];
        new[1..5].copy_from_slice(&pages.to_le_bytes());
        // SAFETY: this exact image's instruction (its bytes are checked), and no title code runs yet.
        match unsafe { larp_loader::patch(base + POOL_PAGES_LOAD, &POOL_PAGES_BYTES, &new) } {
            Ok(()) => {
                POOL_GROWN.store(true, Ordering::Relaxed);
                tracing::info!(pages, "render phases: the title's transient pool is given more pages");
            }
            Err(e) => {
                tracing::warn!("render phases: the transient pool's page count at title+{POOL_PAGES_LOAD:#x} not patched: {e}; the tasks keep the title's order");
                return;
            }
        }
    }
    // SAFETY: this exact image's thunk (its bytes are checked), and no title code runs yet.
    if let Err(e) = unsafe { larp_loader::detour(base + RUN, &RUN_ENTRY, &[], ran_from as *const () as usize, &ORIGINAL) } {
        tracing::warn!("render phases: the thunk at title+{RUN:#x} not detoured: {e}; the tasks keep the title's order");
        return;
    }
    {
        // SAFETY: this exact image's call (its bytes are checked), and no title code runs yet.
        match unsafe { larp_loader::call_site(base + POP_LOCK_CALL, &POP_LOCK_BYTES, pop_locked as *const () as usize) } {
            Ok(()) => tracing::info!("render phases: a recording thread takes the waiting task that took longest last time (LARP_PHASE_ORDER=0: the title's order)"),
            Err(e) => tracing::warn!("render phases: the ring's lock call at title+{POP_LOCK_CALL:#x} not replaced: {e}; the tasks keep the title's order"),
        }
    }
}
