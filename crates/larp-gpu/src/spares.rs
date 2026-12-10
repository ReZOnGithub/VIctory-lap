//! Card buffers made ahead of the threads that ask for them.
//!
//! A committed buffer is an allocation of the graphics kernel's
//! (`crate::made`): the call that makes one waits for the card's paging
//! work, a millisecond or tens of them. The host copies of title memory are
//! made so (they must start zeroed, so they are not cut from heaps of ours,
//! `crate::heaps`), at the bind that first needs them, on a recording
//! thread: in play, the frames of 80 ms and more while the player moves had
//! their recording threads stand in that call 14 ms a frame, and the other
//! recording threads behind the locks the caller held (the heap buffer views
//! pass, a view heap's mirror) 40 ms more.
//!
//! So buffers of the sizes asked for lately are kept made, a few of each,
//! by a thread of ours ([`run`]); [`take`] hands one out with no call to the
//! driver. A spare is a committed buffer as [`crate::host::Host::uav_buffer`]
//! makes them: of exactly the size asked, zeroed, in the common state, never
//! named in a list. With none of the size spare, the asker makes its own as
//! before.
//!
//! What is kept: any size asked, [`MOST_SIZE`] at most (the copies ask whole
//! multiples of 64 KiB; a list's 256-byte budget words and the buffers a
//! copy goes through ask others); per size as many as were asked lately
//! ([`Size::rate`], decaying), [`DEEPEST`] at most; [`MOST_BYTES`] in all,
//! and none are made while the card's memory in use is past four fifths of
//! its budget. A size nobody asked for a while loses its spares, but for the
//! multiples of 64 KiB up to [`FLOOR_SIZE`], of which [`FLOOR`] each stay made
//! whatever was asked: new scenery asks for dozens of buffers of many sizes
//! in one frame, before any rate could say so (a run's first such frames: 119
//! asked a frame, 56 of them there to take).
//!
//! Off: `LARP_SPARE_BUFFERS=0` (buffers are made by their askers alone).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The largest buffer kept spare.
const MOST_SIZE: u64 = 4 << 20;
/// The spares' bytes together, at most.
const MOST_BYTES: u64 = 256 << 20;
/// The most spares of one size.
const DEEPEST: usize = 24;
/// Sizes up to this keep [`FLOOR`] spares each at the least.
const FLOOR_SIZE: u64 = 1 << 20;
const FLOOR: usize = 6;
/// Between two rounds of the maker's.
const ROUND: Duration = Duration::from_millis(100);
/// What a size's rate keeps of itself from one round to the next.
const KEEPS: f32 = 0.97;
/// The most buffers made in one round.
const A_ROUND: usize = 48;

struct Size {
    spare: Vec<ID3D12Resource>,
    /// Asked since the maker's last round.
    asked: u32,
    /// Asks, each round's added and the sum decayed by [`KEEPS`]: about the asks of the last
    /// three seconds.
    rate: f32,
}

#[derive(Default)]
struct Spares {
    sizes: HashMap<u64, Size>,
    bytes: u64,
}

static SPARES: Mutex<Option<Spares>> = Mutex::new(None);
static WORK: Condvar = Condvar::new();
static STARTED: AtomicBool = AtomicBool::new(false);

/// Since the log's last line: asked, taken spare, made by the maker, let go unused; and the
/// askers' own makings: how many, their microseconds, the longest.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SPARE_BUFFERS").is_none_or(|v| v != "0"))
        && crate::ab::study("spares") != Some(false)
}

/// A spare buffer of exactly `size` bytes, if one is kept. The ask is counted for the size either
/// way, so that the maker keeps some.
pub(crate) fn take(size: u64) -> Option<ID3D12Resource> {
    if size == 0 || size > MOST_SIZE {
        return None;
    }
    COUNTS[0].fetch_add(1, Relaxed);
    let taken = {
        let mut all = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        let all = all.get_or_insert_with(Spares::default);
        let entry = all.sizes.entry(size).or_insert_with(|| Size { spare: Vec::new(), asked: 0, rate: 0.0 });
        entry.asked += 1;
        let taken = if on() { entry.spare.pop() } else { None };
        if taken.is_some() {
            all.bytes -= size;
        }
        taken
    };
    if !STARTED.swap(true, Relaxed) {
        let spawned = std::thread::Builder::new().name("larp-spare-buffers".into()).spawn(run);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "spare card buffers: no thread to make them; askers make their own");
        }
    }
    if taken.is_some() {
        COUNTS[1].fetch_add(1, Relaxed);
    }
    WORK.notify_one();
    taken
}

/// By the place that asked: the buffers it made itself since the log's last line (how many,
/// their microseconds, their bytes).
static ASKERS: Mutex<Option<HashMap<(&'static str, u32), [u64; 3]>>> = Mutex::new(None);

/// The asker at `site` made a buffer of `size` bytes itself, in `took`.
pub(crate) fn made_by_asker(took: Duration, site: &'static std::panic::Location<'static>, size: u64) {
    let us = took.as_micros() as u64;
    COUNTS[4].fetch_add(1, Relaxed);
    COUNTS[5].fetch_add(us, Relaxed);
    COUNTS[6].fetch_max(us, Relaxed);
    let mut askers = ASKERS.lock().unwrap_or_else(|e| e.into_inner());
    let row = askers.get_or_insert_with(HashMap::new).entry((site.file(), site.line())).or_default();
    row[0] += 1;
    row[1] += us;
    row[2] += size;
}

/// Scratch chunks (`crate::host`'s lists' scratch memory) since the log's last line: made ahead
/// by the maker; made by the list that needed one, their microseconds, the longest.
static SCRATCH: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A scratch chunk was made: by the list that needed it, in `took`, or ahead (`None`).
pub(crate) fn scratch_made(took: Option<Duration>) {
    match took {
        None => {
            SCRATCH[0].fetch_add(1, Relaxed);
        }
        Some(took) => {
            let us = took.as_micros() as u64;
            SCRATCH[1].fetch_add(1, Relaxed);
            SCRATCH[2].fetch_add(us, Relaxed);
            SCRATCH[3].fetch_max(us, Relaxed);
        }
    }
}

/// The maker: every round, each size's spares are brought to what its rate asks, the neediest
/// sizes first; spares past it are let go.
fn run() {
    {
        let mut all = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        let all = all.get_or_insert_with(Spares::default);
        for size in (1..=FLOOR_SIZE >> 16).map(|pages| pages << 16) {
            all.sizes.entry(size).or_insert_with(|| Size { spare: Vec::new(), asked: 0, rate: 0.0 });
        }
    }
    loop {
        {
            let all = SPARES.lock().unwrap_or_else(|e| e.into_inner());
            drop(WORK.wait_timeout(all, ROUND).unwrap_or_else(|e| e.into_inner()));
        }
        std::thread::sleep(Duration::from_millis(2));
        let began = Instant::now();
        if on() {
            crate::host::scratch_ahead();
        }
        let room = crate::cardmem::figures().is_none_or(|f| f.used <= f.budget / 5 * 4);
        let (mut make, gone): (Vec<(u64, usize)>, Vec<ID3D12Resource>) = {
            let mut all = SPARES.lock().unwrap_or_else(|e| e.into_inner());
            let Some(all) = all.as_mut() else { continue };
            let (mut make, mut gone) = (Vec::new(), Vec::new());
            let mut bytes = all.bytes;
            for (&size, s) in &mut all.sizes {
                s.rate = s.rate * KEEPS + s.asked as f32;
                s.asked = 0;
                let floor = if size <= FLOOR_SIZE && size % (64 << 10) == 0 { FLOOR } else { 0 };
                let want = match on() {
                    false => 0,
                    true if s.rate < 0.2 => floor,
                    true => (s.rate.ceil() as usize).clamp(floor, DEEPEST),
                };
                while s.spare.len() > want {
                    gone.extend(s.spare.pop());
                    bytes -= size;
                }
                if want > s.spare.len() && room {
                    make.push((size, want - s.spare.len()));
                }
            }
            all.bytes = bytes;
            all.sizes.retain(|&size, s| size <= FLOOR_SIZE && size % (64 << 10) == 0 || s.rate >= 0.01 || !s.spare.is_empty());
            (make, gone)
        };
        COUNTS[3].fetch_add(gone.len() as u64, Relaxed);
        drop(gone);
        if make.is_empty() {
            continue;
        }
        let Some(host) = crate::host::host() else { continue };
        // The sizes most short first, one buffer of each in turn.
        make.sort_by_key(|&(_, short)| std::cmp::Reverse(short));
        let mut left = A_ROUND;
        while left > 0 && make.iter().any(|m| m.1 > 0) && began.elapsed() < Duration::from_millis(250) {
            for m in make.iter_mut().filter(|m| m.1 > 0) {
                if left == 0 {
                    break;
                }
                let (size, short) = (m.0, &mut m.1);
                *short -= 1;
                left -= 1;
                let fits = SPARES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|all| all.bytes + size <= MOST_BYTES);
                if !fits {
                    continue;
                }
                let Some(buffer) = host.uav_buffer_made(size) else { return };
                COUNTS[2].fetch_add(1, Relaxed);
                let mut all = SPARES.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(all) = all.as_mut() {
                    if let Some(s) = all.sizes.get_mut(&size) {
                        s.spare.push(buffer);
                        all.bytes += size;
                    }
                }
            }
        }
    }
}

/// The log's line: what was asked, taken and made since the last one (none asked: no line).
pub(crate) fn line(frames: f64) {
    let c: [u64; 7] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let scratch: [u64; 4] = std::array::from_fn(|i| SCRATCH[i].swap(0, Relaxed));
    if scratch[0] + scratch[1] > 0 {
        tracing::info!(
            "lists' scratch chunks since the last line: {} made ahead; {} made by the list that needed one ({:.1} ms in all, \
             {:.1} ms the longest)",
            scratch[0],
            scratch[1],
            scratch[2] as f64 / 1e3,
            scratch[3] as f64 / 1e3
        );
    }
    if c[0] == 0 && c[4] == 0 {
        return;
    }
    // The askers that made the most themselves, by their time.
    let mut askers: Vec<((&str, u32), [u64; 3])> =
        ASKERS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    askers.sort_by_key(|a| std::cmp::Reverse(a.1[1]));
    let askers: Vec<String> = askers
        .iter()
        .take(5)
        .map(|((file, line), r)| {
            let file = file.rsplit(['/', '\\']).next().unwrap_or("?");
            format!("{file}:{line} {} ({:.1} ms, {:.0} KiB each)", r[0], r[1] as f64 / 1e3, r[2] as f64 / r[0].max(1) as f64 / 1024.0)
        })
        .collect();
    let (sizes, kept, bytes) = SPARES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or((0, 0, 0), |all| (all.sizes.len(), all.sizes.values().map(|s| s.spare.len()).sum::<usize>(), all.bytes));
    tracing::info!(
        "spare card buffers, per frame: {:.2} asked (of a size kept spare), {:.2} taken spare; the askers made {:.2} themselves \
         ({:.2} ms a frame, {:.1} ms the longest: {}); the maker made {:.2}, let go {:.2}; kept now {kept} of {sizes} sizes, {} MB",
        c[0] as f64 / frames,
        c[1] as f64 / frames,
        c[4] as f64 / frames,
        c[5] as f64 / 1e3 / frames,
        c[6] as f64 / 1e3,
        if askers.is_empty() { "none".to_owned() } else { askers.join(", ") },
        c[2] as f64 / frames,
        c[3] as f64 / frames,
        bytes >> 20
    );
}
