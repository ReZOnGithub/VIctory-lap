//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! The direct feed, `LARP_FEED_DIRECT=1` (off by default), where the host
//! has D3D12 GPU upload heaps: the card buffer is placed in one and mapped
//! once. An announcement only marks the heap's blocks it covers dirty, on
//! the caller's thread ([`written`]); a feeder thread writes marked blocks
//! from title memory straight into the mapped buffer, and each host
//! submission writes what is still marked before its lists go
//! ([`feeder`]): no upload memory, nothing queued, nothing copied at the
//! submission, and no lock of the feed's. The card's own ranges are cut out
//! when blocks are written. The title's own rule, that it rewrites a range only once the
//! work reading it is done, is what the copies relied on as well (their
//! copy queue does not wait for earlier lists either). Without GPU upload
//! heaps the feed copies as described above.
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Number of [`Staging`] arena cuts coalesced into this copy, so
    /// [`Staging::taken`] decrements `waiting` once per cut (none for a copy
    /// out of a thread's chunk, which is one cut for all its copies:
    /// [`local`]).
    pieces: u32,
    /// Its place among all the copies queued, by whichever way ([`local::SEQ`]).
    seq: u64,
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    // Taken some nine thousand times a frame by a dozen of the title's threads at once, for under a
    // microsecond each: a thread that parks for it costs the next one a wake too, and the line behind
    // it grows (one run at 38 ms a frame: 40 thread-ms a frame parked here, for 8 ms of work under the
    // lock). It is spun for first (`LARP_FEED_SPIN=0`: not).
    if feed_spins() {
        for round in 0..200u32 {
            match FEED.try_lock() {
                Ok(feed) => return feed,
                Err(std::sync::TryLockError::Poisoned(e)) => return e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    for _ in 0..(8u32 << round.min(4)) {
                        std::hint::spin_loop();
                    }
                }
            }
        }
    }
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

fn feed_spins() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_FEED_SPIN").is_none_or(|v| v != "0"))
}

/// Whether an announcement's bytes are copied into their upload memory with the feed's lock let go
/// ([`Later`]; `LARP_FEED_COPY_LATER=0`: under the lock, as before).
fn copies_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_FEED_COPY_LATER").is_none_or(|v| v != "0"))
}

/// Announcements whose bytes are being copied with the lock let go ([`Later`]).
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

/// The copies of one announcement's bytes into the upload memory cut for them, made by the announcing
/// thread once it has let the feed's lock go: the copy was the longest thing done under the lock, and
/// every thread of the title that writes the heap stood behind it.
///
/// The pieces are cut and their copies queued under the lock, in the order of the announcements, and
/// the announcement is counted in flight ([`IN_FLIGHT`]) before the lock is let go; a send takes the
/// queue under the lock and waits there until none is in flight ([`settle`]), so no queued copy goes
/// to the card with its bytes not yet in upload memory, and none begins meanwhile. What this gives
/// up: with the copy under the lock, two announcements of the same bytes held them as they were at
/// each one's turn; now the earlier one's copy may read bytes the title has begun to write again.
/// The later announcement's copy is behind it in the queue either way.
struct Later {
    n: usize,
    copies: [(usize, usize, usize); 4],
}

impl Later {
    fn run(&mut self) {
        if self.n == 0 {
            return;
        }
        for &(src, dst, len) in &self.copies[..self.n] {
            take(src, dst as *mut u8, len);
        }
        self.n = 0;
        IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }
}

/// With the feed's lock held and its queue taken: waits until no announcement's bytes are still being
/// copied ([`Later`]). None begins while the lock is held.
fn settle() {
    let mut spins = 0u32;
    while IN_FLIGHT.load(Ordering::Acquire) != 0 {
        spins += 1;
        if spins < 4000 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements; with the direct feed, the
/// nanoseconds announcements spent on the announcing threads, the feeder's
/// writes and their bytes, the nanoseconds its thread was busy, host
/// submissions and those that found blocks still marked, and the
/// nanoseconds submissions waited for the blocks ([`feeder`]).
static COUNTS: [AtomicU64; 2 * EVENTS + 13] = [const { AtomicU64::new(0) }; 2 * EVENTS + 13];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;
const DIRECT_NS: usize = 2 * EVENTS + 6;
const WRITTEN: usize = 2 * EVENTS + 7;
const FEEDER_NS: usize = 2 * EVENTS + 9;
const FLUSHES: usize = 2 * EVENTS + 10;
const FLUSH_NS: usize = 2 * EVENTS + 12;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is `len` bytes no one else writes meanwhile: upload
    // memory of ours under the feed's lock, or, with the direct feed, the
    // mapped card buffer: blocks of a partition one thread writes at a time
    // ([`feeder`]), or, with the check, under the feed's lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    fn push_queued(&mut self, buffer: ID3D12Resource, offset: u64, arena: Option<usize>, at: u64, len: u64) {
        if let Some(prev) = self.queued.last_mut()
            && prev.buffer == buffer
            && let Some(merged_len) =
                can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
        {
            prev.len = merged_len;
            prev.pieces += 1;
            return;
        }
        let was_empty = self.queued.is_empty();
        let seq = local::SEQ.fetch_add(1, Ordering::AcqRel);
        self.queued.push(Queued { buffer, offset, arena, at, len, pieces: 1, seq });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>, later: Option<&mut Later>) -> Result<(), Want> {
        let len = (to - from) as u64;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len, made)?;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `data` is mapped upload memory of `to - from` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
            self.push_queued(buffer, offset, arena, (from - start) as u64, len);
            return Ok(());
        }
        match later {
            Some(later) if later.n < later.copies.len() => {
                later.copies[later.n] = (from, data as usize, to - from);
                later.n += 1;
            }
            _ => take(from, data, to - from),
        }
        self.push_queued(buffer, offset, arena, (from - start) as u64, len);
        Ok(())
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
///
/// `mapped`: the card buffer mapped for the direct feed ([`Mapped`]); the
/// whole range is then written straight into it ([`fill_direct`]).
/// The mapping, if it holds all `len` bytes of the heap; a partial one is
/// dropped here (and so unmapped), and the heap goes through copies.
fn whole(mapped: Option<Mapped>, len: usize) -> Option<Mapped> {
    mapped.filter(|m| m.len >= len)
}

pub(crate) fn fill(shadow: &Arc<Shadow>, mapped: Option<Mapped>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    if let Some(mapped) = whole(mapped, end - start) {
        return fill_direct(shadow, start, end, mapped);
    }
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        if let Err(want) = feed.queue(start, start, end, &mut made, None) {
            #[cfg(feature = "diagnostics")]
            {
                feed.model = None;
            }
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// [`written`] of a transient page, by the thread beside the caller where it has one
/// (`crate::relay`: the render thread as it hands lists on, the longest task's thread): the
/// page's bytes are final when it is announced and stay until the lists that read them have
/// run, so they may be copied a moment later, and a send waits for the relays first. The
/// copies were the render thread's own, between the last task's end and the frame's: half a
/// millisecond at the house's light view, two and a half at its heavy one.
pub fn written_behind(address: usize, len: usize, event: Event) {
    unsafe extern "system" fn run(address: u64, len: u64, event: u64) {
        written(address as usize, len as usize, if event == 0 { Event::TransientRelease } else { Event::TransientRetired });
    }
    let which = match event {
        Event::TransientRelease => 0,
        Event::TransientRetired => 1,
        _ => return written(address, len, event),
    };
    if len < 4096 || crate::ab::study("pages") == Some(false) || !crate::relay::job(run, address as u64, len as u64, which) {
        written(address, len, event);
    }
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    // The direct feed: straight into the card buffer, no lock of the feed's.
    // (Study "direct", to measure it: through the copies while the word is clear, the card buffer
    // being the direct feed's all the same. Bytes may be stale for a frame after a flip.)
    if let Some(base) = direct()
        && crate::ab::study("direct") != Some(false)
    {
        written_direct(address, end, event, base);
        return;
    }
    // By the thread's own chunk and queue, with no lock shared with the other threads ([`local`]).
    if local::announce(address, len, event) {
        return;
    }
    let _after = (stop != 0).then(|| {
        local::touched(start, address.max(start), end.min(stop));
        local::After(start, address.max(start), end.min(stop))
    });
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    let mut later = Later { n: 0, copies: [(0, 0, 0); 4] };
    let defer = copies_later();
    loop {
        let mut feed = feed();
        // The direct feed began while this waited for the lock (it begins
        // under it, [`fill_direct`]): nothing is queued from now on, or a
        // copy sent at the next submission would put these bytes over later
        // ones written straight.
        if let Some(base) = direct()
            && crate::ab::study("direct") != Some(false)
        {
            drop(feed);
            drop(made);
            written_direct(at, end, event, base);
            return;
        }
        let held = crate::cardzones::times().then(std::time::Instant::now);
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0;
            for (a, b) in pieces {
                match feed.queue(start, a, b, &mut made, defer.then_some(&mut later)) {
                    Ok(()) => {
                        kept += b - a;
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, (b - a) as u64);
                        // With the check: the differing runs this covers are stated.
                        #[cfg(feature = "diagnostics")]
                        if let Feed { follow, model: Some(model), .. } = &mut *feed {
                            follow.stated(a, b, event, model, start);
                        }
                    }
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused {
                    count(REFUSED, 1);
                    refused = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        // In flight from before the lock is let go, so a send that takes the queue next waits.
        if later.n > 0 {
            IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        }
        drop(feed);
        later.run();
        if let Some(held) = held {
            count(HELD_US, held.elapsed().as_micros() as u64);
        }
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    // The direct feed's set first, with its own lock let go before the
    // feed's is taken (the direct feed takes them in the other order).
    CARDS_OWN.write().unwrap_or_else(|e| e.into_inner()).clone_from(&joined);
    let mut feed = feed();
    feed.cards_own = joined;
    local::CARDS_VERSION.fetch_add(1, Ordering::AcqRel);
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 13] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    if direct().is_some() {
        // What the direct feed costs the threads that announce (the title's
        // job threads), the feeder, and the host submissions that wait for it.
        let pieces: u64 = (0..EVENTS).map(|e| c[2 * e]).sum();
        let bytes: u64 = (0..EVENTS).map(|e| c[2 * e + 1]).sum();
        tracing::info!(
            "the fed graphics heap written straight (LARP_FEED_DIRECT), per frame: {:.1} announcements ({:.2} MB) marked \
             in {:.0} microseconds on the announcing threads (timed with LARP_CARD_TIMES only); {:.2} MB written by the feeder, busy {:.0} microseconds; \
             {:.1} host submissions, {:.1} of them with blocks still to write, waiting {:.0} microseconds in all",
            n(pieces),
            n(bytes) / 1e6,
            n(c[DIRECT_NS]) / 1e3,
            n(c[WRITTEN + 1]) / 1e6,
            n(c[FEEDER_NS]) / 1e3,
            n(c[FLUSHES]),
            n(c[FLUSHES + 1]),
            n(c[FLUSH_NS]) / 1e3,
        );
    }
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(q.buffer == r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let j = local::JOINED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies gathered (LARP_CARD_TIMES), per frame: {:.1} pieces joined to their window's block, {:.1} blocks given a region, {:.1} KB between pieces taken with them",
        j[0],
        j[1],
        j[2] / 1e3,
    );
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// The direct feed's switch, `LARP_FEED_DIRECT`: `1`, `on`, `true` or `yes`
/// (case and surrounding whitespace ignored) turn it on; anything else, or
/// unset, leaves it off.
fn direct_switch(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| {
        ["1", "on", "true", "yes"].iter().any(|on| v.eq_ignore_ascii_case(on))
    })
}

/// Whether the direct feed is asked for (`LARP_FEED_DIRECT`, off by
/// default), read once.
fn direct_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // On unless said otherwise (`LARP_FEED_DIRECT=0`): at a heavy view, in one run and word against
    // word with the copies of a thread's own path, 0.84 +-0.10 ms a frame shorter (fda3).
    *ON.get_or_init(|| std::env::var("LARP_FEED_DIRECT").ok().is_none_or(|v| direct_switch(Some(&v))))
}

/// Whether the direct feed is taken, given whether it is asked for and how
/// the host gives card memory the CPU maps: only over D3D12 GPU upload
/// heaps. NVAPI CPU-visible VRAM is not used for it (the fed heap is
/// large, and BAR1 is shared with everything else that maps card memory);
/// without GPU upload heaps the feed copies as it always has.
fn direct_chosen(asked: bool, kind: Option<crate::host::CardMapped>) -> bool {
    asked && kind == Some(crate::host::CardMapped::GpuUpload)
}

/// Whether the fed heap's card buffer is to be made over a GPU upload heap
/// and mapped for the direct feed (`crate::shadow`'s `fed_copy`); `kind`:
/// `Host::card_mapped_kind`. Says once why not, when asked for.
pub(crate) fn direct_wanted(kind: Option<crate::host::CardMapped>) -> bool {
    let asked = direct_asked();
    let chosen = direct_chosen(asked, kind);
    if asked && !chosen {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "the fed graphics heap: LARP_FEED_DIRECT asked for, but the host has no D3D12 GPU upload heaps; fed through copies"
            )
        });
    }
    chosen
}

/// The fed heap's card buffer mapped for the direct feed: `len` bytes at
/// `at`, the heap's first byte at `at` (`crate::shadow`'s `fed_copy`). The
/// memory is write-combined card memory: written, never read.
///
/// It owns the mapping: dropped, it unmaps the buffer (`unmap`), so a
/// mapping the direct feed does not take (another fill came first, or it is
/// too small) is undone before its buffer goes. The direct feed keeps the
/// one it takes for the run ([`Mapped::keep`]).
pub(crate) struct Mapped {
    at: usize,
    len: usize,
    unmap: Option<Box<dyn FnOnce() + Send>>,
}

impl Mapped {
    /// The mapping at `at`, undone by `unmap`. A null mapping is undone at
    /// once and `None` comes back.
    pub(crate) fn new(at: *mut u8, len: usize, unmap: Box<dyn FnOnce() + Send>) -> Option<Mapped> {
        if at.is_null() {
            unmap();
            return None;
        }
        Some(Mapped { at: at as usize, len, unmap: Some(unmap) })
    }

    /// The mapping stays for the run: its address, with nothing to undo
    /// when this goes.
    fn keep(mut self) -> usize {
        self.unmap = None;
        self.at
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        if let Some(unmap) = self.unmap.take() {
            unmap();
        }
    }
}

/// The mapped card buffer's address once the direct feed has begun
/// ([`fill_direct`]); 0 before, or without it. Set once, under the feed's
/// lock, after [`RANGE`].
static DIRECT: AtomicUsize = AtomicUsize::new(0);

fn direct() -> Option<usize> {
    match DIRECT.load(Ordering::Acquire) {
        0 => None,
        at => Some(at),
    }
}

mod feeder;

/// [`Feed::cards_own`] for the direct feed ([`cards_own`] sets both). Its
/// writers hold it for reading from their cut through their writes, so a
/// flip that makes a range the card's waits until bytes already cut for it
/// are written.
static CARDS_OWN: std::sync::RwLock<Vec<(usize, usize)>> = std::sync::RwLock::new(Vec::new());

/// Stores to write-combined memory out of the core's buffers before what
/// follows: a writer lets its partition's lock go after it ([`feeder`]), so
/// another writer's bytes over the same blocks cannot land first, and the
/// title's next submission finds them in card memory.
#[inline]
fn store_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of x86-64. (On the pinned toolchain the
    // intrinsic is still `unsafe` to call: E0133 without the block.)
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// The first fill with the direct feed: the heap's whole range `[start,
/// end)` written straight into the mapped card buffer, under the feed's
/// lock; then the direct feed begins ([`DIRECT`], set under the same lock
/// after [`RANGE`]). An announcement that took the lock before is dropped
/// (the fill reads after it); one that takes it after writes straight
/// ([`written`]). False if another fill came first.
/// The direct feed begins ([`fill_direct`]): set before the heap's range is said, for the threads'
/// own path ([`local`]), which takes no lock of the feed's.
static DIRECT_COMING: AtomicBool = AtomicBool::new(false);

fn fill_direct(shadow: &Arc<Shadow>, start: usize, end: usize, mapped: Mapped) -> bool {
    let mut feed = feed();
    if feed.heap.is_some() {
        return false;
    }
    let dst = mapped.at as *mut u8;
    // With the check: taken into the model, and from there into the card
    // buffer (not read back).
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut model = vec![0; end - start];
        take(start, model.as_mut_ptr(), end - start);
        // SAFETY: the mapping holds the heap's range (`fill`); apart from
        // the model.
        unsafe { std::ptr::copy_nonoverlapping(model.as_ptr(), dst, end - start) };
        feed.model = Some(model);
    }
    #[cfg(feature = "diagnostics")]
    let modelled = feed.model.is_some();
    #[cfg(not(feature = "diagnostics"))]
    let modelled = false;
    if !modelled {
        take(start, dst, end - start);
    }
    store_fence();
    feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
    let _ = FED.set(shadow.clone());
    DIRECT_COMING.store(true, Ordering::SeqCst);
    RANGE[0].store(start as u64, Ordering::Release);
    RANGE[1].store(end as u64, Ordering::Release);
    let megabytes = mapped.len >> 20;
    // The feeder, before the direct feed is published, so every announcement
    // it takes marks; not with the check, whose model the writes keep.
    if !modelled {
        feeder::start(start, end, mapped.at);
    }
    DIRECT.store(mapped.keep(), Ordering::Release);
    drop(feed);
    tracing::info!(
        "the title's graphics heap {start:#x}+{:#x}: one buffer in a GPU upload heap, {} MB, written straight from title \
         memory by a feeder thread at the title's announcements (LARP_FEED_DIRECT); nothing queued, nothing copied at \
         submissions",
        end - start,
        megabytes
    );
    true
}

/// [`written`] with the direct feed: title bytes `[address, end)`, cut to
/// the heap's range, marked for the feeder to write ([`feeder`]); with the
/// diagnostics check (`LARP_HEAP_CHECK`), whose model and follow-ups the
/// writes keep, written here under the feed's lock ([`written_checked`]).
fn written_direct(address: usize, end: usize, event: Event, base: usize) {
    // (Timed for the line of `LARP_CARD_TIMES` only: two clock reads at each of 8,000
    // announcements a frame, on the update's job threads.)
    let started = crate::cardzones::times().then(std::time::Instant::now);
    let (hs, he) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    let (from, to) = (address.max(hs), end.min(he));
    if from >= to {
        return;
    }
    match feeder::get() {
        Some(f) => {
            f.mark(from, to);
            count(2 * event as usize, 1);
            count(2 * event as usize + 1, (to - from) as u64);
        }
        None => written_checked(from, to, event, base, hs),
    }
    if let Some(started) = started {
        count(DIRECT_NS, started.elapsed().as_nanos() as u64);
    }
}

/// The direct feed without the feeder (with the check): title bytes
/// `[from, to)` of the heap at `hs`, without the card's own ranges,
/// written into the mapped card buffer at `base` under the feed's lock,
/// which orders writes of the same bytes, with [`CARDS_OWN`] held from the
/// cut through the writes; with the check, through the model.
fn written_checked(from: usize, to: usize, event: Event, base: usize, hs: usize) {
    let own = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_mut))]
    let mut feed = feed();
    let mut kept = 0;
    for (a, b) in outside(from, to, &own) {
        let dst = (base + (a - hs)) as *mut u8;
        #[cfg(feature = "diagnostics")]
        if let Feed { model: Some(model), follow, .. } = &mut *feed {
            let beside = &mut model[a - hs..b - hs];
            take(a, beside.as_mut_ptr(), b - a);
            // SAFETY: the mapping holds the heap's range; `[a, b)` lies in
            // it, apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), dst, b - a) };
            follow.stated(a, b, event, model, hs);
        } else {
            take(a, dst, b - a);
        }
        #[cfg(not(feature = "diagnostics"))]
        take(a, dst, b - a);
        kept += b - a;
        count(2 * event as usize, 1);
        count(2 * event as usize + 1, (b - a) as u64);
    }
    store_fence();
    if kept < to - from {
        count(REFUSED, 1);
        count(REFUSED + 1, (to - from - kept) as u64);
    }
    drop(feed);
    drop(own);
}

/// Before host submission lists go, with the direct feed: every block
/// announced so far written into the card buffer ([`feeder`]).
pub(crate) fn feeder_flush() {
    if let Some(f) = feeder::get() {
        f.flush();
    }
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Drains queued fed-heap copies for submission `number` so `Host::submit`
/// can batch them with disjoint `small_send` copies in one `copy_send` call.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    // (The announcements left to the relays' threads are made: [`written_behind`].)
    crate::relay::settle_all();
    let (queued, buffer) = {
        let mut feed = feed();
        QUEUED.store(false, Ordering::SeqCst);
        let mut queued = std::mem::take(&mut feed.queued);
        local::drain(&mut feed.staging, number, &mut queued);
        if queued.is_empty() {
            return None;
        }
        settle();
        take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| feed.staging.taken(arena, number));
        let heap = feed.heap.as_ref()?;
        (queued, heap.shadow.buffer.clone())
    };
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer))
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    crate::relay::settle_all();
    let (queued, buffer) = {
        let mut feed = feed();
        QUEUED.store(false, Ordering::SeqCst);
        let mut queued = std::mem::take(&mut feed.queued);
        local::drain(&mut feed.staging, number, &mut queued);
        if queued.is_empty() {
            return;
        }
        settle();
        take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| feed.staging.taken(arena, number));
        let Some(heap) = &feed.heap else { return };
        (queued, heap.shadow.buffer.clone())
    };
    if crate::cardzones::times() {
        lie(&queued);
    }
    // Borrow both destination (`&buffer`) and source (`&q.buffer`) via `CopyRef`
    // so `copy_send_refs` performs zero per-copy COM AddRef/Release traffic.
    let copies: Vec<CopyRef<'_>> = queued
        .iter()
        .map(|q| CopyRef {
            class: CopyClass::Heap,
            to: &buffer,
            from: &q.buffer,
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    host.copy_send_refs(number, &copies);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    for q in queued {
        if q.arena.is_none() {
            crate::host::retire(q.buffer);
        }
    }
}

/// Announcements by the thread's own upload memory and queue.
///
/// Every thread of the title that writes the graphics heap announces its bytes, some nine thousand
/// times a frame from a dozen threads at once, and each announcement took the feed's one lock to cut
/// its piece and queue its copy: in a profile at 36 ms a frame the update's threads spent 12 ms a
/// frame in announcements, 2 of them copying and the rest at the lock. That bought no frame time
/// while the frame waited for one long task; with the tasks taken longest first the frame is as
/// long as the processors' work, and it does.
///
/// A thread has a chunk of upload memory of its own ([`CHUNK`] bytes, one piece cut from the feed's
/// arenas under the feed's lock, once per chunk), cuts its pieces from it, copies the bytes, and
/// queues the copy on a queue of its own under that queue's lock, which only a send shares. A
/// queued copy has its bytes already, and a number ([`SEQ`]) taken with its place in the queue: a
/// send takes, from every queue, the copies numbered before it began, and puts them and the feed's
/// own in that order. So copies still go to the card in the order they were queued, whatever
/// threads queued them; what is given up is that the bytes were taken in that same order too (two
/// threads announcing the same bytes at once, which on the console the card could read half
/// written).
///
/// A chunk is one piece to the arenas: it is given back ([`Staging::taken`]) when a send has taken
/// the last copy out of it and its thread has left it for the next, or has cut nothing from it
/// for [`IDLE_SENDS`] sends (a thread that announces little would hold its arena for good):
/// under the feed's lock and the queue's in every place. `LARP_FEED_LOCAL=0`: every announcement
/// under the feed's lock, as before.
mod local {
    use super::{Event, QUEUED, Queued, RANGE, REFUSED, count, feed, no_upload_memory, outside, take};
    use crate::staging::{Made, Piece, Staging};
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    /// The bytes of a thread's chunk.
    const CHUNK: u64 = 1 << 20;
    /// An announcement of more than this goes the feed's way.
    const MOST: usize = (CHUNK / 4) as usize;
    /// A chunk nothing was cut from for this many sends, with none of its copies waiting, is given back.
    const IDLE_SENDS: u64 = 256;

    /// The next copy's number.
    pub(super) static SEQ: AtomicU64 = AtomicU64::new(1);
    /// Counts the changes of the card's own ranges (`super::cards_own`), under the feed's lock.
    pub(super) static CARDS_VERSION: AtomicU64 = AtomicU64::new(1);
    /// Counts the sends ([`drain`]).
    static SENDS: AtomicU64 = AtomicU64::new(0);

    // Copies gathered into blocks.
    //
    // The title's threads announce their bytes a few kilobytes at a time, piece beside piece out of
    // the same pools, and every piece was a copy of its own on the copy queue: some six to eight
    // thousand `CopyBufferRegion` calls a frame on the submitting thread (4 to 8 ms of its 15 where
    // the scene is heavy, and the frames whose present comes late are the ones with the most),
    // though sorted by where they go they lie in about a hundred runs with a few hundred bytes
    // between neighbours. A window of the card buffer ([`WIN`] bytes) now has one copy that the
    // small pieces written into it are gathered in ([`Block`]), whichever threads announce them:
    // a piece of at most [`SMALL`] bytes within [`GAP`] bytes of what the window's copy carries,
    // with that copy still waiting for a send, is joined to it. The copy then has a region of its
    // chunk that mirrors the window; the piece's bytes and those between are taken there, and one
    // copy carries them. The bytes between are title memory as it is, which is what the card
    // holds or is about to be sent for every byte the CPU writes; never the card's own ranges.
    //
    // The order of copies: a block has the number of its first piece, and every small piece of
    // its window after it is in it or begins the window's next block, so blocks of a window are
    // in the order of their pieces. An announcement that is not gathered (a large one, or one by
    // the feed's lock) ends the blocks of the windows it touches before its bytes are taken and
    // again once its copy is queued ([`touched`]): no piece announced after it is in a block
    // numbered before it. `LARP_FEED_BLOCKS=0`: every piece a copy of its own, as before.

    /// The bytes of a window of the card buffer, and of the region of a chunk that mirrors one.
    const WIN: u64 = 64 << 10;
    /// A piece of more than this is a copy of its own.
    const SMALL: usize = 32 << 10;
    /// The most bytes between a piece and the block it is joined to.
    const GAP: u64 = 4096;
    /// No region yet: the block is one piece, cut like any.
    const NONE: u64 = u64::MAX;

    /// A window's copy that pieces are joined to while it waits for a send, under the window's lock.
    struct Block {
        /// The queue it is on, its place among all that queue ever held, and the chunk it was cut from.
        owner: Arc<Shared>,
        abs: u64,
        chunk: u64,
        /// Where in the chunk its region begins ([`NONE`]: it has none yet).
        region: u64,
        /// What it carries of the card buffer, `[lo, hi)`.
        lo: u64,
        hi: u64,
    }

    /// Per window of the heap, its block. A window's lock is taken before a queue's and before the feed's.
    static WINDOWS: OnceLock<Box<[Mutex<Option<Block>>]>> = OnceLock::new();
    /// Since the last line: pieces joined to a block, blocks given a region, bytes between taken.
    pub(super) static JOINED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    fn blocks() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LARP_FEED_BLOCKS").is_none_or(|v| v != "0")) && crate::ab::study("blocks") != Some(false)
    }

    fn windows() -> &'static [Mutex<Option<Block>>] {
        WINDOWS.get_or_init(|| {
            let len = RANGE[1].load(Ordering::Acquire).saturating_sub(RANGE[0].load(Ordering::Acquire));
            (0..len.div_ceil(WIN) + 1).map(|_| Mutex::new(None)).collect()
        })
    }

    /// An announcement that is not gathered takes title bytes `[from, to)` of the heap that begins
    /// at `start`: the blocks of the windows it touches end here.
    pub(super) fn touched(start: usize, from: usize, to: usize) {
        if from >= to || from < start || RANGE[1].load(Ordering::Acquire) == 0 {
            return;
        }
        let windows = windows();
        for w in (from - start) as u64 / WIN..=(to - 1 - start) as u64 / WIN {
            if let Some(window) = windows.get(w as usize) {
                *window.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
    }

    /// [`touched`] again when an announcement that is not gathered has queued its copies.
    pub(super) struct After(pub(super) usize, pub(super) usize, pub(super) usize);

    impl Drop for After {
        fn drop(&mut self) {
            touched(self.0, self.1, self.2);
        }
    }

    fn clear(from: usize, to: usize, cards: &[(usize, usize)]) -> bool {
        !cards.iter().any(|&(a, b)| a < to && b > from)
    }

    fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        // (Not with the direct feed asked for: a copy queued by a thread's own path while the
        // direct feed begins would land over bytes written straight after it.)
        *ON.get_or_init(|| std::env::var_os("LARP_FEED_LOCAL").is_none_or(|v| v != "0"))
    }

    /// A thread's chunk, under its queue's lock.
    struct Chunk {
        buffer: ID3D12Resource,
        arena: Option<usize>,
        /// Where it begins in its buffer, its mapping there, and the bytes cut from it.
        base: u64,
        data: usize,
        used: u64,
        /// Its copies queued and not yet taken by a send, and its pieces cut whose copies are not
        /// queued yet (their bytes are being copied).
        left: u32,
        cutting: u32,
        /// The highest submission that took a copy of it, and the send count at its last cut.
        sent_in: u64,
        cut_at: u64,
    }

    struct Entry {
        seq: u64,
        offset: u64,
        at: u64,
        len: u64,
        /// The chunk it was cut from, by its number among the thread's.
        chunk: u64,
        buffer: ID3D12Resource,
        arena: Option<usize>,
    }

    #[derive(Default)]
    struct Queue {
        entries: Vec<Entry>,
        /// The thread's chunk now and its number, and chunks it has left that still have copies
        /// waiting (number, arena, copies left, the highest submission that took one).
        chunk: Option<Chunk>,
        number: u64,
        left_behind: Vec<(u64, Option<usize>, u32, u64)>,
        /// The copies sends have taken from it so far ([`Block::abs`] counts on from them).
        drained: u64,
    }

    struct Shared {
        queue: Mutex<Queue>,
    }

    // SAFETY: the chunk's mapping is written only by its thread, in pieces it has cut under the
    // queue's lock; D3D12 objects are free-threaded.
    unsafe impl Send for Queue {}

    /// Every thread's queue.
    static ALL: Mutex<Vec<Arc<Shared>>> = Mutex::new(Vec::new());

    struct Mine {
        shared: Arc<Shared>,
        /// The card's own ranges as of the version beside them.
        cards: (u64, Vec<(usize, usize)>),
    }

    thread_local! {
        static MINE: RefCell<Option<Mine>> = const { RefCell::new(None) };
    }

    fn lock(shared: &Shared) -> std::sync::MutexGuard<'_, Queue> {
        shared.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A new chunk for the thread whose queue `shared` is, its old one left. False: no upload memory.
    fn next_chunk(shared: &Shared) -> bool {
        let mut made: Option<Made> = None;
        loop {
            let mut feed = feed();
            let mut queue = lock(shared);
            if let Some(old) = queue.chunk.take() {
                if old.left == 0 && old.cutting == 0 {
                    feed.staging.taken(old.arena, old.sent_in);
                } else {
                    let number = queue.number;
                    queue.left_behind.push((number, old.arena, old.left + old.cutting, old.sent_in));
                }
            }
            match feed.staging.cut_from(CHUNK, &mut made) {
                Ok(Piece { buffer, offset, data, arena }) => {
                    queue.number += 1;
                    queue.chunk = Some(Chunk {
                        buffer,
                        arena,
                        base: offset,
                        data: data as usize,
                        used: 0,
                        left: 0,
                        cutting: 0,
                        sent_in: 0,
                        cut_at: SENDS.load(Ordering::Relaxed),
                    });
                    drop(queue);
                    drop(feed);
                    drop(made);
                    return true;
                }
                Err(want) => {
                    drop(queue);
                    drop(feed);
                    drop(made.take());
                    match want.make() {
                        Some(m) => made = Some(m),
                        None => return false,
                    }
                }
            }
        }
    }

    /// Title bytes `[a, b)`, a piece of one window of the heap that begins at `start`: joined to
    /// the window's block where that may be, else a copy of its own on this thread's queue and
    /// the window's block from here on. Bytes are taken under the window's lock and the lock of
    /// the queue the copy is on. False: no upload memory.
    fn gathered(mine: &Mine, start: usize, a: usize, b: usize) -> bool {
        let (pa, pb) = ((a - start) as u64, (b - start) as u64);
        let w = pa / WIN;
        let Some(window) = windows().get(w as usize) else { return false };
        let mut window = window.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(block) = window.as_mut() {
            let gap = if pa > block.hi {
                Some((block.hi, pa))
            } else if pb < block.lo {
                Some((pb, block.lo))
            } else {
                None
            };
            let near = gap.is_none_or(|(g0, g1)| g1 - g0 <= GAP && clear(start + g0 as usize, start + g1 as usize, &mine.cards.1));
            let joined = near
                && 'join: {
                    let mut queue = lock(&block.owner);
                    let drained = queue.drained;
                    // Still waiting for a send, on the chunk its queue's thread still cuts from.
                    if queue.number != block.chunk || block.abs < drained {
                        break 'join false;
                    }
                    let Some(chunk) = queue.chunk.as_mut() else { break 'join false };
                    let first = block.region == NONE;
                    let region = if first {
                        let at = chunk.used.next_multiple_of(16);
                        if at + WIN > CHUNK {
                            break 'join false;
                        }
                        chunk.used = at + WIN;
                        at
                    } else {
                        block.region
                    };
                    chunk.cut_at = SENDS.load(Ordering::Relaxed);
                    let (data, base) = (chunk.data, chunk.base);
                    let mirror = |x: u64| (data + (region + (x - w * WIN)) as usize) as *mut u8;
                    if first {
                        take(start + block.lo as usize, mirror(block.lo), (block.hi - block.lo) as usize);
                        JOINED[1].fetch_add(1, Ordering::Relaxed);
                    }
                    take(a, mirror(pa), b - a);
                    if let Some((g0, g1)) = gap {
                        take(start + g0 as usize, mirror(g0), (g1 - g0) as usize);
                        JOINED[2].fetch_add(g1 - g0, Ordering::Relaxed);
                    }
                    JOINED[0].fetch_add(1, Ordering::Relaxed);
                    let (lo, hi) = (block.lo.min(pa), block.hi.max(pb));
                    let entry = &mut queue.entries[(block.abs - drained) as usize];
                    entry.offset = base + region + (lo - w * WIN);
                    entry.at = lo;
                    entry.len = hi - lo;
                    drop(queue);
                    (block.region, block.lo, block.hi) = (region, lo, hi);
                    true
                };
            if joined {
                return true;
            }
        }
        // A copy of its own, the window's block from here on.
        let n = pb - pa;
        let piece = n.max(1).next_multiple_of(16);
        loop {
            {
                let mut queue = lock(&mine.shared);
                let number = queue.number;
                if let Some(chunk) = queue.chunk.as_mut().filter(|c| c.used + piece <= CHUNK) {
                    let at = chunk.used;
                    chunk.used += piece;
                    chunk.left += 1;
                    chunk.cut_at = SENDS.load(Ordering::Relaxed);
                    let (dst, offset, buffer, arena) = (chunk.data + at as usize, chunk.base + at, chunk.buffer.clone(), chunk.arena);
                    take(a, dst as *mut u8, b - a);
                    let seq = SEQ.fetch_add(1, Ordering::AcqRel);
                    let abs = queue.drained + queue.entries.len() as u64;
                    queue.entries.push(Entry { seq, offset, at: pa, len: n, chunk: number, buffer, arena });
                    *window = Some(Block { owner: mine.shared.clone(), abs, chunk: number, region: NONE, lo: pa, hi: pb });
                    return true;
                }
            }
            if !next_chunk(&mine.shared) {
                return false;
            }
        }
    }

    /// The announcement of `[address, address + len)` as `super::written` makes it, by this
    /// thread's chunk and queue. False: not made here (the caller goes the feed's way).
    pub(super) fn announce(address: usize, len: usize, event: Event) -> bool {
        // Study "feedlocal": by the feed's lock while the word is clear.
        if !on() || len > MOST || crate::ab::study("feedlocal") == Some(false) {
            return false;
        }
        // With the check, the feed keeps a model of the bytes it queued, under its lock.
        #[cfg(feature = "diagnostics")]
        if super::check_on() {
            return false;
        }
        let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
        if stop == 0 {
            return false;
        }
        // The direct feed is there or about to be (said before the heap's range is, so whoever
        // sees the range sees this): nothing is queued here, or its copy would land over bytes
        // written straight after it. The caller goes on by the feed's lock, behind which the
        // direct feed begins.
        if super::DIRECT_COMING.load(Ordering::SeqCst) && crate::ab::study("direct") != Some(false) {
            return false;
        }
        let (from, to) = (address.max(start), address.saturating_add(len).min(stop));
        if from >= to {
            return true;
        }
        MINE.with_borrow_mut(|mine| {
            let mine = mine.get_or_insert_with(|| {
                let shared = Arc::new(Shared { queue: Mutex::new(Queue::default()) });
                ALL.lock().unwrap_or_else(|e| e.into_inner()).push(shared.clone());
                Mine { shared, cards: (0, Vec::new()) }
            });
            if mine.cards.0 != CARDS_VERSION.load(Ordering::Acquire) {
                let feed = feed();
                mine.cards = (CARDS_VERSION.load(Ordering::Acquire), feed.cards_own.clone());
            }
            let mut kept = 0;
            let blocks = blocks();
            let pieces = outside(from, to, &mine.cards.1);
            for (a, b) in pieces {
                let n = (b - a) as u64;
                // A small piece, window by window: joined to the thread's last copy there, or its own.
                if blocks && b - a <= SMALL {
                    let mut x = a;
                    while x < b {
                        let y = b.min(start + ((((x - start) as u64) / WIN + 1) * WIN) as usize);
                        if !gathered(mine, start, x, y) {
                            no_upload_memory();
                            return;
                        }
                        x = y;
                    }
                    if !QUEUED.load(Ordering::SeqCst) {
                        QUEUED.store(true, Ordering::SeqCst);
                    }
                    kept += b - a;
                    count(2 * event as usize, 1);
                    count(2 * event as usize + 1, n);
                    continue;
                }
                touched(start, a, b);
                let _after = After(start, a, b);
                let piece = n.max(1).next_multiple_of(16);
                // The piece: cut under the queue's lock.
                let cut = loop {
                    {
                        let mut queue = lock(&mine.shared);
                        let number = queue.number;
                        if let Some(chunk) = queue.chunk.as_mut().filter(|c| c.used + piece <= CHUNK) {
                            let at = chunk.used;
                            chunk.used += piece;
                            chunk.cutting += 1;
                            chunk.cut_at = SENDS.load(Ordering::Relaxed);
                            break Some((chunk.data + at as usize, chunk.base + at, number, chunk.buffer.clone(), chunk.arena));
                        }
                    }
                    if !next_chunk(&mine.shared) {
                        break None;
                    }
                };
                let Some((dst, offset, number, buffer, arena)) = cut else {
                    no_upload_memory();
                    return;
                };
                // The bytes first: a queued copy has them.
                take(a, dst as *mut u8, b - a);
                let at = (a - start) as u64;
                {
                    let mut queue = lock(&mine.shared);
                    // The chunk the piece was cut from: the thread's own still (only it leaves it).
                    if let Some(chunk) = queue.chunk.as_mut() {
                        chunk.cutting -= 1;
                    }
                    // (Not with blocks: the copy before may be a window's block.)
                    let merged = match queue.entries.last_mut() {
                        Some(prev) if !blocks && prev.chunk == number && prev.offset + prev.len == offset && prev.at + prev.len == at => {
                            prev.len += n;
                            true
                        }
                        _ => false,
                    };
                    if !merged {
                        let seq = SEQ.fetch_add(1, Ordering::AcqRel);
                        if let Some(chunk) = queue.chunk.as_mut() {
                            chunk.left += 1;
                        }
                        queue.entries.push(Entry { seq, offset, at, len: n, chunk: number, buffer, arena });
                    }
                }
                // After the copy is on the queue: a send that clears the word then finds the copy.
                if !QUEUED.load(Ordering::SeqCst) {
                    QUEUED.store(true, Ordering::SeqCst);
                }
                kept += b - a;
                count(2 * event as usize, 1);
                count(2 * event as usize + 1, n);
            }
            if kept < to - from {
                count(REFUSED, 1);
                count(REFUSED + 1, (to - from - kept) as u64);
            }
        });
        true
    }

    /// For submission `number`, under the feed's lock (`staging` is the feed's): every thread's
    /// copies numbered before now go behind `queued`, and all of it is put in the copies' order.
    pub(super) fn drain(staging: &mut Staging, number: u64, queued: &mut Vec<Queued>) {
        let before = SEQ.load(Ordering::Acquire);
        let sends = SENDS.fetch_add(1, Ordering::Relaxed) + 1;
        let was = queued.len();
        let all = ALL.lock().unwrap_or_else(|e| e.into_inner());
        for shared in all.iter() {
            let mut queue = lock(shared);
            let n = queue.entries.partition_point(|e| e.seq < before);
            let taken: Vec<Entry> = queue.entries.drain(..n).collect();
            queue.drained += n as u64;
            let current = queue.number;
            for e in taken {
                if e.chunk == current {
                    if let Some(chunk) = queue.chunk.as_mut() {
                        chunk.left -= 1;
                        chunk.sent_in = chunk.sent_in.max(number);
                    }
                } else if let Some(i) = queue.left_behind.iter().position(|l| l.0 == e.chunk) {
                    let l = &mut queue.left_behind[i];
                    l.2 -= 1;
                    l.3 = l.3.max(number);
                    if l.2 == 0 {
                        staging.taken(l.1, l.3);
                        queue.left_behind.swap_remove(i);
                    }
                }
                queued.push(Queued { buffer: e.buffer, offset: e.offset, arena: e.arena, at: e.at, len: e.len, pieces: 0, seq: e.seq });
            }
            // A chunk its thread has not cut from for a while, with nothing of it waiting or being
            // copied, goes back to the arenas: the thread takes a new one when it next announces.
            if queue.chunk.as_ref().is_some_and(|c| c.left == 0 && c.cutting == 0 && c.used > 0 && sends.saturating_sub(c.cut_at) >= IDLE_SENDS)
                && let Some(old) = queue.chunk.take()
            {
                staging.taken(old.arena, old.sent_in.max(number));
            }
        }
        if queued.len() > was {
            queued.sort_by_key(|q| q.seq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }

    #[test]
    fn direct_switch_is_off_unless_asked() {
        assert!(!direct_switch(None));
        for off in ["", "0", "off", "false", "no", "2", "direct"] {
            assert!(!direct_switch(Some(off)), "{off:?} should leave it off");
        }
        for on in ["1", "on", "ON", "true", "Yes", " 1 ", "\t1\r\n"] {
            assert!(direct_switch(Some(on)), "{on:?} should turn it on");
        }
    }

    #[test]
    fn direct_feed_only_over_gpu_upload_heaps() {
        use crate::host::CardMapped;
        assert!(direct_chosen(true, Some(CardMapped::GpuUpload)));
        assert!(!direct_chosen(true, Some(CardMapped::Cvv)));
        assert!(!direct_chosen(true, None));
        assert!(!direct_chosen(false, Some(CardMapped::GpuUpload)));
        assert!(!direct_chosen(false, None));
    }

    #[test]
    fn mapped_refuses_a_null_mapping() {
        use std::sync::atomic::AtomicU32;
        static UNMAPS: AtomicU32 = AtomicU32::new(0);
        let unmap = || -> Box<dyn FnOnce() + Send> { Box::new(|| { UNMAPS.fetch_add(1, Ordering::Relaxed); }) };
        // A null mapping: undone at once, none given.
        assert!(Mapped::new(std::ptr::null_mut(), 1 << 20, unmap()).is_none());
        assert_eq!(UNMAPS.load(Ordering::Relaxed), 1);
        let mut byte = 0u8;
        let m = Mapped::new(&mut byte, 1, unmap()).expect("a mapping");
        assert_eq!((m.at, m.len), (&raw mut byte as usize, 1));
    }

    #[test]
    fn a_mapping_not_taken_is_undone_and_a_kept_one_is_not() {
        use std::sync::atomic::AtomicU32;
        static UNMAPS: AtomicU32 = AtomicU32::new(0);
        let unmap = || -> Box<dyn FnOnce() + Send> { Box::new(|| { UNMAPS.fetch_add(1, Ordering::Relaxed); }) };
        let mut bytes = [0u8; 2];
        // Not taken (another fill came first, or too small): undone when dropped.
        drop(Mapped::new(&mut bytes[0], 1, unmap()).expect("a mapping"));
        assert_eq!(UNMAPS.load(Ordering::Relaxed), 1);
        // Kept by the direct feed: its address, and never undone.
        let kept = Mapped::new(&mut bytes[1], 1, unmap()).expect("a mapping").keep();
        assert_eq!(kept, &raw mut bytes[1] as usize);
        assert_eq!(UNMAPS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn outside_cuts_out_the_cards_own_ranges() {
        let cut = |from, to, own: &[(usize, usize)]| outside(from, to, own).into_iter().collect::<Vec<_>>();
        assert_eq!(cut(0, 100, &[]), [(0, 100)]);
        assert_eq!(cut(0, 100, &[(20, 30), (50, 60)]), [(0, 20), (30, 50), (60, 100)]);
        assert_eq!(cut(25, 55, &[(20, 30), (50, 60)]), [(30, 50)]);
        assert!(cut(20, 30, &[(10, 40)]).is_empty());
        assert_eq!(cut(0, 10, &[(10, 20)]), [(0, 10)]);
    }

    /// The fallbacks: no mapping (no GPU upload heap, or `Map` failed) and
    /// a mapping smaller than the heap both leave the heap to the copies,
    /// and the partial mapping is unmapped; a whole one is taken.
    #[test]
    fn a_missing_or_partial_mapping_falls_back_to_the_copies() {
        let unmapped = Arc::new(AtomicU64::new(0));
        let heap = 4096;
        let mut memory = vec![0u8; heap + 64];
        let at = memory.as_mut_ptr();
        let map = |len: usize| {
            let unmapped = unmapped.clone();
            let unmap: Box<dyn FnOnce() + Send> = Box::new(move || {
                unmapped.fetch_add(1, Ordering::Relaxed);
            });
            Mapped::new(at, len, unmap)
        };
        assert!(whole(None, heap).is_none(), "no mapping: copies");
        assert!(whole(map(heap - 1), heap).is_none(), "a partial mapping: copies");
        assert_eq!(unmapped.load(Ordering::Relaxed), 1, "the partial mapping is unmapped");
        let taken = whole(map(heap), heap).expect("a whole mapping is taken");
        assert_eq!(unmapped.load(Ordering::Relaxed), 1, "the whole mapping stays mapped while held");
        drop(taken);
        assert!(whole(map(heap + 64), heap).is_some(), "a larger mapping is taken");
        assert!(!direct_chosen(true, None), "no card memory the CPU maps: no direct feed");
    }
}
