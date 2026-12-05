//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
    /// With [`split`]: what the title has set so far in the words handed
    /// over ([`forward`]), the state a part begun now would begin with.
    forward: Option<Box<crate::draw::State>>,
    /// Streams handed over to the recording's last part.
    handed: usize,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.forward = split_may().then(Box::default);
        self.handed = 0;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        recording.words.fetch_add(words.len() as u64, Relaxed);
        CHUNKS.fetch_add(1, Relaxed);
        // What the title set in these words, for a part that begins behind
        // them ([`split`]).
        if let Some(state) = &mut self.forward {
            forward(state, &words);
        }
        self.handed += 1;
        let part_len = split();
        let (part, schedule) = {
            let mut inner = held(&recording.inner);
            let part = inner.parts.len() - 1;
            inner.parts[part].chunks.push_back(words);
            let schedule = !std::mem::replace(&mut inner.parts[part].scheduled, true);
            if self.closed {
                // (Its last words: the close.)
                inner.parts[part].sealed = true;
            } else if part_len != 0
                && self.handed >= part_len
                && let Some(state) = &self.forward
            {
                // The part is long enough: what the title records from here
                // on is another's, translated beside it.
                inner.parts[part].sealed = true;
                inner.parts.push(Part { state: Some(Box::new(state.carried())), ..Default::default() });
                self.handed = 0;
                PARTS.fetch_add(1, Relaxed);
            }
            (part, schedule)
        };
        if schedule {
            held(&READY).push_back((recording.clone(), part));
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed || self.recording.is_none() {
            return;
        }
        // (Not by `put`: the words with the close are handed over as the
        // last.)
        self.words.push(CLOSE);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate, and the part of each that has them.
static READY: Mutex<VecDeque<(Arc<Recording>, usize)>> = Mutex::new(VecDeque::new());
/// Since the last line of the log: parts begun behind a recording's first
/// ([`split`]).
static PARTS: AtomicU64 = AtomicU64::new(0);

/// How many streams of [`CHUNK`] words a part of a recording has before
/// the next begins (`VICTORY_THIN_SPLIT=<n>`; `1`: 6; unset or 0: a recording
/// is one part, as before; A/B-able in diagnostics builds, which then go by
/// 6).
///
/// A recording was translated by one thread from its first word to its
/// last. At the title's boat mission one list of a frame has some 4,500
/// calls, 35 ms of one thread, of a frame of 37, while the seven other
/// threads that translate stood idle for 11 to 14 ms beside it (timeline
/// n3), and the thread that prepares submissions stood up to 9 ms for that
/// list. What a draw's translation needs of the calls before it is what the
/// title set (`crate::draw::State::carried`); the thread of the title that
/// records notes that as it hands the words over ([`forward`]), so a part
/// can begin, on a host list of its own, as soon as its first words are
/// there, whatever is left to translate before it. The parts' host lists
/// run in their order, as those of a list cut at its waits do
/// (`super::cut`).
fn split() -> usize {
    const USUAL: usize = 6;
    // (Finer parts in an A/B run's phases that name these: 2 and 3 streams.
    // Once the thread that prepares submissions was quick, what it stood
    // for was lists of some 1,500 calls a part still being translated, 5 to
    // 8 ms each, after the title had submitted them: timeline n11.)
    // While the thread that prepares submissions stands, what the title
    // records is most likely what it stands for: in parts of 3 streams,
    // which are translated sooner (`VICTORY_SPLIT_STANDING=1`; off: 6 as at
    // all other times; A/B-able). Parts of 3 at all times cost more than
    // they gave (A/B run ab_g27), though that thread stood half as long;
    // only while it stands: +0.12 +-0.14 ms (ab_g30), nothing either way.
    if crate::queue::line_stands() && split_standing() {
        return 3;
    }
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_THIN_SPLIT_FINER") == Some(true) {
        return 2;
    }
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_THIN_SPLIT_FINE") == Some(true) {
        return 3;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_THIN_SPLIT") {
        return if on { USUAL } else { 0 };
    }
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("VICTORY_THIN_SPLIT").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(1) => USUAL,
        Some(n) => n,
        None => 0,
    })
}

/// See [`split`].
fn split_standing() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPLIT_STANDING") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_STANDING").is_some_and(|v| v == "1"))
}

/// Whether a recording may come to have parts ([`split`]): the title's
/// thread then notes what it sets from the recording's first word on.
fn split_may() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit("VICTORY_THIN_SPLIT").is_some() {
        return true;
    }
    split() != 0
}
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    /// Words handed over of it so far (diagnostics: [`Recording::standing`]).
    words: AtomicU64,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// The thread that prepares submissions stands at it ([`Recording::hurry`]).
    hurried: AtomicBool,
}

/// Since the start: recordings that took no list of ours, being empty
/// ([`empty_takes_none`]).
pub(crate) static EMPTY: AtomicU64 = AtomicU64::new(0);

/// Whether a recording that is a reset and a close, nothing between, takes
/// no list of ours (`VICTORY_EMPTY_NO_LIST=0`: one, as before).
///
/// The title makes some 800 lists at its start and closes each: every one
/// of them had a list of ours translated into, a host list and the driver's
/// allocator with it, kept until the title uses that list again. Some 2,050
/// host lists were alive at the title's boat mission, and the process's
/// private memory grew by gigabytes while they were made (the memory lines
/// of runs ab_g1 to ab_g23).
fn empty_takes_none() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EMPTY_NO_LIST").is_none_or(|v| v != "0"))
}

/// Whether a recording was ever hurried (then the threads look through
/// what is ready for a hurried one first).
static EVER_HURRIED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Whether this translating thread runs above normal for a hurried
    /// recording.
    static RAISED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether what the thread that prepares submissions stands at is
/// translated first and above normal priority while it is
/// (`VICTORY_HURRY=0`: in turn, as before; A/B-able).
///
/// That thread's stands end mostly with a list of ours closed (timeline n6:
/// 1.5 of 2.25 ms a frame on a quiet PC, 7.9 of 9.4 on a busy one): the
/// threads that translate run at normal priority, in line for a processor
/// with the title's threads, while the thread the frame waits for waits for
/// one of them. All of them above normal made the frame 1.4 ms longer (they
/// take the title's processors all the time); this is the one waited for,
/// while it is.
pub(crate) fn hurry_on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HURRY") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HURRY").is_none_or(|v| v != "0"))
}

struct Inner {
    /// Its parts, in the order of their words ([`split`]): one, unless it
    /// grew long.
    parts: Vec<Part>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// The title needs the open back list for a synchronous host API call.
    waiting_for_back: bool,
}

impl Default for Inner {
    fn default() -> Self {
        Inner { parts: vec![Part::default()], kept: Vec::new(), waiting_for_back: false }
    }
}

/// A part of a recording: the words of it not translated yet, and the list
/// of ours they go to.
#[derive(Default)]
struct Part {
    chunks: VecDeque<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// No more words come: another part began behind it, or the title
    /// closed the list.
    sealed: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// What the title had set where the part begins (not the first part's:
    /// that begins with the title's reset), until its list has it.
    state: Option<Box<crate::draw::State>>,
    /// That list is closed: by the stream, or at the part's end.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            words: AtomicU64::new(0),
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            hurried: AtomicBool::new(false),
        }
    }

    /// The thread that prepares submissions stands at this recording:
    /// what is ready of it is translated before other recordings', and the
    /// threads that translate it run above normal until they leave it
    /// ([`hurry_on`]).
    pub(crate) fn hurry(&self) {
        if self.done() || self.hurried.load(Relaxed) {
            return;
        }
        self.hurried.store(true, Release);
        EVER_HURRIED.store(true, Release);
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Diagnostics, for the line that stands at it (`crate::queue::behind`):
    /// the words written of it so far, and whether its list of ours stands at
    /// its close for the pass over the heap's views (`crate::host::aside`).
    pub(crate) fn standing(&self) -> (u64, bool) {
        let backs: Vec<usize> = held(&self.inner).parts.iter().map(|p| p.back).filter(|&b| b != 0).collect();
        let at_close = backs.into_iter().any(|back| {
            super::host_list(back as This).is_some_and(|host| crate::host::aside::waits(std::ptr::from_ref(host) as usize))
        });
        (self.words.load(Relaxed), at_close)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The lists of ours it went to, in the order they run in (none: it was
    /// never begun).
    pub(crate) fn backs(&self) -> Vec<This> {
        held(&self.inner).parts.iter().filter(|p| p.back != 0).map(|p| p.back as This).collect()
    }

    /// Translates what there is of part `part`.
    fn run(&self, part: usize) {
        loop {
            // (Hurried, also while it is at it: above normal from here to
            // the end of what this thread does of it.)
            if self.hurried.load(Relaxed) && !RAISED.get() {
                RAISED.set(true);
                // SAFETY: the calling thread's own priority.
                unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(windows_sys::Win32::System::Threading::GetCurrentThread(), 1) };
            }
            // The next words; or, with none left and none to come, the
            // part's end.
            let (chunk, back, state) = {
                let mut inner = held(&self.inner);
                let only = inner.parts.len() == 1;
                let p = &mut inner.parts[part];
                let chunk = p.chunks.pop_front();
                if chunk.is_none() && !(p.sealed && !p.closed && p.back != 0) {
                    p.scheduled = false;
                    if inner.waiting_for_back {
                        self.moved.notify_all();
                    }
                    return;
                }
                // A list the title reset and closed with nothing between
                // takes no list of ours (`empty_takes_none`): it is done.
                if only
                    && p.back == 0
                    && p.sealed
                    && p.chunks.is_empty()
                    && chunk.as_deref().is_some_and(|c| c.len() == 3 && c[0] == RESET | 1 << 16 && c[2] == CLOSE)
                    && empty_takes_none()
                {
                    p.closed = true;
                    p.scheduled = false;
                    EMPTY.fetch_add(1, Relaxed);
                    self.done.store(true, Release);
                    self.moved.notify_all();
                    drop(inner);
                    give_back(chunk.into_iter().collect());
                    STATS[2].fetch_add(1, Relaxed);
                    crate::queue::line_moved();
                    return;
                }
                if p.back == 0 {
                    p.back = back_list(self.kind) as usize;
                }
                (chunk, p.back as This, p.state.take())
            };
            // A part behind the first begins where the title did not: its
            // list is reset here and given what the title had set.
            if let Some(state) = state {
                begin_part(back, *state);
            }
            let closed = match &chunk {
                Some(chunk) => {
                    let began = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    if words_census::on() {
                        words_census::note(chunk);
                    }
                    let (calls, closed) = translate(back, chunk, || self.abandoned.load(Acquire));
                    STATS[0].fetch_add(calls, Relaxed);
                    STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                    closed
                }
                // The end of a part that another follows: its list is
                // closed as the title's close would have closed it.
                None => {
                    super::close(back);
                    true
                }
            };
            let mut inner = held(&self.inner);
            inner.kept.extend(chunk);
            if !closed {
                continue;
            }
            inner.parts[part].closed = true;
            // All of it is translated when the last part's list is closed
            // (the title's close) and every part's before it.
            let last = inner.parts.len() - 1;
            if !(inner.parts[last].sealed && inner.parts.iter().all(|p| p.closed)) {
                continue;
            }
            // The memory the title was handed out for the list is kept by
            // the list that runs last, whichever part it was named in.
            if last > 0 {
                let mut all = Vec::new();
                for p in &inner.parts[..last] {
                    // SAFETY: a list of ours that nothing records into now.
                    let uploads = unsafe { &(*(p.back as This).cast::<List>()).uploads };
                    all.append(&mut held(uploads));
                }
                // SAFETY: as above.
                let uploads = unsafe { &(*(inner.parts[last].back as This).cast::<List>()).uploads };
                held(uploads).append(&mut all);
            }
            let kept = std::mem::take(&mut inner.kept);
            self.done.store(true, Release);
            self.moved.notify_all();
            drop(inner);
            give_back(kept);
            STATS[2].fetch_add(1, Relaxed);
            crate::queue::line_moved();
        }
    }
}

/// The list `back` of ours begins a part of a recording behind its first
/// ([`split`]): reset as the title's reset has the first part's, with what
/// the title had set there, which is put on its host list
/// (`crate::draw::State::replay`, as for the host list behind a cut).
fn begin_part(back: This, state: crate::draw::State) {
    // (Only whether there is an allocator is looked at.)
    let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
    super::reset(back, allocator, std::ptr::null());
    super::with_state(back, |host, s| {
        *s = state;
        s.replay(host);
    });
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        let mut streams = std::mem::take(&mut inner.kept);
        let mut left = false;
        for part in &mut inner.parts {
            streams.extend(part.chunks.drain(..));
            if part.back != 0 {
                if !part.closed {
                    // Left in the middle.
                    left = true;
                    super::close(part.back as This);
                }
                held(&BACKS).push(part.back);
            }
        }
        give_back(streams);
        if left {
            STATS[3].fetch_add(1, Relaxed);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// Lists of ours nobody uses now.
pub(crate) fn backs_kept() -> usize {
    held(&BACKS).len()
}

/// Every list of ours made by [`back_list`].
static BACK_SET: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Whether `this` is a list of ours calls are translated onto, not one the
/// title holds: between its submission and its next part it needs no host
/// list ([`super::detach`] leaves it none, its reset takes an idle one).
pub(crate) fn is_back(this: This) -> bool {
    held(&BACK_SET).as_ref().is_some_and(|set| set.contains(&(this as usize)))
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    held(&BACK_SET).get_or_insert_with(Default::default).insert(list as usize);
    list
}

fn start() {
    let threads = std::env::var("VICTORY_THIN_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8usize).clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            loop {
                let (recording, part) = {
                    let mut ready = held(&READY);
                    loop {
                        // (Diagnostics: threads past the eighth stand by in
                        // an A/B run's phases that name `VICTORY_THIN_EIGHT`,
                        // to compare eight with more in one run.)
                        #[cfg(feature = "diagnostics")]
                        if (i >= 8 && crate::ab::pick("VICTORY_THIN_EIGHT") == Some(true))
                            || (i >= 6 && crate::ab::pick("VICTORY_THIN_SIX") == Some(true))
                        {
                            // (Asleep, not waiting: a wake meant for a
                            // thread that works must not come here.)
                            drop(ready);
                            std::thread::sleep(std::time::Duration::from_millis(20));
                            ready = held(&READY);
                            continue;
                        }
                        // (A hurried one first, if there ever was one.)
                        let hurried = if EVER_HURRIED.load(Relaxed) { ready.iter().position(|(r, _)| r.hurried.load(Relaxed)) } else { None };
                        match hurried.and_then(|i| ready.remove(i)).or_else(|| ready.pop_front()) {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                // Diagnostics: a part is translated 0.1 ms later in an A/B
                // run's phases that name the switch.
                #[cfg(feature = "diagnostics")]
                crate::cores::probe("VICTORY_PROBE_PART", 100);
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run(part))).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
                if RAISED.replace(false) {
                    // SAFETY: the calling thread's own priority.
                    unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(windows_sys::Win32::System::Threading::GetCurrentThread(), 0) };
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.close();
            front.submitted = true;
            front.recording.clone()
        })
        .collect()
}

/// Diagnostics (`VICTORY_WORDS_CENSUS=1`): how much of what the title
/// records it recorded word for word in an earlier frame: by piece of a
/// recording, and call by call (by kind of call). What a translation kept
/// across frames could be found by.
#[cfg(feature = "diagnostics")]
mod words_census {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(super) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_WORDS_CENSUS").is_some_and(|v| v == "1"))
    }

    const SHARDS: usize = 64;
    static SEEN: [Mutex<Option<HashMap<u64, u64>>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];
    /// Pieces: in an earlier frame, earlier in this one, new; and their words.
    static PIECES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    /// Calls by kind (the 64 most usual numbers): seen before, and all.
    static CALLS: [[AtomicU64; 2]; 96] = [const { [const { AtomicU64::new(0) }; 2] }; 96];

    fn hash(seed: u64, words: &[u64]) -> u64 {
        let mut h = seed ^ 0x9e37_79b9_7f4a_7c15;
        for &w in words {
            h = (h ^ w).wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 32;
        }
        h
    }

    /// Whether `key` was seen in an earlier frame (0), in this one (1), or never (2).
    fn seen(key: u64) -> usize {
        let frame = crate::frame::current();
        let mut shard = SEEN[(key >> 7) as usize % SHARDS].lock().unwrap_or_else(|e| e.into_inner());
        let map = shard.get_or_insert_with(HashMap::new);
        if map.len() > 200_000 {
            map.retain(|_, last| frame.saturating_sub(*last) < 8);
        }
        match map.insert(key, frame) {
            Some(last) if last < frame => 0,
            Some(_) => 1,
            None => 2,
        }
    }

    pub(super) fn note(stream: &[u64]) {
        let which = seen(hash(1, stream));
        PIECES[which].fetch_add(1, Relaxed);
        PIECES[3 + which].fetch_add(stream.len() as u64, Relaxed);
        let mut i = 0;
        while i < stream.len() {
            let (op, len) = ((stream[i] & 0xffff) as usize, (stream[i] >> 16) as usize);
            let Some(w) = stream.get(i..i + 1 + len) else { break };
            i += 1 + len;
            let c = &CALLS[op.min(95)];
            c[1].fetch_add(1, Relaxed);
            if seen(hash(2, w)) == 0 {
                c[0].fetch_add(1, Relaxed);
            }
        }
    }

    pub(super) fn line(frames: f64) {
        let p: [f64; 6] = std::array::from_fn(|i| PIECES[i].swap(0, Relaxed) as f64 / frames);
        let mut calls: Vec<(usize, f64, f64)> = CALLS
            .iter()
            .enumerate()
            .map(|(op, c)| (op, c[0].swap(0, Relaxed) as f64 / frames, c[1].swap(0, Relaxed) as f64 / frames))
            .filter(|c| c.2 >= 1.0)
            .collect();
        calls.sort_by(|a, b| b.2.total_cmp(&a.2));
        let all: f64 = calls.iter().map(|c| c.2).sum();
        let before: f64 = calls.iter().map(|c| c.1).sum();
        let by: Vec<String> = calls.iter().take(24).map(|c| format!("{}: {:.0} of {:.0}", c.0, c.1, c.2)).collect();
        tracing::info!(
            "words census per frame (VICTORY_WORDS_CENSUS): pieces {:.1} as in an earlier frame ({:.0} words), {:.1} as earlier in this frame ({:.0}), {:.1} new ({:.0}); calls {:.0} of {:.0} word for word as in one of the 8 frames before; by call number: {}",
            p[0], p[3], p[1], p[4], p[2], p[5], before, all, by.join(", ")
        );
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    if words_census::on() {
        words_census::line(frames);
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}; parts begun behind a list's first {:.1} (VICTORY_THIN_SPLIT={})",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3],
        PARTS.swap(0, Relaxed) as f64 / frames,
        split()
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Lets a host API record at the current position of the title's open list.
/// The caller is the sole writer of this list until its API call returns.
/// Only preceding chunks of this recording have to finish translation.
pub(crate) fn for_external(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    if super::host_list(this).is_some() {
        return Some(this);
    }
    let front = front(this);
    if front.closed {
        return None;
    }
    front.hand_over();
    let recording = front.recording.as_ref()?;
    let mut inner = held(&recording.inner);
    // (Every part: the place is behind all that was written.)
    if inner.parts.iter().any(|p| p.scheduled) {
        inner.waiting_for_back = true;
        inner = recording.moved.wait_while(inner, |i| i.parts.iter().any(|p| p.scheduled)).unwrap_or_else(|e| e.into_inner());
        inner.waiting_for_back = false;
    }
    // The last part's list: begun here if no word of the part was
    // translated yet (it began just now, at the words handed over).
    let last = inner.parts.len() - 1;
    if last > 0 && inner.parts[last].back == 0 {
        inner.parts[last].back = back_list(recording.kind) as usize;
    }
    let back = inner.parts[last].back;
    if let Some(state) = inner.parts[last].state.take() {
        begin_part(back as This, *state);
    }
    (back != 0).then_some(back as This)
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    // (What they hold is read here, while the title's memory is there.)
    let unneeded = super::groups_wait_unneeded(count, groups);
    front(this).put(BARRIER_GROUPS, &[u64::from(count), u64::from(unneeded)]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// What the calls of a stream set of what the title sets (the pipeline, the
/// heaps, root arguments, vertex and index buffers, targets, viewports,
/// scissors, the blend factor, the stencil reference, the depth bounds), in
/// `state`: as [`translate`] has their methods set it, with no list of ours
/// (`crate::draw::State`'s `forward_` and `set_` methods). Every method the
/// title's lists have that records is one of [`MINE`]; those not named here
/// draw, copy, clear, wait or write, and set nothing a later call reads.
fn forward(state: &mut crate::draw::State, stream: &[u64]) {
    const TOPOLOGY: u64 = Plain::TOPOLOGY as u64;
    const STENCIL_REF: u64 = Plain::STENCIL_REF as u64;
    const DEPTH_BOUNDS: u64 = Plain::DEPTH_BOUNDS as u64;
    const COMPUTE_TABLE: u64 = Plain::COMPUTE_TABLE as u64;
    const GRAPHICS_TABLE: u64 = Plain::GRAPHICS_TABLE as u64;
    const COMPUTE_CONSTANT: u64 = Plain::COMPUTE_CONSTANT as u64;
    const GRAPHICS_CONSTANT: u64 = Plain::GRAPHICS_CONSTANT as u64;
    const COMPUTE_VIEW: u64 = Plain::COMPUTE_VIEW as u64;
    const GRAPHICS_VIEW: u64 = Plain::GRAPHICS_VIEW as u64;
    const SET_PIPELINE: u64 = Plain::SET_PIPELINE as u64;
    fn items<'a, T>(items: *const T, count: usize) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: `count` items of the stream, written by the method that
        // recorded them.
        unsafe { std::slice::from_raw_parts(items, count) }
    }
    let mut i = 0;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        let arg = |k: usize| w.get(k).copied().unwrap_or(0);
        let n = arg(0) as usize;
        match op {
            RESET => {
                *state = crate::draw::State::default();
                state.set_pipeline(arg(0) as This);
            }
            SET_PIPELINE => state.set_pipeline(arg(0) as This),
            TOPOLOGY => state.forward_topology(arg(0) as u32),
            STENCIL_REF => state.forward_stencil_ref(arg(0) as u32),
            DEPTH_BOUNDS => state.forward_depth_bounds(Word::unword(arg(0)), Word::unword(arg(1))),
            COMPUTE_TABLE => state.set_table(true, arg(0) as u32, arg(1)),
            GRAPHICS_TABLE => state.set_table(false, arg(0) as u32, arg(1)),
            COMPUTE_CONSTANT => state.set_constants(true, arg(0) as u32, &[arg(1) as u32], arg(2) as u32),
            GRAPHICS_CONSTANT => state.set_constants(false, arg(0) as u32, &[arg(1) as u32], arg(2) as u32),
            COMPUTE_VIEW => state.set_view(true, arg(0) as u32, arg(1)),
            GRAPHICS_VIEW => state.set_view(false, arg(0) as u32, arg(1)),
            VIEWPORTS => state.forward_viewports(items(at::<D3D12_VIEWPORT>(w, 1, n), n)),
            SCISSORS => state.forward_scissors(items(at::<RECT>(w, 1, n), n)),
            // SAFETY: four floats of the stream, or null.
            BLEND_FACTOR => state.forward_blend_factor(unsafe { at::<[f32; 4]>(w, 1, n).as_ref() }),
            HEAPS => state.set_heaps(items(at::<This>(w, 1, n), n)),
            COMPUTE_CONSTANTS | GRAPHICS_CONSTANTS => {
                let count = arg(1) as usize;
                state.set_constants(op == COMPUTE_CONSTANTS, arg(0) as u32, items(at::<u32>(w, 2, count), count), (arg(0) >> 32) as u32);
            }
            // SAFETY: a view of the stream, or null.
            INDEX_BUFFER => state.set_index_buffer(unsafe { at::<IndexView>(w, 1, n).as_ref() }),
            VERTEX_BUFFERS => {
                let (start, count) = (arg(0) as u32, (arg(0) >> 32) as u32);
                if arg(1) != 0 {
                    state.set_vertex_buffers(start, items(at_or::<VertexView>(w, 2), count as usize));
                } else {
                    state.clear_vertex_buffers(start, count);
                }
            }
            TARGETS => {
                // (The views' records are in the stream, which is kept until
                // the recording is translated: the same places `translate`
                // names.)
                let n = n.min(8);
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if arg(1) >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if arg(2) != 0 { place(n) } else { 0 };
                state.forward_targets(&handles[..n], depth);
            }
            _ => {}
        }
    }
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => super::barrier_groups_as(list, n as u32, w.get(1).is_some_and(|&unneeded| unneeded != 0)),
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }
}
