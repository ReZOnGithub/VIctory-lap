//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster) and its core (which two of them may share).
fn cpu_sets() -> Vec<(u32, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.CoreIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The processors of group 0 that share each last-level (level 3) cache, a
/// mask each (none known: empty).
fn l3_masks() -> Vec<usize> {
    use windows_sys::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX};
    let mut masks = Vec::new();
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()) };
        if info.Size == 0 {
            break;
        }
        if info.Relationship == RelationCache {
            // SAFETY: a cache record (asked for), with at least its first group mask.
            let cache = unsafe { &info.Anonymous.Cache };
            let mask = unsafe { cache.Anonymous.GroupMask };
            if cache.Level == 3 && mask.Group == 0 && !masks.contains(&mask.Mask) {
                masks.push(mask.Mask);
            }
        }
        at += info.Size as usize;
    }
    masks
}

/// The bytes of the last-level cache each processor set of group 0 shares,
/// by set id (none known: empty).
fn l3_of_sets() -> Vec<(u32, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GetSystemCpuSetInformation, RelationCache, SYSTEM_CPU_SET_INFORMATION,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // The largest cache of each logical processor of group 0, by its index.
    let mut by_processor = [0u32; 64];
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()) };
        if info.Size == 0 {
            break;
        }
        if info.Relationship == RelationCache {
            // SAFETY: a cache record (asked for), with at least its first group mask.
            let cache = unsafe { &info.Anonymous.Cache };
            let mask = unsafe { cache.Anonymous.GroupMask };
            if mask.Group == 0 {
                for (p, size) in by_processor.iter_mut().enumerate() {
                    if mask.Mask >> p & 1 != 0 {
                        *size = (*size).max(cache.CacheSize);
                    }
                }
            }
        }
        at += info.Size as usize;
    }
    // Processor indices to set ids.
    let mut bytes = 0u32;
    // SAFETY: as for `cpu_sets`.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sizes = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 && let Some(&size) = by_processor.get(set.LogicalProcessorIndex as usize) {
            sizes.push((set.Id, size));
        }
        at += info.Size as usize;
    }
    sizes
}

/// Whether the cores of the largest last-level cache count as the fast
/// ones where all cores are of one class (`VICTORY_CACHE_CORES=0`: not).
/// On a processor with two core complexes of which one has the stacked cache
/// (Ryzen 7900X3D, 7950X3D, 9900X3D, 9950X3D) every core reports the same
/// efficiency class, so nothing was asked for: our threads ran on either
/// complex. Their work (compares, hashes, copies of tens of megabytes a
/// frame) is the kind the larger cache serves. Nothing changes on a processor
/// whose caches are all alike, or with two kinds of cores.
fn cache_cores() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CACHE_CORES") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CACHE_CORES").is_none_or(|v| v != "0"))
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_by_class(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets on the largest last-level cache (`l3`: bytes by set id), if
/// another one is smaller and the largest serves at least eight sets.
fn fast_by_cache(sets: &[(u32, u8, u8)], l3: &[(u32, u32)]) -> Vec<u32> {
    let size = |id: u32| l3.iter().find(|s| s.0 == id).map_or(0, |s| s.1);
    let sizes: Vec<u32> = sets.iter().map(|s| size(s.0)).collect();
    let (Some(&most), Some(&least)) = (sizes.iter().max(), sizes.iter().min()) else {
        return Vec::new();
    };
    if least == 0 || least == most {
        return Vec::new();
    }
    let fast: Vec<u32> = sets.iter().filter(|s| size(s.0) == most).map(|s| s.0).collect();
    if fast.len() < 8 { Vec::new() } else { fast }
}

/// The fast sets: those of the fastest class if there are slower ones, else
/// those of the largest cache ([`cache_cores`]). `now`: as things are at this
/// moment (else whether there could be any, for threads to ask at all).
fn fast_sets(sets: &[(u32, u8, u8)], now: bool) -> Vec<u32> {
    let by_class = fast_by_class(sets);
    if !by_class.is_empty() || (now && !cache_cores()) {
        return by_class;
    }
    static L3: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    fast_by_cache(sets, L3.get_or_init(l3_of_sets))
}

fn fast_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    fast_sets(sets, true)
}

/// The sets of one fast core of the last, and all the others, for
/// [`lane_core`]; `None` with fewer than six fast cores.
fn one_core(sets: &[(u32, u8, u8)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let best = sets.iter().map(|c| c.1).max()?;
    let mut cores: Vec<u8> = sets.iter().filter(|c| c.1 == best).map(|c| c.2).collect();
    cores.sort_unstable();
    cores.dedup();
    let core = *cores.last().filter(|_| cores.len() >= 6)?;
    let of = |own: bool| sets.iter().filter(|c| (c.2 == core) == own).map(|c| c.0).collect();
    Some((of(true), of(false)))
}

/// Whether the submitting thread has a fast core to itself, as far as this
/// process goes (`VICTORY_LANE_CORE=1`): nothing else of it runs on the
/// core's two threads. It was the one a frame waited for (94 % of it in a
/// street), and shared its core's units with whatever ran beside it.
fn lane_core() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LANE_CORE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LANE_CORE").is_some_and(|v| v == "1"))
}

/// Threads that asked: a handle of each, and whether it is the submitting one.
static ASKED: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());

/// What the threads of the process, and those that asked, are told now
/// ([`lane_core`], which may have changed).
pub(crate) fn settle() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets, SetThreadSelectedCpuSets};
    if stage() == 0 {
        return;
    }
    let sets = cpu_sets();
    let fast = fast_of(&sets);
    let one = one_core(&sets).filter(|_| lane_core());
    let others: &[u32] = one.as_ref().map_or(&[], |o| &o.1);
    let null = std::ptr::null::<u32>();
    // SAFETY: our own process and the system's own set ids (none: all).
    unsafe {
        let at = if others.is_empty() { null } else { others.as_ptr() };
        SetProcessDefaultCpuSets(GetCurrentProcess(), at, others.len() as u32);
    }
    let helpers: Vec<u32> = match &one {
        Some((own, _)) => fast.iter().copied().filter(|id| !own.contains(id)).collect(),
        None => fast.clone(),
    };
    for &(thread, lane) in ASKED.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let sets = match &one {
            Some((own, _)) if lane => own,
            _ => &helpers,
        };
        // SAFETY: a handle kept open, and the system's own set ids.
        unsafe { SetThreadSelectedCpuSets(thread as _, sets.as_ptr(), sets.len() as u32) };
    }
    tracing::info!(on = one.is_some(), core = ?one.as_ref().map(|o| &o.0), "the submitting thread has a core of its own (VICTORY_LANE_CORE)");
    tracing::info!(
        fast = fast.len(),
        of = sets.len(),
        by_cache = fast_by_class(&sets).is_empty() && !fast.is_empty(),
        threads = ASKED.lock().unwrap_or_else(|e| e.into_inner()).len(),
        "our threads' processors (VICTORY_CACHE_CORES)"
    );
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// Diagnostics: in an A/B run's phases that name `switch` the calling
/// thread stays `us` microseconds longer where it is (awake). What that adds
/// to the frame says whether the place is on the frame's path, before
/// anything is built to make it shorter.
#[cfg(feature = "diagnostics")]
pub(crate) fn probe(switch: &str, us: u64) {
    if crate::ab::pick(switch) != Some(true) {
        return;
    }
    let began = std::time::Instant::now();
    let long = std::time::Duration::from_micros(us);
    while began.elapsed() < long {
        std::hint::spin_loop();
    }
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, THREAD_SET_LIMITED_INFORMATION,
    };
    // Threads a frame waits for (and those their work is shared with) run
    // ahead of the ones that translate the title's list calls
    // (`VICTORY_BOOST`, on unless `0`): the process keeps 7 of 8 cores busy
    // at the boat (run bop2), and the thread that prepares submissions, which
    // sets the frame, stood in line with them for a processor.
    // (`VICTORY_BOOST=2`: the translating threads as well.)
    {
        static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let upto = *ON.get_or_init(|| match std::env::var("VICTORY_BOOST").ok().as_deref() {
            Some("0") => 0,
            Some("2") => 3,
            _ => 2,
        });
        // Known by its level where the priorities change while the title
        // runs: by the frames of late ([`settle_boost_by_frames`]), or in an
        // A/B run of diagnostics builds ([`settle_boost`]).
        #[cfg(feature = "diagnostics")]
        let changes = boost_by_frames() || boost_changes();
        #[cfg(not(feature = "diagnostics"))]
        let changes = boost_by_frames();
        if changes {
            // SAFETY: our own thread; the handle stays open.
            let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
            if !thread.is_null() {
                BOOSTED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, from, upto));
            }
        }
        if from <= upto && !(boost_by_frames() && from != 1 && crate::host::heavy_frames()) {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            // SAFETY: the calling thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), boost_level()) };
        }
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        // (whether there can be fast sets at all: `VICTORY_CACHE_CORES` may
        // change while the title runs, and `settle` follows it)
        (fast_sets(&sets, false), sets.len())
    });
    // All alike (or nothing known): nothing to ask for, but for the
    // submitting thread's own core ([`lane_core`]), which needs no faster
    // cores, only six of them: the rest of the process is kept off one core
    // and that thread on it ([`settle`]).
    if fast.is_empty() {
        // (Known too where the switch changes while the title runs,
        // `crate::ab`: it was only if on when the thread began, so a run
        // that began with it off never gave the thread its core.)
        #[cfg(feature = "diagnostics")]
        let may = crate::ab::bit("VICTORY_LANE_CORE").is_some();
        #[cfg(not(feature = "diagnostics"))]
        let may = false;
        if what == "victory-submit" && (lane_core() || may) {
            // SAFETY: our own thread; the handle stays open.
            let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
            if !thread.is_null() {
                ASKED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, true));
                settle();
            }
        }
        return;
    }
    // SAFETY: our own thread; the handle stays open.
    let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
    if thread.is_null() {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
        return;
    }
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, what == "victory-submit"));
    settle();
    tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
}

/// The calling thread, one the thread that prepares submissions waits for
/// without sharing its work with it, runs above normal as that thread and
/// its helpers do, unless `switch` is `0` (in an A/B run of diagnostics
/// builds that names `switch`: while it is on).
///
/// The threads that close host lists were such: a close is 0.02 ms of the
/// driver at the median, 0.2 at nine in ten, but the preparing thread
/// waited 2.4 ms a frame for them at the title's boat mission, up to 5 ms
/// at a time, with the closing thread woken and not run meanwhile
/// (timeline n4: sixteen processors and more threads than that wanting one,
/// those above normal first).
pub(crate) fn boost_by(switch: &'static str) {
    set_by(switch, 1, 0, true);
}

/// The calling thread below normal while `switch` is on (`=1`; off unless
/// set; in an A/B run that names it, as its phase says): for threads whose
/// work nothing in a frame waits for, so that the processors they take go
/// to those it does wait for first.
pub(crate) fn lower_if(switch: &'static str) {
    set_by(switch, -1, 0, false);
}

/// A thread [`keep_on_fast_cores`] or [`keep_helper_on_fast_cores`] put
/// above normal (`VICTORY_BOOST`'s levels) at normal while `switch` is on
/// (`=1`; off unless set; in an A/B run that names it, as its phase says).
/// Call it after those. For threads whose work the frame does not wait for
/// (the delay probes, A/B runs ab_g35..g37): above normal they take
/// processors from the title's threads and the translating ones, which it
/// does wait for.
pub(crate) fn normal_if(switch: &'static str) {
    set_by(switch, 0, 1, false);
}

/// The calling thread at `on` while `switch` is on, at `off` while it is
/// off in an A/B run's phases (outside A/B runs an off switch leaves the
/// priority as it is). Unset, it is on if `usual`; `0` is off, anything
/// else on.
fn set_by(switch: &'static str, priority: i32, off: i32, usual: bool) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit(switch).is_some() {
        use windows_sys::Win32::System::Threading::{GetCurrentThreadId, OpenThread, THREAD_SET_LIMITED_INFORMATION};
        // SAFETY: our own thread; the handle stays open.
        let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
        if !thread.is_null() {
            SWITCHED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, switch, priority, off));
        }
        let on = crate::ab::pick(switch) == Some(true);
        // SAFETY: the calling thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), if on { priority } else { off }) };
        return;
    }
    let on = match std::env::var_os(switch) {
        None => usual,
        Some(v) => v != "0",
    };
    if on {
        // SAFETY: the calling thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
    }
}

/// The process's priority class: above normal in heavy frames
/// (`VICTORY_PROCESS_ABOVE=1`: always; `=0`: never; in an A/B run of
/// diagnostics builds that names the switch: while it is on), so that its
/// threads, the title's among them,
/// come before those of other programs at normal priority. A browser and a
/// chat program open beside the title cost 1.5 fps and more at its boat
/// mission, and from run to run a frame was 2 ms longer or shorter by what
/// they did. Called when the thread that prepares submissions begins, and
/// at a frame's end where the switch may change.
pub(crate) fn process_class() {
    use windows_sys::Win32::System::Threading::{ABOVE_NORMAL_PRIORITY_CLASS, GetCurrentProcess, NORMAL_PRIORITY_CLASS, SetPriorityClass};
    static WAS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    static SET: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    static EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    #[cfg(feature = "diagnostics")]
    let picked = crate::ab::pick("VICTORY_PROCESS_ABOVE");
    #[cfg(not(feature = "diagnostics"))]
    let picked: Option<bool> = None;
    // Unset: above normal in heavy frames. There the title's threads and
    // ours all run at normal ([`title_priorities`], [`boost_by_frames`]),
    // level with every other program's: a plain run of Jason's bedroom at
    // night (wb2) had two stretches, two minutes and half a minute, of frames
    // of 100 to 460 ms at nine in ten with the process working no more than
    // in the others (600 to 660 ms a frame): it was not given its
    // processors. Above normal as a whole it is ahead of the rest again,
    // and its own threads are still level with one another. (With nothing
    // beside it the class changes nothing: A/B run pa1, +0.06 +-0.19 ms.)
    let set = *SET.get_or_init(|| std::env::var("VICTORY_PROCESS_ABOVE").ok().map(|v| v.trim() == "1"));
    let on = picked.or(set).unwrap_or_else(crate::host::heavy_frames);
    if WAS.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) == u8::from(on) {
        return;
    }
    // (Left as it was found if it was never above normal.)
    if !on && !EVER.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    EVER.store(true, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: our own process.
    let ok = unsafe { SetPriorityClass(GetCurrentProcess(), if on { ABOVE_NORMAL_PRIORITY_CLASS } else { NORMAL_PRIORITY_CLASS }) };
    tracing::info!(above_normal = on, ok = ok != 0, "the process's priority class (VICTORY_PROCESS_ABOVE)");
}

/// What becomes of the priorities the title gives its own threads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TitlePriorities {
    /// As the title set them (and `victory_hle` passed them on).
    AsSet,
    /// None above this: a thread the title set higher runs at it.
    Most(i32),
    /// All at normal.
    Flat,
}

/// [`TitlePriorities`] of this run: `VICTORY_TITLE_PRIORITY_MOST=<n>` (no
/// title thread above priority `n`: 1 is above normal, 0 normal),
/// `VICTORY_TITLE_PRIORITY_MOST=flat` (all at normal), or
/// `VICTORY_TITLE_PRIORITY_MOST=set` (as the title set them). Unset: 1 in
/// light frames, 0 in heavy ones.
///
/// The title gives some of its threads priorities above normal, a few the
/// highest there are. On the console they have the title's cores to
/// themselves. Here sixteen processors are all busy at the title's boat
/// mission, and the thread that prepares submissions and those it shares its
/// work with run above normal so that a frame does not wait for a processor
/// (`ask`: without that the frame is 3.1 ms longer, A/B run ab_g38): a title
/// thread above them takes theirs. Of the title's 56 threads there 14 are
/// at "highest" and 6 at "time critical".
///
/// Measured in one run each, the frame's median by 7 s phases: none above
/// 1, 33.5 ms against 34.6 as set (fit -0.69 +-0.17 ms; run ab_g41), and
/// again -0.95 +-0.22 (ab_g42); none above 0 and all at normal, 33.9 both,
/// and the thread that prepares submissions then stands 4.4 ms a frame for
/// the title's values instead of 0.9: the title's threads are behind the
/// eight that translate its lists. (All at 0, 1 and 2 by force, run ab_g39:
/// 32.9, 33.2 and 34.6 ms.) What the title plays was recorded through run
/// ab_g42 (`VICTORY_AUDIO_CAPTURE`): no gap in it in either kind of phase.
///
/// In heavy frames it is the other way round: with Jason standing in his
/// bedroom (5,600 draws a frame) none above 0 made the frame 41.09 ms
/// against 41.83 with none above 1, 43.48 as the title set them (run tp1,
/// 15 phases of 7 s each): there the threads that translate the title's
/// lists are the ones behind, and the title's above them take theirs.
///
/// In an A/B run of diagnostics builds that names `VICTORY_TITLE_PA` or
/// `VICTORY_TITLE_PB`, by the two together: neither as set, A alone none
/// above 1, B alone none above 0, both flat.
fn title_priorities() -> TitlePriorities {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit("VICTORY_TITLE_PA").is_some() || crate::ab::bit("VICTORY_TITLE_PB").is_some() {
        return match (crate::ab::pick("VICTORY_TITLE_PA") == Some(true), crate::ab::pick("VICTORY_TITLE_PB") == Some(true)) {
            (false, false) => TitlePriorities::AsSet,
            (true, false) => TitlePriorities::Most(1),
            (false, true) => TitlePriorities::Most(0),
            (true, true) => TitlePriorities::Flat,
        };
    }
    // (Diagnostics: none above 0 against none above 1, in an A/B run that
    // names `VICTORY_TITLE_PC`.)
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_TITLE_PC") {
        return TitlePriorities::Most(i32::from(!on));
    }
    static ASKED: std::sync::OnceLock<Option<TitlePriorities>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| match std::env::var("VICTORY_TITLE_PRIORITY_MOST").ok().as_deref().map(str::trim) {
        Some("set") => Some(TitlePriorities::AsSet),
        Some("flat") => Some(TitlePriorities::Flat),
        Some(n) => Some(n.parse().map_or(TitlePriorities::Most(1), |n: i32| TitlePriorities::Most(n.clamp(-2, 15)))),
        None => None,
    });
    // Unset: by the frames of late (`crate::host::heavy_frames`).
    asked.unwrap_or_else(|| TitlePriorities::Most(i32::from(!crate::host::heavy_frames())))
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryInformationThread(
        thread: *mut std::ffi::c_void,
        class: i32,
        out: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
}

/// Whether `address` lies in an image of the title's (the prepared copies
/// are files named `victory-image-...`).
fn in_title_image(address: usize) -> bool {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    // (The modules asked about before: a title has a handful.)
    static KNOWN: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut module = std::ptr::null_mut();
    // SAFETY: a question about an address; the module is not held.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 || module.is_null() {
        return false;
    }
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, title)) = known.iter().find(|k| k.0 == module as usize) {
        return title;
    }
    let mut path = [0u16; 512];
    // SAFETY: room for the path, its length given.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
    let title = path.rsplit(['\\', '/']).next().is_some_and(|file| file.starts_with("victory-image-"));
    known.push((module as usize, title));
    title
}

/// A thread of the title's: its number, a handle kept open, the priority
/// the title gave it and the one it has from [`settle_title`].
struct TitleThread {
    id: u32,
    handle: usize,
    set: i32,
    given: i32,
    /// The processors the title keeps it on, and those given here last
    /// ([`title_processors`]).
    mask: usize,
    mask_given: usize,
}

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetThreadGroupAffinity(thread: *mut std::ffi::c_void, affinity: *mut GroupAffinity) -> i32;
    fn SetThreadGroupAffinity(thread: *mut std::ffi::c_void, affinity: *const GroupAffinity, before: *mut GroupAffinity) -> i32;
}

/// The processors `thread` may run on (group 0's), 0 if it cannot be asked.
fn processors_of(thread: usize) -> usize {
    let mut affinity = GroupAffinity::default();
    // SAFETY: a handle kept open and room for the answer.
    if unsafe { GetThreadGroupAffinity(thread as _, &mut affinity) } != 0 { affinity.mask } else { 0 }
}

/// How [`title_processors`] places the title's threads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Placing {
    /// On the processors the title keeps them on.
    AsSet,
    /// On any.
    Free,
    /// On all the processors of the last-level caches theirs lie in.
    Caches,
}

/// Gives each of `title` the processors it may run on, as `placing` says. A thread whose processors are not the ones
/// given here last has the title's own word since. How many are not where the
/// title put them.
fn title_processors(title: &mut [TitleThread], placing: Placing) -> usize {
    static CACHES: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    let caches = CACHES.get_or_init(l3_masks);
    static ALL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let all = *ALL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get()).min(usize::BITS as usize);
        if n >= usize::BITS as usize { usize::MAX } else { (1usize << n) - 1 }
    });
    let mut moved = 0;
    for thread in title.iter_mut() {
        let has = processors_of(thread.handle);
        if has == 0 {
            continue;
        }
        if has != thread.mask_given {
            thread.mask = has;
        }
        let want = match placing {
            Placing::AsSet => thread.mask,
            Placing::Free => all,
            Placing::Caches => caches.iter().filter(|c| *c & thread.mask != 0).fold(thread.mask, |m, c| m | c) & all,
        };
        if want != has {
            let affinity = GroupAffinity { mask: want, group: 0, reserved: [0; 3] };
            // SAFETY: a handle kept open; a mask of this PC's processors.
            unsafe { SetThreadGroupAffinity(thread.handle as _, &affinity, std::ptr::null_mut()) };
        }
        thread.mask_given = want;
        moved += usize::from(want != thread.mask);
    }
    moved
}

#[link(name = "ntdll")]
unsafe extern "system" {
    /// The process's next thread after `thread` (null: its first), opened
    /// with `access`.
    fn NtGetNextThread(
        process: *mut std::ffi::c_void,
        thread: *mut std::ffi::c_void,
        access: u32,
        attributes: u32,
        flags: u32,
        next: *mut *mut std::ffi::c_void,
    ) -> i32;
}

/// The title's threads at the priorities [`title_priorities`] says, those
/// that begin later too, and those the title gives another priority. Called
/// at each frame's end: it starts the thread that does it, once, and is a
/// load after that.
///
/// A thread of its own, and only this process's threads walked
/// (`NtGetNextThread`): the look was at the title's present at first, every
/// two seconds, through a snapshot of every thread of the PC, and that
/// present took 55 ms longer each time (run n13, frame by frame: one of
/// 87 to 90 ms and then one of 0, every 57 frames).
pub(crate) fn settle_title() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if title_priorities() == TitlePriorities::AsSet && !changed_ever() && !boost_by_frames() {
        return;
    }
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-title-priorities".into()).spawn(|| {
            let mut title: Vec<TitleThread> = Vec::new();
            let mut others: Vec<u32> = Vec::new();
            let mut was = None;
            let mut said = false;
            let mut round = 0u32;
            let mut boosted = None;
            let mut wake_boost = None;
            let mut freed: Option<Placing> = None;
            loop {
                // Where the title's threads may run. The title keeps them on
                // processors of its choosing, as on the console (its calls
                // of `SetThreadGroupAffinity` reach the system as they are):
                // on this PC's sixteen, eight threads on processors 0 to 7,
                // eleven, its main thread among them, on the five from 8 to
                // 12, one on 13 alone, and none ever on 14 and 15 (run af1).
                // In heavy frames each is given all the processors of the
                // last-level caches its own lie in (here 8 to 15 for the
                // second lot): Jason standing in his bedroom, 7,630 to 8,110
                // draws a frame, so against as the title set them (A/B run
                // wd1, 50 pairs of 7 s phases): the frame's median -0.76
                // +-0.22 ms, its mean -1.08 +-0.64. On any processor at all
                // was worse than the title's own choice: +0.53 +-0.14 ms, the
                // process 14.7 ms a frame more work (A/B run up1): its
                // threads then leave the cache their data is in.
                // `VICTORY_TITLE_PINS=set`: as the title set them, always.
                // (Diagnostics, in an A/B run's phases: `VICTORY_TITLE_UNPIN`
                // on any processor, `VICTORY_TITLE_WIDEN` the caches'.)
                static AS_SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                #[allow(unused_mut)]
                let mut placing = if !*AS_SET.get_or_init(|| std::env::var("VICTORY_TITLE_PINS").is_ok_and(|v| v.trim() == "set")) && crate::host::heavy_frames() {
                    Placing::Caches
                } else {
                    Placing::AsSet
                };
                #[cfg(feature = "diagnostics")]
                match (crate::ab::pick("VICTORY_TITLE_UNPIN"), crate::ab::pick("VICTORY_TITLE_WIDEN")) {
                    (None, None) => {}
                    (Some(true), _) => placing = Placing::Free,
                    (_, Some(true)) => placing = Placing::Caches,
                    _ => placing = Placing::AsSet,
                }
                if freed != Some(placing) || round % 8 == 1 {
                    let moved = title_processors(&mut title, placing);
                    if freed != Some(placing) && !title.is_empty() {
                        tracing::info!(?placing, moved, threads = title.len(), "the title's threads' processors (VICTORY_TITLE_PINS)");
                    }
                    freed = Some(placing);
                }
                settle_boost_by_frames(&mut boosted, round % 8 == 1);
                // (By the frames of late too, in every build.)
                process_class();
                // The system's own lift of a thread's priority when its wait
                // ends is off for the whole process in heavy frames
                // (`VICTORY_WAKE_BOOST=1`: left on; in an A/B run of
                // diagnostics builds that names `VICTORY_NO_WAKE_BOOST`, as
                // its phase says). With every processor busy and everything
                // at one priority, a thread lifted as it wakes takes the
                // processor of one at work. Jason standing in his bedroom,
                // off against on (A/B run wb1, 50 pairs of 7 s phases): the
                // frame's median -0.33 +-0.16 ms, its mean -0.16 +-0.15, the
                // process 4.6 +-2.3 ms a frame less work.
                static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                #[allow(unused_mut)]
                let mut off = !*KEPT.get_or_init(|| std::env::var_os("VICTORY_WAKE_BOOST").is_some_and(|v| v == "1")) && crate::host::heavy_frames();
                #[cfg(feature = "diagnostics")]
                if let Some(asked) = crate::ab::pick("VICTORY_NO_WAKE_BOOST") {
                    off = asked;
                }
                if wake_boost != Some(off) {
                    wake_boost = Some(off);
                    // SAFETY: this process's own setting.
                    unsafe {
                        windows_sys::Win32::System::Threading::SetProcessPriorityBoost(
                            windows_sys::Win32::System::Threading::GetCurrentProcess(),
                            i32::from(off),
                        );
                    }
                }
                let asked = title_priorities();
                let changed = was != Some(asked);
                was = Some(asked);
                // (What is asked, four times a second; the threads there
                // are, every two seconds.)
                let new = if round.is_multiple_of(8) { title_threads(&mut title, &mut others) } else { 0 };
                round = round.wrapping_add(1);
                if changed || new != 0 || round % 8 == 1 {
                    let lowered = title_given(&mut title, asked);
                    // Said when what is asked changes, and for the first
                    // time once the title's threads are there (some forty
                    // begin while it loads).
                    if (changed && !title.is_empty()) || (title.len() >= 40 && !std::mem::replace(&mut said, true)) {
                        let mut by: std::collections::BTreeMap<i32, usize> = std::collections::BTreeMap::new();
                        for thread in &title {
                            *by.entry(thread.set).or_default() += 1;
                        }
                        tracing::info!(
                            asked = ?asked,
                            threads = title.len(),
                            new,
                            changed = lowered,
                            as_the_title_set_them = ?by,
                            "the title's threads' priorities (VICTORY_TITLE_PRIORITY_MOST)"
                        );
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
        });
    });
}

/// Looks for threads of this process not seen before; those that began in
/// an image of the title's go to `title`, with their priority as it is, the
/// rest to `others`. How many came to `title`.
fn title_threads(title: &mut Vec<TitleThread>, others: &mut Vec<u32>) -> usize {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetThreadId, GetThreadPriority, THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION,
    };
    /// `ThreadQuerySetWin32StartAddress`.
    const START: i32 = 9;
    let mut new = 0;
    let mut thread = std::ptr::null_mut();
    // SAFETY: our own process's threads, one handle at a time; the handles
    // of the title's threads stay open, the others are closed.
    unsafe {
        loop {
            let mut next = std::ptr::null_mut();
            let status = NtGetNextThread(GetCurrentProcess(), thread, THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION, 0, 0, &mut next);
            // (The one before is done with, unless it was kept.)
            if !thread.is_null() && !title.iter().any(|t| t.handle == thread as usize) {
                CloseHandle(thread);
            }
            if status < 0 || next.is_null() {
                break;
            }
            thread = next;
            let id = GetThreadId(thread);
            if others.contains(&id) || title.iter().any(|t| t.id == id) {
                continue;
            }
            let mut start = 0usize;
            if NtQueryInformationThread(thread, START, (&raw mut start).cast(), 8, std::ptr::null_mut()) >= 0 && in_title_image(start) {
                let set = GetThreadPriority(thread);
                let mask = processors_of(thread as usize);
                title.push(TitleThread { id, handle: thread as usize, set, given: set, mask, mask_given: mask });
                new += 1;
            } else {
                others.push(id);
            }
        }
    }
    new
}

/// Gives each of `title` the priority `asked` says; a thread whose priority
/// is not the one given here last has the title's own word since. How many
/// are not as the title set them.
fn title_given(title: &mut [TitleThread], asked: TitlePriorities) -> usize {
    use windows_sys::Win32::System::Threading::{GetThreadPriority, SetThreadPriority};
    /// What `GetThreadPriority` says of a thread it cannot ask.
    const UNKNOWN: i32 = 0x7fff_ffff;
    let mut lowered = 0;
    for thread in title.iter_mut() {
        // SAFETY: a handle kept open (a thread that ended answers with the
        // unknown priority and is left alone).
        let has = unsafe { GetThreadPriority(thread.handle as _) };
        if has == UNKNOWN {
            continue;
        }
        if has != thread.given {
            thread.set = has;
        }
        let want = match asked {
            TitlePriorities::AsSet => thread.set,
            TitlePriorities::Most(most) => thread.set.min(most),
            TitlePriorities::Flat => 0,
        };
        if want != has {
            // SAFETY: as above.
            unsafe { SetThreadPriority(thread.handle as _, want) };
        }
        thread.given = want;
        lowered += usize::from(want != thread.set);
    }
    lowered
}

/// Whether an A/B run may change what [`title_priorities`] says (then the
/// title's threads are looked for although nothing is asked yet).
fn changed_ever() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit("VICTORY_TITLE_PA").is_some() || crate::ab::bit("VICTORY_TITLE_PB").is_some() || crate::ab::bit("VICTORY_TITLE_PC").is_some() {
        return true;
    }
    false
}

/// Diagnostics: the threads of [`boost_by`] whose switch changes while the
/// title runs.
#[cfg(feature = "diagnostics")]
static SWITCHED: std::sync::Mutex<Vec<(usize, &'static str, i32, i32)>> = std::sync::Mutex::new(Vec::new());

/// Diagnostics: threads that use processors for nothing while `VICTORY_BURN`
/// is on in an A/B run (`VICTORY_AB=<s>,VICTORY_BURN`), to measure what the
/// frame costs per millisecond of processor time taken from everything
/// else: `VICTORY_BURN_THREADS` of them (4), each awake `VICTORY_BURN_ON_MS`
/// (20) and asleep `VICTORY_BURN_OFF_MS` (16) in turn, at the priority the
/// threads that translate lists have. What they really used is said every
/// few seconds, in milliseconds of processor a second.
///
/// The threads that translate the title's lists use some 130 ms of
/// processor a frame at the boat mission and get one about half the time
/// they want (profile n8). What a cut of theirs would give the frame is
/// what an equal load added takes from it, turned round.
#[cfg(feature = "diagnostics")]
pub(crate) fn burn() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::{Duration, Instant};
    static STARTED: std::sync::Once = std::sync::Once::new();
    static USED_NS: AtomicU64 = AtomicU64::new(0);
    if crate::ab::bit("VICTORY_BURN").is_none() {
        return;
    }
    STARTED.call_once(|| {
        let number = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        let threads = number("VICTORY_BURN_THREADS", 4).min(16);
        let on = Duration::from_millis(number("VICTORY_BURN_ON_MS", 20).clamp(1, 1000));
        let off = Duration::from_millis(number("VICTORY_BURN_OFF_MS", 16).min(1000));
        for i in 0..threads {
            let _ = std::thread::Builder::new().name(format!("victory-burn-{i}")).spawn(move || {
                let mut said = Instant::now();
                loop {
                    if crate::ab::pick("VICTORY_BURN") != Some(true) {
                        std::thread::sleep(Duration::from_millis(20));
                        said = Instant::now();
                        if i == 0 {
                            USED_NS.store(0, Relaxed);
                        }
                        continue;
                    }
                    let began = Instant::now();
                    while began.elapsed() < on {
                        for _ in 0..256 {
                            std::hint::spin_loop();
                        }
                    }
                    USED_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                    std::thread::sleep(off);
                    if i == 0 && said.elapsed() >= Duration::from_secs(3) {
                        let used = USED_NS.swap(0, Relaxed) as f64 / 1e6;
                        tracing::info!(
                            ms_a_second = used / said.elapsed().as_secs_f64(),
                            threads,
                            "processor time the burning threads were awake for (VICTORY_BURN; an upper bound of what they used)"
                        );
                        said = Instant::now();
                    }
                }
            });
        }
    });
}

/// Diagnostics: memory taken from the PC for nothing while
/// `VICTORY_PROBE_RAM` is on in an A/B run (`VICTORY_PROBE_RAM_MB`, 2048):
/// committed, written once and then touched page by page every half second
/// so that it stays in memory, given back when the switch goes off. To
/// measure what the frame costs per gigabyte the PC is short of.
#[cfg(feature = "diagnostics")]
pub(crate) fn ram_probe() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    static STARTED: std::sync::Once = std::sync::Once::new();
    if crate::ab::bit("VICTORY_PROBE_RAM").is_none() {
        return;
    }
    STARTED.call_once(|| {
        let mb = std::env::var("VICTORY_PROBE_RAM_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2048).min(16 << 10);
        let _ = std::thread::Builder::new().name("victory-ram-probe".into()).spawn(move || {
            let len = mb << 20;
            let mut held: usize = 0;
            loop {
                let on = crate::ab::pick("VICTORY_PROBE_RAM") == Some(true);
                if on && held == 0 {
                    // SAFETY: a new allocation of our own.
                    held = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
                    tracing::info!(mb, got = held != 0, "memory taken for nothing (VICTORY_PROBE_RAM)");
                } else if !on && held != 0 {
                    // SAFETY: the allocation made above, nothing else has it.
                    unsafe { VirtualFree(held as *mut _, 0, MEM_RELEASE) };
                    held = 0;
                    tracing::info!(mb, "memory given back (VICTORY_PROBE_RAM)");
                }
                if held != 0 {
                    let began = std::time::Instant::now();
                    for at in (0..len).step_by(4096) {
                        // SAFETY: inside the allocation; ours alone.
                        unsafe { ((held + at) as *mut u8).write_volatile(1) };
                    }
                    let took = began.elapsed();
                    if took.as_millis() > 200 {
                        tracing::info!(ms = took.as_millis() as u64, "touching the memory taken for nothing took long (VICTORY_PROBE_RAM)");
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        });
    });
}

/// Diagnostics: the priorities of [`SWITCHED`] as their switches are now;
/// called at each frame's end (a comparison and no more while none changed).
#[cfg(feature = "diagnostics")]
pub(crate) fn settle_switched() {
    use windows_sys::Win32::System::Threading::SetThreadPriority;
    static WAS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let threads = SWITCHED.lock().unwrap_or_else(|e| e.into_inner());
    if threads.is_empty() {
        return;
    }
    let mut now = 0u64;
    for (n, &(_, switch, _, _)) in threads.iter().enumerate().take(64) {
        now |= u64::from(crate::ab::pick(switch) == Some(true)) << n;
    }
    if WAS.swap(now, std::sync::atomic::Ordering::Relaxed) == now {
        return;
    }
    for &(thread, switch, priority, off) in threads.iter() {
        let on = crate::ab::pick(switch) == Some(true);
        // SAFETY: a handle kept open.
        unsafe { SetThreadPriority(thread as _, if on { priority } else { off }) };
    }
}

/// Our threads that asked ([`ask`]), each with its level and the level up
/// to which threads are above normal by `VICTORY_BOOST`.
static BOOSTED: std::sync::Mutex<Vec<(usize, u32, u32)>> = std::sync::Mutex::new(Vec::new());

/// How far above normal a thread of ours runs that does (`VICTORY_BOOST_LEVEL`:
/// 1 above normal, the default; 2 highest; 15 time critical). The title sets
/// its own threads' priorities, above normal among them: a thread of ours
/// woken for a share of a submission's work began it 0.5 to 1 ms late at the
/// boat (timeline tl1), some 47 times a frame.
fn boost_level() -> i32 {
    static LEVEL: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_BOOST_LEVEL").ok().as_deref() {
        Some("2") => 2,
        Some("15") => 15,
        _ => 1,
    })
}

/// Whether our threads are above normal in light frames only (`VICTORY_BOOST`
/// unset; set, it says which are, whatever the frames).
///
/// Above normal they are ahead of the title's threads, which are held to
/// "above normal" at most in light frames ([`title_priorities`]): at the
/// title's boat mission the frame was 3.1 ms longer without that (A/B run
/// ab_g38). In heavy frames the title's threads run at normal, and so do
/// the eight that translate its lists, which are the ones behind there:
/// with ours above them the frame was longer. Jason standing in his bedroom
/// (5,400 to 5,600 draws a frame), none of ours above normal against as
/// before: the frame's median -0.86 +-0.19 ms, its mean -0.47 +-0.20, the
/// process 16.3 +-2.1 ms a frame less work (A/B run bn1, 46 pairs of 7 s
/// phases). The translating threads above the title's instead: +0.56 +-0.19
/// (run bl1).
fn boost_by_frames() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BOOST").is_none())
}

/// Our threads' priorities as the frames of late ask ([`boost_by_frames`]):
/// in heavy frames at normal but for the few a frame waits for one by one,
/// as `VICTORY_BOOST`'s levels say in light ones.
/// `was`: what was given last; `again`: given again although nothing changed
/// (threads that began since). Called by the thread that keeps the title's
/// threads' priorities, four times a second.
fn settle_boost_by_frames(was: &mut Option<(bool, bool)>, again: bool) {
    use windows_sys::Win32::System::Threading::SetThreadPriority;
    if !boost_by_frames() {
        return;
    }
    // (An A/B run that changes them itself: its word.)
    #[cfg(feature = "diagnostics")]
    if boost_changes() {
        return;
    }
    let heavy = crate::host::heavy_frames();
    // In heavy frames the threads a frame waits for one by one (the one
    // that prepares submissions, the sending, relaying and settling ones,
    // the heaps' two) stay above normal: it is the many that share their
    // work whose place above the translating threads cost the frame. Those
    // six above normal against all level (A/B run bo1, 7,650 to 8,180 draws
    // a frame, 50 pairs): the frame's median -0.59 +-0.21 ms. (Diagnostics:
    // level too in an A/B run's phases that name `VICTORY_BOOST_ONES` and
    // have it off.)
    #[cfg(feature = "diagnostics")]
    let ones = crate::ab::pick("VICTORY_BOOST_ONES") != Some(false);
    #[cfg(not(feature = "diagnostics"))]
    let ones = true;
    let changed = *was != Some((heavy, ones));
    if !changed && !again {
        return;
    }
    *was = Some((heavy, ones));
    let threads = BOOSTED.lock().unwrap_or_else(|e| e.into_inner());
    for &(thread, from, upto) in threads.iter() {
        let priority = if from <= upto && (!heavy || (ones && from == 1)) { boost_level() } else { 0 };
        // SAFETY: a handle kept open.
        unsafe { SetThreadPriority(thread as _, priority) };
    }
    if changed {
        tracing::info!(heavy, threads = threads.len(), "our threads' priorities by the frames of late (VICTORY_BOOST unset): above normal in light frames only");
    }
}

/// Diagnostics: whether our threads' priorities change while the title
/// runs: `VICTORY_AB` names `VICTORY_BOOST_LISTS` (the threads that
/// translate the title's lists above normal too, as `VICTORY_BOOST=2` has
/// them from the start) or `VICTORY_BOOST_NONE` (none of ours above normal).
#[cfg(feature = "diagnostics")]
fn boost_changes() -> bool {
    crate::ab::bit("VICTORY_BOOST_LISTS").is_some()
        || crate::ab::bit("VICTORY_BOOST_NONE").is_some()
        || crate::ab::bit("VICTORY_BOOST_TWO").is_some()
}

/// Diagnostics: the priorities of our threads as the two switches of
/// [`boost_changes`] are now. Called when one of them changed.
#[cfg(feature = "diagnostics")]
pub(crate) fn settle_boost() {
    use windows_sys::Win32::System::Threading::SetThreadPriority;
    if !boost_changes() {
        return;
    }
    let none = crate::ab::pick("VICTORY_BOOST_NONE") == Some(true);
    let lists = crate::ab::pick("VICTORY_BOOST_LISTS") == Some(true);
    // (`VICTORY_BOOST_TWO`: the threads a frame waits for one by one at
    // "highest", above the title's, which are at "above normal" at most:
    // `title_priorities`.)
    let two = crate::ab::pick("VICTORY_BOOST_TWO") == Some(true);
    let threads = BOOSTED.lock().unwrap_or_else(|e| e.into_inner());
    for &(thread, from, upto) in threads.iter() {
        let upto = if none {
            0
        } else if lists {
            upto.max(3)
        } else {
            upto
        };
        let priority = match from <= upto {
            true if two && from == 1 => 2,
            above => i32::from(above),
        };
        // SAFETY: a handle kept open.
        unsafe { SetThreadPriority(thread as _, priority) };
    }
    tracing::info!(none, lists, threads = threads.len(), "our threads' priorities (VICTORY_BOOST_NONE, VICTORY_BOOST_LISTS)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_by_class(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]), [256, 257]);
        assert!(fast_by_class(&[(256, 0, 0), (257, 0, 1)]).is_empty());
        assert!(one_core(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]).is_none());
        let eight: Vec<(u32, u8, u8)> = (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        let (own, others) = one_core(&eight).unwrap();
        assert_eq!((own, others.len()), (vec![14, 15], 22));
        assert!(fast_by_class(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    const MB: u32 = 1 << 20;

    /// `n` sets of one class, two to a core, from id 256.
    fn alike(n: u32) -> Vec<(u32, u8, u8)> {
        (0..n).map(|i| (256 + i, 0, (i / 2) as u8)).collect()
    }

    #[test]
    fn the_largest_cache_is_fast_only_where_the_caches_differ() {
        // Two complexes, one with the stacked cache (9950X3D: 16 sets each).
        let sets = alike(32);
        let l3: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 16 { 96 * MB } else { 32 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &l3), (256..272).collect::<Vec<_>>());
        // The stacked cache on the second complex: that one.
        let flipped: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 16 { 32 * MB } else { 96 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &flipped), (272..288).collect::<Vec<_>>());
        // Two complexes alike (9950X): nothing.
        let even: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, 32 * MB)).collect();
        assert!(fast_by_cache(&sets, &even).is_empty());
        // One complex (7800X3D, 9800X3D): nothing.
        let one: Vec<(u32, u32)> = (0..16).map(|i| (256 + i, 96 * MB)).collect();
        assert!(fast_by_cache(&alike(16), &one).is_empty());
        // Caches not known: nothing.
        assert!(fast_by_cache(&sets, &[]).is_empty());
        assert!(fast_by_cache(&sets, &l3[..16]).is_empty());
        // A larger cache of under eight sets: nothing.
        let few: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 4 { 64 * MB } else { 32 * MB })).collect();
        assert!(fast_by_cache(&sets, &few).is_empty());
    }

    #[test]
    fn two_kinds_of_cores_still_go_by_their_class() {
        // Eight fast cores (two sets each) and eight slow ones, the caches
        // told to differ too: the class decides, whatever the caches say.
        let sets: Vec<(u32, u8, u8)> =
            (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        assert_eq!(fast_sets(&sets, true), (0..16).collect::<Vec<_>>());
        assert_eq!(fast_sets(&sets, false), (0..16).collect::<Vec<_>>());
    }
}
