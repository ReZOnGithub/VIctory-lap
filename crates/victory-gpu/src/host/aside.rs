//! Work for a list that a thread of ours does while the title records on:
//! the pass over the heap's buffer views (`crate::draw`), which took 12 to 17
//! ms of one recording thread at the frame's first list that needs it, with
//! the submission of that list, and of those behind it, waiting.
//! `VICTORY_HEAP_PASS_ASIDE=0`: done where it is needed, as before.
//!
//! What it finds are refreshes of host copies, which are steps of the list
//! for its submission, and what it makes are descriptors, which the card
//! reads when the list runs: both are there when the list is closed
//! (`HostList::close` waits), and the refreshes stand at the place in the
//! list's steps where the pass was begun.

use super::*;

/// A host copy, and the title memory of it (from, to).
pub(crate) type Refresh = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

/// What is being found, until it is.
pub(crate) struct Coming(Mutex<Option<Vec<Refresh>>>, std::sync::Condvar);

/// Since the last frame line: microseconds lists waited at their close.
pub(crate) static WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The host list that waits at its close now, by address (0: none; the last
/// to begin, of two).
static WAITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether the host list at `list` waits at its close now (diagnostics).
pub(crate) fn waits(list: usize) -> bool {
    WAITS.load(Ordering::Relaxed) == list
}

/// The host list at `list` waits at its close from now until what this
/// returns is dropped.
pub(crate) fn waiting(list: usize) -> Waiting {
    WAITS.store(list, Ordering::Relaxed);
    Waiting(list)
}

/// See [`waiting`].
pub(crate) struct Waiting(usize);

impl Drop for Waiting {
    fn drop(&mut self) {
        let _ = WAITS.compare_exchange(self.0, 0, Ordering::Relaxed, Ordering::Relaxed);
    }
}

impl Coming {
    /// What was found.
    pub(crate) fn wait(&self) -> Vec<Refresh> {
        let began = std::time::Instant::now();
        let _waiting = crate::timeline::span("a list's close waits for the heap's views");
        let helps = close_helps();
        let mut found = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // (Diagnostics, timing only, the picture is wrong: in the A/B phases
        // that name the switch the close does not wait, and goes without
        // what the pass has not found yet.)
        #[cfg(feature = "diagnostics")]
        if found.is_none() && crate::ab::pick("VICTORY_PROBE_NO_CLOSE_WAIT") == Some(true) {
            return Vec::new();
        }
        loop {
            if let Some(found) = found.take() {
                WAITED.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                return found;
            }
            if helps {
                // The pass's slots looked at here too, while there are any
                // to begin; then a while asleep, as they may come yet (the
                // pass begins with what it does alone, and ends so).
                drop(found);
                let ran = crate::land::lend_to_views();
                if ran > 0 {
                    HELPED[0].fetch_add(ran, Ordering::Relaxed);
                }
                found = self.0.lock().unwrap_or_else(|e| e.into_inner());
                if found.is_some() || ran > 0 {
                    continue;
                }
                found = self.1.wait_timeout(found, HELP_EVERY).unwrap_or_else(|e| e.into_inner()).0;
                continue;
            }
            found = self.1.wait(found).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn found(&self, what: Vec<Refresh>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(what);
        self.1.notify_all();
    }
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_PASS_ASIDE").is_none_or(|v| v != "0"))
}

/// Whether a list's close that waits for the pass looks at the pass's slots
/// itself meanwhile, as one of the threads the pass spreads them over
/// (`crate::land::lend_to_views`; `VICTORY_CLOSE_HELPS=1`; off: it only
/// waits, as before; A/B-able).
///
/// The lists' closes waited 7.5 ms a frame for the pass at the boat (run
/// n17), in the longer frames on the frame's chain, while the pass's own
/// threads, four, stood in line for a processor behind the title's (the pass
/// took 18 to 20 ms for some 10 ms of work, timeline n6). The thread that
/// waits has a processor: what it looks at is what a thread of the pass's
/// would have, the same pieces, each once.
///
/// Measured: frame +0.85 +-0.53 ms (A/B run ab_g60). Off.
pub(crate) fn close_helps() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CLOSE_HELPS") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLOSE_HELPS").is_some_and(|v| v == "1"))
}

/// With [`close_helps`]: how long a close that found nothing to look at
/// sleeps before it looks again (unless the pass ends first).
const HELP_EVERY: std::time::Duration = std::time::Duration::from_micros(500);

/// Since the last frame line: pieces of the pass looked at by closes
/// ([`close_helps`]).
static HELPED: [std::sync::atomic::AtomicU64; 1] = [const { std::sync::atomic::AtomicU64::new(0) }; 1];

/// For the heap pass's frame line.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn helped_text(frames: f64) -> String {
    format!(
        "closes looking at the pass's slots themselves (VICTORY_CLOSE_HELPS {}): {:.1} pieces of 256 slots",
        if close_helps() { "on" } else { "off" },
        HELPED[0].swap(0, Ordering::Relaxed) as f64 / frames
    )
}

type Job = Box<dyn FnOnce() + Send>;

/// `work` begins on the thread for it, one after another; here and now if
/// there is no such thread.
pub(crate) fn begin(work: impl FnOnce() -> Vec<Refresh> + Send + 'static) -> std::sync::Arc<Coming> {
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let coming = std::sync::Arc::new(Coming(Mutex::new(None), std::sync::Condvar::new()));
    let told = coming.clone();
    let job: Job = Box::new(move || {
        // (However it ends, the list that waits goes on.)
        let _aside = crate::timeline::span("beside: the heap's views");
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default();
        told.found(found);
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-aside".into())
            .spawn(move || {
                // (Above normal by `VICTORY_BOOST`'s levels. At normal it
                // costs the frame 0.54 +-0.32 ms at the median at the boat,
                // A/B run ab_g63: a list's close waits for this pass.)
                crate::cores::keep_on_fast_cores("victory-aside");
                jobs.into_iter().for_each(|job| job())
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    coming
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_found_is_waited_for_and_a_panic_lets_the_list_go_on() {
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let coming = begin(move || {
            let _ = wait.recv();
            Vec::new()
        });
        assert!(coming.0.lock().unwrap().is_none());
        go.send(()).unwrap();
        assert!(coming.wait().is_empty());
        assert!(begin(|| panic!("a panic of the work")).wait().is_empty());
        assert!(begin(Vec::new).wait().is_empty());
    }
}
