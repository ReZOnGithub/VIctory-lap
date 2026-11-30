//! Diagnostics counters that the translating threads add to once per draw or
//! per descriptor slot (`VICTORY_LOCAL_COUNTS`).
//!
//! Each such counter is one `AtomicU64` that eight threads add to thousands
//! of times a frame, so its cache line goes from core to core on every add:
//! at Jason's house (profile pjason, 2026-11-30) the three adds of one table
//! counter alone were 3.4 ms a frame of the translating threads, and the
//! shared adds of `table_entry` a good part of its 9 ms. With the switch on,
//! a thread sums its adds in a few slots of its own and gives them to the
//! counters every 1,024 adds, so the 5-second lines say the same, at most
//! 1,024 per thread late.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Counters one thread holds sums for at once.
const SLOTS: usize = 24;
/// Adds after which a thread gives its sums.
const EVERY: u32 = 1024;

struct Local {
    sums: [(usize, u64); SLOTS],
    used: usize,
    adds: u32,
}

impl Local {
    fn give(&mut self) {
        for &(at, n) in &self.sums[..self.used] {
            // SAFETY: only `&'static AtomicU64`s are put here (`add`).
            unsafe { &*(at as *const AtomicU64) }.fetch_add(n, Relaxed);
        }
        self.used = 0;
        self.adds = 0;
    }
}

impl Drop for Local {
    fn drop(&mut self) {
        self.give();
    }
}

thread_local! {
    static LOCAL: RefCell<Local> = const { RefCell::new(Local { sums: [(0, 0); SLOTS], used: 0, adds: 0 }) };
}

/// Whether the adds are summed per thread first (`VICTORY_LOCAL_COUNTS=0`:
/// each goes to the counter at once, as before; A/B-able).
fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_LOCAL_COUNTS")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOCAL_COUNTS").is_none_or(|v| v != "0"))
}

/// Adds `n` to `counter`, through this thread's sums ([`on`]).
pub(crate) fn add(counter: &'static AtomicU64, n: u64) {
    if !on() {
        counter.fetch_add(n, Relaxed);
        return;
    }
    let at = std::ptr::from_ref(counter) as usize;
    let given = LOCAL.try_with(|local| {
        let Ok(mut l) = local.try_borrow_mut() else {
            counter.fetch_add(n, Relaxed);
            return;
        };
        let used = l.used;
        match l.sums[..used].iter_mut().find(|s| s.0 == at) {
            Some(s) => s.1 += n,
            None => {
                if used == SLOTS {
                    l.give();
                }
                let i = l.used;
                l.sums[i] = (at, n);
                l.used += 1;
            }
        }
        l.adds += 1;
        if l.adds >= EVERY {
            l.give();
        }
    });
    if given.is_err() {
        // (The thread is ending.)
        counter.fetch_add(n, Relaxed);
    }
}
