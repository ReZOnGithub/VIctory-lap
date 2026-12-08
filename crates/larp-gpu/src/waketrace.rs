//! Who wakes whom (`LARP_WAKE_TRACE=<file>`): the title's waits and signals, one by one, for a few
//! seconds, so that a frame can be followed backwards from its present through the threads that
//! woke each other: its critical path. A profile's sums by thread do not say it: the title's frame
//! is a chain that hops from thread to thread, and most threads wait most of the time.
//!
//! The title's `WaitForSingleObject(Ex)`, `ReleaseSemaphore` and `SetEvent` are the layer's while
//! this is on (`larp_hle::modules::waketrace`), each passed to the host with a record before and
//! after: time, thread, kind, handle, and the place in the title that called. The records of
//! `LARP_WAKE_TRACE_FOR` seconds (3) from `LARP_WAKE_TRACE_AFTER` seconds (120) after the first are
//! written to the file, 32 bytes each (four `u64`: nanoseconds, thread << 8 | kind, handle, place).
//! The layer's own waits (its locks, the card) are not in it: a thread standing at one reads as
//! running.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

/// A wait begins.
pub const WAIT: u8 = 1;
/// A wait has returned.
pub const WOKE: u8 = 2;
/// `ReleaseSemaphore`, before the host's call.
pub const RELEASE: u8 = 3;
/// `SetEvent`, before the host's call.
pub const SET: u8 = 4;
/// The title's present begins.
pub const PRESENT: u8 = 5;

struct Trace {
    out: std::path::PathBuf,
    start: Instant,
    /// The window, in nanoseconds from `start`.
    from: u64,
    to: u64,
    records: Box<[[std::sync::atomic::AtomicU64; 4]]>,
    next: AtomicUsize,
    written: AtomicBool,
}

static TRACE: OnceLock<Option<Trace>> = OnceLock::new();

fn trace() -> Option<&'static Trace> {
    TRACE
        .get_or_init(|| {
            let out = std::env::var_os("LARP_WAKE_TRACE").filter(|v| !v.is_empty())?;
            let seconds = |name: &str, or: f64| std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(or);
            let from = (seconds("LARP_WAKE_TRACE_AFTER", 120.0) * 1e9) as u64;
            let to = from + (seconds("LARP_WAKE_TRACE_FOR", 3.0) * 1e9) as u64;
            const MOST: usize = 6_000_000;
            let records = (0..MOST).map(|_| [const { std::sync::atomic::AtomicU64::new(0) }; 4]).collect();
            tracing::info!(file = %std::path::Path::new(&out).display(), "wake trace: the title's waits and signals are the layer's and recorded (LARP_WAKE_TRACE)");
            Some(Trace { out: out.into(), start: Instant::now(), from, to, records, next: AtomicUsize::new(0), written: AtomicBool::new(false) })
        })
        .as_ref()
}

/// Whether the trace is asked for.
pub fn on() -> bool {
    trace().is_some()
}

/// One record: `kind` on `handle`, called from `place` (an offset in the title's image).
#[inline]
pub fn event(kind: u8, handle: usize, place: usize) {
    let Some(t) = trace() else { return };
    let at = t.start.elapsed().as_nanos() as u64;
    if at < t.from {
        return;
    }
    if at >= t.to {
        if !t.written.swap(true, Ordering::AcqRel) {
            write(t);
        }
        return;
    }
    let i = t.next.fetch_add(1, Ordering::Relaxed);
    let Some(record) = t.records.get(i) else { return };
    // SAFETY: a plain query.
    let thread = u64::from(unsafe { windows::Win32::System::Threading::GetCurrentThreadId() });
    record[0].store(at, Ordering::Relaxed);
    record[1].store(thread << 8 | u64::from(kind), Ordering::Relaxed);
    record[2].store(handle as u64, Ordering::Relaxed);
    record[3].store(place as u64, Ordering::Relaxed);
}

fn write(t: &'static Trace) {
    let _ = std::thread::Builder::new().name("larp-wake-trace".into()).spawn(move || {
        // What a thread was still storing when the window ended.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let n = t.next.load(Ordering::Acquire).min(t.records.len());
        let mut bytes = Vec::with_capacity(n * 32);
        for record in &t.records[..n] {
            for word in record {
                bytes.extend_from_slice(&word.load(Ordering::Relaxed).to_le_bytes());
            }
        }
        match std::fs::write(&t.out, bytes) {
            Ok(()) => tracing::info!(records = n, "wake trace: written"),
            Err(e) => tracing::warn!(error = %e, "wake trace: not written"),
        }
    });
}
