//! A study's two states compared within one run.
//!
//! The house's frame time moves by 0.7 ms from one run to the next, more than most single changes
//! are worth, so a change tried run against run cannot be told from nothing. With
//! `LARP_AB_SECONDS=<n>` one word flips every n seconds, at a present; a study reads [`on`] where
//! it would read its switch, and the log gives the times between presents with the word set and
//! with it clear (the first half second after a flip is left out), side by side, in the same
//! scene and the same minute. `LARP_AB_AFTER=<s>`: the word stays set and nothing is counted for
//! the run's first s seconds (the menu, the load).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static ON: AtomicBool = AtomicBool::new(true);

fn period() -> Option<Duration> {
    static PERIOD: OnceLock<Option<Duration>> = OnceLock::new();
    *PERIOD.get_or_init(|| {
        let seconds: f64 = std::env::var("LARP_AB_SECONDS").ok()?.parse().ok()?;
        (seconds >= 1.0).then(|| Duration::from_secs_f64(seconds))
    })
}

/// The word: set where no comparison runs.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// A study named by `LARP_STUDY`: the word, for the code that compares two ways by it; none for
/// every other study's name (and with no study).
pub fn study(name: &str) -> Option<bool> {
    static STUDY: OnceLock<String> = OnceLock::new();
    (STUDY.get_or_init(|| std::env::var("LARP_STUDY").unwrap_or_default()) == name).then(on)
}

struct Halves {
    /// The mean of each finished half, clear and set, for the spread of the pairs' differences.
    means: [Vec<f64>; 2],
    half: (f64, u32),
    flipped: Instant,
    /// Times between presents, in microseconds, with the word clear and set.
    times: [Vec<u32>; 2],
    flips: u32,
}

static HALVES: Mutex<Option<Halves>> = Mutex::new(None);

/// A present, `us` microseconds after the one before.
pub(crate) fn presented(us: u32) {
    let Some(period) = period() else { return };
    static BEGAN: OnceLock<(Instant, Duration)> = OnceLock::new();
    let (began, after) = BEGAN.get_or_init(|| {
        let after = std::env::var("LARP_AB_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        (Instant::now(), Duration::from_secs_f64(after))
    });
    if began.elapsed() < *after {
        return;
    }
    let mut halves = HALVES.lock().unwrap_or_else(|e| e.into_inner());
    let halves = halves.get_or_insert_with(|| Halves { means: [Vec::new(), Vec::new()], half: (0.0, 0), flipped: Instant::now(), times: [Vec::new(), Vec::new()], flips: 0 });
    let since = halves.flipped.elapsed();
    if since >= Duration::from_millis(500) {
        halves.times[usize::from(on())].push(us);
        halves.half.0 += f64::from(us) / 1e3;
        halves.half.1 += 1;
    }
    if since < period {
        return;
    }
    halves.flipped = Instant::now();
    halves.flips += 1;
    let half = std::mem::take(&mut halves.half);
    halves.means[usize::from(on())].push(half.0 / f64::from(half.1.max(1)));
    ON.fetch_xor(true, Ordering::Relaxed);
    if halves.flips % 2 == 0 {
        let said = |times: &mut Vec<u32>| {
            if times.is_empty() {
                return (0.0, 0.0, 0);
            }
            times.sort_unstable();
            let mean = times.iter().map(|&t| f64::from(t)).sum::<f64>() / times.len() as f64 / 1e3;
            (f64::from(times[times.len() / 2]) / 1e3, mean, times.len())
        };
        // The long frames, which a mean hardly shows: the 99th percentile, and the frames over
        // 50 ms and over 80 ms in every 10,000 (the times are sorted by `said`).
        let tail = |times: &[u32]| {
            let n = times.len().max(1);
            let over = |us: u32| (n - times.partition_point(|&t| t <= us).min(n)) as f64 * 1e4 / n as f64;
            (times.get(n * 99 / 100).map_or(0.0, |&t| f64::from(t) / 1e3), over(50_000), over(80_000))
        };
        let [clear, set] = &mut halves.times;
        let (clear, set) = (said(clear), said(set));
        let (clear_tail, set_tail) = (tail(&halves.times[0]), tail(&halves.times[1]));
        tracing::info!(
            "A/B long frames over {} halves: word set: 99th percentile {:.1} ms, {:.1} frames in 10,000 over 50 ms, {:.1} over              80 ms; word clear: 99th percentile {:.1} ms, {:.1} over 50 ms, {:.1} over 80 ms",
            halves.flips,
            set_tail.0,
            set_tail.1,
            set_tail.2,
            clear_tail.0,
            clear_tail.1,
            clear_tail.2,
        );
        // The pairs' differences (a set half less the clear half after it): their mean and its standard error.
        let pairs: Vec<f64> = halves.means[1].iter().zip(&halves.means[0]).map(|(s, c)| s - c).collect();
        let n = pairs.len() as f64;
        let mean = pairs.iter().sum::<f64>() / n.max(1.0);
        let error = (pairs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0) / n.max(1.0)).sqrt();
        tracing::info!(
            "A/B over {} halves (LARP_AB_SECONDS): word set: median {:.2} ms, mean {:.2}, {} frames; word clear: median \
             {:.2} ms, mean {:.2}, {} frames; set less clear: median {:+.2} ms, mean {:+.2}; by pairs of halves {:+.2} +-{:.2} ms",
            halves.flips,
            set.0,
            set.1,
            set.2,
            clear.0,
            clear.1,
            clear.2,
            set.0 - clear.0,
            set.1 - clear.1,
            mean,
            error,
        );
    }
}
