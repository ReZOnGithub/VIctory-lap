//! The title's waits for a counter the card's work moves, met when it moves
//! (on by default; `VICTORY_FENCE_WAIT=0`: slept for as before; A/B-able).
//!
//! The title waits for such counters (56 bits of a 64-bit value in memory,
//! a fence's or one its lists write when they have run) in a routine of its
//! own (title+0x4fb0ad0 in the retail build b99f876b74d4a77f): it watches
//! the value's cache line (`monitorx`), waits for a write to it or a short
//! time (`mwaitx`), and if the value is still short of what it wants, calls
//! `Sleep(0)` and goes round again. On the console the title has its cores
//! to itself and `Sleep(0)` gives nothing away. Here all sixteen processors
//! are busy at the boat mission, and each `Sleep(0)` hands the processor to
//! another thread for 0.2 ms on average, 21 times a frame on the thread
//! whose work most often ends the frame (timeline n15: 4.3 ms a frame in
//! those sleeps, on the frame's chain). What the card's work writes may
//! well have landed meanwhile.
//!
//! So the title's import of `Sleep` is bound to [`sleep`]; called with 0
//! from that one place in the routine (its return address, and the bytes
//! there checked to be the routine's), it waits on the value's address
//! itself (`WaitOnAddress`; the routine keeps the address in `rdi` and the
//! value it wants in `rsi`, which a call leaves as they are) until the value
//! changes, or a millisecond at most. Everything of ours that writes such a
//! value wakes those waits at once ([`wrote`]). Only values ours wrote
//! before are waited for this way: a value only the title's processor
//! writes is slept for as before. Every other call of `Sleep` is the
//! system's, as it was.
//!
//! Measured by 7 s phases of one run each (2026-12-01, a remote session
//! streaming the screen meanwhile, all processors busy): at the boat the
//! frame -0.51 +-0.30 ms median and -0.53 +-0.22 mean (ab_g73); at Jason's
//! house with the camera turning -0.57 +-1.16 median, -0.99 +-1.26 mean, and
//! the process's processors -23 +-16 ms a frame (abj41: 16 to 24 waits a
//! frame, 12 to 17 of them running out their millisecond, 20 to 28 ms a
//! frame waited instead of spun). An earlier plain run at the boat (sm34)
//! had looked worse, 23 to 26 frames a second against 29: not a comparison
//! inside one run. Returning from `Sleep(0)` at once instead
//! (`VICTORY_FENCE_SPIN`) is worse: +1.41 +-1.37 ms at Jason's house, the
//! routine coming round 5,000 to 16,000 times a frame (abj40).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The `Sleep` the title's import had (the system's, or the timeline's
/// wrapper of it).
static REAL: AtomicUsize = AtomicUsize::new(0);

/// The return address of the routine's `Sleep(0)`, once checked; 1: not
/// found in this title.
static SITE: OnceLock<usize> = OnceLock::new();

/// The routine's place in the retail build, and its `Sleep(0)` stub.
const ROUTINE_SLEEP_RETURN: usize = 0x04fb_0c27;
const SLEEP_STUB: usize = 0x04fb_0e90;

/// Since the last frame line: waits made here, those that ended with the
/// value changed, those that ran out, and microseconds waited.
static WAITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Addresses ours wrote a counter at: only those are waited for here.
static OURS: Mutex<Option<crate::host::Addresses>> = Mutex::new(None);

/// What the title's import of `Sleep` (the host's, at `real`) is bound to.
pub fn sleep_import(real: usize) -> usize {
    // (Not even a jump through ours unless it is on, or may be: `crate::ab`.)
    #[cfg(feature = "diagnostics")]
    let may = crate::ab::bit("VICTORY_FENCE_WAIT").is_some() || crate::ab::bit("VICTORY_FENCE_SPIN").is_some();
    #[cfg(not(feature = "diagnostics"))]
    let may = false;
    if !on() && !spin_on() && !may {
        return real;
    }
    if REAL.load(Relaxed) == 0 {
        REAL.store(real, Relaxed);
    }
    sleep as *const () as usize
}

/// Whether it is on now.
fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_FENCE_WAIT") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FENCE_WAIT").is_none_or(|v| v != "0"))
}

/// The title's `Sleep`: the caller's return address and its `rdi` and
/// `rsi` go to [`sleep_with`] (the routine's value's address and the value
/// it wants, where it is the caller). A jump, so [`sleep_with`] returns to
/// the title itself, on the title's stack and shadow space.
#[unsafe(naked)]
unsafe extern "system" fn sleep(_ms: u32) {
    core::arch::naked_asm!(
        "mov rdx, [rsp]",
        "mov r8, rdi",
        "mov r9, rsi",
        "jmp {with}",
        with = sym sleep_with,
    )
}

/// Whether the routine's `Sleep(0)` returns at once
/// (`VICTORY_FENCE_SPIN=1`; off; A/B-able): the routine goes back to
/// watching the value's cache line (`mwaitx`, with its short timeout) and
/// keeps its processor, as on the console.
///
/// Measured no better at the boat: frame +0.17 +-0.23 ms (A/B run ab_g57),
/// the routine coming round 42,000 times a frame on its processor; and
/// worse at Jason's house (+1.41 +-1.37 ms, abj40). Off: a thread that
/// spins there keeps a processor from the threads whose work it waits for.
/// Waiting on the address ([`on`]) is what is done.
fn spin_on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_FENCE_SPIN") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FENCE_SPIN").is_some_and(|v| v == "1"))
}

/// Since the last frame line: the routine's `Sleep(0)` calls that returned
/// at once ([`spin_on`]).
static SPUN: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn sleep_with(ms: u32, back: usize, at: usize, wanted: usize) {
    if ms == 0 && back == site() {
        if spin_on() {
            SPUN.fetch_add(1, Relaxed);
            return;
        }
        if on() && waited(at, wanted as u64) {
            return;
        }
    }
    // SAFETY: the function the import had, with the title's own argument.
    unsafe {
        let real: unsafe extern "system" fn(u32) = std::mem::transmute(REAL.load(Relaxed));
        real(ms);
    }
}

/// The routine's `Sleep(0)` return address in this process, if the title
/// is the build it is known in (its call there and the stub it calls, as
/// they are in that build); else an address no call returns to.
fn site() -> usize {
    *SITE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        let name: Vec<u16> = "victory-image-b99f876b74d4a77f.dll\0".encode_utf16().collect();
        // SAFETY: a plain query with a NUL-terminated name.
        let base = unsafe { GetModuleHandleW(name.as_ptr()) } as usize;
        if base == 0 {
            tracing::info!("the title's counter waits are slept for as they were: not the build they are known in (VICTORY_FENCE_WAIT)");
            return 1;
        }
        let call = base + ROUTINE_SLEEP_RETURN - 5;
        let stub = base + SLEEP_STUB;
        // SAFETY: code of the mapped image (readable): the call's five
        // bytes and the stub's first five.
        let (op, rel, head) = unsafe {
            (
                (call as *const u8).read(),
                ((call + 1) as *const i32).read_unaligned(),
                (stub as *const [u8; 5]).read_unaligned(),
            )
        };
        let target = (base + ROUTINE_SLEEP_RETURN).wrapping_add_signed(rel as isize);
        // `call stub`; the stub is `xor ecx, ecx; jmp [rip+...]` (31 c9
        // 48 ff 25 in that build: the jump with a REX prefix).
        let stub_known = head[..2] == [0x31, 0xc9] && (head[2..] == [0x48, 0xff, 0x25] || head[2..4] == [0xff, 0x25]);
        if op == 0xe8 && target == stub && stub_known {
            tracing::info!(site = format_args!("{:#x}", base + ROUTINE_SLEEP_RETURN), "the title's counter waits found (VICTORY_FENCE_WAIT)");
            base + ROUTINE_SLEEP_RETURN
        } else {
            tracing::info!("the title's counter waits are slept for as they were: the routine is not where it is known (VICTORY_FENCE_WAIT)");
            1
        }
    })
}

/// The routine wants the 64-bit value at `at` to reach `wanted`, as it
/// compares (56 bits, `u64::MAX` meaning failed): waits until the value
/// changes or a millisecond has passed. False if this is not a wait to
/// make here (an address ours never wrote a value at).
fn waited(at: usize, wanted: u64) -> bool {
    const REACHED_MASK: u64 = 1 << 55;
    if at == 0 || !at.is_multiple_of(8) {
        return false;
    }
    if !OURS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|ours| ours.contains(&at)) {
        return false;
    }
    // SAFETY: the address the title's routine reads the value at, aligned;
    // read as it reads it.
    let now = unsafe { std::ptr::read_volatile(at as *const u64) };
    if now == u64::MAX || now.wrapping_sub(wanted) & REACHED_MASK == 0 {
        // (There already: back to the routine, which sees it.)
        return true;
    }
    let began = std::time::Instant::now();
    let _waiting = crate::timeline::span("the title's counter wait, met when it moves");
    // SAFETY: an aligned value of 8 bytes, compared with what was read.
    let woken = unsafe {
        windows_sys::Win32::System::Threading::WaitOnAddress(at as *const _, (&raw const now).cast(), 8, 1)
    } != 0;
    WAITS[0].fetch_add(1, Relaxed);
    // SAFETY: as above.
    let after = unsafe { std::ptr::read_volatile(at as *const u64) };
    if after != now {
        WAITS[1].fetch_add(1, Relaxed);
    } else if !woken {
        WAITS[2].fetch_add(1, Relaxed);
    }
    WAITS[3].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    true
}

/// Ours wrote a counter at `at` (a fence's value, or a value a list writes
/// when it has run): waits on it end now.
pub(crate) fn wrote(at: usize) {
    if !on() || !at.is_multiple_of(8) {
        return;
    }
    {
        let mut ours = OURS.lock().unwrap_or_else(|e| e.into_inner());
        let ours = ours.get_or_insert_with(Default::default);
        if ours.len() >= 1 << 16 {
            ours.clear();
        }
        ours.insert(at);
    }
    // SAFETY: wakes threads waiting on that address; nothing is read.
    unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(at as *const _) };
}

/// For the frame line.
pub(crate) fn line(frames: f64) -> Option<String> {
    let spun = SPUN.swap(0, Relaxed);
    if spun > 0 {
        tracing::info!("the title's counter waits' Sleep(0) returned at once (VICTORY_FENCE_SPIN) per frame: {:.1}", spun as f64 / frames);
    }
    let [waits, moved, ran_out, us] = [0, 1, 2, 3].map(|i| WAITS[i].swap(0, Relaxed));
    (waits > 0).then(|| {
        format!(
            "the title's counter waits met when they move (VICTORY_FENCE_WAIT) per frame: {:.1} waits, {:.1} ended with the value moved, {:.1} ran out, {:.2} ms waited",
            waits as f64 / frames,
            moved as f64 / frames,
            ran_out as f64 / frames,
            us as f64 / 1e3 / frames
        )
    })
}
