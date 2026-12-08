//! A read-write lock whose readers do not meet on one cache line.
//!
//! The recording threads look up the host copies of the title's buffers at every bind
//! (`crate::shadow`'s table, `crate::pieces`' slots), under a read lock that all of them take: a
//! read lock is a store to the lock's word all the same, and with eight threads recording at once
//! that word's cache line went from core to core at every lookup. Here a reader takes the read lock
//! of its thread's own part ([`PARTS`] of them, each on lines of its own), and a writer takes the
//! write lock of every part, in order. Reads cost what they did alone; a write costs [`PARTS`] locks.

use std::cell::{Cell, UnsafeCell};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

const PARTS: usize = 16;

#[repr(align(128))]
struct Part(RwLock<()>);

pub(crate) struct Spread<T> {
    parts: [Part; PARTS],
    value: UnsafeCell<T>,
}

// SAFETY: the value is reached only under a part's read lock (shared) or every part's write lock.
unsafe impl<T: Send + Sync> Sync for Spread<T> {}

thread_local! {
    /// This thread's part, plus one (0: not given yet).
    static MINE: Cell<usize> = const { Cell::new(0) };
}
static NEXT: AtomicUsize = AtomicUsize::new(0);

fn mine() -> usize {
    MINE.with(|m| match m.get() {
        0 => {
            let part = NEXT.fetch_add(1, Ordering::Relaxed) % PARTS;
            m.set(part + 1);
            part
        }
        part => part - 1,
    })
}

pub(crate) struct SpreadRead<'a, T> {
    _held: RwLockReadGuard<'a, ()>,
    value: &'a T,
}

pub(crate) struct SpreadWrite<'a, T> {
    _held: [RwLockWriteGuard<'a, ()>; PARTS],
    value: &'a mut T,
}

impl<T> Spread<T> {
    pub(crate) const fn new(value: T) -> Spread<T> {
        Spread { parts: [const { Part(RwLock::new(())) }; PARTS], value: UnsafeCell::new(value) }
    }

    pub(crate) fn read(&self) -> SpreadRead<'_, T> {
        let held = self.parts[mine()].0.read().unwrap_or_else(|e| e.into_inner());
        // SAFETY: under a part's read lock no writer holds every part's write lock.
        SpreadRead { _held: held, value: unsafe { &*self.value.get() } }
    }

    pub(crate) fn write(&self) -> SpreadWrite<'_, T> {
        let held = std::array::from_fn(|i| self.parts[i].0.write().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: every part's write lock is held: no reader and no other writer.
        SpreadWrite { _held: held, value: unsafe { &mut *self.value.get() } }
    }
}

impl<T> Deref for SpreadRead<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value
    }
}

impl<T> Deref for SpreadWrite<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value
    }
}

impl<T> DerefMut for SpreadWrite<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::Spread;

    #[test]
    fn readers_and_writers_see_whole_values() {
        static S: Spread<(u64, u64)> = Spread::new((0, 0));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..20_000 {
                        let v = S.read();
                        assert_eq!(v.0, v.1);
                    }
                });
            }
            scope.spawn(|| {
                for i in 1..=2_000u64 {
                    let mut v = S.write();
                    v.0 = i;
                    v.1 = i;
                }
            });
        });
        assert_eq!(*S.read(), (2_000, 2_000));
    }
}
