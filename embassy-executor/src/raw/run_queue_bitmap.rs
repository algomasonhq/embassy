//! The run queue as one ready word: each task holds one bit of its executor's word, set by a wake with one
//! `fetch_or` (`amoor` on RISC-V) and taken by a poll with one `swap` (`amoswap`); a poll finds each task by its
//! bit's place (`trailing_zeros`, one `ctz` with Zbb). An executor holds as many tasks as the word has bits, 32: one
//! atomic covers them all on a 32-bit core.

use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::{TaskHeader, TaskRef};

/// The tasks an executor holds: the bits of its ready word.
const PLACES: usize = 32;

/// A task's bit in its executor's ready word, given when the task is spawned.
pub(crate) struct RunQueueItem {
    bit: AtomicU32,
}

impl RunQueueItem {
    pub const fn new() -> Self {
        Self { bit: AtomicU32::new(0) }
    }
}

pub(crate) struct RunQueue {
    /// The tasks to poll, a bit each.
    ready: AtomicU32,
    /// The bits held by spawned tasks.
    held: AtomicU32,
    /// The task holding each bit.
    tasks: [AtomicPtr<TaskHeader>; PLACES],
}

impl RunQueue {
    pub const fn new() -> Self {
        Self {
            ready: AtomicU32::new(0),
            held: AtomicU32::new(0),
            tasks: [const { AtomicPtr::new(ptr::null_mut()) }; PLACES],
        }
    }

    /// Gives `task` a free bit, before its first wake.
    ///
    /// # Panics
    ///
    /// When every bit is held: an executor holds 32 tasks.
    pub(crate) fn admit(&self, task: TaskRef) {
        let bit = loop {
            let free = !self.held.load(Ordering::Relaxed);
            assert!(free != 0, "an executor holds 32 tasks, the bits of its ready word");
            let bit = free & free.wrapping_neg();
            if self.held.fetch_or(bit, Ordering::Acquire) & bit == 0 {
                break bit;
            }
        };
        self.tasks[bit.trailing_zeros() as usize].store(task.as_ptr().cast_mut(), Ordering::Relaxed);
        task.header().run_queue_item.bit.store(bit, Ordering::Relaxed);
    }

    /// Frees `task`'s bit, once its future is dropped. A late wake of the task sets the bit again: the poll finds no
    /// task there, or polls the next task given the bit once, which a future allows.
    pub(crate) fn release(&self, task: TaskRef) {
        let bit = task.header().run_queue_item.bit.load(Ordering::Relaxed);
        self.tasks[bit.trailing_zeros() as usize].store(ptr::null_mut(), Ordering::Relaxed);
        self.held.fetch_and(!bit, Ordering::Release);
    }

    /// Sets `task`'s bit. Returns whether the word was clear, so the executor needs a pend: a wake that finds it
    /// set comes after one that found it clear and pended, and before the poll that takes both.
    ///
    /// # Safety
    ///
    /// `task` is or was spawned on this executor.
    #[inline(always)]
    pub(crate) unsafe fn enqueue(&self, task: TaskRef, _tok: super::state::Token) -> bool {
        // Release: the task's admission and whatever the waker wrote before the wake reach the poll that takes it.
        let bit = task.header().run_queue_item.bit.load(Ordering::Relaxed);
        self.ready.fetch_or(bit, Ordering::Release) == 0
    }

    /// Whether the ready word has a bit set, without taking it.
    #[inline(always)]
    pub(crate) fn any(&self) -> bool {
        self.ready.load(Ordering::Relaxed) != 0
    }

    /// Takes the ready word, leaving it clear.
    #[inline(always)]
    pub(crate) fn take(&self) -> u32 {
        self.ready.swap(0, Ordering::Acquire)
    }

    /// Calls `on_task` for the task of each bit of `ready`, lowest first. Tasks woken meanwhile are left in the word
    /// for the next take.
    #[inline(always)]
    pub(crate) fn dequeue(&self, mut ready: u32, on_task: impl Fn(TaskRef)) {
        while ready != 0 {
            let place = ready.trailing_zeros() as usize & (PLACES - 1);
            ready &= ready - 1;
            if let Some(ptr) = NonNull::new(self.tasks[place].load(Ordering::Relaxed)) {
                on_task(TaskRef { ptr });
            }
        }
    }

    /// Takes the ready word and calls `on_task` for each of its tasks.
    #[inline(always)]
    pub(crate) fn dequeue_all(&self, on_task: impl Fn(TaskRef)) {
        self.dequeue(self.take(), on_task)
    }
}
