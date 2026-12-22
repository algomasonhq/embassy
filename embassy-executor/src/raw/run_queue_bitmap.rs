//! The run queue as one ready word: each of the first 30 tasks an executor holds at once takes one bit of its
//! executor's word, set by a wake with one `fetch_or` (`amoor` on RISC-V) and taken by a poll with one `swap`
//! (`amoswap`); a poll finds each task by its bit's place (`trailing_zeros`, one `ctz` with Zbb). The word is the bits
//! one atomic covers on a 32-bit core, and it is the executor's first word ([`super::Executor::ready_word`]).
//!
//! A task spawned while every task bit is held rides a stack linked through its own header instead, as embassy's run
//! queue does for every task: its wake marks its state run-queued and pushes it, and a push onto the empty stack sets
//! the word's [`STACK`] bit, which a poll finds as it finds a task's and takes the stack whole for. An executor
//! therefore holds every task the build's pools hold, each bringing its own link, and a poll of the word's tasks looks
//! at the stack only when that bit says it holds any.
//!
//! The word's top bit, [`OWNER`], is no task's: the executor's owner sets it for work of its own beside the tasks
//! (an operating system's threads waiting below them), so the one `swap` that takes the tasks takes that work too, and
//! the one load that says whether anything is ready says it for both. A poll given the bit passes over it. The owner
//! sets it only together with a pend of its own (its doorbell), so a wake that finds it set needs none, as for a task's.

use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::{TaskHeader, TaskRef};

/// The ready word's places: its bits.
const PLACES: usize = 32;
/// The word's top bit, the owner's own ([`super::Executor::ready_word`]), which no task takes.
pub const OWNER: u32 = 1 << (PLACES - 1);
/// The bit set while the stack holds woken tasks, below [`OWNER`]; the rest are tasks'.
const STACK: u32 = 1 << (PLACES - 2);

/// A task's place in its executor's run queue, given when the task is spawned.
pub(crate) struct RunQueueItem {
    /// The task's bit in the ready word, 0 for a task on the stack.
    bit: AtomicU32,
    /// The bits which, set as a wake sets the task's own, say a pend was made for it already: every bit in an executor
    /// of one core's, the task's ready and running ones in a shared one.
    #[cfg(feature = "shared-ready")]
    asked: AtomicU32,
    /// The task after this one on the stack.
    next: AtomicPtr<TaskHeader>,
}

impl RunQueueItem {
    pub const fn new() -> Self {
        Self {
            bit: AtomicU32::new(0),
            #[cfg(feature = "shared-ready")]
            asked: AtomicU32::new(!0),
            next: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// The task's ready bit, when it is a shared one.
    #[cfg(feature = "shared-ready")]
    pub(crate) fn shared_bit(&self) -> Option<u32> {
        (self.asked.load(Ordering::Relaxed) != !0).then(|| self.bit.load(Ordering::Relaxed))
    }
}

/// `repr(C)`, the ready word first: the executor's first word ([`super::Executor::ready_word`]).
#[repr(C)]
pub(crate) struct RunQueue {
    /// The tasks to poll, a bit each, [`STACK`] and [`OWNER`].
    ready: AtomicU32,
    /// The woken tasks without a bit, the last woken first.
    stack: AtomicPtr<TaskHeader>,
    /// The bits held by spawned tasks, and [`STACK`] and [`OWNER`], which no task takes.
    held: AtomicU32,
    /// The task holding each bit, none at [`STACK`]'s or [`OWNER`]'s.
    tasks: [AtomicPtr<TaskHeader>; PLACES],
}

impl RunQueue {
    pub const fn new() -> Self {
        Self {
            ready: AtomicU32::new(0),
            stack: AtomicPtr::new(ptr::null_mut()),
            held: AtomicU32::new(STACK | OWNER),
            tasks: [const { AtomicPtr::new(ptr::null_mut()) }; PLACES],
        }
    }

    /// A run queue of shared tasks ([`super::SharedExecutor`]): its `held` lacks [`OWNER`], which tells it apart.
    #[cfg(feature = "shared-ready")]
    pub const fn new_shared() -> Self {
        let mut queue = Self::new();
        queue.held = AtomicU32::new(0);
        queue
    }

    /// Whether both cores take from it.
    #[cfg(feature = "shared-ready")]
    pub(crate) fn is_shared(&self) -> bool {
        self.held.load(Ordering::Relaxed) & OWNER == 0
    }

    /// Gives `task` the bit of `place` in a shared queue, before its first wake; `asked` is [`RunQueueItem::asked`].
    #[cfg(feature = "shared-ready")]
    pub(crate) fn admit_at(&self, task: TaskRef, place: u32, asked: u32) {
        let bit = 1 << place;
        let held = self.held.fetch_or(bit, Ordering::Acquire);
        assert!(held & bit == 0, "place {} is held", place);
        self.tasks[place as usize].store(task.as_ptr().cast_mut(), Ordering::Relaxed);
        let item = &task.header().run_queue_item;
        item.asked.store(asked, Ordering::Relaxed);
        item.bit.store(bit, Ordering::Relaxed);
    }

    /// The task at `place`.
    #[cfg(feature = "shared-ready")]
    #[inline(always)]
    pub(crate) fn task_at(&self, place: u32) -> Option<TaskRef> {
        let place = place as usize & (PLACES - 1);
        NonNull::new(self.tasks[place].load(Ordering::Relaxed)).map(|ptr| TaskRef { ptr })
    }

    /// Gives `task` a free bit, or none when every bit is held, before its first wake.
    pub(crate) fn admit(&self, task: TaskRef) {
        let item = &task.header().run_queue_item;
        let mut held = self.held.load(Ordering::Relaxed);
        let bit = loop {
            let free = !held;
            if free == 0 {
                break 0;
            }
            let bit = free & free.wrapping_neg();
            held = self.held.fetch_or(bit, Ordering::Acquire);
            if held & bit == 0 {
                self.tasks[bit.trailing_zeros() as usize].store(task.as_ptr().cast_mut(), Ordering::Relaxed);
                break bit;
            }
        };
        #[cfg(feature = "shared-ready")]
        item.asked.store(!0, Ordering::Relaxed);
        item.bit.store(bit, Ordering::Relaxed);
    }

    /// Frees `task`'s bit, once its future is dropped. A late wake of the task sets the bit again: the poll finds no
    /// task there, or polls the next task given the bit once, which a future allows.
    pub(crate) fn release(&self, task: TaskRef) {
        let bit = task.header().run_queue_item.bit.load(Ordering::Relaxed);
        if bit != 0 {
            self.tasks[bit.trailing_zeros() as usize].store(ptr::null_mut(), Ordering::Relaxed);
            self.held.fetch_and(!bit, Ordering::Release);
        }
    }

    /// Sets `task`'s bit, or pushes it on the stack when it has none and is not on it, setting [`STACK`] when the
    /// stack was empty. Returns whether the word was clear, so the executor needs a pend: a wake that finds it set
    /// comes after one that found it clear and pended, and before the poll that takes both. In a shared queue, whether the
    /// task was neither ready nor running.
    ///
    /// # Safety
    ///
    /// `task` is or was spawned on this executor.
    #[inline(always)]
    pub(crate) unsafe fn enqueue(&self, task: TaskRef, _tok: super::state::Token) -> bool {
        let header = task.header();
        let bit = header.run_queue_item.bit.load(Ordering::Relaxed);
        if bit == 0 {
            return self.push(task);
        }
        // Release: the task's admission and whatever the waker wrote before the wake reach the poll that takes it.
        #[cfg(not(feature = "shared-ready"))]
        return self.ready.fetch_or(bit, Ordering::Release) == 0;
        // Loaded ahead of the exchange, behind which it would wait for it.
        #[cfg(feature = "shared-ready")]
        {
            let asked = header.run_queue_item.asked.load(Ordering::Relaxed);
            self.ready.fetch_or(bit, Ordering::Release) & asked == 0
        }
    }

    /// Pushes `task`, which has no bit, unless it is on the stack, as [`RunQueue::enqueue`]. Inline, so a wake stays
    /// a leaf call with no registers to save for it.
    #[inline(always)]
    fn push(&self, task: TaskRef) -> bool {
        let header = task.header();
        if !header.state.run_queue() {
            return false;
        }
        let mut head = self.stack.load(Ordering::Relaxed);
        loop {
            header.run_queue_item.next.store(head, Ordering::Relaxed);
            match self
                .stack
                .compare_exchange_weak(head, task.as_ptr().cast_mut(), Ordering::Release, Ordering::Relaxed)
            {
                // The push that found the stack empty sets the word's top bit after it: a poll that takes the bit takes
                // the stack after, and finds the task.
                Ok(_) => return head.is_null() && self.ready.fetch_or(STACK, Ordering::Release) == 0,
                Err(now) => head = now,
            }
        }
    }

    /// The ready word itself.
    #[inline(always)]
    pub(crate) fn ready(&self) -> &AtomicU32 {
        &self.ready
    }

    /// Whether a task is ready, without taking it.
    #[inline(always)]
    pub(crate) fn any(&self) -> bool {
        self.ready.load(Ordering::Relaxed) != 0
    }

    /// Takes the ready word, leaving it clear.
    #[inline(always)]
    pub(crate) fn take(&self) -> u32 {
        self.ready.swap(0, Ordering::Acquire)
    }

    /// Calls `on_task` for the task of each bit of `ready`, lowest first, and for each task on the stack when `ready`
    /// holds [`STACK`], its highest. Tasks woken meanwhile are left for the next take.
    #[inline(always)]
    pub(crate) fn dequeue(&self, mut ready: u32, on_task: impl Fn(TaskRef)) {
        while ready != 0 {
            let place = ready.trailing_zeros() as usize & (PLACES - 1);
            ready &= ready - 1;
            match NonNull::new(self.tasks[place].load(Ordering::Relaxed)) {
                Some(ptr) => on_task(TaskRef { ptr }),
                // [`STACK`]'s and [`OWNER`]'s places hold no task, so the stack is looked at on the empty place's path,
                // which the word's own tasks never take: the owner's bit and a late wake of a task that has ended are its
                // only other users.
                None => self.dequeue_empty(place, &on_task),
            }
        }
    }

    /// Takes the stack and calls `on_task` for each of its tasks, when `place` is [`STACK`]'s: out of the poll's loop,
    /// which then keeps no register for the place's number.
    #[cold]
    #[inline(never)]
    #[cfg_attr(feature = "fido-hot", unsafe(link_section = ".fido_hot.embassy_executor"))]
    fn dequeue_empty(&self, place: usize, on_task: &impl Fn(TaskRef)) {
        if place != STACK.trailing_zeros() as usize {
            return;
        }
        let mut next = self.stack.swap(ptr::null_mut(), Ordering::Acquire);
        while let Some(ptr) = NonNull::new(next) {
            let task = TaskRef { ptr };
            let header = task.header();
            // Read before the poll, which may push the task again.
            next = header.run_queue_item.next.load(Ordering::Relaxed);
            header.state.run_dequeue();
            on_task(task);
        }
    }

    /// Takes the ready word and the stack and calls `on_task` for each of their tasks.
    #[inline(always)]
    pub(crate) fn dequeue_all(&self, on_task: impl Fn(TaskRef)) {
        self.dequeue(self.take(), on_task)
    }
}
