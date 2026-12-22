//! Tasks both cores take from, one at a time, from one ready word: the low half says which of its 16 places are ready,
//! the high half which run. A wake sets its place's ready bit with one `fetch_or`. A core lets go of the task it ran
//! and takes the next in one exchange of the word, so a take is never undone, no moment shows a task whose wake is owed
//! as neither ready nor running, and a task woken while it runs is polled once more after, never on two cores at once.
//!
//! A place is the task's bit and its urgency: the lowest goes first.

use core::sync::atomic::{AtomicU32, Ordering};

use super::{Pender, SyncExecutor};

/// The places a word holds, each a ready bit and, this many bits above, a running one.
const PLACES: u32 = 16;
/// The ready bits.
const READY: u32 = (1 << PLACES) - 1;

/// An executor whose tasks any core polls, one core at a time each. Its tasks are spawned from `#[task(shared)]`, whose
/// futures are `Send`: a task goes on wherever its next poll is.
///
/// A wake that finds its task neither ready nor running calls `__shared_pender(context, bit)`, which the firmware
/// defines: it finds a core for the task. Its reads come after the task's bit is
/// set.
#[repr(C)]
pub struct SharedExecutor {
    inner: SyncExecutor,
}

// SAFETY: what one core alone may touch, a task's future, is reached only through a [`Taken`], of which the word gives
// out one a task at a time.
unsafe impl Sync for SharedExecutor {}

/// A task's place, taken from its executor: no other core has it until it is let go by [`Taken::next`]. One dropped
/// keeps its task from ever running again.
#[must_use = "a task taken runs nowhere until it is let go"]
pub struct Taken {
    of: &'static SharedExecutor,
    /// The task's ready bit.
    bit: u32,
    /// The other places that could have been taken with it.
    left: u32,
}

/// Clears the running bit of ready bit `done`, 0 for none, in the word `at`, and moves one free place of `among` from
/// ready to running, the lowest, or the first after `last` if `IN_TURN`; its bit, 0 for none, and the free places it
/// was chosen from.
#[cfg(not(all(target_arch = "riscv32", target_feature = "zbb")))]
#[inline(always)]
fn exchange<const IN_TURN: bool>(at: &AtomicU32, done: u32, among: u32, last: u32) -> (u32, u32) {
    let mut was = at.load(Ordering::Relaxed);
    loop {
        let word = was & !(done << PLACES);
        let free = word & !(word >> PLACES) & among & READY;
        let bit = chosen::<IN_TURN>(free, last);
        // Acquire: what the task's last poll and its waker wrote. Release: what this core's poll of `done` wrote.
        match at.compare_exchange_weak(was, word ^ (bit | bit << PLACES), Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return (bit, free),
            Err(now) => was = now,
        }
    }
}

/// As above, the choice made between one `lr.w` and its `sc.w`: a compare and exchange loads the word once more, and
/// on the ESP32-P4 that takes 5 to 7 cycles more.
#[cfg(all(target_arch = "riscv32", target_feature = "zbb"))]
#[inline(always)]
fn exchange<const IN_TURN: bool>(at: &AtomicU32, done: u32, among: u32, last: u32) -> (u32, u32) {
    let (bit, free): (u32, u32);
    macro_rules! exchange {
        ($from:literal, $($after_last:literal),*; $($operands:tt)*) => {
            // SAFETY: one `lr.w` and `sc.w` pair on a live word.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "lr.w.aq {word}, ({at})",
                    "andn {word}, {word}, {done}",
                    "srli {free}, {word}, 16",
                    "andn {free}, {word}, {free}",
                    "and {free}, {free}, {among}",
                    $($after_last,)*
                    concat!("neg {next}, ", $from),
                    concat!("and {bit}, {next}, ", $from),
                    // One place from ready to running: the bit taken from the low half, put in the high one.
                    "slli {next}, {bit}, 16",
                    "sub {next}, {next}, {bit}",
                    "add {next}, {word}, {next}",
                    "sc.w.rl {next}, {next}, ({at})",
                    "bnez {next}, 2b",
                    at = in(reg) at.as_ptr(),
                    done = in(reg) done << PLACES,
                    among = in(reg) among & READY,
                    word = out(reg) _,
                    next = out(reg) _,
                    free = out(reg) free,
                    bit = out(reg) bit,
                    $($operands)*
                    options(nostack),
                )
            }
        };
    }
    if IN_TURN {
        exchange!("{bit}", "mv {bit}, {free}", "and {next}, {free}, {after}", "beqz {next}, 3f", "mv {bit}, {next}", "3:"; after = in(reg) !1 << last,);
    } else {
        exchange!("{free}",;);
    }
    (bit, free)
}

/// The lowest bit of `free`, of those above place `last` before any other; 0 for none.
#[cfg(not(all(target_arch = "riscv32", target_feature = "zbb")))]
#[inline(always)]
fn chosen<const IN_TURN: bool>(free: u32, last: u32) -> u32 {
    let after = free & (!1 << last);
    let from = if IN_TURN && after != 0 { after } else { free };
    from & from.wrapping_neg()
}

impl SharedExecutor {
    /// An executor of no task. `context` is what `__shared_pender` is given.
    pub fn new(context: *mut ()) -> Self {
        Self {
            inner: SyncExecutor::new_shared(Pender(context)),
        }
    }

    /// Spawns the task of `token` at `place`, below 16.
    ///
    /// # Panics
    ///
    /// When another task holds the place.
    pub fn spawn(&'static self, place: u32, token: SharedToken) {
        let task = token.0.raw_task;
        core::mem::forget(token);
        assert!(place < PLACES, "place {} is none of the {}", place, PLACES);
        self.inner
            .run_queue
            .admit_at(task, place, 1 << place | 1 << (place + PLACES));
        // SAFETY: the task is fresh, and at home here.
        unsafe { self.inner.spawn_admitted(task) };
    }

    /// The word itself: ready bits below, running bits above.
    #[inline(always)]
    pub fn word(&self) -> u32 {
        self.inner.run_queue.ready().load(Ordering::Relaxed)
    }

    /// The places among `among` that a core could take now.
    #[inline(always)]
    pub fn ready(&self, among: u32) -> u32 {
        let word = self.word();
        word & !(word >> PLACES) & among & READY
    }

    /// Takes the most urgent task of the places `among`.
    #[inline(always)]
    pub fn take(&'static self, among: u32) -> Option<Taken> {
        self.exchange::<false>(0, among, 0)
    }

    /// Takes the next task of the places `among` after place `last`, round and round.
    #[inline(always)]
    pub fn take_in_turn(&'static self, among: u32, last: u32) -> Option<Taken> {
        self.exchange::<true>(0, among, last)
    }

    /// Lets go of the task of ready bit `done`, 0 for none, and takes one, in one exchange of the word.
    #[inline(always)]
    fn exchange<const IN_TURN: bool>(&'static self, done: u32, among: u32, last: u32) -> Option<Taken> {
        let (bit, free) = exchange::<IN_TURN>(self.inner.run_queue.ready(), done, among, last);
        (bit != 0).then_some(Taken {
            of: self,
            bit,
            left: free ^ bit,
        })
    }
}

impl Taken {
    /// The task's place.
    #[inline(always)]
    pub fn place(&self) -> u32 {
        self.bit.trailing_zeros()
    }

    /// The places, as ready bits, that were ready beside it and free to take.
    #[inline(always)]
    pub fn left(&self) -> u32 {
        self.left
    }

    /// Polls the task, or nothing for a late wake of one that has ended.
    #[inline(always)]
    pub fn poll(&self) {
        // SAFETY: the word gave this place to this core alone.
        unsafe { self.of.inner.poll_place(self.place()) }
    }

    /// Lets go of the task and takes the most urgent of the places `among`, it again if it was woken meanwhile.
    #[inline(always)]
    pub fn next(self, among: u32) -> Option<Taken> {
        self.of.exchange::<false>(self.bit, among, 0)
    }

    /// Lets go of the task and takes the next of the places `among` after place `last`, round and round.
    #[inline(always)]
    pub fn next_in_turn(self, among: u32, last: u32) -> Option<Taken> {
        self.of.exchange::<true>(self.bit, among, last)
    }
}

/// A task to spawn into a [`SharedExecutor`], from a `#[task(shared)]` function: its future is `Send`.
#[must_use = "a task runs only once it is spawned, by `SharedExecutor::spawn`"]
pub struct SharedToken(pub(super) crate::SpawnToken<()>);
