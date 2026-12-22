//! The tasks two cores take from one ready word (`shared-ready`). Each look at the word is one atomic operation, so
//! every order of a few looks, run one after the other, is every order two cores can make them in; the threads below
//! then race the same looks for real, and their tasks' own state for the ordering between them (run it under Miri).
#![cfg(feature = "shared-ready")]

use std::boxed::Box;
use std::cell::UnsafeCell;
use std::future::poll_fn;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Poll, Waker};

use embassy_executor::raw::{SharedExecutor, Taken};
use embassy_executor::task;

const ALL: u32 = 0xFFFF;

/// What the executor asked for: the bits whose wake must find a core.
type Asked = Mutex<Vec<u32>>;

#[unsafe(export_name = "__pender")]
fn __pender(_: *mut ()) {
    panic!("no executor of one core's here");
}

#[unsafe(export_name = "__shared_pender")]
fn __shared_pender(context: *mut (), bit: u32) {
    let asked = unsafe { &*(context as *const Asked) };
    asked.lock().unwrap().push(bit);
}

fn setup() -> (&'static SharedExecutor, &'static Asked) {
    let asked: &'static Asked = Box::leak(Box::default());
    let context = (asked as *const Asked).cast_mut().cast();
    (Box::leak(Box::new(SharedExecutor::new(context))), asked)
}

/// A task's side the tests see: its waker, and how often it was polled.
#[derive(Clone, Default)]
struct Seen {
    waker: Arc<Mutex<Option<Waker>>>,
    polls: Arc<AtomicU32>,
}

impl Seen {
    fn wake(&self) {
        self.waker.lock().unwrap().as_ref().unwrap().wake_by_ref();
    }
    fn polls(&self) -> u32 {
        self.polls.load(Ordering::Relaxed)
    }
}

#[task(pool_size = 64, shared)]
async fn waits(seen: Seen) {
    poll_fn(|cx| {
        *seen.waker.lock().unwrap() = Some(cx.waker().clone());
        seen.polls.fetch_add(1, Ordering::Relaxed);
        Poll::<()>::Pending
    })
    .await
}

/// `waits` spawned at `place` and polled once, off every core again.
fn waiting(executor: &'static SharedExecutor, place: u32) -> Seen {
    let seen = Seen::default();
    executor.spawn(place, waits(seen.clone()).unwrap());
    let taken = executor.take(ALL).unwrap();
    taken.poll();
    assert!(taken.next(ALL).is_none());
    seen
}

#[test]
fn a_spawn_and_a_wake_ask_for_a_core_once_and_the_most_urgent_place_goes_first() {
    let (executor, asked) = setup();
    let (late, soon) = (waiting(executor, 9), waiting(executor, 2));
    assert_eq!(*asked.lock().unwrap(), [1 << 9, 1 << 2]);
    late.wake();
    late.wake();
    soon.wake();
    assert_eq!(*asked.lock().unwrap(), [1 << 9, 1 << 2, 1 << 9, 1 << 2]);
    assert_eq!(executor.ready(ALL), 1 << 9 | 1 << 2);
    let first = executor.take(ALL).unwrap();
    assert_eq!((first.place(), first.left()), (2, 1 << 9));
    first.poll();
    let second = first.next(ALL).unwrap();
    assert_eq!((second.place(), second.left()), (9, 0));
    assert_eq!((soon.polls(), late.polls()), (2, 1));
}

#[test]
fn a_core_takes_only_from_the_places_it_asks_for() {
    let (executor, _) = setup();
    let seen = waiting(executor, 5);
    seen.wake();
    assert!(executor.take(ALL & !(1 << 5)).is_none());
    assert_eq!(executor.take(1 << 5).unwrap().place(), 5);
}

/// The places after the last one taken go first, so none waits for more than the others' one poll each.
#[test]
fn places_taken_in_turn_each_wait_for_the_others_once() {
    let (executor, _) = setup();
    let seen = [0, 4, 9].map(|place| waiting(executor, place));
    let wake = || seen.iter().for_each(Seen::wake);
    wake();
    let mut last = executor.take_in_turn(ALL, 0).unwrap();
    let mut order = vec![last.place()];
    for _ in 0..5 {
        last.poll();
        wake();
        let after = last.place();
        last = last.next_in_turn(ALL, after).unwrap();
        order.push(last.place());
    }
    assert_eq!(order, [4, 9, 0, 4, 9, 0]);
}

/// The two cores' looks in one order: core `n` lets go of what it holds and takes, as its loop does. Calls `check` after
/// each look with the core that looked and what each holds.
fn looks(
    executor: &'static SharedExecutor,
    held: &mut [Option<Taken>; 2],
    order: &[usize],
    mut check: impl FnMut(usize, &[Option<Taken>; 2]),
) {
    for &core in order {
        held[core] = match held[core].take() {
            Some(taken) => taken.next(ALL),
            None => executor.take(ALL),
        };
        check(core, held);
    }
}

/// Every order of `n` looks by two cores.
fn orders(n: u32) -> impl Iterator<Item = Vec<usize>> {
    (0..1u32 << n).map(move |order| (0..n).map(|at| (order >> at & 1) as usize).collect())
}

#[test]
fn two_cores_at_one_item_never_undo_each_others_take() {
    for order in orders(4) {
        let (executor, _) = setup();
        let seen = waiting(executor, 3);
        let mut held = [None, None];
        seen.wake();
        let first = order[0];
        looks(executor, &mut held, &order[..1], |_, _| {});
        assert!(held[first].is_some(), "the first look has it");
        looks(executor, &mut held, &[first ^ 1], |_, held| {
            assert!(held[first].is_some() && held[first ^ 1].is_none())
        });
        // Woken again before each look: whichever core looks, one has it after, and never both.
        for &core in &order[1..] {
            seen.wake();
            looks(executor, &mut held, &[core], |_, held| {
                assert_eq!(held.iter().flatten().count(), 1, "{order:?}");
            });
        }
    }
}

/// Both cores at one ready item in the same moment, over and over: one of the two has it, every time.
#[test]
fn two_cores_that_look_at_once_never_both_leave_the_item() {
    let (executor, _) = setup();
    let seen = waiting(executor, 3);
    let steps = [AtomicU32::new(0), AtomicU32::new(0)];
    // Both at the same step, spinning, so their looks fall within nanoseconds of each other.
    let meet = |core: usize| {
        let step = steps[core].fetch_add(1, Ordering::AcqRel) + 1;
        while steps[core ^ 1].load(Ordering::Acquire) < step {
            std::hint::spin_loop();
        }
    };
    let has = AtomicU32::new(0);
    let core = |core| {
        for _ in 0..RACES {
            meet(core);
            if core == 0 {
                has.store(0, Ordering::Relaxed);
                seen.wake();
            }
            meet(core);
            let taken = executor.take(ALL);
            has.fetch_add(taken.is_some() as u32, Ordering::Relaxed);
            meet(core);
            let has = has.load(Ordering::Relaxed);
            meet(core);
            assert_eq!(has, 1);
            assert!(taken.is_none_or(|item| item.next(ALL).is_none()));
        }
    };
    std::thread::scope(|s| {
        s.spawn(|| core(1));
        core(0);
    });
}

#[test]
fn a_wake_during_a_poll_polls_once_more() {
    for order in orders(4) {
        let (executor, asked) = setup();
        let seen = waiting(executor, 0);
        seen.wake();
        let mut held = [executor.take(ALL), None];
        held[0].as_ref().unwrap().poll();
        asked.lock().unwrap().clear();
        // While core 0 is in the poll: its own core finds the bit, so no core is asked for.
        seen.wake();
        seen.wake();
        assert!(asked.lock().unwrap().is_empty());
        assert_eq!(executor.ready(ALL), 0, "nobody may take what runs");
        looks(executor, &mut held, &order, |core, held| {
            held[core].iter().for_each(Taken::poll)
        });
        // Core 0 takes it again as it lets go; until then core 1 finds nothing.
        let expected = if order.contains(&0) { 3 } else { 2 };
        assert_eq!(seen.polls(), expected, "{order:?}");
    }
}

/// An item that ends frees its place, and a wake that comes after polls nothing.
#[test]
fn a_task_that_ends_frees_its_place() {
    #[task(pool_size = 2, shared)]
    async fn ends(seen: Seen) {
        poll_fn(|cx| {
            *seen.waker.lock().unwrap() = Some(cx.waker().clone());
            Poll::Ready(())
        })
        .await
    }
    let (executor, _) = setup();
    let seen = Seen::default();
    executor.spawn(7, ends(seen.clone()).unwrap());
    let taken = executor.take(ALL).unwrap();
    taken.poll();
    seen.wake();
    let late = taken.next(ALL).unwrap();
    late.poll();
    assert!(late.next(ALL).is_none());
    executor.spawn(7, ends(seen).unwrap());
    executor.take(ALL).unwrap().poll();
}

#[test]
#[should_panic = "place 4 is held"]
fn two_tasks_never_share_a_place() {
    let (executor, _) = setup();
    waiting(executor, 4);
    waiting(executor, 4);
}

/// A counter with no atomic in it, which only one poll at a time may touch, on either core.
struct Alone(UnsafeCell<u32>);
unsafe impl Send for Alone {}

/// Rounds of a race: enough on the host, few enough for Miri.
const RACES: u32 = if cfg!(miri) { 200 } else { 200_000 };

#[task(pool_size = 8, shared)]
async fn counts_alone(alone: Alone, inside: Arc<AtomicBool>, total: Arc<AtomicU32>) {
    poll_fn(move |cx| {
        assert!(!inside.swap(true, Ordering::Relaxed), "polled on two cores at once");
        let n = alone.0.get();
        let now = unsafe {
            *n += 1;
            *n
        };
        inside.store(false, Ordering::Relaxed);
        total.store(now, Ordering::Relaxed);
        if now == RACES {
            return Poll::Ready(());
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    })
    .await
}

/// Two threads as the two cores, each letting go and taking until every task has ended.
fn race(executor: &'static SharedExecutor, over: impl Fn() -> bool + Sync) {
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                while !over() {
                    let mut taken = executor.take(ALL);
                    while let Some(item) = taken {
                        item.poll();
                        taken = item.next(ALL);
                    }
                    std::thread::yield_now();
                }
            });
        }
    });
}

#[test]
fn two_takers_never_poll_one_task_at_once() {
    let (executor, _) = setup();
    let totals: Vec<_> = (0..3)
        .map(|place| {
            let total = Arc::new(AtomicU32::new(0));
            let token = counts_alone(Alone(UnsafeCell::new(0)), Arc::default(), total.clone());
            executor.spawn(place, token.unwrap());
            total
        })
        .collect();
    race(executor, || totals.iter().all(|t| t.load(Ordering::Relaxed) == RACES));
}

/// A core that lets go of an item whose wake is owed takes it in the same store: no look from the other core may find it
/// neither ready nor running.
#[test]
fn letting_go_and_taking_are_one_step() {
    let (executor, _) = setup();
    let total = Arc::new(AtomicU32::new(0));
    let token = counts_alone(Alone(UnsafeCell::new(0)), Arc::default(), total.clone());
    executor.spawn(0, token.unwrap());
    let over = || total.load(Ordering::Relaxed) == RACES;
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut taken = executor.take(ALL);
            while let Some(item) = taken {
                item.poll();
                taken = item.next(ALL);
            }
            assert!(over(), "the item was let go with its wake owed");
        });
        while !over() {
            let (word, done) = (executor.word(), over());
            assert!(done || word & (1 | 1 << 16) != 0, "neither ready nor running");
        }
    });
}

/// One task polled by the two cores in turn, its own state written after its wake: the letting go hands it over, and the
/// taking receives it. Only Miri sees it when they do not.
#[test]
fn what_a_poll_wrote_is_there_for_the_next_core() {
    const POLLS: u32 = 50;

    #[task(shared)]
    async fn hands_over(alone: Alone, polls: Arc<AtomicU32>) {
        poll_fn(move |cx| {
            cx.waker().wake_by_ref();
            let n = alone.0.get();
            // SAFETY: one poll at a time.
            let was = unsafe { n.replace(*n + 1) };
            // Orders nothing: only the ready word may.
            assert_eq!(polls.fetch_add(1, Ordering::Relaxed), was);
            Poll::<()>::Pending
        })
        .await
    }

    let (executor, _) = setup();
    let polls = Arc::new(AtomicU32::new(0));
    executor.spawn(0, hands_over(Alone(UnsafeCell::new(0)), polls.clone()).unwrap());
    let core = |core| {
        for turn in (core..POLLS).step_by(2) {
            while polls.load(Ordering::Relaxed) != turn {
                std::hint::spin_loop();
            }
            let taken = loop {
                if let Some(taken) = executor.take(ALL) {
                    break taken;
                }
            };
            taken.poll();
            assert!(taken.next(0).is_none());
        }
    };
    std::thread::scope(|s| {
        s.spawn(|| core(1));
        core(0);
    });
}
