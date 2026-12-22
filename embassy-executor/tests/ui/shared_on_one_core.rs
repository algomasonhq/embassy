#![cfg_attr(feature = "nightly", feature(impl_trait_in_assoc_type))]

use embassy_executor::raw::SharedExecutor;

#[embassy_executor::task]
async fn of_one_core() {}

fn spawns(executor: &'static SharedExecutor) {
    executor.spawn(0, of_one_core().unwrap());
}

fn main() {}
