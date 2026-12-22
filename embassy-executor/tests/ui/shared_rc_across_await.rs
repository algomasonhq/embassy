#![cfg_attr(feature = "nightly", feature(impl_trait_in_assoc_type))]

use std::rc::Rc;

async fn other() {}

#[embassy_executor::task(shared)]
async fn holds_an_rc() {
    let rc = Rc::new(1);
    other().await;
    println!("{rc}");
}

fn main() {}
