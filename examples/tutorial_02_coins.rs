//! # Tutorial 2: Coin Flipping Example
//!
//! Run this example with: `cargo run --example tutorial_02_coins`

mod tutorials;

use tutorials::tutorial_02::run_coin_tutorial;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_coin_tutorial()?;
    Ok(())
}
