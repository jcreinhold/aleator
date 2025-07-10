//! # Tutorial 3: Uncertainty Modeling Example
//!
//! Run this example with: `cargo run --example tutorial_03_uncertainty`

mod tutorials;

use tutorials::tutorial_03::run_uncertainty_tutorial;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_uncertainty_tutorial()?;
    Ok(())
}
