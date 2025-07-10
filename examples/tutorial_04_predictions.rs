//! # Tutorial 4: Predictions Example
//!
//! Run this example with: `cargo run --example tutorial_04_predictions`

mod tutorials;

use tutorials::tutorial_04::run_predictions_tutorial;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_predictions_tutorial()?;
    Ok(())
}
