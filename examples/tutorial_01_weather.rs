//! # Tutorial 1: Weather Prediction Example
//!
//! Run this example with: `cargo run --example tutorial_01_weather`

mod tutorials;

use tutorials::tutorial_01::run_weather_tutorial;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_weather_tutorial()?;
    Ok(())
}
