//! # Aleator Tutorials Runner
//!
//! This example demonstrates how to run all the Aleator tutorials.
//! Run this example with: `cargo run --example run_tutorials`

mod tutorials;

use tutorials::{
    tutorial_01::run_weather_tutorial, tutorial_02::run_coin_tutorial, tutorial_03::run_uncertainty_tutorial,
    tutorial_04::run_predictions_tutorial,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🎲 Welcome to Aleator: Probabilistic Programming Tutorials 🎲\n");
    println!("This series will teach you probabilistic programming through hands-on examples.");
    println!("Each tutorial builds on the previous one, so it's best to work through them in order.\n");

    // Run Tutorial 1
    run_weather_tutorial()?;

    println!("\n{}\n", "=".repeat(60));

    // Run Tutorial 2
    run_coin_tutorial()?;

    println!("\n{}\n", "=".repeat(60));

    // Run Tutorial 3
    run_uncertainty_tutorial()?;

    println!("\n{}\n", "=".repeat(60));

    // Run Tutorial 4
    run_predictions_tutorial()?;

    println!("\n{}", "=".repeat(60));
    println!("🎉 Congratulations! You've completed all Aleator tutorials! 🎉");
    println!("You now have the foundational knowledge to build probabilistic programs.");
    println!("\nNext steps:");
    println!("- Explore the full Aleator API documentation");
    println!("- Try building your own probabilistic models");
    println!("- Experiment with different distributions and inference methods");
    println!("- Check out advanced examples in the repository");

    Ok(())
}
