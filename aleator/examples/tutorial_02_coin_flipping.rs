//! # Tutorial 2: Flipping Coins with Code
#![allow(
    clippy::cast_precision_loss,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]
//!
//! In this tutorial, we will simulate coin flips and analyze the results to understand
//! how probability works in practice. By the end, you'll have programs that can simulate
//! fair coins, biased coins, and analyze patterns in random sequences.
//!
//! ## What you'll build
//!
//! Coin flipping simulations that:
//! - Simulate fair and biased coin flips
//! - Generate sequences of heads and tails
//! - Calculate success rates and compare to theoretical probabilities
//! - Demonstrate the law of large numbers
//!
//! ## Expected Final Output
//! ```text
//! Fair coin (10 flips): H T H H T T H T T H
//! Success rate: 6/10 (60.0%)
//!
//! Biased coin 75% heads (1000 flips): Success rate: 748/1000 (74.8%)
//! ```

use aleator::bernoulli;
use aleator::context::Context;
use aleator::inference::{InferenceConfig, InferenceError, infer};
use aleator::scalar::{Scalar, SimpleScalar};

/// Represents the outcome of a coin flip
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoinFlip {
    /// Heads outcome
    Heads,
    /// Tails outcome
    Tails,
}

impl CoinFlip {
    /// Convert from f64 value (1.0 = Heads, 0.0 = Tails)
    pub fn from_value(value: f64) -> Self {
        if value > 0.5 { Self::Heads } else { Self::Tails }
    }

    /// Convert to character for display
    pub const fn to_char(&self) -> char {
        match self {
            Self::Heads => 'H',
            Self::Tails => 'T',
        }
    }

    /// Check if this is a heads flip
    pub const fn is_heads(&self) -> bool {
        matches!(self, Self::Heads)
    }
}

/// Results from a coin flipping experiment
#[derive(Debug, Clone)]
pub struct CoinFlipResults {
    /// The sequence of flips
    pub flips: Vec<CoinFlip>,
    /// The probability of heads for this coin
    pub probability: f64,
}

impl CoinFlipResults {
    /// Count the number of heads
    pub fn heads_count(&self) -> usize {
        self.flips.iter().filter(|f| f.is_heads()).count()
    }

    /// Calculate the success rate (proportion of heads)
    pub fn success_rate(&self) -> f64 {
        if self.flips.is_empty() {
            0.0
        } else {
            self.heads_count() as f64 / self.flips.len() as f64
        }
    }

    /// Create a spaced string representation of the flip sequence
    pub fn spaced_sequence(&self) -> String {
        self.flips
            .iter()
            .map(|f| f.to_char().to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Simulate a fair coin (50% probability of heads)
///
/// # Errors
/// Returns `InferenceError` if sampling fails or if distribution creation fails.
pub fn flip_fair_coin(num_flips: usize) -> Result<CoinFlipResults, InferenceError> {
    flip_biased_coin(num_flips, 0.5)
}

/// Simulate a biased coin with custom probability of heads
///
/// # Errors
/// Returns `InferenceError` if sampling fails or if distribution creation fails.
///
/// # Panics
/// Panics if the Bernoulli distribution cannot be created with the given probability.
pub fn flip_biased_coin(num_flips: usize, heads_probability: f64) -> Result<CoinFlipResults, InferenceError> {
    // Step 1: Create a Bernoulli distribution for the coin
    // The Bernoulli distribution models a coin flip: 1.0 = heads, 0.0 = tails
    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            // Each sample represents one coin flip
            let flip_value = ctx.sample("coin_flip", &bernoulli(heads_probability))?;
            Ok(CoinFlip::from_value(flip_value.to_f64()))
        },
        InferenceConfig::new(num_flips),
    )?;

    // Step 2: Collect all the flip results
    let flips = result.samples;

    Ok(CoinFlipResults {
        flips,
        probability: heads_probability,
    })
}

/// Demonstrate the law of large numbers
/// As we flip more coins, the success rate should approach the theoretical probability
///
/// # Errors
/// Returns `InferenceError` if any coin flip simulation fails.
pub fn demonstrate_law_of_large_numbers() -> Result<(), InferenceError> {
    println!("=== Demonstrating Law of Large Numbers ===");
    println!("As we flip more coins, the success rate approaches the theoretical probability\n");

    let theoretical_prob = 0.6; // 60% heads
    let sample_sizes = [10, 100, 1000, 10000];

    for &n in &sample_sizes {
        let results = flip_biased_coin(n, theoretical_prob)?;
        let success_rate = results.success_rate();
        let error = (success_rate - theoretical_prob).abs();

        println!("Flips: {n:5} | Success rate: {success_rate:.3} | Error: {error:.3}");
    }

    println!("\nNotice how the error generally decreases as we flip more coins!");
    Ok(())
}

/// Compare fair vs biased coins
///
/// # Errors
/// Returns `InferenceError` if any coin flip simulation fails.
pub fn compare_fair_vs_biased() -> Result<(), InferenceError> {
    println!("=== Comparing Fair vs Biased Coins ===\n");

    // Fair coin
    let fair_results = flip_fair_coin(20)?;
    println!("Fair coin (20 flips):");
    println!("  Sequence: {}", fair_results.spaced_sequence());
    println!(
        "  Heads: {}/{} ({:.1}%)",
        fair_results.heads_count(),
        fair_results.flips.len(),
        fair_results.success_rate() * 100.0
    );

    println!();

    // Biased coin
    let biased_results = flip_biased_coin(20, 0.75)?;
    println!("Biased coin (75% heads, 20 flips):");
    println!("  Sequence: {}", biased_results.spaced_sequence());
    println!(
        "  Heads: {}/{} ({:.1}%)",
        biased_results.heads_count(),
        biased_results.flips.len(),
        biased_results.success_rate() * 100.0
    );

    Ok(())
}

/// Analyze runs of consecutive outcomes
///
/// A "run" is a sequence of consecutive identical outcomes (e.g., HHH or TT)
///
/// # Errors
/// Returns an error if the input results have no flips.
pub fn analyze_runs(results: &CoinFlipResults) -> Result<(), InferenceError> {
    if results.flips.is_empty() {
        return Err(InferenceError::Algorithm("No flips to analyze".to_string()));
    }

    println!("=== Run Analysis ===");
    println!("Looking for consecutive sequences of the same outcome\n");

    let mut runs = Vec::new();
    let mut current_run = 1;
    let mut current_flip = &results.flips[0];

    for flip in &results.flips[1..] {
        if flip == current_flip {
            current_run += 1;
        } else {
            runs.push((current_flip.clone(), current_run));
            current_run = 1;
            current_flip = flip;
        }
    }
    runs.push((current_flip.clone(), current_run));

    // Find longest run
    let longest_run = runs.iter().map(|(_, len)| *len).max().unwrap_or(0);

    println!("Total runs: {}", runs.len());
    println!("Longest run: {longest_run} consecutive flips");

    // Show all runs of length 3 or more
    let long_runs: Vec<_> = runs.iter().filter(|(_, len)| *len >= 3).collect();
    if !long_runs.is_empty() {
        println!("\nRuns of 3+ flips:");
        for (flip, len) in long_runs {
            println!("  {} × {}", flip.to_char(), len);
        }
    }

    Ok(())
}

/// Tutorial example: Run the coin flipping experiments
///
/// # Errors
/// Returns `InferenceError` if any coin flip simulation fails.
pub fn run_coin_tutorial() -> Result<(), InferenceError> {
    println!("=== Tutorial 2: Flipping Coins with Code ===\n");

    // Step 1: Simple coin flips
    println!("Step 1: Basic coin flipping");
    let fair_results = flip_fair_coin(10)?;
    println!("Fair coin (10 flips): {}", fair_results.spaced_sequence());
    println!(
        "Heads: {}, Tails: {}",
        fair_results.heads_count(),
        fair_results.flips.len() - fair_results.heads_count()
    );
    println!();

    // Step 2: Biased coin
    println!("Step 2: Biased coin");
    let biased_results = flip_biased_coin(100, 0.75)?;
    println!(
        "Biased coin (75% heads, 100 flips): Success rate: {}/{} ({:.1}%)",
        biased_results.heads_count(),
        biased_results.flips.len(),
        biased_results.success_rate() * 100.0
    );
    println!();

    // Step 3: Law of large numbers
    println!("Step 3: Demonstrating the law of large numbers");
    demonstrate_law_of_large_numbers()?;
    println!();

    // Step 4: Compare fair vs biased
    println!("Step 4: Compare different coins");
    compare_fair_vs_biased()?;
    println!();

    // Step 5: Analyze runs
    println!("Step 5: Analyze patterns in sequences");
    let sequence_results = flip_fair_coin(50)?;
    analyze_runs(&sequence_results)?;

    println!("\n=== Tutorial Complete! ===");
    println!("You've learned how to:");
    println!("- Simulate coin flips using Bernoulli distributions");
    println!("- Calculate and compare success rates");
    println!("- Demonstrate the law of large numbers");
    println!("- Analyze patterns in random sequences");
    println!("\nTry modifying the probabilities and sample sizes to see different behaviors!");

    Ok(())
}

/// Main function to run the tutorial
///
/// Run this example with: `cargo run --example tutorial_02_coin_flipping`
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_coin_tutorial()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_coin_flip_from_value() {
        assert_eq!(CoinFlip::from_value(0.0), CoinFlip::Tails);
        assert_eq!(CoinFlip::from_value(0.49), CoinFlip::Tails);
        assert_eq!(CoinFlip::from_value(0.51), CoinFlip::Heads);
        assert_eq!(CoinFlip::from_value(1.0), CoinFlip::Heads);
    }

    #[test]
    fn test_coin_flip_results() {
        let results = CoinFlipResults {
            flips: vec![
                CoinFlip::Heads,
                CoinFlip::Heads,
                CoinFlip::Tails,
                CoinFlip::Heads,
                CoinFlip::Tails,
            ],
            probability: 0.5,
        };

        assert_eq!(results.heads_count(), 3);
        assert_relative_eq!(results.success_rate(), 0.6);
        assert_eq!(results.spaced_sequence(), "H H T H T");
    }

    #[test]
    fn test_fair_coin_generation() {
        let results = flip_fair_coin(10).unwrap();
        assert_eq!(results.flips.len(), 10);
        assert_relative_eq!(results.probability, 0.5);
    }

    #[test]
    fn test_biased_coin_generation() {
        let results = flip_biased_coin(50, 0.8).unwrap();
        assert_eq!(results.flips.len(), 50);
        assert_relative_eq!(results.probability, 0.8);

        // With 80% heads probability, we expect mostly heads
        // (though with only 50 flips there's still some variability)
        let heads_rate = results.success_rate();
        assert!(heads_rate > 0.5); // Should be more heads than tails
    }

    #[test]
    fn test_run_analysis_error() {
        let empty_results = CoinFlipResults {
            flips: vec![],
            probability: 0.5,
        };

        let result = analyze_runs(&empty_results);
        assert!(result.is_err());
    }

    #[test]
    fn test_tutorial_runs_without_error() {
        // Just ensure the tutorial doesn't panic
        run_coin_tutorial().unwrap();
    }
}
