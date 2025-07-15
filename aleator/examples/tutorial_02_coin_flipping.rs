#![allow(
    dead_code,
    clippy::float_cmp,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::indexing_slicing
)]
//! # Tutorial 2: Flipping Coins with Code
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

use aleator::distributions::Bernoulli;
use aleator::inference::forward_sample;
use aleator::program::ProgramError;
use rand::rng;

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
        if value == 1.0 { Self::Heads } else { Self::Tails }
    }

    /// Convert to character for display
    pub const fn to_char(&self) -> char {
        match self {
            Self::Heads => 'H',
            Self::Tails => 'T',
        }
    }
}

/// Results from a series of coin flips
#[derive(Debug, Clone)]
pub struct CoinFlipResults {
    /// The sequence of coin flips
    pub flips: Vec<CoinFlip>,
    /// The theoretical probability of heads
    pub probability: f64,
}

impl CoinFlipResults {
    /// Count the number of heads
    pub fn heads_count(&self) -> usize {
        self.flips.iter().filter(|&flip| *flip == CoinFlip::Heads).count()
    }

    /// Calculate the success rate (proportion of heads)
    pub fn success_rate(&self) -> f64 {
        self.heads_count() as f64 / self.flips.len() as f64
    }

    /// Create a string representation of the flip sequence
    pub fn sequence_string(&self) -> String {
        self.flips.iter().map(CoinFlip::to_char).collect::<String>()
    }

    /// Create a spaced string representation for readability
    pub fn spaced_sequence(&self) -> String {
        self.flips
            .iter()
            .map(|flip| flip.to_char().to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Simulate a fair coin (50% probability of heads)
///
/// # Errors
/// Returns `ProgramError` if sampling fails or if distribution creation fails.
pub fn flip_fair_coin(num_flips: usize) -> Result<CoinFlipResults, ProgramError> {
    flip_biased_coin(num_flips, 0.5)
}

/// Simulate a biased coin with custom probability of heads
///
/// # Errors
/// Returns `ProgramError` if sampling fails or if distribution creation fails.
///
/// # Panics
/// Panics if the Bernoulli distribution cannot be created with the given probability.
pub fn flip_biased_coin(num_flips: usize, heads_probability: f64) -> Result<CoinFlipResults, ProgramError> {
    // Step 1: Create a Bernoulli distribution for the coin
    // The Bernoulli distribution models a coin flip: 1.0 = heads, 0.0 = tails
    let samples = forward_sample(rng(), num_flips, |exec| {
        // Each sample represents one coin flip
        let flip_value = exec.sample("coin_flip", &Bernoulli::new(heads_probability).unwrap())?;
        Ok(flip_value)
    })?;

    // Step 2: Collect all the flip results
    let flips = samples
        .samples
        .into_iter()
        .map(|(value, _trace)| CoinFlip::from_value(value))
        .collect();

    Ok(CoinFlipResults {
        flips,
        probability: heads_probability,
    })
}

/// Demonstrate the law of large numbers
/// As we flip more coins, the success rate should approach the theoretical probability
///
/// # Errors
/// Returns `ProgramError` if any coin flip simulation fails.
pub fn demonstrate_law_of_large_numbers() -> Result<(), ProgramError> {
    println!("=== Demonstrating Law of Large Numbers ===");
    println!("As we flip more coins, the success rate approaches the theoretical probability\n");

    let theoretical_prob = 0.6; // 60% heads
    let sample_sizes = vec![10, 100, 1000, 10000];

    for &size in &sample_sizes {
        let results = flip_biased_coin(size, theoretical_prob)?;
        let success_rate = results.success_rate();
        let difference = (success_rate - theoretical_prob).abs();

        println!("Sample size: {size:>5} | Success rate: {success_rate:.3} | Difference from theory: {difference:.3}");
    }

    println!("\nNotice how the difference gets smaller as sample size increases!");
    Ok(())
}

/// Compare fair vs biased coins
///
/// # Errors
/// Returns `ProgramError` if any coin flip simulation fails.
pub fn compare_fair_vs_biased() -> Result<(), ProgramError> {
    println!("=== Comparing Fair vs Biased Coins ===\n");

    let num_flips = 20;

    // Fair coin
    let fair_results = flip_fair_coin(num_flips)?;
    println!("Fair coin (50% heads): {}", fair_results.spaced_sequence());
    println!(
        "Success rate: {}/{} ({:.1}%)",
        fair_results.heads_count(),
        num_flips,
        fair_results.success_rate() * 100.0
    );

    // Biased coin (75% heads)
    let biased_results = flip_biased_coin(num_flips, 0.75)?;
    println!("\nBiased coin (75% heads): {}", biased_results.spaced_sequence());
    println!(
        "Success rate: {}/{} ({:.1}%)",
        biased_results.heads_count(),
        num_flips,
        biased_results.success_rate() * 100.0
    );

    // Very biased coin (90% heads)
    let very_biased_results = flip_biased_coin(num_flips, 0.9)?;
    println!(
        "\nVery biased coin (90% heads): {}",
        very_biased_results.spaced_sequence()
    );
    println!(
        "Success rate: {}/{} ({:.1}%)",
        very_biased_results.heads_count(),
        num_flips,
        very_biased_results.success_rate() * 100.0
    );

    Ok(())
}

/// Find streaks in coin flip sequences
pub fn analyze_streaks(results: &CoinFlipResults) -> (usize, usize) {
    let mut max_heads_streak = 0;
    let mut max_tails_streak = 0;
    let mut current_heads_streak = 0;
    let mut current_tails_streak = 0;

    for flip in &results.flips {
        match flip {
            CoinFlip::Heads => {
                current_heads_streak += 1;
                current_tails_streak = 0;
                max_heads_streak = max_heads_streak.max(current_heads_streak);
            }
            CoinFlip::Tails => {
                current_tails_streak += 1;
                current_heads_streak = 0;
                max_tails_streak = max_tails_streak.max(current_tails_streak);
            }
        }
    }

    (max_heads_streak, max_tails_streak)
}

/// Main function to run the coin flipping tutorial
///
/// Run this example with: `cargo run --example tutorial_02_coin_flipping`
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_coin_tutorial()?;
    Ok(())
}

/// Tutorial example: Run the coin flipping experiments
///
/// # Errors
/// Returns `ProgramError` if any coin flip simulation fails.
pub fn run_coin_tutorial() -> Result<(), ProgramError> {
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
    println!(
        "Success rate: {}/{} ({:.1}%)\n",
        fair_results.heads_count(),
        fair_results.flips.len(),
        fair_results.success_rate() * 100.0
    );

    // Step 2: Compare different coin types
    compare_fair_vs_biased()?;

    // Step 3: Analyze streaks in a longer sequence
    println!("\n=== Step 3: Analyzing Streaks ===");
    let long_sequence = flip_fair_coin(50)?;
    println!("Long sequence (50 flips):");

    // Print sequence in groups of 10 for readability
    for (i, chunk) in long_sequence.flips.chunks(10).enumerate() {
        let chunk_str: String = chunk.iter().map(CoinFlip::to_char).collect();
        let spaced_chunk = chunk_str.chars().map(|c| c.to_string()).collect::<Vec<_>>().join(" ");
        println!("  {}: {}", i * 10 + 1, spaced_chunk);
    }

    let (max_heads_streak, max_tails_streak) = analyze_streaks(&long_sequence);
    println!("Longest heads streak: {max_heads_streak}");
    println!("Longest tails streak: {max_tails_streak}");

    // Step 4: Demonstrate law of large numbers
    println!();
    demonstrate_law_of_large_numbers()?;

    println!("\n=== Tutorial Complete! ===");
    println!("You have successfully simulated coin flips and analyzed random sequences!");
    println!("Notice how randomness creates patterns, but over many trials, the results approach theory.\n");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_coin_flip_conversion() {
        assert_eq!(CoinFlip::from_value(1.0), CoinFlip::Heads);
        assert_eq!(CoinFlip::from_value(0.0), CoinFlip::Tails);

        assert_eq!(CoinFlip::Heads.to_char(), 'H');
        assert_eq!(CoinFlip::Tails.to_char(), 'T');
    }

    #[test]
    fn test_fair_coin_simulation() {
        let results = flip_fair_coin(100).unwrap();
        assert_eq!(results.flips.len(), 100);
        assert_eq!(results.probability, 0.5);

        // Should have some heads and some tails (very unlikely to be all one or the other)
        let heads_count = results.heads_count();
        assert!(heads_count > 0 && heads_count < 100);
    }

    #[test]
    fn test_biased_coin_simulation() {
        let results = flip_biased_coin(50, 0.8).unwrap();
        assert_eq!(results.flips.len(), 50);
        assert_eq!(results.probability, 0.8);
    }

    #[test]
    fn test_coin_flip_results() {
        let results = CoinFlipResults {
            flips: vec![CoinFlip::Heads, CoinFlip::Tails, CoinFlip::Heads],
            probability: 0.5,
        };

        assert_eq!(results.heads_count(), 2);
        assert_relative_eq!(results.success_rate(), 2.0 / 3.0, epsilon = 1e-6);
        assert_eq!(results.sequence_string(), "HTH");
        assert_eq!(results.spaced_sequence(), "H T H");
    }

    #[test]
    fn test_streak_analysis() {
        let results = CoinFlipResults {
            flips: vec![
                CoinFlip::Heads,
                CoinFlip::Heads,
                CoinFlip::Heads, // 3 heads
                CoinFlip::Tails,
                CoinFlip::Tails, // 2 tails
                CoinFlip::Heads, // 1 head
                CoinFlip::Tails,
                CoinFlip::Tails,
                CoinFlip::Tails,
                CoinFlip::Tails, // 4 tails
            ],
            probability: 0.5,
        };

        let (max_heads_streak, max_tails_streak) = analyze_streaks(&results);
        assert_eq!(max_heads_streak, 3);
        assert_eq!(max_tails_streak, 4);
    }

    #[test]
    fn test_law_of_large_numbers() {
        // With a large sample, biased coin should approach theoretical probability
        let results = flip_biased_coin(5000, 0.7).unwrap();
        let success_rate = results.success_rate();

        // Should be within 5% of theoretical (very high confidence)
        assert_relative_eq!(success_rate, 0.7, epsilon = 0.05);
    }

    #[test]
    fn test_tutorial_runs_without_error() {
        run_coin_tutorial().unwrap();
    }
}
