//! Numerically stable log-probability accumulation.
//!
//! This module provides techniques for accumulating log probabilities
//! from many observations without numerical overflow/underflow.

#![allow(clippy::arithmetic_side_effects)]

/// Numerically stable accumulator for log probabilities.
///
/// Uses the log-sum-exp trick to avoid numerical issues when
/// accumulating many log probabilities.
#[derive(Debug, Clone)]
pub struct StableLogProbAccumulator {
    /// Current sum of log probabilities
    sum: f64,
    /// Maximum log prob seen (for numerical stability)
    max: f64,
    /// Count of values accumulated
    count: usize,
    /// Use Kahan summation for extra precision
    kahan_c: f64,
}

impl StableLogProbAccumulator {
    /// Create a new accumulator.
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            max: f64::NEG_INFINITY,
            count: 0,
            kahan_c: 0.0,
        }
    }

    /// Add a log probability to the accumulator.
    ///
    /// Uses Kahan summation for numerical stability.
    pub fn add(&mut self, log_prob: f64) {
        if !log_prob.is_finite() {
            // Handle non-finite values gracefully
            if log_prob.is_infinite() && log_prob < 0.0 {
                // Negative infinity - extremely unlikely event
                // Add a very small contribution
                self.add_kahan(-1e10);
            }
            // Ignore NaN and positive infinity
            return;
        }

        self.add_kahan(log_prob);
        self.max = self.max.max(log_prob);
        self.count += 1;
    }

    /// Add using Kahan summation for reduced rounding error.
    fn add_kahan(&mut self, value: f64) {
        let y = value - self.kahan_c;
        let t = self.sum + y;
        self.kahan_c = (t - self.sum) - y;
        self.sum = t;
    }

    /// Get the total log probability.
    pub const fn total(&self) -> f64 {
        if self.count == 0 { 0.0 } else { self.sum }
    }

    /// Get the mean log probability (useful for diagnostics).
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }

    /// Reset the accumulator.
    pub fn reset(&mut self) {
        self.sum = 0.0;
        self.max = f64::NEG_INFINITY;
        self.count = 0;
        self.kahan_c = 0.0;
    }
}

impl Default for StableLogProbAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute log(sum(exp(values))) in a numerically stable way.
///
/// Uses the log-sum-exp trick: `log(sum(exp(x_i)))` = max(x) + `log(sum(exp(x_i` - max(x))))
pub fn log_sum_exp(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }

    // Find maximum value
    let max_val = values
        .iter()
        .filter(|x| x.is_finite())
        .fold(f64::NEG_INFINITY, |a, &b| a.max(b));

    if max_val.is_infinite() {
        return max_val;
    }

    // Compute sum(exp(x_i - max))
    let sum_exp: f64 = values
        .iter()
        .filter(|x| x.is_finite())
        .map(|&x| (x - max_val).exp())
        .sum();

    max_val + sum_exp.ln()
}

/// Compute log(a + b) from log(a) and log(b) in a numerically stable way.
pub fn log_add_exp(log_a: f64, log_b: f64) -> f64 {
    match (log_a.is_finite(), log_b.is_finite()) {
        (false, false) => f64::NEG_INFINITY,
        (false, true) => log_b,
        (true, false) => log_a,
        (true, true) => {
            let max_val = log_a.max(log_b);
            let min_val = log_a.min(log_b);

            // Avoid underflow
            if max_val - min_val > 36.0 {
                // exp(min - max) would underflow
                max_val
            } else {
                max_val + (min_val - max_val).exp().ln_1p()
            }
        }
    }
}

/// Compute log(a - b) from log(a) and log(b) in a numerically stable way.
///
/// Requires a > b (i.e., `log_a` > `log_b`).
pub fn log_sub_exp(log_a: f64, log_b: f64) -> f64 {
    if log_a <= log_b {
        f64::NAN // Invalid: can't compute log of negative number
    } else if !log_b.is_finite() {
        log_a
    } else {
        log_a + (1.0 - (log_b - log_a).exp()).ln()
    }
}

/// Batch accumulation with chunking for very large datasets.
///
/// Processes data in chunks to maintain numerical stability.
pub struct ChunkedAccumulator {
    chunk_size: usize,
    chunk_sums: Vec<f64>,
}

impl ChunkedAccumulator {
    /// Create accumulator with specified chunk size.
    pub fn new(chunk_size: usize) -> Self {
        Self {
            chunk_size: chunk_size.max(100), // Minimum chunk size
            chunk_sums: Vec::new(),
        }
    }

    /// Process a large dataset in chunks.
    pub fn accumulate<F>(&mut self, data: &[f64], mut log_prob_fn: F) -> f64
    where
        F: FnMut(f64) -> f64,
    {
        self.chunk_sums.clear();

        for chunk in data.chunks(self.chunk_size) {
            let mut chunk_acc = StableLogProbAccumulator::new();
            for &value in chunk {
                chunk_acc.add(log_prob_fn(value));
            }
            self.chunk_sums.push(chunk_acc.total());
        }

        // Combine chunk sums using stable accumulation
        let mut final_acc = StableLogProbAccumulator::new();
        for &sum in &self.chunk_sums {
            final_acc.add(sum);
        }

        final_acc.total()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stable_accumulator() {
        let mut acc = StableLogProbAccumulator::new();

        // Add some log probabilities
        acc.add(-1.0);
        acc.add(-2.0);
        acc.add(-3.0);

        assert_eq!(acc.count, 3);
        assert!((acc.total() - (-6.0)).abs() < 1e-10);
        assert!((acc.mean() - (-2.0)).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp() {
        let values = vec![-1.0, -2.0, -3.0];
        let result = log_sum_exp(&values);

        // log(exp(-1) + exp(-2) + exp(-3))
        let expected = ((-1.0_f64).exp() + (-2.0_f64).exp() + (-3.0_f64).exp()).ln();

        assert!((result - expected).abs() < 1e-10);
    }

    #[test]
    fn test_log_add_exp() {
        let log_a = 2.0_f64.ln();
        let log_b = 3.0_f64.ln();

        let result = log_add_exp(log_a, log_b);
        let expected = 5.0_f64.ln(); // log(2 + 3) = log(5)

        assert!((result - expected).abs() < 1e-10);
    }

    #[test]
    fn test_chunked_accumulator() {
        let data = vec![1.0; 1000]; // 1000 observations

        let mut acc = ChunkedAccumulator::new(100);
        let result = acc.accumulate(&data, |x| -x * x); // Simple quadratic log prob

        assert!((result - (-1000.0)).abs() < 1e-8);
    }
}
