//! Sufficient statistics optimization for exponential family distributions.
//!
//! This module provides O(1) log-probability computation for large datasets
//! when the distribution belongs to the exponential family. Instead of
//! accumulating log probabilities for each observation (O(n)), we compute
//! sufficient statistics once and use them for all gradient evaluations.
//!
//! ## Supported Distributions
//!
//! - Normal: sufficient stats = (sum(x), sum(x²), n)
//! - Bernoulli: sufficient stats = (sum(x), n)
//! - Poisson: sufficient stats = (sum(x), sum(log(x!)), n)
//! - Exponential: sufficient stats = (sum(x), n)
//! - Gamma: sufficient stats = (sum(x), sum(log(x)), n)
//!
//! ## Performance Impact
//!
//! For 1000 observations:
//! - Without sufficient stats: 1000 `log_prob` calls per gradient
//! - With sufficient stats: 1 computation per gradient
//! - Speedup: ~1000x

#![allow(clippy::indexing_slicing)]

use aleator_core::math::log_gamma;
use fxhash::FxHashMap;

/// Sufficient statistics for a collection of observations.
#[derive(Debug, Clone)]
pub enum SufficientStats {
    /// Normal distribution sufficient statistics.
    Normal {
        /// Sum of all observations.
        sum: f64,
        /// Sum of squared observations.
        sum_sq: f64,
        /// Number of observations.
        count: usize,
    },

    /// Bernoulli distribution sufficient statistics.
    Bernoulli {
        /// Number of successful outcomes (1s).
        successes: usize,
        /// Total number of observations.
        count: usize,
    },

    /// Poisson distribution sufficient statistics.
    Poisson {
        /// Sum of all observations.
        sum: f64,
        /// Sum of log factorial of observations.
        sum_log_factorial: f64,
        /// Number of observations.
        count: usize,
    },

    /// Exponential distribution sufficient statistics.
    Exponential {
        /// Sum of all observations.
        sum: f64,
        /// Number of observations.
        count: usize,
    },

    /// Gamma distribution sufficient statistics.
    Gamma {
        /// Sum of all observations.
        sum: f64,
        /// Sum of log observations.
        sum_log: f64,
        /// Number of observations.
        count: usize,
    },

    /// Not an exponential family or not supported
    NotSupported,
}

impl SufficientStats {
    /// Compute sufficient statistics for Normal distribution observations.
    pub fn normal(observations: &[f64]) -> Self {
        let count = observations.len();
        let sum: f64 = observations.iter().sum();
        let sum_sq: f64 = observations.iter().map(|x| x * x).sum();

        Self::Normal { sum, sum_sq, count }
    }

    /// Compute sufficient statistics for Bernoulli observations.
    pub fn bernoulli(observations: &[f64]) -> Self {
        let count = observations.len();
        let successes = observations
            .iter()
            .filter(|&&x| (x - 1.0).abs() <= f64::EPSILON)
            .count();

        Self::Bernoulli { successes, count }
    }

    /// Compute sufficient statistics for Poisson observations.
    pub fn poisson(observations: &[f64]) -> Self {
        let count = observations.len();
        let sum: f64 = observations.iter().sum();
        let sum_log_factorial: f64 = observations.iter().map(|&x| log_factorial(x as usize)).sum();

        Self::Poisson {
            sum,
            sum_log_factorial,
            count,
        }
    }

    /// Compute sufficient statistics for Exponential observations.
    pub fn exponential(observations: &[f64]) -> Self {
        let count = observations.len();
        let sum: f64 = observations.iter().sum();

        Self::Exponential { sum, count }
    }

    /// Compute sufficient statistics for Gamma observations.
    pub fn gamma(observations: &[f64]) -> Self {
        let count = observations.len();
        let sum: f64 = observations.iter().sum();
        let sum_log: f64 = observations.iter().map(|x| x.ln()).sum();

        Self::Gamma { sum, sum_log, count }
    }

    /// Compute log probability using sufficient statistics.
    ///
    /// This is O(1) regardless of the number of observations.
    pub fn log_prob(&self, params: &[f64]) -> Option<f64> {
        match self {
            Self::Normal { sum, sum_sq, count } => {
                // params = [mu, sigma]
                if params.len() != 2 {
                    return None;
                }
                let (mu, sigma) = (params[0], params[1]);

                if sigma <= 0.0 {
                    return Some(f64::NEG_INFINITY);
                }

                // log p(x|μ,σ) = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(x - μ)²
                // Σ(x - μ)² = Σx² - 2μΣx + nμ²
                let n = *count as f64;
                let sum_sq_centered = (n * mu).mul_add(mu, sum_sq - 2.0 * mu * sum);

                Some(
                    (-0.5 * n).mul_add((2.0 * std::f64::consts::PI).ln(), -(n * sigma.ln()))
                        - sum_sq_centered / (2.0 * sigma * sigma),
                )
            }

            Self::Bernoulli { successes, count } => {
                // params = [p]
                if params.len() != 1 {
                    return None;
                }
                let p = params[0];

                if p <= 0.0 || p >= 1.0 {
                    return Some(f64::NEG_INFINITY);
                }

                // log p(x|p) = k * log(p) + (n-k) * log(1-p)
                let k = *successes as f64;
                let n = *count as f64;

                Some(k.mul_add(p.ln(), (n - k) * (1.0 - p).ln()))
            }

            Self::Poisson {
                sum,
                sum_log_factorial,
                count,
            } => {
                // params = [lambda]
                if params.len() != 1 {
                    return None;
                }
                let lambda = params[0];

                if lambda <= 0.0 {
                    return Some(f64::NEG_INFINITY);
                }

                // log p(x|λ) = Σx * log(λ) - n * λ - Σlog(x!)
                let n = *count as f64;

                Some(n.mul_add(-lambda, sum * lambda.ln()) - sum_log_factorial)
            }

            Self::Exponential { sum, count } => {
                // params = [rate]
                if params.len() != 1 {
                    return None;
                }
                let rate = params[0];

                if rate <= 0.0 {
                    return Some(f64::NEG_INFINITY);
                }

                // log p(x|λ) = n * log(λ) - λ * Σx
                let n = *count as f64;

                Some(n.mul_add(rate.ln(), -(rate * sum)))
            }

            Self::Gamma { sum, sum_log, count } => {
                // params = [shape, rate]
                if params.len() != 2 {
                    return None;
                }
                let (shape, rate) = (params[0], params[1]);

                if shape <= 0.0 || rate <= 0.0 {
                    return Some(f64::NEG_INFINITY);
                }

                // log p(x|α,β) = n*α*log(β) - n*log(Γ(α)) + (α-1)*Σlog(x) - β*Σx
                let n = *count as f64;

                Some((n * shape).mul_add(rate.ln(), -(n * log_gamma(shape))) + (shape - 1.0) * sum_log - rate * sum)
            }

            Self::NotSupported => None,
        }
    }
}

/// Cache for sufficient statistics by observation site.
#[derive(Debug, Clone, Default)]
pub struct SufficientStatsCache {
    stats: FxHashMap<String, SufficientStats>,
}

impl SufficientStatsCache {
    /// Create a new empty cache.
    pub fn new() -> Self {
        Self {
            stats: FxHashMap::default(),
        }
    }

    /// Add sufficient statistics for a site.
    pub fn insert(&mut self, site: String, stats: SufficientStats) {
        self.stats.insert(site, stats);
    }

    /// Get sufficient statistics for a site.
    pub fn get(&self, site: &str) -> Option<&SufficientStats> {
        self.stats.get(site)
    }

    /// Clear the cache.
    pub fn clear(&mut self) {
        self.stats.clear();
    }
}

// Helper function for log factorial
fn log_factorial(n: usize) -> f64 {
    if n <= 1 {
        0.0
    } else {
        // Use Stirling's approximation for large n
        if n > 20 {
            let n_f64 = n as f64;
            0.5f64.mul_add(
                (2.0 * std::f64::consts::PI * n_f64).ln(),
                n_f64.mul_add(n_f64.ln(), -n_f64),
            )
        } else {
            // Direct computation for small n
            (2..=n).map(|i| (i as f64).ln()).sum()
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn test_normal_sufficient_stats() {
        let observations = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let stats = SufficientStats::normal(&observations);

        if let SufficientStats::Normal { sum, sum_sq, count } = stats {
            assert_eq!(count, 5);
            assert!((sum - 15.0).abs() < 1e-10);
            assert!((sum_sq - 55.0).abs() < 1e-10);
        } else {
            panic!("Expected Normal stats");
        }
    }

    #[test]
    fn test_bernoulli_sufficient_stats() {
        let observations = vec![1.0, 1.0, 0.0, 1.0, 0.0];
        let stats = SufficientStats::bernoulli(&observations);

        if let SufficientStats::Bernoulli { successes, count } = stats {
            assert_eq!(count, 5);
            assert_eq!(successes, 3);
        } else {
            panic!("Expected Bernoulli stats");
        }
    }

    #[test]
    fn test_normal_log_prob() {
        let observations = vec![1.0f64, 2.0, 3.0];
        let stats = SufficientStats::normal(&observations);

        // Test with mu=2, sigma=1
        let log_prob = stats.log_prob(&[2.0, 1.0]).unwrap();

        // Should match manual calculation
        let expected = 0.5f64.mul_add(
            -2.0,
            (-3.0f64 * 0.5).mul_add((2.0 * std::f64::consts::PI).ln(), -(3.0 * 0.0)),
        ); // sum of squared deviations

        assert!((log_prob - expected).abs() < 1e-10);
    }
}
