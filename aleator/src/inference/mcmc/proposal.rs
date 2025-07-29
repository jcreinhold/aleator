//! MCMC proposal strategies for different distribution types.
//!
//! This module provides a trait-based system for defining how to propose
//! new values during MCMC sampling. Each distribution type can have its
//! own optimal proposal strategy while keeping the logic separate from
//! the distribution implementation itself.

#![allow(clippy::inline_always)]

use aleator_core::distributions::{Distribution, normal};

/// Function type for MCMC proposal generation.
///
/// This is a simple function pointer that can be stored efficiently
/// and called with minimal overhead.
pub type ProposalFn = fn(current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64;

/// Trait for types that can propose new values during MCMC.
///
/// This trait allows distributions to define how they should be
/// proposed from during MCMC sampling without complecting the
/// distribution implementation with MCMC-specific logic.
pub trait MCMCProposal {
    /// Propose a new value given the current value.
    ///
    /// # Arguments
    /// * `current` - The current value of the parameter
    /// * `step_size` - The step size for the proposal (interpretation depends on distribution)
    /// * `rng` - Random number generator
    ///
    /// # Returns
    /// The proposed new value
    fn propose(&self, current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64;

    /// Get a function pointer for this distribution's proposal method.
    ///
    /// This allows storing the proposal function efficiently in the trace
    /// without needing to store the distribution type or parameters.
    fn proposal_fn() -> ProposalFn
    where
        Self: Sized;
}

// Proposal functions as standalone functions for maximum efficiency

/// Normal distribution proposal: Gaussian random walk.
#[inline(always)]
pub fn normal_proposal(current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
    normal(current, step_size).sample(rng)
}

/// Bernoulli distribution proposal: deterministic flip.
#[inline(always)]
pub fn bernoulli_proposal(current: f64, _step_size: f64, _rng: &mut fastrand::Rng) -> f64 {
    1.0 - current
}

/// Beta distribution proposal: Gaussian walk with reflection at boundaries.
#[inline(always)]
pub fn beta_proposal(current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
    let proposed = normal(current, step_size).sample(rng);
    // Reflect at boundaries
    if proposed <= 0.0 {
        (-proposed).min(0.99)
    } else if proposed >= 1.0 {
        (2.0 - proposed).max(0.01)
    } else {
        proposed
    }
}

/// Gamma distribution proposal: Gaussian walk on log scale.
#[inline(always)]
pub fn gamma_proposal(current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
    // Work on log scale for better mixing
    let log_current = current.ln();
    let log_proposed = normal(log_current, step_size).sample(rng);
    log_proposed.exp()
}

/// Uniform distribution proposal: simple Gaussian walk (bounds unknown).
#[inline(always)]
pub fn uniform_proposal(current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
    // For uniform without bounds, use simple Gaussian walk
    normal(current, step_size).sample(rng)
}

/// Categorical distribution proposal: uniform random selection.
#[inline(always)]
pub fn categorical_proposal(_current: f64, _step_size: f64, rng: &mut fastrand::Rng) -> f64 {
    // Without knowing the number of categories, sample from unit interval
    rng.f64()
}

// Normal distribution: Gaussian random walk
impl MCMCProposal for aleator_core::distributions::Normal {
    #[inline(always)]
    fn propose(&self, current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
        normal_proposal(current, step_size, rng)
    }

    #[inline(always)]
    fn proposal_fn() -> ProposalFn {
        normal_proposal
    }
}

// Bernoulli: Deterministic flip
impl MCMCProposal for aleator_core::distributions::Bernoulli {
    #[inline(always)]
    fn propose(&self, current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
        bernoulli_proposal(current, step_size, rng)
    }

    #[inline(always)]
    fn proposal_fn() -> ProposalFn {
        bernoulli_proposal
    }
}

// Beta: Gaussian walk with boundary handling
impl MCMCProposal for aleator_core::distributions::Beta {
    #[inline(always)]
    fn propose(&self, current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
        beta_proposal(current, step_size, rng)
    }

    #[inline(always)]
    fn proposal_fn() -> ProposalFn {
        beta_proposal
    }
}

// Gamma: Gaussian walk on log scale
impl MCMCProposal for aleator_core::distributions::Gamma {
    #[inline(always)]
    fn propose(&self, current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
        gamma_proposal(current, step_size, rng)
    }

    #[inline(always)]
    fn proposal_fn() -> ProposalFn {
        gamma_proposal
    }
}

// Uniform: Gaussian walk with boundary handling
impl MCMCProposal for aleator_core::distributions::Uniform {
    #[inline(always)]
    fn propose(&self, current: f64, step_size: f64, rng: &mut fastrand::Rng) -> f64 {
        // Scale step size relative to the range
        let range = self.max() - self.min();
        let scaled_step = step_size * range;

        // Gaussian walk
        let proposed = normal(current, scaled_step).sample(rng);

        // Reflect at boundaries
        let mut result = proposed;
        while result < self.min() || result > self.max() {
            if result < self.min() {
                result = 2.0f64.mul_add(self.min(), -result);
            } else {
                result = 2.0f64.mul_add(self.max(), -result);
            }
        }
        result
    }

    #[inline(always)]
    fn proposal_fn() -> ProposalFn {
        // For uniform, we need bounds but don't have them in the static function
        // So we use the simple Gaussian walk
        uniform_proposal
    }
}

// Categorical: Random selection
impl MCMCProposal for aleator_core::distributions::Categorical {
    #[inline(always)]
    fn propose(&self, _current: f64, _step_size: f64, rng: &mut fastrand::Rng) -> f64 {
        // For categorical, just sample a new category uniformly
        (rng.f64() * self.num_categories() as f64).floor()
    }

    #[inline(always)]
    fn proposal_fn() -> ProposalFn {
        categorical_proposal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::distributions::{bernoulli, beta, gamma, uniform};
    use aleator_core::sampling::new_rng_seeded;

    #[test]
    fn test_bernoulli_proposal() {
        let dist = bernoulli(0.5);
        let mut rng = new_rng_seeded(42);

        // Should flip deterministically
        assert!((dist.propose(0.0, 0.1, &mut rng) - 1.0).abs() < f64::EPSILON);
        assert!((dist.propose(1.0, 0.1, &mut rng) - 0.0).abs() < f64::EPSILON);
        assert!((dist.propose(0.0, 0.1, &mut rng) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_beta_proposal_boundaries() {
        let dist = beta(2.0, 2.0);
        let mut rng = new_rng_seeded(42);

        // Test many proposals stay in bounds
        for _ in 0..100 {
            let current = 0.5;
            let proposed = dist.propose(current, 0.3, &mut rng);
            assert!(
                proposed > 0.0 && proposed < 1.0,
                "Beta proposal out of bounds: {proposed}"
            );
        }

        // Test boundary reflection
        let near_zero = 0.001;
        let near_one = 0.999;
        for _ in 0..50 {
            let p1 = dist.propose(near_zero, 0.1, &mut rng);
            let p2 = dist.propose(near_one, 0.1, &mut rng);
            assert!(p1 > 0.0 && p1 < 1.0);
            assert!(p2 > 0.0 && p2 < 1.0);
        }
    }

    #[test]
    fn test_gamma_proposal_positive() {
        let dist = gamma(2.0, 1.0);
        let mut rng = new_rng_seeded(42);

        // All proposals should be positive
        for _ in 0..100 {
            let current = 2.0;
            let proposed = dist.propose(current, 0.3, &mut rng);
            assert!(proposed > 0.0, "Gamma proposal not positive: {proposed}");
        }
    }

    #[test]
    fn test_uniform_proposal_bounds() {
        let dist = uniform(5.0, 10.0);
        let mut rng = new_rng_seeded(42);

        // All proposals should be in bounds
        for _ in 0..100 {
            let current = 7.5;
            let proposed = dist.propose(current, 0.2, &mut rng);
            assert!(
                (5.0..=10.0).contains(&proposed),
                "Uniform proposal out of bounds: {proposed}"
            );
        }
    }
}
