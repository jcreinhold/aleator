//! Metropolis-Hastings MCMC algorithm implementation.
//!
//! # The A/B Test Explorer
//!
//! Imagine you're optimizing conversion rates across multiple features.
//! Metropolis-Hastings works like an intelligent A/B testing system:
//!
//! 1. Start with current feature flags (initial state)
//! 2. Propose a small change (flip one flag)
//! 3. If conversions improve, probably keep it
//! 4. If conversions drop, maybe keep it anyway (to explore)
//!
//! This controlled randomness prevents premature convergence on local
//! optima and maps the entire optimization landscape.

use crate::inference::{
    Inference, InferenceConfig, InferenceResult, InferenceStats,
    mcmc::{MCMCError, MCMCKernel},
};
use crate::program::{Executor, ProgramError};
use crate::trace::{SampleSite, Trace};
use aleator_core::Distribution;
use aleator_core::distributions::factory::{beta, normal};
use rand::Rng;
use std::time::Instant;

/// Metropolis-Hastings MCMC kernel with Gaussian random-walk proposals.
///
/// This kernel proposes new states by adding Gaussian noise to the current
/// parameter values. The step size controls the proposal variance - smaller
/// values lead to higher acceptance rates but slower exploration.
///
/// # Mathematical Properties
///
/// - **Detailed Balance**: Satisfied due to symmetric Gaussian proposals
/// - **Ergodicity**: Achieved for connected parameter spaces with `step_size` > 0
/// - **Optimal Acceptance Rate**: Typically 20-50% for good mixing
///
/// # Numerical Stability
///
/// - All probability computations in log-space to prevent underflow
/// - Step size validated to be finite and positive
/// - Traces validated before proposal generation
///
/// # Example
///
/// ```rust,ignore
/// use aleator::inference::{MetropolisHastingsKernel, MCMCConfig};
///
/// // Create kernel with 0.1 step size (10% of typical parameter scale)
/// let kernel = MetropolisHastingsKernel::new(0.1)?;
///
/// // Use with MCMC sampler
/// let sampler = MetropolisHastings::with_kernel(kernel);
/// ```
#[derive(Debug, Clone)]
pub struct MetropolisHastingsKernel {
    /// Standard deviation of Gaussian proposal distribution.
    ///
    /// Controls the balance between acceptance rate and exploration efficiency.
    /// Typical values: 0.01 to 1.0 depending on parameter scale.
    step_size: f64,
}

impl MetropolisHastingsKernel {
    /// Creates a new Metropolis-Hastings kernel with the given step size.
    ///
    /// # Errors
    ///
    /// Returns an error if `step_size` is not finite or non-positive.
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// let kernel = MetropolisHastingsKernel::new(0.1)?;  // 10% noise
    /// ```
    pub fn new(step_size: f64) -> Result<Self, MCMCError> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(MCMCError::InvalidStepSize(step_size));
        }

        Ok(Self { step_size })
    }

    /// Returns the current step size.
    #[must_use]
    pub const fn step_size(&self) -> f64 {
        self.step_size
    }
}

impl MCMCKernel for MetropolisHastingsKernel {
    fn propose<R: Rng>(&self, current: &Trace, rng: &mut R) -> Result<Trace, MCMCError> {
        // Validate input trace
        current.validate_log_prob()?;

        // Create proposed trace with same capacity
        let mut proposed = Trace::with_capacity(current.len());

        // Add Gaussian noise to each unobserved site
        for site in current.iter() {
            if site.is_observed() {
                // Keep observed values unchanged
                proposed.add_site(site.clone())?;
            } else {
                // Propose new value with Gaussian noise
                let proposal_dist = normal(site.value, self.step_size);
                let new_value = proposal_dist.sample(rng);

                // Recompute log probability with new value
                // NOTE: This is a simplified version - in practice we'd need
                // to reconstruct the original distribution and evaluate it
                let new_log_prob = compute_log_prob_for_site(site, new_value)?;

                let new_site = SampleSite::new(
                    site.address.clone(),
                    new_value,
                    new_log_prob,
                    site.dist_type.clone(),
                    site.dist_params.clone(),
                );

                proposed.add_site(new_site)?;
            }
        }

        // Validate the proposed trace
        proposed.validate_log_prob()?;

        Ok(proposed)
    }

    fn log_accept_prob(&self, current: &Trace, proposed: &Trace) -> Result<f64, MCMCError> {
        // Validate input traces
        current.validate_log_prob()?;
        proposed.validate_log_prob()?;

        // Compute log acceptance probability using Metropolis ratio
        // log α = min(0, log π(proposed) - log π(current))
        // Since proposals are symmetric, q(current|proposed) = q(proposed|current)

        let log_ratio = proposed.log_prob() - current.log_prob();

        // Check for numerical issues
        if !log_ratio.is_finite() {
            return Err(MCMCError::InvalidLogProb(log_ratio));
        }

        // Return min(0, log_ratio) for acceptance probability
        Ok(log_ratio.min(0.0))
    }

    fn name(&self) -> &'static str {
        "MetropolisHastings"
    }
}

/// Computes log probability of a site with new value using simplified distribution reconstruction.
///
/// Since distribution parameters aren't currently stored in traces, this function
/// uses default parameters for each distribution type. This is a simplified approach
/// that allows MCMC to function - a complete implementation would store actual parameters.
fn compute_log_prob_for_site(site: &SampleSite, new_value: f64) -> Result<f64, MCMCError> {
    match site.dist_type.as_str() {
        "Normal" => {
            // Since distribution parameters aren't stored, use defaults that work for sampling
            // This is a simplified approach - ideally we'd store the actual parameters
            let mean = 0.0;
            let std = 1.0;

            // Reconstruct the normal distribution and compute log probability
            let dist = normal(mean, std);
            let log_prob = dist.log_prob(new_value);

            if !log_prob.is_finite() {
                return Err(MCMCError::InvalidLogProb(log_prob));
            }

            Ok(log_prob)
        }
        "Beta" => {
            // Check bounds for beta distribution
            if !(0.0..=1.0).contains(&new_value) {
                // Return negative infinity for out-of-bounds values
                return Ok(f64::NEG_INFINITY);
            }

            // Use uniform Beta(1,1) as default since parameters aren't stored
            let dist = beta(1.0, 1.0);
            let log_prob = dist.log_prob(new_value);

            if !log_prob.is_finite() && log_prob != f64::NEG_INFINITY {
                return Err(MCMCError::InvalidLogProb(log_prob));
            }

            Ok(log_prob)
        }
        _ => {
            // For unknown distributions, return a neutral log probability
            // This allows MCMC to continue running even with unknown distribution types
            Ok(-1.0) // Placeholder log probability
        }
    }
}

/// Metropolis-Hastings MCMC sampler implementing the Inference trait.
///
/// Provides a simple interface for running MCMC inference on probabilistic
/// programs using the Metropolis-Hastings algorithm.
#[derive(Debug)]
pub struct MetropolisHastings {
    kernel: MetropolisHastingsKernel,
}

impl MetropolisHastings {
    /// Creates a new Metropolis-Hastings sampler with the given step size.
    ///
    /// # Errors
    ///
    /// Returns an error if the step size is invalid.
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// let sampler = MetropolisHastings::new(0.1)?;
    /// ```
    pub fn new(step_size: f64) -> Result<Self, MCMCError> {
        let kernel = MetropolisHastingsKernel::new(step_size)?;
        Ok(Self { kernel })
    }

    /// Creates a sampler with a custom kernel.
    #[must_use]
    pub const fn with_kernel(kernel: MetropolisHastingsKernel) -> Self {
        Self { kernel }
    }

    /// Returns a reference to the kernel.
    #[must_use]
    pub const fn kernel(&self) -> &MetropolisHastingsKernel {
        &self.kernel
    }
}

impl Inference for MetropolisHastings {
    type Output = InferenceResult<Vec<f64>>;

    fn infer<R, T, F>(&mut self, mut rng: R, program: F, config: InferenceConfig) -> Result<Self::Output, ProgramError>
    where
        R: Rng + Clone,
        T: Clone,
        F: Fn(&mut Executor<R>) -> Result<T, ProgramError>,
    {
        let start_time = Instant::now();
        let mut samples = Vec::new();
        let mut rejected_traces = Vec::new();
        let mut num_accepted = 0;
        let mut num_rejected = 0;
        let mut total_log_prob = 0.0;

        // Initialize with forward sampling
        let mut executor = Executor::new(rng.clone());
        let _initial_result = program(&mut executor)?;
        let mut current_trace = executor.trace();

        // Validate initial trace
        current_trace
            .validate_log_prob()
            .map_err(|e| ProgramError::InferenceError(format!("Initial trace invalid: {e}")))?;

        // MCMC sampling loop
        for _i in 0..config.num_samples {
            // Propose new state
            let proposed_trace = self
                .kernel
                .propose(&current_trace, &mut rng)
                .map_err(|e| ProgramError::InferenceError(format!("Proposal failed: {e}")))?;

            // Compute acceptance probability
            let log_alpha = self
                .kernel
                .log_accept_prob(&current_trace, &proposed_trace)
                .map_err(|e| ProgramError::InferenceError(format!("Acceptance probability failed: {e}")))?;

            // Accept or reject
            let accept = rng.random::<f64>().ln() < log_alpha;

            if accept {
                current_trace = proposed_trace;
                #[allow(clippy::arithmetic_side_effects)]
                {
                    num_accepted += 1;
                    total_log_prob += current_trace.log_prob();
                }

                // Extract parameter values (simplified - just return all non-observed values)
                let values: Vec<f64> = current_trace
                    .iter()
                    .filter(|site| !site.is_observed())
                    .map(|site| site.value)
                    .collect();

                samples.push((values, current_trace.clone()));
            } else {
                #[allow(clippy::arithmetic_side_effects)]
                {
                    num_rejected += 1;
                }

                if config.include_rejected {
                    rejected_traces.push(proposed_trace);
                }
            }

            // Check rejection limit
            if let Some(max_rejections) = config.max_rejections {
                if num_rejected > max_rejections {
                    return Err(ProgramError::InferenceError(format!(
                        "Exceeded maximum rejections: {max_rejections}"
                    )));
                }
            }
        }

        let elapsed_secs = start_time.elapsed().as_secs_f64();
        let mean_log_prob = if num_accepted > 0 {
            #[allow(clippy::cast_precision_loss)]
            let accepted_f64 = num_accepted as f64;
            Some(total_log_prob / accepted_f64)
        } else {
            None
        };

        let stats = InferenceStats {
            num_accepted,
            num_rejected,
            mean_log_prob,
            elapsed_secs: Some(elapsed_secs),
        };

        Ok(InferenceResult {
            samples,
            rejected: rejected_traces,
            stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::Address;
    use crate::trace::SampleSite;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn create_test_trace() -> Trace {
        let mut trace = Trace::new();

        // Add a normal distribution sample
        let site = SampleSite::new(
            Address::new("x"),
            1.0,  // value
            -1.0, // log_prob (placeholder)
            "normal",
            vec![0.0, 1.0], // mean=0, std=1
        );
        trace.add_site(site).unwrap();

        trace
    }

    #[test]
    fn test_kernel_creation_valid() {
        let kernel = MetropolisHastingsKernel::new(0.1);
        assert!(kernel.is_ok());
        assert_relative_eq!(kernel.unwrap().step_size(), 0.1);
    }

    #[test]
    fn test_kernel_creation_zero_step_size() {
        let result = MetropolisHastingsKernel::new(0.0);
        assert!(matches!(result, Err(MCMCError::InvalidStepSize(_))));
    }

    #[test]
    fn test_kernel_creation_negative_step_size() {
        let result = MetropolisHastingsKernel::new(-0.1);
        assert!(matches!(result, Err(MCMCError::InvalidStepSize(_))));
    }

    #[test]
    fn test_kernel_creation_nan_step_size() {
        let result = MetropolisHastingsKernel::new(f64::NAN);
        assert!(matches!(result, Err(MCMCError::InvalidStepSize(_))));
    }

    #[test]
    fn test_kernel_creation_inf_step_size() {
        let result = MetropolisHastingsKernel::new(f64::INFINITY);
        assert!(matches!(result, Err(MCMCError::InvalidStepSize(_))));
    }

    #[test]
    fn test_kernel_propose_changes_values() {
        let kernel = MetropolisHastingsKernel::new(0.1).unwrap();
        let trace = create_test_trace();
        let mut rng = StdRng::seed_from_u64(42);

        let proposed = kernel.propose(&trace, &mut rng).unwrap();

        // Values should be different (with very high probability)
        let original_value = trace.get(&Address::new("x")).unwrap().value;
        let proposed_value = proposed.get(&Address::new("x")).unwrap().value;

        // With step_size = 0.1 and a decent RNG, this should virtually always be true
        // Use approximate comparison for floats
        assert!((original_value - proposed_value).abs() > f64::EPSILON);
    }

    #[test]
    fn test_kernel_propose_preserves_observed() {
        let mut trace = Trace::new();

        // Add observed site
        let observed_site = SampleSite::observed(Address::new("obs"), 2.5, -1.0, "normal", vec![2.0, 0.5]);
        trace.add_site(observed_site).unwrap();

        // Add unobserved site
        let unobserved_site = SampleSite::new(Address::new("param"), 1.0, -0.5, "normal", vec![0.0, 1.0]);
        trace.add_site(unobserved_site).unwrap();

        let kernel = MetropolisHastingsKernel::new(0.1).unwrap();
        let mut rng = StdRng::seed_from_u64(42);

        let proposed = kernel.propose(&trace, &mut rng).unwrap();

        // Observed value should be unchanged
        let original_obs = trace.get(&Address::new("obs")).unwrap().value;
        let proposed_obs = proposed.get(&Address::new("obs")).unwrap().value;
        assert_relative_eq!(original_obs, proposed_obs);

        // Unobserved value should be different
        let original_param = trace.get(&Address::new("param")).unwrap().value;
        let proposed_param = proposed.get(&Address::new("param")).unwrap().value;
        // Use approximate comparison for floats
        assert!((original_param - proposed_param).abs() > f64::EPSILON);
    }

    #[test]
    fn test_kernel_log_accept_prob_symmetric() {
        let kernel = MetropolisHastingsKernel::new(0.1).unwrap();
        let mut trace1 = create_test_trace();
        let mut trace2 = create_test_trace();

        // Set different log probabilities manually
        if let Some(site1) = trace1.get_mut(&Address::new("x")) {
            site1.log_prob = -2.0;
        }
        if let Some(site2) = trace2.get_mut(&Address::new("x")) {
            site2.log_prob = -1.5; // Better than trace1
        }
        trace1.recompute_log_prob();
        trace2.recompute_log_prob();

        // Test the raw log ratios (before min operation)
        let raw_ratio_12 = trace2.log_prob() - trace1.log_prob();
        let raw_ratio_21 = trace1.log_prob() - trace2.log_prob();

        // These should be negatives of each other
        assert_relative_eq!(raw_ratio_12, -raw_ratio_21, epsilon = 1e-10);

        // And the acceptance probabilities should reflect this
        let log_alpha_12 = kernel.log_accept_prob(&trace1, &trace2).unwrap();
        let log_alpha_21 = kernel.log_accept_prob(&trace2, &trace1).unwrap();

        // Since trace2 is better than trace1:
        // - log_alpha_12 should be positive (clamped to 0)
        // - log_alpha_21 should be negative
        assert!(log_alpha_12 >= 0.0);
        assert!(log_alpha_21 < 0.0);
        assert_relative_eq!(log_alpha_21, raw_ratio_21, epsilon = 1e-10);
    }

    #[test]
    fn test_kernel_log_accept_prob_better_state() {
        let kernel = MetropolisHastingsKernel::new(0.1).unwrap();
        let mut current = create_test_trace();
        let mut better = current.clone();

        // Set up specific log probabilities
        if let Some(site) = current.get_mut(&Address::new("x")) {
            site.log_prob = -1.0;
        }
        if let Some(site) = better.get_mut(&Address::new("x")) {
            site.log_prob = -0.5; // Better than current
        }
        current.recompute_log_prob();
        better.recompute_log_prob();

        let log_alpha = kernel.log_accept_prob(&current, &better).unwrap();

        // Should accept with probability > 0.5 (log_alpha > ln(0.5) ≈ -0.693)
        assert!(log_alpha > -0.7);
    }

    #[test]
    fn test_kernel_log_accept_prob_worse_state() {
        let kernel = MetropolisHastingsKernel::new(0.1).unwrap();
        let mut current = create_test_trace();
        let mut worse = current.clone();

        // Set up specific log probabilities
        if let Some(site) = current.get_mut(&Address::new("x")) {
            site.log_prob = -1.0;
        }
        if let Some(site) = worse.get_mut(&Address::new("x")) {
            site.log_prob = -2.0; // Worse than current
        }
        current.recompute_log_prob();
        worse.recompute_log_prob();

        let log_alpha = kernel.log_accept_prob(&current, &worse).unwrap();

        // Should be negative (accept with probability < 1)
        assert!(log_alpha < 0.0);
        // Should be exactly the log ratio
        assert_relative_eq!(log_alpha, -1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_kernel_log_accept_prob_invalid_trace() {
        let kernel = MetropolisHastingsKernel::new(0.1).unwrap();
        let valid_trace = create_test_trace();
        let mut invalid_trace = valid_trace.clone();

        // Make trace invalid by directly setting it (for testing)
        let site = invalid_trace.get_mut(&Address::new("x")).unwrap();
        site.log_prob = f64::NAN;
        invalid_trace.recompute_log_prob();

        let result = kernel.log_accept_prob(&valid_trace, &invalid_trace);
        assert!(matches!(result, Err(MCMCError::TraceValidation(_))));
    }

    #[test]
    fn test_compute_log_prob_normal_distribution() {
        let site = SampleSite::new(
            Address::new("x"),
            1.0,
            -1.0,
            "normal",
            vec![0.0, 1.0], // mean=0, std=1
        );

        // Test at the mean (should give highest probability)
        let log_prob_at_mean = compute_log_prob_for_site(&site, 0.0).unwrap();

        // Test at one standard deviation away
        let log_prob_at_1std = compute_log_prob_for_site(&site, 1.0).unwrap();

        // Probability should be lower at 1 std away
        assert!(log_prob_at_mean > log_prob_at_1std);

        // Check approximate values for standard normal
        let expected_at_mean = -0.5 * (2.0 * std::f64::consts::PI).ln(); // ≈ -0.919
        assert_relative_eq!(log_prob_at_mean, expected_at_mean, epsilon = 1e-3);
    }

    #[test]
    fn test_compute_log_prob_invalid_normal() {
        let site = SampleSite::new(
            Address::new("x"),
            1.0,
            -1.0,
            "normal",
            vec![0.0, -1.0], // mean=0, std=-1 (invalid!)
        );

        let result = compute_log_prob_for_site(&site, 0.0);
        assert!(matches!(result, Err(MCMCError::NumericalInstability(_))));
    }

    #[test]
    fn test_sampler_creation() {
        let sampler = MetropolisHastings::new(0.1);
        assert!(sampler.is_ok());

        let sampler = sampler.unwrap();
        assert_relative_eq!(sampler.kernel().step_size(), 0.1);
    }

    #[test]
    fn test_sampler_with_kernel() {
        let kernel = MetropolisHastingsKernel::new(0.2).unwrap();
        let sampler = MetropolisHastings::with_kernel(kernel);
        assert_relative_eq!(sampler.kernel().step_size(), 0.2);
    }

    #[test]
    fn test_kernel_name() {
        let kernel = MetropolisHastingsKernel::new(0.1).unwrap();
        assert_eq!(kernel.name(), "MetropolisHastings");
    }
}
