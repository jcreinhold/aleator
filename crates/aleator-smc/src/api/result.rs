//! Result types for Sequential Monte Carlo inference
//!
//! Provides rich diagnostic information about SMC runs including
//! particle states, weights, marginal likelihood, and performance metrics.

use crate::particles::set::Particle;
use crate::resampling::tracker::AncestorTracker;
use fxhash::FxHashSet;

/// Result of SMC inference
///
/// Contains final particle states, weights, and comprehensive diagnostics
/// about the SMC run.
///
/// # Type Parameters
///
/// - `T`: The return type of the probabilistic program
#[derive(Debug, Clone)]
pub struct SMCResult<T> {
    /// Final particles after all observations
    ///
    /// Each particle represents a weighted sample from the posterior.
    pub particles: Vec<Particle<T>>,

    /// Log marginal likelihood estimate
    ///
    /// Sum of log normalization constants across all time steps.
    /// Useful for model comparison and selection.
    pub log_marginal_likelihood: f64,

    /// Time steps when resampling occurred
    ///
    /// Indices of observations after which resampling was triggered.
    pub resampling_times: Vec<usize>,

    /// Effective sample size history
    ///
    /// ESS at each time step, useful for diagnosing weight degeneracy.
    pub effective_sample_sizes: Vec<f64>,

    /// Particle ancestry (if genealogy tracking enabled)
    ///
    /// Tracks particle lineages through resampling events.
    pub ancestry: Option<AncestorTracker>,

    /// Wall clock time for inference (seconds)
    pub elapsed_seconds: f64,

    /// Number of observations processed
    pub num_observations: usize,
}

impl<T: Clone> SMCResult<T> {
    /// Get samples for a parameter by name.
    ///
    /// Returns a vector of samples across all particles for the named parameter.
    /// This follows the same interface as aleator-mcmc for consistency.
    ///
    /// # Example
    /// ```ignore
    /// let mu_samples = result.parameter("mu");
    /// let sigma_samples = result.parameter("sigma");
    /// ```
    pub fn parameter(&self, name: &str) -> Option<Vec<f64>> {
        // For SMC, we return the most recent value of each parameter per particle
        // This matches the expected behavior where parameter("mu") returns one value per particle

        let mut samples = Vec::new();

        for particle in &self.particles {
            if let Some(addresses) = particle.name_to_addresses.get(name) {
                // Get the last (most recent) address for this parameter
                if let Some(&last_addr) = addresses.last()
                    && let Some(value) = particle.trace.get(&last_addr)
                {
                    samples.push(value);
                }
            }
        }

        if samples.is_empty() { None } else { Some(samples) }
    }

    /// Get samples for a parameter by position.
    ///
    /// Parameters are indexed in the order they first appear in the model.
    /// Returns samples across all particles for the parameter at the given index.
    ///
    /// # Example
    /// ```ignore
    /// let first_param = result.parameter_at(0);  // First parameter
    /// let second_param = result.parameter_at(1); // Second parameter
    /// ```
    pub fn parameter_at(&self, index: usize) -> Option<Vec<f64>> {
        // Build a consistent ordering of parameters from the first particle
        let first_particle = self.particles.first()?;

        // Get all addresses in order from the first particle's trace
        let addresses = first_particle.trace.addresses();
        let address = addresses.get(index)?;

        // Collect values for this address from all particles
        let mut samples = Vec::new();
        for particle in &self.particles {
            if let Some(value) = particle.trace.get(address) {
                samples.push(value);
            }
        }

        if samples.is_empty() { None } else { Some(samples) }
    }

    /// Get all parameter names available in the result.
    pub fn parameter_names(&self) -> Vec<&str> {
        let mut names = FxHashSet::default();
        for particle in &self.particles {
            for name in particle.name_to_addresses.keys() {
                names.insert(name.as_str());
            }
        }
        names.into_iter().collect()
    }

    /// Get final particle values
    #[must_use]
    pub fn values(&self) -> Vec<T> {
        self.particles.iter().map(|p| p.value.clone()).collect()
    }

    /// Get final particle weights (normalized)
    #[must_use]
    pub fn weights(&self) -> Vec<f64> {
        // First get all log weights
        let log_weights: Vec<f64> = self.particles.iter().map(|p| p.log_weight).collect();

        // Find max for numerical stability
        let max_log_weight = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        // If all weights are uniform (e.g., after resampling), return uniform weights
        if log_weights.iter().all(|&w| (w - max_log_weight).abs() < 1e-10) {
            let n = self.particles.len() as f64;
            return vec![1.0 / n; self.particles.len()];
        }

        // Otherwise, normalize properly
        let sum: f64 = log_weights.iter().map(|&w| (w - max_log_weight).exp()).sum();

        log_weights.iter().map(|&w| (w - max_log_weight).exp() / sum).collect()
    }

    /// Get final log weights
    #[must_use]
    pub fn log_weights(&self) -> Vec<f64> {
        self.particles.iter().map(|p| p.log_weight).collect()
    }

    /// Compute weighted mean of particle values
    ///
    /// Only valid for numeric types.
    #[must_use]
    pub fn mean(&self) -> f64
    where
        T: Into<f64> + Copy,
    {
        let weights = self.weights();
        self.particles
            .iter()
            .zip(weights.iter())
            .map(|(p, &w)| p.value.into() * w)
            .sum()
    }

    /// Compute weighted variance of particle values
    ///
    /// Only valid for numeric types.
    #[must_use]
    pub fn variance(&self) -> f64
    where
        T: Into<f64> + Copy,
    {
        let mean = self.mean();
        let weights = self.weights();

        self.particles
            .iter()
            .zip(weights.iter())
            .map(|(p, &w)| {
                let diff = p.value.into() - mean;
                diff * diff * w
            })
            .sum()
    }

    /// Compute weighted quantile
    ///
    /// Returns the q-th quantile (q in [0, 1]) of the weighted particle distribution.
    /// Only valid for numeric types that can be ordered.
    #[must_use]
    pub fn quantile(&self, q: f64) -> Option<T>
    where
        T: PartialOrd + Clone,
    {
        if !(0.0..=1.0).contains(&q) {
            return None;
        }

        // Sort particles by value
        let mut indexed: Vec<(usize, &T)> = self.particles.iter().enumerate().map(|(i, p)| (i, &p.value)).collect();

        indexed.sort_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Compute cumulative weights
        let weights = self.weights();
        let mut cumsum = 0.0;

        for &(idx, _) in &indexed {
            if let Some(&weight) = weights.get(idx) {
                cumsum += weight;
                if cumsum >= q {
                    return self.particles.get(idx).map(|p| p.value.clone());
                }
            }
        }

        // Return last particle if we didn't find exact quantile
        indexed
            .last()
            .and_then(|(idx, _)| self.particles.get(*idx).map(|p| p.value.clone()))
    }

    /// Get median value (50th percentile)
    #[must_use]
    pub fn median(&self) -> Option<T>
    where
        T: PartialOrd + Clone,
    {
        self.quantile(0.5)
    }

    /// Compute 95% credible interval
    ///
    /// Returns (2.5th percentile, 97.5th percentile).
    #[must_use]
    pub fn credible_interval_95(&self) -> Option<(T, T)>
    where
        T: PartialOrd + Clone,
    {
        match (self.quantile(0.025), self.quantile(0.975)) {
            (Some(lower), Some(upper)) => Some((lower, upper)),
            _ => None,
        }
    }

    /// Get number of unique particles after resampling
    ///
    /// Lower values indicate particle degeneracy.
    ///
    /// Note: This returns the total particle count as we cannot
    /// efficiently determine uniqueness without additional constraints on T.
    #[must_use]
    pub const fn unique_particles(&self) -> usize {
        // For types without Hash+Eq, return total count as upper bound
        self.particles.len()
    }

    /// Get actual number of unique particles for types that support equality comparison
    ///
    /// This method requires T to implement Hash and Eq for proper uniqueness checking.
    /// Use this for accurate diversity metrics when your particle type supports it.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let result: SMCResult<Vec<f64>> = smc.run(...)?;
    /// let unique_count = result.unique_particles_with_hash();
    /// println!("Particle diversity: {} unique out of {} total",
    ///          unique_count, result.particles.len());
    /// ```
    ///
    /// Lower values indicate particle degeneracy, which may suggest:
    /// - Need for more particles
    /// - Need for MCMC rejuvenation moves
    /// - Model identifiability issues
    #[must_use]
    pub fn unique_particles_with_hash(&self) -> usize
    where
        T: std::hash::Hash + Eq,
    {
        let unique_values: FxHashSet<&T> = self.particles.iter().map(|p| &p.value).collect();

        unique_values.len()
    }

    /// Get final effective sample size
    #[must_use]
    pub fn final_ess(&self) -> f64 {
        self.effective_sample_sizes.last().copied().unwrap_or(0.0)
    }

    /// Get resampling rate (fraction of steps with resampling)
    #[must_use]
    pub fn resampling_rate(&self) -> f64 {
        if self.num_observations == 0 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            {
                self.resampling_times.len() as f64 / self.num_observations as f64
            }
        }
    }

    /// Create a summary string of the results
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn summary(&self) -> String
    where
        T: std::fmt::Debug,
    {
        format!(
            "SMC Results:\n\
             - Particles: {}\n\
             - Observations: {}\n\
             - Log marginal likelihood: {:.4}\n\
             - Final ESS: {:.1} ({:.1}%)\n\
             - Unique particles: {} ({:.1}%)\n\
             - Resampling rate: {:.1}%\n\
             - Elapsed time: {:.3}s",
            self.particles.len(),
            self.num_observations,
            self.log_marginal_likelihood,
            self.final_ess(),
            100.0 * self.final_ess() / self.particles.len() as f64,
            self.unique_particles(),
            100.0 * self.unique_particles() as f64 / self.particles.len() as f64,
            100.0 * self.resampling_rate(),
            self.elapsed_seconds
        )
    }
}

/// Intermediate SMC state for streaming applications
///
/// Represents the state after processing a single observation.
/// Useful for online inference and debugging.
#[derive(Debug, Clone)]
pub struct SMCStep<T> {
    /// Current time step (observation index)
    pub time: usize,

    /// Particles at this time step
    pub particles: Vec<Particle<T>>,

    /// Log marginal likelihood increment
    pub log_likelihood_increment: f64,

    /// Effective sample size before resampling
    pub ess_before_resampling: f64,

    /// Whether resampling occurred at this step
    pub resampled: bool,
}

impl<T> SMCStep<T> {
    /// Get particle weights at this step
    #[must_use]
    pub fn weights(&self) -> Vec<f64> {
        self.particles.iter().map(|p| p.log_weight.exp()).collect()
    }

    /// Get particle values at this step
    #[must_use]
    pub fn values(&self) -> Vec<&T> {
        self.particles.iter().map(|p| &p.value).collect()
    }

    /// Get number of unique particles at this step
    ///
    /// Requires T to implement Hash and Eq for proper uniqueness checking.
    /// Useful for monitoring particle diversity during streaming inference.
    #[must_use]
    pub fn unique_particles(&self) -> usize
    where
        T: std::hash::Hash + Eq,
    {
        let unique_values: FxHashSet<&T> = self.particles.iter().map(|p| &p.value).collect();

        unique_values.len()
    }
}

impl<T: Clone> SMCStep<T> {
    /// Compute weighted mean of particle values at this step
    ///
    /// Only valid for numeric types.
    #[must_use]
    pub fn mean_state(&self) -> f64
    where
        T: Into<f64> + Copy,
    {
        let weights = self.weights();
        let sum: f64 = weights.iter().sum();

        self.particles
            .iter()
            .zip(weights.iter())
            .map(|(p, &w)| p.value.into() * w / sum)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fxhash::FxHashMap;

    fn create_test_particles<T: Clone>(values: Vec<T>, log_weights: Vec<f64>) -> Vec<Particle<T>> {
        // Normalize log weights
        let n = log_weights.len() as f64;
        let log_n = n.ln();

        values
            .into_iter()
            .zip(log_weights)
            .map(|(value, log_weight)| {
                let ctx = crate::SMCContext::new();
                Particle {
                    trace: ctx.clone_trace(),
                    log_weight: log_weight - log_n, // Normalize to sum to 1
                    value,
                    name_to_addresses: FxHashMap::default(),
                }
            })
            .collect()
    }

    #[test]
    fn test_mean_variance() {
        // Create particles with known distribution
        let particles = create_test_particles(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0.0, 0.0, 0.0, 0.0], // Uniform weights (log(0.25) each after normalization)
        );

        let result = SMCResult {
            particles,
            log_marginal_likelihood: 0.0,
            resampling_times: vec![],
            effective_sample_sizes: vec![4.0],
            ancestry: None,
            elapsed_seconds: 1.0,
            num_observations: 1,
        };

        assert!((result.mean() - 2.5).abs() < 1e-10);
        assert!((result.variance() - 1.25).abs() < 1e-10);
    }

    #[test]
    fn test_quantiles() {
        let particles = create_test_particles(
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0; 5], // Uniform weights
        );

        let result = SMCResult {
            particles,
            log_marginal_likelihood: 0.0,
            resampling_times: vec![],
            effective_sample_sizes: vec![5.0],
            ancestry: None,
            elapsed_seconds: 1.0,
            num_observations: 1,
        };

        assert_eq!(result.quantile(0.0), Some(1.0));
        assert_eq!(result.quantile(0.5), Some(3.0));
        assert_eq!(result.quantile(1.0), Some(5.0));
        assert_eq!(result.quantile(-0.1), None);
        assert_eq!(result.quantile(1.1), None);
    }

    #[test]
    fn test_summary() {
        let particles = create_test_particles(vec![1.0, 2.0], vec![-0.5, -0.5]);

        let result = SMCResult {
            particles,
            log_marginal_likelihood: -2.5,
            resampling_times: vec![2, 5],
            effective_sample_sizes: vec![2.0, 1.8, 1.5, 2.0, 1.9, 1.7],
            ancestry: None,
            elapsed_seconds: 0.123,
            num_observations: 6,
        };

        let summary = result.summary();
        assert!(summary.contains("Particles: 2"));
        assert!(summary.contains("Observations: 6"));
        assert!(summary.contains("Log marginal likelihood: -2.5000"));
        assert!(summary.contains("Resampling rate: 33.3%"));
    }

    #[test]
    fn test_unique_particles_with_hash() {
        // Create particles with some duplicates
        let particles = create_test_particles(
            vec![1.0, 2.0, 1.0, 3.0, 2.0], // Values with duplicates
            vec![0.0; 5],                  // Uniform weights
        );

        let result = SMCResult {
            particles,
            log_marginal_likelihood: 0.0,
            resampling_times: vec![],
            effective_sample_sizes: vec![5.0],
            ancestry: None,
            elapsed_seconds: 1.0,
            num_observations: 1,
        };

        // The basic method returns total count
        assert_eq!(result.unique_particles(), 5);

        // The hash-based method returns actual unique count
        // Note: f64 doesn't implement Hash, so we need to test with a type that does
        // For this test we'll use the values converted to strings as a proxy
        let string_particles = create_test_particles(
            vec![
                "a".to_string(),
                "b".to_string(),
                "a".to_string(),
                "c".to_string(),
                "b".to_string(),
            ],
            vec![0.0; 5],
        );

        let string_result = SMCResult {
            particles: string_particles,
            log_marginal_likelihood: 0.0,
            resampling_times: vec![],
            effective_sample_sizes: vec![5.0],
            ancestry: None,
            elapsed_seconds: 1.0,
            num_observations: 1,
        };

        // Should detect only 3 unique values: "a", "b", "c"
        assert_eq!(string_result.unique_particles_with_hash(), 3);
    }
}
