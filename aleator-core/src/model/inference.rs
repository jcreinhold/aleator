//! Inference results and configuration.

use std::collections::HashMap;

/// Configuration for sampling algorithms.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// Number of samples to draw.
    pub num_samples: usize,
    /// Number of warmup/burn-in samples.
    pub warmup_samples: usize,
    /// Number of chains to run.
    pub chains: usize,
    /// Thinning factor (keep every nth sample).
    pub thin: usize,
    /// Random seed for reproducibility.
    pub seed: Option<u64>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            num_samples: 1000,
            warmup_samples: 100,
            chains: 1,
            thin: 1,
            seed: None,
        }
    }
}

impl SamplingConfig {
    /// Create a builder for sampling configuration.
    pub fn builder() -> SamplingConfigBuilder {
        SamplingConfigBuilder::default()
    }
}

/// Builder for sampling configuration.
#[derive(Default)]
pub struct SamplingConfigBuilder {
    config: SamplingConfig,
}

impl SamplingConfigBuilder {
    /// Set the number of samples.
    #[must_use]
    pub const fn num_samples(mut self, n: usize) -> Self {
        self.config.num_samples = n;
        self
    }

    /// Set the number of warmup samples.
    #[must_use]
    pub const fn warmup_samples(mut self, n: usize) -> Self {
        self.config.warmup_samples = n;
        self
    }

    /// Set the number of chains.
    #[must_use]
    pub const fn chains(mut self, n: usize) -> Self {
        self.config.chains = n;
        self
    }

    /// Set the thinning factor.
    #[must_use]
    pub const fn thin(mut self, n: usize) -> Self {
        self.config.thin = n;
        self
    }

    /// Set the random seed.
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.config.seed = Some(seed);
        self
    }

    /// Build the configuration.
    #[must_use]
    pub const fn build(self) -> SamplingConfig {
        self.config
    }
}

/// Results from probabilistic inference.
#[derive(Debug)]
pub struct Posterior<M> {
    /// The model that was used for inference.
    pub model: M,
    /// Samples from the posterior distribution.
    pub samples: Vec<HashMap<String, f64>>,
    /// Sampling configuration used.
    pub config: SamplingConfig,
    /// Log probabilities for each sample.
    pub log_probs: Vec<f64>,
}

impl<M> Posterior<M> {
    /// Create a new posterior with samples.
    pub const fn new(
        model: M,
        samples: Vec<HashMap<String, f64>>,
        config: SamplingConfig,
        log_probs: Vec<f64>,
    ) -> Self {
        Self {
            model,
            samples,
            config,
            log_probs,
        }
    }

    /// Get the number of samples.
    pub const fn num_samples(&self) -> usize {
        self.samples.len()
    }

    /// Get the number of chains.
    pub const fn num_chains(&self) -> usize {
        self.config.chains
    }

    /// Get the thinning factor.
    pub const fn thinning(&self) -> usize {
        self.config.thin
    }

    /// Get all samples.
    pub fn samples(&self) -> &[HashMap<String, f64>] {
        &self.samples
    }

    /// Check if a parameter exists.
    pub fn has_param(&self, name: &str) -> bool {
        self.samples.first().is_some_and(|s| s.contains_key(name))
    }

    /// Get the posterior mean of a parameter.
    pub fn mean(&self, param: &str) -> Option<f64> {
        if !self.has_param(param) {
            return None;
        }

        let sum: f64 = self.samples.iter().map(|s| s[param]).sum();

        Some(sum / self.samples.len() as f64)
    }

    /// Get the posterior standard deviation of a parameter.
    pub fn std(&self, param: &str) -> Option<f64> {
        let mean = self.mean(param)?;

        let variance: f64 = self
            .samples
            .iter()
            .map(|s| {
                let diff = s[param] - mean;
                diff * diff
            })
            .sum::<f64>()
            / (self.samples.len() - 1) as f64;

        Some(variance.sqrt())
    }

    /// Get the posterior median of a parameter.
    pub fn median(&self, param: &str) -> Option<f64> {
        if !self.has_param(param) {
            return None;
        }

        let mut values: Vec<f64> = self.samples.iter().map(|s| s[param]).collect();

        values.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let mid = values.len() / 2;
        if values.len() % 2 == 0 {
            Some(f64::midpoint(values[mid - 1], values[mid]))
        } else {
            Some(values[mid])
        }
    }

    /// Get quantiles of a parameter.
    pub fn quantile(&self, param: &str, q: f64) -> Option<f64> {
        if !self.has_param(param) || !(0.0..=1.0).contains(&q) {
            return None;
        }

        let mut values: Vec<f64> = self.samples.iter().map(|s| s[param]).collect();

        values.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let index = ((values.len() - 1) as f64 * q).round() as usize;
        Some(values[index])
    }

    /// Get convergence diagnostics.
    ///
    /// # Errors
    ///
    /// Returns an error if convergence diagnostics cannot be computed.
    pub fn convergence_diagnostics(&self) -> Result<ConvergenceDiagnostics, super::ModelError> {
        // Placeholder for R-hat, ESS, etc.
        Ok(ConvergenceDiagnostics {
            r_hat: HashMap::new(),
            ess: HashMap::new(),
        })
    }
}

/// Convergence diagnostics for MCMC.
#[derive(Debug)]
pub struct ConvergenceDiagnostics {
    /// R-hat (potential scale reduction factor) for each parameter.
    pub r_hat: HashMap<String, f64>,
    /// Effective sample size for each parameter.
    pub ess: HashMap<String, f64>,
}
