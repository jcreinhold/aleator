//! Benchmark runner with optimal configuration for NUTS and MH samplers.
//!
//! This module implements the core benchmarking infrastructure, providing
//! a unified interface for running both NUTS and Metropolis-Hastings samplers
//! with optimal settings for each model type.
//!
//! # Design Rationale
//!
//! We chose to separate the runner from model definitions because:
//! - Models focus on probabilistic structure, not sampling mechanics
//! - Runner encapsulates all performance optimization logic
//! - Allows easy addition of new samplers without touching models

use std::time::Instant;

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::values::TrackedValue;
use aleator_core::{ContextError, Program};
use aleator_linalg::ParameterVector;
use aleator_mcmc::{InitMethod, MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_nuts::{InitializationStrategy, NUTSAutodiffAdapter, NutsConfig, NutsSampler};

use aleator_diagnostics::ChainDiagnostics;

/// Configuration for benchmark execution.
///
/// We provide sensible defaults based on Stan's recommendations,
/// but allow customization for specific model requirements.
#[derive(Clone, Debug)]
pub struct BenchmarkConfig {
    /// Number of parallel chains (default: 4)
    pub chains: usize,
    /// Warmup iterations per chain (default: 1000)
    pub warmup: usize,
    /// Sampling iterations per chain (default: 1000)
    pub samples: usize,
    /// Random seed for reproducibility
    pub seed: Option<u64>,
    /// Enable smart initialization for NUTS (default: true)
    pub smart_init: bool,
    /// Target acceptance probability for NUTS (default: 0.8)
    pub target_accept: f64,
    /// Step size for MH (model-specific if None)
    pub mh_step_size: Option<f64>,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            samples: 1000,
            seed: Some(42),
            smart_init: true,
            target_accept: 0.8,
            mh_step_size: None,
        }
    }
}

/// Results from a benchmark run.
#[derive(Clone, Debug)]
pub struct BenchmarkResults {
    /// Model name
    pub model_name: String,
    /// Sampler used (NUTS or MH)
    pub sampler: String,
    /// Configuration used
    pub config: BenchmarkConfig,
    /// Chain diagnostics
    pub diagnostics: ChainDiagnostics,
    /// Total elapsed time in seconds
    pub elapsed_seconds: f64,
    /// Peak memory usage in MB (estimated)
    pub peak_memory_mb: f64,
    /// Raw samples for further analysis
    pub samples: Vec<Vec<f64>>,
}

impl BenchmarkResults {
    /// Create a summary string for reporting.
    pub fn summary(&self) -> String {
        format!(
            "{} ({}): ESS={:.0}, ESS/sec={:.0}, R̂={:.3}, Time={:.2}s, Accept={:.2}",
            self.model_name,
            self.sampler,
            self.diagnostics.mean_ess(),
            self.diagnostics.mean_ess() / self.elapsed_seconds,
            self.diagnostics.max_rhat(),
            self.elapsed_seconds,
            self.diagnostics.acceptance_rate,
        )
    }

    /// Check if results meet convergence criteria.
    pub fn is_converged(&self, rhat_threshold: f64) -> bool {
        self.diagnostics.max_rhat() < rhat_threshold
    }
}

/// Trait for models that can be benchmarked with NUTS.
///
/// This trait provides a simple interface while hiding the complexity
/// of autodiff integration and gradient computation.
pub trait NutsBenchmarkModel: Send + Sync {
    /// The program type (must be Clone for NUTS adapter)
    type Program: Program<GradientContext, Output = TrackedValue> + Clone + Send + Sync + 'static;

    /// Model name for reporting
    fn name(&self) -> &str;

    /// Number of parameters
    fn dimension(&self) -> usize;

    /// Create the autodiff program
    fn create_program(&self) -> Self::Program;

    /// Initial parameter values (defaults to zeros)
    fn initial_params(&self) -> ParameterVector {
        ParameterVector::zeros(self.dimension())
    }

    /// Model-specific NUTS configuration adjustments
    fn adjust_nuts_config(&self, config: &mut NutsConfig) {
        // Models can override to tune settings
        let _ = config; // Avoid unused warning
    }
}

/// Trait for models that can be benchmarked with Metropolis-Hastings.
pub trait MhBenchmarkModel: Send + Sync {
    /// Model name for reporting
    fn name(&self) -> &str;

    /// Number of parameters
    fn dimension(&self) -> usize;

    /// Create the MH program closure
    #[allow(clippy::type_complexity)]
    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync>;

    /// Intelligent step size based on model characteristics
    fn step_size(&self) -> f64 {
        0.5 // Conservative default
    }
}

/// Main benchmark runner providing a deep module interface.
pub struct BenchmarkRunner {
    pub config: BenchmarkConfig,
}

impl BenchmarkRunner {
    /// Create a new benchmark runner with the given configuration.
    pub fn new(config: BenchmarkConfig) -> Self {
        Self { config }
    }

    /// Run NUTS benchmark with optimal settings.
    ///
    /// # Why these settings?
    ///
    /// - **Smart initialization**: Runs short chains to estimate mass matrix
    /// - **Dual averaging**: Adapts step size during warmup for optimal acceptance
    /// - **Windowed adaptation**: Adjusts mass matrix in stages for stability
    pub fn run_nuts<M: NutsBenchmarkModel>(&self, model: &M) -> Result<BenchmarkResults, Box<dyn std::error::Error>> {
        let start = Instant::now();
        let dimension = model.dimension();

        // Create autodiff adapter
        let program = model.create_program();
        let adapter = NUTSAutodiffAdapter::new(program, dimension)?;

        // Configure NUTS with optimal settings
        let mut nuts_config = NutsConfig {
            target_accept_prob: self.config.target_accept,
            initial_step_size: 0.1,
            max_tree_depth: 10,
            use_dense_mass_matrix: dimension <= 10, // Dense for small models
            diagonal_preconditioning_iters: 500,
            warmup: self.config.warmup,
            samples: self.config.samples,
            chains: 1,
            sequential: false,
            seed: self.config.seed,
            find_reasonable_step_size: true,
            initialization_strategy: if self.config.smart_init {
                InitializationStrategy::Smart {
                    num_chains: 4,
                    chain_length: 50,
                }
            } else {
                InitializationStrategy::Simple
            },
            enable_divergence_recovery: true,
            energy_threshold: 1000.0,
        };

        // Allow model-specific adjustments
        model.adjust_nuts_config(&mut nuts_config);

        // Run parallel chains
        let mut all_samples = Vec::new();
        let mut all_accepts = Vec::new();
        let mut all_divergences = 0usize;

        for chain_id in 0..self.config.chains {
            let mut sampler = NutsSampler::new(dimension, nuts_config.clone())?;

            // Initial position with small jitter for chain diversity
            let mut initial = model.initial_params();
            if chain_id > 0 {
                let mut rng = fastrand::Rng::with_seed(chain_id as u64);
                for i in 0..dimension {
                    initial[i] += (rng.f64() - 0.5) * 0.1;
                }
            }

            // Run sampler
            let results = sampler.run(initial, self.config.warmup, self.config.samples, &adapter)?;

            // Collect samples and diagnostics
            all_samples.push(results.samples.clone());
            all_accepts.push(results.diagnostics.mean_accept_stat);
            all_divergences += results.diagnostics.n_divergent;
        }

        let elapsed = start.elapsed().as_secs_f64();

        // Compute diagnostics using the aleator_diagnostics function
        use aleator_diagnostics::compute_all_diagnostics;
        let mut diagnostics = compute_all_diagnostics(&all_samples, 0); // No warmup, already removed
        diagnostics.acceptance_rate = all_accepts.iter().sum::<f64>() / all_accepts.len() as f64;
        diagnostics.divergences = all_divergences;

        // Flatten samples for storage (convert ParameterVector to Vec<f64>)
        let flat_samples: Vec<Vec<f64>> = all_samples
            .into_iter()
            .flatten()
            .map(|pv| pv.as_slice().to_vec())
            .collect();

        // Estimate memory usage
        let peak_memory_mb = (dimension * self.config.chains * self.config.samples * 8) as f64 / (1024.0 * 1024.0);

        Ok(BenchmarkResults {
            model_name: model.name().to_string(),
            sampler: "NUTS".to_string(),
            config: self.config.clone(),
            diagnostics,
            elapsed_seconds: elapsed,
            peak_memory_mb,
            samples: flat_samples,
        })
    }

    /// Run Metropolis-Hastings benchmark with intelligent step sizes.
    ///
    /// # Why these settings?
    ///
    /// - **Intelligent step sizes**: Based on distribution parameters
    /// - **Random scan**: Updates one parameter at a time for stability
    /// - **No adaptation**: Fixed step sizes for consistent performance
    pub fn run_mh<M: MhBenchmarkModel>(&self, model: &M) -> Result<BenchmarkResults, Box<dyn std::error::Error>> {
        let start = Instant::now();

        // Determine step size
        let step_size = self.config.mh_step_size.unwrap_or_else(|| model.step_size());

        // Configure MH
        let mut config = MCMCConfig::new()
            .with_chains(self.config.chains)
            .with_warmup(self.config.warmup)
            .with_samples(self.config.samples)
            .with_thin(1)
            .with_seed(self.config.seed);
        config.init_method = InitMethod::FromPrior;
        config.compute_diagnostics = true;

        // Create and run sampler
        let sampler = MetropolisHastings::new(step_size)?;
        let closure = model.create_closure();
        let results = sampler.sample(closure.as_ref(), config)?;

        let elapsed = start.elapsed().as_secs_f64();

        // Extract samples from the parameter_samples
        // First get all parameter addresses
        let param_addresses = results.parameter_samples().parameter_addresses();

        // For benchmarks, we use the chains structure from parameter_samples
        let mut all_chains = Vec::new();
        if !param_addresses.is_empty() {
            // Get the per-chain samples for all parameters
            let first_param_chains = results
                .parameter_samples()
                .get_chain_samples_by_address(param_addresses[0]);
            if let Some(chains) = first_param_chains {
                let n_chains = chains.len();
                let n_samples = chains[0].len();

                // Reorganize data as chains x samples x parameters
                for chain_idx in 0..n_chains {
                    let mut chain_samples = Vec::new();
                    for sample_idx in 0..n_samples {
                        let mut sample = Vec::new();
                        for addr in &param_addresses {
                            if let Some(param_chains) = results.parameter_samples().get_chain_samples_by_address(addr) {
                                sample.push(param_chains[chain_idx][sample_idx]);
                            }
                        }
                        chain_samples.push(sample);
                    }
                    all_chains.push(chain_samples);
                }
            }
        }

        // Use the diagnostics directly from the result
        let diagnostics = results.diagnostics().clone();

        // Flatten samples for storage
        let flat_samples: Vec<Vec<f64>> = all_chains.clone().into_iter().flatten().collect();

        // Estimate memory
        let peak_memory_mb =
            (model.dimension() * self.config.chains * self.config.samples * 8) as f64 / (1024.0 * 1024.0);

        // The diagnostics from MCMCResult are already ChainDiagnostics, just use them directly

        Ok(BenchmarkResults {
            model_name: model.name().to_string(),
            sampler: "MH".to_string(),
            config: self.config.clone(),
            diagnostics,
            elapsed_seconds: elapsed,
            peak_memory_mb,
            samples: flat_samples,
        })
    }
}

/// Validate posterior against analytical solution.
///
/// Returns (mean_error, std_error) for assessment.
pub fn validate_posterior(
    estimated_mean: &[f64],
    estimated_std: &[f64],
    true_mean: &[f64],
    true_std: &[f64],
) -> (f64, f64) {
    let mean_error = estimated_mean
        .iter()
        .zip(true_mean)
        .map(|(e, t)| (e - t).abs())
        .sum::<f64>()
        / estimated_mean.len() as f64;

    let std_error = estimated_std
        .iter()
        .zip(true_std)
        .map(|(e, t)| (e - t).abs())
        .sum::<f64>()
        / estimated_std.len() as f64;

    (mean_error, std_error)
}

/// Compare two benchmark results.
pub fn compare_results(nuts: &BenchmarkResults, mh: &BenchmarkResults) -> String {
    let nuts_ess = nuts.diagnostics.mean_ess();
    let mh_ess = mh.diagnostics.mean_ess();

    let nuts_ess_sec = nuts_ess / nuts.elapsed_seconds;
    let mh_ess_sec = mh_ess / mh.elapsed_seconds;

    format!(
        "Model: {}\n\
         NUTS: ESS={:.0} ({:.0}/sec), Time={:.2}s, Accept={:.2}\n\
         MH:   ESS={:.0} ({:.0}/sec), Time={:.2}s, Accept={:.2}\n\
         Ratio: ESS={:.2}x, ESS/sec={:.2}x, Time={:.2}x",
        nuts.model_name,
        nuts_ess,
        nuts_ess_sec,
        nuts.elapsed_seconds,
        nuts.diagnostics.acceptance_rate,
        mh_ess,
        mh_ess_sec,
        mh.elapsed_seconds,
        mh.diagnostics.acceptance_rate,
        nuts_ess / mh_ess,
        nuts_ess_sec / mh_ess_sec,
        nuts.elapsed_seconds / mh.elapsed_seconds,
    )
}
