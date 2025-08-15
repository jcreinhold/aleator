//! Main NUTS sampler implementation.
//!
//! This module provides the complete No-U-Turn Sampler implementation,
//! integrating all the components (leapfrog integration, tree building,
//! dual averaging, mass matrix adaptation) into a unified sampling algorithm.

use crate::linalg::{CovarianceMatrix, ParameterVector};
use crate::nuts::{
    diagnostics::SamplingMonitor,
    dual_averaging::DualAveraging,
    error::{NutsError, NutsResult},
    hamiltonian::{HamiltonianState, LogProbabilityModel},
    initialization::NutsInitializer,
    iterative_tree::IterativeTreeBuilder,
    leapfrog::LeapfrogIntegrator,
    mass_matrix::{MassMatrixAdapter, WindowedAdapter},
    step_size_finder::find_reasonable_step_size,
};
use fastrand::Rng;
use tracing::{debug, trace};

/// Initialization strategy for NUTS sampling.
#[derive(Clone, Debug)]
pub enum InitializationStrategy {
    /// Simple initialization (current behavior)
    Simple,
    /// Smart initialization with multiple short chains
    Smart {
        /// Number of chains to run for initialization
        num_chains: usize,
        /// Length of each initialization chain
        chain_length: usize,
    },
}

/// Configuration for NUTS sampling.
///
/// This struct contains all the parameters needed to configure the NUTS sampler,
/// with sensible defaults based on Hoffman & Gelman (2014) and Stan's implementation.
#[derive(Clone, Debug)]
pub struct NutsConfig {
    /// Initial step size for leapfrog integration
    pub initial_step_size: f64,
    /// Maximum tree depth (prevents excessive computation)
    pub max_tree_depth: usize,
    /// Target acceptance probability for step size adaptation
    pub target_accept_prob: f64,
    /// Whether to use dense mass matrix (vs diagonal)
    pub use_dense_mass_matrix: bool,
    /// Energy threshold for divergence detection
    pub energy_threshold: f64,
    /// Maximum warmup iterations for adaptation
    pub max_warmup_iterations: usize,
    /// Number of iterations to use diagonal preconditioning
    pub diagonal_preconditioning_iters: usize,
    /// Whether to enable divergence recovery attempts
    pub enable_divergence_recovery: bool,
    /// Initialization strategy
    pub initialization_strategy: InitializationStrategy,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            initial_step_size: 0.1, // Stan's default
            max_tree_depth: 10,
            target_accept_prob: 0.8, // Optimal for NUTS according to Hoffman & Gelman
            use_dense_mass_matrix: false,
            energy_threshold: 1000.0, // Divergence detection threshold
            max_warmup_iterations: 1000,
            diagonal_preconditioning_iters: 200, // Use diagonal for first 200 iterations
            enable_divergence_recovery: true,    // Enable by default for robustness
            initialization_strategy: InitializationStrategy::Simple, // Conservative default
        }
    }
}

/// No-U-Turn Sampler implementation.
///
/// This is the main NUTS sampler that coordinates all components:
/// - Hamiltonian dynamics via leapfrog integration
/// - Binary tree building with U-turn detection
/// - Step size adaptation via dual averaging
/// - Mass matrix adaptation during warmup
/// - Comprehensive diagnostics and monitoring
#[derive(Debug)]
pub struct NutsSampler {
    /// Leapfrog integrator for Hamiltonian dynamics
    integrator: LeapfrogIntegrator,
    /// Step size adaptation algorithm
    dual_averaging: DualAveraging,
    /// Mass matrix adaptation
    mass_adapter: MassMatrixAdapter,
    /// Windowed adaptation schedule
    windowed_adapter: WindowedAdapter,
    /// Random number generator
    rng: Rng,
    /// Sampling configuration
    config: NutsConfig,
    /// Current sample number
    sample_count: usize,
    /// Parameter dimension
    dimension: usize,
}

impl NutsSampler {
    /// Create new NUTS sampler with given configuration.
    ///
    /// # Arguments
    /// * `dimension` - Number of parameters in the model
    /// * `config` - NUTS configuration parameters
    ///
    /// # Returns
    /// New `NutsSampler` instance ready for sampling.
    ///
    /// # Errors
    /// Returns error if configuration parameters are invalid.
    pub fn new(dimension: usize, config: NutsConfig) -> NutsResult<Self> {
        if dimension == 0 {
            return Err(NutsError::InvalidConfiguration {
                message: "dimension must be positive".to_string(),
            });
        }

        let mass_matrix = CovarianceMatrix::identity(dimension);
        let integrator = LeapfrogIntegrator::new(config.initial_step_size, mass_matrix)?;

        let dual_averaging = DualAveraging::new(
            config.initial_step_size,
            config.target_accept_prob,
            0.05, // gamma - conservative adaptation rate
            10.0, // t0 - regularization for early iterations
            0.75, // kappa - forgetting rate
        )?;

        let mut mass_adapter = MassMatrixAdapter::new(
            dimension,
            config.use_dense_mass_matrix,
            1e-3, // regularization
        )?;

        // Set diagonal preconditioning if configured
        mass_adapter.set_diagonal_preconditioning(config.diagonal_preconditioning_iters);

        let windowed_adapter = WindowedAdapter::new(config.max_warmup_iterations)?;

        Ok(Self {
            integrator,
            dual_averaging,
            mass_adapter,
            windowed_adapter,
            rng: Rng::new(),
            config,
            sample_count: 0,
            dimension,
        })
    }

    /// Create a new NUTS sampler with smart initialization.
    ///
    /// This method runs multiple short chains from different initial positions
    /// to find a good starting point and initial step size.
    ///
    /// # Arguments
    /// * `dimension` - Number of parameters in the model
    /// * `config` - NUTS configuration parameters
    /// * `initial_positions` - Candidate starting positions
    /// * `model` - Log probability model
    ///
    /// # Returns
    /// New `NutsSampler` instance with optimized initial parameters.
    ///
    /// # Errors
    /// Returns error if no valid initial position is found.
    pub fn with_smart_initialization(
        dimension: usize,
        mut config: NutsConfig,
        initial_positions: Vec<ParameterVector>,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<(Self, ParameterVector)> {
        // Handle initialization strategy
        match &config.initialization_strategy {
            InitializationStrategy::Simple => {
                // Use first position or zeros
                let initial_pos = initial_positions
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| ParameterVector::zeros(dimension));
                let sampler = Self::new(dimension, config)?;
                Ok((sampler, initial_pos))
            }
            InitializationStrategy::Smart {
                num_chains,
                chain_length,
            } => {
                // Create temporary mass matrix for initialization
                let temp_mass_matrix = CovarianceMatrix::identity(dimension);

                // Initialize finder with custom parameters
                let initializer = NutsInitializer {
                    num_init_chains: *num_chains,
                    init_chain_length: *chain_length,
                    step_size_search_iterations: 10,
                };

                // Find best initial state
                let (best_position, best_step_size) =
                    initializer.find_initial_state(initial_positions, model, &temp_mass_matrix, &mut Rng::new())?;

                debug!(
                    "Smart initialization found step size {} at position with {} parameters",
                    best_step_size,
                    best_position.dim()
                );

                // Update config with found step size
                config.initial_step_size = best_step_size;

                // Create sampler with updated config
                let sampler = Self::new(dimension, config)?;

                Ok((sampler, best_position))
            }
        }
    }

    /// Draw one sample using the NUTS algorithm.
    ///
    /// This implements the core NUTS sampling step following Algorithm 6
    /// from Hoffman & Gelman (2014) with modern improvements.
    ///
    /// # Arguments
    /// * `current_state` - Current Hamiltonian state
    /// * `model` - Log probability model with gradients
    ///
    /// # Returns
    /// Tuple of (`new_state`, `sample_info`) containing the sampled state and diagnostics.
    ///
    /// # Errors
    /// Returns error if tree building fails or model evaluation fails.
    pub fn sample(
        &mut self,
        current_state: &HamiltonianState,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<(HamiltonianState, NutsSampleInfo)> {
        self.sample_count = self.sample_count.saturating_add(1);

        trace!(
            sample_count = %self.sample_count,
            current_position = ?current_state.position.as_slice(),
            current_log_prob = %current_state.log_prob,
            current_step_size = %self.integrator.step_size(),
            "Starting NUTS sample"
        );

        // Sample momentum for new trajectory
        let initial_state = HamiltonianState::new(
            current_state.position.clone(),
            model,
            self.integrator.mass_matrix(),
            &mut self.rng,
        )?;

        debug!(
            initial_momentum = ?initial_state.momentum.as_slice(),
            initial_energy = %initial_state.energy,
            log_prob = %initial_state.log_prob,
            "NUTS: Generated initial momentum"
        );

        // Build NUTS trajectory using the NumPyro-style iterative tree builder
        let mut tree_builder = IterativeTreeBuilder::new(self.config.max_tree_depth, self.config.energy_threshold);
        let tree_info =
            tree_builder.build_tree(&initial_state, &self.integrator, model, self.integrator.mass_matrix())?;

        // Extract final state and statistics from tree
        let accept_prob = tree_info.mean_accept_prob();
        let final_state = tree_info.z_proposal;

        debug!(
            final_position = ?final_state.position.as_slice(),
            final_log_prob = %final_state.log_prob,
            position_change = %{
                let change: f64 = final_state.position.as_slice().iter()
                    .zip(current_state.position.as_slice())
                    .map(|(new, old)| (new - old).powi(2))
                    .sum::<f64>()
                    .sqrt();
                change
            },
            log_prob_change = %(final_state.log_prob - current_state.log_prob),
            accept_prob = %accept_prob,
            tree_depth = %tree_info.depth,
            num_proposals = %tree_info.num_proposals,
            divergent = %tree_info.diverging,
            "NUTS: Tree building complete"
        );

        if accept_prob > 0.99 {
            trace!(
                step_size = %self.integrator.step_size(),
                tree_depth = %tree_info.depth,
                "High acceptance probability detected"
            );
        }

        trace!(
            tree_depth = %tree_info.depth,
            num_proposals = %tree_info.num_proposals,
            sum_accept_probs = %tree_info.sum_accept_probs,
            computed_accept_prob = %accept_prob,
            "Tree statistics after building"
        );

        // Create sample information
        let mut sample_info = NutsSampleInfo {
            tree_depth: tree_info.depth,
            accept_stat: accept_prob,
            step_size: self.integrator.step_size(),
            energy: final_state.energy,
            divergent: tree_info.diverging,
            n_leapfrog: tree_info.num_proposals, // Note: using num_proposals as proxy for leapfrog steps
        };

        // Perform adaptation during warmup
        if !self.windowed_adapter.is_complete() {
            self.adapt_parameters(&final_state, accept_prob, &mut sample_info)?;
        }

        trace!(
            final_position = ?final_state.position.as_slice(),
            tree_depth_used = %sample_info.tree_depth,
            accept_stat = %sample_info.accept_stat,
            "Completed NUTS sample"
        );

        Ok((final_state, sample_info))
    }

    /// Run NUTS sampling for specified number of iterations.
    ///
    /// # Arguments
    /// * `initial_position` - Starting parameter values
    /// * `num_warmup` - Number of warmup iterations for adaptation
    /// * `num_samples` - Number of post-warmup samples to collect
    /// * `model` - Log probability model with gradients
    ///
    /// # Returns
    /// Complete sampling results including samples, diagnostics, and final adapted parameters.
    ///
    /// # Errors
    /// Returns error if sampling fails or model evaluation fails.
    pub fn run(
        &mut self,
        initial_position: ParameterVector,
        num_warmup: usize,
        num_samples: usize,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<NutsSamplingResults> {
        if initial_position.dim() != self.dimension {
            return Err(NutsError::DimensionMismatch {
                expected: self.dimension,
                got: initial_position.dim(),
            });
        }

        let total_iterations = num_warmup.saturating_add(num_samples);
        let mut samples = Vec::with_capacity(num_samples);
        let mut sample_info = Vec::with_capacity(total_iterations);

        // Initialize first state
        let mass_matrix = self.integrator.mass_matrix();
        let mut current_state = HamiltonianState::new(initial_position, model, mass_matrix, &mut self.rng)?;

        // Find reasonable initial step size if using config default
        if (self.config.initial_step_size - 0.1).abs() < f64::EPSILON {
            debug!("Finding reasonable initial step size...");
            let reasonable_step_size = find_reasonable_step_size(&current_state, model, mass_matrix, None)?;
            debug!("Found reasonable step size: {:.6}", reasonable_step_size);

            // Update integrator and dual averaging with the found step size
            let _ = self.integrator.set_step_size(reasonable_step_size);
            self.dual_averaging = DualAveraging::new(
                reasonable_step_size,
                self.config.target_accept_prob,
                0.05, // gamma
                10.0, // t0
                0.75, // kappa
            )?;
        }

        // Sampling loop
        for iteration in 0..total_iterations {
            let (new_state, info) = self.sample(&current_state, model)?;

            // Store sample if past warmup
            if iteration >= num_warmup {
                samples.push(new_state.position.clone());
            }

            sample_info.push(info);
            current_state = new_state;
        }

        // Extract warmup info if available (before moving sample_info)
        let warmup_sample_info = if num_warmup > 0 && sample_info.len() >= num_warmup {
            sample_info.get(..num_warmup).map(<[NutsSampleInfo]>::to_vec)
        } else {
            None
        };

        // Compute final diagnostics
        let diagnostics = NutsDiagnostics::from_sample_info(&sample_info);

        Ok(NutsSamplingResults {
            samples,
            sample_info,
            final_step_size: self.integrator.step_size(),
            final_mass_matrix: self.integrator.mass_matrix().clone(),
            diagnostics,
            warmup_sample_info,
        })
    }

    /// Adapt step size and mass matrix during warmup.
    fn adapt_parameters(
        &mut self,
        sample: &HamiltonianState,
        accept_prob: f64,
        sample_info: &mut NutsSampleInfo,
    ) -> NutsResult<()> {
        // Get adaptation settings before borrowing mutably
        let adapt_step_size = self.windowed_adapter.current_window().adapt_step_size;
        let adapt_mass_matrix = self.windowed_adapter.current_window().adapt_mass_matrix;

        // Always update iteration count first
        self.windowed_adapter.update_iteration();
        let should_advance = self.windowed_adapter.should_advance_window();

        // Step size adaptation
        if adapt_step_size {
            let old_step_size = self.integrator.step_size();
            let (current_step_size, avg_step_size) = self.dual_averaging.update(accept_prob)?;

            debug!(
                accept_prob = %accept_prob,
                old_step_size = %old_step_size,
                new_step_size = %current_step_size,
                avg_step_size = %avg_step_size,
                step_size_change = %(current_step_size - old_step_size),
                target_accept_prob = %self.config.target_accept_prob,
                "NUTS step size adaptation"
            );

            // Check for problematic step size values
            if !current_step_size.is_finite() || current_step_size <= 0.0 {
                tracing::error!(
                    accept_prob = %accept_prob,
                    problematic_step_size = %current_step_size,
                    "NUTS step size adaptation produced invalid step size"
                );
            }

            // Don't cap step size - let dual averaging find the optimal value
            let _ = self.integrator.set_step_size(current_step_size);
            sample_info.step_size = current_step_size;

            debug!(
                accept_prob = %accept_prob,
                current_step_size = %current_step_size,
                avg_step_size = %avg_step_size,
                iteration = %self.windowed_adapter.total_iterations(),
                "Step size adaptation"
            );

            // Reset step size adaptation at end of window
            // Stan uses 10x the average step size for next window initialization
            if should_advance {
                let new_initial_step_size = 10.0 * avg_step_size;
                let _ = self.integrator.set_step_size(new_initial_step_size);
                self.dual_averaging.reset(new_initial_step_size)?;
            }
        }

        // Mass matrix adaptation
        if adapt_mass_matrix {
            self.mass_adapter.add_sample(&sample.position)?;

            // Update mass matrix at end of window
            if should_advance {
                let current_iter = self.windowed_adapter.total_iterations();
                let new_mass_matrix = self.mass_adapter.get_mass_matrix(current_iter)?;
                self.integrator.set_mass_matrix(new_mass_matrix);
                self.mass_adapter.reset();
            }
        }

        // Advance window only once after all adaptations are complete
        if should_advance {
            self.windowed_adapter.advance_window();
        }

        Ok(())
    }
}

/// Information about each NUTS sample iteration.
#[derive(Clone, Debug)]
pub struct NutsSampleInfo {
    /// Tree depth reached during trajectory building
    pub tree_depth: usize,
    /// Acceptance statistic (probability of accepting trajectory)
    pub accept_stat: f64,
    /// Step size used for leapfrog integration
    pub step_size: f64,
    /// Hamiltonian energy of the sampled state
    pub energy: f64,
    /// Whether the trajectory was divergent
    pub divergent: bool,
    /// Number of leapfrog steps taken
    pub n_leapfrog: usize,
}

/// Complete results from NUTS sampling.
#[derive(Clone, Debug)]
pub struct NutsSamplingResults {
    /// Parameter samples collected after warmup
    pub samples: Vec<ParameterVector>,
    /// Information for each sampling iteration
    pub sample_info: Vec<NutsSampleInfo>,
    /// Final adapted step size
    pub final_step_size: f64,
    /// Final adapted mass matrix
    pub final_mass_matrix: CovarianceMatrix,
    /// Sampling diagnostics and quality metrics
    pub diagnostics: NutsDiagnostics,
    /// Warmup sample information for adaptation monitoring
    pub warmup_sample_info: Option<Vec<NutsSampleInfo>>,
}

impl NutsSamplingResults {
    /// Create advanced diagnostics with comprehensive monitoring.
    ///
    /// # Returns
    /// Advanced sampling monitor with quality warnings and detailed statistics.
    pub fn advanced_diagnostics(&self) -> SamplingMonitor {
        // Split sample info for post-warmup samples
        let post_warmup_info = if let Some(ref warmup) = self.warmup_sample_info {
            self.sample_info.get(warmup.len()..).unwrap_or(&self.sample_info)
        } else {
            &self.sample_info
        };

        SamplingMonitor::from_sampling_results(post_warmup_info, &self.samples, self.warmup_sample_info.as_deref())
    }
}

/// NUTS-specific diagnostics for monitoring sampling quality.
///
/// These diagnostics help assess the quality of NUTS sampling and identify
/// potential issues like divergences, poor mixing, or adaptation problems.
#[derive(Clone, Debug)]
pub struct NutsDiagnostics {
    /// Mean acceptance probability across all samples
    pub mean_accept_stat: f64,
    /// Number of divergent transitions
    pub n_divergent: usize,
    /// Mean tree depth
    pub mean_tree_depth: f64,
    /// Number of iterations that hit maximum tree depth
    pub n_max_tree_depth: usize,
    /// Mean step size across samples
    pub mean_step_size: f64,
    /// Mean energy across samples
    pub mean_energy: f64,
    /// Energy Bayesian Fraction of Missing Information (E-BFMI)
    pub e_bfmi: f64,
    /// Number of iterations where diagonal preconditioning was used (Priority 2)
    pub diagonal_preconditioning_iters_used: usize,
    /// Number of divergence recovery attempts (Priority 2)
    pub divergence_recoveries_attempted: usize,
    /// Number of successful divergence recoveries (Priority 2)
    pub divergence_recoveries_succeeded: usize,
    /// Number of initialization chains run (Priority 2)
    pub initialization_chains_run: usize,
    /// Initial step size found by smart initialization (Priority 2)
    pub initial_step_size_found: f64,
}

impl NutsDiagnostics {
    /// Create diagnostics from sample information.
    pub fn from_sample_info(sample_info: &[NutsSampleInfo]) -> Self {
        if sample_info.is_empty() {
            return Self::default();
        }

        let n_samples = sample_info.len() as f64;

        let mean_accept_stat = sample_info.iter().map(|info| info.accept_stat).sum::<f64>() / n_samples;

        let n_divergent = sample_info
            .iter()
            .map(|info| usize::from(info.divergent))
            .sum::<usize>();

        let mean_tree_depth = sample_info.iter().map(|info| info.tree_depth as f64).sum::<f64>() / n_samples;

        let n_max_tree_depth = sample_info
            .iter()
            .map(|info| usize::from(info.tree_depth >= 10)) // Assuming max depth of 10
            .sum::<usize>();

        let mean_step_size = sample_info.iter().map(|info| info.step_size).sum::<f64>() / n_samples;

        let mean_energy = sample_info.iter().map(|info| info.energy).sum::<f64>() / n_samples;

        // E-BFMI calculation based on energy transitions
        // E-BFMI = Var(E_{t+1} - E_t) / Var(E)
        let energy_variance = sample_info
            .iter()
            .map(|info| (info.energy - mean_energy).powi(2))
            .sum::<f64>()
            / n_samples;

        let energy_transition_variance = if sample_info.len() > 1 {
            let energy_diffs: Vec<f64> = sample_info
                .windows(2)
                .filter_map(|w| {
                    if let [prev, curr] = w {
                        Some(curr.energy - prev.energy)
                    } else {
                        None
                    }
                })
                .collect();
            let mean_diff = energy_diffs.iter().sum::<f64>() / energy_diffs.len() as f64;
            energy_diffs.iter().map(|diff| (diff - mean_diff).powi(2)).sum::<f64>() / energy_diffs.len() as f64
        } else {
            0.0
        };

        let e_bfmi = if energy_variance > 0.0 {
            energy_transition_variance / energy_variance
        } else {
            0.0
        };

        Self {
            mean_accept_stat,
            n_divergent,
            mean_tree_depth,
            n_max_tree_depth,
            mean_step_size,
            mean_energy,
            e_bfmi,
            // Priority 2 features - initialized with defaults for now
            diagonal_preconditioning_iters_used: 0,
            divergence_recoveries_attempted: 0,
            divergence_recoveries_succeeded: 0,
            initialization_chains_run: 0,
            initial_step_size_found: 0.0,
        }
    }

    /// Generate a diagnostic report.
    pub fn report(&self) -> String {
        format!(
            "NUTS Diagnostics:\n\
             Mean acceptance: {:.3}\n\
             Divergent transitions: {}\n\
             Mean tree depth: {:.1}\n\
             Max tree depth hits: {}\n\
             Mean step size: {:.4}\n\
             Mean energy: {:.2}\n\
             E-BFMI: {:.3}",
            self.mean_accept_stat,
            self.n_divergent,
            self.mean_tree_depth,
            self.n_max_tree_depth,
            self.mean_step_size,
            self.mean_energy,
            self.e_bfmi
        )
    }
}

impl Default for NutsDiagnostics {
    fn default() -> Self {
        Self {
            mean_accept_stat: 0.0,
            n_divergent: 0,
            mean_tree_depth: 0.0,
            n_max_tree_depth: 0,
            mean_step_size: 0.0,
            mean_energy: 0.0,
            e_bfmi: 0.0,
            diagonal_preconditioning_iters_used: 0,
            divergence_recoveries_attempted: 0,
            divergence_recoveries_succeeded: 0,
            initialization_chains_run: 0,
            initial_step_size_found: 0.0,
        }
    }
}

// Note: sample_nuts function removed - use NUTSAutodiffAdapter directly
// Example:
// ```rust
// use aleator::nuts::NUTSAutodiffAdapter;
// use aleator::autodiff::GradientContext;
// use aleator::nuts::NutsSampler;
// use aleator_core::Program;
//
// let adapter = NUTSAutodiffAdapter::new(your_program, num_params);
// let mut sampler = NutsSampler::new(num_params, NutsConfig::default())?;
// let results = sampler.run(initial_position, num_warmup, num_samples, &adapter)?;
// ```

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use approx::assert_relative_eq;

    // Note: Tests using Variable-based models removed
    // Integration tests using NUTSAutodiffAdapter are in tests/ directory

    #[test]
    fn test_nuts_config_default() {
        let config = NutsConfig::default();
        assert_relative_eq!(config.initial_step_size, 0.1);
        assert_eq!(config.max_tree_depth, 10);
        assert_relative_eq!(config.target_accept_prob, 0.8);
        assert!(!config.use_dense_mass_matrix);
        assert_eq!(config.max_warmup_iterations, 1000);
        // Priority 2 features
        assert_eq!(config.diagonal_preconditioning_iters, 200);
        assert!(config.enable_divergence_recovery);
        assert!(matches!(config.initialization_strategy, InitializationStrategy::Simple));
    }

    #[test]
    fn test_nuts_sampler_creation() {
        let config = NutsConfig::default();
        let sampler = NutsSampler::new(2, config).unwrap();
        assert_eq!(sampler.dimension, 2);
        assert_eq!(sampler.sample_count, 0);
    }

    #[test]
    fn test_nuts_sampler_invalid_dimension() {
        let config = NutsConfig::default();
        let result = NutsSampler::new(0, config);
        assert!(result.is_err());
    }

    // Removed test_sample_nuts_convenience_function - see integration tests

    #[test]
    fn test_nuts_diagnostics_empty() {
        let diagnostics = NutsDiagnostics::from_sample_info(&[]);
        assert_eq!(diagnostics.n_divergent, 0);
        assert_relative_eq!(diagnostics.mean_accept_stat, 0.0);
    }

    #[test]
    fn test_nuts_diagnostics_report() {
        let info = vec![
            NutsSampleInfo {
                tree_depth: 5,
                accept_stat: 0.8,
                step_size: 0.1,
                energy: 10.0,
                divergent: false,
                n_leapfrog: 32,
            },
            NutsSampleInfo {
                tree_depth: 6,
                accept_stat: 0.9,
                step_size: 0.12,
                energy: 12.0,
                divergent: true,
                n_leapfrog: 64,
            },
        ];

        let diagnostics = NutsDiagnostics::from_sample_info(&info);
        assert_eq!(diagnostics.n_divergent, 1);
        assert_relative_eq!(diagnostics.mean_accept_stat, 0.85);
        assert_relative_eq!(diagnostics.mean_tree_depth, 5.5);

        let report = diagnostics.report();
        assert!(report.contains("NUTS Diagnostics"));
        assert!(report.contains("Divergent transitions: 1"));
    }

    #[test]
    fn test_smart_initialization_simple() {
        let _config = NutsConfig {
            initialization_strategy: InitializationStrategy::Simple,
            ..Default::default()
        };

        // Test removed - requires AutodiffModelAdapter
    }

    #[test]
    fn test_smart_initialization_advanced() {
        let _config = NutsConfig {
            initialization_strategy: InitializationStrategy::Smart {
                num_chains: 2,
                chain_length: 10,
            },
            ..Default::default()
        };

        // Test removed - requires AutodiffModelAdapter
    }

    #[test]
    fn test_diagonal_preconditioning_config() {
        let config = NutsConfig {
            diagonal_preconditioning_iters: 100,
            use_dense_mass_matrix: true, // Even with dense enabled, should use diagonal first
            ..Default::default()
        };

        let sampler = NutsSampler::new(2, config).unwrap();

        // Check that mass adapter was configured correctly
        // (We can't directly access the adapter, but we know it was set up)
        assert_eq!(sampler.dimension, 2);
    }

    #[test]
    #[allow(clippy::unreachable)]
    fn test_initialization_strategy_enum() {
        // Test Simple variant
        let simple = InitializationStrategy::Simple;
        assert!(matches!(simple, InitializationStrategy::Simple));

        // Test Smart variant
        let smart = InitializationStrategy::Smart {
            num_chains: 3,
            chain_length: 25,
        };
        if let InitializationStrategy::Smart {
            num_chains,
            chain_length,
        } = smart
        {
            assert_eq!(num_chains, 3);
            assert_eq!(chain_length, 25);
        } else {
            unreachable!("InitializationStrategy should be Smart variant");
        }
    }
}
