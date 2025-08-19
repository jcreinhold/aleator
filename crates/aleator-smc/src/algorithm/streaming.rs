//! Streaming Sequential Monte Carlo algorithm implementation
//!
//! Provides online inference capability where observations are processed
//! one at a time, maintaining state between calls.

use super::batch::SMC;
use crate::api::error::SMCError;
use crate::engine::context::SMCContext;
use crate::{
    api::config::SMCConfig,
    api::result::{SMCResult, SMCStep},
    engine::particle::ParticleSet,
    engine::weights::{effective_sample_size, normalize_log_weights, should_resample},
    resampling::AncestorTracker,
};
use aleator_core::ContextError;
use aleator_core::sampling::new_rng_seeded;
use tracing::{info, trace, warn};

/// Streaming SMC interface for online inference
///
/// Processes observations one at a time, maintaining state between calls.
/// Suitable for:
/// - Online/real-time inference
/// - Streaming data applications
/// - Systems with memory constraints
/// - Adaptive monitoring scenarios
pub struct StreamingSMC<T> {
    pub(crate) particles: ParticleSet<T>,
    pub(crate) config: SMCConfig,
    pub(crate) rng: fastrand::Rng,
    pub(crate) log_marginal_likelihood: f64,
    pub(crate) time_step: usize,
    pub(crate) ancestry: Option<AncestorTracker>,
}

impl<T: Clone> StreamingSMC<T> {
    /// Create new streaming SMC instance
    ///
    /// # Errors
    ///
    /// Returns an error if configuration validation fails
    pub fn new(config: SMCConfig) -> Result<Self, SMCError> {
        config.validate().map_err(|e| SMCError::Configuration(e.into()))?;

        let seed = config.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(42)
        });

        let ancestry = if config.store_genealogy {
            Some(AncestorTracker::new(config.particles))
        } else {
            None
        };

        Ok(Self {
            particles: ParticleSet::with_capacity(config.particles),
            config,
            rng: new_rng_seeded(seed),
            log_marginal_likelihood: 0.0,
            time_step: 0,
            ancestry,
        })
    }

    /// Process a single observation
    ///
    /// Advances the particle filter by one time step with a new observation.
    /// This enables online inference where observations arrive sequentially.
    ///
    /// # Returns
    ///
    /// An `SMCStep` containing:
    /// - Current particles and weights
    /// - Marginal likelihood increment for this step
    /// - Whether resampling occurred
    /// - Current ESS
    ///
    /// # Errors
    ///
    /// Returns an error if particle advancement fails
    pub fn step<F, O>(&mut self, program: F, observation: &O) -> Result<SMCStep<T>, SMCError>
    where
        F: Fn(&mut SMCContext, &O, Option<&T>, usize) -> Result<T, ContextError> + Send + Sync,
        T: Send + Sync,
        O: Sync,
    {
        trace!("StreamingSMC: Processing observation at time {}", self.time_step);

        // Get number of threads to use
        let num_threads = self.config.num_threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZero::get)
                .unwrap_or(4)
        });

        // First observation - initialize particles
        if self.time_step == 0 {
            SMC::initialize_particles(
                &mut self.particles,
                program,
                observation,
                0,
                self.config.particles,
                &mut self.rng,
                self.config.parallel_execution,
                num_threads,
            )?;
        } else {
            // Advance existing particles
            SMC::advance_particles(
                &mut self.particles,
                program,
                observation,
                self.time_step,
                self.config.parallel_execution,
                num_threads,
            )?;
        }

        // Normalize weights and update marginal likelihood
        let log_increment = normalize_log_weights(self.particles.weights_mut());

        // Update marginal likelihood
        if self.time_step == 0 {
            // Initial step includes 1/N factor
            let n_particles_f64 = self.config.particles as f64;
            self.log_marginal_likelihood += log_increment - n_particles_f64.ln();
        } else {
            self.log_marginal_likelihood += log_increment;
        }

        // Compute ESS
        let ess = effective_sample_size(self.particles.weights());

        // Check if resampling needed
        let resampled = if should_resample(self.particles.weights(), self.config.resampling_threshold) {
            trace!("StreamingSMC: Resampling at step {} (ESS = {:.1})", self.time_step, ess);

            // Perform resampling
            let strategy = self.config.resampling_strategy.strategy();
            let indices = strategy.resample(
                &self.particles.weights().iter().map(|&lw| lw.exp()).collect::<Vec<_>>(),
                &mut self.rng,
            );

            // Track ancestry if enabled
            if let Some(ref mut tracker) = self.ancestry
                && let Err(e) = tracker.record_resampling(&indices)
            {
                warn!("Failed to record ancestry: {}", e);
            }

            // Resample particles
            SMC::resample_particles(&mut self.particles, &indices);
            true
        } else {
            false
        };

        // Invoke progress callback if provided
        if let Some(ref callback) = self.config.progress_callback
            && !callback(self.time_step, self.config.particles, ess, resampled)
        {
            info!(
                "StreamingSMC terminated early by progress callback at step {}",
                self.time_step
            );
            return Err(SMCError::Algorithm("Terminated by progress callback".to_string()));
        }

        // Increment time step
        self.time_step = self.time_step.saturating_add(1);

        // Extract current particles for the step result
        let current_particles = (0..self.particles.len())
            .filter_map(|i| self.particles.get(i))
            .collect();

        Ok(SMCStep {
            particles: current_particles,
            log_likelihood_increment: log_increment,
            ess_before_resampling: ess,
            resampled,
            time: self.time_step.saturating_sub(1), // Report the step we just processed
        })
    }

    /// Get current state
    #[must_use]
    pub fn current_state(&self) -> SMCResult<T> {
        SMCResult {
            particles: (0..self.particles.len())
                .filter_map(|i| self.particles.get(i))
                .collect(),
            log_marginal_likelihood: self.log_marginal_likelihood,
            resampling_times: vec![],       // Would track this
            effective_sample_sizes: vec![], // Would track this
            ancestry: self.ancestry.clone(),
            elapsed_seconds: 0.0, // Would track this
            num_observations: self.time_step,
        }
    }
}
