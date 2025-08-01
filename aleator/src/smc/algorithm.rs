//! Core Sequential Monte Carlo algorithm implementation
//!
//! Provides the main SMC sampler that orchestrates particle evolution,
//! weight updates, and resampling across sequential observations.

use super::context::SMCContext;
use super::error::SMCError;
use super::{
    config::SMCConfig,
    particle::{Particle, ParticleSet},
    resampling::AncestorTracker,
    result::{SMCResult, SMCStep},
    weights::{effective_sample_size, normalize_log_weights, should_resample},
};
use aleator_core::ContextError;
use aleator_core::sampling::new_rng_seeded;
use rayon::prelude::*;
use std::time::Instant;
use tracing::{info, trace, warn};

/// Sequential Monte Carlo sampler
///
/// Implements particle filtering for sequential inference in probabilistic models.
/// Particularly effective for:
/// - State-space models
/// - Online/streaming inference
/// - Non-Markovian dependencies
/// - Model evidence computation
#[derive(Debug, Clone)]
pub struct SMC {
    /// Configuration (stored for convenience, not used directly)
    _config: Option<SMCConfig>,
}

impl Default for SMC {
    fn default() -> Self {
        Self::new()
    }
}

impl SMC {
    /// Create a new SMC sampler
    #[must_use]
    pub const fn new() -> Self {
        Self { _config: None }
    }

    /// Run SMC inference on a sequence of observations
    ///
    /// # Arguments
    ///
    /// - `program`: Function that defines the probabilistic model. Takes a context
    ///   and observation, returns a value of type T.
    /// - `observations`: Sequence of observations to condition on
    /// - `config`: SMC configuration
    ///
    /// # Returns
    ///
    /// `SMCResult` containing final particles, weights, and diagnostics
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Configuration validation fails
    /// - Context operations fail during particle initialization or advancement
    /// - Thread pool configuration fails
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let smc = SMC::new();
    /// let result = smc.run(
    ///     |ctx, obs, t| {
    ///         let state = if t == 0 {
    ///             ctx.sample("x0", &normal(0.0, 1.0))?
    ///         } else {
    ///             let prev = ctx.sample(("x", t-1), &normal(0.0, 0.0))?;
    ///             ctx.sample(("x", t), &normal(prev, 1.0))?
    ///         };
    ///         ctx.observe("obs", &normal(state, 0.1), *obs)?;
    ///         Ok(state)
    ///     },
    ///     &observations,
    ///     SMCConfig::default()
    /// )?;
    /// ```
    pub fn run<F, T, O>(&self, program: F, observations: &[O], config: &SMCConfig) -> Result<SMCResult<T>, SMCError>
    where
        F: Fn(&mut SMCContext, &O, Option<&T>, usize) -> Result<T, ContextError> + Send + Sync,
        T: Clone + Send + Sync,
        O: Sync,
    {
        // Validate configuration
        config.validate().map_err(|e| SMCError::Configuration(e.into()))?;

        let start_time = Instant::now();
        let n_particles = config.particles;
        let n_obs = observations.len();

        info!("Starting SMC with {} particles for {} observations", n_particles, n_obs);

        // Initialize particles and diagnostic storage
        let mut particles = ParticleSet::with_capacity(n_particles);
        let mut log_marginal_likelihood = 0.0;
        let mut resampling_times = Vec::new();
        let mut effective_sample_sizes = Vec::with_capacity(n_obs);
        let mut ancestry = if config.store_genealogy {
            Some(AncestorTracker::new(n_particles))
        } else {
            None
        };

        // Initialize RNG
        let seed = config.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(42)
        });
        let mut rng = new_rng_seeded(seed);

        // Configure parallel execution
        if let Some(threads) = config.num_threads {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok(); // Ignore error if pool already exists
        }

        // Process each observation
        for (t, observation) in observations.iter().enumerate() {
            if config.progress && t % std::cmp::max(1, n_obs / 20) == 0 {
                info!(
                    "Processing observation {}/{} ({:.1}%)",
                    t + 1,
                    n_obs,
                    100.0 * f64::from((t + 1) as u32) / f64::from(n_obs as u32)
                );
            }

            // Advance particles
            if t == 0 {
                // Initialize particles
                Self::initialize_particles(
                    &mut particles,
                    &program,
                    observation,
                    0, // time = 0 for first observation
                    n_particles,
                    &mut rng,
                    config.parallel_execution,
                )?;
            } else {
                // Advance existing particles
                Self::advance_particles(&mut particles, &program, observation, t, config.parallel_execution)?;
            }

            // Normalize weights and update marginal likelihood
            let log_increment = normalize_log_weights(particles.weights_mut());

            trace!(
                "Step {}: log increment = {:.6}, current ML = {:.6}",
                t, log_increment, log_marginal_likelihood
            );

            // Add marginal likelihood increment with 1/N factor for initialization step
            if t == 0 {
                // For initialization: log(1/N * Σᵢ p(y₀|x₀ⁱ)) = log(Σᵢ p(y₀|x₀ⁱ)) - log(N)
                let n_particles_f64 = n_particles as f64;
                let ml_increment = log_increment - n_particles_f64.ln();
                log_marginal_likelihood += ml_increment;
            } else {
                // For subsequent steps: log(Σᵢ wᵢ) where weights already include previous normalization
                log_marginal_likelihood += log_increment;
            }

            trace!("Step {}: log likelihood increment = {:.4}", t, log_increment);

            // Compute ESS
            let ess = effective_sample_size(particles.weights());
            effective_sample_sizes.push(ess);

            // Check if resampling needed
            if should_resample(particles.weights(), config.resampling_threshold) {
                trace!("Resampling at step {} (ESS = {:.1})", t, ess);

                // Perform resampling
                let strategy = config.resampling_strategy.strategy();
                let indices = strategy.resample(
                    &particles.weights().iter().map(|&lw| lw.exp()).collect::<Vec<_>>(),
                    &mut rng,
                );

                // Track ancestry
                if let Some(ref mut tracker) = ancestry {
                    if let Err(e) = tracker.record_resampling(&indices) {
                        warn!("Failed to record ancestry: {}", e);
                    }
                }

                // Resample particles
                Self::resample_particles(&mut particles, &indices);
                resampling_times.push(t);
            }
        }

        // No need to normalize again - weights are already normalized after last observation
        // If resampling occurred at the last step, weights are uniform (log 0.0)
        // If not, they were normalized after the weight update

        // Extract final particles
        let final_particles = (0..particles.len()).filter_map(|i| particles.get(i)).collect();

        let elapsed_seconds = start_time.elapsed().as_secs_f64();

        info!(
            "SMC completed in {:.3}s. Log marginal likelihood: {:.4}",
            elapsed_seconds, log_marginal_likelihood
        );

        Ok(SMCResult {
            particles: final_particles,
            log_marginal_likelihood,
            resampling_times,
            effective_sample_sizes,
            ancestry,
            elapsed_seconds,
            num_observations: n_obs,
        })
    }

    /// Initialize particles for the first observation
    fn initialize_particles<F, T, O>(
        particles: &mut ParticleSet<T>,
        program: F,
        observation: &O,
        time: usize,
        n_particles: usize,
        rng: &mut fastrand::Rng,
        parallel: bool,
    ) -> Result<(), SMCError>
    where
        F: Fn(&mut SMCContext, &O, Option<&T>, usize) -> Result<T, ContextError> + Send + Sync,
        T: Clone + Send + Sync,
        O: Sync,
    {
        trace!("Initializing {} particles", n_particles);

        if parallel {
            // Parallel initialization
            let seeds: Vec<u64> = (0..n_particles).map(|_| rng.u64(..)).collect();

            let results: Vec<_> = seeds
                .par_iter()
                .map(|&seed| {
                    let mut ctx = SMCContext::with_seed(seed);

                    match program(&mut ctx, observation, None, time) {
                        Ok(value) => {
                            // SMCContext tracks observation likelihood for us!
                            let obs_log_lik = ctx.observation_log_likelihood();

                            // Particles start with log weight = observation likelihood
                            // The marginal likelihood calculation handles the 1/N factor
                            Ok(Particle {
                                trace: ctx.clone_trace(),
                                log_weight: obs_log_lik,
                                value,
                            })
                        }
                        Err(e) => Err(e),
                    }
                })
                .collect();

            // Add successful particles
            for result in results {
                match result {
                    Ok(particle) => particles.push(particle),
                    Err(e) => {
                        warn!("Particle initialization failed: {}", e);
                        // Create a particle with -inf weight
                        let mut ctx = SMCContext::new();
                        if let Ok(value) = program(&mut ctx, observation, None, time) {
                            particles.push(Particle {
                                trace: ctx.clone_trace(),
                                log_weight: f64::NEG_INFINITY,
                                value,
                            });
                        } else {
                            return Err(SMCError::Context(e));
                        }
                    }
                }
            }
        } else {
            // Sequential initialization
            for i in 0..n_particles {
                let mut ctx = SMCContext::with_seed(rng.u64(..));

                match program(&mut ctx, observation, None, time) {
                    Ok(value) => {
                        // Particles start with log weight = observation likelihood
                        // The marginal likelihood calculation handles the 1/N factor
                        let obs_log_lik = ctx.observation_log_likelihood();

                        particles.push(Particle {
                            trace: ctx.clone_trace(),
                            log_weight: obs_log_lik,
                            value,
                        });
                    }
                    Err(e) => {
                        warn!("Particle {} initialization failed: {}", i, e);
                        // Try once more with different seed
                        let mut ctx = SMCContext::with_seed(rng.u64(..));
                        match program(&mut ctx, observation, None, time) {
                            Ok(value) => {
                                particles.push(Particle {
                                    trace: ctx.clone_trace(),
                                    log_weight: f64::NEG_INFINITY,
                                    value,
                                });
                            }
                            Err(e) => return Err(SMCError::Context(e)),
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Advance particles with new observation
    ///
    /// With `SMCContext`, we can cleanly track observation likelihoods
    /// without complex trace manipulation.
    fn advance_particles<F, T, O>(
        particles: &mut ParticleSet<T>,
        program: F,
        observation: &O,
        time: usize,
        parallel: bool,
    ) -> Result<(), SMCError>
    where
        F: Fn(&mut SMCContext, &O, Option<&T>, usize) -> Result<T, ContextError> + Send + Sync,
        T: Clone + Send + Sync,
        O: Sync,
    {
        trace!("Advancing {} particles", particles.len());

        if parallel {
            // Extract data for parallel processing
            let mut traces = Vec::with_capacity(particles.len());
            let mut values = Vec::with_capacity(particles.len());
            let mut log_weights = Vec::with_capacity(particles.len());

            for i in 0..particles.len() {
                if let Some(p) = particles.get(i) {
                    traces.push(p.trace);
                    values.push(p.value);
                    log_weights.push(p.log_weight);
                }
            }

            // Process in parallel
            let results: Vec<_> = traces
                .into_par_iter()
                .zip(values.into_par_iter())
                .zip(log_weights.into_par_iter())
                .map(|((trace, old_value), old_weight)| {
                    // Create SMCContext with replay trace
                    let mut ctx = SMCContext::new();
                    ctx.set_replay_trace(trace);

                    // Reset observation likelihood to track only new observation
                    ctx.reset_observation_likelihood();

                    match program(&mut ctx, observation, Some(&old_value), time) {
                        Ok(new_value) => {
                            // Get observation likelihood for this step
                            let obs_log_lik = ctx.observation_log_likelihood();
                            let new_log_weight = old_weight + obs_log_lik;

                            (ctx.clone_trace(), new_log_weight, new_value)
                        }
                        Err(e) => {
                            warn!("Particle failed to advance: {}", e);
                            (ctx.clone_trace(), f64::NEG_INFINITY, old_value)
                        }
                    }
                })
                .collect();

            // Update particles
            particles.clear();
            for (trace, log_weight, value) in results {
                particles.push(Particle {
                    trace,
                    log_weight,
                    value,
                });
            }
        } else {
            // Sequential processing
            let mut new_particles = Vec::with_capacity(particles.len());

            for i in 0..particles.len() {
                if let Some(p) = particles.get(i) {
                    // Create SMCContext with replay trace
                    let mut ctx = SMCContext::new();
                    ctx.set_replay_trace(p.trace.clone());
                    ctx.reset_observation_likelihood();

                    match program(&mut ctx, observation, Some(&p.value), time) {
                        Ok(new_value) => {
                            // Get observation likelihood for this step
                            let obs_log_lik = ctx.observation_log_likelihood();
                            let new_log_weight = p.log_weight + obs_log_lik;

                            new_particles.push(Particle {
                                trace: ctx.clone_trace(),
                                log_weight: new_log_weight,
                                value: new_value,
                            });
                        }
                        Err(e) => {
                            warn!("Particle {} failed: {}", i, e);
                            new_particles.push(Particle {
                                trace: p.trace.clone(),
                                log_weight: f64::NEG_INFINITY,
                                value: p.value.clone(),
                            });
                        }
                    }
                }
            }

            // Replace particles
            particles.clear();
            for particle in new_particles {
                particles.push(particle);
            }
        }

        Ok(())
    }

    /// Resample particles according to indices
    fn resample_particles<T: Clone>(particles: &mut ParticleSet<T>, indices: &[usize]) {
        trace!("Resampling {} particles", indices.len());

        // Create new particle set
        let mut new_particles = ParticleSet::with_capacity(particles.capacity());

        // After resampling, all particles have equal weight
        // In log space, we represent equal weights as 0.0 since we'll normalize anyway
        for &idx in indices {
            if let Some(p) = particles.get(idx) {
                new_particles.push(Particle {
                    trace: p.trace,
                    log_weight: 0.0, // Reset to equal (log) weights
                    value: p.value,
                });
            }
        }

        // Replace old particles
        *particles = new_particles;
    }
}

/// Streaming SMC interface for online inference
///
/// Processes observations one at a time, maintaining state between calls.
pub struct StreamingSMC<T> {
    particles: ParticleSet<T>,
    _config: SMCConfig,
    _rng: fastrand::Rng,
    log_marginal_likelihood: f64,
    time_step: usize,
    ancestry: Option<AncestorTracker>,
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
            _config: config,
            _rng: new_rng_seeded(seed),
            log_marginal_likelihood: 0.0,
            time_step: 0,
            ancestry,
        })
    }

    /// Process a single observation
    ///
    /// # Errors
    ///
    /// Returns an error indicating that streaming SMC is not yet implemented
    pub fn step<F, O>(&mut self, _program: F, _observation: &O) -> Result<SMCStep<T>, SMCError>
    where
        F: Fn(&mut SMCContext, O, Option<&T>, usize) -> Result<T, ContextError>,
        T: Send + Sync,
    {
        // Similar logic to SMC::run but for single step
        // Implementation details omitted for brevity

        Err(SMCError::Configuration("Streaming SMC not yet implemented".into()))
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

#[cfg(test)]
mod tests {
    #![allow(clippy::trivially_copy_pass_by_ref)]
    #![allow(clippy::expect_used)]
    use super::*;
    use aleator_core::{Context, auto, distributions::normal};

    #[test]
    fn test_smc_basic() {
        // Simple state-space model
        fn model(ctx: &mut SMCContext, obs: &f64, prev_state: Option<&f64>, _t: usize) -> Result<f64, ContextError> {
            // Proper sequential state-space model using previous particle value
            let state = match prev_state {
                None => {
                    // Initial state at t=0: sample from prior
                    ctx.sample("state", &normal(0.0, 1.0))?
                }
                Some(&prev) => {
                    // State evolution at t>0: condition on previous state
                    // This is a simple random walk: x_t = x_{t-1} + noise
                    // Use the SAME address as initialization for trace replay to work
                    ctx.sample("state", &normal(prev, 0.1))?
                }
            };

            // Observe current state with measurement noise (unique per time step)
            ctx.observe(auto(), &normal(state, 0.1), *obs)?;
            Ok(state)
        }

        let observations = vec![0.5, 0.8, 1.0];
        let config = SMCConfig::new(100).seed(42);
        let smc = SMC::new();

        let result = smc
            .run(model, &observations, &config)
            .expect("SMC run should succeed in test");

        assert_eq!(result.particles.len(), 100);
        assert_eq!(result.num_observations, 3);

        assert!(
            result.log_marginal_likelihood.is_finite(),
            "Log marginal likelihood is not finite: {}",
            result.log_marginal_likelihood
        );
    }
}
