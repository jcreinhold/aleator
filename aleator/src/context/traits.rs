//! Traits for probabilistic contexts to enable different inference algorithms
//!
//! This design separates the user-facing API (traits) from the implementation
//! details of specific inference algorithms. MCMC and SMC have fundamentally
//! different requirements for tracking program execution, but users shouldn't
//! need to care about these differences.

use crate::address::{Address, IntoAddress};
use crate::context::{ContextError, ExecutionTrace};
use aleator_core::distributions::Distribution;

/// Core trait for probabilistic contexts
///
/// This trait defines the minimal interface that all probabilistic programs
/// need: sampling from distributions and observing data. Inference algorithms
/// implement this trait with their specific tracking mechanisms.
pub trait ProbabilisticContext {
    /// Sample from a distribution
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution;
    
    /// Observe data given a distribution
    fn observe<A, D>(&mut self, address: A, distribution: &D, observed_value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution;
    
    /// Get the total log probability
    fn log_prob(&self) -> f64;
}

/// Extended trait for contexts that track observation likelihoods separately
///
/// Required for Sequential Monte Carlo and other algorithms that need to
/// distinguish between prior probabilities and observation likelihoods.
pub trait ObservationTrackingContext: ProbabilisticContext {
    /// Get the log likelihood of observations only (excluding priors)
    fn observation_log_likelihood(&self) -> f64;
    
    /// Get the log prior probability only (excluding observations)
    fn prior_log_prob(&self) -> f64;
    
    /// Mark a checkpoint for tracking incremental updates
    fn checkpoint(&mut self);
    
    /// Get observation log likelihood since last checkpoint
    fn observation_log_likelihood_since_checkpoint(&self) -> f64;
}

/// Trait for execution traces
///
/// Different inference algorithms need different trace representations:
/// - MCMC: Only parameters, optimized for millions of updates
/// - SMC: Parameters + observation tracking for likelihood computation
pub trait ExecutionTraceT: Clone {
    /// Get the total log probability
    fn total_log_prob(&self) -> f64;
    
    /// Update total log probability by a delta
    fn update_total_log_prob_delta(&mut self, delta: f64);
    
    /// Get value at an address if it exists
    fn get(&self, address: &Address) -> Option<&crate::context::SampleSite>;
    
    /// Clear the trace
    fn clear(&mut self);
}

/// MCMC-specific context implementation
///
/// Optimized for parameter-only storage with millions of updates.
/// This is the current `Context` implementation.
pub struct MCMCContext {
    // Current implementation moved here
}

/// SMC-specific context implementation
///
/// Tracks observation likelihoods separately for correct weight updates.
pub struct SMCContext {
    /// Parameters and their log probabilities
    trace: SMCExecutionTrace,
    /// Random number generator
    rng: fastrand::Rng,
    /// Current observation log likelihood
    observation_log_likelihood: f64,
    /// Prior log probability
    prior_log_prob: f64,
    /// Checkpoint for incremental updates
    checkpoint_obs_log_lik: f64,
}

/// SMC-specific execution trace
///
/// Unlike MCMC, SMC needs to track both parameters and observation likelihoods.
pub struct SMCExecutionTrace {
    /// Parameters (address -> (value, log_prob))
    parameters: fxhash::FxHashMap<Address, (f64, f64)>,
    /// Total log probability
    total_log_prob: f64,
    /// Observation log likelihood
    observation_log_likelihood: f64,
}

impl ProbabilisticContext for SMCContext {
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let addr = address.into_address();
        
        // Check if we're replaying
        if let Some((value, _)) = self.trace.parameters.get(&addr) {
            // Replaying - return existing value, no probability update
            Ok(*value)
        } else {
            // New sample
            let value = distribution.sample(&mut self.rng);
            let log_prob = distribution.log_prob(value);
            
            self.trace.parameters.insert(addr, (value, log_prob));
            self.trace.total_log_prob += log_prob;
            self.prior_log_prob += log_prob;
            
            Ok(value)
        }
    }
    
    fn observe<A, D>(&mut self, _address: A, distribution: &D, observed_value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let log_lik = distribution.log_prob(observed_value);
        
        self.observation_log_likelihood += log_lik;
        self.trace.observation_log_likelihood += log_lik;
        self.trace.total_log_prob += log_lik;
        
        Ok(())
    }
    
    fn log_prob(&self) -> f64 {
        self.trace.total_log_prob
    }
}

impl ObservationTrackingContext for SMCContext {
    fn observation_log_likelihood(&self) -> f64 {
        self.observation_log_likelihood
    }
    
    fn prior_log_prob(&self) -> f64 {
        self.prior_log_prob
    }
    
    fn checkpoint(&mut self) {
        self.checkpoint_obs_log_lik = self.observation_log_likelihood;
    }
    
    fn observation_log_likelihood_since_checkpoint(&self) -> f64 {
        self.observation_log_likelihood - self.checkpoint_obs_log_lik
    }
}