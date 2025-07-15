//! Context-based execution system for probabilistic programs.
//!
//! This module implements the core execution context that handles program state,
//! trace recording, and random number generation in a thread-safe, idiomatic way.

use crate::scalar::Scalar;
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use thiserror::Error;

/// Error type for context operations.
#[derive(Debug, Error)]
pub enum ContextError {
    /// Address not found in trace.
    #[error("Address not found: {0}")]
    AddressNotFound(String),

    /// Duplicate address in trace.
    #[error("Duplicate address: {0}")]
    DuplicateAddress(String),

    /// Invalid trace state.
    #[error("Invalid trace state: {0}")]
    InvalidState(String),

    /// Invalid log probability (NaN or negative infinity).
    #[error("Invalid log probability: {0} (must be finite and not -inf)")]
    InvalidLogProb(f64),

    /// Numerical instability detected.
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    /// Distribution error.
    #[error("Distribution error: {0}")]
    Distribution(String),

    /// RNG error.
    #[error("RNG error: {0}")]
    Rng(String),
}

/// Information about a distribution for trace recording.
#[derive(Debug, Clone)]
pub struct DistributionInfo {
    /// Type name of the distribution (e.g., "Normal", "Beta").
    pub type_name: String,

    /// Parameters of the distribution (e.g., [mean, std] for Normal).
    pub parameters: Vec<f64>,
}

impl DistributionInfo {
    /// Creates new distribution info.
    pub fn new(type_name: impl Into<String>, parameters: Vec<f64>) -> Self {
        Self {
            type_name: type_name.into(),
            parameters,
        }
    }
}

/// A sample site in the execution trace.
#[derive(Debug, Clone)]
pub struct SampleSite<S: Scalar> {
    /// Hierarchical address of this site (e.g., "model.layer1.weight").
    pub address: String,

    /// Sampled value.
    pub value: S,

    /// Log probability of the value under the distribution.
    pub log_prob: S,

    /// Information about the distribution.
    pub dist_info: DistributionInfo,

    /// Whether this is an observed value (conditioning).
    pub is_observed: bool,
}

impl<S: Scalar> SampleSite<S> {
    /// Creates a new sample site.
    pub const fn new(address: String, value: S, log_prob: S, dist_info: DistributionInfo, is_observed: bool) -> Self {
        Self {
            address,
            value,
            log_prob,
            dist_info,
            is_observed,
        }
    }
}

/// Execution trace that records all sample sites during program execution.
#[derive(Debug, Clone)]
pub struct ExecutionTrace<S: Scalar> {
    /// Map from addresses to sample sites.
    sites: HashMap<String, SampleSite<S>>,

    /// Order in which sites were visited.
    order: Vec<String>,

    /// Total log probability of the trace.
    total_log_prob: S,
}

impl<S: Scalar> ExecutionTrace<S> {
    /// Creates a new empty trace.
    pub fn new() -> Self {
        Self {
            sites: HashMap::new(),
            order: Vec::new(),
            total_log_prob: S::zero(),
        }
    }

    /// Creates a new trace with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            sites: HashMap::with_capacity(capacity),
            order: Vec::with_capacity(capacity),
            total_log_prob: S::zero(),
        }
    }

    /// Adds a sample site to the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists in the trace.
    pub fn add_site(&mut self, site: SampleSite<S>) -> Result<(), ContextError> {
        if self.sites.contains_key(&site.address) {
            return Err(ContextError::DuplicateAddress(site.address));
        }

        #[allow(clippy::arithmetic_side_effects)]
        {
            self.total_log_prob = self.total_log_prob + site.log_prob;
        }
        self.order.push(site.address.clone());
        self.sites.insert(site.address.clone(), site);

        Ok(())
    }

    /// Gets a sample site by address.
    pub fn get(&self, address: &str) -> Option<&SampleSite<S>> {
        self.sites.get(address)
    }

    /// Gets a mutable reference to a sample site by address.
    pub fn get_mut(&mut self, address: &str) -> Option<&mut SampleSite<S>> {
        self.sites.get_mut(address)
    }

    /// Returns whether the trace contains the given address.
    pub fn contains(&self, address: &str) -> bool {
        self.sites.contains_key(address)
    }

    /// Returns the number of sites in the trace.
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Returns whether the trace is empty.
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Returns the total log probability of the trace.
    pub const fn total_log_prob(&self) -> S {
        self.total_log_prob
    }

    /// Returns an iterator over the sites in execution order.
    pub fn iter(&self) -> impl Iterator<Item = &SampleSite<S>> {
        self.order.iter().filter_map(move |addr| self.sites.get(addr))
    }

    /// Returns an iterator over addresses and sites.
    pub fn iter_sites(&self) -> impl Iterator<Item = (&String, &SampleSite<S>)> {
        self.sites.iter()
    }

    /// Clears all sites from the trace.
    pub fn clear(&mut self) {
        self.sites.clear();
        self.order.clear();
        self.total_log_prob = S::zero();
    }

    /// Validates the numerical stability of the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if any log probability is not finite.
    pub fn validate(&self) -> Result<(), ContextError> {
        if !self.total_log_prob.is_finite() {
            return Err(ContextError::InvalidLogProb(self.total_log_prob.to_f64()));
        }

        for site in self.sites.values() {
            if !site.log_prob.is_finite() {
                return Err(ContextError::InvalidLogProb(site.log_prob.to_f64()));
            }
        }

        Ok(())
    }

    /// Recomputes the total log probability from all sites.
    pub fn recompute_total_log_prob(&mut self) {
        self.total_log_prob = self
            .sites
            .values()
            .map(|site| site.log_prob)
            .fold(S::zero(), |acc, lp| {
                #[allow(clippy::arithmetic_side_effects)]
                {
                    acc + lp
                }
            });
    }
}

impl<S: Scalar> Default for ExecutionTrace<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Context for executing probabilistic programs.
///
/// The context handles program state, trace recording, and random number generation.
/// It follows the familiar Rust pattern of taking `&mut self` for stateful operations,
/// similar to `BufReader` or other standard library types.
///
/// # Thread Safety
///
/// The trace is stored behind `Arc<RwLock<>>` to allow sharing between threads
/// while maintaining memory safety. This enables parallel inference algorithms
/// to share trace information safely.
///
/// # Examples
///
/// ```rust
/// use aleator::context::{Context, ContextError};
/// use aleator::scalar::SimpleScalar;
/// use aleator_core::distributions::factory::normal;
///
/// fn simple_model(ctx: &mut Context<SimpleScalar>) -> Result<SimpleScalar, ContextError> {
///     let mu = ctx.sample("mu", normal(0.0, 10.0))?;
///     let sigma = ctx.sample("sigma", normal(0.0, 1.0))?;
///     ctx.observe("data", normal(mu, sigma), 2.5)?;
///     Ok(mu)
/// }
///
/// let mut ctx = Context::new();
/// let result = simple_model(&mut ctx)?;
/// ```
pub struct Context<S: Scalar> {
    /// Execution trace shared between contexts.
    trace: Arc<RwLock<ExecutionTrace<S>>>,

    /// Random number generator.
    rng: Box<dyn RngCore + Send>,

    /// Stack of address prefixes for hierarchical naming.
    address_stack: Vec<String>,
}

impl<S: Scalar> Context<S> {
    /// Creates a new context with a default RNG.
    pub fn new() -> Self {
        Self::with_rng(StdRng::from_rng(&mut rand::rng()))
    }

    /// Creates a new context with the specified RNG.
    pub fn with_rng<R: RngCore + Send + 'static>(rng: R) -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(rng),
            address_stack: Vec::new(),
        }
    }

    /// Creates a new context with pre-allocated trace capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::with_capacity(capacity))),
            rng: Box::new(StdRng::from_rng(&mut rand::rng())),
            address_stack: Vec::new(),
        }
    }

    /// Creates a new context sharing the trace with another context.
    ///
    /// This is useful for inference algorithms that need multiple contexts
    /// operating on the same trace.
    pub fn with_shared_trace(trace: Arc<RwLock<ExecutionTrace<S>>>) -> Self {
        Self {
            trace,
            rng: Box::new(StdRng::from_rng(&mut rand::rng())),
            address_stack: Vec::new(),
        }
    }

    /// Samples a value from a distribution.
    ///
    /// # Arguments
    ///
    /// * `name` - Name for this sample site (e.g., "mu", "sigma")
    /// * `distribution` - Distribution to sample from
    ///
    /// # Examples
    ///
    /// ```rust
    /// let mu = ctx.sample("mu", normal(0.0, 1.0))?;
    /// let weights = ctx.scope("model", |ctx| {
    ///     ctx.sample("weight", normal(0.0, 0.1))
    /// })?; // Creates address "model.weight"
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the sample site cannot be added to the trace.
    pub fn sample<D>(&mut self, name: &str, distribution: &D) -> Result<S, ContextError>
    where
        D: Distribution<S>,
    {
        let address = self.make_address(name);
        let value = distribution.sample(&mut self.rng);
        let log_prob = distribution.log_prob(value);

        if !log_prob.is_finite() {
            return Err(ContextError::InvalidLogProb(log_prob.to_f64()));
        }

        let dist_info = distribution.info();
        let site = SampleSite::new(address, value, log_prob, dist_info, false);

        self.trace
            .write()
            .map_err(|_| ContextError::InvalidState("Failed to acquire trace write lock".to_string()))?
            .add_site(site)?;

        Ok(value)
    }

    /// Observes a value from a distribution (conditioning).
    ///
    /// This adds the log probability of the observed value to the trace,
    /// effectively conditioning the model on this observation.
    ///
    /// # Arguments
    ///
    /// * `name` - Name for this observation site
    /// * `distribution` - Distribution the observed value should come from
    /// * `observed` - The observed value
    ///
    /// # Examples
    ///
    /// ```rust
    /// // Condition on observed data
    /// ctx.observe("measurement", normal(mu, sigma), 2.5)?;
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the observed site cannot be added to the trace.
    pub fn observe<D>(&mut self, name: &str, distribution: &D, observed: f64) -> Result<(), ContextError>
    where
        D: Distribution<S>,
    {
        let address = self.make_address(name);
        let obs_value = S::from_f64(observed);
        let log_prob = distribution.log_prob(obs_value);

        if !log_prob.is_finite() {
            return Err(ContextError::InvalidLogProb(log_prob.to_f64()));
        }

        let dist_info = distribution.info();
        let site = SampleSite::new(address, obs_value, log_prob, dist_info, true);

        self.trace
            .write()
            .map_err(|_| ContextError::InvalidState("Failed to acquire trace write lock".to_string()))?
            .add_site(site)?;

        Ok(())
    }

    /// Executes a block of code within a named scope.
    ///
    /// This creates hierarchical addresses by adding the scope name as a prefix.
    /// For example, `ctx.scope("model", |ctx| ctx.sample("weight", ...))`
    /// creates the address "model.weight".
    ///
    /// # Examples
    ///
    /// ```rust
    /// let result = ctx.scope("neural_network", |ctx| {
    ///     let w1 = ctx.sample("layer1_weight", normal(0.0, 0.1))?;
    ///     let b1 = ctx.sample("layer1_bias", normal(0.0, 0.01))?;
    ///     Ok((w1, b1))
    /// })?;
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the function `f` returns an error.
    pub fn scope<T, F>(&mut self, name: &str, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>,
    {
        self.address_stack.push(name.to_string());
        let result = f(self);
        self.address_stack.pop();
        result
    }

    /// Returns a clone of the current trace.
    ///
    /// This is useful for inference algorithms that need to inspect
    /// or manipulate the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the trace lock is poisoned.
    pub fn trace(&self) -> Result<ExecutionTrace<S>, ContextError> {
        self.trace
            .read()
            .map(|trace| trace.clone())
            .map_err(|_| ContextError::InvalidState("Failed to acquire trace read lock".to_string()))
    }

    /// Returns a reference to the shared trace.
    ///
    /// This allows multiple contexts to share the same trace for
    /// advanced inference algorithms.
    pub fn shared_trace(&self) -> Arc<RwLock<ExecutionTrace<S>>> {
        Arc::clone(&self.trace)
    }

    /// Clears the current trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the trace lock is poisoned.
    pub fn clear_trace(&mut self) -> Result<(), ContextError> {
        self.trace
            .write()
            .map_err(|_| ContextError::InvalidState("Failed to acquire trace write lock".to_string()))?
            .clear();
        Ok(())
    }

    /// Creates a hierarchical address from the current scope stack.
    fn make_address(&self, name: &str) -> String {
        if self.address_stack.is_empty() {
            name.to_string()
        } else {
            let mut address = self.address_stack.join(".");
            address.push('.');
            address.push_str(name);
            address
        }
    }
}

impl<S: Scalar> Default for Context<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Trait for distributions that can be used with the context system.
///
/// This trait bridges the gap between aleator-core distributions and
/// the new scalar-based system. It provides the necessary information
/// for trace recording and gradient computation.
pub trait Distribution<S: Scalar> {
    /// Samples a value from this distribution.
    fn sample<R: Rng>(&self, rng: &mut R) -> S;

    /// Computes the log probability of a value under this distribution.
    fn log_prob(&self, value: S) -> S;

    /// Returns information about this distribution for trace recording.
    fn info(&self) -> DistributionInfo;
}

// Implement Distribution trait for aleator-core distributions
impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Normal {
    fn sample<R: Rng>(&self, rng: &mut R) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let value = CoreDistribution::sample(self, rng);
        S::from_f64(value)
    }

    fn log_prob(&self, value: S) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let log_prob = CoreDistribution::log_prob(self, value.to_f64());
        S::from_f64(log_prob)
    }

    fn info(&self) -> DistributionInfo {
        // TODO: Extract actual parameters from aleator-core distributions
        DistributionInfo::new("Normal", vec![0.0, 1.0])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Beta {
    fn sample<R: Rng>(&self, rng: &mut R) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let value = CoreDistribution::sample(self, rng);
        S::from_f64(value)
    }

    fn log_prob(&self, value: S) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let log_prob = CoreDistribution::log_prob(self, value.to_f64());
        S::from_f64(log_prob)
    }

    fn info(&self) -> DistributionInfo {
        // TODO: Extract actual parameters from aleator-core distributions
        DistributionInfo::new("Beta", vec![1.0, 1.0])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Uniform {
    fn sample<R: Rng>(&self, rng: &mut R) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let value = CoreDistribution::sample(self, rng);
        S::from_f64(value)
    }

    fn log_prob(&self, value: S) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let log_prob = CoreDistribution::log_prob(self, value.to_f64());
        S::from_f64(log_prob)
    }

    fn info(&self) -> DistributionInfo {
        // TODO: Extract actual parameters from aleator-core distributions
        DistributionInfo::new("Uniform", vec![0.0, 1.0])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::discrete::Bernoulli {
    fn sample<R: Rng>(&self, rng: &mut R) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let value = CoreDistribution::sample(self, rng);
        S::from_f64(value)
    }

    fn log_prob(&self, value: S) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let log_prob = CoreDistribution::log_prob(self, value.to_f64());
        S::from_f64(log_prob)
    }

    fn info(&self) -> DistributionInfo {
        // TODO: Extract actual parameters from aleator-core distributions
        DistributionInfo::new("Bernoulli", vec![0.5])
    }
}

impl<S: Scalar> Distribution<S> for aleator_core::distributions::continuous::Gamma {
    fn sample<R: Rng>(&self, rng: &mut R) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let value = CoreDistribution::sample(self, rng);
        S::from_f64(value)
    }

    fn log_prob(&self, value: S) -> S {
        use aleator_core::Distribution as CoreDistribution;
        let log_prob = CoreDistribution::log_prob(self, value.to_f64());
        S::from_f64(log_prob)
    }

    fn info(&self) -> DistributionInfo {
        // TODO: Extract actual parameters from aleator-core distributions
        DistributionInfo::new("Gamma", vec![1.0, 1.0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::SimpleScalar;
    use aleator_core::distributions::factory::normal;
    use approx::assert_relative_eq;

    #[test]
    fn test_context_basic_sampling() {
        let mut ctx = Context::<SimpleScalar>::new();

        let result = ctx.sample("x", &normal(0.0, 1.0));
        assert!(result.is_ok());

        let trace = ctx.trace().unwrap();
        assert_eq!(trace.len(), 1);
        assert!(trace.contains("x"));
    }

    #[test]
    fn test_context_hierarchical_addressing() {
        let mut ctx = Context::<SimpleScalar>::new();

        let result = ctx.scope("model", |ctx| {
            ctx.scope("layer1", |ctx| ctx.sample("weight", &normal(0.0, 1.0)))
        });

        assert!(result.is_ok());

        let trace = ctx.trace().unwrap();
        assert!(trace.contains("model.layer1.weight"));
    }

    #[test]
    fn test_context_observation() {
        let mut ctx = Context::<SimpleScalar>::new();

        let mu = ctx.sample("mu", &normal(0.0, 10.0)).unwrap();
        let result = ctx.observe("data", &normal(mu.to_f64(), 1.0), 2.5);

        assert!(result.is_ok());

        let trace = ctx.trace().unwrap();
        assert_eq!(trace.len(), 2);
        assert!(trace.contains("mu"));
        assert!(trace.contains("data"));

        let data_site = trace.get("data").unwrap();
        assert!(data_site.is_observed);
        assert_relative_eq!(data_site.value.to_f64(), 2.5);
    }

    #[test]
    fn test_execution_trace_operations() {
        let mut trace = ExecutionTrace::<SimpleScalar>::new();

        let site = SampleSite::new(
            "x".to_string(),
            SimpleScalar::from_f64(1.5),
            SimpleScalar::from_f64(-2.3),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );

        trace.add_site(site).unwrap();

        assert_eq!(trace.len(), 1);
        assert!(trace.contains("x"));
        assert_relative_eq!(trace.total_log_prob().to_f64(), -2.3);

        let retrieved = trace.get("x").unwrap();
        assert_relative_eq!(retrieved.value.to_f64(), 1.5);
        assert!(!retrieved.is_observed);
    }

    #[test]
    fn test_trace_validation() {
        let mut trace = ExecutionTrace::<SimpleScalar>::new();

        // Valid trace should pass validation
        let site = SampleSite::new(
            "x".to_string(),
            SimpleScalar::from_f64(1.0),
            SimpleScalar::from_f64(-1.0),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );
        trace.add_site(site).unwrap();
        assert!(trace.validate().is_ok());

        // Invalid log probability should fail validation
        let invalid_site = SampleSite::new(
            "y".to_string(),
            SimpleScalar::from_f64(1.0),
            SimpleScalar::nan(),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );
        trace.add_site(invalid_site).unwrap();
        assert!(trace.validate().is_err());
    }

    #[test]
    fn test_distribution_implementations() {
        use aleator_core::distributions::factory::beta;

        let normal_dist = normal(0.0, 1.0);
        let beta_dist = beta(1.0, 1.0);

        // Test info extraction
        let normal_info: DistributionInfo = Distribution::<SimpleScalar>::info(&normal_dist);
        assert_eq!(normal_info.type_name, "Normal");
        assert_eq!(normal_info.parameters, vec![0.0, 1.0]);

        let beta_info: DistributionInfo = Distribution::<SimpleScalar>::info(&beta_dist);
        assert_eq!(beta_info.type_name, "Beta");
        assert_eq!(beta_info.parameters, vec![1.0, 1.0]);

        // Test sampling and log_prob
        let mut rng = rand::rng();
        let normal_sample: SimpleScalar = normal_dist.sample(&mut rng);
        let normal_lp = normal_dist.log_prob(normal_sample);

        assert!(normal_sample.is_finite());
        assert!(normal_lp.is_finite());
    }
}
