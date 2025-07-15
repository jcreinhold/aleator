//! Execution trace management for probabilistic programs.
//!
//! Traces record the sequence of random choices made during program execution,
//! enabling inference algorithms to replay and manipulate program runs.

mod replay;
mod site;

pub use replay::TraceReplay;
pub use site::SampleSite;

use crate::program::Address;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Error type for trace operations.
#[derive(Debug, thiserror::Error)]
pub enum TraceError {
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
}

/// Records the execution trace of a probabilistic program.
///
/// A trace contains all the random choices made during program execution,
/// along with their log probabilities. Traces can be replayed with different
/// values to implement various inference algorithms.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Trace {
    /// Map from addresses to sample sites.
    sites: HashMap<Address, SampleSite>,

    /// Order in which sites were visited.
    order: Vec<Address>,

    /// Total log probability of the trace.
    log_prob: f64,
}

impl Trace {
    /// Creates a new empty trace.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::Trace;
    ///
    /// let trace = Trace::new();
    /// assert_eq!(trace.len(), 0);
    /// assert_eq!(trace.log_prob(), 0.0);
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new trace with pre-allocated capacity for MCMC efficiency.
    ///
    /// This avoids repeated allocations during MCMC sampling by pre-allocating
    /// space for the expected number of sample sites.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::Trace;
    ///
    /// let trace = Trace::with_capacity(100);
    /// assert_eq!(trace.len(), 0);
    /// ```
    #[must_use]
    pub fn with_capacity(sites: usize) -> Self {
        Self {
            sites: HashMap::with_capacity(sites),
            order: Vec::with_capacity(sites),
            log_prob: 0.0,
        }
    }

    /// Validates the numerical stability of the trace's log probability.
    ///
    /// Checks that the total log probability is finite and not negative infinity,
    /// which would indicate numerical issues in MCMC sampling.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Log probability is NaN
    /// - Log probability is negative infinity
    /// - Any individual site has invalid log probability
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let site = SampleSite::new(Address::new("x"), 1.0, -1.0, "normal", vec![0.0, 1.0]);
    /// trace.add_site(site).unwrap();
    ///
    /// assert!(trace.validate_log_prob().is_ok());
    /// ```
    pub fn validate_log_prob(&self) -> Result<(), TraceError> {
        if self.log_prob.is_nan() {
            return Err(TraceError::InvalidLogProb(self.log_prob));
        }

        if self.log_prob.is_infinite() && self.log_prob.is_sign_negative() {
            return Err(TraceError::InvalidLogProb(self.log_prob));
        }

        // Check individual site log probabilities
        for site in self.sites.values() {
            if site.log_prob.is_nan() || (site.log_prob.is_infinite() && site.log_prob.is_sign_negative()) {
                return Err(TraceError::InvalidLogProb(site.log_prob));
            }
        }

        Ok(())
    }

    /// Placeholder for future gradient computation in autodiff backends.
    ///
    /// Currently returns 0.0 as gradients are not yet implemented.
    /// This method exists to establish the API for future NUTS/HMC integration.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::Trace;
    ///
    /// let trace = Trace::new();
    /// assert_eq!(trace.grad_log_prob(), 0.0);
    /// ```
    #[must_use]
    pub const fn grad_log_prob(&self) -> f64 {
        // Placeholder for autodiff integration
        0.0
    }

    /// Adds a sample site to the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists in the trace.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let site = SampleSite::new(
    ///     Address::new("x"),
    ///     1.5,
    ///     -2.3,
    ///     "normal",
    ///     vec![0.0, 1.0],
    /// );
    /// trace.add_site(site).unwrap();
    /// assert_eq!(trace.len(), 1);
    /// ```
    pub fn add_site(&mut self, site: SampleSite) -> Result<(), TraceError> {
        let address = site.address.clone();

        if self.sites.contains_key(&address) {
            return Err(TraceError::DuplicateAddress(address.to_string()));
        }

        self.log_prob += site.log_prob;
        self.sites.insert(address.clone(), site);
        self.order.push(address);

        Ok(())
    }

    /// Gets a sample site by address.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let addr = Address::new("x");
    /// let site = SampleSite::new(addr.clone(), 1.5, -2.3, "normal", vec![0.0, 1.0]);
    /// trace.add_site(site).unwrap();
    ///
    /// let retrieved = trace.get(&addr).unwrap();
    /// assert_eq!(retrieved.value, 1.5);
    /// ```
    #[must_use]
    pub fn get(&self, address: &Address) -> Option<&SampleSite> {
        self.sites.get(address)
    }

    /// Gets a mutable reference to a sample site by address.
    pub fn get_mut(&mut self, address: &Address) -> Option<&mut SampleSite> {
        self.sites.get_mut(address)
    }

    /// Returns whether the trace contains a given address.
    #[must_use]
    pub fn contains(&self, address: &Address) -> bool {
        self.sites.contains_key(address)
    }

    /// Returns the number of sample sites in the trace.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Returns whether the trace is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Returns the total log probability of the trace.
    #[must_use]
    pub const fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// Recomputes the total log probability from all sites.
    pub fn recompute_log_prob(&mut self) {
        self.log_prob = self.sites.values().map(|site| site.log_prob).sum();
    }

    /// Returns an iterator over the sample sites in order.
    pub fn iter(&self) -> impl Iterator<Item = &SampleSite> {
        self.order.iter().filter_map(move |addr| self.sites.get(addr))
    }

    /// Returns an iterator over addresses and sample sites.
    pub fn iter_with_address(&self) -> impl Iterator<Item = (&Address, &SampleSite)> {
        self.sites.iter()
    }

    /// Clears all sample sites from the trace.
    pub fn clear(&mut self) {
        self.sites.clear();
        self.order.clear();
        self.log_prob = 0.0;
    }

    /// Creates a replay context for this trace.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let site = SampleSite::new(Address::new("x"), 1.5, -2.3, "normal", vec![0.0, 1.0]);
    /// trace.add_site(site).unwrap();
    ///
    /// let replay = trace.replay();
    /// // Use replay in program execution
    /// ```
    #[must_use]
    pub fn replay(&self) -> TraceReplay {
        TraceReplay::new(self)
    }

    /// Filters the trace to only include sites under a given address prefix.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let model = Address::new("model");
    /// trace.add_site(SampleSite::new(
    ///     model.extend("x"), 1.0, -1.0, "normal", vec![0.0, 1.0]
    /// )).unwrap();
    /// trace.add_site(SampleSite::new(
    ///     Address::new("other"), 2.0, -2.0, "normal", vec![0.0, 1.0]
    /// )).unwrap();
    ///
    /// let filtered = trace.filter_prefix(&model);
    /// assert_eq!(filtered.len(), 1);
    /// ```
    #[must_use]
    pub fn filter_prefix(&self, prefix: &Address) -> Self {
        let mut filtered = Self::new();

        for addr in &self.order {
            if prefix.is_prefix_of(addr) {
                if let Some(site) = self.sites.get(addr) {
                    let _ = filtered.add_site(site.clone());
                }
            }
        }

        filtered
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_trace_operations() {
        let mut trace = Trace::new();

        let site1 = SampleSite::new(Address::new("x"), 1.0, -1.0, "normal", vec![0.0, 1.0]);
        let site2 = SampleSite::new(Address::new("y"), 2.0, -2.0, "normal", vec![1.0, 1.0]);

        trace.add_site(site1).unwrap();
        trace.add_site(site2).unwrap();

        assert_eq!(trace.len(), 2);
        assert_relative_eq!(trace.log_prob(), -3.0);

        let x_site = trace.get(&Address::new("x")).unwrap();
        assert_relative_eq!(x_site.value, 1.0);
    }

    #[test]
    fn test_duplicate_address() {
        let mut trace = Trace::new();
        let addr = Address::new("x");

        let site1 = SampleSite::new(addr.clone(), 1.0, -1.0, "normal", vec![0.0, 1.0]);
        let site2 = SampleSite::new(addr, 2.0, -2.0, "normal", vec![0.0, 1.0]);

        trace.add_site(site1).unwrap();
        let result = trace.add_site(site2);

        assert!(matches!(result, Err(TraceError::DuplicateAddress(_))));
    }

    #[test]
    fn test_trace_iteration() {
        let mut trace = Trace::new();

        for i in 0..3 {
            let site = SampleSite::new(
                Address::new(format!("x{i}")),
                f64::from(i),
                -f64::from(i),
                "normal",
                vec![0.0, 1.0],
            );
            trace.add_site(site).unwrap();
        }

        let values: Vec<f64> = trace.iter().map(|site| site.value).collect();
        assert_eq!(values, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_trace_filter() {
        let mut trace = Trace::new();
        let model = Address::new("model");

        trace
            .add_site(SampleSite::new(
                model.extend("layer1").extend("weight"),
                1.0,
                -1.0,
                "normal",
                vec![0.0, 1.0],
            ))
            .unwrap();

        trace
            .add_site(SampleSite::new(
                model.extend("layer2").extend("bias"),
                2.0,
                -2.0,
                "normal",
                vec![0.0, 1.0],
            ))
            .unwrap();

        trace
            .add_site(SampleSite::new(
                Address::new("other"),
                3.0,
                -3.0,
                "normal",
                vec![0.0, 1.0],
            ))
            .unwrap();

        let filtered = trace.filter_prefix(&model);
        assert_eq!(filtered.len(), 2);
        assert!(!filtered.contains(&Address::new("other")));
    }

    #[test]
    fn test_trace_with_capacity() {
        let trace = Trace::with_capacity(100);
        assert_eq!(trace.len(), 0);
        assert_relative_eq!(trace.log_prob(), 0.0);
    }

    #[test]
    fn test_trace_validate_log_prob_valid() {
        let mut trace = Trace::new();
        let site = SampleSite::new(Address::new("x"), 1.0, -1.0, "normal", vec![0.0, 1.0]);
        trace.add_site(site).unwrap();

        assert!(trace.validate_log_prob().is_ok());
    }

    #[test]
    fn test_trace_validate_log_prob_nan() {
        let mut trace = Trace::new();
        trace.log_prob = f64::NAN;

        let result = trace.validate_log_prob();
        assert!(matches!(result, Err(TraceError::InvalidLogProb(_))));
    }

    #[test]
    fn test_trace_validate_log_prob_neg_inf() {
        let mut trace = Trace::new();
        trace.log_prob = f64::NEG_INFINITY;

        let result = trace.validate_log_prob();
        assert!(matches!(result, Err(TraceError::InvalidLogProb(_))));
    }

    #[test]
    fn test_trace_validate_log_prob_pos_inf_allowed() {
        let mut trace = Trace::new();
        trace.log_prob = f64::INFINITY;

        // Positive infinity should be allowed (though unlikely in practice)
        assert!(trace.validate_log_prob().is_ok());
    }

    #[test]
    fn test_trace_validate_log_prob_site_invalid() {
        let mut trace = Trace::new();
        let mut site = SampleSite::new(Address::new("x"), 1.0, f64::NAN, "normal", vec![0.0, 1.0]);
        site.log_prob = f64::NAN;
        trace.add_site(site).unwrap();

        let result = trace.validate_log_prob();
        assert!(matches!(result, Err(TraceError::InvalidLogProb(_))));
    }

    #[test]
    fn test_grad_log_prob_placeholder() {
        let trace = Trace::new();
        assert_relative_eq!(trace.grad_log_prob(), 0.0);
    }
}
