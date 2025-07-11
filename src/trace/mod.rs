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
}
