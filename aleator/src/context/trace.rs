//! Execution trace data structures and operations.

use super::error::ContextError;
use crate::scalar::Scalar;
use std::collections::HashMap;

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
    pub fn get_site(&self, address: &str) -> Option<&SampleSite<S>> {
        self.sites.get(address)
    }

    /// Gets a mutable reference to a sample site by address.
    pub fn get_site_mut(&mut self, address: &str) -> Option<&mut SampleSite<S>> {
        self.sites.get_mut(address)
    }

    /// Returns the total log probability of the trace.
    pub const fn total_log_prob(&self) -> S {
        self.total_log_prob
    }

    /// Returns the number of sample sites in the trace.
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Returns true if the trace is empty.
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Returns an iterator over the sample sites in visit order.
    pub fn iter(&self) -> impl Iterator<Item = &SampleSite<S>> {
        self.order.iter().filter_map(move |addr| self.sites.get(addr))
    }

    /// Returns an iterator over (address, site) pairs.
    pub fn iter_sites(&self) -> impl Iterator<Item = (&str, &SampleSite<S>)> {
        self.sites.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Returns the addresses in visit order.
    pub fn addresses(&self) -> &[String] {
        &self.order
    }

    /// Creates a deep copy of this trace for proposing new states.
    ///
    /// This is primarily used by MCMC algorithms to create proposal traces
    /// that can be modified without affecting the original.
    #[must_use]
    pub fn propose_copy(&self) -> Self {
        self.clone()
    }

    /// Updates a site in the trace with a new value and log probability.
    ///
    /// # Arguments
    ///
    /// * `address` - The address of the site to update
    /// * `value` - The new value
    /// * `log_prob` - The new log probability
    ///
    /// # Errors
    ///
    /// Returns an error if the address doesn't exist in the trace.
    pub fn update_site(&mut self, address: &str, value: S, log_prob: S) -> Result<(), ContextError> {
        let site = self
            .sites
            .get_mut(address)
            .ok_or_else(|| ContextError::AddressNotFound(address.to_string()))?;

        // Update total log probability
        #[allow(clippy::arithmetic_side_effects)]
        {
            self.total_log_prob = self.total_log_prob - site.log_prob + log_prob;
        }

        // Update the site
        site.value = value;
        site.log_prob = log_prob;

        Ok(())
    }

    /// Validates that all values in the trace are numerically stable.
    ///
    /// # Errors
    ///
    /// Returns an error if any value or log probability is NaN or infinite.
    pub fn validate_numerical_stability(&self) -> Result<(), ContextError> {
        for (address, site) in &self.sites {
            if !site.value.is_finite() {
                return Err(ContextError::NumericalInstability(format!(
                    "Value at '{}' is not finite: {:?}",
                    address, site.value
                )));
            }

            if !site.log_prob.is_finite() {
                return Err(ContextError::NumericalInstability(format!(
                    "Log probability at '{}' is not finite: {:?}",
                    address, site.log_prob
                )));
            }
        }

        if !self.total_log_prob.is_finite() {
            return Err(ContextError::NumericalInstability(format!(
                "Total log probability is not finite: {:?}",
                self.total_log_prob
            )));
        }

        Ok(())
    }

    /// Clears all sample sites from the trace.
    pub fn clear(&mut self) {
        self.sites.clear();
        self.order.clear();
        self.total_log_prob = S::zero();
    }

    /// Creates a trace from a vector of sample sites.
    ///
    /// # Errors
    ///
    /// Returns an error if there are duplicate addresses.
    pub fn from_sites(sites: Vec<SampleSite<S>>) -> Result<Self, ContextError> {
        let mut trace = Self::with_capacity(sites.len());
        for site in sites {
            trace.add_site(site)?;
        }
        Ok(trace)
    }

    /// Returns a vector of all sample sites in visit order.
    pub fn to_vec(&self) -> Vec<SampleSite<S>> {
        self.iter().cloned().collect()
    }

    /// Merges another trace into this one.
    ///
    /// # Errors
    ///
    /// Returns an error if there are address conflicts.
    pub fn merge(&mut self, other: &Self) -> Result<(), ContextError> {
        for site in other.iter() {
            self.add_site(site.clone())?;
        }
        Ok(())
    }
}

impl<S: Scalar> Default for ExecutionTrace<S> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::SimpleScalar;

    #[test]
    fn test_trace_operations() {
        let mut trace = ExecutionTrace::<SimpleScalar>::new();

        // Test adding sites
        let site1 = SampleSite::new(
            "x".to_string(),
            SimpleScalar::from_f64(1.0),
            SimpleScalar::from_f64(-0.5),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );

        assert!(trace.add_site(site1.clone()).is_ok());
        assert_eq!(trace.len(), 1);
        assert!((trace.total_log_prob().to_f64() - (-0.5)).abs() < f64::EPSILON);

        // Test duplicate address
        assert!(matches!(trace.add_site(site1), Err(ContextError::DuplicateAddress(_))));

        // Test getting sites
        assert!(trace.get_site("x").is_some());
        assert!(trace.get_site("y").is_none());

        // Test updating sites
        assert!(
            trace
                .update_site("x", SimpleScalar::from_f64(2.0), SimpleScalar::from_f64(-1.0))
                .is_ok()
        );
        assert!((trace.total_log_prob().to_f64() - (-1.0)).abs() < f64::EPSILON);

        // Test updating non-existent site
        assert!(matches!(
            trace.update_site("y", SimpleScalar::from_f64(0.0), SimpleScalar::from_f64(0.0)),
            Err(ContextError::AddressNotFound(_))
        ));
    }

    #[test]
    fn test_trace_numerical_stability() {
        let mut trace = ExecutionTrace::<SimpleScalar>::new();

        // Add a valid site
        let site = SampleSite::new(
            "x".to_string(),
            SimpleScalar::from_f64(1.0),
            SimpleScalar::from_f64(-0.5),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );
        trace.add_site(site).unwrap();

        // Should pass validation
        assert!(trace.validate_numerical_stability().is_ok());

        // Add site with NaN value
        let bad_site = SampleSite::new(
            "y".to_string(),
            SimpleScalar::from_f64(f64::NAN),
            SimpleScalar::from_f64(-0.5),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );
        trace.add_site(bad_site).unwrap();

        // Should fail validation
        assert!(matches!(
            trace.validate_numerical_stability(),
            Err(ContextError::NumericalInstability(_))
        ));
    }

    #[test]
    fn test_trace_propose_copy() {
        let mut trace = ExecutionTrace::<SimpleScalar>::new();

        let site = SampleSite::new(
            "x".to_string(),
            SimpleScalar::from_f64(1.0),
            SimpleScalar::from_f64(-0.5),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );
        trace.add_site(site).unwrap();

        let mut proposed = trace.propose_copy();

        // Modify proposed trace
        proposed
            .update_site("x", SimpleScalar::from_f64(2.0), SimpleScalar::from_f64(-1.0))
            .unwrap();

        // Original should be unchanged
        assert!((trace.get_site("x").unwrap().value.to_f64() - 1.0).abs() < f64::EPSILON);
        assert!((proposed.get_site("x").unwrap().value.to_f64() - 2.0).abs() < f64::EPSILON);
    }
}
