#![allow(clippy::type_repetition_in_bounds)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::arithmetic_side_effects)]
//! Execution trace data structures and operations.

use super::error::ContextError;
use aleator_core::backend::ComputationBackend;
use aleator_core::value::Value;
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
pub struct SampleSite<B: ComputationBackend> {
    /// Hierarchical address of this site (e.g., "model.layer1.weight").
    pub address: String,

    /// Sampled value.
    pub value: B::Scalar,

    /// Log probability of the value under the distribution.
    pub log_prob: B::Scalar,

    /// Information about the distribution.
    pub dist_info: DistributionInfo,

    /// Whether this is an observed value (conditioning).
    pub is_observed: bool,
}

impl<B: ComputationBackend> SampleSite<B> {
    /// Creates a new sample site.
    pub fn new(
        address: String,
        value: B::Scalar,
        log_prob: B::Scalar,
        dist_info: DistributionInfo,
        is_observed: bool,
    ) -> Self {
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
pub struct ExecutionTrace<B: ComputationBackend + Clone> {
    /// Map from addresses to sample sites.
    sites: HashMap<String, SampleSite<B>>,

    /// Order in which sites were visited.
    order: Vec<String>,

    /// Total log probability of the trace.
    total_log_prob: B::Scalar,
}

impl<B: ComputationBackend + Clone> ExecutionTrace<B> {
    /// Creates a new empty trace.
    pub fn new() -> Self {
        Self {
            sites: HashMap::new(),
            order: Vec::new(),
            total_log_prob: B::from_f64(0.0),
        }
    }

    /// Creates a new trace with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            sites: HashMap::with_capacity(capacity),
            order: Vec::with_capacity(capacity),
            total_log_prob: B::from_f64(0.0),
        }
    }

    /// Adds a sample site to the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists in the trace.
    pub fn add_site(&mut self, site: SampleSite<B>) -> Result<(), ContextError> {
        if self.sites.contains_key(&site.address) {
            return Err(ContextError::DuplicateAddress(site.address));
        }

        let address = site.address.clone();
        let log_prob = site.log_prob.clone();

        #[allow(clippy::arithmetic_side_effects)]
        {
            self.total_log_prob = self.total_log_prob.clone() + log_prob;
        }
        self.order.push(address.clone());
        self.sites.insert(address, site);

        Ok(())
    }

    /// Gets a sample site by address.
    pub fn get_site(&self, address: &str) -> Option<&SampleSite<B>> {
        self.sites.get(address)
    }

    /// Gets a mutable reference to a sample site by address.
    pub fn get_site_mut(&mut self, address: &str) -> Option<&mut SampleSite<B>> {
        self.sites.get_mut(address)
    }

    /// Returns the total log probability of the trace.
    pub fn total_log_prob(&self) -> B::Scalar {
        self.total_log_prob.clone()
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
    pub fn iter(&self) -> impl Iterator<Item = &SampleSite<B>> {
        self.order.iter().filter_map(move |addr| self.sites.get(addr))
    }

    /// Returns an iterator over (address, site) pairs.
    pub fn iter_sites(&self) -> impl Iterator<Item = (&str, &SampleSite<B>)> {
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
    pub fn update_site(&mut self, address: &str, value: B::Scalar, log_prob: B::Scalar) -> Result<(), ContextError> {
        let site = self
            .sites
            .get_mut(address)
            .ok_or_else(|| ContextError::AddressNotFound(address.to_string()))?;

        // Update total log probability
        let old_log_prob = site.log_prob.clone();
        #[allow(clippy::arithmetic_side_effects)]
        {
            self.total_log_prob = self.total_log_prob.clone() - old_log_prob + log_prob.clone();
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
            if !B::is_finite(&site.value) {
                return Err(ContextError::NumericalInstability(format!(
                    "Value at '{}' is not finite: {:?}",
                    address, site.value
                )));
            }

            if !B::is_finite(&site.log_prob) {
                return Err(ContextError::NumericalInstability(format!(
                    "Log probability at '{}' is not finite: {:?}",
                    address, site.log_prob
                )));
            }
        }

        if !B::is_finite(&self.total_log_prob) {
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
        self.total_log_prob = B::from_f64(0.0);
    }

    /// Creates a trace from a vector of sample sites.
    ///
    /// # Errors
    ///
    /// Returns an error if there are duplicate addresses.
    pub fn from_sites(sites: Vec<SampleSite<B>>) -> Result<Self, ContextError> {
        let mut trace = Self::with_capacity(sites.len());
        for site in sites {
            trace.add_site(site)?;
        }
        Ok(trace)
    }

    /// Returns a vector of all sample sites in visit order.
    pub fn to_vec(&self) -> Vec<SampleSite<B>> {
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

impl<B: ComputationBackend + Clone> Default for ExecutionTrace<B> {
    fn default() -> Self {
        Self::new()
    }
}

/// A sample site that can hold tensor values.
#[derive(Debug, Clone)]
pub struct ValueSampleSite<B: ComputationBackend> {
    /// Hierarchical address of this site.
    pub address: String,

    /// Sampled value (scalar or tensor).
    pub value: Value<B>,

    /// Log probability (scalar or tensor).
    pub log_prob: Value<B>,

    /// Information about the distribution.
    pub dist_info: DistributionInfo,

    /// Whether this is an observed value.
    pub is_observed: bool,
}

impl<B: ComputationBackend> ValueSampleSite<B> {
    /// Creates a new value sample site.
    pub fn new(
        address: String,
        value: Value<B>,
        log_prob: Value<B>,
        dist_info: DistributionInfo,
        is_observed: bool,
    ) -> Self {
        Self {
            address,
            value,
            log_prob,
            dist_info,
            is_observed,
        }
    }
}

/// Execution trace for tensor-aware programs.
#[derive(Debug, Clone)]
pub struct ValueExecutionTrace<B: ComputationBackend>
where
    B: Clone,
{
    /// Map from addresses to value sample sites.
    sites: HashMap<String, ValueSampleSite<B>>,

    /// Order of site addresses.
    order: Vec<String>,

    /// Current total log probability.
    total_log_prob: Value<B>,
}

impl<B: ComputationBackend> ValueExecutionTrace<B>
where
    B: Clone,
{
    /// Creates a new empty value trace.
    pub fn new() -> Self {
        Self {
            sites: HashMap::new(),
            order: Vec::new(),
            total_log_prob: Value::Scalar(B::from_f64(0.0)),
        }
    }

    /// Adds a value sample site to the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists.
    pub fn add_site(&mut self, site: ValueSampleSite<B>) -> Result<(), ContextError> {
        if self.sites.contains_key(&site.address) {
            return Err(ContextError::DuplicateAddress(site.address));
        }

        self.total_log_prob = self.total_log_prob.clone() + site.log_prob.clone();
        self.order.push(site.address.clone());
        self.sites.insert(site.address.clone(), site);

        Ok(())
    }

    /// Gets a value sample site by address.
    pub fn get_site(&self, address: &str) -> Option<&ValueSampleSite<B>> {
        self.sites.get(address)
    }

    /// Returns the total log probability.
    pub fn total_log_prob(&self) -> &Value<B> {
        &self.total_log_prob
    }

    /// Returns the number of sites.
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Returns true if the trace is empty.
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Returns an iterator over sites in visit order.
    pub fn iter(&self) -> impl Iterator<Item = &ValueSampleSite<B>> {
        self.order.iter().filter_map(move |addr| self.sites.get(addr))
    }
}

impl<B: ComputationBackend> Default for ValueExecutionTrace<B>
where
    B: Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::NativeBackend;

    #[test]
    fn test_trace_operations() {
        let mut trace = ExecutionTrace::<NativeBackend>::new();

        // Test adding sites
        let site1 = SampleSite::new(
            "x".to_string(),
            <NativeBackend as ComputationBackend>::from_f64(1.0),
            <NativeBackend as ComputationBackend>::from_f64(-0.5),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );

        assert!(trace.add_site(site1.clone()).is_ok());
        assert_eq!(trace.len(), 1);
        assert!((NativeBackend::to_f64(&trace.total_log_prob()) - (-0.5)).abs() < f64::EPSILON);

        // Test duplicate address
        assert!(matches!(trace.add_site(site1), Err(ContextError::DuplicateAddress(_))));

        // Test getting sites
        assert!(trace.get_site("x").is_some());
        assert!(trace.get_site("y").is_none());

        // Test updating sites
        assert!(
            trace
                .update_site(
                    "x",
                    <NativeBackend as ComputationBackend>::from_f64(2.0),
                    <NativeBackend as ComputationBackend>::from_f64(-1.0)
                )
                .is_ok()
        );
        assert!((<NativeBackend as ComputationBackend>::to_f64(&trace.total_log_prob()) - (-1.0)).abs() < f64::EPSILON);

        // Test updating non-existent site
        assert!(matches!(
            trace.update_site(
                "y",
                <NativeBackend as ComputationBackend>::from_f64(0.0),
                <NativeBackend as ComputationBackend>::from_f64(0.0)
            ),
            Err(ContextError::AddressNotFound(_))
        ));
    }

    #[test]
    fn test_trace_numerical_stability() {
        let mut trace = ExecutionTrace::<NativeBackend>::new();

        // Add a valid site
        let site = SampleSite::new(
            "x".to_string(),
            <NativeBackend as ComputationBackend>::from_f64(1.0),
            <NativeBackend as ComputationBackend>::from_f64(-0.5),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );
        trace.add_site(site).unwrap();

        // Should pass validation
        assert!(trace.validate_numerical_stability().is_ok());

        // Add site with NaN value
        let bad_site = SampleSite::new(
            "y".to_string(),
            <NativeBackend as ComputationBackend>::from_f64(f64::NAN),
            <NativeBackend as ComputationBackend>::from_f64(-0.5),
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
        let mut trace = ExecutionTrace::<NativeBackend>::new();

        let site = SampleSite::new(
            "x".to_string(),
            <NativeBackend as ComputationBackend>::from_f64(1.0),
            <NativeBackend as ComputationBackend>::from_f64(-0.5),
            DistributionInfo::new("Normal", vec![0.0, 1.0]),
            false,
        );
        trace.add_site(site).unwrap();

        let mut proposed = trace.propose_copy();

        // Modify proposed trace
        proposed
            .update_site(
                "x",
                <NativeBackend as ComputationBackend>::from_f64(2.0),
                <NativeBackend as ComputationBackend>::from_f64(-1.0),
            )
            .unwrap();

        // Original should be unchanged
        assert!(
            (<NativeBackend as ComputationBackend>::to_f64(&trace.get_site("x").unwrap().value) - 1.0).abs()
                < f64::EPSILON
        );
        assert!(
            (<NativeBackend as ComputationBackend>::to_f64(&proposed.get_site("x").unwrap().value) - 2.0).abs()
                < f64::EPSILON
        );
    }
}
