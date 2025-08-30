//! Execution trace types for Python bindings
//!
//! This module provides simplified trace representations for Python bindings.
//! All traces use native backend with direct f64 values for optimal performance.

// use aleator::metropolis_hastings::engine::trace::ExecutionTrace as RustTrace;  // Now private in deep modules refactoring
use fxhash::FxHashMap;
use pyo3::prelude::*;

/// Python wrapper for trace site
///
/// Provides direct access to trace site data with f64 values.
#[pyclass(name = "TraceSite", module = "aleator")]
#[derive(Clone)]
pub struct PyTraceSite {
    address: String,
    is_observed: bool,
    value: f64,
    log_prob: f64,
    distribution_name: String,
}

#[pymethods]
impl PyTraceSite {
    /// Get the name/address of this site
    #[getter]
    fn name(&self) -> String {
        self.address.clone()
    }

    /// Get the address of this site (alias for name)
    #[getter]
    fn address(&self) -> String {
        self.address.clone()
    }

    /// Check if this is a sample site
    #[getter]
    fn is_sample(&self) -> bool {
        !self.is_observed
    }

    /// Check if this is an observed site
    #[getter]
    fn is_observed(&self) -> bool {
        self.is_observed
    }

    /// Get the sampled or observed value
    #[getter]
    fn value(&self) -> f64 {
        self.value
    }

    /// Get the log probability at this site
    #[getter]
    fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// Get the distribution type name
    #[getter]
    fn dist_type(&self) -> &str {
        &self.distribution_name
    }

    fn __repr__(&self) -> String {
        format!(
            "TraceSite(address='{}', value={:.4}, log_prob={:.4}, is_observed={})",
            self.address, self.value, self.log_prob, self.is_observed
        )
    }
}

/// Python wrapper for execution trace
///
/// Provides access to all sample sites and their values.
#[pyclass(name = "ExecutionTrace", module = "aleator")]
#[derive(Clone)]
pub struct PyExecutionTrace {
    total_log_prob: f64,
    sites: FxHashMap<String, PyTraceSite>,
}

#[pymethods]
impl PyExecutionTrace {
    /// Get the total log probability of the trace
    #[getter]
    fn total_log_prob(&self) -> f64 {
        self.total_log_prob
    }

    /// Get all sample sites as a list
    fn sites(&self) -> Vec<PyTraceSite> {
        self.sites.values().cloned().collect()
    }

    /// Get all sample sites as a dictionary (address -> site)
    fn sites_dict(&self) -> FxHashMap<String, PyTraceSite> {
        self.sites.clone()
    }

    /// Get the value at a specific address
    fn get_value(&self, address: &str) -> Option<f64> {
        self.sites.get(address).map(|site| site.value)
    }

    /// Get the log probability at a specific address
    fn get_log_prob(&self, address: &str) -> Option<f64> {
        self.sites.get(address).map(|site| site.log_prob)
    }

    /// Get all values as a dictionary
    fn values(&self) -> FxHashMap<String, f64> {
        self.sites
            .iter()
            .map(|(addr, site)| (addr.clone(), site.value))
            .collect()
    }

    /// Get all values for sample sites only
    fn sample_values(&self) -> FxHashMap<String, f64> {
        self.sites
            .iter()
            .filter(|(_, site)| !site.is_observed)
            .map(|(addr, site)| (addr.clone(), site.value))
            .collect()
    }

    /// Get all values for observed sites only
    fn observed_values(&self) -> FxHashMap<String, f64> {
        self.sites
            .iter()
            .filter(|(_, site)| site.is_observed)
            .map(|(addr, site)| (addr.clone(), site.value))
            .collect()
    }

    /// Get number of sample sites
    #[getter]
    fn num_samples(&self) -> usize {
        self.sites.values().filter(|site| !site.is_observed).count()
    }

    /// Get number of observed sites
    #[getter]
    fn num_observations(&self) -> usize {
        self.sites.values().filter(|site| site.is_observed).count()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExecutionTrace(total_log_prob={:.4}, samples={}, observations={})",
            self.total_log_prob,
            self.num_samples(),
            self.num_observations()
        )
    }

    fn __len__(&self) -> usize {
        self.sites.len()
    }
}

// Temporarily disabled - ExecutionTrace is now private in deep modules refactoring
// impl PyExecutionTrace {
//     /// Create from a native backend trace
//     pub fn from_native_trace(trace: &RustTrace) -> Self {
//         let total_log_prob = trace.total_log_prob();
//         let mut sites = FxHashMap::default();
//
//         for site in trace.sites() {
//             let py_site = PyTraceSite {
//                 address: site.address.to_string(),
//                 is_observed: site.is_observed,
//                 value: site.value,
//                 log_prob: site.log_prob,
//                 distribution_name: site.distribution.type_name().to_string(),
//             };
//             sites.insert(site.address.to_string(), py_site);
//         }
//
//         Self { total_log_prob, sites }
//     }
// }
