//! Execution trace types for Python bindings
//!
//! This module provides a backend-agnostic representation of execution traces
//! for Python bindings. The trace data is converted to f64 values regardless
//! of the backend used, providing a consistent interface.

use aleator::context::ExecutionTrace as RustTrace;
use aleator_core::backend::{NativeBackend, TensorOps};
use pyo3::prelude::*;
use std::collections::HashMap;

use aleator_core::backend::burn::BurnBackend;

use burn::backend::{Autodiff, NdArray};

/// Backend-agnostic trace site data for Python
#[derive(Clone)]
struct TraceSiteData {
    address: String,
    is_observed: bool,
    value: f64,
    log_prob: f64,
    distribution_name: String,
}

/// Python wrapper for trace site
///
/// This provides a backend-agnostic view of a trace site, storing
/// extracted f64 values rather than backend-specific tensors.
#[pyclass(name = "TraceSite")]
pub struct PyTraceSite {
    data: TraceSiteData,
}

#[pymethods]
impl PyTraceSite {
    /// Get the name/address of this site
    #[getter]
    fn name(&self) -> String {
        self.data.address.clone()
    }

    /// Get the address of this site (alias for name)
    #[getter]
    fn address(&self) -> String {
        self.data.address.clone()
    }

    /// Check if this is a sample site
    #[getter]
    fn is_sample(&self) -> bool {
        !self.data.is_observed
    }

    /// Check if this is an observed site
    #[getter]
    fn is_observed(&self) -> bool {
        self.data.is_observed
    }

    /// Get the sampled or observed value
    #[getter]
    fn value(&self) -> f64 {
        self.data.value
    }

    /// Get the log probability at this site
    #[getter]
    fn log_prob(&self) -> f64 {
        self.data.log_prob
    }

    /// Get the distribution type name
    #[getter]
    fn dist_type(&self) -> &str {
        &self.data.distribution_name
    }

    fn __repr__(&self) -> String {
        format!(
            "TraceSite(address='{}', value={:.4}, log_prob={:.4}, is_observed={})",
            self.data.address, self.data.value, self.data.log_prob, self.data.is_observed
        )
    }
}

/// Backend-agnostic trace data for Python
#[derive(Clone)]
struct ExecutionTraceData {
    total_log_prob: f64,
    sites: HashMap<String, TraceSiteData>,
}

impl ExecutionTraceData {
    /// Convert from a native backend trace
    fn from_native_trace(trace: &RustTrace<NativeBackend<f64>>) -> Self {
        let total_log_prob = trace.total_log_prob().as_scalar();
        let mut sites = HashMap::new();

        for (addr, site) in trace.sites() {
            let site_ref = site.as_ref();
            let site_data = TraceSiteData {
                address: addr.to_string(),
                is_observed: site_ref.is_observed,
                value: site_ref.value.as_scalar(),
                log_prob: site_ref.log_prob.as_scalar(),
                distribution_name: site_ref.distribution_type.clone(),
            };
            sites.insert(addr.to_string(), site_data);
        }

        Self { total_log_prob, sites }
    }

    /// Convert from a burn backend trace
    fn from_burn_trace(trace: &RustTrace<BurnBackend<Autodiff<NdArray<f64>>>>) -> Self {
        let total_log_prob = trace.total_log_prob().as_scalar();
        let mut sites = HashMap::new();

        for (addr, site) in trace.sites() {
            let site_ref = site.as_ref();
            let site_data = TraceSiteData {
                address: addr.to_string(),
                is_observed: site_ref.is_observed,
                value: site_ref.value.as_scalar(),
                log_prob: site_ref.log_prob.as_scalar(),
                distribution_name: site_ref.distribution_type.clone(),
            };
            sites.insert(addr.to_string(), site_data);
        }

        Self { total_log_prob, sites }
    }
}

/// Python wrapper for execution trace
///
/// This provides a backend-agnostic view of an execution trace,
/// converting all tensor values to f64 for consistent Python access.
#[pyclass(name = "ExecutionTrace")]
pub struct PyExecutionTrace {
    data: ExecutionTraceData,
}

#[pymethods]
impl PyExecutionTrace {
    /// Get the total log probability of the trace
    fn total_log_prob(&self) -> f64 {
        self.data.total_log_prob
    }

    /// Get all sites in the trace
    fn sites(&self, py: Python<'_>) -> PyResult<Vec<Py<PyTraceSite>>> {
        let mut sites = Vec::new();
        for site_data in self.data.sites.values() {
            let py_site = PyTraceSite {
                data: site_data.clone(),
            };
            sites.push(Py::new(py, py_site)?);
        }
        Ok(sites)
    }

    /// Get a specific site by address
    fn get_site(&self, py: Python<'_>, address: &str) -> PyResult<Option<Py<PyTraceSite>>> {
        if let Some(site_data) = self.data.sites.get(address) {
            let py_site = PyTraceSite {
                data: site_data.clone(),
            };
            Ok(Some(Py::new(py, py_site)?))
        } else {
            Ok(None)
        }
    }

    /// Get all addresses in the trace
    fn addresses(&self) -> Vec<String> {
        self.data.sites.keys().cloned().collect()
    }

    /// Filter sites by observation status
    fn filter_sites(&self, py: Python<'_>, observed: bool) -> PyResult<Vec<Py<PyTraceSite>>> {
        let mut sites = Vec::new();
        for site_data in self.data.sites.values() {
            if site_data.is_observed == observed {
                let py_site = PyTraceSite {
                    data: site_data.clone(),
                };
                sites.push(Py::new(py, py_site)?);
            }
        }
        Ok(sites)
    }

    /// Get only observed sites
    fn observed_sites(&self, py: Python<'_>) -> PyResult<Vec<Py<PyTraceSite>>> {
        self.filter_sites(py, true)
    }

    /// Get only sampled sites
    fn sampled_sites(&self, py: Python<'_>) -> PyResult<Vec<Py<PyTraceSite>>> {
        self.filter_sites(py, false)
    }

    /// Number of sites in the trace
    fn __len__(&self) -> usize {
        self.data.sites.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExecutionTrace(sites={}, total_log_prob={:.4})",
            self.data.sites.len(),
            self.data.total_log_prob
        )
    }
}

impl PyExecutionTrace {
    /// Create from a native backend trace
    pub fn from_native_trace(trace: &RustTrace<NativeBackend<f64>>) -> Self {
        Self {
            data: ExecutionTraceData::from_native_trace(trace),
        }
    }

    /// Create from a burn backend trace
    pub fn from_burn_trace(trace: &RustTrace<BurnBackend<Autodiff<NdArray<f64>>>>) -> Self {
        Self {
            data: ExecutionTraceData::from_burn_trace(trace),
        }
    }
}
