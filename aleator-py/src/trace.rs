//! Execution trace types for Python bindings

use aleator::context::{ExecutionTrace as RustTrace, SampleSite as RustSampleSite};
use aleator_core::backend::{ComputationBackend, SimpleBackend};
use pyo3::prelude::*;

/// Python wrapper for trace site
#[pyclass(name = "TraceSite")]
pub struct PyTraceSite {
    pub inner: RustSampleSite<SimpleBackend>,
}

#[pymethods]
impl PyTraceSite {
    /// Get the name/address of this site
    #[getter]
    fn name(&self) -> &str {
        &self.inner.address
    }

    /// Get the address of this site (alias for name)
    #[getter]
    fn address(&self) -> &str {
        &self.inner.address
    }

    /// Check if this is a sample site
    #[getter]
    const fn is_sample(&self) -> bool {
        !self.inner.is_observed
    }

    /// Check if this is an observed site
    #[getter]
    const fn is_observed(&self) -> bool {
        self.inner.is_observed
    }

    /// Get the sampled or observed value
    #[getter]
    fn value(&self) -> f64 {
        <SimpleBackend as ComputationBackend>::to_f64(&self.inner.value)
    }

    /// Get the log probability at this site
    #[getter]
    fn log_prob(&self) -> f64 {
        <SimpleBackend as ComputationBackend>::to_f64(&self.inner.log_prob)
    }

    /// Get the distribution type name
    #[getter]
    fn dist_type(&self) -> &str {
        &self.inner.dist_info.type_name
    }

    /// Get distribution parameters as a list
    #[getter]
    fn dist_params(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(self
            .inner
            .dist_info
            .parameters
            .clone()
            .into_pyobject(py)?
            .into_any()
            .into())
    }

    fn __repr__(&self) -> String {
        format!(
            "TraceSite(address='{}', is_sample={}, value={:.4}, log_prob={:.4}, observed={})",
            self.inner.address,
            !self.inner.is_observed,
            <SimpleBackend as ComputationBackend>::to_f64(&self.inner.value),
            <SimpleBackend as ComputationBackend>::to_f64(&self.inner.log_prob),
            if self.inner.is_observed { "True" } else { "False" }
        )
    }
}

/// Python wrapper for execution trace
#[pyclass(name = "ExecutionTrace")]
pub struct PyExecutionTrace {
    pub inner: RustTrace<SimpleBackend>,
}

#[pymethods]
impl PyExecutionTrace {
    /// Get all sites in the trace
    fn sites(&self) -> Vec<PyTraceSite> {
        self.inner
            .iter()
            .map(|site| PyTraceSite { inner: site.clone() })
            .collect()
    }

    /// Get all sample sites
    fn sample_sites(&self) -> Vec<PyTraceSite> {
        self.inner
            .iter()
            .filter(|site| !site.is_observed)
            .map(|site| PyTraceSite { inner: site.clone() })
            .collect()
    }

    /// Get all observe sites
    fn observe_sites(&self) -> Vec<PyTraceSite> {
        self.inner
            .iter()
            .filter(|site| site.is_observed)
            .map(|site| PyTraceSite { inner: site.clone() })
            .collect()
    }

    /// Get total log probability
    #[getter]
    fn log_prob(&self) -> f64 {
        <SimpleBackend as ComputationBackend>::to_f64(&self.inner.total_log_prob())
    }

    /// Get total log probability (method version for compatibility)
    fn total_log_prob(&self) -> f64 {
        <SimpleBackend as ComputationBackend>::to_f64(&self.inner.total_log_prob())
    }

    /// Get log prior probability
    fn log_prior(&self) -> f64 {
        self.inner
            .iter()
            .filter(|site| !site.is_observed)
            .map(|site| <SimpleBackend as ComputationBackend>::to_f64(&site.log_prob))
            .sum()
    }

    /// Get log likelihood
    fn log_likelihood(&self) -> f64 {
        self.inner
            .iter()
            .filter(|site| site.is_observed)
            .map(|site| <SimpleBackend as ComputationBackend>::to_f64(&site.log_prob))
            .sum()
    }

    /// Get a specific site by name
    fn get_site(&self, name: &str) -> Option<PyTraceSite> {
        self.inner
            .iter()
            .find(|site| site.address == name)
            .map(|site| PyTraceSite { inner: site.clone() })
    }

    /// Get number of sites
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExecutionTrace(sites={}, total_log_prob={:.4})",
            self.inner.len(),
            <SimpleBackend as ComputationBackend>::to_f64(&self.inner.total_log_prob())
        )
    }
}
