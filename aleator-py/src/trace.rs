//! Execution trace types for Python bindings

use aleator::context::{ExecutionTrace as RustTrace, SampleSite as RustSampleSite};
use aleator_core::backend::{NativeBackend, TensorOps};
use pyo3::prelude::*;

/// Python wrapper for trace site
#[pyclass(name = "TraceSite")]
pub struct PyTraceSite {
    pub inner: RustSampleSite<NativeBackend<f64>>,
}

#[pymethods]
impl PyTraceSite {
    /// Get the name/address of this site
    #[getter]
    fn name(&self) -> String {
        self.inner.address.to_string()
    }

    /// Get the address of this site (alias for name)
    #[getter]
    fn address(&self) -> String {
        self.inner.address.to_string()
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
        self.inner.value.as_scalar()
    }

    /// Get the log probability at this site
    #[getter]
    fn log_prob(&self) -> f64 {
        self.inner.log_prob.as_scalar()
    }

    /// Get the distribution type name
    #[getter]
    fn dist_type(&self) -> &str {
        &self.inner.distribution_type
    }

    fn __repr__(&self) -> String {
        format!(
            "TraceSite(address='{}', value={:.4}, log_prob={:.4}, is_observed={})",
            self.inner.address,
            self.value(),
            self.log_prob(),
            self.inner.is_observed
        )
    }
}

/// Python wrapper for execution trace
#[pyclass(name = "ExecutionTrace")]
pub struct PyExecutionTrace {
    pub inner: RustTrace<NativeBackend<f64>>,
}

#[pymethods]
impl PyExecutionTrace {
    /// Get the total log probability of the trace
    fn total_log_prob(&self) -> f64 {
        self.inner.total_log_prob().as_scalar()
    }

    /// Get all sites in the trace
    fn sites(&self, py: Python<'_>) -> PyResult<Vec<Py<PyTraceSite>>> {
        let mut sites = Vec::new();
        for site in self.inner.sites().values() {
            let py_site = PyTraceSite {
                inner: site.as_ref().clone(),
            };
            sites.push(Py::new(py, py_site)?);
        }
        Ok(sites)
    }

    /// Get a specific site by address
    fn get_site(&self, py: Python<'_>, address: &str) -> PyResult<Option<Py<PyTraceSite>>> {
        // Convert string to Address
        let addr = aleator::address::Address::dynamic(address);

        if let Some(site) = self.inner.get(&addr) {
            let py_site = PyTraceSite { inner: site.clone() };
            Ok(Some(Py::new(py, py_site)?))
        } else {
            Ok(None)
        }
    }

    /// Get all addresses in the trace
    fn addresses(&self) -> Vec<String> {
        self.inner.sites().keys().map(|addr| format!("{addr}")).collect()
    }

    /// Filter sites by observation status
    fn filter_sites(&self, py: Python<'_>, observed: bool) -> PyResult<Vec<Py<PyTraceSite>>> {
        let mut sites = Vec::new();
        for site in self.inner.sites().values() {
            if site.as_ref().is_observed == observed {
                let py_site = PyTraceSite {
                    inner: site.as_ref().clone(),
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
        self.inner.sites().len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExecutionTrace(sites={}, total_log_prob={:.4})",
            self.inner.sites().len(),
            self.total_log_prob()
        )
    }
}
