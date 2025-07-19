//! Chain diagnostics for MCMC

use aleator::inference::ChainDiagnostics as RustDiagnostics;
use pyo3::prelude::*;

/// Python wrapper for chain diagnostics
#[pyclass(name = "ChainDiagnostics")]
pub struct PyChainDiagnostics {
    pub inner: RustDiagnostics,
}

#[pymethods]
impl PyChainDiagnostics {
    #[getter]
    const fn r_hat(&self) -> f64 {
        self.inner.r_hat
    }

    #[getter]
    const fn ess(&self) -> f64 {
        self.inner.ess
    }

    #[getter]
    const fn ess_per_second(&self) -> f64 {
        self.inner.ess_per_second
    }

    #[getter]
    const fn acceptance_rate(&self) -> f64 {
        self.inner.acceptance_rate
    }

    #[getter]
    const fn divergences(&self) -> usize {
        self.inner.divergences
    }

    /// Check if chains have converged
    pub fn is_converged(&self) -> bool {
        self.inner.is_converged()
    }

    /// Get diagnostic warnings
    pub fn warnings(&self) -> Vec<&'static str> {
        self.inner.warnings()
    }

    fn __repr__(&self) -> String {
        format!(
            "ChainDiagnostics(r_hat={:.4}, ess={:.1}, acceptance_rate={:.4}, divergences={})",
            self.inner.r_hat, self.inner.ess, self.inner.acceptance_rate, self.inner.divergences
        )
    }
}
