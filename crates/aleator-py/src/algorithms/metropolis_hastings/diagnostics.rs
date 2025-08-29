//! Chain diagnostics for MCMC

use aleator::inference::ChainDiagnostics as RustDiagnostics;
use pyo3::prelude::*;

/// Python wrapper for chain diagnostics
#[pyclass(name = "ChainDiagnostics", module = "aleator")]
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
        self.inner.has_converged()
    }

    /// Get diagnostic warnings
    pub fn warnings(&self) -> Vec<&'static str> {
        // Generate warnings based on thresholds
        let mut warnings = Vec::new();

        if self.inner.r_hat > 1.1 {
            warnings.push("R-hat > 1.1 suggests poor convergence");
        }
        if self.inner.r_hat > 1.01 && self.inner.r_hat <= 1.1 {
            warnings.push("R-hat > 1.01 suggests marginal convergence");
        }
        if self.inner.ess < 100.0 {
            warnings.push("Low ESS suggests high autocorrelation");
        }
        if self.inner.acceptance_rate < 0.1 {
            warnings.push("Very low acceptance rate");
        } else if self.inner.acceptance_rate < 0.2 {
            warnings.push("Low acceptance rate may indicate poor mixing");
        } else if self.inner.acceptance_rate > 0.9 {
            warnings.push("Very high acceptance rate may indicate small step size");
        }
        if self.inner.divergences > 0 {
            warnings.push("Divergent transitions detected");
        }

        warnings
    }

    fn __repr__(&self) -> String {
        format!(
            "ChainDiagnostics(r_hat={:.4}, ess={:.1}, acceptance_rate={:.4}, divergences={})",
            self.inner.r_hat, self.inner.ess, self.inner.acceptance_rate, self.inner.divergences
        )
    }
}
