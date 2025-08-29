//! MCMC result types

use crate::algorithms::metropolis_hastings::diagnostics::PyChainDiagnostics;
use aleator::metropolis_hastings::MCMCResult as RustMCMCResult;
use aleator::metropolis_hastings::api::result::ParameterSamples;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Python wrapper for MCMC results
#[pyclass(name = "MCMCResult", module = "aleator")]
pub struct PyMCMCResult {
    pub inner: RustMCMCResult<f64>,
}

impl PyMCMCResult {
    /// Convert from `MCMCResult<Vec<f64>>` to `PyMCMCResult`
    /// This flattens the vector samples into scalar samples
    pub fn from_mcmc_result(result: RustMCMCResult<Vec<f64>>) -> Self {
        // For HMC, we get Vec<f64> for each sample (multiple parameters)
        // For now, we'll just take the first parameter
        // In a full implementation, we'd handle multiple parameters properly
        let samples: Vec<f64> = result.samples.iter().filter_map(|v| v.first().copied()).collect();

        let chains: Vec<Vec<f64>> = result
            .chains
            .iter()
            .map(|chain| chain.iter().filter_map(|v| v.first().copied()).collect())
            .collect();

        let inner = RustMCMCResult {
            samples,
            chains,
            parameter_samples: ParameterSamples::new(), // TODO: Properly convert parameter samples from Vec<f64> result
            diagnostics: result.diagnostics,
        };

        Self { inner }
    }
}

#[pymethods]
impl PyMCMCResult {
    /// Get all samples as numpy array
    #[getter]
    pub fn samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.samples.clone().into_pyarray(py)
    }

    /// Get samples for a specific chain
    pub fn chain_samples<'py>(&self, py: Python<'py>, chain_id: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if chain_id >= self.inner.chains.len() {
            return Err(PyValueError::new_err(format!(
                "Chain {} not found (have {} chains)",
                chain_id,
                self.inner.chains.len()
            )));
        }

        let samples = self
            .inner
            .chains
            .get(chain_id)
            .ok_or_else(|| PyValueError::new_err(format!("Samples for chain {chain_id} not found")))?;

        Ok(samples.clone().into_pyarray(py))
    }

    /// Get chain diagnostics
    #[getter]
    fn diagnostics(&self) -> PyChainDiagnostics {
        PyChainDiagnostics {
            inner: self.inner.diagnostics.clone(),
        }
    }

    /// Get acceptance rate (if available)
    #[getter]
    fn acceptance_rate(&self) -> Option<f64> {
        // The acceptance rate is stored in diagnostics
        Some(self.inner.diagnostics.acceptance_rate)
    }

    /// Get all chains
    #[getter]
    fn chains(&self) -> Vec<Vec<f64>> {
        self.inner.chains.clone()
    }

    /// Get parameter samples as dictionary
    #[getter]
    fn parameter_samples(&self) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let dict = pyo3::types::PyDict::new(py);
            // Access the samples field which is a FxHashMap
            for (addr, samples) in &self.inner.parameter_samples.samples {
                let py_samples = samples.clone().into_pyarray(py);
                dict.set_item(addr.to_string(), py_samples)?;
            }
            Ok(dict.into())
        })
    }

    /// Overall mean across all chains
    pub fn mean(&self) -> f64 {
        if self.inner.samples.is_empty() {
            0.0
        } else {
            let n = self.inner.samples.len();
            #[allow(clippy::cast_precision_loss)]
            let divisor = n as f64;
            self.inner.samples.iter().sum::<f64>() / divisor
        }
    }

    /// Overall standard deviation
    pub fn std(&self) -> f64 {
        let n = self.inner.samples.len();
        if n < 2 {
            0.0
        } else {
            let mean = self.mean();
            #[allow(clippy::cast_precision_loss)]
            let divisor = (n.saturating_sub(1)) as f64;
            let variance = self.inner.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / divisor;
            variance.sqrt()
        }
    }

    /// R-hat convergence diagnostic (requires multiple chains)
    pub const fn r_hat(&self) -> f64 {
        self.inner.diagnostics.r_hat
    }

    /// Effective sample size
    pub const fn effective_sample_size(&self) -> f64 {
        self.inner.diagnostics.ess
    }

    /// Number of chains
    pub const fn num_chains(&self) -> usize {
        self.inner.chains.len()
    }

    /// Compute quantiles
    #[allow(clippy::cast_possible_truncation)]
    #[allow(clippy::cast_sign_loss)]
    #[allow(clippy::cast_precision_loss)]
    pub fn quantiles(&self, probs: Vec<f64>) -> PyResult<Vec<f64>> {
        let mut sorted_samples = self.inner.samples.clone();
        sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let n = sorted_samples.len();
        if n == 0 {
            return Err(PyValueError::new_err("No samples to compute quantiles"));
        }

        let mut quantiles = Vec::new();
        for prob in probs {
            if !(0.0..=1.0).contains(&prob) {
                return Err(PyValueError::new_err(format!("Probability {prob} must be in [0, 1]")));
            }

            let index = ((n.saturating_sub(1)) as f64 * prob) as usize;
            if let Some(&value) = sorted_samples.get(index) {
                quantiles.push(value);
            } else {
                return Err(PyValueError::new_err("Index out of bounds"));
            }
        }

        Ok(quantiles)
    }

    /// Compute highest density interval (HDI)
    #[allow(clippy::cast_possible_truncation)]
    #[allow(clippy::cast_sign_loss)]
    #[allow(clippy::cast_precision_loss)]
    pub fn hdi(&self, prob: f64) -> PyResult<(f64, f64)> {
        if prob <= 0.0 || prob >= 1.0 {
            return Err(PyValueError::new_err(format!(
                "Probability must be in (0, 1), got {prob}"
            )));
        }

        let mut sorted_samples = self.inner.samples.clone();
        sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let n = sorted_samples.len();
        if n == 0 {
            return Err(PyValueError::new_err("No samples to compute HDI"));
        }

        // Simple HDI implementation: find narrowest interval containing prob mass
        let n_included = ((n as f64) * prob).ceil() as usize;
        if n_included >= n {
            let first = sorted_samples.first().copied().unwrap_or(0.0);
            let last = sorted_samples.last().copied().unwrap_or(0.0);
            return Ok((first, last));
        }

        let mut min_width = f64::INFINITY;
        let mut best_low = 0;

        for i in 0..=(n.saturating_sub(n_included)) {
            let low_idx = i;
            let high_idx = i.saturating_add(n_included).saturating_sub(1);

            if let (Some(&low), Some(&high)) = (sorted_samples.get(low_idx), sorted_samples.get(high_idx)) {
                let width = high - low;
                if width < min_width {
                    min_width = width;
                    best_low = i;
                }
            }
        }

        let low_idx = best_low;
        let high_idx = best_low.saturating_add(n_included).saturating_sub(1);

        match (sorted_samples.get(low_idx), sorted_samples.get(high_idx)) {
            (Some(&low), Some(&high)) => Ok((low, high)),
            _ => Err(PyValueError::new_err("Failed to compute HDI")),
        }
    }

    /// Get total number of samples across all chains
    const fn __len__(&self) -> usize {
        self.inner.samples.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCResult(chains={}, samples={}, mean={:.4}, std={:.4})",
            self.inner.chains.len(),
            self.inner.samples.len(),
            self.mean(),
            self.std()
        )
    }
}
