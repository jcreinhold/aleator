//! SMC result types for Python bindings.
//!
//! This module provides result types that encapsulate the output of SMC algorithms,
//! including weighted particles, effective sample size, and other diagnostics.

use aleator::smc::SMCResult as RustSMCResult;
use numpy::PyArray1;
use pyo3::prelude::*;

/// Result of SMC inference.
///
/// This class contains the weighted particle population and associated diagnostics
/// from an SMC run. Particles approximate the posterior distribution.
///
/// # Attributes
///
/// - `particles`: Array of particle values (`num_particles`,)
/// - `weights`: Normalized particle weights (`num_particles`,)
/// - `log_weights`: Log-space weights before normalization
/// - `ess`: Effective sample size
/// - `resampling_count`: Number of times resampling was triggered
/// - `log_marginal_likelihood`: Estimated log marginal likelihood
///
/// # Mathematical Details
///
/// The posterior distribution is approximated as:
/// ```text
/// p(θ|y) ≈ Σᵢ wᵢ δ(θ - θᵢ)
/// ```
///
/// where wᵢ are the normalized weights and θᵢ are the particles.
///
/// The effective sample size (ESS) measures the efficiency:
/// ```text
/// ESS = 1 / Σᵢ wᵢ²
/// ```
///
/// # Examples
///
/// ```python
/// # Run SMC
/// result = smc.run(model, config)
///
/// # Access results
/// print(f"Posterior mean: {result.mean}")
/// print(f"Posterior std: {result.std}")
/// print(f"ESS: {result.ess:.0f} ({result.ess_ratio:.1%})")
///
/// # Get credible intervals
/// lower, upper = result.credible_interval(0.95)
/// print(f"95% CI: [{lower:.3f}, {upper:.3f}]")
/// ```
#[pyclass(name = "SMCResult", module = "aleator")]
pub struct PySMCResult {
    particles: Vec<f64>,
    weights: Vec<f64>,
    log_weights: Vec<f64>,
    ess: f64,
    resampling_count: usize,
    log_marginal_likelihood: f64,
}

impl PySMCResult {
    /// Create from Rust SMC result
    pub fn from_rust_result(result: &RustSMCResult<f64>) -> Self {
        // Extract particle values
        let particles: Vec<f64> = result.particles.iter().map(|p| p.value).collect();

        // Extract log weights
        let log_weights: Vec<f64> = result.particles.iter().map(|p| p.log_weight).collect();

        // Compute normalized weights
        let max_log_weight = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = if log_weights.iter().all(|&w| (w - max_log_weight).abs() < 1e-10) {
            // Uniform weights after resampling
            vec![1.0 / particles.len() as f64; particles.len()]
        } else {
            // Normalize weights
            let sum_exp: f64 = log_weights.iter().map(|&w| (w - max_log_weight).exp()).sum();
            log_weights
                .iter()
                .map(|&w| ((w - max_log_weight).exp() / sum_exp))
                .collect()
        };

        // Compute ESS from the last recorded value
        let ess = result
            .effective_sample_sizes
            .last()
            .copied()
            .unwrap_or(particles.len() as f64);

        Self {
            particles,
            weights,
            log_weights,
            ess,
            resampling_count: result.resampling_times.len(),
            log_marginal_likelihood: result.log_marginal_likelihood,
        }
    }
}

#[pymethods]
impl PySMCResult {
    /// Get particle values as `NumPy` array.
    ///
    /// Returns:
    ///     `NumPy` array of shape (`num_particles`,) containing particle values
    #[getter]
    fn particles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.particles.clone())
    }

    /// Get normalized weights as `NumPy` array.
    ///
    /// Returns:
    ///     `NumPy` array of shape (`num_particles`,) containing normalized weights
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.weights.clone())
    }

    /// Get log weights (before normalization) as `NumPy` array.
    ///
    /// Returns:
    ///     `NumPy` array of shape (`num_particles`,) containing log weights
    #[getter]
    fn log_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.log_weights.clone())
    }

    /// Get effective sample size.
    ///
    /// ESS measures how many independent samples the weighted particle
    /// population is worth. Higher is better, with max equal to `num_particles`.
    ///
    /// Returns:
    ///     Effective sample size
    #[getter]
    const fn ess(&self) -> f64 {
        self.ess
    }

    /// Get ESS as a ratio of total particles.
    ///
    /// Returns:
    ///     ESS / `num_particles`, between 0 and 1
    #[getter]
    fn ess_ratio(&self) -> f64 {
        self.ess / self.particles.len() as f64
    }

    /// Get number of times resampling was performed.
    ///
    /// Returns:
    ///     Resampling count
    #[getter]
    const fn resampling_count(&self) -> usize {
        self.resampling_count
    }

    /// Get estimated log marginal likelihood.
    ///
    /// This is the logarithm of the normalizing constant p(y).
    ///
    /// Returns:
    ///     Log marginal likelihood estimate
    #[getter]
    const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Get number of particles.
    ///
    /// Returns:
    ///     Number of particles
    #[getter]
    fn num_particles(&self) -> usize {
        self.particles.len()
    }

    /// Compute weighted mean of particles.
    ///
    /// Returns:
    ///     Weighted mean estimate
    #[getter]
    fn mean(&self) -> f64 {
        self.particles.iter().zip(&self.weights).map(|(p, w)| p * w).sum()
    }

    /// Compute weighted variance of particles.
    ///
    /// Returns:
    ///     Weighted variance estimate
    #[getter]
    fn variance(&self) -> f64 {
        let mean = self.mean();
        self.particles
            .iter()
            .zip(&self.weights)
            .map(|(p, w)| w * (p - mean).powi(2))
            .sum()
    }

    /// Compute weighted standard deviation of particles.
    ///
    /// Returns:
    ///     Weighted standard deviation estimate
    #[getter]
    fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Compute credible interval.
    ///
    /// Uses weighted quantiles to compute the credible interval.
    ///
    /// Args:
    ///     confidence: Confidence level (e.g., 0.95 for 95% CI)
    ///
    /// Returns:
    ///     Tuple of (lower, upper) bounds
    ///
    /// Raises:
    ///     `ValueError`: If confidence is not in (0, 1)
    pub fn credible_interval(&self, confidence: f64) -> PyResult<(f64, f64)> {
        if !(0.0..1.0).contains(&confidence) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Confidence must be between 0 and 1",
            ));
        }

        let alpha = (1.0 - confidence) / 2.0;
        let lower = self.weighted_quantile(alpha)?;
        let upper = self.weighted_quantile(1.0 - alpha)?;

        Ok((lower, upper))
    }

    /// Compute weighted quantile.
    ///
    /// Args:
    ///     q: Quantile to compute (between 0 and 1)
    ///
    /// Returns:
    ///     Weighted quantile value
    ///
    /// Raises:
    ///     `ValueError`: If q is not in [0, 1]
    pub fn weighted_quantile(&self, q: f64) -> PyResult<f64> {
        if !(0.0..=1.0).contains(&q) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Quantile must be between 0 and 1",
            ));
        }

        // Sort particles by value
        let mut indexed_particles: Vec<(usize, f64)> =
            self.particles.iter().enumerate().map(|(i, &p)| (i, p)).collect();
        indexed_particles.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Compute cumulative weights
        let mut cumsum = 0.0;
        for &(idx, _) in &indexed_particles {
            cumsum += self.weights.get(idx).copied().unwrap_or(0.0);
            if cumsum >= q {
                return Ok(self.particles.get(idx).copied().unwrap_or(0.0));
            }
        }

        // Return last particle if we haven't found the quantile
        Ok(indexed_particles
            .last()
            .and_then(|(idx, _)| self.particles.get(*idx).copied())
            .unwrap_or(0.0))
    }

    /// Get top particles by weight.
    ///
    /// Args:
    ///     n: Number of top particles to return
    ///
    /// Returns:
    ///     Tuple of (particles, weights) arrays for top n particles
    pub fn top_particles<'py>(
        &self,
        py: Python<'py>,
        n: usize,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let n = n.min(self.particles.len());

        // Get indices sorted by weight (descending)
        let mut indices: Vec<usize> = (0..self.particles.len()).collect();
        indices.sort_by(|&a, &b| {
            self.weights
                .get(b)
                .and_then(|wb| self.weights.get(a).and_then(|wa| wb.partial_cmp(wa)))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let top_particles: Vec<f64> = indices
            .iter()
            .take(n)
            .filter_map(|&i| self.particles.get(i).copied())
            .collect();
        let top_weights: Vec<f64> = indices
            .iter()
            .take(n)
            .filter_map(|&i| self.weights.get(i).copied())
            .collect();

        (
            PyArray1::from_vec(py, top_particles),
            PyArray1::from_vec(py, top_weights),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "SMCResult(num_particles={}, ess={:.1}, mean={:.3}, std={:.3})",
            self.particles.len(),
            self.ess,
            self.mean(),
            self.std()
        )
    }

    fn __len__(&self) -> usize {
        self.particles.len()
    }
}
