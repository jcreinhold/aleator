//! NUTS sampling results for Python.

use pyo3::prelude::*;

/// NUTS sampling results.
#[pyclass(name = "NUTSResults")]
pub struct PyNUTSResults {
    /// Samples as 2D array (iterations x parameters)
    #[pyo3(get)]
    pub samples: Vec<Vec<f64>>,

    /// Number of divergent transitions
    #[pyo3(get)]
    pub num_divergent: usize,

    /// Average acceptance probability
    #[pyo3(get)]
    pub mean_accept_prob: f64,

    /// Average tree depth
    #[pyo3(get)]
    pub mean_tree_depth: f64,
}

#[pymethods]
impl PyNUTSResults {
    /// Get parameter means.
    #[allow(clippy::indexing_slicing)] // Bounds checked by is_empty()
    fn means(&self) -> Vec<f64> {
        if self.samples.is_empty() {
            return vec![];
        }

        let n_params = self.samples[0].len();
        let n_samples = self.samples.len() as f64;

        (0..n_params)
            .map(|i| self.samples.iter().map(|s| s[i]).sum::<f64>() / n_samples)
            .collect()
    }

    /// Get parameter standard deviations.
    #[allow(clippy::indexing_slicing)] // Bounds checked by is_empty()
    fn stds(&self) -> Vec<f64> {
        if self.samples.is_empty() {
            return vec![];
        }

        let means = self.means();
        let n_samples = self.samples.len() as f64;

        means
            .iter()
            .enumerate()
            .map(|(i, &mean)| {
                let variance = self.samples.iter().map(|s| (s[i] - mean).powi(2)).sum::<f64>() / (n_samples - 1.0);
                variance.sqrt()
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "NUTSResults(samples={}, divergent={}, accept_prob={:.3})",
            self.samples.len(),
            self.num_divergent,
            self.mean_accept_prob
        )
    }
}
