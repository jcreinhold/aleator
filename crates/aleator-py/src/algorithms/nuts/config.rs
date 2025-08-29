//! NUTS configuration for Python bindings.

use pyo3::prelude::*;

/// NUTS sampler configuration.
#[pyclass(name = "NUTSConfig", module = "aleator")]
#[derive(Clone)]
pub struct PyNUTSConfig {
    /// Target acceptance probability for step size adaptation
    #[pyo3(get, set)]
    pub target_accept_prob: f64,

    /// Maximum tree depth to prevent infinite loops
    #[pyo3(get, set)]
    pub max_tree_depth: usize,

    /// Step size for leapfrog integrator (optional, will be adapted)
    #[pyo3(get, set)]
    pub step_size: Option<f64>,

    /// Number of adaptation steps
    #[pyo3(get, set)]
    pub adapt_steps: usize,

    /// Use diagonal mass matrix (vs full)
    #[pyo3(get, set)]
    pub diagonal_mass: bool,

    /// Random seed for reproducibility
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl PyNUTSConfig {
    #[new]
    #[pyo3(signature = (*, target_accept_prob=0.8, max_tree_depth=10, step_size=None, adapt_steps=1000, diagonal_mass=true, seed=None))]
    fn new(
        target_accept_prob: f64,
        max_tree_depth: usize,
        step_size: Option<f64>,
        adapt_steps: usize,
        diagonal_mass: bool,
        seed: Option<u64>,
    ) -> Self {
        Self {
            target_accept_prob,
            max_tree_depth,
            step_size,
            adapt_steps,
            diagonal_mass,
            seed,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "NUTSConfig(target_accept={:.2}, max_depth={}, adapt_steps={})",
            self.target_accept_prob, self.max_tree_depth, self.adapt_steps
        )
    }
}
