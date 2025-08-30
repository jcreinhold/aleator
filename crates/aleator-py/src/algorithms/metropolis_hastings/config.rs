//! MCMC configuration types for Python bindings

use crate::internal::init_method::{PyFromPrior, PyFromValue, PyJittered};
use aleator::metropolis_hastings::{InitMethod, MCMCConfig as RustConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// MCMC configuration
#[pyclass(name = "MCMCConfig", module = "aleator")]
pub struct PyMCMCConfig {
    pub inner: RustConfig,
}

#[pymethods]
impl PyMCMCConfig {
    #[new]
    #[pyo3(signature = (chains=None, warmup=None, samples=None, thin=None, seed=None, init_method=None))]
    pub fn new(
        chains: Option<usize>,
        warmup: Option<usize>,
        samples: Option<usize>,
        thin: Option<usize>,
        seed: Option<u64>,
        init_method: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut config = RustConfig::default();
        if let Some(c) = chains {
            config = config.with_chains(c);
        }
        if let Some(w) = warmup {
            config = config.with_warmup(w);
        }
        if let Some(s) = samples {
            config = config.with_samples(s);
        }
        if let Some(t) = thin {
            config = config.with_thin(t);
        }
        if let Some(seed_val) = seed {
            config = config.with_seed(Some(seed_val));
        }
        if let Some(method) = init_method {
            if method.is_instance_of::<PyFromPrior>() {
                config = config.init_method(InitMethod::FromPrior);
            } else if let Ok(from_value) = method.extract::<PyRef<PyFromValue>>() {
                // Convert FromValue to Fixed (using first value if available)
                if let Some(&first_val) = from_value.values.first() {
                    config = config.init_method(InitMethod::Fixed(first_val));
                }
            } else if let Ok(jittered) = method.extract::<PyRef<PyJittered>>() {
                // Convert Jittered to Dispersed
                config = config.init_method(InitMethod::Dispersed {
                    center: 0.0,
                    scale: jittered.scale,
                });
            } else {
                return Err(PyValueError::new_err("Invalid init method"));
            }
        }
        Ok(Self { inner: config })
    }

    /// Set number of chains
    pub fn set_chains(mut slf: PyRefMut<'_, Self>, chains: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_chains(chains);
        slf
    }

    /// Set warmup iterations
    pub fn set_warmup(mut slf: PyRefMut<'_, Self>, warmup: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_warmup(warmup);
        slf
    }

    /// Set number of samples
    pub fn set_samples(mut slf: PyRefMut<'_, Self>, samples: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_samples(samples);
        slf
    }

    /// Set thinning interval
    pub fn set_thin(mut slf: PyRefMut<'_, Self>, thin: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_thin(thin);
        slf
    }

    /// Set random seed
    pub fn set_seed(mut slf: PyRefMut<'_, Self>, seed: u64) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().with_seed(Some(seed));
        slf
    }

    /// Set initialization method
    pub fn init_method<'py>(mut slf: PyRefMut<'py, Self>, method: &Bound<'_, PyAny>) -> PyResult<PyRefMut<'py, Self>> {
        if method.is_instance_of::<PyFromPrior>() {
            slf.inner = slf.inner.clone().init_method(InitMethod::FromPrior);
        } else if let Ok(from_value) = method.extract::<PyRef<PyFromValue>>() {
            // Convert FromValue to Fixed (using first value if available)
            if let Some(&first_val) = from_value.values.first() {
                slf.inner = slf.inner.clone().init_method(InitMethod::Fixed(first_val));
            }
        } else if let Ok(jittered) = method.extract::<PyRef<PyJittered>>() {
            // Convert Jittered to Dispersed
            slf.inner = slf.inner.clone().init_method(InitMethod::Dispersed {
                center: 0.0,
                scale: jittered.scale,
            });
        } else {
            return Err(PyValueError::new_err("Invalid init method"));
        }
        Ok(slf)
    }

    /// Create a default configuration
    #[staticmethod]
    pub fn create_default() -> Self {
        Self {
            inner: RustConfig::default(),
        }
    }

    #[getter]
    const fn chains(&self) -> usize {
        self.inner.get_chains()
    }

    #[getter]
    const fn warmup(&self) -> usize {
        self.inner.get_warmup()
    }

    #[getter]
    const fn samples(&self) -> usize {
        self.inner.get_samples()
    }

    #[getter]
    const fn thin(&self) -> usize {
        self.inner.get_thin()
    }

    #[getter]
    const fn seed(&self) -> Option<u64> {
        self.inner.get_seed()
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCConfig(chains={}, warmup={}, samples={}, thin={}, seed={:?})",
            self.inner.get_chains(),
            self.inner.get_warmup(),
            self.inner.get_samples(),
            self.inner.get_thin(),
            self.inner.get_seed()
        )
    }
}
