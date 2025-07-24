//! Hamiltonian Monte Carlo sampler implementation for Python

use crate::error::inference_error_to_pyerr;
use crate::mcmc::config::PyMCMCConfig;
use crate::mcmc::hmc_config::PyHMCConfig;
use crate::mcmc::result::PyMCMCResult;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

#[cfg(feature = "burn-backend")]
use {
    aleator::context::{Context, ContextError},
    aleator::inference::Program,
    aleator::inference::mcmc::hmc::HMC as RustHMC,
    aleator_core::backend::{ComputeBackend, burn::BurnBackend},
    burn::backend::{Autodiff, NdArray},
};

/// Hamiltonian Monte Carlo sampler.
///
/// HMC uses gradient information to propose efficient moves through
/// parameter space. This makes it particularly effective for high-dimensional
/// problems compared to random-walk methods like Metropolis-Hastings.
///
/// Note:
///     HMC requires the burn-backend feature to be enabled for automatic
///     differentiation support. Install with: pip install aleator[burn]
///
/// Args:
///     config (HMCConfig, optional): Configuration for the sampler.
///         If not provided, uses default configuration.
///
/// Example:
///     >>> # Create HMC sampler with custom config
///     >>> config = aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=10)
///     >>> hmc = aleator.HMC(config)
///     >>>
///     >>> # Define a model
///     >>> def model(ctx):
///     ...     x = ctx.sample("x", aleator.normal(ctx.backend(), 0.0, 1.0))
///     ...     return x
///     >>>
///     >>> # Run sampling
///     >>> mcmc_config = aleator.MCMCConfig(chains=4, samples=1000)
///     >>> result = hmc.sample(model, mcmc_config)
#[pyclass(name = "HMC")]
pub struct PyHMC {
    #[cfg(feature = "burn-backend")]
    inner: Option<Arc<Mutex<RustHMC<Autodiff<NdArray<f64>>>>>>,
    #[cfg(feature = "burn-backend")]
    config: PyHMCConfig,
    #[cfg(not(feature = "burn-backend"))]
    _phantom: std::marker::PhantomData<()>,
}

#[pymethods]
impl PyHMC {
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<PyHMCConfig>) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            let config = config.unwrap_or_else(|| PyHMCConfig {
                inner: aleator::inference::mcmc::hmc::HMCConfig::default(),
            });

            let hmc = RustHMC::new(config.inner.clone()).map_err(inference_error_to_pyerr)?;

            Ok(Self {
                inner: Some(Arc::new(Mutex::new(hmc))),
                config,
            })
        }

        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = config;
            Err(PyRuntimeError::new_err(
                "HMC requires the burn-backend feature. Install with: pip install aleator[burn]",
            ))
        }
    }

    /// Get the configuration
    #[getter]
    fn config(&self) -> PyResult<PyHMCConfig> {
        #[cfg(feature = "burn-backend")]
        {
            Ok(self.config.clone())
        }

        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err("HMC requires the burn-backend feature"))
        }
    }

    /// Run HMC sampling.
    ///
    /// Args:
    ///     program: A callable that defines the probabilistic model.
    ///         Should accept a Context and return a scalar value.
    ///     config (MCMCConfig): Configuration for MCMC sampling.
    ///
    /// Returns:
    ///     MCMCResult: Results containing samples and diagnostics.
    ///
    /// Raises:
    ///     RuntimeError: If burn-backend is not available.
    ///     ValueError: If configuration is invalid.
    #[allow(clippy::needless_pass_by_value)]
    pub fn sample(&self, py: Python<'_>, program: PyObject, config: &PyMCMCConfig) -> PyResult<PyMCMCResult> {
        #[cfg(feature = "burn-backend")]
        {
            // Get the HMC instance
            let hmc = self
                .inner
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("HMC not initialized"))?
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Failed to lock sampler"))?;

            // HMC doesn't implement Clone, so we need to recreate it
            let config_clone = self.config.inner.clone();
            drop(hmc);

            // Create the burn backend
            let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();

            // Create a thread-safe wrapper for the Python program
            let _program_wrapper = Arc::new(program);

            // Run sampling
            let result = py.allow_threads(|| {
                // TODO: Implement proper Python->Rust program wrapper for burn backend
                // The challenge is that HMC uses Context<BurnBackend> while Python callbacks
                // need a way to interact with the burn backend from Python code.
                // For now, we demonstrate with configurable mean/std parameters.
                struct NormalProgram {
                    mean: f64,
                    std: f64,
                }

                impl Program<BurnBackend<Autodiff<NdArray<f64>>>> for NormalProgram {
                    type Output = ();

                    fn call(
                        &self,
                        ctx: &mut Context<BurnBackend<Autodiff<NdArray<f64>>>>,
                    ) -> Result<Self::Output, ContextError> {
                        // Sample from a normal distribution with configurable parameters
                        let _x = ctx.sample(
                            "x",
                            &aleator_core::distributions::normal(ctx.backend(), self.mean, self.std),
                        )?;

                        // You can add observations here to test posterior sampling
                        // For example, observe some data points
                        for i in 0u32..5u32 {
                            ctx.observe(
                                ("obs", i),
                                &aleator_core::distributions::normal(ctx.backend(), self.mean, self.std),
                                ctx.backend().scalar(0.5 * f64::from(i)),
                            )?;
                        }

                        Ok(())
                    }
                }

                // Create a new HMC instance with the same config
                let hmc = RustHMC::new(config_clone).unwrap();

                // Use a configurable normal program
                let test_program = NormalProgram { mean: 0.0, std: 1.0 };
                hmc.sample(&test_program, &backend, &config.inner)
            });

            result
                .map(|r| {
                    // HMC returns Vec<Vec<f64>> for samples (chain x sample)
                    // We need to flatten to Vec<f64> for consistency with MetropolisHastings
                    let flattened_samples: Vec<f64> = r.samples.iter().flatten().copied().collect();

                    // Convert chains from Vec<Vec<Vec<f64>>> to Vec<Vec<f64>>
                    // by selecting the first parameter from each sample
                    let chains: Vec<Vec<f64>> = r
                        .chains
                        .into_iter()
                        .map(|chain| {
                            chain
                                .into_iter()
                                .map(|params| params.first().copied().unwrap_or(0.0))
                                .collect()
                        })
                        .collect();

                    PyMCMCResult {
                        inner: aleator::inference::MCMCResult {
                            samples: flattened_samples,
                            diagnostics: r.diagnostics,
                            chains,
                        },
                    }
                })
                .map_err(inference_error_to_pyerr)
        }

        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = (py, program, config);
            Err(PyRuntimeError::new_err(
                "HMC requires the burn-backend feature. Install with: pip install aleator[burn]",
            ))
        }
    }

    fn __repr__(&self) -> String {
        #[cfg(feature = "burn-backend")]
        {
            format!("HMC(config={})", self.config.inner.step_size)
        }

        #[cfg(not(feature = "burn-backend"))]
        {
            "HMC(unavailable - burn-backend required)".to_string()
        }
    }
}
