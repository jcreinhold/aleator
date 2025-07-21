//! Python bindings for Aleator probabilistic programming library

mod backend;
mod burn_backend;
mod context;
mod distributions;
mod error;
mod init_method;
mod mcmc;
mod trace;

use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

/// Aleator Python module
#[pymodule]
fn _aleator_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Backend types
    m.add_class::<backend::PyNativeBackend>()?;

    // Context types
    m.add_class::<context::PyContext>()?;
    m.add_function(wrap_pyfunction!(context::scope, m)?)?;

    // Trace types
    m.add_class::<trace::PyTraceSite>()?;
    m.add_class::<trace::PyExecutionTrace>()?;

    // Distribution types
    m.add_class::<distributions::PyNormal>()?;
    m.add_class::<distributions::PyBeta>()?;
    m.add_class::<distributions::PyUniform>()?;
    m.add_class::<distributions::PyGamma>()?;
    m.add_class::<distributions::PyBernoulli>()?;
    m.add_class::<distributions::PyCategorical>()?;

    // Distribution factory functions
    m.add_function(wrap_pyfunction!(distributions::py_normal, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::py_beta, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::py_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::py_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::py_bernoulli, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::py_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::forward_sample, m)?)?;

    // MCMC types
    m.add_class::<mcmc::PyMetropolisHastings>()?;
    m.add_class::<mcmc::PyMCMCConfig>()?;
    m.add_class::<mcmc::PyMCMCResult>()?;
    m.add_class::<mcmc::PyChainDiagnostics>()?;

    // Init method types and factory functions
    m.add_class::<init_method::PyInitMethod>()?;
    m.add_class::<init_method::PyFromPrior>()?;
    m.add_class::<init_method::PyFromValue>()?;
    m.add_class::<init_method::PyJittered>()?;
    m.add_function(wrap_pyfunction!(init_method::from_prior, m)?)?;
    m.add_function(wrap_pyfunction!(init_method::from_value, m)?)?;
    m.add_function(wrap_pyfunction!(init_method::jittered, m)?)?;

    // Burn backend types (if feature enabled)
    m.add_class::<burn_backend::PyAutodiffScalar>()?;
    m.add_class::<burn_backend::PyGradients>()?;
    m.add_function(wrap_pyfunction!(burn_backend::backward, m)?)?;
    m.add_function(wrap_pyfunction!(burn_backend::is_burn_backend_available, m)?)?;

    Ok(())
}
