pub mod config;
pub mod error;
pub mod result;
pub mod sampler;

// Re-export key types for cleaner imports
pub use config::{InitMethod, MCMCConfig};
pub use error::InferenceError;
pub use result::{InferenceResult, MCMCResult, ParameterSamples};
pub use sampler::MCMCSampler;
