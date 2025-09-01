pub mod config;
pub mod error;
pub mod inference;
pub mod result;

// Re-export key types for cleaner imports
pub use config::{ResamplingMethod, SMCConfig};
pub use error::SMCError;
pub use inference::{smc, smc_default};
pub use result::{SMCResult, SMCStep};
