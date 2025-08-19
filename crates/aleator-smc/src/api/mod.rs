pub mod config;
pub mod error;
pub mod result;

// Re-export key types for cleaner imports
pub use config::{ProgressCallback, ResamplingMethod, SMCConfig};
pub use error::SMCError;
pub use result::{SMCResult, SMCStep};
