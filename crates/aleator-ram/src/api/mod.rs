//! Public API for Robust Adaptive Metropolis.

mod config;
mod error;
mod inference;
mod result;

pub use config::RAMConfig;
pub use error::RAMError;
pub use inference::ram;
pub use result::MCMCResult as RAMResult;

// Re-export the concrete context type
pub use crate::sampling::RAMContext;
