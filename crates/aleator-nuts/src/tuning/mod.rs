//! Hyperparameter adaptation during warmup
//!
//! This module handles all adaptation that happens during the warmup phase:
//! - Step size tuning via dual averaging
//! - Mass matrix estimation from sample covariance
//! - Finding good initial positions and step sizes

pub mod dual_averaging;
pub mod initialization;
pub mod mass_matrix;
pub mod step_size_finder;

pub use dual_averaging::DualAveraging;
pub use initialization::NutsInitializer;
pub use mass_matrix::{AdaptationWindow, MassMatrixAdapter, WindowType, WindowedAdapter};
pub use step_size_finder::{find_reasonable_step_size, validate_step_size};
