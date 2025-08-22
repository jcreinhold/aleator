//! Parameter validation for safe JIT execution.
//!
//! This module provides validation mechanisms to catch problematic parameter
//! values before they can cause memory corruption in JIT-compiled functions.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Each validator has one job - check parameter safety
//! - **Not Complected**: Validation separate from execution logic
//! - **Deep Module**: Complex validation logic hidden behind simple API

pub mod parameter_validator;

pub use parameter_validator::{NaNPolicy, ParameterValidator, RangeConstraints, SafetyLevel, ValidationError};
