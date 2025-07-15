//! Probabilistic program representation and execution.
//!
//! This module provides the core abstractions for defining and executing
//! probabilistic programs that can sample from distributions and condition
//! on observations.

mod address;
mod execution;

pub use address::Address;
pub use execution::{Executor, ExecutorState, Program, ProgramError};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_address_construction() {
        let addr = Address::new("test");
        assert_eq!(addr.to_string(), "test");
    }
}
