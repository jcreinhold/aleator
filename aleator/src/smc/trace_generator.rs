//! Lazy trace generation for dynamic SMC models.
//!
//! This module provides infrastructure for traces that can dynamically
//! generate values for addresses not present at particle creation time.

use aleator_core::Address;
use fxhash::FxHashMap;
use std::fmt::Debug;

/// Generator for lazy trace values.
///
/// Implementations provide values for addresses that weren't present
/// when the particle was created, enabling dynamic models in SMC.
pub trait TraceGenerator: Send + Sync + Debug {
    /// Generate a value for the given address if possible.
    ///
    /// Returns None if this generator cannot provide a value for the address.
    fn generate(&self, address: &Address) -> Option<(f64, f64)>; // (value, log_prob)

    /// Hint about addresses this generator can provide.
    ///
    /// Used for optimization and debugging. May return empty vec
    /// if the set is unbounded or unknown.
    fn hint_addresses(&self) -> Vec<Address> {
        Vec::new()
    }

    /// Clone the generator into a box.
    fn clone_box(&self) -> Box<dyn TraceGenerator>;
}

/// Time-indexed trace generator for sequential models.
///
/// Generates addresses of the form `prefix_tN` for any time step N.
#[derive(Debug, Clone)]
pub struct TimeIndexedGenerator {
    prefix: String,
    /// Map from time index to (value, `log_prob`)
    values: FxHashMap<usize, (f64, f64)>,
}

impl TimeIndexedGenerator {
    /// Create a new time-indexed generator with the given prefix.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            values: FxHashMap::default(),
        }
    }

    /// Add a time point with its value and log probability.
    pub fn add_time_point(&mut self, t: usize, value: f64, log_prob: f64) {
        self.values.insert(t, (value, log_prob));
    }
}

impl TraceGenerator for TimeIndexedGenerator {
    fn generate(&self, address: &Address) -> Option<(f64, f64)> {
        // Parse address to extract time index
        let addr_str = address.as_str();

        // Handle indexed format: "prefix[time]"
        if addr_str.starts_with(&self.prefix) && addr_str.ends_with(']') {
            if let Some(bracket_pos) = addr_str.rfind('[') {
                let prefix_part = &addr_str[..bracket_pos];
                if prefix_part == self.prefix {
                    // Safe arithmetic: ensure we have valid bounds for slicing
                    let start = bracket_pos.saturating_add(1);
                    let end = addr_str.len().saturating_sub(1);
                    if start < end {
                        let time_part = &addr_str[start..end];
                        if let Ok(t) = time_part.parse::<usize>() {
                            return self.values.get(&t).copied();
                        }
                    }
                }
            }
        }

        // Handle old format for backward compatibility: "prefix_tN"
        if let Some(suffix) = addr_str.strip_prefix(&self.prefix) {
            if let Some(t_str) = suffix.strip_prefix("_t") {
                if let Ok(t) = t_str.parse::<usize>() {
                    return self.values.get(&t).copied();
                }
            }
        }

        None
    }

    fn clone_box(&self) -> Box<dyn TraceGenerator> {
        Box::new(self.clone())
    }
}

/// Default generator that provides no values.
#[derive(Debug, Clone, Default)]
pub struct EmptyGenerator;

impl TraceGenerator for EmptyGenerator {
    fn generate(&self, _address: &Address) -> Option<(f64, f64)> {
        None
    }

    fn clone_box(&self) -> Box<dyn TraceGenerator> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_core::IntoAddress;

    #[test]
    fn test_time_indexed_generator() {
        let mut generator = TimeIndexedGenerator::new("x");
        generator.add_time_point(0, 1.5, -0.5);
        generator.add_time_point(1, 2.5, -0.8);

        // Test new indexed format with brackets
        let addr0 = crate::smc::time_indexed("x", 0);
        let addr1 = crate::smc::time_indexed("x", 1);
        let addr2 = crate::smc::time_indexed("x", 2);

        assert_eq!(generator.generate(&addr0), Some((1.5, -0.5)));
        assert_eq!(generator.generate(&addr1), Some((2.5, -0.8)));
        assert_eq!(generator.generate(&addr2), None);

        // Test backward compatibility with old format
        let old_addr0 = "x_t0".into_address();
        let old_addr1 = "x_t1".into_address();

        assert_eq!(generator.generate(&old_addr0), Some((1.5, -0.5)));
        assert_eq!(generator.generate(&old_addr1), Some((2.5, -0.8)));
    }

    #[test]
    fn test_empty_generator() {
        let generator = EmptyGenerator;
        let addr = "any_address".into_address();
        assert_eq!(generator.generate(&addr), None);
    }

    #[test]
    fn test_generator_cloning() {
        let mut generator = TimeIndexedGenerator::new("test");
        generator.add_time_point(0, 1.0, -1.0);

        let cloned = generator.clone_box();
        let addr = "test_t0".into_address();

        // Both should return same value
        assert_eq!(generator.generate(&addr), Some((1.0, -1.0)));
        assert_eq!(cloned.generate(&addr), Some((1.0, -1.0)));
    }
}
