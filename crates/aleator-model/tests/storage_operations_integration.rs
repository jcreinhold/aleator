//! Integration tests for Randomness and Interventions storage
//!
//! Tests verify that the storage implementations correctly implement the
//! mathematical framework with proper error handling and type safety.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::float_cmp)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_address::{Address, SiteType};
use aleator_model::{Interventions, Randomness};

/// Test Randomness mapping persistence and error handling
#[test]
fn test_randomness_mapping_operations() {
    let mut randomness = Randomness::<f64>::new();

    // Initially empty
    assert!(!randomness.contains("param"));
    assert_eq!(randomness.get("param"), None);

    // Set a value
    let address = Address::encode(SiteType::Sample, 42, 0);
    let test_value = std::f64::consts::PI;
    randomness.set("param", address, test_value).unwrap();

    // Should be retrievable by name
    assert!(randomness.contains("param"));
    assert_eq!(randomness.get("param"), Some(test_value));

    // Should be retrievable by address
    assert_eq!(randomness.get_by_address(address), Some(test_value));

    // Setting same name again should fail (persistence property)
    let result = randomness.set("param", address, 2.71);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("persistence violation"));
}

/// Test Interventions mapping operations
#[test]
fn test_interventions_mapping_operations() {
    let mut interventions = Interventions::<f64>::new();

    // Initially empty
    assert!(!interventions.contains("var"));
    assert_eq!(interventions.get("var"), None);

    // Set intervention
    interventions.set("var", 42.0);

    // Should be retrievable
    assert!(interventions.contains("var"));
    assert_eq!(interventions.get("var"), Some(42.0));

    // Can be overwritten (unlike randomness)
    interventions.set("var", 84.0);
    assert_eq!(interventions.get("var"), Some(84.0));

    // Can be removed
    interventions.remove("var");
    assert!(!interventions.contains("var"));
    assert_eq!(interventions.get("var"), None);
}

/// Test randomness forking for counterfactuals
#[test]
fn test_randomness_forking() {
    let mut original = Randomness::<f64>::new();

    // Set some values in original
    let addr1 = Address::encode(SiteType::Sample, 1, 0);
    let addr2 = Address::encode(SiteType::Sample, 2, 0);
    original.set("var1", addr1, 1.0).unwrap();
    original.set("var2", addr2, 2.0).unwrap();

    // Fork the randomness
    let forked = original.fork();

    // Forked should have same values
    assert_eq!(forked.get("var1"), Some(1.0));
    assert_eq!(forked.get("var2"), Some(2.0));
    assert_eq!(forked.get_by_address(addr1), Some(1.0));
    assert_eq!(forked.get_by_address(addr2), Some(2.0));

    // Original should be unaffected if we modify forked by address
    let mut forked_mut = forked;
    forked_mut.set_by_address(Address::encode(SiteType::Sample, 3, 0), 3.0);

    // Original shouldn't have the new value
    assert_eq!(original.get_by_address(Address::encode(SiteType::Sample, 3, 0)), None);
}

/// Test interventions clearing
#[test]
fn test_interventions_clearing() {
    let mut interventions = Interventions::<f64>::new();

    // Set multiple interventions
    interventions.set("var1", 1.0);
    interventions.set("var2", 2.0);
    interventions.set("var3", 3.0);

    assert!(interventions.contains("var1"));
    assert!(interventions.contains("var2"));
    assert!(interventions.contains("var3"));

    // Clear all
    interventions.clear();

    assert!(!interventions.contains("var1"));
    assert!(!interventions.contains("var2"));
    assert!(!interventions.contains("var3"));
}

/// Test different float types work correctly
#[test]
fn test_different_float_types() {
    // Test f32
    let mut randomness_f32 = Randomness::<f32>::new();
    let addr = Address::encode(SiteType::Sample, 1, 0);
    let test_value_f32 = std::f32::consts::PI;
    randomness_f32.set("test", addr, test_value_f32).unwrap();
    assert_eq!(randomness_f32.get("test"), Some(test_value_f32));

    // Test f64
    let mut randomness_f64 = Randomness::<f64>::new();
    let test_value_f64 = std::f64::consts::PI;
    randomness_f64.set("test", addr, test_value_f64).unwrap();
    assert_eq!(randomness_f64.get("test"), Some(test_value_f64));

    // Interventions with f32
    let mut interventions_f32 = Interventions::<f32>::new();
    interventions_f32.set("test", 2.71_f32);
    assert_eq!(interventions_f32.get("test"), Some(2.71_f32));
}

/// Test edge cases and error conditions
#[test]
fn test_edge_cases() {
    let mut randomness = Randomness::<f64>::new();

    // Test with special float values
    let addr_nan = Address::encode(SiteType::Sample, 1, 0);
    let addr_inf = Address::encode(SiteType::Sample, 2, 0);
    let addr_zero = Address::encode(SiteType::Sample, 3, 0);

    // NaN should be handled
    randomness.set("nan_val", addr_nan, f64::NAN).unwrap();
    assert!(randomness.get("nan_val").unwrap().is_nan());

    // Infinity should be handled
    randomness.set("inf_val", addr_inf, f64::INFINITY).unwrap();
    assert_eq!(randomness.get("inf_val"), Some(f64::INFINITY));

    // Zero (both positive and negative)
    randomness.set("zero_val", addr_zero, -0.0).unwrap();
    assert_eq!(randomness.get("zero_val"), Some(-0.0));
}
