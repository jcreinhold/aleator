//! Functional tests for the aleator-address public API.
//!
//! These tests verify the behavior and contracts of the minimal API:
//! - `here()` function with execution counting
//! - `From<&str>` for named addresses
//! - `From<(&str, usize)>` for indexed addresses

#![allow(clippy::unwrap_used)] // Allow unwrap for testing purposes

use aleator_address::{Address, here};
use fxhash::{FxHashMap, FxHashSet};

#[test]
fn test_here_creates_unique_addresses_per_call_site() {
    // Each call from a different line should produce a unique address
    let a1 = here();
    let a2 = here();
    let a3 = here();

    // Convert to strings to check uniqueness
    let s1 = format!("{a1}");
    let s2 = format!("{a2}");
    let s3 = format!("{a3}");

    // All should be different (different call sites)
    assert_ne!(s1, s2);
    assert_ne!(s2, s3);
    assert_ne!(s1, s3);

    // All should start with "here@" prefix
    assert!(s1.starts_with("here@"), "Address should start with 'here@': {s1}");
    assert!(s2.starts_with("here@"), "Address should start with 'here@': {s2}");
    assert!(s3.starts_with("here@"), "Address should start with 'here@': {s3}");
}

#[test]
fn test_here_execution_counting_in_loops() {
    let mut addresses = Vec::new();

    // Same call site, multiple executions
    for _ in 0..5 {
        addresses.push(here());
    }

    // Convert to strings
    let strings: Vec<String> = addresses.iter().map(|a| format!("{a}")).collect();

    // All should have the same hash but different counts
    // Extract the hash part (between @ and [)
    let mut hashes = FxHashSet::default();
    let mut counts = Vec::new();

    for s in &strings {
        if let Some(start) = s.find('@')
            && let Some(end) = s.find('[')
        {
            let hash = &s[start + 1..end];
            hashes.insert(hash);

            // Extract count
            if let Some(count_start) = s.find('[')
                && let Some(count_end) = s.find(']')
            {
                let count_str = &s[count_start + 1..count_end];
                if let Ok(count) = count_str.parse::<usize>() {
                    counts.push(count);
                }
            }
        }
    }

    // Should have only one unique hash (same call site)
    assert_eq!(hashes.len(), 1, "All iterations should have same hash");

    // Counts should be sequential: 1, 2, 3, 4, 5
    assert_eq!(counts, vec![1, 2, 3, 4, 5], "Counts should increment sequentially");
}

#[test]
fn test_string_conversion() {
    // Basic string conversion
    let addr1: Address = "parameter".into();
    let addr2: Address = "parameter".into();
    let addr3: Address = "different".into();

    // Same string should produce identical addresses
    assert_eq!(addr1, addr2);

    // Different strings should produce different addresses
    assert_ne!(addr1, addr3);

    // Display should show the original string
    assert_eq!(format!("{addr1}"), "parameter");
    assert_eq!(format!("{addr3}"), "different");
}

#[test]
fn test_indexed_addresses() {
    // Create indexed addresses
    let addr1: Address = ("base", 0).into();
    let addr2: Address = ("base", 1).into();
    let addr3: Address = ("other", 0).into();

    // All should be unique
    assert_ne!(addr1, addr2); // Same base, different index
    assert_ne!(addr1, addr3); // Different base, same index
    assert_ne!(addr2, addr3); // Different base and index

    // Display should show base[index] format
    assert_eq!(format!("{addr1}"), "base[0]");
    assert_eq!(format!("{addr2}"), "base[1]");
    assert_eq!(format!("{addr3}"), "other[0]");
}

#[test]
fn test_i32_index_conversion() {
    // i32 indices should work
    let addr1: Address = ("param", 42i32).into();
    let addr2: Address = ("param", -1i32).into(); // Negative wraps to large usize

    let s1 = format!("{addr1}");
    let s2 = format!("{addr2}");

    assert!(s1.contains("42"), "Should contain index 42: {s1}");
    // -1i32 as usize is a very large number
    assert!(s2.contains("param["), "Should be indexed format: {s2}");
}

#[test]
fn test_nested_loops_with_here() {
    let mut outer_addresses = Vec::new();
    let mut inner_addresses = Vec::new();

    for _ in 0..2 {
        outer_addresses.push(here()); // Outer loop call site
        for _ in 0..3 {
            inner_addresses.push(here()); // Inner loop call site
        }
    }

    // Outer should have 2 addresses from same site
    assert_eq!(outer_addresses.len(), 2);

    // Inner should have 6 addresses from same site (2 * 3)
    assert_eq!(inner_addresses.len(), 6);

    // Check inner addresses have sequential counts 1-6
    let inner_strings: Vec<String> = inner_addresses.iter().map(|a| format!("{a}")).collect();

    // Extract counts
    let mut counts = Vec::new();
    for s in &inner_strings {
        if let Some(start) = s.rfind('[')
            && let Some(end) = s.rfind(']')
            && let Ok(count) = s[start + 1..end].parse::<usize>()
        {
            counts.push(count);
        }
    }

    assert_eq!(counts, vec![1, 2, 3, 4, 5, 6], "Inner loop should count 1-6");
}

#[test]
fn test_address_equality_and_hashing() {
    use std::collections::HashSet;

    let mut set = HashSet::new();

    // Add various address types
    set.insert("param1".into());
    set.insert("param2".into());
    set.insert(("indexed", 0).into());
    set.insert(("indexed", 1).into());
    set.insert(here());
    set.insert(here());

    // Should have 6 unique addresses
    assert_eq!(set.len(), 6);

    // Same string should not create duplicate
    set.insert("param1".into());
    assert_eq!(set.len(), 6); // Still 6

    // Same indexed should not create duplicate
    set.insert(("indexed", 0).into());
    assert_eq!(set.len(), 6); // Still 6
}

#[test]
fn test_address_as_hashmap_key() {
    let mut map: FxHashMap<Address, f64> = FxHashMap::default();

    // Use addresses as keys
    map.insert("mu".into(), 0.0);
    map.insert("sigma".into(), 1.0);
    map.insert(("param", 0).into(), 2.0);
    map.insert(here(), 3.0);

    // Retrieve by reconstructing addresses
    assert_eq!(map.get(&"mu".into()), Some(&0.0));
    assert_eq!(map.get(&"sigma".into()), Some(&1.0));
    assert_eq!(map.get(&("param", 0).into()), Some(&2.0));
}

#[test]
fn test_parallel_execution_independence() {
    use std::thread;

    // Each thread should have independent execution counters
    #[allow(clippy::needless_collect)] // Need to spawn threads independently
    let handles: Vec<_> = (0..3)
        .map(|_| {
            thread::spawn(|| {
                let mut addresses = Vec::new();
                for _ in 0..3 {
                    addresses.push(here());
                }
                addresses
            })
        })
        .collect();

    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

    // Each thread should have its own sequence 1, 2, 3
    for thread_addresses in results {
        let strings: Vec<String> = thread_addresses.iter().map(|a| format!("{a}")).collect();

        // Extract counts
        let mut counts = Vec::new();
        for s in &strings {
            if let Some(start) = s.rfind('[')
                && let Some(end) = s.rfind(']')
                && let Ok(count) = s[start + 1..end].parse::<usize>()
            {
                counts.push(count);
            }
        }

        // Each thread should count from 1
        assert_eq!(counts, vec![1, 2, 3], "Each thread should have independent counting");
    }
}

#[test]
fn test_mixed_address_types() {
    // Simulate realistic usage with all three API types
    let mut addresses = Vec::new();

    // Named parameters
    addresses.push("alpha".into());
    addresses.push("beta".into());

    // Indexed parameters
    for i in 0..3 {
        addresses.push(("group", i).into());
    }

    // Auto-generated with here()
    for _ in 0..3 {
        addresses.push(here());
    }

    assert_eq!(addresses.len(), 8);

    // All should be unique
    let unique: FxHashSet<Address> = addresses.into_iter().collect();
    assert_eq!(unique.len(), 8, "All addresses should be unique");
}

#[test]
fn test_address_debug_representation() {
    let string_addr: Address = "test_param".into();
    let indexed_addr: Address = ("base", 42).into();
    let here_addr = here();

    // Debug format should be informative
    let debug_string = format!("{string_addr:?}");
    let debug_indexed = format!("{indexed_addr:?}");
    let debug_here = format!("{here_addr:?}");

    // All should contain "Address" in debug output
    assert!(debug_string.contains("Address"));
    assert!(debug_indexed.contains("Address"));
    assert!(debug_here.contains("Address"));
}
