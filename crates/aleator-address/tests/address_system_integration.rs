//! Integration tests for the Address system.
//!
//! These tests verify that the address system works correctly across all
//! address types, interning behavior, and performance characteristics.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)] // Test data is controlled and bounds are known
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)] // Test assertions are explicit about expectations

use aleator_address::address::{clear_intern_pool, intern_stats};
use aleator_address::{Address, AddressId, IntoAddress, auto, auto_indexed};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[test]
fn test_string_address_interning() {
    // Clear any previous state
    clear_intern_pool();

    let addr1 = "test_param".into_address();
    let addr2 = "test_param".into_address();
    let addr3 = String::from("test_param").into_address();

    // All should be the same due to interning
    assert_eq!(addr1, addr2);
    assert_eq!(addr1, addr3);
    assert_eq!(addr2, addr3);

    // Should use the same internal ID
    assert_eq!(addr1.id(), addr2.id());
    assert_eq!(addr1.id(), addr3.id());

    // Display should work
    assert_eq!(format!("{addr1}"), "test_param");
}

#[test]
fn test_auto_address_uniqueness() {
    // Each call to auto() should create a unique address
    let addrs = [
        auto(), // Line 1
        auto(), // Line 2
        auto(), // Line 3
    ];

    // All should be different
    for i in 0..addrs.len() {
        for j in (i + 1)..addrs.len() {
            assert_ne!(addrs[i], addrs[j], "auto() addresses should be unique");
            assert_ne!(addrs[i].id(), addrs[j].id());
        }
    }

    // All should be Auto variant
    for addr in &addrs {
        match addr.id() {
            AddressId::Auto(_) => {} // Expected
            other => panic!("Expected Auto variant, got {other:?}"),
        }
    }
}

#[test]
fn test_auto_indexed_uniqueness() {
    // Same line, different indices
    let addrs: Vec<Address> = (0..5).map(auto_indexed).collect();

    // All should be different
    for i in 0..addrs.len() {
        for j in (i + 1)..addrs.len() {
            assert_ne!(addrs[i], addrs[j]);
        }
    }

    // Verify indices are correct
    for (i, addr) in addrs.iter().enumerate() {
        match addr.id() {
            AddressId::AutoIndexed(_, idx) => assert_eq!(idx, i),
            other => panic!("Expected AutoIndexed variant, got {other:?}"),
        }
    }
}

#[test]
fn test_tuple_address_creation() {
    let addr1 = ("param", 0).into_address();
    let addr2 = ("param", 1).into_address();
    let addr3 = ("other", 0).into_address();

    // Different indices should be different
    assert_ne!(addr1, addr2);

    // Different base strings should be different
    assert_ne!(addr1, addr3);

    // Same base, same index should be same
    let addr4 = ("param", 0).into_address();
    assert_eq!(addr1, addr4);

    // Verify they're indexed variants
    match addr1.id() {
        AddressId::Indexed(_, idx) => assert_eq!(idx, 0),
        other => panic!("Expected Indexed variant, got {other:?}"),
    }
}

#[test]
fn test_address_display() {
    // String addresses
    let str_addr = "my_param".into_address();
    assert_eq!(format!("{str_addr}"), "my_param");

    // Auto addresses
    let auto_addr = auto();
    let display = format!("{auto_addr}");
    assert!(display.starts_with("auto@"), "Auto address should start with 'auto@'");

    // Auto indexed addresses
    let auto_idx_addr = auto_indexed(42);
    let display = format!("{auto_idx_addr}");
    assert!(display.starts_with("auto@"), "Auto indexed should start with 'auto@'");
    assert!(display.contains("[42]"), "Auto indexed should contain index");

    // Tuple addresses
    let tuple_addr = ("base", 5).into_address();
    let display = format!("{tuple_addr}");
    assert!(display.contains("base"), "Tuple address should contain base string");
    assert!(display.contains("[5]"), "Tuple address should contain index");
}

#[test]
fn test_address_hash_and_eq() {
    use std::collections::HashMap;

    let mut map = HashMap::new();

    // Insert addresses of different types
    map.insert("string".into_address(), 1);
    map.insert(("tuple", 0).into_address(), 2);
    map.insert(auto(), 3);
    map.insert(auto_indexed(0), 4);

    // Should be able to retrieve them
    assert_eq!(map.get(&"string".into_address()), Some(&1));
    assert_eq!(map.get(&("tuple", 0).into_address()), Some(&2));

    // Map should have 4 entries
    assert_eq!(map.len(), 4);

    // Same addresses should overwrite
    map.insert("string".into_address(), 10);
    assert_eq!(map.get(&"string".into_address()), Some(&10));
    assert_eq!(map.len(), 4); // Still 4 entries
}

#[test]
fn test_address_interning_performance_characteristics() {
    clear_intern_pool();

    let test_strings = [
        "param1",
        "param2",
        "param3",
        "param4",
        "param5",
        "very_long_parameter_name_that_should_still_intern_efficiently",
        "short",
        "a",
        "",
    ];

    // First pass - should intern new strings
    let first_pass: Vec<Address> = test_strings.iter().map(|s| s.into_address()).collect();

    // Second pass - should reuse interned strings
    let second_pass: Vec<Address> = test_strings.iter().map(|s| s.into_address()).collect();

    // Should be identical
    for (first, second) in first_pass.iter().zip(second_pass.iter()) {
        assert_eq!(first, second);
        assert_eq!(first.id(), second.id());
    }

    // Verify interning stats
    let stats = intern_stats();
    assert!(stats.total_interned >= test_strings.len());
}

#[test]
fn test_address_thread_safety() {
    let num_threads = 4;
    let addresses_per_thread = 100;

    let counter = Arc::new(AtomicUsize::new(0));

    let handles: Vec<_> = (0..num_threads)
        .map(|thread_id| {
            let counter = Arc::<std::sync::atomic::AtomicUsize>::clone(&counter);

            thread::spawn(move || {
                let mut thread_addresses = HashSet::new();

                // Create addresses unique to this thread
                for i in 0..addresses_per_thread {
                    let addr1 = format!("thread_{thread_id}_param_{i}").into_address();
                    let addr2 = (format!("thread_{thread_id}_base").as_str(), i).into_address();
                    // Note: auto() generates same address every iteration (same call site)
                    // auto_indexed(i) generates unique addresses per iteration
                    let addr3 = auto();
                    let addr4 = auto_indexed(i);

                    thread_addresses.insert(addr1);
                    thread_addresses.insert(addr2);
                    thread_addresses.insert(addr3);
                    thread_addresses.insert(addr4);
                }

                // addr1 and addr2 will be unique per iteration (100 each)
                // addr3 will be the same for all iterations (1 unique)
                // addr4 will be unique per iteration (100 unique)
                // Total: 100 + 100 + 1 + 100 = 301
                assert_eq!(thread_addresses.len(), addresses_per_thread * 3 + 1);

                counter.fetch_add(1, Ordering::SeqCst);
            })
        })
        .collect();

    for handle in handles {
        handle.join().unwrap();
    }

    assert_eq!(counter.load(Ordering::SeqCst), num_threads);
}

#[test]
fn test_address_deterministic_behavior() {
    // Auto addresses should be deterministic based on call site
    fn get_auto_address() -> Address {
        auto() // This call site should always produce the same address
    }

    let addr1 = get_auto_address();
    let addr2 = get_auto_address();

    // Same call site should produce same address
    assert_eq!(addr1, addr2);
    assert_eq!(addr1.id(), addr2.id());

    // Auto indexed should be deterministic too
    fn get_auto_indexed(i: usize) -> Address {
        auto_indexed(i) // Same call site, parameterized
    }

    let idx_addr1 = get_auto_indexed(5);
    let idx_addr2 = get_auto_indexed(5);
    let idx_addr3 = get_auto_indexed(10);

    assert_eq!(idx_addr1, idx_addr2); // Same index
    assert_ne!(idx_addr1, idx_addr3); // Different index
}

#[test]
fn test_address_type_mixing() {
    use std::collections::HashMap;

    let mut context_map = HashMap::new();

    // Mix all address types in a single context
    context_map.insert("string_param".into_address(), "string value");
    context_map.insert(String::from("dynamic_param").into_address(), "dynamic value");
    context_map.insert(("indexed", 0).into_address(), "indexed value");
    context_map.insert(("indexed", 1).into_address(), "indexed value 2");
    context_map.insert(auto(), "auto value");
    context_map.insert(auto_indexed(0), "auto indexed value");
    context_map.insert(auto_indexed(1), "auto indexed value 2");

    // Should be able to retrieve all of them
    assert_eq!(context_map.len(), 7);

    // Verify retrieval works
    assert_eq!(context_map.get(&"string_param".into_address()), Some(&"string value"));
    assert_eq!(context_map.get(&("indexed", 0).into_address()), Some(&"indexed value"));
    assert_eq!(
        context_map.get(&("indexed", 1).into_address()),
        Some(&"indexed value 2")
    );

    // String and String should map to same key
    assert_eq!(
        context_map.get(&"string_param".into_address()),
        context_map.get(&String::from("string_param").into_address())
    );
}

#[test]
fn test_address_memory_efficiency() {
    clear_intern_pool();

    let base_stats = intern_stats();

    // Create many addresses with the same base string
    let base = "repeated_base";
    let mut addresses = Vec::new();

    // Create 1000 indexed addresses with the same base
    for i in 0..1000 {
        addresses.push((base, i).into_address());
    }

    let final_stats = intern_stats();

    // Should only intern the base string once
    let new_strings = final_stats.total_interned - base_stats.total_interned;

    // Should be 1 (just the base string) or maybe a few more due to other tests
    // but definitely much less than 1000
    assert!(
        new_strings < 10,
        "Should not intern every indexed address as separate string"
    );

    // All addresses should be unique despite sharing the base
    let unique_addresses: HashSet<_> = addresses.into_iter().collect();
    assert_eq!(unique_addresses.len(), 1000);
}

#[test]
fn test_address_edge_cases() {
    // Empty string
    let empty_addr = "".into_address();
    assert_eq!(format!("{empty_addr}"), "");

    // Unicode strings
    let unicode_addr = "🦀_rust_param".into_address();
    assert_eq!(format!("{unicode_addr}"), "🦀_rust_param");

    // Very long strings
    let long_string = "a".repeat(1000);
    let long_addr = long_string.as_str().into_address();
    assert_eq!(format!("{long_addr}"), long_string);

    // Zero index
    let zero_indexed = ("param", 0).into_address();
    let zero_auto_indexed = auto_indexed(0);
    assert_ne!(zero_indexed, zero_auto_indexed); // Different types

    // Large indices
    let large_indexed = ("param", usize::MAX).into_address();
    let display = format!("{large_indexed}");
    assert!(display.contains(&format!("[{}]", usize::MAX)));
}

#[test]
fn test_address_const_construction() {
    // Test const address construction
    const CONST_ADDR: Address = Address::const_new(42);

    let runtime_addr = CONST_ADDR;

    // Should be usable
    match runtime_addr.id() {
        AddressId::Simple(id) => assert_eq!(id, 42),
        other => panic!("Expected Simple variant, got {other:?}"),
    }

    // Should be equal to itself
    assert_eq!(runtime_addr, CONST_ADDR);

    // Should be hashable
    use std::collections::HashMap;
    let mut map = HashMap::new();
    map.insert(runtime_addr, "const value");
    assert_eq!(map.get(&CONST_ADDR), Some(&"const value"));
}

#[test]
fn test_address_into_trait_coverage() {
    // Test all IntoAddress implementations
    let _addr1: Address = "str".into_address();
    let _addr2: Address = String::from("string").into_address();
    let _addr3: Address = (&String::from("ref_string")).into_address();
    let _addr4: Address = ("tuple_str", 0).into_address();
    let _addr5: Address = (String::from("tuple_string"), 1).into_address();
    let _addr6: Address = (&String::from("ref_tuple_string"), 2).into_address();
    let _addr7: Address = ("i32_index", 42i32).into_address();
    let existing_addr = auto();
    let _addr8: Address = existing_addr.into_address(); // Should be no-op

    // All should work without compilation errors
    // The fact that this compiles verifies the trait implementations
}

#[test]
fn test_address_debug_representation() {
    let str_addr = "debug_test".into_address();
    let auto_addr = auto();
    let indexed_addr = ("base", 5).into_address();
    let auto_indexed_addr = auto_indexed(10);

    // Debug should be informative
    let debug_str = format!("{str_addr:?}");
    assert!(debug_str.contains("Address"));

    let debug_auto = format!("{auto_addr:?}");
    assert!(debug_auto.contains("Address"));

    let debug_indexed = format!("{indexed_addr:?}");
    assert!(debug_indexed.contains("Address"));

    let debug_auto_indexed = format!("{auto_indexed_addr:?}");
    assert!(debug_auto_indexed.contains("Address"));
}
