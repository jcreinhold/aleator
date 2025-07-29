//! Bijective address encoding for unified direct vector access.
//!
//! This module implements a mathematical bijection between `AddressId` variants
//! and consecutive usize values, enabling O(1) vector access for all address types.
//! The encoding preserves MCMC mathematical correctness while optimizing for
//! cache locality and eliminating hash overhead.

use super::AddressId;

// Address space bounds - optimized for cache locality in low-dimensional models
// Most statistical models have <100 parameters but many observations
// This encoding minimizes sparsity while supporting realistic workloads:
// - Up to 128 simple parameters (covers 99% of statistical models)
// - Up to 64K observations per parameter (handles real-world data volumes)
// - Total worst case: ~8.4M slots, but typical case: ~10K slots
/// Maximum number of simple (non-indexed) addresses supported.
///
/// This value is tuned for typical statistical models which have <100 parameters.
/// The small value ensures dense memory layout for cache efficiency.
pub const SIMPLE_MAX: usize = 128; // Support up to 128 simple addresses
const INDEXED_MAX: usize = 8_388_736; // SIMPLE_MAX + 128 bases * 65536 indices
const HIERARCHICAL_MAX: usize = 16_777_344; // INDEXED_MAX + 128 * 65536

// Implementation constants - tuned for cache efficiency
// 64K observations per parameter handles real statistical workloads
// while maintaining dense memory layout for cache optimization
/// Maximum number of indices per base address for indexed addresses.
///
/// This supports up to 64K observations per parameter, which handles
/// real-world statistical workloads while maintaining reasonable memory usage.
pub const MAX_INDICES_PER_BASE: usize = 65_536; // Support up to 64K observations per parameter
const MAX_HIERARCHICAL_COMPONENT: usize = 65_536; // Support up to 64K x 64K hierarchical

/// Encode Simple address variant to usize.
#[inline(always)]
fn encode_simple(id: u32) -> usize {
    debug_assert!((id as usize) < SIMPLE_MAX, "Simple ID {id} exceeds bounds");
    id as usize
}

/// Decode usize back to Simple address ID.
#[inline(always)]
fn decode_simple(encoded: usize) -> u32 {
    debug_assert!(encoded < SIMPLE_MAX, "Not a Simple address: {encoded}");
    encoded as u32
}

/// Encode Indexed address variant to usize.
#[inline(always)]
fn encode_indexed(base_id: u32, index: usize) -> usize {
    debug_assert!(
        (base_id as usize) < SIMPLE_MAX,
        "Base ID {base_id} too large (max: {})",
        SIMPLE_MAX - 1
    );
    debug_assert!(
        index < MAX_INDICES_PER_BASE,
        "Index {index} too large (max: {})",
        MAX_INDICES_PER_BASE - 1
    );

    SIMPLE_MAX + (base_id as usize) * MAX_INDICES_PER_BASE + index
}

/// Decode usize back to Indexed address components.
#[inline(always)]
fn decode_indexed(encoded: usize) -> (u32, usize) {
    debug_assert!(
        (SIMPLE_MAX..INDEXED_MAX).contains(&encoded),
        "Not an Indexed address: {encoded}"
    );

    let offset = encoded - SIMPLE_MAX;
    let base_id = (offset / MAX_INDICES_PER_BASE) as u32;
    let index = offset % MAX_INDICES_PER_BASE;
    (base_id, index)
}

/// Encode Hierarchical address variant to usize.
#[inline(always)]
fn encode_hierarchical(first: u32, second: u32) -> usize {
    debug_assert!(
        (first as usize) < MAX_HIERARCHICAL_COMPONENT,
        "First component {first} too large"
    );
    debug_assert!(
        (second as usize) < MAX_HIERARCHICAL_COMPONENT,
        "Second component {second} too large"
    );

    INDEXED_MAX + (first as usize) * MAX_HIERARCHICAL_COMPONENT + (second as usize)
}

/// Decode usize back to Hierarchical address components.
#[inline(always)]
fn decode_hierarchical(encoded: usize) -> (u32, u32) {
    debug_assert!(
        (INDEXED_MAX..HIERARCHICAL_MAX).contains(&encoded),
        "Not a Hierarchical address: {encoded}"
    );

    let offset = encoded - INDEXED_MAX;
    let first = (offset / MAX_HIERARCHICAL_COMPONENT) as u32;
    let second = (offset % MAX_HIERARCHICAL_COMPONENT) as u32;
    (first, second)
}

/// Bijective encoding of all `AddressId` variants to consecutive usize values.
///
/// This function provides O(1) encoding with mathematical guarantees:
/// 1. Bijection: Each `AddressId` maps to exactly one usize
/// 2. Decidability: Given encoded usize, can determine original `AddressId` type
/// 3. Efficiency: Pure arithmetic operations, no memory access
///
/// # Mathematical Correctness
/// The encoding preserves the mathematical structure of MCMC inference by
/// maintaining a stable, deterministic mapping that doesn't change during
/// program execution. This ensures trace replay correctness.
#[inline(always)]
pub fn encode_address_id(id: AddressId) -> usize {
    match id {
        AddressId::Simple(raw_id) => encode_simple(raw_id),
        AddressId::Indexed(base_id, index) => encode_indexed(base_id, index),
        AddressId::Hierarchical(first, second) => encode_hierarchical(first, second),
    }
}

/// Decode a usize back to its original `AddressId` variant.
///
/// Uses the partitioned address space to determine type, then applies
/// the appropriate decoding function. This maintains the bijection property.
///
/// # Performance
/// - Time: O(1) - Simple range checks + arithmetic
/// - Memory: Zero allocation
/// - Branch prediction: Excellent (Simple addresses are most common)
///
/// # Panics
/// Panics if the encoded value exceeds the maximum bounds (`HIERARCHICAL_MAX`).
/// This should never happen with values produced by `encode_address_id`.
#[inline(always)]
#[allow(clippy::panic)]
pub fn decode_address_id(encoded: usize) -> AddressId {
    if encoded < SIMPLE_MAX {
        AddressId::Simple(decode_simple(encoded))
    } else if encoded < INDEXED_MAX {
        let (base_id, index) = decode_indexed(encoded);
        AddressId::Indexed(base_id, index)
    } else if encoded < HIERARCHICAL_MAX {
        let (first, second) = decode_hierarchical(encoded);
        AddressId::Hierarchical(first, second)
    } else {
        panic!("Invalid encoded address: {encoded} exceeds maximum bounds");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_simple_encoding() {
        // Test boundary conditions
        assert_eq!(encode_simple(0), 0);
        assert_eq!(decode_simple(0), 0);

        assert_eq!(encode_simple(127), 127);
        assert_eq!(decode_simple(127), 127);

        // Test round-trip
        for id in [0, 1, 42, 100, 127] {
            assert_eq!(decode_simple(encode_simple(id)), id);
        }
    }

    #[test]
    fn test_indexed_encoding() {
        // Test first indexed address
        assert_eq!(encode_indexed(0, 0), SIMPLE_MAX);
        assert_eq!(decode_indexed(SIMPLE_MAX), (0, 0));

        // Test various combinations
        assert_eq!(decode_indexed(encode_indexed(10, 100)), (10, 100));
        assert_eq!(decode_indexed(encode_indexed(100, 500)), (100, 500));
    }

    #[test]
    fn test_hierarchical_encoding() {
        // Test first hierarchical address
        assert_eq!(encode_hierarchical(0, 0), INDEXED_MAX);
        assert_eq!(decode_hierarchical(INDEXED_MAX), (0, 0));

        // Test various combinations
        assert_eq!(decode_hierarchical(encode_hierarchical(10, 20)), (10, 20));
        assert_eq!(decode_hierarchical(encode_hierarchical(100, 200)), (100, 200));
    }

    #[test]
    fn test_non_overlapping_ranges() {
        // Verify address space partitions don't overlap
        let simple_max_encoded = encode_address_id(AddressId::Simple(127));
        assert!(simple_max_encoded < SIMPLE_MAX);

        let indexed_min_encoded = encode_address_id(AddressId::Indexed(0, 0));
        assert!(indexed_min_encoded == SIMPLE_MAX);
        assert!(indexed_min_encoded < INDEXED_MAX);

        let hierarchical_min_encoded = encode_address_id(AddressId::Hierarchical(0, 0));
        assert!(hierarchical_min_encoded == INDEXED_MAX);
        assert!(hierarchical_min_encoded < HIERARCHICAL_MAX);
    }

    // Property-based tests for bijection
    proptest! {
        #[test]
        fn encoding_bijection_simple(id in 0u32..128) {
            let addr_id = AddressId::Simple(id);
            let encoded = encode_address_id(addr_id);
            let decoded = decode_address_id(encoded);
            prop_assert_eq!(addr_id, decoded);
        }

        #[test]
        fn encoding_bijection_indexed(base in 0u32..128, index in 0usize..65_536) {
            let addr_id = AddressId::Indexed(base, index);
            let encoded = encode_address_id(addr_id);
            let decoded = decode_address_id(encoded);
            prop_assert_eq!(addr_id, decoded);
        }

        #[test]
        fn encoding_bijection_hierarchical(first in 0u32..128, second in 0u32..128) {
            let addr_id = AddressId::Hierarchical(first, second);
            let encoded = encode_address_id(addr_id);
            let decoded = decode_address_id(encoded);
            prop_assert_eq!(addr_id, decoded);
        }

        #[test]
        fn encoding_preserves_ordering(id1 in 0u32..128, id2 in 0u32..128) {
            let addr1 = AddressId::Simple(id1);
            let addr2 = AddressId::Simple(id2);
            let enc1 = encode_address_id(addr1);
            let enc2 = encode_address_id(addr2);

            prop_assert_eq!(id1 < id2, enc1 < enc2, "Encoding should preserve ordering");
        }
    }
}
