//! Immutable trace data structure for efficient storage in the arena.
//!
//! This module provides an immutable representation of trace data that can be
//! efficiently stored in the generational arena and shared between particles
//! via copy-on-write semantics.
//!
//! # Design Rationale
//!
//! The immutable design enables:
//! 1. Safe sharing between particles without cloning
//! 2. Cache-efficient memory layout
//! 3. Zero-copy access to trace data
//! 4. Efficient builder pattern for construction

use super::compact_trace::{CompactSite, SiteMetadata};
use aleator_core::{Address, AddressId};
use fxhash::FxHashMap;
use std::ops::Range;
use tracing::trace;

/// Immutable trace data optimized for arena storage.
///
/// This structure uses a cache-efficient layout with hot data (values, log probs)
/// stored contiguously and cold data (metadata, addresses) stored separately.
///
/// # Memory Layout
///
/// The structure is designed for optimal cache utilization:
/// - Hot path data (sites) is stored contiguously for SIMD operations
/// - Address lookups use a compact `HashMap` with indices
/// - Metadata is stored separately as it's rarely accessed
#[derive(Debug, Clone)]
pub struct ImmutableTraceData {
    /// Dense storage of site data (hot path).
    /// Aligned for SIMD operations when possible.
    sites: Box<[CompactSite]>,

    /// Site metadata (cold path).
    /// Stored separately to keep hot data compact.
    metadata: Box<[SiteMetadata]>,

    /// Address to index mapping for lookups.
    /// Uses `FxHashMap` for fast, cache-friendly hashing.
    address_index: FxHashMap<Address, u32>,

    /// Addresses in insertion order.
    /// Stored as a boxed slice to avoid indirection.
    addresses: Box<[Address]>,

    /// Total log probability (cached for performance).
    total_log_prob: f64,

    /// Observation log probability (cached separately).
    observation_log_prob: f64,

    /// Range of auto-indexed addresses for fast lookup.
    /// If addresses use `auto_indexed(0..100)`, this would be `Some(0..100)`.
    auto_index_range: Option<Range<u32>>,
}

impl ImmutableTraceData {
    /// Create a new immutable trace from components.
    ///
    /// This is typically called by the builder after accumulating all data.
    pub(crate) fn new(
        sites: Vec<CompactSite>,
        metadata: Vec<SiteMetadata>,
        address_index: FxHashMap<Address, u32>,
        addresses: Vec<Address>,
        total_log_prob: f64,
        observation_log_prob: f64,
    ) -> Self {
        debug_assert_eq!(sites.len(), metadata.len());
        debug_assert_eq!(sites.len(), addresses.len());

        // Detect auto-index range for optimization
        let auto_index_range = Self::detect_auto_index_range(&addresses);

        trace!(
            "Creating immutable trace with {} sites, auto range: {:?}",
            sites.len(),
            auto_index_range
        );

        Self {
            sites: sites.into_boxed_slice(),
            metadata: metadata.into_boxed_slice(),
            address_index,
            addresses: addresses.into_boxed_slice(),
            total_log_prob,
            observation_log_prob,
            auto_index_range,
        }
    }

    /// Get the value at an address if it exists.
    ///
    /// # Performance
    ///
    /// - O(1) for auto-indexed addresses within detected range
    /// - O(1) `HashMap` lookup for other addresses
    #[inline]
    pub fn get(&self, address: &Address) -> Option<f64> {
        // Fast path for auto-indexed addresses
        if let Some(index) = self.get_auto_index(address) {
            return self.sites.get(index).map(|site| site.value);
        }

        // Standard lookup via HashMap
        self.address_index
            .get(address)
            .and_then(|&idx| self.sites.get(idx as usize))
            .map(|site| site.value)
    }

    /// Get site data by address.
    #[inline]
    pub fn get_site(&self, address: &Address) -> Option<CompactSite> {
        if let Some(index) = self.get_auto_index(address) {
            return self.sites.get(index).copied();
        }

        self.address_index
            .get(address)
            .and_then(|&idx| self.sites.get(idx as usize))
            .copied()
    }

    /// Check if a site is an observation.
    #[inline]
    pub fn is_observation(&self, address: &Address) -> Option<bool> {
        if let Some(index) = self.get_auto_index(address) {
            return self.metadata.get(index).map(|m| m.is_observation);
        }

        self.address_index
            .get(address)
            .and_then(|&idx| self.metadata.get(idx as usize))
            .map(|m| m.is_observation)
    }

    /// Get the total log probability.
    #[inline]
    pub const fn total_log_prob(&self) -> f64 {
        self.total_log_prob
    }

    /// Get the observation log probability.
    #[inline]
    pub const fn observation_log_prob(&self) -> f64 {
        self.observation_log_prob
    }

    /// Get the number of sites.
    #[inline]
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Check if the trace has no sites.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Iterate over all sites with their addresses.
    pub fn sites(&self) -> impl Iterator<Item = (Address, CompactSite, bool)> + '_ {
        self.addresses.iter().enumerate().filter_map(move |(i, &addr)| {
            self.sites
                .get(i)
                .zip(self.metadata.get(i))
                .map(|(site, meta)| (addr, *site, meta.is_observation))
        })
    }

    /// Optimize for auto-indexed addresses by detecting sequential patterns.
    fn detect_auto_index_range(addresses: &[Address]) -> Option<Range<u32>> {
        if addresses.is_empty() {
            return None;
        }

        // Check if addresses form a contiguous auto-indexed sequence
        let mut min_index = u32::MAX;
        let mut max_index = 0u32;
        let mut all_auto_indexed = true;

        for (i, addr) in addresses.iter().enumerate() {
            match addr.id() {
                AddressId::AutoIndexed(_, idx) => {
                    let idx_u32 = idx as u32;
                    if i > 0 && idx_u32 != (i as u32) {
                        // Not contiguous from 0
                        all_auto_indexed = false;
                        break;
                    }
                    min_index = min_index.min(idx_u32);
                    max_index = max_index.max(idx_u32);
                }
                _ => {
                    all_auto_indexed = false;
                    break;
                }
            }
        }

        if all_auto_indexed && min_index == 0 {
            Some(0..max_index.saturating_add(1))
        } else {
            None
        }
    }

    /// Fast path for auto-indexed address lookup.
    #[inline]
    fn get_auto_index(&self, address: &Address) -> Option<usize> {
        if let Some(ref range) = self.auto_index_range {
            if let AddressId::AutoIndexed(_, idx) = address.id() {
                let idx_u32 = idx as u32;
                if range.contains(&idx_u32) {
                    return Some(idx_u32 as usize);
                }
            }
        }
        None
    }
}

/// Builder for constructing immutable trace data.
///
/// This builder accumulates trace data during model execution and then
/// produces an immutable trace that can be stored in the arena.
#[derive(Debug)]
pub struct ImmutableTraceBuilder {
    sites: Vec<CompactSite>,
    metadata: Vec<SiteMetadata>,
    address_index: FxHashMap<Address, u32>,
    addresses: Vec<Address>,
    total_log_prob: f64,
    observation_log_prob: f64,
}

impl ImmutableTraceBuilder {
    /// Create a new builder with default capacity.
    pub fn new() -> Self {
        Self::with_capacity(32)
    }

    /// Create a new builder with specified capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            sites: Vec::with_capacity(capacity),
            metadata: Vec::with_capacity(capacity),
            address_index: FxHashMap::with_capacity_and_hasher(capacity, fxhash::FxBuildHasher::default()),
            addresses: Vec::with_capacity(capacity),
            total_log_prob: 0.0,
            observation_log_prob: 0.0,
        }
    }

    /// Add a sample site to the trace.
    pub fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) {
        let index = self.sites.len() as u32;

        self.sites.push(CompactSite { value, log_prob });
        self.metadata.push(SiteMetadata { is_observation: false });
        self.address_index.insert(address, index);
        self.addresses.push(address);
        self.total_log_prob += log_prob;
    }

    /// Add an observation site to the trace.
    pub fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) {
        let index = self.sites.len() as u32;

        self.sites.push(CompactSite { value, log_prob });
        self.metadata.push(SiteMetadata { is_observation: true });
        self.address_index.insert(address, index);
        self.addresses.push(address);
        self.total_log_prob += log_prob;
        self.observation_log_prob += log_prob;
    }

    /// Build the immutable trace data.
    pub fn build(self) -> ImmutableTraceData {
        ImmutableTraceData::new(
            self.sites,
            self.metadata,
            self.address_index,
            self.addresses,
            self.total_log_prob,
            self.observation_log_prob,
        )
    }

    /// Get the current number of sites.
    pub const fn len(&self) -> usize {
        self.sites.len()
    }

    /// Check if the builder is empty.
    pub const fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }
}

impl Default for ImmutableTraceBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_core::{IntoAddress, auto_indexed};

    #[test]
    fn test_immutable_trace_basic() {
        let mut builder = ImmutableTraceBuilder::new();

        // Add some sites
        builder.add_sample("x".into_address(), 1.5, -0.5);
        builder.add_observation("y".into_address(), 2.5, -1.0);

        let trace = builder.build();

        assert_eq!(trace.len(), 2);
        assert_eq!(trace.get(&"x".into_address()), Some(1.5));
        assert_eq!(trace.get(&"y".into_address()), Some(2.5));
        assert!((trace.total_log_prob() - -1.5).abs() <= f64::EPSILON);
        assert!((trace.observation_log_prob() - -1.0).abs() <= f64::EPSILON);

        // Check metadata
        assert_eq!(trace.is_observation(&"x".into_address()), Some(false));
        assert_eq!(trace.is_observation(&"y".into_address()), Some(true));
    }

    #[test]
    fn test_auto_index_optimization() {
        let mut builder = ImmutableTraceBuilder::new();

        // Add auto-indexed sites in sequence
        for i in 0..10 {
            builder.add_sample(auto_indexed(i), i as f64, 0.0);
        }

        let trace = builder.build();

        // Should detect auto-index range
        assert!(trace.auto_index_range.is_some());
        assert_eq!(trace.auto_index_range.as_ref().unwrap().clone(), 0..10);

        // Fast path should work
        for i in 0..10 {
            assert_eq!(trace.get(&auto_indexed(i)), Some(i as f64));
        }
    }

    #[test]
    fn test_iteration() {
        let mut builder = ImmutableTraceBuilder::new();

        builder.add_sample("a".into_address(), 1.0, -1.0);
        builder.add_observation("b".into_address(), 2.0, -2.0);
        builder.add_sample("c".into_address(), 3.0, -3.0);

        let trace = builder.build();

        let sites: Vec<_> = trace.sites().collect();
        assert_eq!(sites.len(), 3);

        // Check order is preserved
        assert_eq!(sites[0].0, "a".into_address());
        assert_eq!(sites[1].0, "b".into_address());
        assert_eq!(sites[2].0, "c".into_address());

        // Check observation flags
        assert!(!sites[0].2); // "a" is not observation
        assert!(sites[1].2); // "b" is observation
        assert!(!sites[2].2); // "c" is not observation
    }
}
