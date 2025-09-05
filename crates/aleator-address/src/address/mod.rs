//! Context-owned structured address system for probabilistic programming.
//!
//! This module provides deterministic, meaningful addresses without global state,
//! enabling parallel execution and partial replay while maintaining performance.

#![allow(clippy::inline_always)]

use core::fmt;
use fxhash::{FxBuildHasher, FxHashMap};

/// Type of probabilistic programming site.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SiteType {
    /// Sample from a distribution
    Sample = 0,
    /// Observe a value from a distribution
    Observe = 1,
    /// Add a factor (log probability)
    Factor = 2,
}

impl SiteType {
    fn from_u8(v: u8) -> Self {
        #[allow(clippy::panic)] // Allow panic for invalid SiteType with compact representation
        match v {
            0 => Self::Sample,
            1 => Self::Observe,
            2 => Self::Factor,
            _ => panic!("Invalid SiteType: {v}"),
        }
    }
}

/// Context-local address counter for deterministic addressing.
///
/// Each context owns an instance, ensuring isolation between models
/// and enabling parallel execution without interference.
pub struct AddressCounter {
    /// Maps (`SiteType`, `distribution_type_id`) to next index
    counts: FxHashMap<(SiteType, u8), usize>,
}

impl AddressCounter {
    /// Create new counter with default capacity.
    pub fn new() -> Self {
        Self {
            counts: FxHashMap::default(),
        }
    }

    /// Create counter with pre-allocated capacity for known model size.
    pub fn with_capacity(expected_sites: usize) -> Self {
        Self {
            counts: FxHashMap::with_capacity_and_hasher(expected_sites, FxBuildHasher::default()),
        }
    }

    /// Reset all counters for new execution.
    /// O(1) operation - just clears the `HashMap`.
    pub fn clear(&mut self) {
        self.counts.clear();
    }

    /// Generate next address for given site type and distribution.
    #[allow(clippy::arithmetic_side_effects)] // Accept risk because address count is unlikely to overflow
    pub fn next_address(&mut self, site: SiteType, type_id: u8) -> Address {
        let count = self.counts.entry((site, type_id)).or_insert(0);
        *count += 1;
        Address::encode(site, type_id, *count)
    }

    /// Pre-seed counter for partial replay from specific address.
    pub fn seed_from(&mut self, address: Address) {
        let (site, type_id, index) = address.decode();
        if index > 0 {
            self.counts.insert((site, type_id), index);
        }
    }
}

impl Default for AddressCounter {
    fn default() -> Self {
        Self::new()
    }
}

/// Address for identifying parameters in probabilistic models.
///
/// Addresses encode (`SiteType`, `DistributionTypeId`, Index) in 64 bits,
/// providing meaningful debugging output and enabling partial replay.
///
/// Layout: [SiteType:2 bits][TypeId:8 bits][Index:54 bits]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Address(u64);

impl Address {
    /// Encode address components into compact 64-bit representation.
    /// Layout: [SiteType:2 bits][TypeId:8 bits][Index:54 bits]
    pub fn encode(site: SiteType, type_id: u8, index: usize) -> Self {
        debug_assert!(index < (1 << 54), "Index exceeds 54-bit limit");
        let encoded = ((site as u64) << 62) | (u64::from(type_id) << 54) | (index as u64);
        Self(encoded)
    }

    /// Decode address into components for debugging and partial replay.
    pub fn decode(&self) -> (SiteType, u8, usize) {
        let site = SiteType::from_u8((self.0 >> 62) as u8);
        let type_id = ((self.0 >> 54) & 0xFF) as u8;
        let index = (self.0 & 0x003F_FFFF_FFFF_FFFF) as usize;
        (site, type_id, index)
    }

    /// Get the raw u64 value (for serialization/deserialization).
    #[inline]
    pub const fn raw(&self) -> u64 {
        self.0
    }

    /// Create from raw u64 value (for deserialization).
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (site, type_id, idx) = self.decode();

        // Map type_id to human-readable name using aleator_distributions constants
        let dist_name = match type_id {
            0 => "Normal",
            1 => "Beta",
            2 => "Gamma",
            3 => "Uniform",
            4 => "Bernoulli",
            5 => "Categorical",
            6 => "Binomial",
            7 => "Geometric",
            8 => "DiscreteUniform",
            9 => "NegativeBinomial",
            10 => "Poisson",
            11 => "InverseGamma",
            12 => "HalfCauchy",
            13 => "ChiSquare",
            14 => "StudentT",
            15 => "LogNormal",
            16 => "Laplace",
            17 => "Cauchy",
            18 => "Logistic",
            19 => "Weibull",
            20 => "F",
            21 => "Exponential",
            255 => "Custom",
            _ => "Unknown",
        };

        let site_char = match site {
            SiteType::Sample => 'S',
            SiteType::Observe => 'O',
            SiteType::Factor => 'F',
        };

        write!(f, "{site_char}:{dist_name}:{idx}")
    }
}

// No From implementations - addresses must be created through contexts

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]

    use super::*;

    #[test]
    fn test_address_encoding_decoding() {
        // Test encoding and decoding
        let addr = Address::encode(SiteType::Sample, 5, 42);
        let (site, type_id, index) = addr.decode();

        assert_eq!(site, SiteType::Sample);
        assert_eq!(type_id, 5);
        assert_eq!(index, 42);
    }

    #[test]
    fn test_address_display() {
        let addr1 = Address::encode(SiteType::Sample, 0, 1);
        assert_eq!(format!("{addr1}"), "S:Normal:1");

        let addr2 = Address::encode(SiteType::Observe, 1, 5);
        assert_eq!(format!("{addr2}"), "O:Beta:5");

        let addr3 = Address::encode(SiteType::Factor, 255, 10);
        assert_eq!(format!("{addr3}"), "F:Custom:10");
    }

    #[test]
    fn test_address_counter() {
        let mut counter = AddressCounter::new();

        // First sample of Normal distribution
        let addr1 = counter.next_address(SiteType::Sample, 0);
        let (site1, type1, idx1) = addr1.decode();
        assert_eq!(site1, SiteType::Sample);
        assert_eq!(type1, 0);
        assert_eq!(idx1, 1);

        // Second sample of Normal distribution
        let addr2 = counter.next_address(SiteType::Sample, 0);
        let (_, _, idx2) = addr2.decode();
        assert_eq!(idx2, 2);

        // First sample of Beta distribution
        let addr3 = counter.next_address(SiteType::Sample, 1);
        let (_, type3, idx3) = addr3.decode();
        assert_eq!(type3, 1);
        assert_eq!(idx3, 1); // New distribution type starts at 1

        // First observe of Normal
        let addr4 = counter.next_address(SiteType::Observe, 0);
        let (site4, _, idx4) = addr4.decode();
        assert_eq!(site4, SiteType::Observe);
        assert_eq!(idx4, 1); // New site type starts at 1
    }

    #[test]
    fn test_counter_reset() {
        let mut counter = AddressCounter::new();

        // Generate some addresses
        counter.next_address(SiteType::Sample, 0);
        counter.next_address(SiteType::Sample, 0);
        counter.next_address(SiteType::Observe, 1);

        // Reset counter
        counter.clear();

        // Should start from 1 again
        let addr = counter.next_address(SiteType::Sample, 0);
        let (_, _, idx) = addr.decode();
        assert_eq!(idx, 1);
    }

    #[test]
    fn test_counter_seed_from() {
        let mut counter = AddressCounter::new();

        // Seed from a specific address
        let seed_addr = Address::encode(SiteType::Sample, 0, 5);
        counter.seed_from(seed_addr);

        // Next address should continue from 6
        let addr = counter.next_address(SiteType::Sample, 0);
        let (_, _, idx) = addr.decode();
        assert_eq!(idx, 6);
    }
}
