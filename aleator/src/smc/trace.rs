//! SMC-specific trace implementation optimized for particle filtering.
//!
//! # Design Philosophy
//!
//! Unlike MCMC which modifies parameters in-place, SMC maintains populations
//! of particles that are frequently cloned during resampling. This trace is
//! optimized for:
//!
//! - Efficient cloning during resampling operations
//! - Complete state storage (both parameters and observations)
//! - Memory efficiency for large particle populations
//! - Fast lookup of parameter values during program execution
//!
//! # Key Differences from MCMC `ExecutionTrace`
//!
//! 1. **Complete State**: Stores both parameters and observations since particles
//!    represent complete execution paths through the probabilistic program.
//!
//! 2. **Simpler Storage**: No need for proposal distributions or sophisticated
//!    update mechanisms - particles are immutable between resampling steps.
//!
//! 3. **Clone Optimization**: Designed for efficient cloning as this is the
//!    primary operation during resampling.

use aleator_core::{Address, ContextError};
use fxhash::FxHashMap;
use smallvec::SmallVec;

/// Number of sites to store inline before heap allocation.
///
/// Chosen to balance memory usage vs allocation overhead for typical models.
/// Most simple models have <16 random variables.
const INLINE_SITE_CAPACITY: usize = 16;

/// A recorded sample or observation in the execution trace.
#[derive(Clone, Debug)]
pub struct TraceSite {
    /// The address where this value was recorded
    pub address: Address,
    /// The sampled or observed value
    pub value: f64,
    /// Log probability contribution of this site
    pub log_prob: f64,
    /// Whether this is an observation (true) or sample (false)
    pub is_observation: bool,
}

/// SMC execution trace optimized for particle filtering.
///
/// This trace stores the complete execution path of a probabilistic program,
/// including both sampled parameters and observed data. It's designed for
/// efficient cloning during resampling operations.
#[derive(Clone, Debug)]
pub struct SMCTrace {
    /// Sites stored inline for small models.
    ///
    /// `SmallVec` avoids heap allocation for models with fewer than
    /// `INLINE_SITE_CAPACITY` random variables.
    sites: SmallVec<[TraceSite; INLINE_SITE_CAPACITY]>,

    /// Index for O(1) site lookup.
    ///
    /// Maps addresses to indices in the sites vector for fast access
    /// during trace replay.
    site_index: FxHashMap<Address, usize>,

    /// Total log probability of this trace.
    ///
    /// Sum of all site log probabilities for efficient weight calculation.
    total_log_prob: f64,
}

impl SMCTrace {
    /// Create a new empty trace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sites: SmallVec::new(),
            site_index: FxHashMap::default(),
            total_log_prob: 0.0,
        }
    }

    /// Create a trace with pre-allocated capacity.
    ///
    /// Use when the number of sites is known to avoid reallocation.
    #[must_use]
    #[allow(clippy::default_trait_access)]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            sites: SmallVec::with_capacity(capacity),
            site_index: FxHashMap::with_capacity_and_hasher(capacity, Default::default()),
            total_log_prob: 0.0,
        }
    }

    /// Add a sample site to the trace.
    ///
    /// # Errors
    ///
    /// Returns error if the address already exists in the trace.
    pub fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        if self.site_index.contains_key(&address) {
            return Err(ContextError::AddressReuse(address));
        }

        let index = self.sites.len();
        self.sites.push(TraceSite {
            address,
            value,
            log_prob,
            is_observation: false,
        });
        self.site_index.insert(address, index);
        self.total_log_prob += log_prob;

        Ok(())
    }

    /// Add an observation site to the trace.
    ///
    /// # Errors
    ///
    /// Returns error if the address already exists in the trace.
    pub fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        if self.site_index.contains_key(&address) {
            return Err(ContextError::AddressReuse(address));
        }

        let index = self.sites.len();
        self.sites.push(TraceSite {
            address,
            value,
            log_prob,
            is_observation: true,
        });
        self.site_index.insert(address, index);
        self.total_log_prob += log_prob;

        Ok(())
    }

    /// Get the value at an address if it exists.
    #[must_use]
    pub fn get(&self, address: &Address) -> Option<f64> {
        self.site_index
            .get(address)
            .and_then(|&index| self.sites.get(index))
            .map(|site| site.value)
    }

    /// Get a site by address.
    #[must_use]
    pub fn get_site(&self, address: &Address) -> Option<&TraceSite> {
        self.site_index.get(address).and_then(|&index| self.sites.get(index))
    }

    /// Get the total log probability.
    #[must_use]
    pub const fn total_log_prob(&self) -> f64 {
        self.total_log_prob
    }

    /// Get the number of sites in the trace.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Check if the trace is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Iterate over all sites in order.
    pub fn sites(&self) -> impl Iterator<Item = &TraceSite> {
        self.sites.iter()
    }

    /// Clear the trace for reuse.
    ///
    /// Retains allocated capacity to avoid reallocation.
    pub fn clear(&mut self) {
        self.sites.clear();
        self.site_index.clear();
        self.total_log_prob = 0.0;
    }
}

impl Default for SMCTrace {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::unwrap_used)]

    use super::*;
    use aleator_core::{IntoAddress, auto};

    #[test]
    fn test_trace_operations() {
        let mut trace = SMCTrace::new();

        // Add sample
        trace.add_sample(auto().into_address(), 1.5, -0.5).unwrap();
        assert_eq!(trace.len(), 1);
        assert!((trace.total_log_prob() - (-0.5)).abs() < f64::EPSILON);

        // Add observation
        trace.add_observation(auto().into_address(), 2.0, -1.0).unwrap();
        assert_eq!(trace.len(), 2);
        assert!((trace.total_log_prob() - (-1.5)).abs() < f64::EPSILON);

        // Verify sites
        let sites: Vec<_> = trace.sites().collect();
        assert_eq!(sites.len(), 2);
        assert!(!sites[0].is_observation);
        assert!(sites[1].is_observation);
    }

    #[test]
    fn test_address_reuse_error() {
        let mut trace = SMCTrace::new();
        let addr = auto().into_address();

        trace.add_sample(addr, 1.0, 0.0).unwrap();

        // Should error on reuse
        let result = trace.add_sample(addr, 2.0, 0.0);
        assert!(matches!(result, Err(ContextError::AddressReuse(_))));
    }

    #[test]
    fn test_efficient_cloning() {
        let mut trace = SMCTrace::with_capacity(10);

        // Add multiple sites
        for i in 0..10 {
            trace
                .add_sample(format!("x{i}").into_address(), f64::from(i), -0.1)
                .unwrap();
        }

        // Clone should be efficient
        let cloned = trace.clone();
        assert_eq!(cloned.len(), trace.len());
        assert!((cloned.total_log_prob() - trace.total_log_prob()).abs() < f64::EPSILON);
    }
}
