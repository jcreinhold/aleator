//! Particle representation for Sequential Monte Carlo
//!
//! # Design Philosophy
//!
//! The particle representation is optimized for cache efficiency and minimal allocations:
//! - Embeds `SMCTrace` directly to avoid pointer indirection
//! - Uses Structure-of-Arrays (`SoA`) layout for SIMD-friendly operations
//! - Pre-allocates capacity to eliminate reallocation during inference
//!
//! # Why This Design?
//!
//! Traditional particle filters often use Array-of-Structures (`AoS`) where each particle
//! is a complete object. This leads to poor cache utilization when updating weights
//! or resampling. Our `SoA` design ensures that hot data (weights) are contiguous in
//! memory, enabling vectorized operations and better cache performance.

use super::storage::SMCTrace;
use aleator_address::Address;
use fxhash::FxHashMap;
use tracing::trace;

/// Single particle in the SMC ensemble
///
/// A particle represents one hypothesis about the system state, consisting of:
/// - An execution trace storing all sampled parameter values
/// - A log weight representing the particle's importance
/// - A user-defined value (typically the return value from the probabilistic program)
/// - Optional name-to-address mapping for named parameter access
#[derive(Debug, Clone)]
pub struct Particle<T> {
    /// Execution trace storing parameter values
    ///
    /// We store the full trace rather than just current state to enable:
    /// - Lazy replay for dynamic models
    /// - Debugging and diagnostics
    /// - Support for non-Markovian dependencies
    pub trace: SMCTrace,

    /// Log weight of the particle
    ///
    /// Stored in log space for numerical stability. The weight represents
    /// how well this particle explains the observed data.
    pub log_weight: f64,

    /// User-defined particle value
    ///
    /// This is typically the return value from the probabilistic program.
    /// Common uses include current state, accumulated statistics, or predictions.
    pub value: T,

    /// Maps parameter names to addresses for named access
    ///
    /// This follows the same pattern as aleator-mcmc for consistency.
    /// Populated when using named sampling methods.
    pub name_to_addresses: FxHashMap<String, Vec<Address>>,
}

/// Efficient storage for particle ensemble using Structure-of-Arrays
///
/// # Memory Layout
///
/// Instead of storing particles as an array of structs:
/// ```text
/// [Particle1{trace, weight, value}, Particle2{trace, weight, value}, ...]
/// ```
///
/// We store them as separate arrays:
/// ```text
/// traces:      [trace1, trace2, trace3, ...]
/// log_weights: [weight1, weight2, weight3, ...]
/// values:      [value1, value2, value3, ...]
/// ```
///
/// This layout provides:
/// - Better cache utilization for weight operations (normalization, ESS)
/// - SIMD-friendly memory alignment for vectorized operations
/// - Efficient parallel updates without false sharing
pub struct ParticleSet<T> {
    /// Execution traces (accessed every iteration)
    ///
    /// Traces are accessed during particle advancement and resampling.
    /// Keeping them separate allows efficient cloning during resampling.
    pub(crate) traces: Vec<SMCTrace>,

    /// Log weights (hot data - accessed for every operation)
    ///
    /// Weights are accessed most frequently for normalization and ESS calculation.
    /// Contiguous storage enables SIMD operations and prefetching.
    pub(crate) log_weights: Vec<f64>,

    /// User values (accessed during resampling and final extraction)
    pub(crate) values: Vec<T>,

    /// Name-to-addresses mappings for named parameter access
    ///
    /// Following the same pattern as aleator-mcmc for consistency.
    pub(crate) name_to_addresses_maps: Vec<FxHashMap<String, Vec<Address>>>,

    /// Number of active particles
    ///
    /// This may be less than capacity during initialization or after failures.
    pub(crate) count: usize,

    /// Pre-allocated capacity for efficiency
    ///
    /// Pre-allocation eliminates reallocation during inference, which is
    /// crucial for predictable performance in real-time applications.
    capacity: usize,
}

impl<T: Clone> ParticleSet<T> {
    /// Create new particle set with specified capacity
    ///
    /// Pre-allocates storage for the given number of particles to avoid
    /// reallocation during inference. Only allocates capacity, does not
    /// initialize elements until particles are added.
    pub fn with_capacity(capacity: usize) -> Self {
        trace!("Creating particle set with capacity {}", capacity);
        Self {
            traces: Vec::with_capacity(capacity),
            log_weights: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
            name_to_addresses_maps: Vec::with_capacity(capacity),
            count: 0,
            capacity,
        }
    }

    /// Add a particle to the set
    ///
    /// Appends the particle to the internal storage arrays.
    /// Panics if adding would exceed capacity.
    pub fn push(&mut self, particle: Particle<T>) {
        debug_assert!(self.count < self.capacity, "Particle set capacity exceeded");

        self.traces.push(particle.trace);
        self.log_weights.push(particle.log_weight);
        self.values.push(particle.value);
        self.name_to_addresses_maps.push(particle.name_to_addresses);
        self.count = self.count.saturating_add(1);

        trace!("Added particle, count now {}", self.count);
    }

    /// Get particle at index
    ///
    /// Returns a cloned particle if the index is valid.
    /// This creates a new `Particle` struct from the `SoA` components.
    pub fn get(&self, idx: usize) -> Option<Particle<T>> {
        if idx < self.count {
            // Safe bounds-checked access
            let trace = self.traces.get(idx)?.clone();
            let log_weight = *self.log_weights.get(idx)?;
            let value = self.values.get(idx)?.clone();
            let name_to_addresses = self.name_to_addresses_maps.get(idx)?.clone();

            Some(Particle {
                trace,
                log_weight,
                value,
                name_to_addresses,
            })
        } else {
            None
        }
    }

    /// Clear all particles
    ///
    /// Resets the particle set while maintaining allocated capacity.
    /// This is useful for reusing particle sets across multiple runs.
    pub fn clear(&mut self) {
        self.traces.clear();
        self.log_weights.clear();
        self.values.clear();
        self.name_to_addresses_maps.clear();
        self.count = 0;
    }

    /// Get current number of particles
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Get slice of log weights
    ///
    /// Returns all log weights as a contiguous slice for efficient
    /// weight operations like normalization and ESS calculation.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        // Safe: count <= log_weights.len() by construction
        self.log_weights.get(..self.count).unwrap_or(&[])
    }

    /// Get mutable slice of log weights
    ///
    /// Used for in-place weight updates during particle advancement.
    #[inline]
    #[must_use]
    pub fn weights_mut(&mut self) -> &mut [f64] {
        // Safe: count <= log_weights.len() by construction
        let count = self.count;
        self.log_weights.get_mut(..count).unwrap_or(&mut [])
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::sampling::context::SMCContext;

    fn create_test_particle(value: f64, log_weight: f64) -> Particle<f64> {
        let ctx = SMCContext::new();
        Particle {
            trace: ctx.clone_trace(),
            log_weight,
            value,
            name_to_addresses: FxHashMap::default(),
        }
    }

    #[test]
    fn test_particle_set_operations() {
        let mut particles = ParticleSet::with_capacity(3);
        assert_eq!(particles.len(), 0);

        // Add particles
        particles.push(create_test_particle(1.0, -0.5));
        particles.push(create_test_particle(2.0, -0.3));
        assert_eq!(particles.len(), 2);

        // Get particle
        let p = particles.get(0).expect("should get first particle");
        assert!((p.value - 1.0).abs() <= f64::EPSILON);
        assert!((p.log_weight - -0.5).abs() <= f64::EPSILON);

        // Check weights
        let weights = particles.weights();
        assert_eq!(weights.len(), 2);
        assert!((weights[0] - -0.5).abs() <= f64::EPSILON);
        assert!((weights[1] - -0.3).abs() <= f64::EPSILON);

        // Clear
        particles.clear();
        assert_eq!(particles.len(), 0);
    }

    #[test]
    fn test_weight_mutation() {
        let mut particles = ParticleSet::with_capacity(2);
        particles.push(create_test_particle(1.0, 0.0));
        particles.push(create_test_particle(2.0, 0.0));

        // Mutate weights
        let weights = particles.weights_mut();
        weights[0] = -1.0;
        weights[1] = -2.0;

        // Verify mutation
        assert!((particles.weights()[0] - -1.0).abs() <= f64::EPSILON);
        assert!((particles.weights()[1] - -2.0).abs() <= f64::EPSILON);
    }
}
