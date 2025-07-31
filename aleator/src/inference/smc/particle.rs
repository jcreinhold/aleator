//! Particle representation for Sequential Monte Carlo
//!
//! # Design Philosophy
//!
//! The particle representation is optimized for cache efficiency and minimal allocations:
//! - Embeds `ExecutionTrace` directly to avoid pointer indirection
//! - Uses Structure-of-Arrays (`SoA`) layout for SIMD-friendly operations
//! - Pre-allocates capacity to eliminate reallocation during inference
//!
//! # Why This Design?
//!
//! Traditional particle filters often use Array-of-Structures (`AoS`) where each particle
//! is a complete object. This leads to poor cache utilization when updating weights
//! or resampling. Our `SoA` design ensures that hot data (weights) are contiguous in
//! memory, enabling vectorized operations and better cache performance.

use crate::context::ExecutionTrace;
use tracing::trace;

/// Single particle in the SMC ensemble
///
/// A particle represents one hypothesis about the system state, consisting of:
/// - An execution trace storing all sampled parameter values
/// - A log weight representing the particle's importance
/// - A user-defined value (typically the return value from the probabilistic program)
#[derive(Debug, Clone)]
pub struct Particle<T> {
    /// Execution trace storing parameter values
    ///
    /// We store the full trace rather than just current state to enable:
    /// - Efficient replay during resampling
    /// - Access to full parameter history
    /// - Compatibility with Aleator's existing Context infrastructure
    pub trace: ExecutionTrace,

    /// Log weight for numerical stability
    ///
    /// Weights are maintained in log space to prevent underflow in long sequences.
    /// This is critical for SMC where weights can become extremely small.
    pub log_weight: f64,

    /// User-defined value (e.g., return value from program)
    ///
    /// This is generic to allow flexibility in what particles represent.
    /// Common uses include current state, accumulated statistics, or predictions.
    pub value: T,
}

/// Mutable reference to particle components
///
/// This struct provides mutable access to particle components without
/// requiring ownership. This is crucial for parallel updates where we
/// need to modify particles in place.
pub struct ParticleMut<'a, T> {
    /// Mutable reference to the execution trace
    pub trace: &'a mut ExecutionTrace,
    /// Mutable reference to the log weight
    pub log_weight: &'a mut f64,
    /// Mutable reference to the user-defined value
    pub value: &'a mut T,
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
    pub(crate) traces: Vec<ExecutionTrace>,

    /// Log weights (hot data - accessed for every operation)
    ///
    /// Weights are accessed most frequently for normalization and ESS calculation.
    /// Contiguous storage enables SIMD operations and prefetching.
    pub(crate) log_weights: Vec<f64>,

    /// User values (accessed during resampling and final extraction)
    pub(crate) values: Vec<T>,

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
    /// reallocation during inference. The log weights are initialized to
    /// zero (uniform weights in log space).
    pub fn with_capacity(capacity: usize) -> Self {
        trace!("Creating particle set with capacity {}", capacity);

        Self {
            traces: Vec::with_capacity(capacity),
            log_weights: vec![0.0; capacity], // Pre-allocate and zero-initialize
            values: Vec::with_capacity(capacity),
            count: 0,
            capacity,
        }
    }

    /// Add particle to set
    ///
    /// # Panics
    ///
    /// Panics in debug mode if capacity is exceeded. In release mode,
    /// this could cause undefined behavior, so ensure proper capacity.
    pub fn push(&mut self, particle: Particle<T>) {
        debug_assert!(
            self.count < self.capacity,
            "Particle set capacity {} exceeded",
            self.capacity
        );

        self.traces.push(particle.trace);
        if let Some(weight_slot) = self.log_weights.get_mut(self.count) {
            *weight_slot = particle.log_weight;
        } else {
            // Should not happen with proper capacity management
            debug_assert!(false, "Weight vector index out of bounds");
            return;
        }
        self.values.push(particle.value);
        self.count += 1;

        trace!("Added particle {}/{}", self.count, self.capacity);
    }

    /// Get particle at index by cloning components
    ///
    /// Returns `None` if index is out of bounds. This method clones
    /// the particle components, which is necessary for some algorithms
    /// but should be avoided in hot paths.
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<Particle<T>> {
        if idx < self.count {
            // Use safe indexing
            let trace = self.traces.get(idx)?.clone();
            let log_weight = *self.log_weights.get(idx)?;
            let value = self.values.get(idx)?.clone();

            Some(Particle {
                trace,
                log_weight,
                value,
            })
        } else {
            None
        }
    }

    /// Get mutable references to particle components
    ///
    /// This is the preferred method for updating particles as it avoids
    /// cloning. Used extensively in the particle advancement step.
    pub fn get_mut(&mut self, idx: usize) -> Option<ParticleMut<T>> {
        if idx < self.count {
            // SAFETY: We ensure idx < count, and our vecs have at least count elements
            unsafe {
                Some(ParticleMut {
                    trace: self.traces.get_unchecked_mut(idx),
                    log_weight: self.log_weights.get_unchecked_mut(idx),
                    value: self.values.get_unchecked_mut(idx),
                })
            }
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
        self.values.clear();
        self.log_weights.fill(0.0);
        self.count = 0;
    }

    /// Get current number of particles
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Check if particle set is empty
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Get the capacity of the particle set
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Get slice of log weights
    ///
    /// Returns only the active weights (up to count), not the full capacity.
    /// This is important for correct weight normalization and ESS calculation.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.log_weights.get(..self.count).unwrap_or(&[])
    }

    /// Get mutable slice of log weights
    ///
    /// Used for in-place weight updates during particle advancement.
    #[inline]
    pub fn weights_mut(&mut self) -> &mut [f64] {
        self.log_weights.get_mut(..self.count).unwrap_or(&mut [])
    }

    /// Reserve additional capacity
    ///
    /// Ensures that the particle set can hold at least `additional` more particles
    /// without reallocation. Useful when particle count needs to grow dynamically.
    pub fn reserve(&mut self, additional: usize) {
        let new_capacity = self.count + additional;
        if new_capacity > self.capacity {
            self.traces.reserve(additional);
            self.values.reserve(additional);
            self.log_weights.resize(new_capacity, 0.0);
            self.capacity = new_capacity;
        }
    }
}

/// Iterator over particles
///
/// Provides convenient iteration over particles without exposing internal structure.
pub struct ParticleIter<'a, T> {
    particle_set: &'a ParticleSet<T>,
    index: usize,
}

impl<T: Clone> Iterator for ParticleIter<'_, T> {
    type Item = Particle<T>;

    fn next(&mut self) -> Option<Self::Item> {
        let particle = self.particle_set.get(self.index)?;
        self.index += 1;
        Some(particle)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.particle_set.count.saturating_sub(self.index);
        (remaining, Some(remaining))
    }
}

impl<T> ExactSizeIterator for ParticleIter<'_, T> where T: Clone {}

impl<T> ParticleSet<T> {
    /// Create an iterator over particles
    ///
    /// Note: Despite the name, this returns a structure that implements Iterator
    #[allow(clippy::iter_not_returning_iterator)]
    #[must_use]
    pub const fn iter(&self) -> ParticleIter<T> {
        ParticleIter {
            particle_set: self,
            index: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::context::Context;
    use aleator_core::distributions::normal;

    #[test]
    fn test_particle_set_basic_operations() {
        let mut particles: ParticleSet<f64> = ParticleSet::with_capacity(10);

        // Test empty state
        assert!(particles.is_empty());
        assert_eq!(particles.len(), 0);

        // Add particle
        let mut ctx = Context::new();
        let value = ctx.sample("test", &normal(0.0, 1.0)).unwrap();
        let trace = ctx.clone_trace();

        particles.push(Particle {
            trace,
            log_weight: -1.0,
            value,
        });

        assert_eq!(particles.len(), 1);
        assert!(!particles.is_empty());

        // Get particle
        let retrieved = particles.get(0).unwrap();
        assert!((retrieved.log_weight - -1.0).abs() < 1e-6);
        assert!((retrieved.value - value).abs() < 1e-6);

        // Get out of bounds
        assert!(particles.get(1).is_none());
    }

    #[test]
    fn test_particle_set_weights() {
        let mut particles: ParticleSet<f64> = ParticleSet::with_capacity(5);

        // Add particles with different weights
        for i in 0..3 {
            let mut ctx = Context::new();
            let value = ctx.sample("x", &normal(0.0, 1.0)).unwrap();

            particles.push(Particle {
                trace: ctx.clone_trace(),
                log_weight: -f64::from(i),
                value,
            });
        }

        // Check weights slice
        let weights = particles.weights();
        assert_eq!(weights.len(), 3);
        assert_eq!(weights.first().copied(), Some(0.0));
        assert_eq!(weights.get(1).copied(), Some(-1.0));
        assert_eq!(weights.get(2).copied(), Some(-2.0));

        // Modify weights
        let weights_mut = particles.weights_mut();
        if let Some(weight) = weights_mut.get_mut(0) {
            *weight = -0.5;
        }

        assert_eq!(particles.weights().first().copied(), Some(-0.5));
    }

    #[test]
    fn test_particle_iteration() {
        let mut particles: ParticleSet<i32> = ParticleSet::with_capacity(3);

        for i in 0..3 {
            let mut ctx = Context::new();
            ctx.sample("x", &normal(0.0, 1.0)).unwrap();

            particles.push(Particle {
                trace: ctx.clone_trace(),
                log_weight: 0.0,
                value: i,
            });
        }

        let values: Vec<i32> = particles.iter().map(|p| p.value).collect();
        assert_eq!(values, vec![0, 1, 2]);

        // Test exact size
        assert_eq!(particles.iter().len(), 3);
    }
}
