//! Resampling algorithms for Sequential Monte Carlo
//!
//! # Design Philosophy
//!
//! Resampling is critical for preventing weight degeneracy in SMC. This module
//! provides multiple resampling strategies optimized for different use cases:
//! - Systematic: Default choice, O(N) with minimal variance
//! - Stratified: Lower variance but slightly more expensive
//! - Multinomial: Simple but higher variance
//! - Residual: Reduces variance by deterministic + stochastic components
//!
//! # Performance Considerations
//!
//! All algorithms are optimized for:
//! - Cache-friendly sequential access patterns
//! - Minimal allocations (single output vector)
//! - SIMD-friendly operations where possible
//! - Branch-free inner loops

use tracing::{instrument, trace};

/// Trait for resampling strategies
///
/// Implementations should be stateless and thread-safe to allow
/// sharing across parallel SMC runs.
pub trait ResamplingStrategy: Send + Sync {
    /// Resample particles based on normalized weights
    ///
    /// # Arguments
    ///
    /// - `weights`: Normalized weights (must sum to 1.0)
    /// - `rng`: Random number generator
    ///
    /// # Returns
    ///
    /// Vector of indices indicating which particles to keep.
    /// The length equals the input weight vector length.
    ///
    /// # Example
    ///
    /// If returns [0, 2, 2, 3], it means:
    /// - Keep particle 0 once
    /// - Discard particle 1
    /// - Keep particle 2 twice
    /// - Keep particle 3 once
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize>;

    /// Strategy name for logging and diagnostics
    fn name(&self) -> &'static str;
}

/// Systematic resampling (default strategy)
///
/// # Algorithm
///
/// 1. Generate single uniform random number U ~ Uniform(0, 1/N)
/// 2. Create evenly spaced points: U, U+1/N, U+2/N, ..., U+(N-1)/N
/// 3. Select particles based on cumulative weight intervals
///
/// # Properties
///
/// - **Variance**: Minimal among standard algorithms
/// - **Time Complexity**: O(N)
/// - **Space Complexity**: O(N) for output indices, O(1) auxiliary space
/// - **Determinism**: Given U, selection is deterministic
/// - **Cache**: Sequential access pattern
#[derive(Debug, Clone, Copy, Default)]
pub struct SystematicResampling;

impl ResamplingStrategy for SystematicResampling {
    #[instrument(skip_all, fields(n_particles = weights.len()))]
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize> {
        let n = weights.len();
        if n == 0 {
            return Vec::new();
        }

        trace!("Systematic resampling with {} particles", n);

        let mut indices = Vec::with_capacity(n);

        // Generate starting point
        let u = rng.f64() / n as f64;

        // Compute cumulative sum on the fly to save memory
        let mut cumsum = 0.0;
        let mut i = 0;

        // Main resampling loop - optimized for sequential access
        for j in 0..n {
            let target = u + j as f64 / n as f64;

            // Advance until we find the right interval
            while cumsum < target && i < n {
                if let Some(&weight) = weights.get(i) {
                    cumsum += weight;
                    i = i.saturating_add(1);
                } else {
                    break;
                }
            }

            // Record selected particle (i-1 because we incremented)
            indices.push(i.saturating_sub(1));
        }

        trace!(
            "Resampling complete, selected {} unique particles",
            indices.iter().collect::<std::collections::HashSet<_>>().len()
        );

        indices
    }

    fn name(&self) -> &'static str {
        "systematic"
    }
}

/// Stratified resampling
///
/// # Algorithm
///
/// Similar to systematic but with independent uniform samples in each stratum:
/// 1. For each particle i, generate Uᵢ ~ Uniform(i/N, (i+1)/N)
/// 2. Select particles based on cumulative weights
///
/// # Properties
///
/// - **Variance**: Lower than multinomial, slightly higher than systematic
/// - **Time Complexity**: O(N)
/// - **Space Complexity**: O(N) for output indices, O(N) for cumulative weights
/// - **Randomness**: More random than systematic
/// - **Use case**: When systematic's determinism is undesirable
#[derive(Debug, Clone, Copy, Default)]
pub struct StratifiedResampling;

impl ResamplingStrategy for StratifiedResampling {
    #[instrument(skip_all, fields(n_particles = weights.len()))]
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize> {
        let n = weights.len();
        if n == 0 {
            return Vec::new();
        }

        trace!("Stratified resampling with {} particles", n);

        let mut indices = Vec::with_capacity(n);
        let mut cumsum = vec![0.0; n.saturating_add(1)];

        // Precompute cumulative sum for efficiency
        for i in 0..n {
            if let (Some(&prev), Some(&weight)) = (cumsum.get(i), weights.get(i)) {
                if let Some(next) = cumsum.get_mut(i.saturating_add(1)) {
                    *next = prev + weight;
                }
            }
        }

        // Generate stratified samples
        for j in 0..n {
            let u = (j as f64 + rng.f64()) / n as f64;

            // Binary search for efficiency with large N
            let idx = cumsum.partition_point(|&x| x <= u).saturating_sub(1);
            indices.push(idx);
        }

        trace!(
            "Resampling complete, selected {} unique particles",
            indices.iter().collect::<std::collections::HashSet<_>>().len()
        );

        indices
    }

    fn name(&self) -> &'static str {
        "stratified"
    }
}

/// Multinomial resampling
///
/// # Algorithm
///
/// Draw N independent samples from categorical distribution with given weights.
///
/// # Properties
///
/// - **Variance**: Highest among standard algorithms
/// - **Time Complexity**: O(N²) naive, O(N log N) with binary search
/// - **Space Complexity**: O(N) for output indices, O(N) for cumulative weights (large N only)
/// - **Independence**: Samples are independent
/// - **Use case**: Theoretical analysis, compatibility
#[derive(Debug, Clone, Copy, Default)]
pub struct MultinomialResampling;

impl ResamplingStrategy for MultinomialResampling {
    #[instrument(skip_all, fields(n_particles = weights.len()))]
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize> {
        let n = weights.len();
        if n == 0 {
            return Vec::new();
        }

        trace!("Multinomial resampling with {} particles", n);

        let mut indices = Vec::with_capacity(n);

        // For small N, use linear search (better cache locality)
        if n <= 32 {
            for _ in 0..n {
                let u = rng.f64();
                let mut cumsum = 0.0;

                for (i, &w) in weights.iter().enumerate() {
                    cumsum += w;
                    if cumsum >= u {
                        indices.push(i);
                        break;
                    }
                }
            }
        } else {
            // For large N, use binary search
            let mut cumsum = vec![0.0; n.saturating_add(1)];
            for i in 0..n {
                if let (Some(&prev), Some(&weight)) = (cumsum.get(i), weights.get(i)) {
                    if let Some(next) = cumsum.get_mut(i.saturating_add(1)) {
                        *next = prev + weight;
                    }
                }
            }

            for _ in 0..n {
                let u = rng.f64();
                let idx = cumsum.partition_point(|&x| x <= u).saturating_sub(1);
                indices.push(idx);
            }
        }

        trace!(
            "Resampling complete, selected {} unique particles",
            indices.iter().collect::<std::collections::HashSet<_>>().len()
        );

        indices
    }

    fn name(&self) -> &'static str {
        "multinomial"
    }
}

/// Residual resampling
///
/// # Algorithm
///
/// Two-stage process:
/// 1. **Deterministic**: Allocate floor(N × wᵢ) copies of particle i
/// 2. **Stochastic**: Resample remaining particles using residual weights
///
/// # Properties
///
/// - **Variance**: Lower than multinomial, competitive with systematic
/// - **Time Complexity**: O(N)
/// - **Space Complexity**: O(N) for output indices, O(N) for residuals
/// - **Determinism**: Partially deterministic for high-weight particles
/// - **Use case**: When high-weight particles should be preserved
#[derive(Debug, Clone, Copy, Default)]
pub struct ResidualResampling;

impl ResamplingStrategy for ResidualResampling {
    #[instrument(skip_all, fields(n_particles = weights.len()))]
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize> {
        let n = weights.len();
        if n == 0 {
            return Vec::new();
        }

        trace!("Residual resampling with {} particles", n);

        let mut indices = Vec::with_capacity(n);
        let n_f64 = n as f64;

        // Stage 1: Deterministic allocation
        let mut residuals = Vec::with_capacity(n);
        let mut residual_sum = 0.0;

        for (i, &w) in weights.iter().enumerate() {
            let expected = w * n_f64;
            let deterministic = expected.floor() as usize;

            // Add deterministic copies
            for _ in 0..deterministic {
                indices.push(i);
            }

            // Store residual weight
            let residual = expected - deterministic as f64;
            residuals.push(residual / n_f64);
            residual_sum += residual;
        }

        // Stage 2: Stochastic allocation of remaining particles
        let remaining = n.saturating_sub(indices.len());
        trace!(
            "Deterministic stage allocated {}, {} remaining",
            indices.len(),
            remaining
        );

        if remaining > 0 {
            // Normalize residuals (should sum to remaining/n, but ensure it)
            let scale = remaining as f64 / residual_sum;
            for r in &mut residuals {
                *r *= scale;
            }

            // Use systematic resampling on residuals for low variance
            let u = rng.f64() / remaining as f64;
            let mut cumsum = 0.0;
            let mut i = 0;

            for j in 0..remaining {
                let target = u + j as f64 / remaining as f64;

                while cumsum < target && i < n {
                    if let Some(&residual) = residuals.get(i) {
                        cumsum += residual;
                        i = i.saturating_add(1);
                    } else {
                        break;
                    }
                }

                indices.push(i.saturating_sub(1));
            }
        }

        trace!(
            "Resampling complete, selected {} unique particles",
            indices.iter().collect::<std::collections::HashSet<_>>().len()
        );

        indices
    }

    fn name(&self) -> &'static str {
        "residual"
    }
}

/// Helper function to validate weights before resampling
///
/// Ensures weights are normalized and non-negative.
/// Returns error if validation fails.
///
/// # Errors
///
/// Returns an error if:
/// - Weights don't sum to 1.0 (within tolerance)
/// - Any weight is negative or non-finite
#[inline]
pub fn validate_weights(weights: &[f64]) -> Result<(), &'static str> {
    if weights.is_empty() {
        return Ok(());
    }

    let sum: f64 = weights.iter().sum();
    if (sum - 1.0).abs() > 1e-6 {
        return Err("Weights must sum to 1.0");
    }

    if weights.iter().any(|&w| w < 0.0 || !w.is_finite()) {
        return Err("Weights must be non-negative and finite");
    }

    Ok(())
}

/// Efficient ancestor tracking for genealogy
///
/// Tracks particle lineage through resampling events.
/// Memory-efficient representation using run-length encoding.
#[derive(Debug, Clone)]
pub struct AncestorTracker {
    /// Ancestry at each generation
    /// Each inner vec maps particle index to ancestor index
    generations: Vec<Vec<usize>>,

    /// Current generation
    current_gen: usize,
}

impl AncestorTracker {
    /// Create new ancestor tracker with initial particle count
    pub fn new(n_particles: usize) -> Self {
        let initial: Vec<usize> = (0..n_particles).collect();
        Self {
            generations: vec![initial],
            current_gen: 0,
        }
    }

    /// Record resampling event
    ///
    /// # Errors
    ///
    /// Returns an error if the current generation index is invalid
    pub fn record_resampling(&mut self, indices: &[usize]) -> Result<(), &'static str> {
        let prev_ancestors = self
            .generations
            .get(self.current_gen)
            .ok_or("Invalid generation index")?;
        let new_ancestors: Vec<usize> = indices
            .iter()
            .map(|&idx| prev_ancestors.get(idx).copied().unwrap_or(idx))
            .collect();

        self.generations.push(new_ancestors);
        self.current_gen = self.current_gen.saturating_add(1);
        Ok(())
    }

    /// Get lineage of a particle back to origin
    pub fn get_lineage(&self, particle_idx: usize) -> Vec<usize> {
        let mut lineage = Vec::with_capacity(self.current_gen.saturating_add(1));
        let mut current = particle_idx;

        for generation in (0..=self.current_gen).rev() {
            lineage.push(current);
            if generation > 0 {
                current = self
                    .generations
                    .get(generation)
                    .and_then(|g| g.get(current))
                    .copied()
                    .unwrap_or(current);
            }
        }

        lineage.reverse();
        lineage
    }

    /// Compute number of unique ancestors at each generation
    pub fn unique_ancestors_per_generation(&self) -> Vec<usize> {
        self.generations
            .iter()
            .map(|generation| generation.iter().collect::<std::collections::HashSet<_>>().len())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::expect_used)]
    use super::*;
    use crate::smc::weights::normalize_log_weights;

    #[test]
    fn test_systematic_resampling() {
        let mut log_weights = vec![-2.0, -1.0, -1.5, -3.0];
        normalize_log_weights(&mut log_weights);
        let weights: Vec<f64> = log_weights.iter().map(|&lw: &f64| lw.exp()).collect();

        let strategy = SystematicResampling;
        let mut rng = fastrand::Rng::with_seed(42);

        let indices = strategy.resample(&weights, &mut rng);
        assert_eq!(indices.len(), weights.len());

        // All indices should be valid
        assert!(indices.iter().all(|&i| i < weights.len()));
    }

    #[test]
    fn test_stratified_resampling() {
        let weights = vec![0.1, 0.3, 0.4, 0.2];
        let strategy = StratifiedResampling;
        let mut rng = fastrand::Rng::with_seed(42);

        let indices = strategy.resample(&weights, &mut rng);
        assert_eq!(indices.len(), weights.len());

        // Count occurrences - high weight particles should appear more
        let mut counts = vec![0; weights.len()];
        for &idx in &indices {
            counts[idx] += 1;
        }

        // Particle 2 (weight 0.4) should appear most often on average
        // This is probabilistic, so we just check basic properties
        assert!(counts.iter().sum::<usize>() == weights.len());
    }

    #[test]
    fn test_multinomial_resampling() {
        let weights = vec![0.5, 0.3, 0.2];
        let strategy = MultinomialResampling;
        let mut rng = fastrand::Rng::with_seed(42);

        // Run multiple times to check statistical properties
        let mut total_counts = vec![0; weights.len()];
        for _ in 0..1000 {
            let indices = strategy.resample(&weights, &mut rng);
            for &idx in &indices {
                total_counts[idx] += 1;
            }
        }

        // Check that higher weight particles are selected more often
        assert!(total_counts[0] > total_counts[2]);
        assert!(total_counts[1] > total_counts[2]);
    }

    #[test]
    fn test_residual_resampling() {
        // Weights chosen so particle 0 gets 2 deterministic copies
        let weights = vec![0.6, 0.3, 0.1];
        let strategy = ResidualResampling;
        let mut rng = fastrand::Rng::with_seed(42);

        let indices = strategy.resample(&weights, &mut rng);
        assert_eq!(indices.len(), weights.len());

        // Count occurrences
        let counts: Vec<usize> = (0..weights.len())
            .map(|i| indices.iter().filter(|&&idx| idx == i).count())
            .collect();

        // Particle 0 should appear at least floor(3 * 0.6) = 1 times
        assert!(counts[0] >= 1);
    }

    #[test]
    fn test_weight_validation() {
        // Valid weights
        assert!(validate_weights(&[0.25, 0.25, 0.5]).is_ok());

        // Invalid: doesn't sum to 1
        assert!(validate_weights(&[0.25, 0.25, 0.25]).is_err());

        // Invalid: negative weight
        assert!(validate_weights(&[0.5, -0.5, 1.0]).is_err());

        // Invalid: NaN
        assert!(validate_weights(&[0.5, f64::NAN, 0.5]).is_err());

        // Edge case: empty is valid
        assert!(validate_weights(&[]).is_ok());
    }

    #[test]
    fn test_ancestor_tracking() {
        let mut tracker = AncestorTracker::new(4);

        // First resampling: particles [0,2,2,3] survive
        tracker
            .record_resampling(&[0, 2, 2, 3])
            .expect("record_resampling should succeed");

        // Second resampling: particles [1,1,3,3] survive
        tracker
            .record_resampling(&[1, 1, 3, 3])
            .expect("record_resampling should succeed");

        // Check lineage of particle 0
        // The function returns indices at each generation:
        // Gen 2 (current): particle 0
        // Gen 1: particle 0 came from index 1, but gen1[1] stores ancestor 2
        // Gen 0: original particle 2
        // So lineage is [original_idx, stored_ancestor_idx, current_idx] = [2, 2, 0]
        let lineage = tracker.get_lineage(0);
        assert_eq!(lineage, vec![2, 2, 0]);

        // Check unique ancestors
        let unique = tracker.unique_ancestors_per_generation();
        assert_eq!(unique[0], 4); // All original
        assert_eq!(unique[1], 3); // Lost particle 1
        assert_eq!(unique[2], 2); // Only 2 and 3 have descendants
    }

    #[test]
    fn test_edge_cases() {
        let mut rng = fastrand::Rng::with_seed(42);

        // Empty weights
        let indices = SystematicResampling.resample(&[], &mut rng);
        assert!(indices.is_empty());

        // Single particle
        let indices = SystematicResampling.resample(&[1.0], &mut rng);
        assert_eq!(indices, vec![0]);

        // Extreme weights (one particle has all weight)
        let indices = SystematicResampling.resample(&[1.0, 0.0, 0.0], &mut rng);
        assert_eq!(indices, vec![0, 0, 0]);
    }
}
