//! Ancestor tracking for particle genealogy.

use fxhash::FxHashSet;
use tracing::trace;

/// Tracks particle ancestry across SMC generations.
///
/// We track ancestry to understand particle degeneracy and diversity loss.
/// When all particles share a common ancestor, the filter has collapsed.
#[derive(Debug, Clone)]
pub struct AncestorTracker {
    /// Ancestry at each generation.
    /// Each inner vec maps particle index to ancestor index.
    generations: Vec<Vec<usize>>,

    /// Current generation.
    current_gen: usize,
}

impl AncestorTracker {
    /// Create new tracker with initial particle count.
    pub fn new(n_particles: usize) -> Self {
        let initial: Vec<usize> = (0..n_particles).collect();
        Self {
            generations: vec![initial],
            current_gen: 0,
        }
    }

    /// Record resampling event.
    ///
    /// The indices vector maps new particle i to its ancestor.
    #[allow(clippy::arithmetic_side_effects)] // Generation arithmetic is safe
    #[allow(clippy::indexing_slicing)] // Indices from resampling are valid
    pub fn record_resampling(&mut self, indices: &[usize]) {
        self.current_gen += 1;

        // Map through previous generation
        let prev_gen = &self.generations[self.current_gen - 1];
        let new_gen: Vec<usize> = indices.iter().map(|&idx| prev_gen[idx]).collect();

        self.generations.push(new_gen);

        trace!(
            "Generation {}: {} unique ancestors",
            self.current_gen,
            self.count_unique_ancestors()
        );
    }

    /// Count unique ancestors in current generation.
    #[allow(clippy::indexing_slicing)] // current_gen is valid by construction
    pub fn count_unique_ancestors(&self) -> usize {
        let current = &self.generations[self.current_gen];
        let unique: FxHashSet<usize> = current.iter().copied().collect();
        unique.len()
    }

    /// Get full ancestry for a particle.
    #[allow(clippy::arithmetic_side_effects)] // Generation math is safe
    #[allow(clippy::indexing_slicing)] // Bounds checked by loop invariants
    pub fn get_lineage(&self, particle_idx: usize) -> Vec<usize> {
        let mut lineage = Vec::with_capacity(self.current_gen + 1);
        let mut idx = particle_idx;

        for generation in (0..=self.current_gen).rev() {
            lineage.push(idx);
            if generation > 0 {
                idx = self.generations[generation][idx];
            }
        }

        lineage.reverse();
        lineage
    }

    /// Check if all particles share common ancestor (degeneracy).
    pub fn has_degenerated(&self) -> bool {
        self.count_unique_ancestors() == 1
    }

    /// Get particle diversity (fraction of unique ancestors).
    #[allow(clippy::indexing_slicing)] // generations[0] exists by construction
    pub fn diversity(&self) -> f64 {
        let n_particles = self.generations[0].len();
        self.count_unique_ancestors() as f64 / n_particles as f64
    }
}
