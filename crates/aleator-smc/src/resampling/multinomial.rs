//! Multinomial resampling - simple but high variance.

use super::ResamplingStrategy;
use tracing::{instrument, trace};

/// Multinomial resampling (bootstrap filter).
///
/// We provide multinomial for compatibility and as a baseline. It's the
/// simplest to understand but has the highest variance. Each particle is
/// independently sampled with replacement.
///
/// Use when: Simplicity matters more than efficiency.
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

        // Build cumulative distribution
        let mut cumsum = Vec::with_capacity(n);
        let mut total = 0.0;
        for &w in weights {
            total += w;
            cumsum.push(total);
        }

        // Sample independently
        let mut indices = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.f64();

            // Binary search for efficiency
            let idx = cumsum.partition_point(|&c| c < u);
            #[allow(clippy::arithmetic_side_effects)] // n > 0 checked above
            indices.push(idx.min(n - 1));
        }

        trace!("Resampled to {} particles", indices.len());
        indices
    }

    fn name(&self) -> &'static str {
        "multinomial"
    }
}
