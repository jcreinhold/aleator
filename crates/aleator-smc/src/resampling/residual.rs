//! Residual resampling - hybrid deterministic/stochastic approach.

use super::ResamplingStrategy;
use tracing::{instrument, trace};

/// Residual resampling with reduced variance.
///
/// We provide residual because it reduces variance by deterministically
/// keeping particles with weight > 1/N, then stochastically resampling
/// the remainder. This preserves high-weight particles.
///
/// Trade-off: Slightly more complex than pure stochastic methods.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResidualResampling;

impl ResamplingStrategy for ResidualResampling {
    #[instrument(skip_all, fields(n_particles = weights.len()))]
    #[allow(clippy::arithmetic_side_effects)] // Math operations are bounds-checked
    #[allow(clippy::indexing_slicing)] // All array accesses are bounds-checked
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize> {
        let n = weights.len();
        if n == 0 {
            return Vec::new();
        }

        trace!("Residual resampling with {} particles", n);

        let mut indices = Vec::with_capacity(n);

        // Deterministic part: keep floor(N * weight) copies
        let mut residual_weights = Vec::with_capacity(n);
        let mut residual_sum = 0.0;
        let mut num_deterministic = 0;

        for (i, &weight) in weights.iter().enumerate() {
            let expected = weight * n as f64;
            let deterministic_copies = expected.floor() as usize;

            // Add deterministic copies
            for _ in 0..deterministic_copies {
                indices.push(i);
                num_deterministic += 1;
            }

            // Store residual weight
            let residual = expected - deterministic_copies as f64;
            residual_weights.push(residual / n as f64);
            residual_sum += residual / n as f64;
        }

        trace!("Deterministic copies: {}", num_deterministic);

        // Stochastic part: resample remaining particles
        let num_stochastic = n - num_deterministic;
        if num_stochastic > 0 {
            // Normalize residual weights
            for w in &mut residual_weights {
                *w /= residual_sum;
            }

            // Use systematic resampling for the residuals
            let u = rng.f64() / num_stochastic as f64;
            let mut cumsum = 0.0;
            let mut i = 0;

            for j in 0..num_stochastic {
                let target = u + j as f64 / num_stochastic as f64;

                while cumsum < target && i < n {
                    cumsum += residual_weights[i];
                    i += 1;
                }

                indices.push(i.saturating_sub(1));
            }
        }

        trace!("Resampled to {} particles", indices.len());
        indices
    }

    fn name(&self) -> &'static str {
        "residual"
    }
}
