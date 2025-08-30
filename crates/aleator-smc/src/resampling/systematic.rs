//! Systematic resampling - the default SMC resampling strategy.

use super::ResamplingStrategy;
use tracing::{instrument, trace};

/// Systematic resampling with minimal variance.
///
/// We chose systematic as the default because it:
/// - Minimizes resampling variance (better than multinomial)
/// - Runs in O(N) time with sequential memory access
/// - Requires only one random number (reduces randomness)
///
/// We rejected stratified because it needs N random numbers,
/// increasing both cost and variance.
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

            // Select the particle (i-1 because we incremented after adding)
            indices.push(i.saturating_sub(1));
        }

        trace!("Resampled to {} particles", indices.len());
        indices
    }

    fn name(&self) -> &'static str {
        "systematic"
    }
}
