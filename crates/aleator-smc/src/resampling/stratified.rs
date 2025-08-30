//! Stratified resampling for lower variance.

use super::ResamplingStrategy;
use tracing::{instrument, trace};

/// Stratified resampling with controlled randomness.
///
/// We provide stratified because it offers lower variance than multinomial
/// while maintaining unbiasedness. Each stratum gets exactly one sample,
/// reducing clustering.
///
/// Trade-off: Requires N random numbers instead of 1 (systematic).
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

        // Pre-generate random numbers for each stratum
        let uniforms: Vec<f64> = (0..n).map(|j| (j as f64 + rng.f64()) / n as f64).collect();

        // Compute cumulative sum on the fly
        let mut cumsum = 0.0;
        let mut i = 0;

        // Process each stratum
        for &u in &uniforms {
            // Advance until we find the right interval
            while cumsum < u && i < n {
                if let Some(&weight) = weights.get(i) {
                    cumsum += weight;
                    i = i.saturating_add(1);
                } else {
                    break;
                }
            }

            // Select the particle
            indices.push(i.saturating_sub(1));
        }

        trace!("Resampled to {} particles", indices.len());
        indices
    }

    fn name(&self) -> &'static str {
        "stratified"
    }
}
