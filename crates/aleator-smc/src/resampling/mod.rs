//! Resampling strategies for SMC.
//!
//! We provide multiple strategies because different models benefit from
//! different variance-bias trade-offs. Systematic is the default because
//! it minimizes variance while maintaining O(N) complexity.

pub mod multinomial;
pub mod residual;
pub mod stratified;
pub mod systematic;
pub mod tracker;

/// Common trait for all resampling strategies.
pub trait ResamplingStrategy: Send + Sync {
    /// Resample particles based on normalized weights.
    ///
    /// Returns indices indicating which particles to keep. For example,
    /// [0, 2, 2, 3] means keep particle 0 once, discard 1, keep 2 twice,
    /// and keep 3 once.
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize>;

    /// Strategy name for diagnostics.
    fn name(&self) -> &'static str;
}

pub use multinomial::MultinomialResampling;
pub use residual::ResidualResampling;
pub use stratified::StratifiedResampling;
pub use systematic::SystematicResampling;
