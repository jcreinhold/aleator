//! Convergence diagnostics for MCMC algorithms.

use super::InferenceError;
use super::errors::{ChainMismatchError, InvalidChainSampleError, InvalidValueError};
use tracing::{debug, info, warn};

/// Convergence diagnostics for MCMC chains.
///
/// These diagnostics help assess whether the MCMC chains have converged
/// to the target distribution and provide computational efficiency metrics.
#[derive(Debug, Clone)]
pub struct ChainDiagnostics {
    /// Gelman-Rubin convergence statistic (should be < 1.01).
    pub r_hat: f64,
    /// Effective sample size.
    pub ess: f64,
    /// Effective samples per second.
    pub ess_per_second: f64,
    /// Acceptance rate for proposals.
    pub acceptance_rate: f64,
    /// Number of divergent transitions (for HMC/NUTS).
    pub divergences: usize,
}

impl ChainDiagnostics {
    /// Creates new diagnostics from chain data.
    ///
    /// # Errors
    ///
    /// Returns an error if chains contain invalid data or insufficient samples.
    pub fn compute(chains: &[Vec<f64>]) -> Result<Self, InferenceError> {
        if chains.is_empty() {
            return Err(InferenceError::Diagnostics("No chains provided".into()));
        }

        let chain_len = chains
            .first()
            .ok_or_else(|| InferenceError::Diagnostics("No chains provided".into()))?
            .len();
        if chain_len < 10 {
            return Err(InferenceError::Diagnostics(
                "Insufficient samples for diagnostics (need at least 10)".into(),
            ));
        }

        // Verify all chains have same length
        for (i, chain) in chains.iter().enumerate() {
            if chain.len() != chain_len {
                return Err(InferenceError::ChainMismatch(ChainMismatchError {
                    chain_index: i,
                    chain_len: chain.len(),
                    expected_len: chain_len,
                }));
            }
        }

        // Check for invalid values
        for (i, chain) in chains.iter().enumerate() {
            for (j, &value) in chain.iter().enumerate() {
                if !value.is_finite() {
                    return Err(InferenceError::InvalidChainSample(InvalidChainSampleError {
                        chain: i,
                        sample: j,
                        value,
                    }));
                }
            }
        }

        // Compute R-hat (simplified version)
        let r_hat = Self::compute_r_hat(chains)?;

        // Compute effective sample size (simplified version)
        let ess = Self::compute_ess(chains)?;

        debug!(
            num_chains = chains.len(),
            chain_length = chain_len,
            r_hat = r_hat,
            ess = ess,
            "Computed chain diagnostics"
        );

        Ok(Self {
            r_hat,
            ess,
            ess_per_second: ess / 2.0, // Placeholder - would need timing info
            acceptance_rate: 0.4,      // Placeholder - would need proposal tracking
            divergences: 0,            // Placeholder - for HMC/NUTS
        })
    }

    /// Conservative convergence check.
    ///
    /// Returns `true` if R-hat < 1.01 and ESS > 400.
    pub fn is_converged(&self) -> bool {
        self.r_hat < 1.01 && self.ess > 400.0
    }

    /// Returns diagnostic warnings for common issues.
    pub fn warnings(&self) -> Vec<&'static str> {
        let mut warnings = Vec::new();

        if self.r_hat > 1.01 {
            warnings.push("High R-hat indicates poor convergence");
            warn!(r_hat = self.r_hat, "High R-hat detected (should be < 1.01)");
        }
        if self.ess < 400.0 {
            warnings.push("Low effective sample size");
            warn!(ess = self.ess, "Low effective sample size (should be > 400)");
        }
        if self.acceptance_rate < 0.2 {
            warnings.push("Low acceptance rate - consider smaller step size");
            warn!(
                acceptance_rate = self.acceptance_rate,
                "Low acceptance rate - consider smaller step size"
            );
        }
        if self.acceptance_rate > 0.7 {
            warnings.push("High acceptance rate - consider larger step size");
            warn!(
                acceptance_rate = self.acceptance_rate,
                "High acceptance rate - consider larger step size"
            );
        }
        if self.divergences > 0 {
            warnings.push("Divergent transitions detected");
            warn!(divergences = self.divergences, "Divergent transitions detected");
        }

        warnings
    }

    /// Validates that diagnostic values are mathematically sound.
    ///
    /// # Errors
    ///
    /// Returns an error if any diagnostic value is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if !self.r_hat.is_finite() || self.r_hat < 0.999 {
            return Err(InferenceError::InvalidValue(InvalidValueError {
                value: self.r_hat,
                constraint: "must be finite and >= 0.999",
            }));
        }

        if !self.ess.is_finite() || self.ess < 0.0 {
            return Err(InferenceError::InvalidValue(InvalidValueError {
                value: self.ess,
                constraint: "must be finite and non-negative",
            }));
        }

        if !self.acceptance_rate.is_finite() || self.acceptance_rate < 0.0 || self.acceptance_rate > 1.0 {
            return Err(InferenceError::InvalidValue(InvalidValueError {
                value: self.acceptance_rate,
                constraint: "must be in [0,1]",
            }));
        }

        Ok(())
    }

    /// Compute R-hat statistic (simplified version).
    fn compute_r_hat(chains: &[Vec<f64>]) -> Result<f64, InferenceError> {
        let n_chains = chains.len();
        let n_samples = chains
            .first()
            .ok_or_else(|| InferenceError::Diagnostics("No chains provided".into()))?
            .len();

        // R-hat is undefined for single chain - return 1.0 as a convention
        if n_chains < 2 {
            return Ok(1.0);
        }

        // Compute chain means
        let chain_means: Vec<f64> = chains
            .iter()
            .map(|chain| {
                let len = chain.len();
                if len == 0 {
                    0.0
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        chain.iter().sum::<f64>() / (len as f64)
                    }
                }
            })
            .collect();

        // Overall mean
        let overall_mean = if n_chains == 0 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            {
                chain_means.iter().sum::<f64>() / (n_chains as f64)
            }
        };

        // Between-chain variance
        #[allow(clippy::cast_precision_loss)]
        let b = (n_samples as f64)
            * chain_means
                .iter()
                .map(|&mean| (mean - overall_mean).powi(2))
                .sum::<f64>()
            / {
                #[allow(clippy::arithmetic_side_effects, clippy::cast_precision_loss)]
                {
                    (n_chains - 1) as f64
                }
            };

        // Within-chain variance
        #[allow(clippy::cast_precision_loss)]
        let w = chains
            .iter()
            .zip(&chain_means)
            .map(|(chain, &chain_mean)| {
                #[allow(clippy::arithmetic_side_effects, clippy::cast_precision_loss)]
                {
                    chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n_samples - 1) as f64
                }
            })
            .sum::<f64>()
            / n_chains as f64;

        // Handle case where within-chain variance is zero or very small
        if w <= f64::EPSILON {
            return Ok(1.0);
        }

        // Marginal posterior variance estimate
        #[allow(clippy::cast_precision_loss)]
        #[allow(clippy::arithmetic_side_effects, clippy::cast_precision_loss)]
        let var_plus = ((n_samples - 1) as f64).mul_add(w, b) / n_samples as f64;

        // R-hat
        let r_hat = (var_plus / w).sqrt();

        // Allow for slight numerical precision errors below 1.0
        // Random scan MCMC can produce R-hat slightly below 1.0 due to synchronized chains
        if !r_hat.is_finite() || r_hat < 0.95 {
            return Err(InferenceError::InvalidValue(InvalidValueError {
                value: r_hat,
                constraint: "must be finite and >= 0.95",
            }));
        }

        // Clamp to be at least 1.0 to handle numerical precision issues
        let r_hat = r_hat.max(1.0);

        if r_hat > 1.1 {
            info!(
                r_hat = r_hat,
                between_chain_var = b,
                within_chain_var = w,
                "Convergence check: chains have not converged"
            );
        }

        Ok(r_hat)
    }

    /// Compute effective sample size (simplified version).
    ///
    /// **Note**: This implementation uses a simplified calculation that divides
    /// total samples by R-hat. For more accurate ESS accounting for
    /// autocorrelation, users should employ external diagnostic tools
    /// or implement the full autocorrelation-based calculation:
    ///
    /// ```text
    /// ESS = N / (1 + 2 * sum(autocorrelations))
    /// ```
    ///
    /// The simplified version provides a reasonable approximation when
    /// R-hat is close to 1 and chains are well-mixed. However, it can
    /// overestimate ESS for poorly mixing chains or when autocorrelations
    /// are high.
    ///
    /// # Mathematical Background
    ///
    /// The true ESS accounts for autocorrelation within chains:
    /// - Autocorrelation at lag k: ρₖ = Corr(Xₜ, Xₜ₊ₖ)
    /// - Sum of autocorrelations: τ = 1 + 2∑ₖ₌₁^∞ ρₖ
    /// - True ESS = N / τ
    ///
    /// Our approximation assumes τ ≈ R-hat, which holds when:
    /// - Chains have converged (R-hat ≈ 1)
    /// - Within-chain autocorrelation is low
    /// - Between-chain variance is representative of total variance
    fn compute_ess(chains: &[Vec<f64>]) -> Result<f64, InferenceError> {
        // Simplified ESS computation - just return total samples divided by R-hat effect
        #[allow(clippy::arithmetic_side_effects)]
        let total_samples = chains.len() * chains.first().map_or(0, Vec::len);
        let r_hat = Self::compute_r_hat(chains)?;

        // Simple ESS approximation: ESS ≈ N / R-hat
        // This overestimates ESS when autocorrelations are high
        #[allow(clippy::cast_precision_loss)]
        let ess = total_samples as f64 / r_hat;

        Ok(ess.max(1.0)) // Ensure at least 1
    }
}

impl Default for ChainDiagnostics {
    fn default() -> Self {
        Self {
            r_hat: 1.0,
            ess: 0.0,
            ess_per_second: 0.0,
            acceptance_rate: 0.0,
            divergences: 0,
        }
    }
}
