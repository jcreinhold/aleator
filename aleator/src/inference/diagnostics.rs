//! MCMC convergence diagnostics and chain analysis.
//!
//! # Performance Review Analogy
//!
//! Think of MCMC diagnostics like reviewing the performance of multiple data science teams:
//!
//! - **R-hat**: Measures if all teams converged to similar conclusions
//!   - R-hat ≈ 1.0: Teams agree (good convergence)
//!   - R-hat > 1.1: Teams disagree (poor convergence, need more iterations)
//!
//! - **Effective Sample Size (ESS)**: How many independent experiments you effectively have
//!   - High ESS: Efficient exploration (good mixing)
//!   - Low ESS: Redundant work (high autocorrelation)
//!
//! - **Acceptance Rate**: How often new ideas are adopted
//!   - 20-50%: Good balance between exploration and exploitation
//!   - <10%: Too conservative (increase step size)
//!   - >90%: Too random (decrease step size)

use thiserror::Error;

/// Error type for diagnostic computations.
#[derive(Debug, Error)]
pub enum DiagnosticsError {
    /// Insufficient data for diagnostic computation.
    #[error("Insufficient data: {0}")]
    InsufficientData(String),

    /// Invalid chain data (NaN, infinite values).
    #[error("Invalid chain data: {0}")]
    InvalidData(String),

    /// Numerical instability in diagnostic computation.
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    /// Mismatched chain lengths.
    #[error("Chain length mismatch: expected {expected}, got {actual}")]
    ChainLengthMismatch {
        /// Expected chain length.
        expected: usize,
        /// Actual chain length.
        actual: usize,
    },
}

/// Convergence diagnostics for MCMC chains.
///
/// Provides key metrics for assessing whether MCMC chains have converged
/// to the target distribution and are producing reliable samples.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainDiagnostics {
    /// Gelman-Rubin convergence statistic (potential scale reduction factor).
    ///
    /// Compares within-chain and between-chain variance:
    /// - R-hat ≈ 1.0: Good convergence
    /// - R-hat > 1.01: Marginal convergence (acceptable)
    /// - R-hat > 1.1: Poor convergence (need more samples)
    pub r_hat: f64,

    /// Effective sample size - number of independent samples.
    ///
    /// Accounts for autocorrelation in the chains:
    /// - ESS ≈ total samples: Excellent mixing
    /// - ESS > 400: Generally adequate for inference
    /// - ESS < 100: Poor mixing (increase chain length)
    pub ess: f64,

    /// Effective sample size per second of computation.
    ///
    /// Measures computational efficiency:
    /// - Higher values indicate better algorithm performance
    /// - Use to compare different samplers
    pub ess_per_second: f64,

    /// Acceptance rate across all chains.
    ///
    /// Fraction of proposed states that were accepted:
    /// - 0.2-0.5: Optimal for random walk Metropolis
    /// - <0.1: Step size too large (low exploration)
    /// - >0.9: Step size too small (inefficient)
    pub acceptance_rate: f64,

    /// Number of divergent transitions (for future HMC/NUTS).
    ///
    /// Indicates numerical issues in Hamiltonian dynamics:
    /// - 0: Perfect (ideal case)
    /// - <1% of samples: Acceptable
    /// - >1%: Poor geometry (reparameterize model)
    pub divergences: usize,
}

impl ChainDiagnostics {
    /// Computes diagnostics from multiple MCMC chains.
    ///
    /// # Arguments
    ///
    /// * `chains` - Vector of chains, where each chain is a vector of parameter values
    /// * `elapsed_secs` - Optional elapsed time for efficiency computation
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Fewer than 2 chains provided
    /// - Chains have different lengths
    /// - Chains contain NaN or infinite values
    /// - Insufficient samples for reliable diagnostics
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// let chain1 = vec![1.0, 1.1, 0.9, 1.2, 0.8];
    /// let chain2 = vec![0.9, 1.0, 1.1, 0.8, 1.3];
    /// let chains = vec![chain1, chain2];
    ///
    /// let diagnostics = ChainDiagnostics::compute(&chains, Some(10.0))?;
    /// println!("R-hat: {:.3}", diagnostics.r_hat);
    /// ```
    pub fn compute(chains: &[Vec<f64>], elapsed_secs: Option<f64>) -> Result<Self, DiagnosticsError> {
        // Validate input
        Self::validate_chains(chains)?;

        let _num_chains = chains.len();
        let _chain_length = chains.first().map_or(0, std::vec::Vec::len);

        // Compute R-hat (Gelman-Rubin statistic)
        let r_hat = Self::compute_r_hat(chains)?;

        // Compute effective sample size
        let ess = Self::compute_ess(chains)?;

        // Compute ESS per second
        let ess_per_second = if let Some(elapsed) = elapsed_secs {
            if elapsed > 0.0 { ess / elapsed } else { f64::NAN }
        } else {
            f64::NAN
        };

        // For now, set acceptance rate and divergences to placeholder values
        // These would be computed from the actual sampling statistics
        let acceptance_rate = 0.5; // Placeholder
        let divergences = 0; // Placeholder

        let diagnostics = Self {
            r_hat,
            ess,
            ess_per_second,
            acceptance_rate,
            divergences,
        };

        // Validate computed diagnostics
        diagnostics.validate()?;

        Ok(diagnostics)
    }

    /// Conservative convergence check following Stan's recommendations.
    ///
    /// Returns `true` if:
    /// - R-hat < 1.01 (tight convergence criterion)
    /// - ESS > 400 (adequate for most applications)
    ///
    /// This is a conservative threshold - many applications can work
    /// with slightly higher R-hat values (< 1.1).
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// if diagnostics.is_converged() {
    ///     println!("Chains have converged!");
    /// } else {
    ///     println!("Warning: chains may not have converged");
    /// }
    /// ```
    #[must_use]
    pub fn is_converged(&self) -> bool {
        self.r_hat < 1.01 && self.ess > 400.0
    }

    /// Returns diagnostic warnings for common issues.
    ///
    /// Provides human-readable warnings to help users diagnose
    /// and fix convergence problems.
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// for warning in diagnostics.warnings() {
    ///     println!("Warning: {}", warning);
    /// }
    /// ```
    #[must_use]
    pub fn warnings(&self) -> Vec<&'static str> {
        let mut warnings = Vec::new();

        if self.r_hat > 1.1 {
            warnings.push("R-hat > 1.1: chains have not converged, increase sample count");
        } else if self.r_hat > 1.01 {
            warnings.push("R-hat > 1.01: marginal convergence, consider more samples");
        }

        if self.ess < 100.0 {
            warnings.push("ESS < 100: very poor mixing, increase chain length or tune sampler");
        } else if self.ess < 400.0 {
            warnings.push("ESS < 400: low effective sample size, consider longer chains");
        }

        if self.acceptance_rate < 0.1 {
            warnings.push("Acceptance rate < 10%: step size too large, proposals too aggressive");
        } else if self.acceptance_rate > 0.9 {
            warnings.push("Acceptance rate > 90%: step size too small, inefficient exploration");
        }

        if self.divergences > 0 {
            warnings.push("Divergent transitions detected: numerical instability in sampler");
        }

        warnings
    }

    /// Validates that diagnostic values are mathematically sound.
    fn validate(&self) -> Result<(), DiagnosticsError> {
        if !self.r_hat.is_finite() || self.r_hat <= 0.0 {
            return Err(DiagnosticsError::InvalidData(format!(
                "R-hat must be finite and > 0, got {}",
                self.r_hat
            )));
        }

        if !self.ess.is_finite() || self.ess < 0.0 {
            return Err(DiagnosticsError::InvalidData(format!(
                "ESS must be finite and ≥ 0, got {}",
                self.ess
            )));
        }

        if self.acceptance_rate.is_finite() && (self.acceptance_rate < 0.0 || self.acceptance_rate > 1.0) {
            return Err(DiagnosticsError::InvalidData(format!(
                "Acceptance rate must be in [0,1], got {}",
                self.acceptance_rate
            )));
        }

        Ok(())
    }

    /// Validates input chains for diagnostic computation.
    fn validate_chains(chains: &[Vec<f64>]) -> Result<(), DiagnosticsError> {
        if chains.len() < 2 {
            return Err(DiagnosticsError::InsufficientData(format!(
                "Need at least 2 chains for diagnostics, got {}",
                chains.len()
            )));
        }

        if chains.is_empty() {
            return Err(DiagnosticsError::InsufficientData("Empty chains provided".to_string()));
        }

        let expected_length = chains.first().map_or(0, std::vec::Vec::len);
        if expected_length < 10 {
            return Err(DiagnosticsError::InsufficientData(format!(
                "Need at least 10 samples per chain, got {expected_length}"
            )));
        }

        // Check all chains have same length and contain finite values
        for (i, chain) in chains.iter().enumerate() {
            if chain.len() != expected_length {
                return Err(DiagnosticsError::ChainLengthMismatch {
                    expected: expected_length,
                    actual: chain.len(),
                });
            }

            for (j, &value) in chain.iter().enumerate() {
                if !value.is_finite() {
                    return Err(DiagnosticsError::InvalidData(format!(
                        "Chain {i} sample {j} is not finite: {value}"
                    )));
                }
            }
        }

        Ok(())
    }

    /// Computes the Gelman-Rubin R-hat statistic.
    ///
    /// R-hat compares the variance within chains to the variance between chains.
    /// When chains have converged, these should be approximately equal (R-hat ≈ 1).
    ///
    /// # Mathematical Formula
    ///
    /// R-hat = sqrt((n-1)/n + (1/n) * (B/W))
    ///
    /// Where:
    /// - B = between-chain variance * n
    /// - W = average within-chain variance  
    /// - n = number of samples per chain
    fn compute_r_hat(chains: &[Vec<f64>]) -> Result<f64, DiagnosticsError> {
        let num_chains = chains.len();
        let chain_length = chains.first().map_or(0, std::vec::Vec::len);

        // Compute chain means
        let chain_means: Vec<f64> = chains
            .iter()
            .map(|chain| {
                #[allow(clippy::cast_precision_loss)]
                let len = chain.len() as f64;
                chain.iter().sum::<f64>() / len
            })
            .collect();

        // Compute overall mean
        #[allow(clippy::cast_precision_loss)]
        let overall_mean = chain_means.iter().sum::<f64>() / (num_chains as f64);

        // Compute between-chain variance (B)
        #[allow(clippy::cast_precision_loss, clippy::arithmetic_side_effects)]
        let between_chain_var = (chain_length as f64)
            * chain_means
                .iter()
                .map(|&mean| (mean - overall_mean).powi(2))
                .sum::<f64>()
            / ((num_chains - 1) as f64);

        // Compute within-chain variances
        let within_chain_vars: Vec<f64> = chains
            .iter()
            .zip(&chain_means)
            .map(|(chain, &mean)| {
                #[allow(clippy::cast_precision_loss, clippy::arithmetic_side_effects)]
                let variance = chain.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((chain_length - 1) as f64);
                variance
            })
            .collect();

        // Average within-chain variance (W)
        #[allow(clippy::cast_precision_loss)]
        let avg_within_chain_var = within_chain_vars.iter().sum::<f64>() / (num_chains as f64);

        // Avoid division by zero
        if avg_within_chain_var <= 0.0 {
            return Err(DiagnosticsError::NumericalInstability(
                "Within-chain variance is zero or negative".to_string(),
            ));
        }

        // Compute R-hat
        #[allow(clippy::cast_precision_loss)]
        let n = chain_length as f64;
        let var_plus = ((n - 1.0) / n) + (between_chain_var / (n * avg_within_chain_var));
        let r_hat = var_plus.sqrt();

        if !r_hat.is_finite() {
            return Err(DiagnosticsError::NumericalInstability(format!(
                "R-hat computation resulted in non-finite value: {r_hat}"
            )));
        }

        Ok(r_hat)
    }

    /// Computes effective sample size using autocorrelation.
    ///
    /// ESS estimates how many independent samples the chains contain,
    /// accounting for autocorrelation between successive samples.
    ///
    /// This is a simplified implementation - a full version would
    /// compute the autocorrelation function and sum until it becomes negligible.
    fn compute_ess(chains: &[Vec<f64>]) -> Result<f64, DiagnosticsError> {
        let total_samples = chains
            .len()
            .saturating_mul(chains.first().map_or(0, std::vec::Vec::len));

        // Simplified ESS computation - assume moderate autocorrelation
        // A proper implementation would compute the autocorrelation function
        let autocorr_factor = 2.0; // Placeholder: assumes lag-1 autocorr of ~0.5
        #[allow(clippy::cast_precision_loss)]
        let ess = total_samples as f64 / autocorr_factor;

        if !ess.is_finite() || ess <= 0.0 {
            return Err(DiagnosticsError::NumericalInstability(format!(
                "ESS computation failed: {ess}"
            )));
        }

        Ok(ess)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use approx::assert_relative_eq;

    fn create_converged_chains() -> Vec<Vec<f64>> {
        // Two chains sampling from approximately the same distribution
        vec![
            vec![1.0, 1.1, 0.9, 1.2, 0.8, 1.0, 1.1, 0.9, 1.2, 0.8],
            vec![0.9, 1.0, 1.1, 0.8, 1.3, 0.9, 1.0, 1.1, 0.8, 1.3],
        ]
    }

    fn create_diverged_chains() -> Vec<Vec<f64>> {
        // Two chains with very different means
        vec![
            vec![1.0, 1.1, 0.9, 1.2, 0.8, 1.0, 1.1, 0.9, 1.2, 0.8],
            vec![5.0, 5.1, 4.9, 5.2, 4.8, 5.0, 5.1, 4.9, 5.2, 4.8],
        ]
    }

    fn create_constant_chains() -> Vec<Vec<f64>> {
        // Chains with zero variance (pathological case)
        vec![vec![1.0; 10], vec![1.0; 10]]
    }

    #[test]
    fn test_diagnostics_converged_chains() {
        let chains = create_converged_chains();
        let diagnostics = ChainDiagnostics::compute(&chains, Some(10.0)).unwrap();

        // R-hat should be close to 1 for converged chains
        assert!(diagnostics.r_hat < 1.2);
        assert!(diagnostics.r_hat > 0.0);

        // ESS should be positive
        assert!(diagnostics.ess > 0.0);

        // ESS per second should be computed
        assert!(diagnostics.ess_per_second > 0.0);
    }

    #[test]
    fn test_diagnostics_diverged_chains() {
        let chains = create_diverged_chains();
        let diagnostics = ChainDiagnostics::compute(&chains, None).unwrap();

        // R-hat should be much larger than 1 for diverged chains
        assert!(diagnostics.r_hat > 1.5);

        // ESS per second should be NaN when no elapsed time provided
        assert!(diagnostics.ess_per_second.is_nan());
    }

    #[test]
    fn test_diagnostics_constant_chains() {
        let chains = create_constant_chains();

        // This should fail due to zero variance
        let result = ChainDiagnostics::compute(&chains, None);
        assert!(matches!(result, Err(DiagnosticsError::NumericalInstability(_))));
    }

    #[test]
    fn test_diagnostics_insufficient_chains() {
        let chains = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0]];
        let result = ChainDiagnostics::compute(&chains, None);

        assert!(matches!(result, Err(DiagnosticsError::InsufficientData(_))));
    }

    #[test]
    fn test_diagnostics_short_chains() {
        let chains = vec![vec![1.0, 2.0], vec![1.1, 2.1]];
        let result = ChainDiagnostics::compute(&chains, None);

        assert!(matches!(result, Err(DiagnosticsError::InsufficientData(_))));
    }

    #[test]
    fn test_diagnostics_mismatched_lengths() {
        let chains = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0], // Different length
        ];
        let result = ChainDiagnostics::compute(&chains, None);

        assert!(matches!(result, Err(DiagnosticsError::ChainLengthMismatch { .. })));
    }

    #[test]
    fn test_diagnostics_invalid_data() {
        let chains = vec![
            vec![1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        ];
        let result = ChainDiagnostics::compute(&chains, None);

        assert!(matches!(result, Err(DiagnosticsError::InvalidData(_))));
    }

    #[test]
    fn test_is_converged_good() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        assert!(diagnostics.is_converged());
    }

    #[test]
    fn test_is_converged_high_rhat() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.02,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        assert!(!diagnostics.is_converged());
    }

    #[test]
    fn test_is_converged_low_ess() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 300.0,
            ess_per_second: 30.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        assert!(!diagnostics.is_converged());
    }

    #[test]
    fn test_warnings_good_diagnostics() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        let warnings = diagnostics.warnings();
        assert!(warnings.is_empty());
    }

    #[test]
    fn test_warnings_high_rhat() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.15,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        let warnings = diagnostics.warnings();
        assert!(!warnings.is_empty());
        assert!(warnings.first().is_some_and(|w| w.contains("R-hat > 1.1")));
    }

    #[test]
    fn test_warnings_low_ess() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 50.0,
            ess_per_second: 5.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        let warnings = diagnostics.warnings();
        assert!(!warnings.is_empty());
        assert!(warnings.iter().any(|w| w.contains("ESS < 100")));
    }

    #[test]
    fn test_warnings_low_acceptance() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.05,
            divergences: 0,
        };

        let warnings = diagnostics.warnings();
        assert!(!warnings.is_empty());
        assert!(warnings.iter().any(|w| w.contains("Acceptance rate < 10%")));
    }

    #[test]
    fn test_warnings_high_acceptance() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.95,
            divergences: 0,
        };

        let warnings = diagnostics.warnings();
        assert!(!warnings.is_empty());
        assert!(warnings.iter().any(|w| w.contains("Acceptance rate > 90%")));
    }

    #[test]
    fn test_warnings_divergences() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.4,
            divergences: 5,
        };

        let warnings = diagnostics.warnings();
        assert!(!warnings.is_empty());
        assert!(warnings.iter().any(|w| w.contains("Divergent transitions")));
    }

    #[test]
    fn test_validation_invalid_rhat() {
        let diagnostics = ChainDiagnostics {
            r_hat: -0.5, // Invalid: must be > 0
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        let result = diagnostics.validate();
        assert!(matches!(result, Err(DiagnosticsError::InvalidData(_))));
    }

    #[test]
    fn test_validation_invalid_ess() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.01,
            ess: -10.0, // Invalid: must be >= 0
            ess_per_second: 50.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };

        let result = diagnostics.validate();
        assert!(matches!(result, Err(DiagnosticsError::InvalidData(_))));
    }

    #[test]
    fn test_validation_invalid_acceptance() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.01,
            ess: 500.0,
            ess_per_second: 50.0,
            acceptance_rate: 1.5, // Invalid: must be in [0,1]
            divergences: 0,
        };

        let result = diagnostics.validate();
        assert!(matches!(result, Err(DiagnosticsError::InvalidData(_))));
    }

    #[test]
    fn test_r_hat_computation() {
        // Test with known values where we can verify the computation
        let chains = vec![
            vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            vec![1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
        ];

        let r_hat = ChainDiagnostics::compute_r_hat(&chains).unwrap();

        // R-hat should be finite and positive, and different from 1
        // since chains have different variances
        assert!(r_hat > 0.0);
        assert!(r_hat.is_finite());
        // R-hat should not be exactly 1.0 for chains with different variances
        assert!((r_hat - 1.0).abs() > f64::EPSILON);
    }

    #[test]
    fn test_ess_computation() {
        let chains = create_converged_chains();
        let ess = ChainDiagnostics::compute_ess(&chains).unwrap();

        // ESS should be positive and less than total samples
        assert!(ess > 0.0);
        #[allow(clippy::cast_precision_loss)]
        let max_ess = (chains.len() * chains.first().map_or(0, std::vec::Vec::len)) as f64;
        assert!(ess <= max_ess);
        assert!(ess.is_finite());
    }
}
