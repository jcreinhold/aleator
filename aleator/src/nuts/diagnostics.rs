//! Advanced diagnostics and monitoring for NUTS sampling.
//!
//! This module provides comprehensive diagnostics for assessing NUTS sampling quality,
//! including automatic warning detection and detailed performance metrics.

use crate::metropolis_hastings::linalg::ParameterVector;
use crate::nuts::error::NutsResult;
use crate::nuts::sampler::NutsSampleInfo;

/// Comprehensive sampling diagnostics with automated quality checks.
///
/// This extends the basic `NutsDiagnostics` with advanced monitoring capabilities
/// including R-hat estimation, effective sample size, and automated warning detection.
#[derive(Clone, Debug)]
pub struct SamplingMonitor {
    /// Basic NUTS diagnostics
    pub basic_diagnostics: super::sampler::NutsDiagnostics,
    /// Per-parameter R-hat statistics (requires multiple chains)
    pub rhat_stats: Option<Vec<f64>>,
    /// Per-parameter effective sample sizes
    pub effective_sample_sizes: Option<Vec<f64>>,
    /// Energy transition statistics
    pub energy_transitions: EnergyTransitionStats,
    /// Tree depth statistics
    pub tree_stats: TreeDepthStatistics,
    /// Step size adaptation history
    pub step_size_history: Vec<f64>,
    /// Acceptance rate history for monitoring adaptation
    pub acceptance_history: Vec<f64>,
    /// Automated quality warnings
    pub warnings: Vec<QualityWarning>,
}

/// Energy transition statistics for E-BFMI calculation.
#[derive(Clone, Debug)]
pub struct EnergyTransitionStats {
    /// Energy differences between consecutive samples
    pub energy_transitions: Vec<f64>,
    /// True E-BFMI value (not simplified)
    pub e_bfmi: f64,
    /// Energy autocorrelation at lag 1
    pub energy_autocorr: f64,
    /// Maximum energy deviation
    pub max_energy_error: f64,
}

/// Tree depth statistics for efficiency monitoring.
#[derive(Clone, Debug)]
pub struct TreeDepthStatistics {
    /// Histogram of tree depths
    pub depth_histogram: Vec<usize>,
    /// Fraction of samples at each depth
    pub depth_fractions: Vec<f64>,
    /// Maximum depth reached
    pub max_depth_reached: usize,
    /// Median tree depth
    pub median_depth: f64,
    /// Tree depth autocorrelation
    pub depth_autocorr: f64,
}

/// Automated quality warnings.
#[derive(Clone, Debug, PartialEq)]
pub enum QualityWarning {
    /// Low E-BFMI indicates poor exploration of energy levels
    LowEBFMI {
        /// E-BFMI value
        value: f64,
        /// Threshold value
        threshold: f64,
    },
    /// High fraction of divergent transitions
    HighDivergenceRate {
        /// Divergence rate
        rate: f64,
        /// Threshold value
        threshold: f64,
    },
    /// Too many iterations hitting max tree depth
    ExcessiveMaxTreeDepth {
        /// Fraction at max depth
        fraction: f64,
        /// Threshold value
        threshold: f64,
    },
    /// Low acceptance rate
    LowAcceptanceRate {
        /// Acceptance rate
        rate: f64,
        /// Threshold value
        threshold: f64,
    },
    /// High acceptance rate (step size may be too small)
    HighAcceptanceRate {
        /// Acceptance rate
        rate: f64,
        /// Threshold value
        threshold: f64,
    },
    /// High R-hat values indicate poor convergence
    HighRhat {
        /// Maximum R-hat value
        max_rhat: f64,
        /// Threshold value
        threshold: f64,
        /// Parameter index
        param_index: usize,
    },
    /// Low effective sample size
    LowEffectiveSampleSize {
        /// Minimum ESS value
        min_ess: f64,
        /// Threshold value
        threshold: f64,
        /// Parameter index
        param_index: usize,
    },
    /// Step size collapsed to very small value
    StepSizeCollapse {
        /// Final step size
        final_step_size: f64,
        /// Threshold value
        threshold: f64,
    },
}

impl SamplingMonitor {
    /// Create monitor from sample information.
    ///
    /// # Arguments
    /// * `sample_info` - Information about each NUTS iteration
    /// * `samples` - Parameter samples for ESS calculation
    /// * `warmup_info` - Optional warmup sample info for adaptation monitoring
    ///
    /// # Returns
    /// Comprehensive sampling monitor with all diagnostics.
    pub fn from_sampling_results(
        sample_info: &[NutsSampleInfo],
        samples: &[ParameterVector],
        warmup_info: Option<&[NutsSampleInfo]>,
    ) -> Self {
        let basic_diagnostics = super::sampler::NutsDiagnostics::from_sample_info(sample_info);
        let energy_transitions = Self::compute_energy_transitions(sample_info);
        let tree_stats = Self::compute_tree_statistics(sample_info);

        let (step_size_history, acceptance_history) = if let Some(warmup) = warmup_info {
            Self::extract_adaptation_history(warmup, sample_info)
        } else {
            (vec![], vec![])
        };

        let effective_sample_sizes = if samples.is_empty() {
            None
        } else {
            Some(Self::compute_effective_sample_sizes(samples))
        };

        let warnings = Self::detect_warnings(
            &basic_diagnostics,
            &energy_transitions,
            &tree_stats,
            &step_size_history,
            effective_sample_sizes.as_deref(),
        );

        Self {
            basic_diagnostics,
            rhat_stats: None, // Requires multiple chains
            effective_sample_sizes,
            energy_transitions,
            tree_stats,
            step_size_history,
            acceptance_history,
            warnings,
        }
    }

    /// Compute energy transition statistics.
    fn compute_energy_transitions(sample_info: &[NutsSampleInfo]) -> EnergyTransitionStats {
        if sample_info.len() < 2 {
            return EnergyTransitionStats {
                energy_transitions: vec![],
                e_bfmi: 0.0,
                energy_autocorr: 0.0,
                max_energy_error: 0.0,
            };
        }

        let energies: Vec<f64> = sample_info.iter().map(|info| info.energy).collect();
        let mut transitions = Vec::with_capacity(energies.len().saturating_sub(1));

        for i in 1..energies.len() {
            if let (Some(&prev), Some(&curr)) = (energies.get(i.saturating_sub(1)), energies.get(i)) {
                transitions.push(curr - prev);
            }
        }

        // Compute E-BFMI = Var(E_{t+1} - E_t) / Var(E)
        let energy_mean = energies.iter().sum::<f64>() / energies.len() as f64;
        let energy_var = energies.iter().map(|&e| (e - energy_mean).powi(2)).sum::<f64>() / energies.len() as f64;

        let transition_var = if transitions.is_empty() {
            0.0
        } else {
            let trans_mean = transitions.iter().sum::<f64>() / transitions.len() as f64;
            transitions.iter().map(|&t| (t - trans_mean).powi(2)).sum::<f64>() / transitions.len() as f64
        };

        let e_bfmi = if energy_var > 0.0 {
            transition_var / energy_var
        } else {
            0.0
        };

        // Compute autocorrelation at lag 1
        let energy_autocorr = Self::compute_autocorrelation(&energies, 1);

        let max_energy_error = transitions.iter().map(|t| t.abs()).fold(0.0, f64::max);

        EnergyTransitionStats {
            energy_transitions: transitions,
            e_bfmi,
            energy_autocorr,
            max_energy_error,
        }
    }

    /// Compute tree depth statistics.
    fn compute_tree_statistics(sample_info: &[NutsSampleInfo]) -> TreeDepthStatistics {
        if sample_info.is_empty() {
            return TreeDepthStatistics {
                depth_histogram: vec![],
                depth_fractions: vec![],
                max_depth_reached: 0,
                median_depth: 0.0,
                depth_autocorr: 0.0,
            };
        }

        let depths: Vec<usize> = sample_info.iter().map(|info| info.tree_depth).collect();
        let max_depth = depths.iter().copied().max().unwrap_or(0);

        // Build histogram
        let mut histogram = vec![0usize; max_depth.saturating_add(1)];
        for &depth in &depths {
            if let Some(count) = histogram.get_mut(depth) {
                *count = count.saturating_add(1);
            }
        }

        let n_samples = depths.len() as f64;
        let depth_fractions: Vec<f64> = histogram.iter().map(|&count| count as f64 / n_samples).collect();

        // Compute median depth
        let mut sorted_depths = depths.clone();
        sorted_depths.sort_unstable();
        let median_depth = if sorted_depths.len() % 2 == 0 {
            let mid = sorted_depths.len() / 2;
            if let (Some(&a), Some(&b)) = (sorted_depths.get(mid.saturating_sub(1)), sorted_depths.get(mid)) {
                (a.saturating_add(b)) as f64 / 2.0
            } else {
                0.0
            }
        } else if let Some(&med) = sorted_depths.get(sorted_depths.len() / 2) {
            med as f64
        } else {
            0.0
        };

        // Compute autocorrelation
        let depths_f64: Vec<f64> = depths.iter().map(|&d| d as f64).collect();
        let depth_autocorr = Self::compute_autocorrelation(&depths_f64, 1);

        TreeDepthStatistics {
            depth_histogram: histogram,
            depth_fractions,
            max_depth_reached: max_depth,
            median_depth,
            depth_autocorr,
        }
    }

    /// Extract adaptation history from warmup.
    fn extract_adaptation_history(
        warmup_info: &[NutsSampleInfo],
        sample_info: &[NutsSampleInfo],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut step_sizes = Vec::with_capacity(warmup_info.len().saturating_add(sample_info.len()));
        let mut accept_rates = Vec::with_capacity(warmup_info.len().saturating_add(sample_info.len()));

        for info in warmup_info {
            step_sizes.push(info.step_size);
            accept_rates.push(info.accept_stat);
        }
        for info in sample_info {
            step_sizes.push(info.step_size);
            accept_rates.push(info.accept_stat);
        }

        (step_sizes, accept_rates)
    }

    /// Compute effective sample sizes for each parameter.
    fn compute_effective_sample_sizes(samples: &[ParameterVector]) -> Vec<f64> {
        if samples.is_empty() {
            return vec![];
        }

        let n_params = samples.first().map_or(0, ParameterVector::dim);
        let mut ess_values = Vec::with_capacity(n_params);

        for param_idx in 0..n_params {
            let param_samples: Vec<f64> = samples.iter().filter_map(|s| s.get(param_idx).copied()).collect();

            let ess = Self::compute_ess_for_parameter(&param_samples);
            ess_values.push(ess);
        }

        ess_values
    }

    /// Compute ESS for single parameter using autocorrelation method.
    fn compute_ess_for_parameter(samples: &[f64]) -> f64 {
        if samples.len() < 4 {
            return samples.len() as f64;
        }

        let n = samples.len() as f64;
        let mut sum_autocorr = 1.0; // lag 0

        // Compute autocorrelations until they become negligible
        for lag in 1..samples.len() / 4 {
            let autocorr = Self::compute_autocorrelation(samples, lag);

            // Sokal's adaptive truncation
            if autocorr < 0.05 && lag > 5 {
                break;
            }

            sum_autocorr += 2.0 * autocorr;
        }

        n / sum_autocorr.max(1.0)
    }

    /// Compute autocorrelation at given lag.
    fn compute_autocorrelation(samples: &[f64], lag: usize) -> f64 {
        if samples.len() <= lag {
            return 0.0;
        }

        let n = samples.len();
        let mean = samples.iter().sum::<f64>() / n as f64;

        let mut cov = 0.0;
        let mut var = 0.0;

        for i in 0..n.saturating_sub(lag) {
            if let (Some(&x1), Some(&x2)) = (samples.get(i), samples.get(i.saturating_add(lag))) {
                cov += (x1 - mean) * (x2 - mean);
            }
        }

        for &x in samples {
            var += (x - mean).powi(2);
        }

        if var > 0.0 { cov / var } else { 0.0 }
    }

    /// Detect quality warnings.
    fn detect_warnings(
        basic: &super::sampler::NutsDiagnostics,
        energy: &EnergyTransitionStats,
        tree: &TreeDepthStatistics,
        step_sizes: &[f64],
        ess: Option<&[f64]>,
    ) -> Vec<QualityWarning> {
        let mut warnings = Vec::new();

        // E-BFMI check
        if energy.e_bfmi < 0.3 {
            warnings.push(QualityWarning::LowEBFMI {
                value: energy.e_bfmi,
                threshold: 0.3,
            });
        }

        // Divergence check
        let n_samples = step_sizes.len().max(1);
        let divergence_rate = basic.n_divergent as f64 / n_samples as f64;
        if divergence_rate > 0.01 {
            warnings.push(QualityWarning::HighDivergenceRate {
                rate: divergence_rate,
                threshold: 0.01,
            });
        }

        // Max tree depth check
        if let Some(&deepest_fraction) = tree.depth_fractions.last() {
            if deepest_fraction > 0.2 {
                warnings.push(QualityWarning::ExcessiveMaxTreeDepth {
                    fraction: deepest_fraction,
                    threshold: 0.2,
                });
            }
        }

        // Acceptance rate checks
        if basic.mean_accept_stat < 0.6 {
            warnings.push(QualityWarning::LowAcceptanceRate {
                rate: basic.mean_accept_stat,
                threshold: 0.6,
            });
        } else if basic.mean_accept_stat > 0.9 {
            warnings.push(QualityWarning::HighAcceptanceRate {
                rate: basic.mean_accept_stat,
                threshold: 0.9,
            });
        }

        // Step size collapse check
        if let Some(&final_step) = step_sizes.last() {
            if final_step < 1e-10 {
                warnings.push(QualityWarning::StepSizeCollapse {
                    final_step_size: final_step,
                    threshold: 1e-10,
                });
            }
        }

        // ESS check
        if let Some(ess_values) = ess {
            for (idx, &ess_val) in ess_values.iter().enumerate() {
                if ess_val < 100.0 {
                    warnings.push(QualityWarning::LowEffectiveSampleSize {
                        min_ess: ess_val,
                        threshold: 100.0,
                        param_index: idx,
                    });
                }
            }
        }

        warnings
    }

    /// Generate comprehensive diagnostic report.
    pub fn report(&self) -> String {
        use std::fmt::Write;

        let mut report = String::from("=== NUTS Sampling Diagnostics ===\n\n");

        // Basic diagnostics
        report.push_str(&self.basic_diagnostics.report());
        report.push_str("\n\n");

        // Energy diagnostics
        report.push_str("Energy Diagnostics:\n");
        let _ = writeln!(report, "  E-BFMI: {:.3}", self.energy_transitions.e_bfmi);
        let _ = writeln!(
            report,
            "  Energy autocorrelation: {:.3}",
            self.energy_transitions.energy_autocorr
        );
        let _ = writeln!(
            report,
            "  Max energy error: {:.2}",
            self.energy_transitions.max_energy_error
        );
        report.push('\n');

        // Tree statistics
        report.push_str("Tree Depth Statistics:\n");
        let _ = writeln!(report, "  Median depth: {:.1}", self.tree_stats.median_depth);
        let _ = writeln!(report, "  Max depth reached: {}", self.tree_stats.max_depth_reached);
        let _ = writeln!(report, "  Depth autocorrelation: {:.3}", self.tree_stats.depth_autocorr);
        report.push('\n');

        // Effective sample sizes
        if let Some(ref ess) = self.effective_sample_sizes {
            report.push_str("Effective Sample Sizes:\n");
            for (i, &ess_val) in ess.iter().enumerate() {
                let _ = writeln!(report, "  Parameter {i}: {ess_val:.1}");
            }
            report.push('\n');
        }

        // Warnings
        if self.warnings.is_empty() {
            report.push_str("✓ No quality warnings detected\n");
        } else {
            report.push_str("⚠️  Quality Warnings:\n");
            for warning in &self.warnings {
                let _ = writeln!(report, "  - {}", Self::format_warning(warning));
            }
        }

        report
    }

    /// Format warning message.
    fn format_warning(warning: &QualityWarning) -> String {
        match warning {
            QualityWarning::LowEBFMI { value, threshold } => {
                format!("Low E-BFMI ({value:.3}) indicates poor exploration. Should be > {threshold}")
            }
            QualityWarning::HighDivergenceRate { rate, threshold } => {
                format!("High divergence rate ({rate:.3}). Should be < {threshold}")
            }
            QualityWarning::ExcessiveMaxTreeDepth { fraction, threshold } => {
                format!(
                    "{:.1}% of iterations hit max tree depth. Should be < {:.1}%",
                    fraction * 100.0,
                    threshold * 100.0
                )
            }
            QualityWarning::LowAcceptanceRate { rate, threshold } => {
                format!("Low acceptance rate ({rate:.3}). Should be > {threshold}")
            }
            QualityWarning::HighAcceptanceRate { rate, threshold } => {
                format!("High acceptance rate ({rate:.3}). Should be < {threshold}")
            }
            QualityWarning::HighRhat {
                max_rhat,
                threshold,
                param_index,
            } => {
                format!("High R-hat ({max_rhat:.3}) for parameter {param_index}. Should be < {threshold}")
            }
            QualityWarning::LowEffectiveSampleSize {
                min_ess,
                threshold,
                param_index,
            } => {
                format!("Low ESS ({min_ess:.1}) for parameter {param_index}. Should be > {threshold}")
            }
            QualityWarning::StepSizeCollapse {
                final_step_size,
                threshold,
            } => {
                format!("Step size collapsed to {final_step_size:.2e}. Should be > {threshold:.2e}")
            }
        }
    }
}

/// Multi-chain convergence diagnostics.
///
/// Provides R-hat and multi-chain ESS calculations for assessing
/// convergence across multiple independent NUTS chains.
#[derive(Clone, Debug)]
pub struct MultiChainDiagnostics {
    /// Per-parameter R-hat values
    pub rhat_values: Vec<f64>,
    /// Per-parameter multi-chain ESS
    pub multichain_ess: Vec<f64>,
    /// Between-chain variance
    pub between_chain_variance: Vec<f64>,
    /// Within-chain variance
    pub within_chain_variance: Vec<f64>,
    /// Number of chains
    pub n_chains: usize,
}

impl MultiChainDiagnostics {
    /// Compute multi-chain diagnostics.
    ///
    /// # Arguments
    /// * `chains` - Vector of chains, each containing parameter samples
    ///
    /// # Returns
    /// Multi-chain convergence diagnostics.
    ///
    /// # Errors
    /// Returns error if chains are empty or have inconsistent dimensions.
    pub fn from_chains(chains: &[Vec<ParameterVector>]) -> NutsResult<Self> {
        if chains.is_empty() || chains.first().is_some_and(Vec::is_empty) {
            return Ok(Self {
                rhat_values: vec![],
                multichain_ess: vec![],
                between_chain_variance: vec![],
                within_chain_variance: vec![],
                n_chains: 0,
            });
        }

        let n_chains = chains.len();
        let n_params = chains.first().and_then(|c| c.first()).map_or(0, ParameterVector::dim);

        let mut rhat_values = Vec::with_capacity(n_params);
        let mut multichain_ess = Vec::with_capacity(n_params);
        let mut between_variance = Vec::with_capacity(n_params);
        let mut within_variance = Vec::with_capacity(n_params);

        for param_idx in 0..n_params {
            // Extract parameter across all chains
            let param_chains: Vec<Vec<f64>> = chains
                .iter()
                .map(|chain| {
                    chain
                        .iter()
                        .filter_map(|sample| sample.get(param_idx).copied())
                        .collect()
                })
                .collect();

            let (rhat, between, within) = Self::compute_rhat(&param_chains);
            let ess = Self::compute_multichain_ess(&param_chains);

            rhat_values.push(rhat);
            multichain_ess.push(ess);
            between_variance.push(between);
            within_variance.push(within);
        }

        Ok(Self {
            rhat_values,
            multichain_ess,
            between_chain_variance: between_variance,
            within_chain_variance: within_variance,
            n_chains,
        })
    }

    /// Compute R-hat (potential scale reduction factor).
    fn compute_rhat(chains: &[Vec<f64>]) -> (f64, f64, f64) {
        let m = chains.len() as f64; // number of chains
        let n = chains.first().map_or(0.0, |c| c.len() as f64); // samples per chain

        // Compute chain means
        let chain_means: Vec<f64> = chains.iter().map(|chain| chain.iter().sum::<f64>() / n).collect();

        // Grand mean
        let grand_mean = chain_means.iter().sum::<f64>() / m;

        // Between-chain variance
        let between_var = n * chain_means.iter().map(|&mean| (mean - grand_mean).powi(2)).sum::<f64>() / (m - 1.0);

        // Within-chain variance
        let within_var = chains
            .iter()
            .zip(&chain_means)
            .map(|(chain, &chain_mean)| chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n - 1.0))
            .sum::<f64>()
            / m;

        // Pooled variance estimate
        let var_plus = (n - 1.0).mul_add(within_var, between_var) / n;

        // R-hat
        let rhat = if within_var > 0.0 {
            (var_plus / within_var).sqrt()
        } else {
            1.0
        };

        (rhat, between_var, within_var)
    }

    /// Compute multi-chain effective sample size.
    fn compute_multichain_ess(chains: &[Vec<f64>]) -> f64 {
        // Simplified: use minimum ESS across chains
        chains
            .iter()
            .map(|chain| SamplingMonitor::compute_ess_for_parameter(chain))
            .fold(f64::MAX, f64::min)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::unwrap_used)]
    use approx::assert_relative_eq;

    use super::*;

    fn create_test_sample_info() -> Vec<NutsSampleInfo> {
        vec![
            NutsSampleInfo {
                tree_depth: 3,
                accept_stat: 0.85,
                step_size: 0.1,
                energy: 10.0,
                divergent: false,
                n_leapfrog: 8,
            },
            NutsSampleInfo {
                tree_depth: 4,
                accept_stat: 0.90,
                step_size: 0.12,
                energy: 10.5,
                divergent: false,
                n_leapfrog: 16,
            },
            NutsSampleInfo {
                tree_depth: 5,
                accept_stat: 0.80,
                step_size: 0.11,
                energy: 9.8,
                divergent: true,
                n_leapfrog: 32,
            },
        ]
    }

    #[test]
    fn test_energy_transitions() {
        let sample_info = create_test_sample_info();
        let energy_stats = SamplingMonitor::compute_energy_transitions(&sample_info);

        assert_eq!(energy_stats.energy_transitions.len(), 2);
        assert!((energy_stats.energy_transitions[0] - 0.5).abs() < 1e-10);
        assert!((energy_stats.energy_transitions[1] - (-0.7)).abs() < 1e-10);
    }

    #[test]
    fn test_tree_statistics() {
        let sample_info = create_test_sample_info();
        let tree_stats = SamplingMonitor::compute_tree_statistics(&sample_info);

        assert_eq!(tree_stats.max_depth_reached, 5);
        assert_relative_eq!(tree_stats.median_depth, 4.0);
        assert_eq!(tree_stats.depth_histogram.len(), 6); // 0 through 5
    }

    #[test]
    fn test_warning_detection() {
        let sample_info = create_test_sample_info();
        let samples = vec![
            ParameterVector::from_slice(&[1.0]),
            ParameterVector::from_slice(&[1.1]),
            ParameterVector::from_slice(&[0.9]),
        ];

        let monitor = SamplingMonitor::from_sampling_results(&sample_info, &samples, None);

        // Should have divergence warning
        assert!(
            monitor
                .warnings
                .iter()
                .any(|w| matches!(w, QualityWarning::HighDivergenceRate { .. }))
        );
    }

    #[test]
    fn test_autocorrelation() {
        let samples = vec![1.0, 0.9, 1.1, 0.8, 1.2, 0.7, 1.3];
        let autocorr = SamplingMonitor::compute_autocorrelation(&samples, 1);

        // Should be negative for alternating pattern
        assert!(autocorr < 0.0);
    }

    #[test]
    fn test_ess_calculation() {
        // Highly correlated samples
        let samples: Vec<f64> = (0..100)
            .map(|i| 0.1f64.mul_add(f64::from(i), 0.9_f64.powi(i)))
            .collect();

        let ess = SamplingMonitor::compute_ess_for_parameter(&samples);

        // ESS should be much less than sample size due to correlation
        assert!(ess < 50.0);
        assert!(ess > 0.0);
    }
}
