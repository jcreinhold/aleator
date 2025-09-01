//! Result types for MCMC sampling.

use aleator_address::Address;
use aleator_diagnostics::ChainDiagnostics;
use fxhash::FxHashMap;

/// Collection of samples for all parameters in the model.
///
/// Internal type - accessed through methods on `MCMCResult`.
#[derive(Debug, Clone)]
pub struct ParameterSamples {
    /// Map from parameter address to combined samples from all chains.
    pub samples: FxHashMap<Address, Vec<f64>>,
    /// Map from parameter address to per-chain samples.
    pub chains: FxHashMap<Address, Vec<Vec<f64>>>,
}

impl ParameterSamples {
    /// Create a new empty parameter samples collection.
    pub fn new() -> Self {
        Self {
            samples: FxHashMap::default(),
            chains: FxHashMap::default(),
        }
    }

    /// Get samples for a specific parameter by address.
    ///
    /// This is the most efficient method as it avoids address creation overhead.
    pub fn get_samples_by_address(&self, address: Address) -> Option<&[f64]> {
        self.samples.get(&address).map(Vec::as_slice)
    }

    /// Get per-chain samples for a specific parameter by address.
    pub fn get_chain_samples_by_address(&self, address: Address) -> Option<&[Vec<f64>]> {
        self.chains.get(&address).map(Vec::as_slice)
    }
}

impl Default for ParameterSamples {
    fn default() -> Self {
        Self::new()
    }
}

/// Result from MCMC sampling.
///
/// Contains samples from all parameters and convergence diagnostics.
/// Parameters can be accessed by name (preferred) or by position.
///
/// # Example
/// ```ignore
/// #[model]
/// fn my_model(ctx: &mut MCMCContext) -> Result<(), ContextError> {
///     let mu = ctx.sample(&normal(0.0, 1.0))?;
///     let sigma = ctx.sample(&gamma(2.0, 1.0))?;
///     ctx.observe(&normal(mu, sigma), 2.0)?;
///     Ok(())
/// }
///
/// let result = mcmc(my_model)?;
///
/// // Access parameter by name (preferred with #[model] macro)
/// let mu_posterior = result.parameter("mu").unwrap();
/// let sigma_posterior = result.parameter("sigma").unwrap();
///
/// // Access parameter by position (backward compatibility)
/// let mu_posterior_alt = result.parameter_at(0).unwrap();
///
/// // Check convergence
/// if result.converged() {
///     println!("Chains converged (R̂ < 1.01)");
/// }
/// ```
#[derive(Debug, Clone)]
pub struct MCMCResult {
    /// All parameter samples organized by address.
    pub(crate) parameter_samples: ParameterSamples,
    /// Order of parameters as they appear in the model.
    pub(crate) parameter_order: Vec<Address>,
    /// Maps parameter names to addresses for named access.
    pub(crate) name_to_addresses: FxHashMap<String, Vec<Address>>,
    /// Overall convergence diagnostics (worst-case across all parameters).
    pub(crate) diagnostics: ChainDiagnostics,
    /// Per-parameter diagnostics for detailed analysis.
    pub(crate) parameter_diagnostics: Vec<ChainDiagnostics>,
}

impl MCMCResult {
    /// Get samples for a parameter by name.
    ///
    /// This is the preferred method for accessing parameter samples when using
    /// the `#[model]` macro. For parameters that appear multiple times (e.g., in loops),
    /// this concatenates all samples.
    ///
    /// # Example
    /// ```ignore
    /// let mu_samples = result.parameter("mu")?;
    /// let sigma_samples = result.parameter("sigma")?;
    /// ```
    pub fn parameter(&self, name: &str) -> Option<Vec<f64>> {
        let addresses = self.name_to_addresses.get(name)?;

        // Concatenate samples from all addresses for this parameter name
        let mut all_samples = Vec::new();
        for &address in addresses {
            if let Some(samples) = self.parameter_samples.get_samples_by_address(address) {
                all_samples.extend_from_slice(samples);
            }
        }

        if all_samples.is_empty() {
            None
        } else {
            Some(all_samples)
        }
    }

    /// Get samples for a parameter by position.
    ///
    /// Parameters are indexed in the order they first appear in the model.
    /// For models with loops, this returns all samples for that parameter
    /// across all loop iterations concatenated.
    ///
    /// # Example
    /// ```ignore
    /// let first_param = result.parameter_at(0);      // First parameter
    /// let second_param = result.parameter_at(1);     // Second parameter
    /// ```
    pub fn parameter_at(&self, index: usize) -> Option<&[f64]> {
        self.parameter_order
            .get(index)
            .and_then(|addr| self.parameter_samples.get_samples_by_address(*addr))
    }

    /// Get per-chain samples for a parameter by position.
    ///
    /// Useful for chain-specific diagnostics and analysis.
    pub fn parameter_chains(&self, index: usize) -> Option<&[Vec<f64>]> {
        self.parameter_order
            .get(index)
            .and_then(|addr| self.parameter_samples.get_chain_samples_by_address(*addr))
    }

    /// Get all parameter names available in the result.
    pub fn parameter_names(&self) -> Vec<&str> {
        self.name_to_addresses.keys().map(std::string::String::as_str).collect()
    }

    /// Check if chains have converged.
    ///
    /// Returns true if R̂ < 1.01 and ESS > 100.
    pub fn converged(&self) -> bool {
        self.diagnostics.has_converged()
    }

    /// Get the number of parameters in the model.
    pub fn num_parameters(&self) -> usize {
        self.parameter_order.len()
    }

    /// Returns overall convergence diagnostics.
    ///
    /// These are the worst-case values across all parameters.
    pub fn diagnostics(&self) -> &ChainDiagnostics {
        &self.diagnostics
    }

    /// Get diagnostics for a specific parameter.
    ///
    /// Returns None if the parameter index is out of bounds.
    pub fn parameter_diagnostics(&self, index: usize) -> Option<&ChainDiagnostics> {
        self.parameter_diagnostics.get(index)
    }

    /// Get all per-parameter diagnostics.
    pub fn all_parameter_diagnostics(&self) -> &[ChainDiagnostics] {
        &self.parameter_diagnostics
    }
}

// Additional convenience methods
impl MCMCResult {
    /// Returns R-hat convergence diagnostic.
    ///
    /// Values near 1.0 indicate convergence.
    pub const fn r_hat(&self) -> f64 {
        self.diagnostics.r_hat
    }

    /// Returns effective sample size.
    pub const fn ess(&self) -> f64 {
        self.diagnostics.ess
    }

    /// Returns effective sample size per second.
    pub const fn ess_per_second(&self) -> f64 {
        self.diagnostics.ess_per_second
    }

    /// Returns acceptance rate.
    pub const fn acceptance_rate(&self) -> f64 {
        self.diagnostics.acceptance_rate
    }

    /// Returns number of divergences.
    pub const fn divergences(&self) -> usize {
        self.diagnostics.divergences
    }

    /// Get a summary of all parameters with their convergence diagnostics.
    pub fn summary(&self) -> String {
        use std::fmt::Write;

        let mut summary = String::from("MCMC Results Summary\n");
        summary.push_str("=".repeat(50).as_str());
        summary.push_str("\n\n");

        let _ = writeln!(
            summary,
            "Overall Convergence: {}",
            if self.converged() { "✓" } else { "✗" }
        );
        let _ = writeln!(summary, "Worst R-hat: {:.4}", self.r_hat());
        let _ = writeln!(summary, "Minimum ESS: {:.1}", self.ess());
        let _ = writeln!(summary, "Acceptance rate: {:.2}%", self.acceptance_rate() * 100.0);
        let _ = writeln!(summary, "\nParameters: {}", self.num_parameters());
        summary.push_str("-".repeat(50).as_str());
        summary.push('\n');

        for i in 0..self.num_parameters() {
            if let Some(samples) = self.parameter_at(i) {
                let mean = samples.iter().sum::<f64>() / samples.len() as f64;
                let min = samples.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                let max = samples.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

                // Get per-parameter diagnostics if available
                let diag_str = if let Some(diag) = self.parameter_diagnostics(i) {
                    format!(" | R̂={:.3}, ESS={:.0}", diag.r_hat, diag.ess)
                } else {
                    String::new()
                };

                let _ = writeln!(
                    summary,
                    "  [{i}] Mean: {mean:.4}, Range: [{min:.4}, {max:.4}]{diag_str}"
                );
            }
        }

        summary
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_address::{Address, SiteType};
    use aleator_diagnostics::ChainDiagnostics;

    /// Helper function to create test parameter samples.
    fn create_test_samples() -> ParameterSamples {
        let mut samples = ParameterSamples::new();

        // Add some test data
        let addr1 = Address::encode(SiteType::Sample, 1, 0); // Normal type_id=1
        let addr2 = Address::encode(SiteType::Sample, 1, 1);

        samples.samples.insert(addr1, vec![0.1, 0.2, 0.3, 0.4]);
        samples.samples.insert(addr2, vec![0.5, 0.6, 0.7, 0.8]);

        samples.chains.insert(addr1, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
        samples.chains.insert(addr2, vec![vec![0.5, 0.6], vec![0.7, 0.8]]);

        samples
    }

    /// Test `ParameterSamples` construction and access.
    #[test]
    fn test_parameter_samples() {
        let samples = create_test_samples();

        // Test get_samples_by_address
        let addr1 = Address::encode(SiteType::Sample, 1, 0);
        let param_samples = samples.get_samples_by_address(addr1).unwrap();
        assert_eq!(param_samples, &[0.1, 0.2, 0.3, 0.4]);

        // Test get_chain_samples_by_address
        let chain_samples = samples.get_chain_samples_by_address(addr1).unwrap();
        assert_eq!(chain_samples.len(), 2);
        assert_eq!(chain_samples[0], &[0.1, 0.2]);
        assert_eq!(chain_samples[1], &[0.3, 0.4]);

        // Test missing address
        let missing = Address::encode(SiteType::Sample, 99, 0);
        assert!(samples.get_samples_by_address(missing).is_none());
        assert!(samples.get_chain_samples_by_address(missing).is_none());
    }

    /// Test `ParameterSamples` default implementation.
    #[test]
    fn test_parameter_samples_default() {
        let samples = ParameterSamples::default();
        assert!(samples.samples.is_empty());
        assert!(samples.chains.is_empty());
    }

    /// Test `MCMCResult` parameter access.
    #[test]
    fn test_mcmc_result_parameter_access() {
        let addr1 = Address::encode(SiteType::Sample, 1, 0);
        let addr2 = Address::encode(SiteType::Sample, 1, 1);

        // Create test diagnostics using proper initialization
        let overall_diagnostics = ChainDiagnostics {
            r_hat: 1.01,
            ess: 500.0,
            acceptance_rate: 0.6,
            ..Default::default()
        };

        let param_diag1 = ChainDiagnostics {
            r_hat: 1.005,
            ess: 600.0,
            ..Default::default()
        };

        let param_diag2 = ChainDiagnostics {
            r_hat: 1.015,
            ess: 400.0,
            ..Default::default()
        };

        let result = MCMCResult {
            parameter_samples: create_test_samples(),
            parameter_order: vec![addr1, addr2],
            name_to_addresses: FxHashMap::default(),
            diagnostics: overall_diagnostics,
            parameter_diagnostics: vec![param_diag1, param_diag2],
        };

        // Test parameter() method
        let param0 = result.parameter_at(0).unwrap();
        assert_eq!(param0, &[0.1, 0.2, 0.3, 0.4]);

        let param1 = result.parameter_at(1).unwrap();
        assert_eq!(param1, &[0.5, 0.6, 0.7, 0.8]);

        // Test out of bounds
        assert!(result.parameter_at(2).is_none());

        // Test parameter_chains() method
        let chains0 = result.parameter_chains(0).unwrap();
        assert_eq!(chains0.len(), 2);
        assert_eq!(chains0[0], &[0.1, 0.2]);

        // Test out of bounds for chains
        assert!(result.parameter_chains(2).is_none());
    }

    /// Test `MCMCResult` convergence checking.
    #[test]
    fn test_mcmc_result_convergence() {
        // Create converged diagnostics
        let converged_diag = ChainDiagnostics {
            r_hat: 1.005, // < 1.01
            ess: 500.0,   // > 100
            max_rhat: 1.005,
            min_bulk_ess: 500.0,
            min_tail_ess: 450.0,
            num_chains: 4,
            ..Default::default()
        };

        let mut result = MCMCResult {
            parameter_samples: create_test_samples(),
            parameter_order: vec![],
            name_to_addresses: FxHashMap::default(),
            diagnostics: converged_diag,
            parameter_diagnostics: vec![],
        };

        // Should be converged
        assert!(result.converged());

        // Test not converged due to R-hat
        result.diagnostics.r_hat = 1.02;
        result.diagnostics.max_rhat = 1.02;
        assert!(!result.converged());

        // Test not converged due to ESS
        result.diagnostics.r_hat = 1.005;
        result.diagnostics.max_rhat = 1.005;
        result.diagnostics.min_bulk_ess = 50.0;
        assert!(!result.converged());
    }

    /// Test `MCMCResult` `num_parameters`.
    #[test]
    fn test_mcmc_result_num_parameters() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.0,
            ess: 1000.0,
            ..Default::default()
        };

        let result = MCMCResult {
            parameter_samples: ParameterSamples::new(),
            parameter_order: vec![
                Address::encode(SiteType::Sample, 1, 0),
                Address::encode(SiteType::Sample, 1, 1),
                Address::encode(SiteType::Sample, 1, 2),
            ],
            name_to_addresses: FxHashMap::default(),
            diagnostics,
            parameter_diagnostics: vec![],
        };

        assert_eq!(result.num_parameters(), 3);
    }

    /// Test `MCMCResult` diagnostics access.
    #[test]
    fn test_mcmc_result_diagnostics() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.008,
            ess: 750.0,
            ..Default::default()
        };

        let param_diag1 = ChainDiagnostics {
            r_hat: 1.006,
            ess: 800.0,
            ..Default::default()
        };

        let param_diag2 = ChainDiagnostics {
            r_hat: 1.010,
            ess: 700.0,
            ..Default::default()
        };

        let result = MCMCResult {
            parameter_samples: ParameterSamples::new(),
            parameter_order: vec![],
            name_to_addresses: FxHashMap::default(),
            diagnostics,
            parameter_diagnostics: vec![param_diag1, param_diag2],
        };

        // Test overall diagnostics
        assert!((result.diagnostics().r_hat - 1.008).abs() < f64::EPSILON);
        assert!((result.diagnostics().ess - 750.0).abs() < f64::EPSILON);

        // Test parameter-specific diagnostics
        let diag0 = result.parameter_diagnostics(0).unwrap();
        assert!((diag0.r_hat - 1.006).abs() < f64::EPSILON);

        let diag1 = result.parameter_diagnostics(1).unwrap();
        assert!((diag1.r_hat - 1.010).abs() < f64::EPSILON);

        // Test out of bounds
        assert!(result.parameter_diagnostics(2).is_none());

        // Test all_parameter_diagnostics
        let all_diags = result.all_parameter_diagnostics();
        assert_eq!(all_diags.len(), 2);
        assert!((all_diags[0].r_hat - 1.006).abs() < f64::EPSILON);
        assert!((all_diags[1].r_hat - 1.010).abs() < f64::EPSILON);
    }

    /// Test `MCMCResult` convenience methods.
    #[test]
    fn test_mcmc_result_convenience_methods() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.012,
            ess: 650.0,
            acceptance_rate: 0.72,
            ess_per_second: 325.0,
            divergences: 2,
            ..Default::default()
        };

        let result = MCMCResult {
            parameter_samples: ParameterSamples::new(),
            parameter_order: vec![],
            name_to_addresses: FxHashMap::default(),
            diagnostics,
            parameter_diagnostics: vec![],
        };

        // Test r_hat() convenience method
        assert!((result.r_hat() - 1.012).abs() < f64::EPSILON);

        // Test ess() convenience method
        assert!((result.ess() - 650.0).abs() < f64::EPSILON);

        // Test acceptance_rate() convenience method
        assert!((result.acceptance_rate() - 0.72).abs() < f64::EPSILON);

        // Test ess_per_second() convenience method
        assert!((result.ess_per_second() - 325.0).abs() < f64::EPSILON);

        // Test divergences() convenience method
        assert_eq!(result.divergences(), 2);
    }

    /// Test `MCMCResult` summary string generation.
    #[test]
    fn test_mcmc_result_summary() {
        let addr1 = Address::encode(SiteType::Sample, 1, 0); // theta
        let addr2 = Address::encode(SiteType::Sample, 1, 1); // sigma

        let mut samples = ParameterSamples::new();
        samples.samples.insert(addr1, vec![0.4, 0.5, 0.6]);
        samples.samples.insert(addr2, vec![1.0, 1.1, 1.2]);

        let overall_diag = ChainDiagnostics {
            r_hat: 1.003,
            ess: 900.0,
            acceptance_rate: 0.68,
            ..Default::default()
        };

        let param_diag1 = ChainDiagnostics {
            r_hat: 1.002,
            ess: 950.0,
            ..Default::default()
        };

        let param_diag2 = ChainDiagnostics {
            r_hat: 1.004,
            ess: 850.0,
            ..Default::default()
        };

        let result = MCMCResult {
            parameter_samples: samples,
            parameter_order: vec![addr1, addr2],
            name_to_addresses: FxHashMap::default(),
            diagnostics: overall_diag,
            parameter_diagnostics: vec![param_diag1, param_diag2],
        };

        let summary = result.summary();

        // Check that summary contains key information
        assert!(summary.contains("MCMC Results Summary"));
        assert!(summary.contains("Overall Convergence"));
        assert!(summary.contains("Worst R-hat: 1.0030"));
        assert!(summary.contains("Minimum ESS: 900.0"));
        assert!(summary.contains("Acceptance rate: 68.00%"));
        assert!(summary.contains("Parameters: 2"));
        assert!(summary.contains("Mean:"));
        assert!(summary.contains("Range:"));
    }

    /// Test `MCMCResult` with empty data.
    #[test]
    fn test_mcmc_result_empty() {
        let diagnostics = ChainDiagnostics {
            r_hat: 1.0,
            ess: 0.0,
            ..Default::default()
        };

        let result = MCMCResult {
            parameter_samples: ParameterSamples::new(),
            parameter_order: vec![],
            name_to_addresses: FxHashMap::default(),
            diagnostics,
            parameter_diagnostics: vec![],
        };

        assert_eq!(result.num_parameters(), 0);
        assert!(result.parameter_at(0).is_none());
        assert!(result.parameter_chains(0).is_none());
        assert!(result.parameter_diagnostics(0).is_none());
        assert!(result.all_parameter_diagnostics().is_empty());

        let summary = result.summary();
        // An empty result should still produce a summary
        assert!(summary.contains("MCMC Results Summary"));
        assert!(summary.contains("Parameters: 0"));
    }

    /// Test mathematical properties of diagnostics.
    ///
    /// # Mathematical Verification
    /// - R̂ (R-hat) should be ≥ 1.0 by definition
    /// - ESS (Effective Sample Size) should be > 0 for valid chains
    /// - Acceptance rate should be in [0, 1]
    #[test]
    fn test_diagnostics_mathematical_properties() {
        // Valid diagnostics
        let valid_diag = ChainDiagnostics {
            r_hat: 1.001,
            ess: 100.0,
            max_rhat: 1.001,
            min_bulk_ess: 400.0,
            min_tail_ess: 400.0,
            num_chains: 4,
            acceptance_rate: 0.65,
            ..Default::default()
        };

        assert!(valid_diag.r_hat >= 1.0);
        assert!(valid_diag.ess >= 0.0);
        assert!(valid_diag.acceptance_rate >= 0.0 && valid_diag.acceptance_rate <= 1.0);

        // Test convergence criteria
        assert!(valid_diag.has_converged());

        // Edge case: perfect convergence
        let perfect = ChainDiagnostics {
            r_hat: 1.0,
            ess: 10000.0,
            max_rhat: 1.0,
            min_bulk_ess: 10000.0,
            min_tail_ess: 10000.0,
            num_chains: 4,
            acceptance_rate: 1.0,
            ..Default::default()
        };

        assert!(perfect.has_converged());
    }
}
