//! Statistical validation tests for HMC.
//!
//! These tests verify that HMC produces correct distributions
//! using fixed seeds and appropriate sample sizes.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod hmc_statistical_tests {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
    use aleator::inference::{MCMCConfig, Program};
    use aleator_core::backend::burn::BurnBackend;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Standard normal target distribution.
    /// This is the simplest case where we know exact moments.
    #[derive(Clone)]
    struct StandardNormal;

    impl Program<TestBackend> for StandardNormal {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            let _x = ctx.sample("x", &aleator_core::distributions::normal(ctx.backend(), 0.0, 1.0))?;
            Ok(())
        }
    }

    /// 2D independent normals for testing correlation.
    #[derive(Clone)]
    struct IndependentNormals2D;

    impl Program<TestBackend> for IndependentNormals2D {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            let _x = ctx.sample("x", &aleator_core::distributions::normal(ctx.backend(), 0.0, 1.0))?;
            let _y = ctx.sample("y", &aleator_core::distributions::normal(ctx.backend(), 0.0, 1.0))?;
            Ok(())
        }
    }

    /// Shifted normal for metamorphic testing.
    #[derive(Clone)]
    struct ShiftedNormal {
        mean: f64,
    }

    impl Program<TestBackend> for ShiftedNormal {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            let _x = ctx.sample("x", &aleator_core::distributions::normal(ctx.backend(), self.mean, 1.0))?;
            Ok(())
        }
    }

    #[test]
    #[ignore = "Slow test - takes ~2.3 seconds with 10,000 samples"]
    fn test_standard_normal_moments() {
        let backend = TestBackend::new();

        // Well-tuned HMC config for standard normal
        let config = HMCConfig::new()
            .step_size(1.0)
            .num_leapfrog_steps(10)
            .adapt_step_size(false)
            .adapt_mass_matrix(false);

        let hmc = HMC::new(config).unwrap();

        // Fixed seed for reproducibility
        let mcmc_config = MCMCConfig::new()
            .chains(1)
            .warmup(1000)
            .samples(10_000)
            .seed(Some(12345));

        let result = hmc.sample(&StandardNormal, &backend, &mcmc_config).unwrap();

        // Extract x values
        let x_samples: Vec<f64> = result.samples.iter().map(|params| params[0]).collect();

        // Compute moments
        let n = x_samples.len() as f64;
        let mean = x_samples.iter().sum::<f64>() / n;
        let variance = x_samples.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
        let _std_dev = variance.sqrt();

        // Standard error of mean for normal distribution
        let sem = 1.0 / n.sqrt();

        // 3-sigma tolerance for mean
        assert!(
            mean.abs() < 3.0 * sem,
            "Mean {mean} outside 3-sigma interval [-{}, {}]",
            3.0 * sem,
            3.0 * sem
        );

        // Variance should be close to 1
        // For normal distribution, Var(S²) ≈ 2σ⁴/(n-1)
        let variance_std = (2.0 / (n - 1.0)).sqrt();
        assert!(
            (variance - 1.0).abs() < 3.0 * variance_std,
            "Variance {variance} outside expected range"
        );
    }

    #[test]
    #[ignore = "Slow test - takes ~2.0 seconds with 5,000 samples"]
    fn test_independence_2d() {
        let backend = TestBackend::new();

        let config = HMCConfig::new()
            .step_size(0.8)
            .num_leapfrog_steps(10)
            .adapt_step_size(false)
            .adapt_mass_matrix(false);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(500).samples(5000).seed(Some(67890));

        let result = hmc.sample(&IndependentNormals2D, &backend, &mcmc_config).unwrap();

        // Extract x and y values
        let x_samples: Vec<f64> = result.samples.iter().map(|params| params[0]).collect();
        let y_samples: Vec<f64> = result.samples.iter().map(|params| params[1]).collect();

        let n = x_samples.len() as f64;

        // Compute correlation coefficient
        let x_mean = x_samples.iter().sum::<f64>() / n;
        let y_mean = y_samples.iter().sum::<f64>() / n;

        let cov = x_samples
            .iter()
            .zip(y_samples.iter())
            .map(|(&x, &y)| (x - x_mean) * (y - y_mean))
            .sum::<f64>()
            / (n - 1.0);

        let x_var = x_samples.iter().map(|&x| (x - x_mean) * (x - x_mean)).sum::<f64>() / (n - 1.0);
        let y_var = y_samples.iter().map(|&y| (y - y_mean) * (y - y_mean)).sum::<f64>() / (n - 1.0);

        let correlation = cov / (x_var.sqrt() * y_var.sqrt());

        // For independent normals, correlation should be near 0
        // Standard error of correlation ≈ 1/√n for large n
        let correlation_se = 1.0 / n.sqrt();

        assert!(
            correlation.abs() < 3.0 * correlation_se,
            "Correlation {correlation} indicates dependence (SE = {correlation_se})"
        );
    }

    #[test]
    fn test_metamorphic_shift() {
        let backend = TestBackend::new();

        let config = HMCConfig::new().step_size(1.0).num_leapfrog_steps(10);

        let hmc = HMC::new(config).unwrap();

        // Sample from N(0, 1)
        let mcmc_config = MCMCConfig::new().chains(1).warmup(500).samples(2000).seed(Some(11111));

        let result_0 = hmc.sample(&StandardNormal, &backend, &mcmc_config).unwrap();

        // Sample from N(5, 1)
        let shifted = ShiftedNormal { mean: 5.0 };
        let result_5 = hmc.sample(&shifted, &backend, &mcmc_config).unwrap();

        // Compute means
        let mean_0 = result_0.samples.iter().map(|params| params[0]).sum::<f64>() / result_0.samples.len() as f64;

        let mean_5 = result_5.samples.iter().map(|params| params[0]).sum::<f64>() / result_5.samples.len() as f64;

        // The difference in means should be approximately 5
        let mean_diff = mean_5 - mean_0;

        assert!(
            (mean_diff - 5.0).abs() < 0.1,
            "Mean shift incorrect: expected 5.0, got {mean_diff}"
        );

        // Variances should be similar
        let var_0 = result_0
            .samples
            .iter()
            .map(|params| {
                let x = params[0] - mean_0;
                x * x
            })
            .sum::<f64>()
            / (result_0.samples.len() - 1) as f64;

        let var_5 = result_5
            .samples
            .iter()
            .map(|params| {
                let x = params[0] - mean_5;
                x * x
            })
            .sum::<f64>()
            / (result_5.samples.len() - 1) as f64;

        assert!(
            (var_0 - var_5).abs() < 0.1,
            "Variances should be equal: {} vs {}",
            var_0,
            var_5
        );
    }

    #[test]
    fn test_acceptance_rate_vs_step_size() {
        let backend = TestBackend::new();

        // Test different step sizes
        let step_sizes = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0];
        let mut acceptance_rates = Vec::new();

        for &step_size in &step_sizes {
            let config = HMCConfig::new().step_size(step_size).num_leapfrog_steps(10);

            let hmc = HMC::new(config).unwrap();

            let mcmc_config = MCMCConfig::new().chains(1).warmup(100).samples(1000).seed(Some(99999));

            let result = hmc.sample(&StandardNormal, &backend, &mcmc_config).unwrap();
            acceptance_rates.push(result.diagnostics.acceptance_rate);
        }

        // Verify monotonic decrease
        for i in 1..acceptance_rates.len() {
            assert!(
                acceptance_rates[i] <= acceptance_rates[i - 1] + 0.05, // Allow small noise
                "Acceptance rate should decrease with step size: {} > {} at step sizes {} -> {}",
                acceptance_rates[i],
                acceptance_rates[i - 1],
                step_sizes[i - 1],
                step_sizes[i]
            );
        }

        // Very small steps should have near-perfect acceptance
        assert!(
            acceptance_rates[0] > 0.95,
            "Small step size should have high acceptance: {}",
            acceptance_rates[0]
        );

        // Very large steps should have low acceptance
        assert!(
            acceptance_rates.last().unwrap() < &0.5,
            "Large step size should have low acceptance: {}",
            acceptance_rates.last().unwrap()
        );
    }

    #[test]
    #[ignore = "Trajectory length effect can vary with implementation details"]
    fn test_trajectory_length_effect() {
        let backend = TestBackend::new();

        // Test different trajectory lengths
        let trajectory_lengths = [1, 5, 10, 20, 50];
        let mut acceptance_rates = Vec::new();

        for &num_steps in &trajectory_lengths {
            let config = HMCConfig::new()
                .step_size(1.5) // Larger step size to see the effect
                .num_leapfrog_steps(num_steps);

            let hmc = HMC::new(config).unwrap();

            let mcmc_config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(55555));

            let result = hmc.sample(&StandardNormal, &backend, &mcmc_config).unwrap();
            acceptance_rates.push(result.diagnostics.acceptance_rate);
        }

        // Longer trajectories should generally have lower acceptance
        // (due to accumulation of numerical errors)
        let first_rate = acceptance_rates[0];
        let last_rate = acceptance_rates[acceptance_rates.len() - 1];

        assert!(
            last_rate < first_rate,
            "Longer trajectories should have lower acceptance: {} >= {}",
            last_rate,
            first_rate
        );
    }
}
