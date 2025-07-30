//! Test to verify that each chain has proper independent randomization.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

#[cfg(test)]
mod chain_randomization_tests {

    use aleator::context::MCMCContext;
    use aleator::inference::MCMCConfig;
    use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
    use aleator_core::distributions::normal;
    use tracing_subscriber::EnvFilter;

    #[test]
    fn test_chain_randomization() {
        // Initialize tracing
        let _ = tracing_subscriber::fmt()
            .with_env_filter(EnvFilter::from_default_env())
            .try_init();

        let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
            let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
            let sigma = ctx.sample("sigma", &aleator_core::distributions::gamma(2.0, 2.0))?;

            ctx.observe("obs", &normal(mu, sigma), 1.0)?;

            Ok(mu)
        };

        let mcmc = MetropolisHastings::new(0.5).unwrap();

        // Run with multiple chains to verify independent randomization
        // Using small sample size to focus on initial randomization
        let config = MCMCConfig::new()
            .chains(4)
            .warmup(100) // More warmup for convergence
            .samples(200) // More samples for better R-hat
            .seed(Some(42))
            .compute_diagnostics(true);

        let result = mcmc.sample(model, config).unwrap();

        // Extract first few samples from each chain for mu parameter
        let mu_chains = result
            .get_parameter_chain_samples_static("mu")
            .expect("Failed to get mu");
        let sigma_chains = result
            .get_parameter_chain_samples_static("sigma")
            .expect("Failed to get sigma");

        println!("\nFirst 5 samples from each chain:");
        println!("================================\n");

        for (chain_id, (mu_chain, sigma_chain)) in mu_chains.iter().zip(sigma_chains.iter()).enumerate() {
            println!("Chain {}: (seed = {})", chain_id, 42 + chain_id);
            println!("  mu samples: {:?}", &mu_chain[..5.min(mu_chain.len())]);
            println!("  sigma samples: {:?}", &sigma_chain[..5.min(sigma_chain.len())]);
            println!();
        }

        // Verify chains have different values
        let first_mu_samples: Vec<f64> = mu_chains.iter().map(|chain| chain[0]).collect();
        let first_sigma_samples: Vec<f64> = sigma_chains.iter().map(|chain| chain[0]).collect();

        println!("Initial values across chains:");
        println!("  mu: {first_mu_samples:?}");
        println!("  sigma: {first_sigma_samples:?}\n");

        // Check that at least some initial values are different
        let mu_all_same = first_mu_samples.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-10);
        let sigma_all_same = first_sigma_samples.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-10);

        assert!(
            !mu_all_same,
            "All chains have identical mu initial values - randomization failed"
        );
        assert!(
            !sigma_all_same,
            "All chains have identical sigma initial values - randomization failed"
        );

        // Verify chains converge to similar distributions despite different starts
        let chain_means: Vec<f64> = mu_chains
            .iter()
            .map(|chain| chain.iter().sum::<f64>() / chain.len() as f64)
            .collect();

        println!("Chain means (should be similar after convergence):");
        for (i, mean) in chain_means.iter().enumerate() {
            println!("  Chain {i}: {mean:.4}");
        }

        // Check R-hat indicates convergence
        println!("\nConvergence diagnostics:");
        println!("  R-hat: {:.4}", result.diagnostics.r_hat);
        println!("  ESS: {:.0}", result.diagnostics.ess);
        println!(
            "  Mean acceptance rate: {:.2}%",
            result.diagnostics.acceptance_rate * 100.0
        );

        // Allow slightly higher R-hat for this test since we're mainly testing randomization
        assert!(
            result.diagnostics.r_hat < 1.2,
            "Chains did not converge (R-hat = {})",
            result.diagnostics.r_hat
        );
    }

    #[test]
    fn test_seed_determinism() {
        // Clear intern pool for deterministic behavior
        aleator::address::clear_intern_pool();

        let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
            let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
            ctx.observe("obs", &normal(theta, 0.1), 0.5)?;
            Ok(theta)
        };

        let mcmc = MetropolisHastings::new(0.5).unwrap();

        // Run twice with same seed - using single chain for determinism
        let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(12345));

        let result1 = mcmc.sample(model, config.clone()).unwrap();

        // Clear intern pool between runs to ensure identical starting state
        aleator::address::clear_intern_pool();

        let result2 = mcmc.sample(model, config).unwrap();

        // Extract samples
        let theta1 = result1.get_parameter_samples_static("theta").unwrap();
        let theta2 = result2.get_parameter_samples_static("theta").unwrap();

        println!("\nFirst 5 samples from run 1: {:?}", &theta1[..5.min(theta1.len())]);
        println!("First 5 samples from run 2: {:?}", &theta2[..5.min(theta2.len())]);

        // Check intern stats
        let stats = aleator::address::intern_stats();
        println!(
            "\nIntern pool stats: {} interned, {} static",
            stats.total_interned, stats.total_static
        );

        // Should be identical with same seed
        for (i, (&s1, &s2)) in theta1.iter().zip(theta2.iter()).enumerate() {
            assert!(
                (s1 - s2).abs() < 1e-10,
                "Sample {i} differs: {s1} vs {s2} (determinism check failed)"
            );
        }

        println!("\nDeterminism verified: identical results with same seed");
    }
}
