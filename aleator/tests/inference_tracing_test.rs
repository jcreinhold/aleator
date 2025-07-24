//! Test that tracing integration works correctly.

use aleator::context::MCMCContext;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::inference::{MCMCConfig, init_tracing};
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::beta;

#[test]
#[ignore = "Requires manual run with RUST_LOG environment variable to see tracing output"]
fn test_tracing_output() {
    // Initialize tracing
    init_tracing();

    let backend = NativeBackend::<f64>::new();
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(10).samples(10);

    // This should produce log output when RUST_LOG is set
    let _result = mcmc
        .sample(
            |ctx: &mut MCMCContext<NativeBackend<f64>>| {
                let theta = ctx.sample("theta", &beta(&backend, 2.0, 5.0))?;
                Ok(theta.as_scalar())
            },
            config,
        )
        .unwrap();

    // If RUST_LOG=info is set, you should see:
    // - "Starting MCMC sampling (COW optimized)"
    // - "Chain completed" messages for each chain
    // - "MCMC completed" with timing info
}

#[cfg(feature = "burn-backend")]
#[test]
#[ignore = "Requires manual run with RUST_LOG environment variable to see tracing output"]
fn test_hmc_tracing_output() {
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
    use aleator_core::backend::burn::BurnBackend;
    use burn::backend::{Autodiff, NdArray};

    // Initialize tracing
    init_tracing();

    type Backend = Autodiff<NdArray>;
    let backend = BurnBackend::<Backend>::new();

    let hmc_config = HMCConfig::new().step_size(0.01).num_leapfrog_steps(10);

    let hmc = HMC::<Backend>::new(hmc_config).unwrap();

    let mcmc_config = MCMCConfig::new().chains(2).warmup(10).samples(10);

    // Define a simple model
    let program = |ctx: &mut aleator::Context<BurnBackend<Backend>>| {
        use aleator_core::distributions::gamma;
        let _alpha = ctx.sample("alpha", &gamma(&backend, 2.0, 1.0))?;
        Ok(())
    };

    // This should produce log output when RUST_LOG is set
    let _result = hmc.sample(&program, &backend, &mcmc_config).unwrap();

    // If RUST_LOG=info is set, you should see:
    // - Instrumented function spans for sample() and run_single_chain()
    // - "Chain completed" messages with acceptance rates
    // - Divergence warnings if any occur
}
