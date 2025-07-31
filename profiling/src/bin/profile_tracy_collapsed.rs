//! Comprehensive Tracy profiling for collapsed sampling performance analysis.
//!
//! This profiler instruments the full MCMC pipeline to show:
//! 1. End-to-end inference with meaningful markers
//! 2. Collapsed sampling vs proposal sampling comparison
//! 3. Hot path identification for optimization
//! 4. Detailed timing of discrete exact sampling

#[cfg(feature = "tracy")]
use aleator::context::Context;
#[cfg(feature = "tracy")]
use aleator::inference::{
    MCMCConfig,
    mcmc::{MCMCSampler, MetropolisHastings},
};
#[cfg(feature = "tracy")]
use aleator_core::distributions::{Distribution, DistributionInfo, bernoulli, beta, categorical, normal};
#[cfg(feature = "tracy")]
use std::time::Instant;
#[cfg(feature = "tracy")]
use tracy_client::{Client, span};

// ProposalOnlyBernoulli that forces proposal-based sampling
#[cfg(feature = "tracy")]
struct ProposalOnlyBernoulli {
    p: f64,
}

#[cfg(feature = "tracy")]
impl ProposalOnlyBernoulli {
    const fn new(p: f64) -> Self {
        Self { p }
    }
}

#[cfg(feature = "tracy")]
impl Distribution for ProposalOnlyBernoulli {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        if rng.f64() < self.p { 1.0 } else { 0.0 }
    }

    #[allow(clippy::float_cmp)]
    fn log_prob(&self, value: f64) -> f64 {
        if value == 0.0 {
            (1.0 - self.p).ln()
        } else if value == 1.0 {
            self.p.ln()
        } else {
            f64::NEG_INFINITY
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("ProposalOnlyBernoulli", [self.p, 0.0, 0.0, 0.0], 1, None)
    }

    fn type_name(&self) -> &'static str {
        "ProposalOnlyBernoulli"
    }
}

#[cfg(feature = "tracy")]
fn run_test_suite() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Test 1: Continuous-Only Baseline ===");
    {
        let _test1 = span!("test1_continuous_baseline");

        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let _model = span!("continuous_model");

            let mu = {
                let _sample = span!("sample_mu");
                ctx.sample("mu", &normal(0.0, 1.0))?
            };

            let sigma = {
                let _sample = span!("sample_sigma");
                ctx.sample("sigma", &normal(1.0, 0.5))?
            };

            {
                let _obs = span!("observe_loop");
                for i in 0..10 {
                    ctx.observe(("obs", i), &normal(mu, sigma.abs()), 0.0)?;
                }
            }

            Ok(mu)
        };

        let mcmc = MetropolisHastings::new(0.1)?;
        let config = MCMCConfig::new().chains(2).warmup(100).samples(500).seed(Some(42));

        let start = Instant::now();
        let result = {
            let _sampling = span!("mcmc_sampling_continuous");
            mcmc.sample(model, config)?
        };
        let duration = start.elapsed();

        println!("  Time: {:.2}ms", duration.as_millis());
        println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
        println!("  R̂: {:.4}", result.diagnostics.r_hat);

        tracy_client::plot!("continuous_acceptance", result.diagnostics.acceptance_rate);
    }

    println!("\n=== Test 2: Discrete with Exact Sampling ===");
    {
        let _test2 = span!("test2_discrete_exact");

        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let _model = span!("discrete_exact_model");

            let p = {
                let _sample = span!("sample_p_beta");
                ctx.sample("p", &beta(2.0, 2.0))?
            };

            {
                let _obs = span!("observe_bernoulli_exact");
                for i in 0..20 {
                    let obs_value = if i < 14 { 1.0 } else { 0.0 };
                    ctx.observe(("obs", i), &bernoulli(p), obs_value)?;
                }
            }

            Ok(p)
        };

        let mcmc = MetropolisHastings::new(0.1)?;
        let config = MCMCConfig::new().chains(2).warmup(200).samples(1000).seed(Some(42));

        let start = Instant::now();
        let result = {
            let _sampling = span!("mcmc_sampling_exact");
            mcmc.sample(model, config)?
        };
        let duration = start.elapsed();

        println!("  Time: {:.2}ms", duration.as_millis());
        println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
        println!("  R̂: {:.4}", result.diagnostics.r_hat);

        tracy_client::plot!("exact_acceptance", result.diagnostics.acceptance_rate);
    }

    println!("\n=== Test 3: Discrete with Proposal Sampling ===");
    {
        let _test3 = span!("test3_discrete_proposal");

        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let _model = span!("discrete_proposal_model");

            let p = {
                let _sample = span!("sample_p_beta_proposal");
                ctx.sample("p", &beta(2.0, 2.0))?
            };

            let proposal_bernoulli = ProposalOnlyBernoulli::new(p);

            {
                let _obs = span!("observe_bernoulli_proposal");
                for i in 0..20 {
                    let obs_value = if i < 14 { 1.0 } else { 0.0 };
                    ctx.observe(("obs", i), &proposal_bernoulli, obs_value)?;
                }
            }

            Ok(p)
        };

        let mcmc = MetropolisHastings::new(0.1)?;
        let config = MCMCConfig::new().chains(2).warmup(200).samples(1000).seed(Some(42));

        let start = Instant::now();
        let result = {
            let _sampling = span!("mcmc_sampling_proposal");
            mcmc.sample(model, config)?
        };
        let duration = start.elapsed();

        println!("  Time: {:.2}ms", duration.as_millis());
        println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
        println!("  R̂: {:.4}", result.diagnostics.r_hat);

        tracy_client::plot!("proposal_acceptance", result.diagnostics.acceptance_rate);
    }

    println!("\n=== Test 4: Mixed Continuous-Discrete Model ===");
    {
        let _test4 = span!("test4_mixed_model");

        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let _model = span!("mixed_model");

            // Continuous parameters
            let mu = {
                let _sample = span!("sample_mu_mixed");
                ctx.sample("mu", &normal(0.0, 1.0))?
            };

            let sigma = {
                let _sample = span!("sample_sigma_mixed");
                ctx.sample("sigma", &normal(1.0, 0.5))?
            };

            // Discrete parameter
            let success_prob = {
                let _sample = span!("sample_success_prob");
                ctx.sample("success_prob", &beta(2.0, 2.0))?
            };

            // Mixed observations
            {
                let _obs = span!("mixed_observations");
                for i in 0..10 {
                    {
                        let _cont = span!("observe_continuous");
                        ctx.observe(("obs_cont", i), &normal(mu, sigma.abs()), 0.0)?;
                    }

                    {
                        let _disc = span!("observe_discrete");
                        let obs_value = if i < 7 { 1.0 } else { 0.0 };
                        ctx.observe(("obs_disc", i), &bernoulli(success_prob), obs_value)?;
                    }
                }
            }

            Ok(success_prob)
        };

        let mcmc = MetropolisHastings::new(0.1)?;
        let config = MCMCConfig::new().chains(2).warmup(200).samples(800).seed(Some(42));

        let start = Instant::now();
        let result = {
            let _sampling = span!("mcmc_sampling_mixed");
            mcmc.sample(model, config)?
        };
        let duration = start.elapsed();

        println!("  Time: {:.2}ms", duration.as_millis());
        println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
        println!("  R̂: {:.4}", result.diagnostics.r_hat);
        println!("  ESS: {:.0}", result.diagnostics.ess);

        tracy_client::plot!("mixed_acceptance", result.diagnostics.acceptance_rate);
    }

    println!("\n=== Test 5: Categorical with Small Support ===");
    {
        let _test5 = span!("test5_categorical_small");

        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let _model = span!("categorical_model");

            let probs = vec![0.2, 0.3, 0.5];

            {
                let _obs = span!("observe_categorical");
                for i in 0..30 {
                    let obs_value = match i % 10 {
                        0..=1 => 0.0, // 20%
                        2..=4 => 1.0, // 30%
                        _ => 2.0,     // 50%
                    };
                    ctx.observe(("cat", i), &categorical(&probs), obs_value)?;
                }
            }

            Ok(1.0)
        };

        let mcmc = MetropolisHastings::new(0.1)?;
        let config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(42));

        let start = Instant::now();
        let result = {
            let _sampling = span!("mcmc_sampling_categorical");
            mcmc.sample(model, config)?
        };
        let duration = start.elapsed();

        println!("  Time: {:.2}ms", duration.as_millis());
        println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    }

    Ok(())
}

#[cfg(not(feature = "tracy"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("ERROR: Tracy feature not enabled!");
    eprintln!("Run with: cargo run --bin profile_tracy_collapsed --features tracy --release");
    std::process::exit(1);
}

#[cfg(feature = "tracy")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize Tracy client
    Client::start();

    println!("Tracy Profiling: Collapsed Sampling Performance");
    println!("==============================================");
    println!("Connect Tracy GUI to capture detailed performance trace");
    println!();

    // Wait for Tracy connection
    std::thread::sleep(std::time::Duration::from_secs(2));

    if !Client::is_running() {
        println!("WARNING: Tracy profiler not connected!");
        println!("1. Start Tracy profiler GUI");
        println!("2. Click 'Connect' and select this process");
        println!("3. Press Enter to continue...");

        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
    }

    println!("Starting comprehensive profiling suite...\n");

    // Frame marker for start
    tracy_client::frame_mark();

    let total_start = Instant::now();
    {
        let _main_span = span!("collapsed_sampling_suite");
        run_test_suite()?;
    }
    let total_duration = total_start.elapsed();

    // Frame marker for end
    tracy_client::frame_mark();

    println!("\n=== Summary ===");
    println!("Total profiling time: {:.2}s", total_duration.as_secs_f64());
    println!("\nKey Tracy zones to examine:");
    println!("  - test*: High-level test boundaries");
    println!("  - mcmc_sampling_*: Full MCMC runs");
    println!("  - *_model: Model execution");
    println!("  - sample_*: Parameter sampling");
    println!("  - observe_*: Observation likelihood");
    println!("  - MetropolisHastings internals (if instrumented):");
    println!("    - sample_discrete_exact: Exact conditional sampling");
    println!("    - evaluate_at_parameter: Proposal evaluation");
    println!("    - compute_acceptance: MH acceptance calculation");
    println!("\nCheck Tracy GUI for:");
    println!("  - Compare exact vs proposal sampling times");
    println!("  - Identify hot spots in mixed models");
    println!("  - Measure overhead of collapsed sampling");

    Ok(())
}
