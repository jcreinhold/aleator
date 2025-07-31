//! Extended collapsed sampling profiling with comprehensive scenarios
//!
//! This profiler runs extensive tests comparing exact vs proposal sampling
//! with sufficient iterations to capture detailed performance characteristics.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::context::Context;
use aleator::inference::{
    MCMCConfig,
    mcmc::{MCMCSampler, MetropolisHastings},
};
use aleator_core::distributions::{Distribution, DistributionInfo, bernoulli, beta, categorical, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

// Force proposal-based sampling by not implementing exact_sample
struct ProposalOnlyBernoulli {
    p: f64,
}

impl ProposalOnlyBernoulli {
    const fn new(p: f64) -> Self {
        Self { p }
    }
}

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

fn run_mcmc_comparison(
    name: &str,
    runs: usize,
    warmup: usize,
    samples: usize,
    model_exact: impl Fn(&mut Context) -> Result<f64, aleator::context::ContextError> + Clone + Send + Sync,
    model_proposal: impl Fn(&mut Context) -> Result<f64, aleator::context::ContextError> + Clone + Send + Sync,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== {name} ===");
    println!("Running {runs} MCMC chains with {warmup} warmup, {samples} samples each");

    let mcmc = MetropolisHastings::new(0.1)?;

    // Run exact sampling version
    println!("\nExact sampling:");
    let start_exact = Instant::now();
    let mut exact_acceptances = Vec::new();

    for run in 0..runs {
        let config = MCMCConfig::new()
            .chains(2)
            .warmup(warmup)
            .samples(samples)
            .seed(Some(42 + run as u64));

        let result = mcmc.sample(model_exact.clone(), config)?;
        exact_acceptances.push(result.diagnostics.acceptance_rate);

        if run > 0 && (run + 1) % 10 == 0 {
            println!("  Progress: {}/{} runs", run + 1, runs);
        }
    }

    let exact_duration = start_exact.elapsed();
    let exact_avg_acceptance = exact_acceptances.iter().sum::<f64>() / exact_acceptances.len() as f64;

    println!("  Total time: {:.2}s", exact_duration.as_secs_f64());
    println!("  Avg acceptance rate: {:.1}%", exact_avg_acceptance * 100.0);
    println!(
        "  Throughput: {:.0} samples/sec",
        (runs * 2 * samples) as f64 / exact_duration.as_secs_f64()
    );

    // Run proposal sampling version
    println!("\nProposal sampling:");
    let start_proposal = Instant::now();
    let mut proposal_acceptances = Vec::new();

    for run in 0..runs {
        let config = MCMCConfig::new()
            .chains(2)
            .warmup(warmup)
            .samples(samples)
            .seed(Some(42 + run as u64));

        let result = mcmc.sample(model_proposal.clone(), config)?;
        proposal_acceptances.push(result.diagnostics.acceptance_rate);

        if run > 0 && (run + 1) % 10 == 0 {
            println!("  Progress: {}/{} runs", run + 1, runs);
        }
    }

    let proposal_duration = start_proposal.elapsed();
    let proposal_avg_acceptance = proposal_acceptances.iter().sum::<f64>() / proposal_acceptances.len() as f64;

    println!("  Total time: {:.2}s", proposal_duration.as_secs_f64());
    println!("  Avg acceptance rate: {:.1}%", proposal_avg_acceptance * 100.0);
    println!(
        "  Throughput: {:.0} samples/sec",
        (runs * 2 * samples) as f64 / proposal_duration.as_secs_f64()
    );

    // Comparison
    println!("\nComparison:");
    let speedup = proposal_duration.as_secs_f64() / exact_duration.as_secs_f64();
    println!("  Exact sampling is {speedup:.2}x faster");
    println!(
        "  Acceptance rate difference: {:.1}%",
        (exact_avg_acceptance - proposal_avg_acceptance).abs() * 100.0
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Extended Collapsed Sampling Profiling");
    println!("=====================================");
    println!("Comprehensive comparison of exact vs proposal sampling\n");

    // Extended warmup
    println!("Extended warmup phase...");
    for _ in 0..10_000 {
        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let p = ctx.sample("p", &beta(2.0, 2.0))?;
            for i in 0..10 {
                ctx.observe(("obs", i), &bernoulli(p), if i < 7 { 1.0 } else { 0.0 })?;
            }
            Ok(p)
        };

        let mcmc = MetropolisHastings::new(0.1)?;
        let config = MCMCConfig::new().chains(1).warmup(50).samples(100);
        let _ = mcmc.sample(model, config);
    }
    println!("Warmup complete\n");

    // Start profiling
    let guard = common::create_profiler()?;
    println!(
        "Profiling started - sampling at {}Hz\n",
        common::get_sampling_frequency()
    );

    // Test 1: Simple Beta-Bernoulli
    {
        let model_exact = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let p = ctx.sample("p", &beta(2.0, 2.0))?;
            for i in 0..20 {
                let obs = if i < 14 { 1.0 } else { 0.0 };
                ctx.observe(("obs", i), &bernoulli(p), obs)?;
            }
            Ok(p)
        };

        let model_proposal = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let p = ctx.sample("p", &beta(2.0, 2.0))?;
            let dist = ProposalOnlyBernoulli::new(p);
            for i in 0..20 {
                let obs = if i < 14 { 1.0 } else { 0.0 };
                ctx.observe(("obs", i), &dist, obs)?;
            }
            Ok(p)
        };

        run_mcmc_comparison(
            "Beta-Bernoulli Model",
            50,   // runs
            500,  // warmup
            2000, // samples
            model_exact,
            model_proposal,
        )?;
    }

    // Test 2: Hierarchical Beta-Bernoulli
    {
        let model_exact = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let alpha = ctx.sample("alpha", &normal(2.0, 0.5))?.abs().max(0.1);
            let beta_param = ctx.sample("beta", &normal(2.0, 0.5))?.abs().max(0.1);

            let mut total_p = 0.0;
            for group in 0..3 {
                let p = ctx.sample(("p", group), &beta(alpha, beta_param))?;
                for i in 0..10 {
                    let obs = if (group + i) % 3 == 0 { 1.0 } else { 0.0 };
                    ctx.observe(("obs", group * 10 + i), &bernoulli(p), obs)?;
                }
                total_p += p;
            }
            Ok(total_p / 3.0)
        };

        let model_proposal = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let alpha = ctx.sample("alpha", &normal(2.0, 0.5))?.abs().max(0.1);
            let beta_param = ctx.sample("beta", &normal(2.0, 0.5))?.abs().max(0.1);

            let mut total_p = 0.0;
            for group in 0..3 {
                let p = ctx.sample(("p", group), &beta(alpha, beta_param))?;
                let dist = ProposalOnlyBernoulli::new(p);
                for i in 0..10 {
                    let obs = if (group + i) % 3 == 0 { 1.0 } else { 0.0 };
                    ctx.observe(("obs", group * 10 + i), &dist, obs)?;
                }
                total_p += p;
            }
            Ok(total_p / 3.0)
        };

        run_mcmc_comparison(
            "Hierarchical Beta-Bernoulli",
            30,   // runs
            500,  // warmup
            1500, // samples
            model_exact,
            model_proposal,
        )?;
    }

    // Test 3: Mixed continuous-discrete with many observations
    {
        let model_exact = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            // Continuous parameters
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?.abs().max(0.1);

            // Discrete parameters
            let p1 = ctx.sample("p1", &beta(2.0, 2.0))?;
            let p2 = ctx.sample("p2", &beta(3.0, 1.0))?;

            // Many observations to stress test
            for i in 0..50 {
                ctx.observe(("obs_cont", i), &normal(mu, sigma), 0.0)?;

                let obs1 = if i % 3 == 0 { 1.0 } else { 0.0 };
                ctx.observe(("obs_disc1", i), &bernoulli(p1), obs1)?;

                let obs2 = if i < 35 { 1.0 } else { 0.0 };
                ctx.observe(("obs_disc2", i), &bernoulli(p2), obs2)?;
            }

            Ok(f64::midpoint(p1, p2))
        };

        let model_proposal = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            // Continuous parameters
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?.abs().max(0.1);

            // Discrete parameters
            let p1 = ctx.sample("p1", &beta(2.0, 2.0))?;
            let p2 = ctx.sample("p2", &beta(3.0, 1.0))?;

            let dist1 = ProposalOnlyBernoulli::new(p1);
            let dist2 = ProposalOnlyBernoulli::new(p2);

            // Many observations to stress test
            for i in 0..50 {
                ctx.observe(("obs_cont", i), &normal(mu, sigma), 0.0)?;

                let obs1 = if i % 3 == 0 { 1.0 } else { 0.0 };
                ctx.observe(("obs_disc1", i), &dist1, obs1)?;

                let obs2 = if i < 35 { 1.0 } else { 0.0 };
                ctx.observe(("obs_disc2", i), &dist2, obs2)?;
            }

            Ok(f64::midpoint(p1, p2))
        };

        run_mcmc_comparison(
            "Mixed Model with Many Observations",
            20,   // runs
            500,  // warmup
            1000, // samples
            model_exact,
            model_proposal,
        )?;
    }

    // Test 4: Categorical vs discrete mixture
    {
        let model_exact = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            // This uses categorical which should also benefit from exact sampling
            let probs = vec![0.2, 0.3, 0.5];

            for i in 0..30 {
                let obs = match i % 10 {
                    0..=1 => 0.0,
                    2..=4 => 1.0,
                    _ => 2.0,
                };
                ctx.observe(("cat", i), &categorical(&probs), obs)?;
            }

            Ok(1.0)
        };

        // Simulate the same with multiple Bernoullis (less efficient)
        let model_proposal = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let p1 = 0.2;
            let p2 = 0.3 / (0.3 + 0.5);

            let dist1 = ProposalOnlyBernoulli::new(p1);
            let dist2 = ProposalOnlyBernoulli::new(p2);

            for i in 0..30 {
                let obs = match i % 10 {
                    0..=1 => 0.0,
                    2..=4 => 1.0,
                    _ => 2.0,
                };

                // Encode categorical as multiple binary choices
                if obs == 0.0 {
                    ctx.observe(("choice1", i), &dist1, 1.0)?;
                } else {
                    ctx.observe(("choice1", i), &dist1, 0.0)?;
                    #[allow(clippy::float_cmp)]
                    if obs == 1.0 {
                        ctx.observe(("choice2", i), &dist2, 1.0)?;
                    } else {
                        ctx.observe(("choice2", i), &dist2, 0.0)?;
                    }
                }
            }

            Ok(1.0)
        };

        run_mcmc_comparison(
            "Categorical vs Binary Decomposition",
            30,   // runs
            300,  // warmup
            1000, // samples
            model_exact,
            model_proposal,
        )?;
    }

    // Generate comprehensive report
    println!("\n\nGenerating comprehensive profiling report...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/collapsed_extended_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/collapsed_extended_flamegraph.svg");

    // Save protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/collapsed_extended.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/collapsed_extended.pb");

    // Generate text reports
    common::generate_text_reports(&report, "collapsed_extended")?;

    println!("\n=== Key Performance Insights ===");
    println!("Look for in the flamegraph:");
    println!("  - 'sample_discrete_exact' vs regular sampling paths");
    println!("  - Beta distribution log_prob calculations");
    println!("  - Context address interning overhead");
    println!("  - Trace delta computation costs");
    println!("\nFor interactive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/collapsed_extended.pb");

    Ok(())
}
