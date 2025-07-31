//! Time-aligned Tracy profiling for better comparison across runs.
//!
//! This profiler runs tests with synchronized start times and uses
//! Tracy's frame markers and plots to make cross-run comparison easier.

#![allow(clippy::unwrap_used, clippy::unreachable)]

#[cfg(feature = "tracy")]
use aleator::context::Context;
#[cfg(feature = "tracy")]
use aleator::inference::{
    MCMCConfig,
    mcmc::{MCMCSampler, MetropolisHastings},
};
#[cfg(feature = "tracy")]
use aleator_core::distributions::{Distribution, DistributionInfo, bernoulli, beta, normal};
#[cfg(feature = "tracy")]
use std::sync::{Arc, Barrier};
#[cfg(feature = "tracy")]
use std::thread;
#[cfg(feature = "tracy")]
use std::time::{Duration, Instant};
#[cfg(feature = "tracy")]
use tracy_client::{Client, frame_mark, span};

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
fn run_aligned_comparison() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Running Time-Aligned Comparison ===");

    // Create barriers for synchronization
    let start_barrier = Arc::new(Barrier::new(3)); // 2 workers + 1 main
    let end_barrier = Arc::new(Barrier::new(3));

    // Shared results storage
    let exact_result = Arc::new(std::sync::Mutex::new(None));
    let proposal_result = Arc::new(std::sync::Mutex::new(None));

    // Clone for threads
    let start_barrier1 = Arc::clone(&start_barrier);
    let end_barrier1 = Arc::clone(&end_barrier);
    let exact_result_clone = Arc::clone(&exact_result);

    // Thread 1: Exact sampling
    let handle1 = thread::spawn(move || {
        tracy_client::set_thread_name!("exact_sampling");

        // Wait for synchronized start
        start_barrier1.wait();
        frame_mark();

        let _test = span!("exact_sampling_run");

        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let _model = span!("model_exact");

            let p = ctx.sample("p", &beta(2.0, 2.0))?;

            for i in 0..20 {
                let obs_value = if i < 14 { 1.0 } else { 0.0 };
                ctx.observe(("obs", i), &bernoulli(p), obs_value)?;
            }

            Ok(p)
        };

        let mcmc = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new().chains(2).warmup(200).samples(1000).seed(Some(42));

        let start = Instant::now();
        let result = mcmc.sample(model, config).unwrap();
        let duration = start.elapsed();

        *exact_result_clone.lock().unwrap() = Some((duration, result.diagnostics.acceptance_rate));

        // Wait for synchronized end
        end_barrier1.wait();
        frame_mark();
    });

    // Clone for thread 2
    let start_barrier2 = Arc::clone(&start_barrier);
    let end_barrier2 = Arc::clone(&end_barrier);
    let proposal_result_clone = Arc::clone(&proposal_result);

    // Thread 2: Proposal sampling
    let handle2 = thread::spawn(move || {
        tracy_client::set_thread_name!("proposal_sampling");

        // Wait for synchronized start
        start_barrier2.wait();
        frame_mark();

        let _test = span!("proposal_sampling_run");

        let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
            let _model = span!("model_proposal");

            let p = ctx.sample("p", &beta(2.0, 2.0))?;
            let proposal_bernoulli = ProposalOnlyBernoulli::new(p);

            for i in 0..20 {
                let obs_value = if i < 14 { 1.0 } else { 0.0 };
                ctx.observe(("obs", i), &proposal_bernoulli, obs_value)?;
            }

            Ok(p)
        };

        let mcmc = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new().chains(2).warmup(200).samples(1000).seed(Some(42));

        let start = Instant::now();
        let result = mcmc.sample(model, config).unwrap();
        let duration = start.elapsed();

        *proposal_result_clone.lock().unwrap() = Some((duration, result.diagnostics.acceptance_rate));

        // Wait for synchronized end
        end_barrier2.wait();
        frame_mark();
    });

    // Main thread: coordinate and plot
    tracy_client::set_thread_name!("main_coordinator");

    println!("Starting synchronized comparison...");

    // Add a frame marker with a message
    {
        let _marker = span!("comparison_start");
    }

    // Release all threads to start
    start_barrier.wait();

    // Wait for all threads to complete
    end_barrier.wait();

    // Add a frame marker for completion
    {
        let _marker = span!("comparison_end");
    }

    // Wait for threads
    handle1.join().unwrap();
    handle2.join().unwrap();

    // Extract results
    let (exact_duration, exact_acceptance) = exact_result.lock().unwrap().take().unwrap();
    let (proposal_duration, proposal_acceptance) = proposal_result.lock().unwrap().take().unwrap();

    println!("\n--- Exact Sampling ---");
    println!("  Time: {:.2}ms", exact_duration.as_millis());
    println!("  Acceptance rate: {:.1}%", exact_acceptance * 100.0);

    println!("\n--- Proposal Sampling ---");
    println!("  Time: {:.2}ms", proposal_duration.as_millis());
    println!("  Acceptance rate: {:.1}%", proposal_acceptance * 100.0);

    println!("\n--- Comparison ---");
    let speedup = proposal_duration.as_secs_f64() / exact_duration.as_secs_f64();
    println!("  Exact is {speedup:.1}x faster");

    // Plot comparison data
    tracy_client::plot!("exact_time_ms", exact_duration.as_millis() as f64);
    tracy_client::plot!("proposal_time_ms", proposal_duration.as_millis() as f64);
    tracy_client::plot!("speedup_factor", speedup);

    Ok(())
}

#[cfg(feature = "tracy")]
fn run_sequential_with_frames() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Running Sequential Tests with Frame Alignment ===");

    // Test configurations
    let test_configs = vec![
        ("continuous_only", 500),
        ("discrete_exact", 1000),
        ("discrete_proposal", 1000),
        ("mixed_model", 800),
    ];

    for (test_name, samples) in test_configs {
        // Frame marker to separate tests visually
        frame_mark();

        // Create a span with the test name
        let _marker = match test_name {
            "continuous_only" => span!("test_continuous_only"),
            "discrete_exact" => span!("test_discrete_exact"),
            "discrete_proposal" => span!("test_discrete_proposal"),
            "mixed_model" => span!("test_mixed_model"),
            _ => span!("test_unknown"),
        };

        match test_name {
            "continuous_only" => {
                let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
                    let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
                    let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?;

                    for i in 0..10 {
                        ctx.observe(("obs", i), &normal(mu, sigma.abs()), 0.0)?;
                    }

                    Ok(mu)
                };

                let mcmc = MetropolisHastings::new(0.1)?;
                let config = MCMCConfig::new().chains(2).warmup(100).samples(samples).seed(Some(42));

                let start = Instant::now();
                let result = mcmc.sample(model, config)?;
                let duration = start.elapsed();

                tracy_client::plot!("continuous_time_ms", duration.as_millis() as f64);
                tracy_client::plot!("continuous_acceptance", result.diagnostics.acceptance_rate);
            }

            "discrete_exact" => {
                let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
                    let p = ctx.sample("p", &beta(2.0, 2.0))?;

                    for i in 0..20 {
                        let obs_value = if i < 14 { 1.0 } else { 0.0 };
                        ctx.observe(("obs", i), &bernoulli(p), obs_value)?;
                    }

                    Ok(p)
                };

                let mcmc = MetropolisHastings::new(0.1)?;
                let config = MCMCConfig::new().chains(2).warmup(200).samples(samples).seed(Some(42));

                let start = Instant::now();
                let result = mcmc.sample(model, config)?;
                let duration = start.elapsed();

                tracy_client::plot!("discrete_exact_time_ms", duration.as_millis() as f64);
                tracy_client::plot!("discrete_exact_acceptance", result.diagnostics.acceptance_rate);
            }

            "discrete_proposal" => {
                let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
                    let p = ctx.sample("p", &beta(2.0, 2.0))?;
                    let proposal_bernoulli = ProposalOnlyBernoulli::new(p);

                    for i in 0..20 {
                        let obs_value = if i < 14 { 1.0 } else { 0.0 };
                        ctx.observe(("obs", i), &proposal_bernoulli, obs_value)?;
                    }

                    Ok(p)
                };

                let mcmc = MetropolisHastings::new(0.1)?;
                let config = MCMCConfig::new().chains(2).warmup(200).samples(samples).seed(Some(42));

                let start = Instant::now();
                let result = mcmc.sample(model, config)?;
                let duration = start.elapsed();

                tracy_client::plot!("discrete_proposal_time_ms", duration.as_millis() as f64);
                tracy_client::plot!("discrete_proposal_acceptance", result.diagnostics.acceptance_rate);
            }

            "mixed_model" => {
                let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
                    let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
                    let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?;
                    let success_prob = ctx.sample("success_prob", &beta(2.0, 2.0))?;

                    for i in 0..10 {
                        ctx.observe(("obs_cont", i), &normal(mu, sigma.abs()), 0.0)?;
                        let obs_value = if i < 7 { 1.0 } else { 0.0 };
                        ctx.observe(("obs_disc", i), &bernoulli(success_prob), obs_value)?;
                    }

                    Ok(success_prob)
                };

                let mcmc = MetropolisHastings::new(0.1)?;
                let config = MCMCConfig::new().chains(2).warmup(200).samples(samples).seed(Some(42));

                let start = Instant::now();
                let result = mcmc.sample(model, config)?;
                let duration = start.elapsed();

                tracy_client::plot!("mixed_time_ms", duration.as_millis() as f64);
                tracy_client::plot!("mixed_acceptance", result.diagnostics.acceptance_rate);
            }

            _ => unreachable!(),
        }

        // Add a small delay between tests for visual separation
        thread::sleep(Duration::from_millis(100));
    }

    // Final frame marker
    frame_mark();

    Ok(())
}

#[cfg(not(feature = "tracy"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("ERROR: Tracy feature not enabled!");
    eprintln!("Run with: cargo run --bin profile_tracy_aligned --features tracy --release");
    std::process::exit(1);
}

#[cfg(feature = "tracy")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize Tracy client
    Client::start();

    println!("Tracy Profiling: Time-Aligned Comparison");
    println!("========================================");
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

    println!("Starting time-aligned profiling...\n");

    // Clear initial frame
    frame_mark();

    // Run parallel comparison first
    {
        let _main = span!("parallel_comparison");
        run_aligned_comparison()?;
    }

    // Small delay for visual separation
    thread::sleep(Duration::from_millis(500));

    // Run sequential tests with frame alignment
    {
        let _main = span!("sequential_tests");
        run_sequential_with_frames()?;
    }

    // Final frame marker
    frame_mark();

    println!("\n=== Profiling Complete ===");
    println!("\nTracy Features Used:");
    println!("  - Synchronized thread start/end with barriers");
    println!("  - Frame markers for visual separation");
    println!("  - Named threads for clarity");
    println!("  - Plot data for real-time comparison");
    println!("  - Named spans for test boundaries");
    println!("\nIn Tracy GUI:");
    println!("  - Use frame navigation to jump between tests");
    println!("  - Compare exact vs proposal in parallel view");
    println!("  - Check plots for performance metrics over time");
    println!("  - Use timeline zoom to align specific regions");

    Ok(())
}
