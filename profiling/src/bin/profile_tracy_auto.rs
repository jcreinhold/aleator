//! Tracy profiling for auto-addressing system
//!
//! This profiler uses Tracy for nanosecond-precision timing of the auto
//! addressing system, providing detailed insights into performance.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[cfg(feature = "tracy")]
use aleator::metropolis_hastings::MCMCContext;
#[cfg(feature = "tracy")]
use aleator::{IntoAddress, auto};
#[cfg(feature = "tracy")]
use aleator_core::distributions::{bernoulli, beta, normal};

#[cfg(feature = "tracy")]
use tracy_client::span;

#[cfg(feature = "tracy")]
fn profile_address_creation_tracy() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Tracy: Address Creation Profiling ===");

    let iterations = 100_000;

    // Profile auto addressing
    {
        let _span = span!("auto_address_creation");
        for i in 0..iterations {
            let _iter_span = span!("auto_iteration");
            let addr = auto();
            std::hint::black_box(addr);

            if i % 10_000 == 0 {
                tracy_client::frame_mark();
            }
        }
    }

    // Profile static string interning
    {
        let _span = span!("static_string_interning");
        for i in 0..iterations {
            let _iter_span = span!("static_iteration");
            let addr = "parameter".into_address();
            std::hint::black_box(addr);

            if i % 10_000 == 0 {
                tracy_client::frame_mark();
            }
        }
    }

    // Profile dynamic string interning
    {
        let _span = span!("dynamic_string_interning");
        for i in 0..iterations {
            let _iter_span = span!("dynamic_iteration");
            let addr = format!("param_{i}").into_address();
            std::hint::black_box(addr);

            if i % 10_000 == 0 {
                tracy_client::frame_mark();
            }
        }
    }

    Ok(())
}

#[cfg(feature = "tracy")]
fn profile_context_operations_tracy() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Tracy: Context Operations Profiling ===");

    let iterations = 10_000;

    // Profile auto addressing in context
    {
        let _span = span!("context_auto_addresses");

        for i in 0..iterations {
            let _iter_span = span!("auto_context_iteration");

            let mut ctx = {
                let _ctx_span = span!("context_creation");
                MCMCContext::new()
            };

            let p = {
                let _sample_span = span!("auto_sample");
                ctx.sample(auto(), &beta(2.0, 2.0))?
            };

            {
                let _observe_span = span!("auto_observe");
                ctx.observe(auto(), &bernoulli(p), 1.0)?;
            }

            {
                let _logprob_span = span!("log_prob_calculation");
                let _ = ctx.log_prob();
            }

            if i % 1000 == 0 {
                tracy_client::frame_mark();
            }
        }
    }

    // Profile string addressing in context
    {
        let _span = span!("context_string_addresses");

        for i in 0..iterations {
            let _iter_span = span!("string_context_iteration");

            let mut ctx = {
                let _ctx_span = span!("context_creation");
                MCMCContext::new()
            };

            let p = {
                let _sample_span = span!("string_sample");
                ctx.sample(("p", i), &beta(2.0, 2.0))?
            };

            {
                let _observe_span = span!("string_observe");
                ctx.observe(("obs", i), &bernoulli(p), 1.0)?;
            }

            {
                let _logprob_span = span!("log_prob_calculation");
                let _ = ctx.log_prob();
            }

            if i % 1000 == 0 {
                tracy_client::frame_mark();
            }
        }
    }

    Ok(())
}

#[cfg(feature = "tracy")]
fn profile_mcmc_comparison_tracy() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Tracy: MCMC Hot Path Comparison ===");

    let iterations = 1_000;

    // Model using auto addresses
    {
        let _span = span!("mcmc_auto_addresses");

        for i in 0..iterations {
            let _iter_span = span!("mcmc_auto_iteration");

            let mut ctx = MCMCContext::new();

            // Hierarchical model
            let global_mean = {
                let _span = span!("sample_global_mean");
                ctx.sample(auto(), &normal(0.0, 1.0))?
            };

            let global_scale = {
                let _span = span!("sample_global_scale");
                ctx.sample(auto(), &normal(1.0, 0.5))?.abs()
            };

            {
                let _group_span = span!("sample_groups");
                for group in 0..3 {
                    let _group_iter = span!("group_iteration");

                    let group_mean = ctx.sample(auto(), &normal(global_mean, global_scale))?;
                    let group_scale = ctx.sample(auto(), &normal(0.5, 0.1))?.abs();

                    {
                        let _obs_span = span!("observations");
                        for obs in 0..5 {
                            ctx.observe(("obs", group * 5 + obs), &normal(group_mean, group_scale), 0.0)?;
                        }
                    }
                }
            }

            {
                let _logprob_span = span!("final_log_prob");
                let _ = ctx.log_prob();
            }

            if i % 100 == 0 {
                tracy_client::frame_mark();
            }
        }
    }

    // Model using string addresses
    {
        let _span = span!("mcmc_string_addresses");

        for i in 0..iterations {
            let _iter_span = span!("mcmc_string_iteration");

            let mut ctx = MCMCContext::new();

            // Same hierarchical model with strings
            let global_mean = {
                let _span = span!("sample_global_mean");
                ctx.sample(("global_mean", i), &normal(0.0, 1.0))?
            };

            let global_scale = {
                let _span = span!("sample_global_scale");
                ctx.sample(("global_scale", i), &normal(1.0, 0.5))?.abs()
            };

            {
                let _group_span = span!("sample_groups");
                for group in 0..3 {
                    let _group_iter = span!("group_iteration");

                    let group_mean = ctx.sample(("group_mean", i * 3 + group), &normal(global_mean, global_scale))?;
                    let group_scale = ctx.sample(("group_scale", i * 3 + group), &normal(0.5, 0.1))?.abs();

                    {
                        let _obs_span = span!("observations");
                        for obs in 0..5 {
                            ctx.observe(
                                ("obs", (i * 3 + group) * 5 + obs),
                                &normal(group_mean, group_scale),
                                0.0,
                            )?;
                        }
                    }
                }
            }

            {
                let _logprob_span = span!("final_log_prob");
                let _ = ctx.log_prob();
            }

            if i % 100 == 0 {
                tracy_client::frame_mark();
            }
        }
    }

    Ok(())
}

#[cfg(feature = "tracy")]
fn profile_address_resolution_tracy() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Tracy: Address Resolution Details ===");

    // Test compile-time resolution of auto()
    {
        let _span = span!("compile_time_resolution");

        // These should all be resolved at compile time
        for _ in 0..1000 {
            let _iter = span!("auto_resolution");

            let a1 = {
                let _span = span!("auto_call_1");
                auto()
            };

            let a2 = {
                let _span = span!("auto_call_2");
                auto()
            };

            let a3 = {
                let _span = span!("auto_call_3");
                auto()
            };

            std::hint::black_box((a1, a2, a3));
        }
    }

    // Test address comparison performance
    {
        let _span = span!("address_comparison");

        let auto_addr1 = auto();
        let auto_addr2 = auto();
        let str_addr1 = "param1".into_address();
        let str_addr2 = "param2".into_address();

        for _ in 0..100_000 {
            {
                let _span = span!("auto_comparison");
                let _ = std::hint::black_box(auto_addr1 == auto_addr2);
            }

            {
                let _span = span!("string_comparison");
                let _ = std::hint::black_box(str_addr1 == str_addr2);
            }
        }
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Tracy Auto-Addressing Profiling");
    println!("===============================");

    #[cfg(feature = "tracy")]
    {
        println!("Tracy profiling enabled - connect Tracy profiler now");
        println!("Waiting for connection...\n");

        // Give time to connect Tracy
        std::thread::sleep(std::time::Duration::from_secs(2));

        tracy_client::frame_mark();

        // Run profiling
        profile_address_creation_tracy()?;
        tracy_client::frame_mark();

        profile_context_operations_tracy()?;
        tracy_client::frame_mark();

        profile_mcmc_comparison_tracy()?;
        tracy_client::frame_mark();

        profile_address_resolution_tracy()?;
        tracy_client::frame_mark();

        println!("\nTracy profiling complete!");
        println!("\nKey measurements to examine in Tracy:");
        println!("1. auto_address_creation vs string interning times");
        println!("2. Context operation overhead differences");
        println!("3. MCMC hot path performance gains");
        println!("4. Compile-time resolution verification");
    }

    #[cfg(not(feature = "tracy"))]
    {
        println!("Tracy profiling not enabled!");
        println!("Run with: cargo run --bin profile_tracy_auto --features tracy");
    }

    Ok(())
}
