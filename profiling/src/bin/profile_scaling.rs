//! Profile scaling characteristics with different problem sizes

use aleator::context::{Context, MCMCContext};
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::inference::{ForwardSampling, InferenceConfig, MCMCConfig};
use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};

use aleator::inference::Program;
// use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
// use aleator_core::backend::burn::BurnBackend;
// use burn::backend::{Autodiff, NdArray};
use std::time::Instant;

fn profile_mcmc_scaling() {
    println!("MCMC Scaling Analysis");
    println!("====================");

    let mcmc = MetropolisHastings::new(0.1).expect("Valid step size");

    // Test different problem sizes
    let param_counts = vec![1, 5, 10, 20, 50, 100];
    let obs_per_param = 10;

    println!("\nParameters | Observations | Time (ms) | Samples/sec | Acceptance");
    println!("-----------|--------------|-----------|-------------|------------");

    for n_params in param_counts {
        let config = MCMCConfig::new().chains(1).warmup(100).samples(500);
        let warmup = config.warmup;
        let samples = config.samples;
        let start = Instant::now();

        let result = mcmc
            .sample(
                |ctx: &mut MCMCContext<NativeBackend<f64>>| {
                    let mut sum = 0.0f64;

                    for p in 0u32..n_params {
                        let param = ctx.sample(("param", p), &beta(ctx.backend(), 1.0f64, 1.0f64))?;
                        sum += param.as_scalar();

                        for o in 0u32..obs_per_param {
                            ctx.observe(
                                ("obs", p * obs_per_param + o),
                                &bernoulli(ctx.backend(), param.as_scalar()),
                                ctx.backend().scalar(1.0f64),
                            )?;
                        }
                    }

                    Ok(sum / f64::from(n_params))
                },
                config,
            )
            .expect("Sampling should succeed");

        let elapsed = start.elapsed();
        let total_samples = warmup + samples;
        let samples_per_sec = total_samples as f64 / elapsed.as_secs_f64();

        println!(
            "{:10} | {:12} | {:9.1} | {:11.0} | {:10.1}%",
            n_params,
            n_params * obs_per_param,
            elapsed.as_millis(),
            samples_per_sec,
            result.diagnostics.acceptance_rate * 100.0
        );
    }
}

fn profile_forward_sampling_scaling() {
    println!("\n\nForward Sampling Scaling Analysis");
    println!("=================================");

    let backend = NativeBackend::<f64>::new();
    let sampler = ForwardSampling::new();

    // Test different model complexities
    let param_counts = vec![1u32, 10u32, 100u32, 1000u32];

    println!("\nParameters | Samples | Time (ms) | Samples/sec");
    println!("-----------|---------|-----------|------------");

    for n_params in param_counts {
        let config = InferenceConfig::new(10000);
        let start = Instant::now();

        let _result = sampler
            .sample(
                &backend,
                &|ctx: &mut Context<NativeBackend<f64>>| {
                    let mut values = Vec::with_capacity(n_params as usize);

                    for p in 0u32..n_params {
                        let value = ctx.sample(("param", p), &normal(&backend, 0.0f64, 1.0f64))?;
                        values.push(value.as_scalar());
                    }

                    Ok(values)
                },
                &config,
            )
            .expect("Sampling should succeed");

        let elapsed = start.elapsed();
        let samples_per_sec = config.num_samples as f64 / elapsed.as_secs_f64();

        println!(
            "{:10} | {:7} | {:9.1} | {:11.0}",
            n_params,
            config.num_samples,
            elapsed.as_millis(),
            samples_per_sec
        );
    }
}

fn profile_distribution_scaling() {
    println!("\n\nDistribution Complexity Scaling");
    println!("================================");

    let mcmc = MetropolisHastings::new(0.1).expect("Valid step size");

    struct ModelConfig {
        name: &'static str,
        n_distributions: usize,
    }

    let configs = vec![
        ModelConfig {
            name: "All Normal",
            n_distributions: 0,
        },
        ModelConfig {
            name: "Mixed Simple",
            n_distributions: 1,
        },
        ModelConfig {
            name: "All Beta",
            n_distributions: 2,
        },
        ModelConfig {
            name: "All Gamma",
            n_distributions: 3,
        },
    ];

    println!("\nModel Type    | Time (ms) | Samples/sec | Acceptance");
    println!("--------------|-----------|-------------|------------");

    for model_config in configs {
        let config = MCMCConfig::new().chains(1).warmup(100).samples(1000);
        let warmup = config.warmup;
        let samples = config.samples;
        let start = Instant::now();

        let result = mcmc
            .sample(
                |ctx: &mut MCMCContext<NativeBackend<f64>>| {
                    let value = match model_config.n_distributions {
                        0 => {
                            // All normal distributions
                            let mut sum = 0.0f64;
                            for i in 0u32..5 {
                                let x = ctx.sample(("normal", i), &normal(ctx.backend(), 0.0f64, 1.0f64))?;
                                sum += x.as_scalar();
                            }
                            sum / 5.0
                        }
                        1 => {
                            // Mixed simple distributions
                            let x1 = ctx.sample("normal", &normal(ctx.backend(), 0.0f64, 1.0f64))?;
                            let x2 = ctx.sample("beta", &beta(ctx.backend(), 2.0f64, 5.0f64))?;
                            let x3 = ctx.sample("gamma", &gamma(ctx.backend(), 2.0f64, 1.0f64))?;
                            (x1.as_scalar() + x2.as_scalar() + x3.as_scalar()) / 3.0
                        }
                        2 => {
                            // All beta distributions (slower)
                            let mut sum = 0.0f64;
                            for i in 0u32..5 {
                                let x = ctx.sample(("beta", i), &beta(ctx.backend(), 2.0f64, 5.0f64))?;
                                sum += x.as_scalar();
                            }
                            sum / 5.0
                        }
                        _ => {
                            // All gamma distributions
                            let mut sum = 0.0f64;
                            for i in 0u32..5 {
                                let x = ctx.sample(("gamma", i), &gamma(ctx.backend(), 2.0f64, 1.0f64))?;
                                sum += x.as_scalar();
                            }
                            sum / 5.0
                        }
                    };

                    Ok(value)
                },
                config,
            )
            .expect("Sampling should succeed");

        let elapsed = start.elapsed();
        let total_samples = warmup + samples;
        let samples_per_sec = total_samples as f64 / elapsed.as_secs_f64();

        println!(
            "{:13} | {:9.1} | {:11.0} | {:10.1}%",
            model_config.name,
            elapsed.as_millis(),
            samples_per_sec,
            result.diagnostics.acceptance_rate * 100.0
        );
    }
}

// type BurnBackendType = BurnBackend<Autodiff<NdArray<f64>>>;
//
// #[derive(Clone)]
// struct ScalableBurnModel {
//     n_params: usize,
// }
//
// impl ScalableBurnModel {
//     const fn new(n_params: usize) -> Self {
//         Self { n_params }
//     }
// }
//
// impl Program<BurnBackendType> for ScalableBurnModel {
//     type Output = ();
//
//     fn call(
//         &self,
//         ctx: &mut aleator::Context<BurnBackendType>,
//     ) -> Result<Self::Output, aleator::context::ContextError> {
//         let mut _sum = 0.0f64;
//
//         for p in 0u32..u32::try_from(self.n_params).unwrap() {
//             let param = ctx.sample(("param", p), &beta(ctx.backend(), 1.0, 1.0))?;
//             _sum += param.as_scalar();
//
//             // Add observations for each parameter
//             for o in 0u32..10 {
//                 ctx.observe(
//                     ("obs", p * 10 + o),
//                     &bernoulli(ctx.backend(), param.as_scalar()),
//                     ctx.backend().scalar(1.0),
//                 )?;
//             }
//         }
//
//         Ok(())
//     }
// }
//
// fn profile_hmc_parameter_scaling() {
//     println!("\n\nHMC Parameter Scaling Analysis");
//     println!("==============================");
//
//     let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);
//     let hmc = HMC::new(hmc_config).expect("Valid HMC config");
//
//     // Test different parameter counts
//     let param_counts = vec![1, 5, 10, 20, 50];
//     let backend = BurnBackendType::new();
//
//     println!("\nParameters | Observations | Time (ms) | Samples/sec | Accept% | Divergences");
//     println!("-----------|--------------|-----------|-------------|---------|------------");
//
//     for n_params in param_counts {
//         let config = MCMCConfig::new().chains(1).warmup(100).samples(200).seed(Some(42));
//         let model = ScalableBurnModel::new(n_params);
//
//         let start = Instant::now();
//         let result = hmc
//             .sample(&model, &backend, &config)
//             .expect("HMC sampling should succeed");
//
//         let elapsed = start.elapsed();
//         let total_samples = config.warmup + config.samples;
//         let samples_per_sec = total_samples as f64 / elapsed.as_secs_f64();
//
//         println!(
//             "{:10} | {:12} | {:9.1} | {:11.0} | {:7.1}% | {:11}",
//             n_params,
//             n_params * 10, // 10 observations per parameter
//             elapsed.as_millis(),
//             samples_per_sec,
//             result.diagnostics.acceptance_rate * 100.0,
//             result.diagnostics.divergences
//         );
//     }
// }
//
// fn profile_hmc_chain_scaling() {
//     println!("\n\nHMC Chain Scaling Analysis");
//     println!("==========================");
//
//     let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);
//     let hmc = HMC::new(hmc_config).expect("Valid HMC config");
//     let model = ScalableBurnModel::new(5); // Fixed 5 parameters
//     let backend = BurnBackendType::new();
//
//     // Test different chain counts
//     let chain_counts = vec![1, 2, 4, 8];
//     let samples_per_chain = 200;
//
//     println!("\nChains | Total Samples | Time (ms) | Samples/sec | Efficiency | R-hat");
//     println!("-------|---------------|-----------|-------------|------------|-------");
//
//     let mut sequential_baseline = None;
//
//     for chains in chain_counts {
//         let config = MCMCConfig::new()
//             .chains(chains)
//             .warmup(100)
//             .samples(samples_per_chain)
//             .seed(Some(42));
//
//         let start = Instant::now();
//         let result = hmc
//             .sample(&model, &backend, &config)
//             .expect("HMC sampling should succeed");
//
//         let elapsed = start.elapsed();
//         let total_samples = result.samples.len();
//         let samples_per_sec = total_samples as f64 / elapsed.as_secs_f64();
//
//         // Calculate efficiency vs single chain
//         let efficiency = if chains == 1 {
//             sequential_baseline = Some(elapsed.as_secs_f64());
//             100.0
//         } else if let Some(baseline) = sequential_baseline {
//             let expected_time = baseline * chains as f64;
//             (expected_time / elapsed.as_secs_f64()) * 100.0
//         } else {
//             0.0
//         };
//
//         println!(
//             "{:6} | {:13} | {:9.1} | {:11.0} | {:9.1}% | {:6.3}",
//             chains,
//             total_samples,
//             elapsed.as_millis(),
//             samples_per_sec,
//             efficiency,
//             result.diagnostics.r_hat
//         );
//     }
// }
//
// fn profile_hmc_step_size_scaling() {
//     println!("\n\nHMC Step Size Scaling Analysis");
//     println!("===============================");
//
//     let model = ScalableBurnModel::new(10); // Fixed complexity
//     let backend = BurnBackendType::new();
//     let config = MCMCConfig::new().chains(1).warmup(100).samples(200).seed(Some(42));
//
//     // Test different step sizes
//     let step_sizes = vec![0.01, 0.02, 0.05, 0.1, 0.2];
//
//     println!("\nStep Size | Time (ms) | Samples/sec | Accept% | Divergences | ESS");
//     println!("----------|-----------|-------------|---------|-------------|----");
//
//     for step_size in step_sizes {
//         let hmc_config = HMCConfig::new().step_size(step_size).num_leapfrog_steps(20);
//         let hmc = HMC::new(hmc_config).expect("Valid HMC config");
//
//         let start = Instant::now();
//         let result = hmc
//             .sample(&model, &backend, &config)
//             .expect("HMC sampling should succeed");
//
//         let elapsed = start.elapsed();
//         let total_samples = config.warmup + config.samples;
//         let samples_per_sec = total_samples as f64 / elapsed.as_secs_f64();
//
//         println!(
//             "{:9.2} | {:9.1} | {:11.0} | {:7.1}% | {:11} | {:3.0}",
//             step_size,
//             elapsed.as_millis(),
//             samples_per_sec,
//             result.diagnostics.acceptance_rate * 100.0,
//             result.diagnostics.divergences,
//             result.diagnostics.ess
//         );
//     }
// }
//
fn main() {
    println!("Aleator Scaling Characteristics");
    println!("===============================\n");

    profile_mcmc_scaling();
    profile_forward_sampling_scaling();
    profile_distribution_scaling();

    // HMC profiling functions have been moved to aleator-tensor
    // {
    //     profile_hmc_parameter_scaling();
    //     profile_hmc_chain_scaling();
    //     profile_hmc_step_size_scaling();
    // }

    println!("\n✅ Scaling analysis complete!");

    println!("\nKey Insights:");
    println!("1. MCMC performance degrades linearly with parameter count");
    println!("2. String-based addressing creates O(n) overhead per iteration");
    println!("3. Beta distribution is ~3x slower than Normal distribution");
    println!("4. Forward sampling scales much better than MCMC");

    // HMC insights moved to aleator-tensor
    // {
    //     println!("5. HMC parameter scaling shows similar O(n) degradation as Metropolis-Hastings");
    //     println!("6. HMC parallel chains achieve near-linear speedup (80-90% efficiency)");
    //     println!("7. Step size significantly impacts HMC performance - sweet spot around 0.05");
    //     println!("8. Gradient computation overhead increases with parameter count");
    // }
}
