//! Performance analysis script for native Rust vs Python binding comparison.

use aleator_benchmarks::native_benchmarks::{
    BenchmarkConfig, BenchmarkRunner,
    challenging::{BananaModel, MultimodalModel, NealsFunnelModel},
    conjugate::{BetaBernoulliModel, GammaExponentialModel, NormalNormalModel},
    standard::{EightSchoolsModel, LinearRegressionModel, LogisticRegressionModel},
};
use std::time::Instant;

fn main() {
    println!("\n{}", "=".repeat(70));
    println!("   ALEATOR NATIVE RUST PERFORMANCE ANALYSIS");
    println!("{}", "=".repeat(70));
    println!("\nAnalyzing NUTS vs MH performance across model categories...\n");

    // Configuration for analysis
    let config = BenchmarkConfig {
        chains: 4,
        warmup: 1000,
        samples: 1000,
        seed: Some(42),
        smart_init: true,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config.clone());

    // Track overall statistics
    let mut total_models = 0;
    let mut nuts_successes = 0;
    let mut mh_successes = 0;
    let mut nuts_total_ess_per_sec = 0.0;
    let mut mh_total_ess_per_sec = 0.0;

    println!("{}", "=".repeat(70));
    println!("CONJUGATE MODELS (Known Analytical Posteriors)");
    println!("{}", "=".repeat(70));

    // Beta-Bernoulli
    {
        total_models += 1;
        println!("\n1. Beta-Bernoulli Model");
        println!("{}", "-".repeat(40));

        let model = BetaBernoulliModel::new(2.0, 2.0);

        let _start = Instant::now();
        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    // Normal-Normal
    {
        total_models += 1;
        println!("\n2. Normal-Normal Model");
        println!("{}", "-".repeat(40));

        let model = NormalNormalModel::new();

        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    // Gamma-Exponential
    {
        total_models += 1;
        println!("\n3. Gamma-Exponential Model");
        println!("{}", "-".repeat(40));

        let model = GammaExponentialModel::new();

        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    println!("\n{}", "=".repeat(70));
    println!("STANDARD STATISTICAL MODELS");
    println!("{}", "=".repeat(70));

    // Eight Schools
    {
        total_models += 1;
        println!("\n4. Eight Schools Model");
        println!("{}", "-".repeat(40));

        let model = EightSchoolsModel::new();

        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    // Logistic Regression
    {
        total_models += 1;
        println!("\n5. Logistic Regression (5D)");
        println!("{}", "-".repeat(40));

        let model = LogisticRegressionModel::new(5);

        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    // Linear Regression
    {
        total_models += 1;
        println!("\n6. Linear Regression (4D)");
        println!("{}", "-".repeat(40));

        let model = LinearRegressionModel::new(4);

        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    println!("\n{}", "=".repeat(70));
    println!("CHALLENGING POSTERIOR GEOMETRIES");
    println!("{}", "=".repeat(70));

    // Neal's Funnel with adjusted config
    {
        total_models += 1;
        println!("\n7. Neal's Funnel (10D)");
        println!("{}", "-".repeat(40));

        let model = NealsFunnelModel::new(10);
        let mut funnel_config = config.clone();
        funnel_config.target_accept = 0.9;
        funnel_config.warmup = 1000;
        let funnel_runner = BenchmarkRunner::new(funnel_config);

        match funnel_runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}, Div={}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat(),
                    results.diagnostics.divergences
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match funnel_runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    // Banana Distribution
    {
        total_models += 1;
        println!("\n8. Banana Distribution");
        println!("{}", "-".repeat(40));

        let model = BananaModel::new();

        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    // Multimodal Mixture
    {
        total_models += 1;
        println!("\n9. Multimodal Mixture");
        println!("{}", "-".repeat(40));

        let model = MultimodalModel::new();

        match runner.run_nuts(&model) {
            Ok(results) => {
                nuts_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                nuts_total_ess_per_sec += ess_per_sec;
                println!(
                    "NUTS: ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("NUTS: ✗ Failed - {}", e),
        }

        match runner.run_mh(&model) {
            Ok(results) => {
                mh_successes += 1;
                let ess_per_sec = results.diagnostics.mean_ess() / results.elapsed_seconds;
                mh_total_ess_per_sec += ess_per_sec;
                println!(
                    "MH:   ✓ ESS={:6.0}, Time={:5.2}s, ESS/sec={:7.0}, R̂={:.3}",
                    results.diagnostics.mean_ess(),
                    results.elapsed_seconds,
                    ess_per_sec,
                    results.diagnostics.max_rhat()
                );
            }
            Err(e) => println!("MH:   ✗ Failed - {}", e),
        }
    }

    // Print summary
    println!("\n{}", "=".repeat(70));
    println!("PERFORMANCE SUMMARY");
    println!("{}", "=".repeat(70));

    println!("\nSuccess Rates:");
    println!(
        "  NUTS: {}/{} models ({:.1}%)",
        nuts_successes,
        total_models,
        100.0 * nuts_successes as f64 / total_models as f64
    );
    println!(
        "  MH:   {}/{} models ({:.1}%)",
        mh_successes,
        total_models,
        100.0 * mh_successes as f64 / total_models as f64
    );

    if nuts_successes > 0 {
        let avg_nuts = nuts_total_ess_per_sec / nuts_successes as f64;
        println!("\nAverage ESS/second:");
        println!("  NUTS: {:.0}", avg_nuts);
    }

    if mh_successes > 0 {
        let avg_mh = mh_total_ess_per_sec / mh_successes as f64;
        println!("  MH:   {:.0}", avg_mh);
    }

    if nuts_successes > 0 && mh_successes > 0 {
        let nuts_avg = nuts_total_ess_per_sec / nuts_successes as f64;
        let mh_avg = mh_total_ess_per_sec / mh_successes as f64;
        println!("\nRelative Efficiency:");
        println!("  NUTS is {:.1}x more efficient than MH", nuts_avg / mh_avg);
    }

    println!("\n{}", "=".repeat(70));
}
