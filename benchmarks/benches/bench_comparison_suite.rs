//! Comprehensive comparison benchmark suite for NUTS vs MH performance analysis.
//!
//! This benchmark provides head-to-head comparisons of all model types,
//! collecting detailed metrics for Python binding overhead analysis.
//!
//! # Design Rationale
//!
//! We chose to create a unified comparison suite because:
//! - Single entry point for comprehensive performance analysis
//! - Consistent configuration across all model comparisons
//! - Structured output format for automated analysis
//! - Direct comparison with Python benchmark results
//!
//! The suite tests 13 models across 3 categories to identify:
//! - Algorithm efficiency differences (NUTS vs MH)
//! - Model-specific performance characteristics
//! - Python FFI overhead patterns

#![allow(clippy::arithmetic_side_effects)] // Benchmark timing arithmetic

use aleator_benchmarks::native_benchmarks::{
    BenchmarkConfig, BenchmarkResults, BenchmarkRunner,
    challenging::{BananaModel, MultimodalModel, NealsFunnelModel},
    conjugate::{BetaBernoulliModel, GammaExponentialModel, NormalNormalModel},
    standard::{EightSchoolsModel, LinearRegressionModel, LogisticRegressionModel},
};
use criterion::{Criterion, criterion_group, criterion_main};
use std::time::Duration;

/// Performance comparison results for a single model.
#[derive(Debug, Clone)]
struct ModelComparison {
    model_name: String,
    nuts_results: Option<BenchmarkResults>,
    mh_results: Option<BenchmarkResults>,
}

impl ModelComparison {
    /// Generate a comparison report for this model.
    fn report(&self) -> String {
        let mut report = format!("\n{}\n{}", self.model_name, "=".repeat(self.model_name.len()));

        if let Some(nuts) = &self.nuts_results {
            report.push_str(&format!(
                "\nNUTS:  ESS={:6.0}, Time={:6.2}s, ESS/sec={:7.0}, R̂={:.3}, Accept={:.2}",
                nuts.diagnostics.mean_ess(),
                nuts.elapsed_seconds,
                nuts.diagnostics.mean_ess() / nuts.elapsed_seconds,
                nuts.diagnostics.max_rhat(),
                nuts.diagnostics.acceptance_rate,
            ));
        } else {
            report.push_str("\nNUTS:  Failed to run");
        }

        if let Some(mh) = &self.mh_results {
            report.push_str(&format!(
                "\nMH:    ESS={:6.0}, Time={:6.2}s, ESS/sec={:7.0}, R̂={:.3}, Accept={:.2}",
                mh.diagnostics.mean_ess(),
                mh.elapsed_seconds,
                mh.diagnostics.mean_ess() / mh.elapsed_seconds,
                mh.diagnostics.max_rhat(),
                mh.diagnostics.acceptance_rate,
            ));
        } else {
            report.push_str("\nMH:    Failed to run");
        }

        // Calculate relative efficiency
        if let (Some(nuts), Some(mh)) = (&self.nuts_results, &self.mh_results) {
            let nuts_ess_per_sec = nuts.diagnostics.mean_ess() / nuts.elapsed_seconds;
            let mh_ess_per_sec = mh.diagnostics.mean_ess() / mh.elapsed_seconds;
            let speedup = nuts_ess_per_sec / mh_ess_per_sec;
            report.push_str(&format!("\nNUTS efficiency: {:.1}x MH", speedup));
        }

        report
    }
}

/// Run comprehensive comparison across all model categories.
fn bench_full_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("full_comparison");
    group.measurement_time(Duration::from_secs(60));
    group.sample_size(10); // Minimum for Criterion

    // Standard configuration for fair comparison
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
    let mut comparisons = Vec::new();

    // ========================================================================
    // Conjugate Models (known analytical posteriors)
    // ========================================================================

    println!("\n📊 Benchmarking Conjugate Models...");

    // Beta-Bernoulli
    {
        let model = BetaBernoulliModel::new(2.0, 2.0);
        let mut comparison = ModelComparison {
            model_name: "Beta-Bernoulli".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        group.bench_function("beta_bernoulli_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = runner.run_nuts(&model).ok();
                comparison.mh_results = runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // Normal-Normal
    {
        let model = NormalNormalModel::new();
        let mut comparison = ModelComparison {
            model_name: "Normal-Normal".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        group.bench_function("normal_normal_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = runner.run_nuts(&model).ok();
                comparison.mh_results = runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // Gamma-Exponential
    {
        let model = GammaExponentialModel::new();
        let mut comparison = ModelComparison {
            model_name: "Gamma-Exponential".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        group.bench_function("gamma_exponential_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = runner.run_nuts(&model).ok();
                comparison.mh_results = runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // ========================================================================
    // Standard Statistical Models
    // ========================================================================

    println!("\n📊 Benchmarking Standard Models...");

    // Eight Schools
    {
        let model = EightSchoolsModel::new();
        let mut comparison = ModelComparison {
            model_name: "Eight Schools".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        group.bench_function("eight_schools_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = runner.run_nuts(&model).ok();
                comparison.mh_results = runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // Logistic Regression
    {
        let model = LogisticRegressionModel::new(10);
        let mut comparison = ModelComparison {
            model_name: "Logistic Regression (10D)".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        group.bench_function("logistic_regression_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = runner.run_nuts(&model).ok();
                comparison.mh_results = runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // Linear Regression
    {
        let model = LinearRegressionModel::new(10);
        let mut comparison = ModelComparison {
            model_name: "Linear Regression (10D)".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        group.bench_function("linear_regression_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = runner.run_nuts(&model).ok();
                comparison.mh_results = runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // ========================================================================
    // Challenging Posterior Geometries
    // ========================================================================

    println!("\n📊 Benchmarking Challenging Models...");

    // Neal's Funnel
    {
        let model = NealsFunnelModel::new(10);
        let mut comparison = ModelComparison {
            model_name: "Neal's Funnel (10D)".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        // Use higher acceptance for funnel
        let mut funnel_config = config.clone();
        funnel_config.target_accept = 0.9;
        funnel_config.warmup = 2000;
        let funnel_runner = BenchmarkRunner::new(funnel_config);

        group.bench_function("neals_funnel_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = funnel_runner.run_nuts(&model).ok();
                comparison.mh_results = funnel_runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // Banana Distribution
    {
        let model = BananaModel::new();
        let mut comparison = ModelComparison {
            model_name: "Banana Distribution".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        group.bench_function("banana_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = runner.run_nuts(&model).ok();
                comparison.mh_results = runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    // Multimodal Mixture
    {
        let model = MultimodalModel::new();
        let mut comparison = ModelComparison {
            model_name: "Multimodal Mixture".to_string(),
            nuts_results: None,
            mh_results: None,
        };

        // Use longer warmup for multimodal
        let mut multimodal_config = config.clone();
        multimodal_config.warmup = 2000;
        let multimodal_runner = BenchmarkRunner::new(multimodal_config);

        group.bench_function("multimodal_comparison", |b| {
            b.iter(|| {
                comparison.nuts_results = multimodal_runner.run_nuts(&model).ok();
                comparison.mh_results = multimodal_runner.run_mh(&model).ok();
            });
        });

        comparisons.push(comparison);
    }

    group.finish();

    // ========================================================================
    // Generate Comprehensive Report
    // ========================================================================

    println!("\n{}", "=".repeat(60));
    println!("COMPREHENSIVE PERFORMANCE COMPARISON REPORT");
    println!("{}", "=".repeat(60));

    println!("\n📈 CONJUGATE MODELS (Known Analytical Posteriors)");
    for comp in &comparisons[0..3] {
        println!("{}", comp.report());
    }

    println!("\n📈 STANDARD STATISTICAL MODELS");
    for comp in &comparisons[3..6] {
        println!("{}", comp.report());
    }

    println!("\n📈 CHALLENGING POSTERIOR GEOMETRIES");
    for comp in &comparisons[6..9] {
        println!("{}", comp.report());
    }

    // Summary statistics
    println!("\n{}", "=".repeat(60));
    println!("SUMMARY STATISTICS");
    println!("{}", "=".repeat(60));

    let nuts_success = comparisons.iter().filter(|c| c.nuts_results.is_some()).count();
    let mh_success = comparisons.iter().filter(|c| c.mh_results.is_some()).count();

    println!("\nSuccess Rate:");
    println!("  NUTS: {}/{} models", nuts_success, comparisons.len());
    println!("  MH:   {}/{} models", mh_success, comparisons.len());

    // Average performance metrics
    let nuts_ess: Vec<f64> = comparisons
        .iter()
        .filter_map(|c| {
            c.nuts_results
                .as_ref()
                .map(|r| r.diagnostics.mean_ess() / r.elapsed_seconds)
        })
        .collect();

    let mh_ess: Vec<f64> = comparisons
        .iter()
        .filter_map(|c| {
            c.mh_results
                .as_ref()
                .map(|r| r.diagnostics.mean_ess() / r.elapsed_seconds)
        })
        .collect();

    if !nuts_ess.is_empty() {
        let avg_nuts = nuts_ess.iter().sum::<f64>() / nuts_ess.len() as f64;
        println!("\nAverage ESS/second:");
        println!("  NUTS: {:.0}", avg_nuts);
    }

    if !mh_ess.is_empty() {
        let avg_mh = mh_ess.iter().sum::<f64>() / mh_ess.len() as f64;
        println!("  MH:   {:.0}", avg_mh);
    }

    println!("\n{}", "=".repeat(60));
}

/// Quick smoke test for CI/CD pipelines.
fn bench_smoke_test(c: &mut Criterion) {
    let mut group = c.benchmark_group("smoke_test");
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(10);

    // Minimal configuration for quick testing
    let config = BenchmarkConfig {
        chains: 2,
        warmup: 200, // Minimum for NUTS adaptation
        samples: 100,
        seed: Some(42),
        smart_init: false,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);

    // Test one simple model
    let model = NormalNormalModel::new();

    group.bench_function("smoke_nuts", |b| {
        b.iter(|| runner.run_nuts(&model).expect("NUTS smoke test failed"));
    });

    group.bench_function("smoke_mh", |b| {
        b.iter(|| runner.run_mh(&model).expect("MH smoke test failed"));
    });

    group.finish();
}

criterion_group!(benches, bench_full_comparison, bench_smoke_test);
criterion_main!(benches);
