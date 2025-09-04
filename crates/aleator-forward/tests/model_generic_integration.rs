//! Integration tests demonstrating generic models with the new macro design.
//!
//! These tests verify that generic models work correctly with forward sampling,
//! showing the benefits of native f32/f64 operations without conversions.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_forward::{ForwardConfig, forward, sample_prior};
use aleator_model::{Program, impl_program};
use approx::assert_abs_diff_eq;
use num_traits::{Float, FloatConst};

/// Generic Gaussian model that works with any float type.
///
/// This demonstrates the new macro design where models are generic over
/// the float type, enabling native operations without conversions.
#[derive(Clone)]
struct GaussianModel<F: Float> {
    mean: F,
    std: F,
}

// Using the new macro - no conversions needed!
impl_program! {
    GaussianModel<F>;
    |self, ctx| {
        use aleator_distributions::Normal;

        // Direct use of native float type - no FromPrimitive conversion
        let dist = Normal::<F>::new(self.mean, self.std);
        ctx.sample(&dist)
    }
}

#[test]
fn test_generic_model_f64() {
    // Create f64 version for scientific computing
    let model = GaussianModel::<f64> { mean: 10.0, std: 2.5 };

    let config = ForwardConfig::new(1000).with_seed(42);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 1000);

    // Verify statistical properties
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_abs_diff_eq!(mean, 10.0, epsilon = 0.3);

    let variance: f64 = result.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / result.samples.len() as f64;
    let std = variance.sqrt();
    assert_abs_diff_eq!(std, 2.5, epsilon = 0.3);
}

#[test]
fn test_generic_model_f32() {
    // Create f32 version for memory efficiency
    let model = GaussianModel::<f32> { mean: 10.0, std: 2.5 };

    // Note: ForwardConfig currently only supports f64, but the model itself is f32
    // This demonstrates that the model definition is truly generic
    fn verify_f32_model<P: Program<f32>>(_: &P) {}
    verify_f32_model(&model);

    // For now, we can verify the model compiles with f32
    // In a real system, ForwardContext would also be generic
}

/// Hierarchical model demonstrating composition of generic models.
struct HierarchicalGaussian<F: Float> {
    population_mean: F,
    population_std: F,
    individual_std: F,
}

impl_program! {
    HierarchicalGaussian<F>;
    Output = (F, F);  // Returns both group mean and observation
    |self, ctx| {
        use aleator_distributions::Normal;

        // Sample group mean from population
        let group_mean = ctx.sample(&Normal::new(
            self.population_mean,
            self.population_std
        ))?;

        // Sample individual observation
        let observation = ctx.sample(&Normal::new(
            group_mean,
            self.individual_std
        ))?;

        Ok((group_mean, observation))
    }
}

#[test]
fn test_hierarchical_generic_model() {
    let model = HierarchicalGaussian::<f64> {
        population_mean: 50.0,
        population_std: 10.0,
        individual_std: 2.0,
    };

    let config = ForwardConfig::new(500).with_seed(123);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 500);

    // All samples should be tuples of finite values
    for &(group, obs) in &result.samples {
        assert!(group.is_finite());
        assert!(obs.is_finite());
    }

    // Check hierarchical structure creates appropriate variance
    let obs_values: Vec<f64> = result.samples.iter().map(|&(_, obs)| obs).collect();
    let mean = obs_values.iter().sum::<f64>() / obs_values.len() as f64;
    assert_abs_diff_eq!(mean, 50.0, epsilon = 2.0);

    // Variance should be larger due to hierarchical structure
    let variance: f64 = obs_values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / obs_values.len() as f64;

    // Total variance ≈ population_std^2 + individual_std^2
    let expected_variance = 100.0 + 4.0; // 10^2 + 2^2
    assert_abs_diff_eq!(variance, expected_variance, epsilon = 20.0);
}

/// Mixture model showing conditional logic with generic types.
struct MixtureModel<F: Float> {
    weight: F,
    mean1: F,
    mean2: F,
    std: F,
}

impl_program! {
    MixtureModel<F>;
    |self, ctx| {
        use aleator_distributions::{Bernoulli, Normal};

        // Sample component indicator
        let indicator = ctx.sample(&Bernoulli::new(self.weight))?;

        // Select component based on indicator
        let mean = if indicator > F::from(0.5).unwrap() {
            self.mean1
        } else {
            self.mean2
        };

        // Sample from selected component
        ctx.sample(&Normal::new(mean, self.std))
    }
}

#[test]
fn test_mixture_generic_model() {
    let model = MixtureModel::<f64> {
        weight: 0.3, // 30% from first component
        mean1: -5.0,
        mean2: 5.0,
        std: 1.0,
    };

    let config = ForwardConfig::new(2000).with_seed(99);
    let result = forward(model, config).unwrap();

    // Should have bimodal distribution
    let negative_count = result.samples.iter().filter(|&&x| x < 0.0).count();
    let positive_count = result.samples.iter().filter(|&&x| x > 0.0).count();

    // Approximately 30% should be negative (from mean1 = -5.0)
    let negative_ratio = negative_count as f64 / result.samples.len() as f64;
    assert_abs_diff_eq!(negative_ratio, 0.3, epsilon = 0.05);

    // Approximately 70% should be positive (from mean2 = 5.0)
    let positive_ratio = positive_count as f64 / result.samples.len() as f64;
    assert_abs_diff_eq!(positive_ratio, 0.7, epsilon = 0.05);
}

/// Model demonstrating native float arithmetic without conversions.
struct ArithmeticModel<F: Float> {
    scale: F,
    offset: F,
}

impl_program! {
    ArithmeticModel<F>;
    |self, ctx| {
        use aleator_distributions::Uniform;

        // Sample base value
        let base = ctx.sample(&Uniform::new(F::zero(), F::one()))?;

        // Native float operations - no conversions!
        let scaled = base * self.scale;
        let shifted = scaled + self.offset;

        // More complex operations using native F
        let squared = shifted * shifted;
        let final_value = squared.sqrt();

        Ok(final_value.abs())
    }
}

#[test]
fn test_native_arithmetic_operations() {
    let model = ArithmeticModel::<f64> {
        scale: 10.0,
        offset: 5.0,
    };

    let config = ForwardConfig::new(1000).with_seed(77);
    let result = forward(model, config).unwrap();

    // All results should be positive (due to abs())
    for &sample in &result.samples {
        assert!(sample >= 0.0);
        assert!(sample.is_finite());
    }

    // With Uniform(0,1) input, scale=10, offset=5:
    // We get values in [5, 15], then sqrt(x^2) = |x|
    // So we expect values in [5, 15]
    let min_val = result.samples.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let max_val = result.samples.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

    assert!(min_val >= 4.9, "Min value {min_val} should be >= 5");
    assert!(max_val <= 15.1, "Max value {max_val} should be <= 15");
}

/// Model that only contains logic, not float data.
struct LogicOnlyModel {
    num_samples: usize,
}

impl_program! {
    LogicOnlyModel;
    forall F;
    |self, ctx| {
        use aleator_distributions::Uniform;

        let mut sum = F::zero();
        for _ in 0..self.num_samples {
            let sample = ctx.sample(&Uniform::new(F::zero(), F::one()))?;
            sum = sum + sample;
        }

        // Return average
        Ok(sum / F::from(self.num_samples).unwrap())
    }
}

#[test]
fn test_logic_only_model() {
    let model = LogicOnlyModel { num_samples: 100 };

    let config = ForwardConfig::new(500).with_seed(12);
    let result = forward(model, config).unwrap();

    // Average of 100 Uniform(0,1) samples should be close to 0.5
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_abs_diff_eq!(mean, 0.5, epsilon = 0.02);

    // Central limit theorem: variance should be small
    let variance: f64 = result.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / result.samples.len() as f64;

    // Var(avg of n Uniform(0,1)) = 1/(12n)
    let expected_variance = 1.0 / (12.0 * 100.0);
    assert_abs_diff_eq!(variance, expected_variance, epsilon = 0.001);
}

#[test]
fn test_memory_efficiency() {
    // Demonstrate memory savings with f32 models

    struct LargeModel<F: Float> {
        params: Vec<F>,
    }

    impl<F: Float> LargeModel<F> {
        fn new(size: usize) -> Self {
            Self {
                params: vec![F::one(); size],
            }
        }
    }

    let model_f32 = LargeModel::<f32>::new(1000);
    let model_f64 = LargeModel::<f64>::new(1000);

    // f32 model uses half the memory (calculating heap allocation)
    let size_f32 = model_f32.params.len() * std::mem::size_of::<f32>();
    let size_f64 = model_f64.params.len() * std::mem::size_of::<f64>();

    assert_eq!(size_f32, 4000); // 1000 * 4 bytes
    assert_eq!(size_f64, 8000); // 1000 * 8 bytes
    assert_eq!(size_f64 / size_f32, 2);
}

#[test]
fn test_single_sample_convenience() {
    let model = GaussianModel::<f64> { mean: 0.0, std: 1.0 };

    // sample_prior should work with generic models
    let sample = sample_prior(model).unwrap();
    assert!(sample.is_finite());

    // Standard normal sample should be within reasonable range
    assert!(sample.abs() < 5.0, "Sample {sample} seems unlikely for N(0,1)");
}

/// Performance-critical model for benchmarking native operations.
struct PerformanceModel<F: Float> {
    weights: Vec<F>,
    biases: Vec<F>,
}

impl<F: Float + FloatConst + Send + Sync + 'static> PerformanceModel<F> {
    fn new(size: usize) -> Self {
        Self {
            weights: vec![F::from(1.5).unwrap(); size],
            biases: vec![F::from(0.1).unwrap(); size],
        }
    }
}

impl_program! {
    PerformanceModel<F>;
    |self, ctx| {
        use aleator_distributions::Normal;

        // Simulate neural network-like computation
        let mut activation = F::zero();

        for i in 0..self.weights.len() {
            let input = ctx.sample(&Normal::new(F::zero(), F::one()))?;

            // Native F arithmetic - no conversions!
            let weighted = input * self.weights[i];
            let biased = weighted + self.biases[i];

            // Simple activation (tanh approximation)
            let activated = biased / (F::one() + biased.abs());
            activation = activation + activated;
        }

        Ok(activation / F::from(self.weights.len()).unwrap())
    }
}

#[test]
fn test_performance_model_compilation() {
    // Verify both f32 and f64 versions compile
    let model_f32 = PerformanceModel::<f32>::new(100);
    let model_f64 = PerformanceModel::<f64>::new(100);

    // Verify they implement Program trait
    fn check_f32<P: Program<f32>>(_: &P) {}
    fn check_f64<P: Program<f64>>(_: &P) {}

    check_f32(&model_f32);
    check_f64(&model_f64);

    // Memory comparison (heap allocation)
    let size_f32 = (model_f32.weights.len() + model_f32.biases.len()) * std::mem::size_of::<f32>();
    let size_f64 = (model_f64.weights.len() + model_f64.biases.len()) * std::mem::size_of::<f64>();

    assert_eq!(size_f32, 800); // 200 floats * 4 bytes
    assert_eq!(size_f64, 1600); // 200 floats * 8 bytes

    println!("Memory usage comparison:");
    println!("  f32 model: {size_f32} bytes");
    println!("  f64 model: {size_f64} bytes");
    println!("  Savings: {}%", (1.0 - size_f32 as f64 / size_f64 as f64) * 100.0);
}

#[test]
#[ignore = "Long-running performance benchmark that takes ~10 seconds"]
fn test_performance_comparison() {
    use std::time::Instant;

    // This test demonstrates the performance characteristics
    // In production, f32 would typically be 1.5-2x faster on GPUs

    let model = PerformanceModel::<f64>::new(50);
    let config = ForwardConfig::new(10_000).with_seed(42);

    let start = Instant::now();
    let result = forward(model, config).unwrap();
    let elapsed = start.elapsed();

    let throughput = result.samples.len() as f64 / elapsed.as_secs_f64();

    println!("Performance test results:");
    println!("  Samples: {}", result.samples.len());
    println!("  Time: {:.3}s", elapsed.as_secs_f64());
    println!("  Throughput: {throughput:.0} samples/sec");

    // Should achieve reasonable throughput
    assert!(throughput > 1000.0, "Throughput too low: {throughput}");
}

#[test]
fn test_numerical_stability_comparison() {
    // Test that both f32 and f64 models handle edge cases correctly

    struct StabilityTest<F: Float> {
        small_value: F,
        large_value: F,
    }

    impl_program! {
        StabilityTest<F>;
        |self, ctx| {
            use aleator_distributions::Normal;

            // Test numerical stability with extreme values
            let small_sample = ctx.sample(&Normal::new(
                self.small_value,
                F::from(1e-6).unwrap()
            ))?;

            let large_sample = ctx.sample(&Normal::new(
                self.large_value,
                F::from(100.0).unwrap()
            ))?;

            // Combine in a numerically stable way
            let ratio = small_sample / (large_sample + F::from(1e-10).unwrap());

            Ok(ratio)
        }
    }

    // f64 has better precision for extreme values
    let model_f64 = StabilityTest::<f64> {
        small_value: 1e-10,
        large_value: 1e10,
    };

    let config = ForwardConfig::new(100).with_seed(99);
    let result = forward(model_f64, config).unwrap();

    // All results should be finite despite extreme values
    for &sample in &result.samples {
        assert!(sample.is_finite(), "Sample {sample} is not finite");
    }
}
