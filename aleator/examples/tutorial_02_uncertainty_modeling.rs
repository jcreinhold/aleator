//! # Tutorial 2: Modeling Uncertainty
#![allow(
    clippy::cast_precision_loss,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]
//!
//! In this tutorial, we will learn how to model measurement uncertainty using Gaussian
//! (Normal) distributions. By the end, you'll understand how to represent uncertain
//! measurements, combine uncertainties, and visualize the range of plausible values.
//!
//! ## What you'll build
//!
//! Uncertainty models that:
//! - Simulate measurement uncertainty (e.g., height, weight, temperature)
//! - Combine multiple uncertain measurements
//! - Calculate confidence intervals
//! - Demonstrate how uncertainty propagates through calculations
//!
//! ## Expected Final Output
//! ```text
//! Height measurements: 175.2 ± 2.1 cm (range: 171.1 - 179.3 cm)
//! Weight measurements: 68.5 ± 1.8 kg (range: 64.9 - 72.1 kg)
//! BMI (calculated): 22.3 ± 0.5 (range: 21.3 - 23.3)
//! ```

use aleator::context::Context;
use aleator::inference::{InferenceConfig, InferenceError, infer};
use aleator::normal;
use aleator_core::backend::{NativeBackend, TensorOps};

/// Represents a measurement with uncertainty
#[derive(Debug, Clone)]
pub struct UncertainMeasurement {
    /// Mean of the measurement
    pub mean: f64,
    /// Standard deviation of the measurement
    pub std_dev: f64,
    /// Unit of measurement
    pub unit: String,
    /// Sample values generated from the distribution
    pub samples: Vec<f64>,
}

impl UncertainMeasurement {
    /// Create a new uncertain measurement with given mean and standard deviation
    pub fn new(mean: f64, std_dev: f64, unit: &str) -> Self {
        Self {
            mean,
            std_dev,
            unit: unit.to_string(),
            samples: Vec::new(),
        }
    }

    /// Generate samples from this uncertain measurement
    ///
    /// # Errors
    /// Returns `InferenceError` if sampling fails or if distribution creation fails.
    ///
    /// # Panics
    /// Panics if the Normal distribution cannot be created with the given parameters.
    pub fn generate_samples(&mut self, num_samples: usize) -> Result<(), InferenceError> {
        let result = infer(
            |ctx: &mut Context<NativeBackend<f64>>| {
                let measurement = ctx.sample("measurement", &normal(ctx.backend(), self.mean, self.std_dev))?;
                Ok(measurement.as_scalar())
            },
            InferenceConfig::new(num_samples),
        )?;

        self.samples = result.samples;
        Ok(())
    }

    /// Calculate the sample mean
    pub fn sample_mean(&self) -> f64 {
        self.samples.iter().sum::<f64>() / self.samples.len() as f64
    }

    /// Calculate the sample standard deviation
    pub fn sample_std_dev(&self) -> f64 {
        let mean = self.sample_mean();
        let variance = self.samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (self.samples.len() - 1) as f64;
        variance.sqrt()
    }

    /// Get the 95% confidence interval (approximately mean ± 2*`std_dev`)
    pub fn confidence_interval_95(&self) -> (f64, f64) {
        let mean = self.sample_mean();
        let std_dev = self.sample_std_dev();
        (1.96f64.mul_add(-std_dev, mean), 1.96f64.mul_add(std_dev, mean))
    }

    /// Get the range of samples (min, max)
    pub fn sample_range(&self) -> (f64, f64) {
        let min = self.samples.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max = self.samples.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        (min, max)
    }

    /// Create a summary string
    pub fn summary(&self) -> String {
        if self.samples.is_empty() {
            return format!("No samples generated for {}", self.unit);
        }

        let mean = self.sample_mean();
        let std_dev = self.sample_std_dev();
        let (ci_low, ci_high) = self.confidence_interval_95();

        format!(
            "{:.1} ± {:.1} {} (95% CI: {:.1} - {:.1})",
            mean, std_dev, self.unit, ci_low, ci_high
        )
    }
}

/// Model height measurements with uncertainty
///
/// # Errors
/// Returns `InferenceError` if sample generation fails.
pub fn model_height_measurements() -> Result<UncertainMeasurement, InferenceError> {
    // Step 1: Create a height measurement model
    // Real-world scenario: measuring someone's height multiple times
    // True height: 175 cm, measurement uncertainty: ±2 cm
    let mut height = UncertainMeasurement::new(175.0, 2.0, "cm");

    // Step 2: Generate multiple measurements
    height.generate_samples(100)?;

    Ok(height)
}

/// Model weight measurements with uncertainty
///
/// # Errors
/// Returns `InferenceError` if sample generation fails.
pub fn model_weight_measurements() -> Result<UncertainMeasurement, InferenceError> {
    // Real-world scenario: weighing someone multiple times
    // True weight: 68 kg, scale uncertainty: ±1.5 kg
    let mut weight = UncertainMeasurement::new(68.0, 1.5, "kg");
    weight.generate_samples(100)?;

    Ok(weight)
}

/// Calculate BMI with uncertainty propagation
///
/// # Errors
/// Returns `InferenceError` if the input measurements have no samples.
pub fn calculate_bmi_with_uncertainty(
    height_cm: &UncertainMeasurement,
    weight_kg: &UncertainMeasurement,
) -> Result<UncertainMeasurement, InferenceError> {
    // BMI = weight (kg) / (height (m))^2
    // We need to propagate uncertainty through this calculation

    if height_cm.samples.is_empty() || weight_kg.samples.is_empty() {
        return Err(InferenceError::Context(aleator::context::ContextError::InvalidState(
            "No samples available".to_string(),
        )));
    }

    // Calculate BMI for each pair of height/weight samples
    let mut bmi_samples = Vec::new();
    for (&height_cm_val, &weight_kg_val) in height_cm.samples.iter().zip(weight_kg.samples.iter()) {
        let height_m = height_cm_val / 100.0; // Convert cm to m
        let bmi = weight_kg_val / (height_m * height_m);
        bmi_samples.push(bmi);
    }

    // Calculate mean and std dev of BMI samples
    let bmi_mean = bmi_samples.iter().sum::<f64>() / bmi_samples.len() as f64;
    let bmi_variance =
        bmi_samples.iter().map(|&x| (x - bmi_mean).powi(2)).sum::<f64>() / (bmi_samples.len() - 1) as f64;
    let bmi_std_dev = bmi_variance.sqrt();

    let mut bmi = UncertainMeasurement::new(bmi_mean, bmi_std_dev, "kg/m²");
    bmi.samples = bmi_samples;

    Ok(bmi)
}

/// Demonstrate measurement precision vs accuracy
///
/// # Errors
/// Returns `InferenceError` if any sample generation fails.
pub fn demonstrate_precision_vs_accuracy() -> Result<(), InferenceError> {
    println!("=== Precision vs Accuracy ===");
    println!("Precision: How close repeated measurements are to each other");
    println!("Accuracy: How close measurements are to the true value\n");

    // High precision, high accuracy (good instrument)
    let mut precise_accurate = UncertainMeasurement::new(100.0, 0.5, "units");
    precise_accurate.generate_samples(20)?;
    println!("High precision, high accuracy: {}", precise_accurate.summary());

    // High precision, low accuracy (systematic error)
    let mut precise_inaccurate = UncertainMeasurement::new(105.0, 0.5, "units");
    precise_inaccurate.generate_samples(20)?;
    println!("High precision, low accuracy: {}", precise_inaccurate.summary());

    // Low precision, high accuracy (random error)
    let mut imprecise_accurate = UncertainMeasurement::new(100.0, 3.0, "units");
    imprecise_accurate.generate_samples(20)?;
    println!("Low precision, high accuracy: {}", imprecise_accurate.summary());

    // Low precision, low accuracy (both errors)
    let mut imprecise_inaccurate = UncertainMeasurement::new(105.0, 3.0, "units");
    imprecise_inaccurate.generate_samples(20)?;
    println!("Low precision, low accuracy: {}", imprecise_inaccurate.summary());

    println!("\nTrue value: 100.0 units");
    println!("Notice how precision affects the ± value, accuracy affects the mean");

    Ok(())
}

/// Demonstrate how sample size affects uncertainty estimates
///
/// # Errors
/// Returns `InferenceError` if any sample generation fails.
pub fn demonstrate_sample_size_effects() -> Result<(), InferenceError> {
    println!("=== Effect of Sample Size on Uncertainty Estimates ===");
    println!("More samples give better estimates of the true uncertainty\n");

    let true_mean = 50.0;
    let true_std_dev = 5.0;
    let sample_sizes = vec![10, 50, 100, 500, 1000];

    for &size in &sample_sizes {
        let mut measurement = UncertainMeasurement::new(true_mean, true_std_dev, "units");
        measurement.generate_samples(size)?;

        let estimated_mean = measurement.sample_mean();
        let estimated_std_dev = measurement.sample_std_dev();

        println!(
            "Sample size: {size:>4} | Estimated mean: {estimated_mean:.2} | Estimated std dev: {estimated_std_dev:.2}"
        );
    }

    println!("\nTrue values: mean = {true_mean:.1}, std dev = {true_std_dev:.1}");
    println!("Notice how estimates improve with more samples");

    Ok(())
}

/// Main function to run the uncertainty modeling tutorial
///
/// Run this example with: `cargo run --example tutorial_03_uncertainty_modeling`
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_uncertainty_tutorial()?;
    Ok(())
}

/// Tutorial example: Run the uncertainty modeling tutorial
///
/// # Errors
/// Returns `InferenceError` if any measurement modeling or calculation fails.
pub fn run_uncertainty_tutorial() -> Result<(), InferenceError> {
    println!("=== Tutorial 3: Modeling Uncertainty ===\n");

    // Step 1: Model individual measurements
    println!("Step 1: Modeling individual measurements with uncertainty");

    let height = model_height_measurements()?;
    println!("Height measurements: {}", height.summary());

    let weight = model_weight_measurements()?;
    println!("Weight measurements: {}", weight.summary());

    // Step 2: Combine measurements (uncertainty propagation)
    println!("\nStep 2: Combining measurements - BMI calculation");
    let bmi = calculate_bmi_with_uncertainty(&height, &weight)?;
    println!("BMI (calculated): {}", bmi.summary());

    // Show some individual samples
    println!("\nSample BMI calculations:");
    for i in 0..5 {
        let h = height.samples[i];
        let w = weight.samples[i];
        let b = bmi.samples[i];
        println!("  Height: {h:.1} cm, Weight: {w:.1} kg → BMI: {b:.2}");
    }

    // Step 3: Demonstrate key concepts
    println!("\n=== Step 3: Key Concepts ===");

    // Temperature sensors comparison
    println!("\nComparing temperature sensors:");
    let mut sensor_a = UncertainMeasurement::new(23.0, 0.2, "°C");
    sensor_a.generate_samples(50)?;
    println!("High-quality sensor: {}", sensor_a.summary());

    let mut sensor_b = UncertainMeasurement::new(23.0, 1.0, "°C");
    sensor_b.generate_samples(50)?;
    println!("Low-quality sensor: {}", sensor_b.summary());

    // Step 4: Advanced concepts
    println!();
    demonstrate_precision_vs_accuracy()?;

    println!();
    demonstrate_sample_size_effects()?;

    println!("\n=== Tutorial Complete! ===");
    println!("You have successfully modeled measurement uncertainty!");
    println!("Key insights:");
    println!("- All real measurements have uncertainty");
    println!("- Uncertainty propagates through calculations");
    println!("- More samples give better uncertainty estimates");
    println!("- Precision (repeatability) ≠ Accuracy (correctness)\n");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_uncertain_measurement_creation() {
        let measurement = UncertainMeasurement::new(100.0, 5.0, "cm");
        assert_eq!(measurement.mean, 100.0);
        assert_eq!(measurement.std_dev, 5.0);
        assert_eq!(measurement.unit, "cm");
        assert!(measurement.samples.is_empty());
    }

    #[test]
    fn test_sample_generation() {
        let mut measurement = UncertainMeasurement::new(100.0, 5.0, "cm");
        measurement.generate_samples(50).unwrap();

        assert_eq!(measurement.samples.len(), 50);

        // Sample mean should be close to true mean
        let sample_mean = measurement.sample_mean();
        assert_relative_eq!(sample_mean, 100.0, epsilon = 2.0);

        // Sample std dev should be close to true std dev
        let sample_std_dev = measurement.sample_std_dev();
        assert_relative_eq!(sample_std_dev, 5.0, epsilon = 2.0);
    }

    #[test]
    fn test_confidence_interval() {
        let mut measurement = UncertainMeasurement::new(100.0, 5.0, "cm");
        measurement.generate_samples(1000).unwrap();

        let (ci_low, ci_high) = measurement.confidence_interval_95();

        // 95% CI should contain approximately 95% of samples
        let count_in_ci = measurement
            .samples
            .iter()
            .filter(|&&x| x >= ci_low && x <= ci_high)
            .count();
        let fraction_in_ci = count_in_ci as f64 / measurement.samples.len() as f64;

        // Should be approximately 95% (with some tolerance)
        assert!(fraction_in_ci > 0.90 && fraction_in_ci < 0.98);
    }

    #[test]
    fn test_bmi_calculation() {
        let mut height = UncertainMeasurement::new(175.0, 1.0, "cm");
        height.generate_samples(100).unwrap();

        let mut weight = UncertainMeasurement::new(70.0, 1.0, "kg");
        weight.generate_samples(100).unwrap();

        let bmi = calculate_bmi_with_uncertainty(&height, &weight).unwrap();

        // Expected BMI: 70 / (1.75)^2 ≈ 22.86
        assert_relative_eq!(bmi.sample_mean(), 22.86, epsilon = 0.5);
        assert_eq!(bmi.samples.len(), 100);
    }

    #[test]
    fn test_height_weight_models() {
        let height = model_height_measurements().unwrap();
        assert_eq!(height.samples.len(), 100);
        assert_relative_eq!(height.sample_mean(), 175.0, epsilon = 1.0);

        let weight = model_weight_measurements().unwrap();
        assert_eq!(weight.samples.len(), 100);
        assert_relative_eq!(weight.sample_mean(), 68.0, epsilon = 1.0);
    }

    #[test]
    fn test_tutorial_runs_without_error() {
        run_uncertainty_tutorial().unwrap();
    }
}
