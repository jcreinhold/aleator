//! # Tutorial 3: Linear Predictions with Uncertainty
#![allow(
    clippy::cast_precision_loss,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]
//!
//! In this tutorial, we will create a simple linear regression model to make predictions
//! with uncertainty. By the end, you'll understand how to model relationships between
//! variables, generate predictions, and quantify prediction uncertainty.
//!
//! ## What you'll build
//!
//! A prediction model that:
//! - Models linear relationships between variables (e.g., height vs weight)
//! - Generates predictions with uncertainty bounds
//! - Simulates noisy observations
//! - Demonstrates forward sampling for predictive modeling
//!
//! ## Expected Final Output
//! ```text
//! Linear Model: weight = 0.85 * height - 75.2 (± 3.1 kg noise)
//!
//! Predictions:
//! Height: 160 cm → Weight: 60.8 ± 3.1 kg (range: 54.7 - 66.9 kg)
//! Height: 170 cm → Weight: 69.3 ± 3.1 kg (range: 63.2 - 75.4 kg)
//! Height: 180 cm → Weight: 77.8 ± 3.1 kg (range: 71.7 - 83.9 kg)
//! ```

use aleator::context::Context;
use aleator::inference::{InferenceConfig, InferenceError, infer};
use aleator::normal;
use aleator_core::backend::{NativeBackend, TensorOps};

/// A simple linear regression model: y = slope * x + intercept + noise
#[derive(Debug, Clone)]
pub struct LinearModel {
    /// Slope of the linear relationship
    pub slope: f64,
    /// Y-intercept of the linear relationship
    pub intercept: f64,
    /// Standard deviation of observation noise
    pub noise_std: f64,
    /// Name of the input variable
    pub x_name: String,
    /// Name of the output variable
    pub y_name: String,
}

impl LinearModel {
    /// Create a new linear model
    pub fn new(slope: f64, intercept: f64, noise_std: f64, x_name: &str, y_name: &str) -> Self {
        Self {
            slope,
            intercept,
            noise_std,
            x_name: x_name.to_string(),
            y_name: y_name.to_string(),
        }
    }

    /// Generate a single prediction for a given x value
    ///
    /// # Errors
    /// Returns `InferenceError` if sampling fails or if distribution creation fails.
    ///
    /// # Panics
    /// Panics if the Normal distribution cannot be created with the given parameters.
    pub fn predict(&self, x: f64) -> Result<f64, InferenceError> {
        let result = infer(
            |ctx: &mut Context<NativeBackend<f64>>| {
                // Calculate the mean prediction
                let mean_y = self.slope.mul_add(x, self.intercept);

                // Add observation noise
                let y = ctx.sample("prediction", &normal(ctx.backend(), mean_y, self.noise_std))?;

                Ok(y.as_scalar())
            },
            InferenceConfig::new(1),
        )?;

        result
            .samples
            .into_iter()
            .next()
            .ok_or_else(|| InferenceError::Algorithm("Failed to generate prediction".to_string()))
    }

    /// Generate multiple predictions for a given x value to quantify uncertainty
    ///
    /// # Errors
    /// Returns `InferenceError` if sampling fails or if distribution creation fails.
    ///
    /// # Panics
    /// Panics if the Normal distribution cannot be created with the given parameters.
    pub fn predict_with_uncertainty(&self, x: f64, num_samples: usize) -> Result<PredictionResult, InferenceError> {
        let result = infer(
            |ctx: &mut Context<NativeBackend<f64>>| {
                // Calculate the mean prediction
                let mean_y = self.slope.mul_add(x, self.intercept);

                // Add observation noise
                let y = ctx.sample("prediction", &normal(ctx.backend(), mean_y, self.noise_std))?;

                Ok(y.as_scalar())
            },
            InferenceConfig::new(num_samples),
        )?;

        Ok(PredictionResult::new(x, result.samples, &self.x_name, &self.y_name))
    }

    /// Generate synthetic training data from this model
    ///
    /// # Errors
    /// Returns `InferenceError` if any prediction fails.
    pub fn generate_data(&self, x_values: &[f64]) -> Result<Vec<DataPoint>, InferenceError> {
        let mut data = Vec::new();

        for &x in x_values {
            let y = self.predict(x)?;
            data.push(DataPoint { x, y });
        }

        Ok(data)
    }

    /// Create a summary description of the model
    pub fn description(&self) -> String {
        format!(
            "{} = {:.2} * {} + {:.1} (± {:.1} noise)",
            self.y_name, self.slope, self.x_name, self.intercept, self.noise_std
        )
    }
}

/// A data point with x and y values
#[derive(Debug, Clone)]
pub struct DataPoint {
    /// Input value
    pub x: f64,
    /// Output value
    pub y: f64,
}

/// Results from a prediction with uncertainty quantification
#[derive(Debug, Clone)]
pub struct PredictionResult {
    /// Input value for prediction
    pub x: f64,
    /// Collection of prediction samples
    pub predictions: Vec<f64>,
    /// Name of input variable
    pub x_name: String,
    /// Name of output variable
    pub y_name: String,
}

impl PredictionResult {
    /// Create a new prediction result
    pub fn new(x: f64, predictions: Vec<f64>, x_name: &str, y_name: &str) -> Self {
        Self {
            x,
            predictions,
            x_name: x_name.to_string(),
            y_name: y_name.to_string(),
        }
    }

    /// Calculate the mean prediction
    pub fn mean(&self) -> f64 {
        self.predictions.iter().sum::<f64>() / self.predictions.len() as f64
    }

    /// Calculate the standard deviation of predictions
    pub fn std_dev(&self) -> f64 {
        let mean = self.mean();
        let variance =
            self.predictions.iter().map(|&y| (y - mean).powi(2)).sum::<f64>() / (self.predictions.len() - 1) as f64;
        variance.sqrt()
    }

    /// Get the 95% confidence interval
    pub fn confidence_interval_95(&self) -> (f64, f64) {
        let mean = self.mean();
        let std_dev = self.std_dev();
        (1.96f64.mul_add(-std_dev, mean), 1.96f64.mul_add(std_dev, mean))
    }

    /// Get the prediction range (min, max)
    pub fn range(&self) -> (f64, f64) {
        let min = self.predictions.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max = self.predictions.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        (min, max)
    }

    /// Create a summary string
    pub fn summary(&self) -> String {
        let mean = self.mean();
        let std_dev = self.std_dev();
        let (ci_low, ci_high) = self.confidence_interval_95();

        format!(
            "{}: {:.1} → {}: {:.1} ± {:.1} (95% CI: {:.1} - {:.1})",
            self.x_name, self.x, self.y_name, mean, std_dev, ci_low, ci_high
        )
    }
}

/// Create a height-weight prediction model
pub fn create_height_weight_model() -> LinearModel {
    // Real-world inspired model: weight increases with height
    // Based on typical BMI relationships
    // weight (kg) ≈ 0.85 * height (cm) - 75
    // With about 5 kg of natural variation
    LinearModel::new(0.85, -75.0, 5.0, "Height (cm)", "Weight (kg)")
}

/// Create a temperature-ice_cream_sales model
pub fn create_temperature_sales_model() -> LinearModel {
    // Fun model: ice cream sales increase with temperature
    // sales = 2.5 * temperature + 10 (with noise)
    LinearModel::new(2.5, 10.0, 8.0, "Temperature (°C)", "Ice Cream Sales")
}

/// Demonstrate prediction with different models
///
/// # Errors
/// Returns `ProgramError` if any prediction fails.
pub fn demonstrate_different_models() -> Result<(), InferenceError> {
    println!("=== Comparing Different Linear Models ===\n");

    // Model 1: Strong relationship (low noise)
    let strong_model = LinearModel::new(2.0, 5.0, 1.0, "x", "y");
    println!("Strong relationship: {}", strong_model.description());

    let x_test = 10.0;
    let strong_pred = strong_model.predict_with_uncertainty(x_test, 100)?;
    println!("  {}", strong_pred.summary());

    // Model 2: Weak relationship (high noise)
    let weak_model = LinearModel::new(2.0, 5.0, 8.0, "x", "y");
    println!("\nWeak relationship: {}", weak_model.description());

    let weak_pred = weak_model.predict_with_uncertainty(x_test, 100)?;
    println!("  {}", weak_pred.summary());

    // Model 3: No relationship (slope = 0)
    let no_relationship = LinearModel::new(0.0, 20.0, 5.0, "x", "y");
    println!("\nNo relationship: {}", no_relationship.description());

    let no_rel_pred = no_relationship.predict_with_uncertainty(x_test, 100)?;
    println!("  {}", no_rel_pred.summary());

    println!("\nNotice how noise affects prediction uncertainty!");

    Ok(())
}

/// Generate and analyze synthetic data
///
/// # Errors
/// Returns `ProgramError` if data generation fails.
pub fn generate_and_analyze_data() -> Result<(), InferenceError> {
    println!("=== Generating Synthetic Data ===\n");

    let model = create_height_weight_model();
    println!("True model: {}", model.description());

    // Generate data points
    let heights = vec![150.0, 160.0, 170.0, 180.0, 190.0];
    let data = model.generate_data(&heights)?;

    println!("\nGenerated data points:");
    for point in &data {
        println!("  Height: {:.0} cm → Weight: {:.1} kg", point.x, point.y);
    }

    // Calculate some statistics
    let weights: Vec<f64> = data.iter().map(|p| p.y).collect();
    let weights_len = weights.len();
    let mean_weight = weights.iter().sum::<f64>() / (weights_len as f64);
    let height_range = heights.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let height_max = heights.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

    println!("\nData summary:");
    println!("  Height range: {height_range:.0} - {height_max:.0} cm");
    println!("  Mean weight: {mean_weight:.1} kg");
    println!("  Standard deviation of weights: {:.1} kg", {
        let len_minus_one = weights.len() - 1;
        (weights.iter().map(|&w| (w - mean_weight).powi(2)).sum::<f64>() / (len_minus_one as f64)).sqrt()
    });

    Ok(())
}

/// Make predictions for new data points
///
/// # Errors
/// Returns `ProgramError` if any prediction fails.
pub fn make_predictions_tutorial() -> Result<(), InferenceError> {
    println!("=== Making Predictions ===\n");

    let model = create_height_weight_model();
    println!("Model: {}", model.description());

    // Make predictions for different heights
    let test_heights = vec![155.0, 165.0, 175.0, 185.0];

    println!("\nPredictions:");
    for height in test_heights {
        let prediction = model.predict_with_uncertainty(height, 500)?;
        println!("  {}", prediction.summary());
    }

    // Show individual samples for one prediction
    println!("\nSample predictions for 170 cm:");
    let sample_pred = model.predict_with_uncertainty(170.0, 10)?;
    for (i, &weight) in sample_pred.predictions.iter().enumerate() {
        let sample_num = i + 1;
        println!("  Sample {sample_num}: {weight:.1} kg");
    }

    Ok(())
}

/// Demonstrate extrapolation vs interpolation
///
/// # Errors
/// Returns `ProgramError` if any prediction fails.
pub fn demonstrate_extrapolation() -> Result<(), InferenceError> {
    println!("=== Interpolation vs Extrapolation ===\n");

    let model = create_temperature_sales_model();
    println!("Model: {}", model.description());

    // Training data range: 15-25°C
    println!("Training data range: 15-25°C");

    // Interpolation (within training range)
    println!("\nInterpolation (within training range):");
    let interp_pred = model.predict_with_uncertainty(20.0, 200)?;
    println!("  {}", interp_pred.summary());

    // Extrapolation (outside training range)
    println!("\nExtrapolation (outside training range):");
    let extrap_pred = model.predict_with_uncertainty(35.0, 200)?;
    println!("  {}", extrap_pred.summary());

    // Extreme extrapolation
    let extreme_pred = model.predict_with_uncertainty(50.0, 200)?;
    println!("  {}", extreme_pred.summary());

    println!("\nNote: Extrapolation assumes the linear relationship continues!");
    println!("Real-world relationships may not be linear at extreme values.");

    Ok(())
}

/// Main function to run the linear predictions tutorial
///
/// Run this example with: `cargo run --example tutorial_04_linear_predictions`
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_predictions_tutorial()?;
    Ok(())
}

/// Tutorial example: Run the predictions tutorial
///
/// # Errors
/// Returns `ProgramError` if any prediction or demonstration fails.
pub fn run_predictions_tutorial() -> Result<(), InferenceError> {
    println!("=== Tutorial 4: Simple Predictions ===\n");

    // Step 1: Create a prediction model
    println!("Step 1: Creating a prediction model");
    let model = create_height_weight_model();
    println!("Created model: {}", model.description());

    // Step 2: Make single predictions
    println!("\nStep 2: Making single predictions");
    let height = 170.0;
    let single_pred = model.predict(height)?;
    println!("Single prediction for {height:.0} cm: {single_pred:.1} kg");

    // Step 3: Quantify prediction uncertainty
    println!("\nStep 3: Quantifying prediction uncertainty");
    let uncertain_pred = model.predict_with_uncertainty(height, 1000)?;
    println!("Uncertainty analysis: {}", uncertain_pred.summary());

    // Step 4: Make multiple predictions
    println!("\nStep 4: Making multiple predictions");
    make_predictions_tutorial()?;

    // Step 5: Generate synthetic data
    println!("\n");
    generate_and_analyze_data()?;

    // Step 6: Compare different models
    println!("\n");
    demonstrate_different_models()?;

    // Step 7: Interpolation vs extrapolation
    println!("\n");
    demonstrate_extrapolation()?;

    println!("\n=== Tutorial Complete! ===");
    println!("You have successfully created predictive models with uncertainty!");
    println!("Key concepts learned:");
    println!("- Linear models can capture relationships between variables");
    println!("- Predictions always have uncertainty (noise)");
    println!("- More noise = more uncertain predictions");
    println!("- Be careful with extrapolation beyond training data");
    println!("- Forward sampling generates predictions with uncertainty bounds\n");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_linear_model_creation() {
        let model = LinearModel::new(2.0, 5.0, 1.0, "x", "y");
        assert_eq!(model.slope, 2.0);
        assert_eq!(model.intercept, 5.0);
        assert_eq!(model.noise_std, 1.0);
        assert_eq!(model.x_name, "x");
        assert_eq!(model.y_name, "y");
    }

    #[test]
    fn test_single_prediction() {
        let model = LinearModel::new(2.0, 5.0, 0.1, "x", "y");
        let prediction = model.predict(10.0).unwrap();

        // Should be close to 2*10 + 5 = 25 (with small noise)
        assert_relative_eq!(prediction, 25.0, epsilon = 1.0);
    }

    #[test]
    fn test_prediction_with_uncertainty() {
        let model = LinearModel::new(2.0, 5.0, 1.0, "x", "y");
        let pred_result = model.predict_with_uncertainty(10.0, 100).unwrap();

        assert_eq!(pred_result.x, 10.0);
        assert_eq!(pred_result.predictions.len(), 100);

        // Mean should be close to true value
        assert_relative_eq!(pred_result.mean(), 25.0, epsilon = 0.5);

        // Standard deviation should be close to noise level
        assert_relative_eq!(pred_result.std_dev(), 1.0, epsilon = 0.3);
    }

    #[test]
    fn test_data_generation() {
        let model = LinearModel::new(2.0, 5.0, 0.1, "x", "y");
        let x_values = vec![1.0, 2.0, 3.0];
        let data = model.generate_data(&x_values).unwrap();

        assert_eq!(data.len(), 3);

        // Check that y values are approximately correct
        for (i, point) in data.iter().enumerate() {
            assert_eq!(point.x, x_values[i]);
            let expected_y = 2.0 * point.x + 5.0;
            assert_relative_eq!(point.y, expected_y, epsilon = 1.0);
        }
    }

    #[test]
    fn test_prediction_result() {
        let predictions = vec![24.0, 25.0, 26.0];
        let result = PredictionResult::new(10.0, predictions, "x", "y");

        assert_eq!(result.x, 10.0);
        assert_relative_eq!(result.mean(), 25.0, epsilon = 1e-6);

        let (min, max) = result.range();
        assert_eq!(min, 24.0);
        assert_eq!(max, 26.0);
    }

    #[test]
    fn test_height_weight_model() {
        let model = create_height_weight_model();
        assert_eq!(model.slope, 0.85);
        assert_eq!(model.intercept, -75.0);
        assert_eq!(model.noise_std, 5.0);

        // Test reasonable prediction
        let pred = model.predict_with_uncertainty(170.0, 100).unwrap();
        let expected_weight = 0.85 * 170.0 - 75.0; // 69.5 kg
        assert_relative_eq!(pred.mean(), expected_weight, epsilon = 2.0);
    }

    #[test]
    fn test_confidence_interval() {
        let model = LinearModel::new(1.0, 0.0, 2.0, "x", "y");
        let pred = model.predict_with_uncertainty(5.0, 1000).unwrap();

        let (ci_low, ci_high) = pred.confidence_interval_95();

        // Should contain approximately 95% of predictions
        let count_in_ci = pred
            .predictions
            .iter()
            .filter(|&&y| y >= ci_low && y <= ci_high)
            .count();
        let fraction_in_ci = count_in_ci as f64 / pred.predictions.len() as f64;

        assert!(fraction_in_ci > 0.90 && fraction_in_ci < 0.98);
    }

    #[test]
    fn test_tutorial_runs_without_error() {
        run_predictions_tutorial().unwrap();
    }
}
