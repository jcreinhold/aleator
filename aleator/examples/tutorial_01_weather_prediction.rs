//! # Tutorial 1: Your First Random Sample
#![allow(clippy::cast_precision_loss)]
//!
//! In this tutorial, we will create a simple weather prediction model that generates
//! random weather forecasts. By the end, you'll have a working probabilistic program
//! that can predict whether it's cloudy or sunny and what the temperature will be.
//!
//! ## What you'll build
//!
//! A weather model that:
//! - Randomly chooses between cloudy and sunny days
//! - Generates appropriate temperatures based on the weather
//! - Outputs human-readable weather predictions like "Today is sunny with temperature 72.3°F"
//!
//! ## Expected Final Output
//! ```text
//! Today is sunny with temperature 72.3°F
//! Today is cloudy with temperature 58.7°F
//! Today is sunny with temperature 75.1°F
//! ```

use aleator::address::Address;
use aleator::context::Context;
use aleator::inference::{InferenceConfig, InferenceError, infer};
use aleator::{bernoulli, normal};
use aleator_core::backend::{NativeBackend, TensorOps};

/// Weather prediction result
#[derive(Debug, Clone)]
pub struct WeatherPrediction {
    /// Whether it's sunny (true) or cloudy (false)
    pub is_sunny: bool,
    /// Temperature in Fahrenheit
    pub temperature: f64,
}

impl WeatherPrediction {
    /// Create a human-readable weather description
    pub fn description(&self) -> String {
        let weather_type = if self.is_sunny { "sunny" } else { "cloudy" };
        format!("Today is {} with temperature {:.1}°F", weather_type, self.temperature)
    }
}

/// Generate a single weather prediction
///
/// This function demonstrates the core concepts of probabilistic programming:
/// - Sampling from distributions to model uncertainty
/// - Conditional logic based on random outcomes
/// - Combining multiple random variables into a coherent model
///
/// # Errors
/// Returns `InferenceError` if sampling fails or if distribution creation fails.
///
/// # Panics
/// Panics if the Bernoulli or Normal distributions cannot be created with the given parameters.
pub fn generate_weather_prediction() -> Result<WeatherPrediction, InferenceError> {
    // Step 1: Sample a single weather prediction
    // We start by creating a program that randomly chooses the weather type
    let result = infer(
        |ctx: &mut Context<NativeBackend<f64>>| {
            // Sample weather type: 1.0 = sunny, 0.0 = cloudy
            // We use a Bernoulli distribution with probability 0.7 for sunny days
            let is_sunny_value = ctx.sample(Address::static_addr("weather_type"), &bernoulli(ctx.backend(), 0.7))?;
            let is_sunny = is_sunny_value.as_scalar() > 0.5;

            // Sample temperature based on weather type
            // Sunny days are warmer on average than cloudy days
            let temperature = if is_sunny {
                // Sunny days: mean temperature 75°F with standard deviation 5°F
                ctx.sample(Address::static_addr("temperature"), &normal(ctx.backend(), 75.0, 5.0))?
            } else {
                // Cloudy days: mean temperature 60°F with standard deviation 8°F
                ctx.sample(Address::static_addr("temperature"), &normal(ctx.backend(), 60.0, 8.0))?
            };

            Ok(WeatherPrediction {
                is_sunny,
                temperature: temperature.as_scalar(),
            })
        },
        InferenceConfig::new(1),
    )?;

    // Extract the single prediction from our result
    result
        .samples
        .into_iter()
        .next()
        .ok_or_else(|| InferenceError::Algorithm("No samples generated".to_string()))
}

/// Generate multiple weather predictions
///
/// Shows how to create multiple samples from the same probabilistic model
///
/// # Errors
/// Returns `InferenceError` if sampling fails or if distribution creation fails.
///
/// # Panics
/// Panics if the Bernoulli or Normal distributions cannot be created with the given parameters.
pub fn generate_weather_forecast(num_days: usize) -> Result<Vec<WeatherPrediction>, InferenceError> {
    let result = infer(
        |ctx: &mut Context<NativeBackend<f64>>| {
            // Same model as above, but we'll generate multiple samples
            let is_sunny_value = ctx.sample(Address::static_addr("weather_type"), &bernoulli(ctx.backend(), 0.7))?;
            let is_sunny = is_sunny_value.as_scalar() > 0.5;

            let temperature = if is_sunny {
                ctx.sample(Address::static_addr("temperature"), &normal(ctx.backend(), 75.0, 5.0))?
            } else {
                ctx.sample(Address::static_addr("temperature"), &normal(ctx.backend(), 60.0, 8.0))?
            };

            Ok(WeatherPrediction {
                is_sunny,
                temperature: temperature.as_scalar(),
            })
        },
        InferenceConfig::new(num_days),
    )?;

    Ok(result.samples)
}

/// Main function to run the weather prediction tutorial
///
/// Run this example with: `cargo run --example tutorial_01_weather_prediction`
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_weather_tutorial()?;
    Ok(())
}

/// Tutorial example: Run the weather model
///
/// This function demonstrates how to use the weather prediction model
///
/// # Errors
/// Returns `InferenceError` if any weather prediction generation fails.
pub fn run_weather_tutorial() -> Result<(), InferenceError> {
    println!("=== Tutorial 1: Your First Random Sample ===\n");

    // Step 1: Generate a single weather prediction
    println!("Step 1: Generate a single weather prediction");
    let prediction = generate_weather_prediction()?;
    println!("Generated: {}", prediction.description());
    println!(
        "  - Weather type: {}",
        if prediction.is_sunny { "sunny" } else { "cloudy" }
    );
    println!("  - Temperature: {:.1}°F\n", prediction.temperature);

    // Step 2: Generate multiple predictions
    println!("Step 2: Generate a 5-day weather forecast");
    let forecast = generate_weather_forecast(5)?;
    for (day, prediction) in forecast.iter().enumerate() {
        println!("Day {}: {}", day.saturating_add(1), prediction.description());
    }

    // Step 3: Analyze the results
    println!("\nStep 3: Analyze the forecast");
    let sunny_days = forecast.iter().filter(|p| p.is_sunny).count();
    #[allow(clippy::cast_precision_loss)]
    let avg_temp: f64 = forecast.iter().map(|p| p.temperature).sum::<f64>() / forecast.len() as f64;

    println!("  - Sunny days: {}/{}", sunny_days, forecast.len());
    println!("  - Average temperature: {avg_temp:.1}°F");

    println!("\n=== Tutorial Complete! ===");
    println!("You have successfully created your first probabilistic program!");
    println!("Notice how each run produces different results - this is the power of probabilistic programming.\n");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_weather_prediction_generation() {
        // Test that we can generate weather predictions without errors
        let prediction = generate_weather_prediction().unwrap();

        // Temperature should be reasonable
        assert!(prediction.temperature > 30.0 && prediction.temperature < 120.0);

        // Should have a valid description
        let desc = prediction.description();
        assert!(desc.contains("sunny") || desc.contains("cloudy"));
        assert!(desc.contains("temperature"));
    }

    #[test]
    fn test_weather_forecast_generation() {
        // Test generating multiple predictions
        let forecast = generate_weather_forecast(10).unwrap();
        assert_eq!(forecast.len(), 10);

        // All predictions should be valid
        for prediction in forecast {
            assert!(prediction.temperature > 30.0 && prediction.temperature < 120.0);
        }
    }

    #[test]
    fn test_weather_statistics() {
        // Generate a large sample to test statistical properties
        let forecast = generate_weather_forecast(1000).unwrap();

        // Should have roughly 70% sunny days (with some tolerance)
        let sunny_count = forecast.iter().filter(|p| p.is_sunny).count();
        let sunny_rate = sunny_count as f64 / forecast.len() as f64;
        assert_relative_eq!(sunny_rate, 0.7, epsilon = 0.05);

        // Average temperature should be between sunny and cloudy means
        #[allow(clippy::cast_precision_loss)]
        let avg_temp: f64 = forecast.iter().map(|p| p.temperature).sum::<f64>() / forecast.len() as f64;
        assert!(avg_temp > 65.0 && avg_temp < 75.0);
    }

    #[test]
    fn test_tutorial_runs_without_error() {
        // Ensure the tutorial example runs without panicking
        run_weather_tutorial().unwrap();
    }
}
