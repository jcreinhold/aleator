//! # Sensor Calibration in Production Systems
//!
//! A practical example of calibrating sensors that drift over time.
//! This addresses common problems in production systems:
//! - Temperature sensors that drift
//! - Load cells that need recalibration
//! - Pressure sensors with systematic bias
//!
//! Run with: `cargo run --example sensor_calibration`

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use aleator::prelude::*;

/// Represents a sensor reading with calibration parameters
#[derive(Debug, Clone)]
struct Sensor {
    name: String,
    /// True value offset (systematic bias)
    bias: f64,
    /// Measurement noise (standard deviation)
    noise_std: f64,
    /// Drift rate per hour
    drift_rate: f64,
    /// Hours since last calibration
    hours_since_calibration: f64,
    /// Calibration history: (time, offset)
    calibration_history: Vec<(f64, f64)>,
}

impl Sensor {
    fn new(name: &str, initial_bias: f64, noise_std: f64, drift_rate: f64) -> Self {
        Self {
            name: name.to_string(),
            bias: initial_bias,
            noise_std,
            drift_rate,
            hours_since_calibration: 0.0,
            calibration_history: vec![(0.0, initial_bias)],
        }
    }

    /// Take a reading from the sensor
    fn read(&self, true_value: f64) -> f64 {
        let mut rng = new_rng();

        // Current drift based on time since calibration
        let current_drift = self.drift_rate * self.hours_since_calibration;

        // Total offset = initial bias + accumulated drift
        let total_offset = self.bias + current_drift;

        // Add measurement noise
        let noise_dist = normal(0.0, self.noise_std);
        let noise = noise_dist.sample(&mut rng);

        true_value + total_offset + noise
    }

    /// Take multiple readings and return statistics
    fn read_multiple(&self, true_value: f64, n_readings: usize) -> (f64, f64, Vec<f64>) {
        let mut readings = Vec::new();

        for _ in 0..n_readings {
            readings.push(self.read(true_value));
        }

        let mean = readings.iter().sum::<f64>() / readings.len() as f64;
        let variance = readings.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (readings.len() - 1) as f64;
        let std_dev = variance.sqrt();

        (mean, std_dev, readings)
    }

    /// Advance time (simulating sensor aging)
    fn advance_time(&mut self, hours: f64) {
        self.hours_since_calibration += hours;
    }

    /// Calibrate the sensor using a known reference
    fn calibrate(&mut self, reference_value: f64, measured_value: f64) {
        let observed_offset = measured_value - reference_value;
        self.bias = -observed_offset; // Correct for the observed bias
        self.hours_since_calibration = 0.0;
        let last_time = self.calibration_history.last().map_or(0.0, |(time, _)| *time);
        self.calibration_history
            .push((last_time + self.hours_since_calibration, observed_offset));
    }

    /// Estimate when recalibration is needed based on tolerance
    fn needs_calibration(&self, tolerance: f64) -> bool {
        let estimated_drift = self.drift_rate * self.hours_since_calibration;
        estimated_drift.abs() > tolerance
    }
}

/// Demonstrate temperature sensor calibration
fn temperature_sensor_example() {
    println!("=== Temperature Sensor Calibration ===\n");

    // Industrial temperature sensor with known characteristics
    let mut sensor = Sensor::new(
        "Temperature Sensor T-100",
        0.5,  // Initial bias: +0.5°C
        0.2,  // Measurement noise: ±0.2°C
        0.01, // Drift: 0.01°C per hour
    );

    let true_temp = 25.0; // Actual temperature
    let tolerance = 1.0; // Maximum acceptable error

    println!("Sensor: {}", sensor.name);
    println!("True temperature: {true_temp:.1}°C");
    println!("Tolerance: ±{tolerance:.1}°C\n");

    // Simulate measurements over time
    for day in 0..7 {
        println!("Day {}: ", day + 1);

        // Take readings
        let (mean, std_dev, _) = sensor.read_multiple(true_temp, 10);
        let error = mean - true_temp;

        println!("  Measured: {mean:.2}°C ± {std_dev:.2}°C");
        println!("  Error: {error:.2}°C");

        // Check if calibration needed
        if sensor.needs_calibration(tolerance) {
            println!("  ⚠️  Calibration needed!");

            // Perform calibration with known reference
            let reference = 25.0;
            let measured = sensor.read(reference);
            sensor.calibrate(reference, measured);
            println!("  ✓ Calibrated using {reference:.1}°C reference");
        }

        // Advance time by 24 hours
        sensor.advance_time(24.0);
    }
}

/// Demonstrate load cell drift and compensation
fn load_cell_example() {
    println!("\n=== Load Cell Calibration ===\n");

    // Industrial load cell for weighing
    let mut load_cell = Sensor::new(
        "Load Cell LC-500",
        -2.0, // Initial bias: -2kg (under-reading)
        0.5,  // Measurement noise: ±0.5kg
        0.05, // Drift: 0.05kg per hour (faster than temperature)
    );

    println!("Monitoring load cell drift over 48 hours...\n");

    // Known calibration weights
    let calibration_weights = vec![0.0, 50.0, 100.0, 200.0];

    for hour in (0..49).step_by(6) {
        println!("Hour {hour:2}:");

        // Test with 100kg reference weight
        let true_weight = 100.0;
        let (measured, _, _) = load_cell.read_multiple(true_weight, 5);
        let error = measured - true_weight;

        println!("  100kg reference reads as: {measured:.1}kg (error: {error:.1}kg)");

        // Every 24 hours, do full calibration
        if hour > 0 && hour % 24 == 0 {
            println!("\n  Performing multi-point calibration:");

            let mut errors = Vec::new();
            for &weight in &calibration_weights {
                let reading = load_cell.read(weight);
                let error = reading - weight;
                errors.push(error);
                println!("    {weight:.0}kg → {reading:.1}kg (error: {error:.1}kg)");
            }

            // Simple calibration: use average error
            let avg_error = errors.iter().sum::<f64>() / errors.len() as f64;
            load_cell.bias = -avg_error;
            load_cell.hours_since_calibration = 0.0;

            println!("  ✓ Applied correction of {:.1}kg\n", -avg_error);
        }

        load_cell.advance_time(6.0);
    }
}

/// Demonstrate multi-sensor redundancy and voting
fn redundant_sensors_example() {
    println!("\n=== Redundant Sensor System ===\n");
    println!("Using 3 pressure sensors for critical measurements\n");

    // Three pressure sensors with different characteristics
    let mut sensors = vec![
        Sensor::new("Pressure-A", 0.2, 0.1, 0.005), // High quality
        Sensor::new("Pressure-B", -0.5, 0.3, 0.02), // Medium quality
        Sensor::new("Pressure-C", 0.8, 0.5, 0.03),  // Lower quality
    ];

    let true_pressure = 101.3; // kPa (atmospheric)

    println!("True pressure: {true_pressure:.1} kPa\n");

    // Simulate readings over time
    for hour in 0..25 {
        if hour % 8 == 0 {
            println!("Hour {hour:2}:");

            // Get readings from all sensors
            let mut readings = Vec::new();
            for sensor in &sensors {
                let (mean, std, _) = sensor.read_multiple(true_pressure, 3);
                readings.push((sensor.name.clone(), mean, std));
                println!("  {}: {:.2} ± {:.2} kPa", sensor.name, mean, std);
            }

            // Calculate median (robust to single sensor failure)
            let mut values: Vec<f64> = readings.iter().map(|(_, mean, _)| *mean).collect();
            values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = values[1]; // Middle of 3

            // Calculate weighted average (by inverse variance)
            let weighted_sum: f64 = readings.iter().map(|(_, mean, std)| mean / (std * std)).sum();
            let weight_sum: f64 = readings.iter().map(|(_, _, std)| 1.0 / (std * std)).sum();
            let weighted_avg = weighted_sum / weight_sum;

            println!("  Median: {median:.2} kPa");
            println!("  Weighted avg: {weighted_avg:.2} kPa");

            // Detect outliers
            for (name, mean, _) in &readings {
                if (mean - median).abs() > 2.0 {
                    println!("  ⚠️  {name} appears to be drifting!");
                }
            }

            println!();
        }

        // Advance time for all sensors
        for sensor in &mut sensors {
            sensor.advance_time(1.0);
        }
    }
}

/// Demonstrate Bayesian calibration with uncertainty
fn bayesian_calibration_example() {
    println!("\n=== Bayesian Sensor Calibration ===\n");
    println!("Estimating true sensor bias with uncertainty\n");

    let true_value = 50.0;
    let true_bias = 2.5; // Unknown to us

    // Sensor with unknown bias
    let sensor = Sensor::new("Mystery Sensor", true_bias, 0.5, 0.0);

    // Prior belief about bias: N(0, 2)
    println!("Prior belief: bias ~ N(0, 2)");

    // Take calibration measurements
    let n_measurements = 20;
    let mut measurements = Vec::new();

    for _ in 0..n_measurements {
        measurements.push(sensor.read(true_value));
    }

    let observed_mean = measurements.iter().sum::<f64>() / measurements.len() as f64;
    let observed_offset = observed_mean - true_value;

    println!("Reference value: {true_value:.1}");
    println!("Observed mean: {observed_mean:.2}");
    println!("Observed offset: {observed_offset:.2}");

    // Bayesian update (simplified - assumes known measurement variance)
    let prior_mean = 0.0;
    let prior_var = 4.0; // 2^2
    let measurement_var = 0.25 / f64::from(n_measurements); // 0.5^2 / n

    // Posterior parameters
    let posterior_var = 1.0 / (1.0 / prior_var + 1.0 / measurement_var);
    let posterior_mean = posterior_var * (prior_mean / prior_var + observed_offset / measurement_var);
    let posterior_std = posterior_var.sqrt();

    println!("\nPosterior estimate:");
    println!("  Bias: {posterior_mean:.2} ± {posterior_std:.2}");
    println!(
        "  95% CI: [{:.2}, {:.2}]",
        1.96f64.mul_add(-posterior_std, posterior_mean),
        1.96f64.mul_add(posterior_std, posterior_mean)
    );
    println!("  True bias: {true_bias:.2}");
}

/// Calculate optimal calibration schedule
fn optimal_calibration_schedule() {
    println!("\n=== Optimal Calibration Schedule ===\n");

    // Cost parameters
    let calibration_cost = 100.0; // $ per calibration
    let error_cost_per_hour = 5.0; // $ per hour per unit error
    let drift_rate = 0.02; // units per hour
    let tolerance = 1.0; // maximum acceptable error

    println!("Parameters:");
    println!("  Calibration cost: ${calibration_cost:.0}");
    println!("  Error cost: ${error_cost_per_hour:.0}/hour/unit");
    println!("  Drift rate: {drift_rate:.3} units/hour");
    println!("  Tolerance: ±{tolerance:.1} units\n");

    // Calculate costs for different calibration intervals
    println!("Calibration Interval | Avg Error | Error Cost | Cal Cost | Total Cost");
    println!("---------------------|-----------|------------|----------|------------");

    let intervals = vec![24, 48, 72, 96, 120, 168, 240];
    let mut best_interval = 0;
    let mut best_cost = f64::INFINITY;

    for &interval in &intervals {
        // Average error over the interval (triangular growth)
        let max_error = drift_rate * f64::from(interval);
        let avg_error = max_error / 2.0;

        // Costs
        let error_cost = avg_error * error_cost_per_hour * f64::from(interval);
        let cal_cost = calibration_cost;
        let total_cost_per_interval = error_cost + cal_cost;
        let hourly_cost = total_cost_per_interval / f64::from(interval);

        println!("{interval:>17} h | {avg_error:>9.2} | ${error_cost:>9.2} | ${cal_cost:>8.2} | ${hourly_cost:>9.2}/h");

        if hourly_cost < best_cost {
            best_cost = hourly_cost;
            best_interval = interval;
        }
    }

    println!("\nOptimal calibration interval: {best_interval} hours");
    println!("This minimizes total cost at ${best_cost:.2}/hour");

    // Check against tolerance
    let max_error_at_optimal = drift_rate * f64::from(best_interval);
    if max_error_at_optimal > tolerance {
        let tolerance_interval = (tolerance / drift_rate) as u32;
        println!("\n⚠️  Warning: Optimal interval exceeds tolerance!");
        println!("Maximum interval for ±{tolerance:.1} tolerance: {tolerance_interval} hours");
    }
}

fn main() {
    println!("=== Sensor Calibration in Production Systems ===\n");

    // Example 1: Temperature sensor drift
    temperature_sensor_example();

    // Example 2: Load cell calibration
    load_cell_example();

    // Example 3: Redundant sensors
    redundant_sensors_example();

    // Example 4: Bayesian calibration
    bayesian_calibration_example();

    // Example 5: Optimal calibration schedule
    optimal_calibration_schedule();

    println!("\n=== Key Insights ===");
    println!("• Sensors drift over time - regular calibration is essential");
    println!("• Multi-point calibration can detect non-linear errors");
    println!("• Redundant sensors enable outlier detection and better estimates");
    println!("• Bayesian methods quantify calibration uncertainty");
    println!("• Optimal calibration intervals balance accuracy vs cost");
}
