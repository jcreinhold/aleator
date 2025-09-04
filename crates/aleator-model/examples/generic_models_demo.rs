//! Demonstration of generic models with native float operations.
//!
//! This example shows how the improved macro design enables true generic
//! models without any type conversions, preserving the performance benefits
//! of using native f32 or f64 operations.

use aleator_model::{Program, impl_program};
use num_traits::Float;

/// A sensor reading model that can work with any float precision.
///
/// For embedded systems, use f32 to save memory.
/// For scientific analysis, use f64 for precision.
struct SensorModel<F: Float> {
    baseline: F,
    drift_rate: F,
    noise_std: F,
}

// The macro generates a proper generic implementation
impl_program! {
    SensorModel<F>;
    |self, ctx| {
        use aleator_distributions::Normal;

        // All operations use native F - no conversions!
        let time = ctx.sample(&Normal::new(F::one(), F::from(0.1).unwrap()))?;
        let drift = self.drift_rate * time;
        let reading = self.baseline + drift;

        // Add sensor noise
        ctx.sample(&Normal::new(reading, self.noise_std))
    }
}

/// Hierarchical model demonstrating the composability of generic models.
struct HierarchicalModel<F: Float> {
    population_mean: F,
    population_std: F,
    measurement_std: F,
}

impl_program! {
    HierarchicalModel<F>;
    Output = (F, F);  // Returns both group mean and observation
    |self, ctx| {
        use aleator_distributions::Normal;

        // Sample group mean from population
        let group_mean = ctx.sample(&Normal::new(
            self.population_mean,
            self.population_std
        ))?;

        // Sample observation from group
        let observation = ctx.sample(&Normal::new(
            group_mean,
            self.measurement_std
        ))?;

        Ok((group_mean, observation))
    }
}

fn main() {
    println!("Generic Model Examples\n");

    // f32 version for embedded/GPU applications
    println!("F32 Sensor Model:");
    let sensor_f32 = SensorModel::<f32> {
        baseline: 100.0,
        drift_rate: 0.1,
        noise_std: 2.0,
    };
    println!("  Size: {} bytes", std::mem::size_of_val(&sensor_f32));
    println!("  Baseline: {}", sensor_f32.baseline);

    // f64 version for high-precision scientific computing
    println!("\nF64 Sensor Model:");
    let sensor_f64 = SensorModel::<f64> {
        baseline: 100.0,
        drift_rate: 0.1,
        noise_std: 2.0,
    };
    println!("  Size: {} bytes", std::mem::size_of_val(&sensor_f64));
    println!("  Baseline: {}", sensor_f64.baseline);

    // Demonstrate the size difference
    println!("\nMemory Comparison:");
    println!("  f32 model: {} bytes", std::mem::size_of::<SensorModel<f32>>());
    println!("  f64 model: {} bytes", std::mem::size_of::<SensorModel<f64>>());
    println!(
        "  Ratio: {:.1}x",
        std::mem::size_of::<SensorModel<f64>>() as f32 / std::mem::size_of::<SensorModel<f32>>() as f32
    );

    // Both implement Program trait with their respective types
    fn accepts_f32_model<P: Program<f32>>(_model: &P) {
        println!("  ✓ Implements Program<f32>");
    }

    fn accepts_f64_model<P: Program<f64>>(_model: &P) {
        println!("  ✓ Implements Program<f64>");
    }

    println!("\nTrait Implementation Check:");
    accepts_f32_model(&sensor_f32);
    accepts_f64_model(&sensor_f64);

    // Hierarchical model example
    println!("\nHierarchical Model:");
    let hierarchical = HierarchicalModel::<f64> {
        population_mean: 50.0,
        population_std: 10.0,
        measurement_std: 2.0,
    };

    accepts_f64_model(&hierarchical);

    println!("\nKey Benefits:");
    println!("  • No type conversions - native f32/f64 operations");
    println!("  • Choose precision based on requirements");
    println!("  • Consistent with distribution design (Normal<F>)");
    println!("  • Zero-cost abstraction - no runtime overhead");
}
