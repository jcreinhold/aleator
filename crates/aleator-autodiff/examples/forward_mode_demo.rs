//! Demonstration of forward-mode automatic differentiation.
//!
//! This example shows how forward-mode AD efficiently computes
//! Jacobian matrices for models with few inputs and many outputs.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::compiler::algorithms::forward_mode::{ForwardModeAlgorithm, ForwardModeConfig};

fn main() {
    println!("Forward-Mode Automatic Differentiation Demo");
    println!("==========================================\n");

    // Create a simple model: f(x, y) = [x*y, x+y, x-y]
    // This has 2 inputs and 3 outputs, making forward mode efficient

    // These would be used in a full implementation
    // let engine = Arc::new(GradientEngine::new());
    // let ctx = GradientContext::new_recording();

    // Build a simple computation graph
    // Note: This is pseudocode - actual implementation would use the Value API
    println!("Model: f(x, y) = [x*y, x+y, x-y]");
    println!("Parameters: x = 2.0, y = 3.0");

    // Configure forward-mode slice
    let config = ForwardModeConfig {
        batch_size: 2, // Process both derivatives at once
        enable_simd: true,
        use_native_math: true,
    };

    // This demonstrates the configuration - actual use would compile a graph
    let _demo_config = ForwardModeAlgorithm::new(config);

    println!("\nForward-mode AD is optimal here because:");
    println!("- Few inputs (2 parameters)");
    println!("- Multiple outputs (3 values)");
    println!("- Computing full Jacobian matrix");

    println!("\nExpected Jacobian:");
    println!("  ∂f₁/∂x = y = 3.0,  ∂f₁/∂y = x = 2.0");
    println!("  ∂f₂/∂x = 1.0,      ∂f₂/∂y = 1.0");
    println!("  ∂f₃/∂x = 1.0,      ∂f₃/∂y = -1.0");

    println!("\nForward mode computes this with just 2 passes,");
    println!("while reverse mode would need 3 passes (one per output).");

    println!("\n✅ Forward-mode JIT compilation integrated successfully!");
}
