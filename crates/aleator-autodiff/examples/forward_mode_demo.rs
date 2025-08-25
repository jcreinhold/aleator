//! Demonstration of forward-mode versus reverse-mode differentiation.

use aleator_autodiff::{GradientComputer, GradientContext, TrackedValue};
use aleator_core::{ContextError, Program};

/// Simple program for testing forward vs reverse mode
struct SimpleProgram;

impl Program<GradientContext> for SimpleProgram {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Sample two parameters
        let x = ctx.sample("x", &aleator_core::distributions::normal(0.0, 1.0))?;
        let y = ctx.sample("y", &aleator_core::distributions::normal(0.0, 1.0))?;
        
        // Compute some function: z = x^2 + xy + y^2
        let x_sq = x * x;
        let xy = x * y; 
        let y_sq = y * y;
        let result = x_sq + xy + y_sq;
        
        // Observe some data
        ctx.observe("obs", &aleator_core::distributions::normal(result.as_f64(), 0.1), 1.5)?;
        
        Ok(result)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Forward-Mode vs Reverse-Mode Differentiation Demo");
    println!("================================================");

    let program = SimpleProgram;
    let params = [0.5, 0.8]; // x=0.5, y=0.8

    // Create reverse-mode gradient computer (default)
    println!("\n1. Reverse-Mode Differentiation:");
    let reverse_computer = GradientComputer::new_from_program(&program, 2)?;
    let reverse_result = reverse_computer.compute(&params)?;
    
    println!("   Log probability: {:.6}", reverse_result.log_prob);
    println!("   Gradients: [{:.6}, {:.6}]", reverse_result.gradients[0], reverse_result.gradients[1]);
    
    // Create forward-mode gradient computer
    println!("\n2. Forward-Mode Differentiation:");
    let forward_computer = GradientComputer::new_from_program_with_options(&program, 2, true)?;
    let forward_result = forward_computer.compute(&params)?;
    
    println!("   Log probability: {:.6}", forward_result.log_prob);
    println!("   Gradients: [{:.6}, {:.6}]", forward_result.gradients[0], forward_result.gradients[1]);
    
    // Compare results
    println!("\n3. Comparison:");
    let log_prob_diff = (reverse_result.log_prob - forward_result.log_prob).abs();
    let grad_diff_0 = (reverse_result.gradients[0] - forward_result.gradients[0]).abs();
    let grad_diff_1 = (reverse_result.gradients[1] - forward_result.gradients[1]).abs();
    
    println!("   Log probability difference: {:.2e}", log_prob_diff);
    println!("   Gradient differences: [{:.2e}, {:.2e}]", grad_diff_0, grad_diff_1);
    
    if log_prob_diff < 1e-10 && grad_diff_0 < 1e-10 && grad_diff_1 < 1e-10 {
        println!("   ✓ Forward-mode and reverse-mode results match!");
    } else {
        println!("   ✗ Results differ - there may be an implementation issue");
    }
    
    println!("\n4. When to Use Each Mode:");
    println!("   - Forward-mode: Best for few parameters, many outputs");
    println!("   - Reverse-mode: Best for many parameters, few outputs (typical for MCMC/NUTS)");
    
    Ok(())
}