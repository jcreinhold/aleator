use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::normal;
use aleator_core::{ContextError, Program};
use aleator_linalg::ParameterVector;
use aleator_nuts::{LogProbabilityModel, integration::NUTSAutodiffAdapter};

// Trivial model for testing
#[derive(Clone)]
struct StandardNormal;

impl Program<GradientContext> for StandardNormal {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Just a standard normal
        ctx.sample("x", &normal(0.0, 1.0))?;
        Ok(())
    }
}

fn main() {
    println!("=== Testing HMC Acceptance Calculation ===\n");

    let adapter = NUTSAutodiffAdapter::new(StandardNormal, 1);

    // Test log probability and gradient at different positions
    let test_positions = vec![-2.0, -1.0, 0.0, 1.0, 2.0];

    println!("Log probability and gradient for N(0,1):");
    println!(
        "{:^10} | {:^15} | {:^15} | {:^15}",
        "x", "log_p", "gradient", "expected_grad"
    );
    println!("{}", "-".repeat(60));

    for x in test_positions {
        let pos = ParameterVector::from_slice(&[x]);
        let (log_p, grad) = adapter.log_prob_and_gradient(&pos).expect("Failed to compute gradient");

        // For N(0,1): log_p = -0.5 * x^2 + const
        // gradient = -x
        let expected_grad = -x;

        println!(
            "{:10.4} | {:15.6} | {:15.6} | {:15.6}",
            x, log_p, grad[0], expected_grad
        );
    }

    println!("\nNow let's check the Hamiltonian:");
    println!("\nFor HMC, H(p,q) = U(q) + K(p)");
    println!("  U(q) = -log π(q)");
    println!("  K(p) = 0.5 * p^T * M^(-1) * p");
    println!("\nWith identity mass matrix:");
    println!("  K(p) = 0.5 * p^T * p");

    // Simulate a simple HMC step
    let q0 = 0.0; // Initial position
    let p0 = 1.0; // Initial momentum

    println!("\nInitial state:");
    println!("  q0 = {:.4}", q0);
    println!("  p0 = {:.4}", p0);

    let pos0 = ParameterVector::from_slice(&[q0]);
    let (log_p0, grad0) = adapter
        .log_prob_and_gradient(&pos0)
        .expect("Failed to compute gradient");

    let U0 = -log_p0;
    let K0 = 0.5 * p0 * p0;
    let H0 = U0 + K0;

    println!("  U(q0) = {:.4}", U0);
    println!("  K(p0) = {:.4}", K0);
    println!("  H0 = {:.4}", H0);

    // Simple leapfrog step
    let epsilon = 0.1; // Step size

    // Half step for momentum
    let p_half = p0 + 0.5 * epsilon * grad0[0];

    // Full step for position
    let q1 = q0 + epsilon * p_half; // With identity mass matrix

    // Compute gradient at new position
    let pos1 = ParameterVector::from_slice(&[q1]);
    let (log_p1, grad1) = adapter
        .log_prob_and_gradient(&pos1)
        .expect("Failed to compute gradient");

    // Half step for momentum
    let p1 = p_half + 0.5 * epsilon * grad1[0];

    println!("\nAfter one leapfrog step (ε = {}):", epsilon);
    println!("  q1 = {:.4}", q1);
    println!("  p1 = {:.4}", p1);

    let U1 = -log_p1;
    let K1 = 0.5 * p1 * p1;
    let H1 = U1 + K1;

    println!("  U(q1) = {:.4}", U1);
    println!("  K(p1) = {:.4}", K1);
    println!("  H1 = {:.4}", H1);

    let delta_H = H1 - H0;
    println!("\nEnergy change: ΔH = {:.6}", delta_H);

    // Acceptance probability
    let accept_prob = (-delta_H).exp().min(1.0);
    println!("Acceptance probability: {:.4}", accept_prob);

    println!("\nNote: For perfect integration, ΔH should be 0");
    println!("Small ΔH (< 0.01) indicates good numerical integration");
}
