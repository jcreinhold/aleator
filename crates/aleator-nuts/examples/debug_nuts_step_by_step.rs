//! Comprehensive step-by-step NUTS debugging with full tracing

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{GradientContext, api::Normal};
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::{CovarianceMatrix, ParameterVector};
use aleator_nuts::{
    LogProbabilityModel,
    config::NutsConfig,
    dynamics::{HamiltonianState, LeapfrogIntegrator},
    integration::NUTSAutodiffAdapter,
};
use fastrand::Rng;
use tracing::{debug, info};
use tracing_subscriber::{EnvFilter, FmtSubscriber};

/// Simple N(0,1) program
#[derive(Clone)]
struct SimpleNormal;

impl Program<GradientContext> for SimpleNormal {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let dist = Normal::new(0.0, 1.0);
        let _x = ctx.sample(auto(), &dist)?;
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Set up comprehensive tracing
    let subscriber = FmtSubscriber::builder()
        .with_env_filter(
            EnvFilter::from_default_env()
                .add_directive("aleator_nuts=trace".parse()?)
                .add_directive("debug_nuts_step_by_step=trace".parse()?),
        )
        .with_target(true)
        .with_line_number(true)
        .with_file(true)
        .finish();

    tracing::subscriber::set_global_default(subscriber)?;

    println!("=== Step-by-Step NUTS Debugging with Full Tracing ===");

    // Create model and adapter
    let program = SimpleNormal;
    let adapter = NUTSAutodiffAdapter::new(program, 1);

    println!("\n=== Phase 1: Verify Model Correctness ===");

    // Test model at x=0 (should be perfect)
    let test_pos = ParameterVector::from_slice(&[0.0]);
    let (log_p, grad) = adapter.log_prob_and_gradient(&test_pos)?;
    info!(
        "Model test at x=0.0: log_p={:.12}, grad={:.12}",
        log_p,
        grad.as_slice()[0]
    );

    let expected_log_p = -0.5 * (2.0 * std::f64::consts::PI).ln();
    let expected_grad = 0.0;

    assert!((log_p - expected_log_p).abs() < 1e-12, "Log prob mismatch at x=0");
    assert!(
        (grad.as_slice()[0] - expected_grad).abs() < 1e-12,
        "Gradient mismatch at x=0"
    );
    println!("✅ Model produces perfect values at x=0");

    println!("\n=== Phase 2: Initialize NUTS Components ===");

    let _config = NutsConfig::default();
    let dimension = 1;

    // Create mass matrix (identity for 1D)
    let mass_matrix = CovarianceMatrix::identity(dimension);
    info!("Mass matrix initialized: {:?}", mass_matrix);

    // Create initial state
    let mut rng = Rng::with_seed(42); // Fixed seed for reproducibility
    let initial_position = ParameterVector::from_slice(&[0.0]); // Start at mode

    // Generate initial momentum from N(0, M) = N(0, I) = N(0, 1)
    let initial_momentum_val: f64 = rng.f64().mul_add(2.0, -1.0); // Sample from [-1, 1] roughly
    let initial_momentum = ParameterVector::from_slice(&[initial_momentum_val]);

    info!("Initial position: {:?}", initial_position.as_slice());
    info!("Initial momentum: {:?}", initial_momentum.as_slice());

    // Compute initial energy
    let (initial_log_p, initial_grad) = adapter.log_prob_and_gradient(&initial_position)?;
    let initial_potential = -initial_log_p;
    let initial_kinetic = 0.5 * initial_momentum.as_slice()[0].powi(2); // K = 0.5 * p^T * M^(-1) * p = 0.5 * p^2 for identity M
    let initial_energy = initial_potential + initial_kinetic;

    info!("Initial log_prob: {:.12}", initial_log_p);
    info!("Initial gradient: {:?}", initial_grad.as_slice());
    info!("Initial potential energy: {:.12}", initial_potential);
    info!("Initial kinetic energy: {:.12}", initial_kinetic);
    info!("Initial total energy: {:.12}", initial_energy);

    let initial_state = HamiltonianState {
        position: initial_position,
        momentum: initial_momentum.clone(),
        log_prob: initial_log_p,
        gradient: initial_grad.clone(),
        energy: initial_energy,
    };

    println!("\n=== Phase 3: Test Single Leapfrog Step ===");

    // Use fixed step size for debugging
    let step_size = 0.5;
    let integrator = LeapfrogIntegrator::new(step_size, mass_matrix)?;

    info!("Testing single leapfrog step with step_size={}", step_size);
    info!(
        "Initial state: pos={:?}, mom={:?}, energy={:.12}",
        initial_state.position.as_slice(),
        initial_state.momentum.as_slice(),
        initial_state.energy
    );

    let new_state = integrator.step(&initial_state, &adapter)?;

    info!("After leapfrog step:");
    info!("  New position: {:?}", new_state.position.as_slice());
    info!("  New momentum: {:?}", new_state.momentum.as_slice());
    info!("  New log_prob: {:.12}", new_state.log_prob);
    info!("  New gradient: {:?}", new_state.gradient.as_slice());
    info!("  New energy: {:.12}", new_state.energy);

    let energy_change = new_state.energy - initial_state.energy;
    info!(
        "Energy change: {:.12} (should be small for symplectic integrator)",
        energy_change
    );

    // Manual verification of leapfrog step
    println!("\n=== Phase 4: Manual Leapfrog Verification ===");

    // Step 1: Half momentum update
    let half_step = step_size * 0.5;
    let p_half = half_step.mul_add(initial_grad.as_slice()[0], initial_state.momentum.as_slice()[0]);
    debug!(
        "Manual step 1: p_half = {} + {} * {} = {}",
        initial_state.momentum.as_slice()[0],
        half_step,
        initial_grad.as_slice()[0],
        p_half
    );

    // Step 2: Full position update
    let pos_new = step_size.mul_add(p_half, initial_state.position.as_slice()[0]); // M^(-1) = I for identity mass matrix
    debug!(
        "Manual step 2: pos_new = {} + {} * {} = {}",
        initial_state.position.as_slice()[0],
        step_size,
        p_half,
        pos_new
    );

    // Step 3: Evaluate gradient at new position
    let pos_new_vec = ParameterVector::from_slice(&[pos_new]);
    let (log_p_new, grad_new) = adapter.log_prob_and_gradient(&pos_new_vec)?;
    debug!(
        "Manual step 3: at pos={}, log_p={:.12}, grad={:.12}",
        pos_new,
        log_p_new,
        grad_new.as_slice()[0]
    );

    // Step 4: Final momentum update
    let p_final = half_step.mul_add(grad_new.as_slice()[0], p_half);
    debug!(
        "Manual step 4: p_final = {} + {} * {} = {}",
        p_half,
        half_step,
        grad_new.as_slice()[0],
        p_final
    );

    // Step 5: Compute final energy
    let pot_final = -log_p_new;
    let kin_final = 0.5 * p_final.powi(2);
    let energy_final = pot_final + kin_final;
    debug!(
        "Manual step 5: pot={:.12}, kin={:.12}, energy={:.12}",
        pot_final, kin_final, energy_final
    );

    println!("\n=== Comparison: Integrator vs Manual ===");
    println!(
        "Position: integrator={:.12}, manual={:.12}, diff={:.2e}",
        new_state.position.as_slice()[0],
        pos_new,
        (new_state.position.as_slice()[0] - pos_new).abs()
    );
    println!(
        "Momentum: integrator={:.12}, manual={:.12}, diff={:.2e}",
        new_state.momentum.as_slice()[0],
        p_final,
        (new_state.momentum.as_slice()[0] - p_final).abs()
    );
    println!(
        "Energy:   integrator={:.12}, manual={:.12}, diff={:.2e}",
        new_state.energy,
        energy_final,
        (new_state.energy - energy_final).abs()
    );

    // Check for systematic bias
    if (new_state.position.as_slice()[0] - pos_new).abs() > 1e-12 {
        println!("❌ POSITION MISMATCH in leapfrog integrator!");
    }
    if (new_state.momentum.as_slice()[0] - p_final).abs() > 1e-12 {
        println!("❌ MOMENTUM MISMATCH in leapfrog integrator!");
    }
    if (new_state.energy - energy_final).abs() > 1e-12 {
        println!("❌ ENERGY MISMATCH in leapfrog integrator!");
    }

    println!("\n=== Phase 5: Analyze Expected vs Actual Behavior ===");

    // For N(0,1), we know the exact behavior
    // Starting at x=0 with momentum p, after one leapfrog step:
    let analytical_p_half = initial_momentum.as_slice()[0]; // gradient at x=0 is 0
    let analytical_pos_new = step_size * analytical_p_half;
    let analytical_grad_new = -analytical_pos_new; // gradient of N(0,1) is -x
    let analytical_p_final = half_step.mul_add(analytical_grad_new, analytical_p_half);

    println!("Analytical prediction:");
    println!("  p_half: {analytical_p_half:.12}");
    println!("  pos_new: {analytical_pos_new:.12}");
    println!("  grad_new: {analytical_grad_new:.12}");
    println!("  p_final: {analytical_p_final:.12}");

    println!("Actual results:");
    println!("  p_half: {p_half:.12}");
    println!("  pos_new: {pos_new:.12}");
    println!("  grad_new: {:.12}", grad_new.as_slice()[0]);
    println!("  p_final: {p_final:.12}");

    // Check for any systematic errors
    let pos_error = (pos_new - analytical_pos_new).abs();
    let momentum_error = (p_final - analytical_p_final).abs();
    let grad_error = (grad_new.as_slice()[0] - analytical_grad_new).abs();

    println!("\nErrors:");
    println!("  Position error: {pos_error:.2e}");
    println!("  Momentum error: {momentum_error:.2e}");
    println!("  Gradient error: {grad_error:.2e}");

    if pos_error < 1e-12 && momentum_error < 1e-12 && grad_error < 1e-12 {
        println!("✅ Single leapfrog step is mathematically perfect!");
    } else {
        println!("❌ Found systematic errors in leapfrog integration!");
    }

    Ok(())
}
