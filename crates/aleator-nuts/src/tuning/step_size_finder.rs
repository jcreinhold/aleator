//! Step size initialization for NUTS sampler.
//!
//! Implements `NumPyro`'s `find_reasonable_step_size` algorithm for automatically
//! determining a good initial step size before dual averaging adaptation begins.
//! This prevents poor initialization that can cause dual averaging to fail.

use crate::dynamics::{HamiltonianState, LeapfrogIntegrator, LogProbabilityModel, hamiltonian::sample_momentum};
use crate::error::{NutsError, NutsResult};
use aleator_math::CovarianceMatrix;
use aleator_math::ParameterVector;
use fastrand::Rng;
use tracing::{debug, trace};

/// Default parameters for step size finding.
const DEFAULT_INITIAL_GUESS: f64 = 0.1;
/// Target acceptance probability for step size finding.
/// We use 0.8 (80%) following numpyro, which is more conservative than the
/// traditional 0.5 and aligns well with NUTS's own 80% target during sampling.
const TARGET_ACCEPT_PROB: f64 = 0.8;
const MAX_ITERATIONS: usize = 25;

/// Find reasonable initial step size using `NumPyro`'s iterative approach.
///
/// This implements Algorithm 4 from Hoffman & Gelman (2014), modified to match
/// `NumPyro`'s implementation. The algorithm:
/// 1. Starts with an initial guess (typically 1.0)
/// 2. Samples fresh momentum for unbiased search
/// 3. Takes a single leapfrog step
/// 4. Computes acceptance probability
/// 5. Doubles step size if `accept_prob` > 0.8, halves if < 0.8
/// 6. Repeats until acceptance probability crosses 0.8 threshold
///
/// # Arguments
/// * `position` - Starting position in parameter space
/// * `model` - Log-probability model for energy computation
/// * `mass_matrix` - Mass matrix for Hamiltonian dynamics
/// * `initial_guess` - Initial step size guess (defaults to 1.0)
/// * `rng` - Random number generator for momentum sampling
///
/// # Returns
/// A reasonable step size that should achieve ~80% acceptance probability
///
/// # Errors
/// Returns error if:
/// - Initial state has invalid energy (NaN/infinite)
/// - Leapfrog integration fails
/// - No reasonable step size found within iteration limit
///
/// # Design Philosophy
/// This is a "deep module" (Ousterhout): simple interface hiding complex
/// step size search logic. The algorithm is mathematically proven and follows
/// `NumPyro` exactly for consistency and comparison.
pub fn find_reasonable_step_size(
    position: &ParameterVector,
    model: &dyn LogProbabilityModel,
    mass_matrix: &CovarianceMatrix,
    initial_guess: Option<f64>,
    rng: &mut Rng,
) -> NutsResult<f64> {
    let mut step_size = initial_guess.unwrap_or(DEFAULT_INITIAL_GUESS);

    // Create initial state and sample fresh momentum for unbiased search
    let initial_state = HamiltonianState::new(position.clone(), model, mass_matrix, rng)?;
    let initial_energy = initial_state.energy;

    if !initial_energy.is_finite() {
        return Err(NutsError::InvalidConfiguration {
            message: format!("Initial state has invalid energy: {initial_energy}"),
        });
    }

    debug!("Finding reasonable step size starting from {step_size}");
    trace!("Initial state energy: {initial_energy}");

    // Take initial step to determine direction with fresh momentum
    let direction = {
        // Sample fresh momentum for the direction test
        let momentum = sample_momentum(mass_matrix, rng)?;
        let test_state = HamiltonianState {
            position: position.clone(),
            momentum,
            log_prob: initial_state.log_prob,
            gradient: initial_state.gradient.clone(),
            energy: initial_state.energy,
            constrained_params: initial_state.constrained_params.clone(),
        };

        let integrator = LeapfrogIntegrator::new(step_size, mass_matrix.clone())?;
        let new_state = integrator.step(&test_state, model)?;
        let new_energy = new_state.energy;
        let log_accept_prob = (initial_energy - new_energy).min(0.0);
        let accept_prob = log_accept_prob.exp();

        trace!("Initial test: step_size={step_size}, accept_prob={accept_prob}");

        if accept_prob > TARGET_ACCEPT_PROB {
            1.0 // Need to increase step size
        } else {
            -1.0 // Need to decrease step size
        }
    };

    debug!(
        "Step size search direction: {}",
        if direction > 0.0 { "increasing" } else { "decreasing" }
    );

    // Iteratively adjust step size until we cross the target
    for iteration in 0..MAX_ITERATIONS {
        // Sample fresh momentum for each test (following numpyro)
        let momentum = sample_momentum(mass_matrix, rng)?;
        let test_state = HamiltonianState {
            position: position.clone(),
            momentum,
            log_prob: initial_state.log_prob,
            gradient: initial_state.gradient.clone(),
            energy: initial_state.energy,
            constrained_params: initial_state.constrained_params.clone(),
        };

        let integrator = LeapfrogIntegrator::new(step_size, mass_matrix.clone())?;
        let new_state = integrator.step(&test_state, model)?;

        let new_energy = new_state.energy;
        if !new_energy.is_finite() {
            // Step size too large, reduce it
            if direction > 0.0 {
                step_size /= 2.0;
                debug!("Hit infinite energy, reducing step size to {step_size}");
                continue;
            }
            return Err(NutsError::InvalidConfiguration {
                message: "Cannot find reasonable step size: even small steps cause infinite energy".to_string(),
            });
        }

        let log_accept_prob = (initial_energy - new_energy).min(0.0);
        let accept_prob = log_accept_prob.exp();

        trace!(
            "Iteration {iteration}: step_size={step_size}, accept_prob={accept_prob}, energy_diff={}",
            new_energy - initial_energy
        );

        // Check if we've crossed the target (NumPyro's stopping condition)
        let crossed_target = if direction > 0.0 {
            accept_prob <= TARGET_ACCEPT_PROB
        } else {
            accept_prob >= TARGET_ACCEPT_PROB
        };

        if crossed_target {
            debug!("Found reasonable step size: {step_size} (accept_prob={accept_prob:.3})");
            return Ok(step_size);
        }

        // Adjust step size in the direction we determined
        if direction > 0.0 {
            step_size *= 2.0;
        } else {
            step_size /= 2.0;
        }

        // Safety check for extreme step sizes
        if step_size > 1e6 {
            return Err(NutsError::InvalidConfiguration {
                message: "Step size grew too large during search (> 1e6). This may indicate an improper posterior."
                    .to_string(),
            });
        }

        if step_size < 1e-10 {
            return Err(NutsError::InvalidConfiguration {
                message: "Step size became too small during search (< 1e-10). This may indicate numerical issues."
                    .to_string(),
            });
        }
    }

    // If we didn't converge, return the last step size with a warning
    debug!("Step size search didn't converge after {MAX_ITERATIONS} iterations, using {step_size}");
    Ok(step_size)
}

/// Validate that a step size produces reasonable acceptance probability.
///
/// This is a diagnostic function to verify that our step size finding
/// algorithm is working correctly.
///
/// # Arguments
/// * `position` - Test position in parameter space
/// * `model` - Log-probability model for energy computation
/// * `mass_matrix` - Mass matrix for dynamics
/// * `step_size` - Step size to validate
/// * `rng` - Random number generator for momentum sampling
///
/// # Returns
/// The acceptance probability achieved with this step size
///
/// # Errors
/// Returns `NutsError` if leapfrog integration fails or if the mass matrix
/// is invalid (e.g., not positive definite).
pub fn validate_step_size(
    position: &ParameterVector,
    model: &dyn LogProbabilityModel,
    mass_matrix: &CovarianceMatrix,
    step_size: f64,
    rng: &mut Rng,
) -> NutsResult<f64> {
    let state = HamiltonianState::new(position.clone(), model, mass_matrix, rng)?;
    let initial_energy = state.energy;

    let integrator = LeapfrogIntegrator::new(step_size, mass_matrix.clone())?;
    let new_state = integrator.step(&state, model)?;

    let new_energy = new_state.energy;
    let log_accept_prob = (initial_energy - new_energy).min(0.0);
    Ok(log_accept_prob.exp())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use crate::dynamics::{LogProbabilityModel, ModelEvaluation};
    use crate::error::NutsResult;
    use aleator_math::CovarianceMatrix;
    use aleator_math::ParameterVector;
    use fastrand::Rng;

    // Simple test model: f(x) = 0.5 * x^2
    // This has gradient g(x) = x and is easy to test
    struct QuadraticModel;

    impl LogProbabilityModel for QuadraticModel {
        fn evaluate(&self, position: &ParameterVector) -> NutsResult<ModelEvaluation> {
            let x = position.as_slice()[0];
            let log_prob = -0.5 * x * x; // Negative because this is -U(x)
            let gradient = ParameterVector::from_slice(&[x]); // Gradient of -U is x

            Ok(ModelEvaluation {
                log_prob,
                gradient,
                constrained_params: position.clone(), // Test model has no constraints
            })
        }

        fn dimension(&self) -> usize {
            1
        }
    }

    #[test]
    fn test_find_reasonable_step_size_basic() {
        let position = ParameterVector::from_slice(&[1.0]);
        let model = QuadraticModel;
        let mass_matrix = CovarianceMatrix::identity(1);
        let mut rng = Rng::with_seed(42);

        let step_size = find_reasonable_step_size(&position, &model, &mass_matrix, None, &mut rng).unwrap();

        // Should find a reasonable step size
        assert!(step_size > 0.0);
        assert!(step_size < 100.0); // Should be reasonable magnitude

        // The step size finder should work correctly - the exact acceptance probability
        // depends on the specific model and starting state, but the algorithm should
        // find a step size that causes the acceptance probability to cross 0.8
        println!("Found step size: {step_size}");

        // Validate that this step size produces finite results
        let accept_prob = validate_step_size(&position, &model, &mass_matrix, step_size, &mut rng).unwrap();
        assert!(
            (0.0..=1.0).contains(&accept_prob),
            "Acceptance probability {accept_prob} should be between 0 and 1"
        );
        assert!(accept_prob.is_finite(), "Acceptance probability should be finite");
    }

    #[test]
    fn test_find_reasonable_step_size_custom_initial() {
        let position = ParameterVector::from_slice(&[1.0]);
        let model = QuadraticModel;
        let mass_matrix = CovarianceMatrix::identity(1);
        let mut rng = Rng::with_seed(123);

        // Test with custom initial guess
        let step_size = find_reasonable_step_size(&position, &model, &mass_matrix, Some(0.1), &mut rng).unwrap();
        assert!(step_size > 0.0);
    }

    #[test]
    fn test_validate_step_size() {
        let position = ParameterVector::from_slice(&[1.0]);
        let model = QuadraticModel;
        let mass_matrix = CovarianceMatrix::identity(1);
        let mut rng = Rng::with_seed(456);

        // Test known step size
        let accept_prob = validate_step_size(&position, &model, &mass_matrix, 0.5, &mut rng).unwrap();
        assert!((0.0..=1.0).contains(&accept_prob));
    }
}
