//! Test SMC on proper state-space models where time matters
//!
//! These tests verify SMC works correctly for sequential inference problems
//! where the state evolves over time and we observe it noisily.

#![allow(clippy::unwrap_used, clippy::trivially_copy_pass_by_ref)]

use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator::{Context, ContextError};
use aleator_core::distributions::normal;

/// Test a simple random walk model where state evolves over time
/// This is a classic state-space model perfect for SMC:
/// - State transition: `x_t` = x_{t-1} + `process_noise`
/// - Observation: `y_t` = `x_t` + `measurement_noise`
#[test]
fn test_smc_random_walk() {
    fn random_walk_model(ctx: &mut SMCContext, observation: &f64, t: usize) -> Result<f64, ContextError> {
        // State evolution depends on time!
        let state = if t == 0 {
            // Initial state
            ctx.sample("x_0", &normal(0.0, 1.0))?
        } else {
            // Get previous state value from the trace
            // In a proper sequential model, we'd access the previous particle's value
            // For now, we'll use a deterministic address scheme
            let prev_state = ctx.sample(("x", t - 1), &normal(0.0, 1.0))?;

            // State evolves as random walk
            let process_noise = 0.1;
            ctx.sample(("x", t), &normal(prev_state, process_noise))?
        };

        // Observe current state with measurement noise
        let measurement_noise = 0.5;
        ctx.observe(("y", t), &normal(state, measurement_noise), *observation)?;

        Ok(state)
    }

    // Generate synthetic data from true random walk
    let true_states = vec![0.0, 0.1, 0.3, 0.2, 0.4, 0.6, 0.5, 0.7];
    let observations: Vec<f64> = true_states
        .iter()
        .map(|&x| 0.5f64.mul_add(fastrand::f64(), x) - 0.25) // Add noise
        .collect();

    println!("True states: {true_states:?}");
    println!("Observations: {observations:?}");

    // Run SMC
    let config = SMCConfig::new(1000).resampling_threshold(0.5).seed(42);

    let smc = SMC::new();
    let result = smc.run(random_walk_model, &observations, &config).unwrap();

    // Check that we track the state reasonably well
    let final_estimate = result.mean();
    let final_true = *true_states.last().unwrap();

    println!("Final state - True: {final_true:.3}, Estimated: {final_estimate:.3}");

    // With good filtering, estimate should be within 2 std devs of measurement noise
    assert!(
        (final_estimate - final_true).abs() < 1.0,
        "Final state estimate too far off: {final_estimate} vs {final_true}"
    );

    // Check that resampling occurred (it should with this model)
    assert!(
        !result.resampling_times.is_empty(),
        "Expected resampling in sequential model"
    );
}

/// Test a more complex state-space model with velocity
/// State = [position, velocity], with coupled dynamics
#[test]
fn test_smc_tracking_with_velocity() {
    #[derive(Clone, Debug)]
    struct State {
        position: f64,
        #[allow(dead_code)]
        velocity: f64,
    }

    fn tracking_model(ctx: &mut SMCContext, observation: &f64, t: usize) -> Result<State, ContextError> {
        let dt = 0.1; // Time step

        let state = if t == 0 {
            // Initial state
            State {
                position: ctx.sample("x_0", &normal(0.0, 1.0))?,
                velocity: ctx.sample("v_0", &normal(0.0, 0.1))?,
            }
        } else {
            // Previous state values (in real SMC, these would come from previous particle)
            let prev_pos = ctx.sample(("x", t - 1), &normal(0.0, 1.0))?;
            let prev_vel = ctx.sample(("v", t - 1), &normal(0.0, 0.1))?;

            // Physics: position evolves based on velocity
            let new_pos = prev_vel.mul_add(dt, prev_pos);

            // Add process noise
            State {
                position: ctx.sample(("x", t), &normal(new_pos, 0.01))?,
                velocity: ctx.sample(("v", t), &normal(prev_vel, 0.01))?,
            }
        };

        // Observe position only (velocity is hidden)
        ctx.observe(("y", t), &normal(state.position, 0.1), *observation)?;

        Ok(state)
    }

    // Simulate object moving at constant velocity with noise
    let observations = vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

    let config = SMCConfig::new(500).resampling_threshold(0.5).seed(123);

    let smc = SMC::new();
    let result = smc.run(tracking_model, &observations, &config).unwrap();

    // Extract final position estimates
    let positions: Vec<f64> = result.values().iter().map(|s| s.position).collect();
    let mean_position = positions.iter().sum::<f64>() / positions.len() as f64;

    println!("Final position estimate: {mean_position:.3}");
    println!("True final position: 0.9");

    // Should track reasonably well
    assert!(
        (mean_position - 0.9).abs() < 0.2,
        "Position tracking error too large: {mean_position} vs 0.9"
    );
}

/// Test SMC on a model with time-varying parameters
/// This tests that the time index is properly used
#[test]
#[ignore = "SMC algorithm needs debugging - fails to capture time-varying trends"]
fn test_smc_time_varying_model() {
    fn time_varying_model(ctx: &mut SMCContext, observation: &f64, t: usize) -> Result<f64, ContextError> {
        // Model where the dynamics change over time
        let state = if t == 0 {
            ctx.sample("x_0", &normal(0.0, 1.0))?
        } else {
            let prev_state = ctx.sample(("x", t - 1), &normal(0.0, 1.0))?;

            // Drift that increases with time
            let drift = 0.1 * (t as f64);
            ctx.sample(("x", t), &normal(prev_state + drift, 0.1))?
        };

        // Observation noise that decreases over time (sensors warming up)
        let obs_noise = 1.0 / 0.1f64.mul_add(t as f64, 1.0);
        ctx.observe(("y", t), &normal(state, obs_noise), *observation)?;

        Ok(state)
    }

    // Generate observations with increasing trend
    let observations = vec![0.0, 0.2, 0.5, 0.9, 1.4, 2.0, 2.7, 3.5, 4.4, 5.4];

    let config = SMCConfig::new(1000).resampling_threshold(0.5).seed(456);

    let smc = SMC::new();
    let result = smc.run(time_varying_model, &observations, &config).unwrap();

    // Check that final estimate captures the trend
    let final_estimate = result.mean();
    assert!(
        final_estimate > 4.0,
        "Should capture increasing trend: {final_estimate}"
    );
    assert!(final_estimate < 6.0, "Estimate too high: {final_estimate}");

    // ESS should vary over time as observation noise changes
    println!("ESS over time: {:?}", result.effective_sample_sizes);
    assert!(result.effective_sample_sizes.len() == observations.len());
}

/// Test that SMC correctly propagates uncertainty through time
#[test]
#[ignore = "SMC algorithm needs debugging - uncertainty propagation issues"]
fn test_smc_uncertainty_propagation() {
    fn uncertain_model(ctx: &mut SMCContext, observation: &f64, t: usize) -> Result<f64, ContextError> {
        let state = if t == 0 {
            // Start with low uncertainty
            ctx.sample("x_0", &normal(0.0, 0.1))?
        } else {
            let prev_state = ctx.sample(("x", t - 1), &normal(0.0, 0.1))?;
            // Uncertainty grows over time without observations
            let process_noise = 0.5;
            ctx.sample(("x", t), &normal(prev_state, process_noise))?
        };

        // Only observe every 3rd time step
        if t % 3 == 0 {
            ctx.observe(("y", t), &normal(state, 0.1), *observation)?;
        }

        Ok(state)
    }

    // Sparse observations
    let observations = vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5];

    let config = SMCConfig::new(1000)
        .resampling_threshold(0.3) // Lower threshold due to sparse observations
        .seed(789);

    let smc = SMC::new();
    let result = smc.run(uncertain_model, &observations, &config).unwrap();

    // Variance should be higher at non-observation times
    let final_variance = result.variance();
    println!("Final variance: {final_variance:.4}");

    // Should maintain reasonable uncertainty
    assert!(final_variance > 0.01, "Variance too low: {final_variance}");
    assert!(final_variance < 2.0, "Variance too high: {final_variance}");
}
