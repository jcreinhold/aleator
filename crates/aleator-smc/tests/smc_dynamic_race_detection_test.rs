//! Test that demonstrates fixing the race detection example with lazy traces.

#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::unwrap_used)]

use aleator_address::auto_indexed;
use aleator_distributions::{bernoulli, normal};
use aleator_model::{Context, ContextError};
use aleator_smc::{DynamicModelAdapter, SMC, SMCConfig, SMCContext};

/// Simplified race detection state
#[derive(Debug, Clone)]
struct SimpleRaceState {
    thread_active: Vec<bool>,
    race_detected: bool,
}

/// Simplified observation
#[derive(Debug, Clone)]
struct SimpleObservation {
    scheduled: Vec<bool>,
}

/// Simplified race detection model that uses time-indexed addresses
fn simple_race_model(
    ctx: &mut SMCContext,
    obs: &SimpleObservation,
    prev_state: Option<&SimpleRaceState>,
    time: usize,
) -> Result<SimpleRaceState, ContextError> {
    let n_threads = obs.scheduled.len();

    // Initialize or evolve state
    let mut state = match prev_state {
        None => SimpleRaceState {
            thread_active: vec![false; n_threads],
            race_detected: false,
        },
        Some(prev) => prev.clone(),
    };

    // For each thread, decide if it becomes active
    // This uses time-indexed addresses that won't exist in previous traces
    for (thread_id, &is_scheduled) in obs.scheduled.iter().enumerate() {
        if is_scheduled && !state.thread_active[thread_id] {
            // Time-indexed address - this is what caused the original error
            let activate_prob = ctx.sample((format!("activate_thread_{thread_id}"), time), &bernoulli(0.3))?;

            state.thread_active[thread_id] = activate_prob > 0.5;
        }
    }

    // Simple race detection: if 2+ threads are active, we have a race
    let active_count = state.thread_active.iter().filter(|&&a| a).count();
    if active_count >= 2 {
        state.race_detected = true;
    }

    // Observation model
    let expected_load = active_count as f64 / n_threads as f64;
    ctx.observe(
        auto_indexed(time),
        &normal(expected_load, 0.1),
        expected_load, // simplified: just observe the expected value
    )?;

    Ok(state)
}

#[test]
fn test_dynamic_race_detection_basic() {
    // Create observations
    let observations = vec![
        SimpleObservation {
            scheduled: vec![true, true, false],
        },
        SimpleObservation {
            scheduled: vec![true, false, true],
        },
        SimpleObservation {
            scheduled: vec![true, true, true],
        },
    ];

    // Create dynamic model adapter
    let adapter = DynamicModelAdapter::new(simple_race_model);

    // Run with a single particle to test basic functionality
    let config = SMCConfig::new(10).seed(42);
    let smc = SMC::new();

    // This would fail with the original implementation due to missing addresses
    // With lazy traces, it should work
    let result: Result<_, _> = smc.run(
        |ctx, obs, prev, t| adapter.run_with_dynamic_support(ctx, obs, prev, t, None),
        &observations,
        &config,
    );

    assert!(result.is_ok(), "Dynamic model should work with lazy traces");

    let smc_result = result.unwrap();

    // Check that we got reasonable results
    assert_eq!(smc_result.particles.len(), 10);

    // Debug: print race detection info
    let races_detected = smc_result.particles.iter().filter(|p| p.value.race_detected).count();
    println!(
        "Races detected: {} out of {} particles",
        races_detected,
        smc_result.particles.len()
    );

    // Check thread activation
    let active_threads = smc_result
        .particles
        .iter()
        .map(|p| p.value.thread_active.iter().filter(|&&a| a).count())
        .sum::<usize>();
    println!("Total active threads across particles: {active_threads}");

    // Model executed successfully - no assertion needed
}

#[test]
fn test_dynamic_race_detection_with_custom_generator() {
    // Create a custom generator that provides specific activation probabilities
    #[derive(Debug, Clone)]
    struct RaceGenerator;

    impl aleator_smc::TraceGenerator for RaceGenerator {
        fn generate(&self, address: &aleator_address::Address) -> Option<(f64, f64)> {
            // For thread activation addresses, return high probability
            if address.as_str().contains("activate_") {
                Some((1.0, 0.0)) // value=1.0 (activate), log_prob=0.0
            } else {
                None
            }
        }

        fn clone_box(&self) -> Box<dyn aleator_smc::TraceGenerator> {
            Box::new(self.clone())
        }
    }

    let observations = [
        SimpleObservation {
            scheduled: vec![true, true],
        },
        SimpleObservation {
            scheduled: vec![true, true],
        },
    ];

    let mut ctx = SMCContext::new();

    // Run time 0
    let state0 = simple_race_model(&mut ctx, &observations[0], None, 0).unwrap();
    let trace0 = ctx.clone_trace();

    // Set up replay with custom generator for time 1
    let mut ctx2 = SMCContext::new();
    ctx2.set_replay_trace_with_generator(trace0, Box::new(RaceGenerator));

    // Run time 1 - should use generator values
    let state1 = simple_race_model(&mut ctx2, &observations[1], Some(&state0), 1).unwrap();

    // With our generator always returning 1.0 for activation,
    // all scheduled threads should be active
    assert!(state1.thread_active.iter().all(|&a| a));
    assert!(state1.race_detected);
}

#[test]
fn test_race_detection_convergence() {
    // Test that the model converges to reasonable estimates
    let observations = vec![
        SimpleObservation {
            scheduled: vec![true, false, true],
        },
        SimpleObservation {
            scheduled: vec![true, true, false],
        },
        SimpleObservation {
            scheduled: vec![true, true, true],
        },
        SimpleObservation {
            scheduled: vec![false, true, true],
        },
    ];

    let adapter = DynamicModelAdapter::new(simple_race_model);
    let config = SMCConfig::new(100).seed(42);
    let smc = SMC::new();

    let result = smc
        .run(
            |ctx, obs, prev, t| adapter.run_with_dynamic_support(ctx, obs, prev, t, None),
            &observations,
            &config,
        )
        .unwrap();

    // Calculate race probability
    let race_probability =
        result.particles.iter().filter(|p| p.value.race_detected).count() as f64 / result.particles.len() as f64;

    // With these observations, we should have a reasonable race probability
    assert!(race_probability > 0.0 && race_probability < 1.0);

    // Check that ESS is reasonable
    let final_ess = result.effective_sample_sizes.last().unwrap();
    assert!(*final_ess > 10.0, "ESS should be reasonable");
}
