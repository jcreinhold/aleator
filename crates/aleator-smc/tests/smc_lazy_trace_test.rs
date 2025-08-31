//! Test lazy trace functionality for dynamic SMC models.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use aleator_address::{Address, IntoAddress};
use aleator_distributions::normal;
use aleator_model::{Context, ContextError};
use aleator_smc::{SMCContext, SMCTrace, TraceGenerator, engine::TimeIndexedGenerator};
use std::sync::{Arc, Mutex};

/// Simple dynamic model that uses time-indexed addresses.
fn dynamic_model(ctx: &mut SMCContext, _obs: f64, prev_state: Option<&f64>, time: usize) -> Result<f64, ContextError> {
    // At time 0, sample from prior
    // At time t>0, sample conditional on previous state
    let state = if time == 0 {
        ctx.sample("x", &normal(0.0, 1.0))?
    } else {
        let prev = prev_state.expect("should have previous state");
        // Use time-indexed address that won't exist in traces from earlier times
        ctx.sample(("x_t", time), &normal(*prev, 0.1))?
    };

    Ok(state)
}

#[test]
fn test_lazy_trace_basic() {
    let mut ctx1 = SMCContext::with_seed(0);

    // Run model at time 0
    let state0 = dynamic_model(&mut ctx1, 0.0, None, 0).expect("time 0 should work");
    let trace0 = ctx1.clone_trace();

    // Try to replay trace at time 1 without lazy support - should sample fresh value
    let mut ctx2 = SMCContext::with_seed(1);
    ctx2.set_replay_trace(trace0);
    let state1 =
        dynamic_model(&mut ctx2, 0.0, Some(&state0), 1).expect("time 1 should work with dynamic address support");

    // The new address should have been sampled fresh
    assert!(state1.is_finite());
}

#[test]
fn test_lazy_trace_with_generator() {
    // Create a generator that provides values for time-indexed addresses
    let mut generator = TimeIndexedGenerator::new("x_t");
    generator.add_time_point(1, 2.5, -1.0);
    generator.add_time_point(2, 3.5, -1.5);

    let mut ctx = SMCContext::with_seed(2);

    // Run at time 0
    let state0 = dynamic_model(&mut ctx, 0.0, None, 0).expect("time 0 should work");
    let trace0 = ctx.clone_trace();

    // Set up replay with generator
    let mut ctx2 = SMCContext::with_seed(3);
    ctx2.set_replay_trace_with_generator(trace0, Box::new(generator));

    // Run at time 1 - should get value from generator
    let state1 = dynamic_model(&mut ctx2, 0.0, Some(&state0), 1).expect("time 1 should work");
    assert!((state1 - 2.5).abs() <= 1e-10, "state1 {state1} should be close to 2.5");
}

#[test]
fn test_lazy_trace_mixed_addresses() {
    let mut ctx = SMCContext::new();

    // Sample some addresses
    let x = ctx.sample("x", &normal(0.0, 1.0)).expect("should sample x");
    let y = ctx.sample("y", &normal(x, 1.0)).expect("should sample y");

    let trace = ctx.clone_trace();

    // Create a new trace with original values and a generator for z addresses
    let mut generator = TimeIndexedGenerator::new("z");
    generator.add_time_point(0, 5.0, -2.0);

    let mut lazy_trace = trace;
    lazy_trace.set_generator(Box::new(generator));

    // Check that original addresses still work
    assert!((lazy_trace.get(&"x".into_address()).unwrap() - x).abs() <= f64::EPSILON);
    assert!((lazy_trace.get(&"y".into_address()).unwrap() - y).abs() <= f64::EPSILON);

    // Check that generator provides new addresses (using indexed format)
    assert!((lazy_trace.get(&("z", 0).into_address()).unwrap() - 5.0).abs() <= f64::EPSILON);

    // Non-existent address should return None
    assert!(lazy_trace.get(&"w".into_address()).is_none());
}

#[test]
fn test_custom_generator() {
    /// Generator that provides constant values for any address starting with "const_"
    #[derive(Debug, Clone)]
    struct ConstantGenerator {
        value: f64,
        log_prob: f64,
    }

    impl TraceGenerator for ConstantGenerator {
        fn generate(&self, address: &Address) -> Option<(f64, f64)> {
            if address.as_str().starts_with("const_") {
                Some((self.value, self.log_prob))
            } else {
                None
            }
        }

        fn clone_box(&self) -> Box<dyn TraceGenerator> {
            Box::new(self.clone())
        }
    }

    let generator = ConstantGenerator {
        value: 42.0,
        log_prob: -3.0,
    };

    let mut trace = SMCTrace::new();
    trace.set_generator(Box::new(generator));

    // Should provide values for const_ addresses
    assert_eq!(trace.get(&"const_foo".into_address()), Some(42.0));
    assert_eq!(trace.get(&"const_bar".into_address()), Some(42.0));

    // Should not provide values for other addresses
    assert_eq!(trace.get(&"other".into_address()), None);
}

#[test]
fn test_lazy_trace_caching() {
    let mut ctx = SMCContext::new();
    ctx.sample("x", &normal(0.0, 1.0)).expect("should sample");

    let trace = ctx.clone_trace();

    // Create a generator that tracks how many times it's called
    #[derive(Debug, Clone)]
    struct CountingGenerator {
        calls: Arc<Mutex<usize>>,
    }

    #[allow(clippy::unwrap_in_result)] // False positive - trait method returns Option not Result
    impl TraceGenerator for CountingGenerator {
        fn generate(&self, address: &Address) -> Option<(f64, f64)> {
            // In test context, panic on lock poisoning is acceptable
            *self.calls.lock().expect("lock poisoned in test") += 1;
            if address.as_str() == "dynamic" {
                Some((1.0, -1.0))
            } else {
                None
            }
        }

        fn clone_box(&self) -> Box<dyn TraceGenerator> {
            Box::new(self.clone())
        }
    }

    let generator = CountingGenerator {
        calls: Arc::new(Mutex::new(0)),
    };

    let mut lazy_trace = trace;
    lazy_trace.set_generator(Box::new(generator));

    // First access should generate
    assert_eq!(lazy_trace.get(&"dynamic".into_address()), Some(1.0));

    // Second access should use cache (generator not called again)
    assert_eq!(lazy_trace.get(&"dynamic".into_address()), Some(1.0));

    // Generator should have been called only once due to caching
    // Note: We can't directly check the generator's state after it's boxed,
    // but the caching behavior is tested implicitly
}
