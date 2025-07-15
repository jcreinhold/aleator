//! Integration tests for program execution.

use aleator::{
    normal,
    program::{Executor, Program},
};
use approx::assert_relative_eq;
use rand::rng;

#[test]
fn test_basic_program_execution() {
    let mut exec = Executor::new(rng());
    let x = exec.sample("x", &normal(0.0, 1.0)).unwrap();

    assert!(x.is_finite());
    assert_eq!(exec.trace().len(), 1);
    assert!(exec.trace().contains(&"x".into()));
}

#[test]
fn test_program_with_observations() {
    let mut exec = Executor::new(rng());
    exec.observe("obs", &normal(0.0, 1.0), 2.5).unwrap();

    let trace = exec.trace();
    assert_eq!(trace.len(), 1);

    let site = trace.get(&"obs".into()).unwrap();
    assert!(site.is_observed());
    assert_relative_eq!(site.value, 2.5);
}

#[test]
fn test_hierarchical_addressing() {
    let mut exec = Executor::new(rng());

    exec.enter_context("model");
    let x = exec.sample("x", &normal(0.0, 1.0)).unwrap();

    exec.enter_context("layer");
    let _y = exec.sample("y", &normal(x, 1.0)).unwrap();
    exec.exit_context();

    exec.exit_context();

    let trace = exec.trace();
    assert_eq!(trace.len(), 2);
    assert!(trace.contains(&"model.x".into()));
    assert!(trace.contains(&"model.layer.y".into()));
}

#[test]
fn test_program_abstraction() {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    let program: Program<f64, StdRng> = Program::new(|exec| {
        let x = exec.sample("x", &normal(0.0, 1.0))?;
        let y = exec.sample("y", &normal(x, 1.0))?;
        Ok(x + y)
    });

    let mut exec = Executor::new(StdRng::seed_from_u64(42));
    let result = (program.run)(&mut exec).unwrap();

    assert!(result.is_finite());
    assert_eq!(exec.trace().len(), 2);
}

#[test]
fn test_trace_replay() {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    // First execution
    let mut exec1 = Executor::new(StdRng::seed_from_u64(42));
    let x1 = exec1.sample("x", &normal(0.0, 1.0)).unwrap();
    let y1 = exec1.sample("y", &normal(x1, 1.0)).unwrap();
    let trace1 = exec1.trace();

    // Replay with same trace
    let mut exec2 = Executor::replay(StdRng::seed_from_u64(123), &trace1);
    let x2 = exec2.sample("x", &normal(0.0, 1.0)).unwrap();
    let y2 = exec2.sample("y", &normal(x2, 1.0)).unwrap();

    // Should get same values
    assert_relative_eq!(x1, x2);
    assert_relative_eq!(y1, y2);

    // Log probabilities should be recomputed correctly
    let trace2 = exec2.trace();
    assert_relative_eq!(
        trace1.get(&"x".into()).unwrap().log_prob,
        trace2.get(&"x".into()).unwrap().log_prob
    );
}
