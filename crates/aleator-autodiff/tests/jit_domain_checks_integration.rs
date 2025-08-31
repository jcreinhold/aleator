//! Integration tests for JIT domain checking with conditional execution.
//!
//! These tests verify that domain checks correctly detect and handle
//! mathematical domain violations in JIT-compiled probabilistic models.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use std::f64::consts::E;

use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::{GradientContext, TrackedValue};
use aleator_model::{ContextError, Program};

/// Test model with logarithm of potentially negative values.
#[derive(Clone)]
struct LogDomainModel {
    x_mean: f64, // Mean value for sampling x
}

impl Program<GradientContext> for LogDomainModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample x from a normal distribution centered at x_mean
        let x = ctx.sample("x", &normal(self.x_mean, 0.1))?;

        // Compute log(x) - may violate domain if x <= 0
        let log_x = x.log();

        // Observe the result (creates log PDF term for log probability)
        ctx.observe("y", &normal(log_x, 0.1), 0.0)?;

        Ok(())
    }
}

/// Test model with square root of potentially negative values.
#[derive(Clone)]
struct SqrtDomainModel {
    x_mean: f64, // Mean value for sampling x
}

impl Program<GradientContext> for SqrtDomainModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample x from a normal distribution
        let x = ctx.sample("x", &normal(self.x_mean, 0.1))?;

        // Compute sqrt(x) - may violate domain if x < 0
        let sqrt_x = x.sqrt();

        // Observe the result
        ctx.observe("y", &normal(sqrt_x, 0.1), 1.0)?;

        Ok(())
    }
}

/// Test model with division by potentially zero values.
#[derive(Clone)]
struct DivisionDomainModel {
    num_mean: f64,
    denom_mean: f64,
}

impl Program<GradientContext> for DivisionDomainModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample numerator and denominator
        let num = ctx.sample("num", &normal(self.num_mean, 0.1))?;
        let denom = ctx.sample("denom", &normal(self.denom_mean, 0.1))?;

        // Compute division - may violate domain if denom == 0
        let result = num / denom;

        // Observe the result
        ctx.observe("y", &normal(result, 0.1), 2.0)?;

        Ok(())
    }
}

#[test]
fn test_log_domain_check_valid_input() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    // Model with positive mean - unlikely to violate domain
    let model = LogDomainModel { x_mean: 2.0 };

    // Create a gradient computer with domain checking enabled
    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };

    // Model has 1 parameter (x sampled from normal)
    let computer = GradientComputer::new(&model, 1, config).expect("Should create computer");

    // Use a positive value for x
    let params = vec![2.0];
    let result = computer
        .compute(&params)
        .expect("Should compute for valid input without crashing");

    // The computation should succeed with finite log probability
    assert!(result.log_prob.is_finite(), "Log prob should be finite for valid input");
}

#[test]
fn test_log_domain_check_invalid_input() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    // Model with negative mean - likely to violate domain
    let model = LogDomainModel { x_mean: -1.0 };

    // Create a gradient computer with domain checking enabled
    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };

    let computer = GradientComputer::new(&model, 1, config).expect("Should create computer");

    // Use a negative value for x
    let params = vec![-0.5];
    let result = computer
        .compute(&params)
        .expect("Should not crash even with domain violation");

    // The computation should complete with a finite (but possibly extreme) value
    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite even with domain violation (safe value returned)"
    );
}

#[test]
fn test_sqrt_domain_check_valid_input() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    // Model with positive mean
    let model = SqrtDomainModel { x_mean: 4.0 };
    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };

    let computer = GradientComputer::new(&model, 1, config).expect("Should create computer");

    // Use a positive value
    let params = vec![4.0];
    let result = computer.compute(&params).expect("Should compute for valid input");

    assert!(result.log_prob.is_finite(), "Log prob should be finite for valid input");
}

#[test]
fn test_sqrt_domain_check_negative_input() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    // Model with negative mean - likely to violate domain
    let model = SqrtDomainModel { x_mean: -2.0 };
    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 1, config).expect("Should create computer");

    // Use a negative value
    let params = vec![-1.0];
    let result = computer
        .compute(&params)
        .expect("Should not crash even with domain violation");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite even with domain violation (safe value returned)"
    );
}

#[test]
fn test_division_domain_check_valid() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = DivisionDomainModel {
        num_mean: 10.0,
        denom_mean: 2.0,
    };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 2, config).expect("Should create computer");

    // Use values away from zero
    let params = vec![10.0, 2.0];
    let result = computer.compute(&params).expect("Should compute for valid input");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite for valid division"
    );
}

#[test]
fn test_division_by_zero_domain_check() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = DivisionDomainModel {
        num_mean: 10.0,
        denom_mean: 0.0, // Mean at zero - likely to cause division by zero
    };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 2, config).expect("Should create computer");

    // Use zero for denominator
    let params = vec![10.0, 0.0];
    let result = computer
        .compute(&params)
        .expect("Should not crash even with division by zero");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite even with division by zero (safe value returned)"
    );
}

/// Test model with ln1p (log(1+x)) which has a different domain.
#[derive(Clone)]
struct Ln1pDomainModel {
    x_mean: f64, // Mean value for sampling x
}

impl Program<GradientContext> for Ln1pDomainModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample x from a normal distribution
        let x = ctx.sample("x", &normal(self.x_mean, 0.1))?;

        // Compute ln1p(x) = log(1+x), defined for x > -1
        let result = (x + TrackedValue::from(1.0)).log();

        // Observe the result
        ctx.observe("y", &normal(result, 0.1), 0.0)?;

        Ok(())
    }
}

#[test]
fn test_ln1p_domain_check_valid() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = Ln1pDomainModel { x_mean: 0.0 };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 1, config).expect("Should create computer");

    let params = vec![0.0];
    let result = computer
        .compute(&params)
        .expect("Should compute gradient for valid input");

    assert!(result.log_prob.is_finite(), "Log prob should be finite for valid input");
}

#[test]
fn test_ln1p_domain_check_boundary() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = Ln1pDomainModel { x_mean: -0.5 };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 1, config).expect("Should create computer");

    let params = vec![-0.5];
    let result = computer
        .compute(&params)
        .expect("Should compute gradient for boundary input");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite for boundary input"
    );
}

#[test]
fn test_ln1p_domain_check_invalid() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = Ln1pDomainModel { x_mean: -2.0 };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 1, config).expect("Should create computer");

    let params = vec![-2.0];
    let result = computer
        .compute(&params)
        .expect("Should not crash even with domain violation");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite even with domain violation (safe value returned)"
    );
}

/// Complex model that chains multiple operations with potential domain violations.
#[derive(Clone)]
struct ChainedDomainModel {
    x_mean: f64,
    y_mean: f64,
}

impl Program<GradientContext> for ChainedDomainModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample x and y from normal distributions
        let x = ctx.sample("x", &normal(self.x_mean, 0.1))?;
        let y = ctx.sample("y", &normal(self.y_mean, 0.1))?;

        // Chain of operations: sqrt(x) / log(y)
        // Domain violations if x < 0 or y <= 0 or log(y) == 0
        let sqrt_x = x.sqrt();
        let log_y = y.log();
        let result = sqrt_x / log_y;

        // Observe the result
        ctx.observe("result", &normal(result, 0.1), 1.0)?;

        Ok(())
    }
}

#[test]
fn test_chained_operations_all_valid() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = ChainedDomainModel { x_mean: 4.0, y_mean: E }; // e ≈ 2.718

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 2, config).expect("Should create computer");

    let params = vec![4.0, E];
    let result = computer
        .compute(&params)
        .expect("Should compute gradient for valid inputs");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite for valid inputs"
    );
}

#[test]
fn test_chained_operations_first_invalid() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = ChainedDomainModel {
        x_mean: -4.0,
        y_mean: 2.0,
    };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 2, config).expect("Should create computer");

    let params = vec![-4.0, 2.0];
    let result = computer
        .compute(&params)
        .expect("Should not crash even with domain violation");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite even with negative sqrt input (safe value returned)"
    );
}

#[test]
fn test_chained_operations_second_invalid() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = ChainedDomainModel {
        x_mean: 4.0,
        y_mean: -1.0,
    };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 2, config).expect("Should create computer");

    let params = vec![4.0, -1.0];
    let result = computer
        .compute(&params)
        .expect("Should not crash even with domain violation");

    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite even with negative log input (safe value returned)"
    );
}

#[test]
fn test_chained_operations_divide_by_zero() {
    use aleator_autodiff::{CompilerConfig, GradientComputer};

    let model = ChainedDomainModel {
        x_mean: 4.0,
        y_mean: 1.0,
    };

    let config = CompilerConfig {
        check_domains: true,
        ..Default::default()
    };
    let computer = GradientComputer::new(&model, 2, config).expect("Should create computer");

    let params = vec![4.0, 1.0];
    let result = computer
        .compute(&params)
        .expect("Should not crash even with division by zero");

    // When y=1, ln(y)=0, so we divide by zero - but safe value is returned
    assert!(
        result.log_prob.is_finite(),
        "Log prob should be finite even when dividing by ln(1)=0 (safe value returned)"
    );
}
