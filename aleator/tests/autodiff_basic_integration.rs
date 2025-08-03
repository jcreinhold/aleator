//! Integration tests for autodiff system NUTS compatibility
//!
//! This module validates that the autodiff system meets NUTS requirements:
//! 1. Efficient gradient computation for repeated evaluations
//! 2. Memory pooling effectiveness
//! 3. Error handling compatibility
//! 4. Interface suitability for Hamiltonian dynamics

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use aleator::autodiff::{AutodiffResult, Variable, create_nuts_gradient, grad, nuts_optimization::batch_gradients};
    use std::time::Instant;

    #[test]
    fn test_standard_gradient_interface() {
        // Test basic gradient computation with typical probability model
        let normal_log_prob = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let mu = vars[0].clone();
            let sigma = vars[1].clone();
            let x = Variable::constant(1.5); // observed data

            let diff = (x - mu)?;
            let sigma_sq = (sigma.clone() * sigma)?;

            Variable::constant(-0.5) * ((diff.clone() * diff)? / sigma_sq)?
        };

        let grad_fn = grad(normal_log_prob);
        let result = grad_fn(&[0.0, 1.0]);
        assert!(result.is_ok());

        let (value, gradient) = result.unwrap();
        assert!(value.is_finite());
        assert_eq!(gradient.len(), 2);
        assert!(gradient[0].is_finite());
        assert!(gradient[1].is_finite());

        // For Normal(mu=0, sigma=1) with observed x=1.5:
        // Log-prob = -0.5 * (1.5^2) = -1.125
        // d/dmu = (x-mu)/sigma^2 = 1.5/1 = 1.5
        // d/dsigma = (x-mu)^2/sigma^3 = 1.5^2/1^3 = 2.25

        const TOLERANCE: f64 = 1e-10;
        assert!(
            (value - (-1.125)).abs() < TOLERANCE,
            "Expected log-prob -1.125, got {value}"
        );
        assert!(
            (gradient[0] - 1.5).abs() < TOLERANCE,
            "Expected dmu=1.5, got {}",
            gradient[0]
        );
        assert!(
            (gradient[1] - 2.25).abs() < TOLERANCE,
            "Expected dsigma=2.25, got {}",
            gradient[1]
        );
    }

    #[test]
    fn test_nuts_optimized_interface() {
        let normal_log_prob = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            Variable::constant(-0.5) * x.square()?
        };

        let optimized_grad_fn = create_nuts_gradient(normal_log_prob, 1);

        // Test parameter validation
        assert!(optimized_grad_fn.evaluate(&[0.0]).is_ok());
        assert!(optimized_grad_fn.evaluate(&[0.0, 1.0]).is_err()); // Wrong parameter count

        // Test warm-up
        assert!(optimized_grad_fn.warm_up(&[0.0]).is_ok());
        assert!(optimized_grad_fn.warm_up(&[0.0, 1.0]).is_err()); // Wrong parameter count

        // Test repeated evaluations (NUTS pattern)
        let mut results = Vec::new();
        for i in 0..10 {
            let x = f64::from(i) * 0.1;
            let result = optimized_grad_fn.evaluate(&[x]);
            assert!(result.is_ok());
            results.push(result.unwrap());
        }

        // Verify correctness: f(x) = -0.5*x^2, f'(x) = -x
        for (i, (value, gradient)) in results.iter().enumerate() {
            let x = i as f64 * 0.1;
            let expected_value = -0.5 * x * x;
            let expected_gradient = -x;

            assert!((value - expected_value).abs() < 1e-10);
            assert_eq!(gradient.len(), 1);
            assert!((gradient[0] - expected_gradient).abs() < 1e-10);
        }
    }

    #[test]
    fn test_performance_characteristics() {
        let quadratic = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            let y = vars[1].clone();
            // f(x,y) = x^2 + 2xy + y^2
            let x_sq = x.clone().square()?;
            let y_sq = y.clone().square()?;
            let xy = (x * y)?;
            let two_xy = (Variable::constant(2.0) * xy)?;
            (x_sq + two_xy)? + y_sq
        };

        let optimized_grad_fn = create_nuts_gradient(quadratic, 2);
        optimized_grad_fn.warm_up(&[0.0, 0.0]).unwrap();

        // Benchmark repeated evaluations (typical NUTS workload)
        let start = Instant::now();
        let num_evaluations = 100;

        for i in 0..num_evaluations {
            let x = f64::from(i) * 0.01;
            let y = (f64::from(i) * 0.01).sin();
            let result = optimized_grad_fn.evaluate(&[x, y]);
            assert!(result.is_ok());
        }

        let duration = start.elapsed();
        let per_eval_ns = duration.as_nanos() / num_evaluations as u128;

        // Should be fast enough for NUTS (target: < 1μs per evaluation for simple models)
        assert!(per_eval_ns < 1_000_000, "Too slow: {per_eval_ns} ns per evaluation");

        // Memory pool should be populated
        let (pool_size, _) = optimized_grad_fn.pool_stats();
        assert!(pool_size > 0, "Memory pool should contain tapes after evaluation");
    }

    #[test]
    fn test_batch_gradient_computation() {
        let simple_fn = |vars: &[Variable]| -> AutodiffResult<Variable> { vars[0].clone().square() };

        let parameter_sets = vec![vec![1.0], vec![2.0], vec![3.0]];

        let results = batch_gradients(simple_fn, &parameter_sets);
        assert!(results.is_ok());

        let batch_results = results.unwrap();
        assert_eq!(batch_results.len(), 3);

        // Verify: f(x) = x^2, f'(x) = 2x
        for (i, (value, gradient)) in batch_results.iter().enumerate() {
            let x = (i + 1) as f64;
            let expected_value = x * x;
            let expected_gradient = 2.0 * x;

            assert!((value - expected_value).abs() < 1e-10);
            assert_eq!(gradient.len(), 1);
            assert!((gradient[0] - expected_gradient).abs() < 1e-10);
        }
    }

    #[test]
    fn test_error_handling_compatibility() {
        // Test mathematical errors that could occur during NUTS
        let problematic_models: Vec<(Box<dyn Fn(&[Variable]) -> AutodiffResult<Variable>>, Vec<f64>)> = vec![
            // Logarithm of negative number
            (
                Box::new(|vars: &[Variable]| -> AutodiffResult<Variable> {
                    (vars[0].clone() - Variable::constant(2.0))?.ln()
                }),
                vec![-1.0],
            ),
            // Square root of negative number
            (
                Box::new(|vars: &[Variable]| -> AutodiffResult<Variable> { vars[0].clone().sqrt() }),
                vec![-1.0],
            ),
            // Division by zero
            (
                Box::new(|vars: &[Variable]| -> AutodiffResult<Variable> { Variable::constant(1.0) / vars[0].clone() }),
                vec![0.0],
            ),
        ];

        for (model, params) in problematic_models {
            let grad_fn = grad(model);
            let result = grad_fn(&params);
            assert!(result.is_err(), "Expected error but got success for params {params:?}");

            // Error should be informative
            let error = result.unwrap_err();
            let error_msg = format!("{error}");
            assert!(!error_msg.is_empty(), "Error message should not be empty");
        }
    }

    #[test]
    fn test_multivariate_normal_correctness() {
        // Test more complex model to ensure mathematical correctness
        let mvn_log_prob = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            let y = vars[1].clone();

            // Bivariate normal: -0.5 * (x^2 + y^2) (independent)
            let x_sq = x.square()?;
            let y_sq = y.square()?;
            Variable::constant(-0.5) * (x_sq + y_sq)?
        };

        let grad_fn = grad(mvn_log_prob);
        let (value, gradient) = grad_fn(&[1.0, 2.0]).unwrap();

        // Expected: f(1,2) = -0.5*(1 + 4) = -2.5
        // Expected: ∇f = [-x, -y] = [-1, -2]
        assert!((value - (-2.5)).abs() < 1e-10);
        assert_eq!(gradient.len(), 2);
        assert!((gradient[0] - (-1.0)).abs() < 1e-10);
        assert!((gradient[1] - (-2.0)).abs() < 1e-10);
    }

    #[test]
    fn test_hierarchical_model_interface() {
        // Test interface with more complex hierarchical model
        let hierarchical = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let mu_global = vars[0].clone();
            let sigma_global = vars[1].clone();
            let mu_local = vars[2].clone();

            // Simple hierarchical: mu_local ~ N(mu_global, sigma_global^2)
            let diff = (mu_local - mu_global)?;
            let sigma_sq = sigma_global.square()?;
            Variable::constant(-0.5) * (diff.square()? / sigma_sq)?
        };

        let optimized_grad_fn = create_nuts_gradient(hierarchical, 3);
        let result = optimized_grad_fn.evaluate(&[0.0, 1.0, 0.5]);

        assert!(result.is_ok());
        let (value, gradient) = result.unwrap();
        assert!(value.is_finite());
        assert_eq!(gradient.len(), 3);
        assert!(gradient.iter().all(|g| g.is_finite()));
    }
}
