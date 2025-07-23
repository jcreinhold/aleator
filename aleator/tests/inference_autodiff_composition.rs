//! Gradient composition tests for probabilistic programs.
//!
//! This module verifies that gradients flow correctly through
//! composed probabilistic programs with multiple sample/observe statements.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod gradient_composition_tests {
    use aleator::Context;
    use aleator::inference::Program;
    use aleator::inference::autodiff::GradientComputer;
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::distributions::normal;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Simple program: prior + likelihood
    struct SimpleProgram;

    impl Program<TestBackend> for SimpleProgram {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Prior: x ~ N(0, 1)
            let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;

            // Likelihood: observe x with N(2, 1)
            ctx.observe("obs", &normal(ctx.backend(), 2.0, 1.0), x)?;

            Ok(())
        }
    }

    /// Nonlinear composition program
    struct NonlinearProgram;

    impl Program<TestBackend> for NonlinearProgram {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Prior: x ~ N(0, 1)
            let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;

            // Transform: y = x²
            let y = ctx.backend().mul(&x, &x);

            // Likelihood: observe y with N(4, 1)
            ctx.observe("obs", &normal(ctx.backend(), 4.0, 1.0), y)?;

            Ok(())
        }
    }

    /// Multi-parameter program
    struct MultiParameterProgram;

    impl Program<TestBackend> for MultiParameterProgram {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Priors
            let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;
            let y = ctx.sample("y", &normal(ctx.backend(), 1.0, 1.0))?;

            // Sum
            let sum = ctx.backend().add(&x, &y);

            // Likelihood: observe sum with N(3, 1)
            ctx.observe("obs", &normal(ctx.backend(), 3.0, 1.0), sum)?;

            Ok(())
        }
    }

    #[test]
    fn test_simple_composition_gradient() {
        let backend = TestBackend::new();
        let program = SimpleProgram;

        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
        assert_eq!(gradient_computer.num_parameters(), 1);
        assert_eq!(gradient_computer.parameter_names(), vec!["x"]);

        // Test at x = 1.5
        let x_val = 1.5;
        let params = vec![backend.scalar(x_val)];
        let (log_prob, gradients) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &params)
            .unwrap();

        // Total gradient = prior gradient + likelihood gradient
        // Prior N(0,1): d/dx = -x = -1.5
        // Likelihood N(2,1) at x: d/dx = -(x-2) = 0.5
        // Total: -1.5 + 0.5 = -1.0
        let expected_grad = -1.0;
        let actual_grad = gradients[0].as_scalar();

        assert!(
            (actual_grad - expected_grad).abs() < 1e-10,
            "Expected gradient {expected_grad}, got {actual_grad}"
        );

        // Verify log probability is finite
        assert!(log_prob.as_scalar().is_finite());
    }

    #[test]
    fn test_nonlinear_composition_gradient() {
        let backend = TestBackend::new();
        let program = NonlinearProgram;

        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // Test at x = 1.5
        let x_val = 1.5;
        let params = vec![backend.scalar(x_val)];
        let (_log_prob, gradients) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &params)
            .unwrap();

        // Chain rule: d/dx = prior_grad + d(likelihood)/dy * dy/dx
        // Prior N(0,1): d/dx = -x = -1.5
        // y = x², so dy/dx = 2x = 3.0
        // Likelihood N(4,1) at y=2.25: d/dy = -(y-4) = 1.75
        // Total: -1.5 + 1.75 * 3.0 = -1.5 + 5.25 = 3.75
        let expected_grad = 3.75;
        let actual_grad = gradients[0].as_scalar();

        assert!(
            (actual_grad - expected_grad).abs() < 1e-10,
            "Expected gradient {expected_grad}, got {actual_grad}"
        );
    }

    #[test]
    fn test_multi_parameter_gradient() {
        let backend = TestBackend::new();
        let program = MultiParameterProgram;

        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
        assert_eq!(gradient_computer.num_parameters(), 2);

        // Parameters must be sorted alphabetically
        assert_eq!(gradient_computer.parameter_names(), vec!["x", "y"]);

        // Test at x = 0.5, y = 1.5
        let params = vec![backend.scalar(0.5), backend.scalar(1.5)];
        let (_log_prob, gradients) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &params)
            .unwrap();

        // x gradient:
        // Prior N(0,1): d/dx = -x = -0.5
        // Likelihood N(3,1) at sum=2: d/d(sum) = -(sum-3) = 1.0
        // d(sum)/dx = 1, so total: -0.5 + 1.0 = 0.5
        let expected_grad_x = 0.5;

        // y gradient:
        // Prior N(1,1): d/dy = -(y-1) = -0.5
        // Likelihood contribution: same as x, = 1.0
        // Total: -0.5 + 1.0 = 0.5
        let expected_grad_y = 0.5;

        assert!(
            (gradients[0].as_scalar() - expected_grad_x).abs() < 1e-10,
            "Expected x gradient {}, got {}",
            expected_grad_x,
            gradients[0].as_scalar()
        );

        assert!(
            (gradients[1].as_scalar() - expected_grad_y).abs() < 1e-10,
            "Expected y gradient {}, got {}",
            expected_grad_y,
            gradients[1].as_scalar()
        );
    }

    #[test]
    fn test_gradient_zero_at_mode() {
        let backend = TestBackend::new();

        // Program where mode is known
        struct ModeProgram;

        impl Program<TestBackend> for ModeProgram {
            type Output = ();

            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                // Prior: x ~ N(1, 1)
                let x = ctx.sample("x", &normal(ctx.backend(), 1.0, 1.0))?;

                // Likelihood: observe x with N(3, 1)
                ctx.observe("obs", &normal(ctx.backend(), 3.0, 1.0), x)?;

                Ok(())
            }
        }

        let program = ModeProgram;
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // Mode is at weighted average: (1*1 + 3*1)/(1 + 1) = 2
        let params = vec![backend.scalar(2.0)];
        let (_log_prob, gradients) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &params)
            .unwrap();

        assert!(
            gradients[0].as_scalar().abs() < 1e-10,
            "Gradient at mode should be 0, got {}",
            gradients[0].as_scalar()
        );
    }

    #[test]
    fn test_multiple_observations() {
        let backend = TestBackend::new();

        struct MultiObsProgram;

        impl Program<TestBackend> for MultiObsProgram {
            type Output = ();

            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                // Prior: x ~ N(0, 1)
                let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;

                // Multiple observations of the same parameter
                ctx.observe("obs1", &normal(ctx.backend(), 1.0, 1.0), x.clone())?;
                ctx.observe("obs2", &normal(ctx.backend(), 2.0, 1.0), x.clone())?;
                ctx.observe("obs3", &normal(ctx.backend(), 3.0, 1.0), x)?;

                Ok(())
            }
        }

        let program = MultiObsProgram;
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        let x_val = 1.5;
        let params = vec![backend.scalar(x_val)];
        let (_log_prob, gradients) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &params)
            .unwrap();

        // Total gradient = sum of all gradients
        // Prior: -x = -1.5
        // Obs1: -(x-1) = -0.5
        // Obs2: -(x-2) = 0.5
        // Obs3: -(x-3) = 1.5
        // Total: -1.5 - 0.5 + 0.5 + 1.5 = 0
        let expected_grad = 0.0;

        assert!(
            (gradients[0].as_scalar() - expected_grad).abs() < 1e-10,
            "Expected gradient {}, got {}",
            expected_grad,
            gradients[0].as_scalar()
        );
    }
}
