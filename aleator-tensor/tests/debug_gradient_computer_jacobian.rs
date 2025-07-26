//! Debug test for `GradientComputer` Jacobian correction

#![allow(clippy::panic)]

#[cfg(feature = "burn-backend")]
mod debug_tests {
    use aleator::Context;
    use aleator::inference::Program;
    use aleator::inference::autodiff::GradientComputer;
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::distributions::gamma;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Simple program with Gamma distribution
    struct GammaProgram {
        #[allow(dead_code)]
        observation: f64,
    }

    impl Program<TestBackend> for GammaProgram {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample from Gamma(3, 1) - mean = 3
            let x = ctx.sample("x", &gamma(ctx.backend(), 3.0, 1.0))?;

            // Observe the value
            ctx.observe("obs", &gamma(ctx.backend(), 3.0, 1.0), x)?;

            Ok(())
        }
    }

    #[test]
    fn test_gradient_computer_jacobian() {
        let backend = TestBackend::new();
        let program = GammaProgram { observation: 3.0 };

        // Create gradient computer
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // Test at different points in unconstrained space
        let test_points = vec![-2.0, -1.0, 0.0, 1.0, 2.0];

        for &y in &test_points {
            // Create unconstrained parameter
            let unconstrained = vec![backend.scalar(y)];

            // Compute log prob and gradient
            let (log_prob, gradients) = gradient_computer
                .compute_log_prob_and_gradient(&program, &backend, &unconstrained)
                .unwrap();

            let log_prob_val = log_prob.as_scalar();
            let gradient_val = gradients[0].as_scalar();

            // The constrained value is x = exp(y)
            let x = y.exp();

            println!("y = {y:.4}, x = exp(y) = {x:.4}");
            println!("  Log prob: {log_prob_val:.4}");
            println!("  Gradient: {gradient_val:.4}");

            // For Gamma(3,1), the log prob should include:
            // 1. The prior: (3-1)*log(x) - x = 2*log(x) - x
            // 2. The observation (same distribution)
            // 3. The Jacobian: log|dx/dy| = log(exp(y)) = y
            //
            // Total: 2*(2*log(x) - x) + y = 4*log(x) - 2*x + y
            let expected_log_prob = 4.0f64.mul_add(x.ln(), -(2.0 * x)) + y;

            // The difference should be just the constant terms
            println!("  Expected (up to const): {expected_log_prob:.4}");

            // Verify gradient is finite and reasonable
            assert!(gradient_val.is_finite(), "Gradient should be finite");
            assert!(log_prob_val.is_finite(), "Log prob should be finite");
        }
    }

    #[test]
    fn test_jacobian_correction_present() {
        let backend = TestBackend::new();

        // Program that just has a Gamma prior
        struct SimplePrior;
        impl Program<TestBackend> for SimplePrior {
            type Output = ();
            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                let _x = ctx.sample("x", &gamma(ctx.backend(), 3.0, 1.0))?;
                Ok(())
            }
        }

        let program = SimplePrior;
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // Compare log prob at two different unconstrained values
        let y1 = 0.0; // x1 = exp(0) = 1
        let y2 = 1.0; // x2 = exp(1) = e

        let (log_prob1, _) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &[backend.scalar(y1)])
            .unwrap();

        let (log_prob2, _) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &[backend.scalar(y2)])
            .unwrap();

        let lp1 = log_prob1.as_scalar();
        let lp2 = log_prob2.as_scalar();

        println!("Log prob at y=0: {lp1:.4}");
        println!("Log prob at y=1: {lp2:.4}");

        // The difference should include the Jacobian correction
        // log p(y2) - log p(y1) = log p(x2) - log p(x1) + (y2 - y1)
        let diff = lp2 - lp1;
        println!("Difference: {diff:.4}");

        // For Gamma(3,1): log p(x) = 2*log(x) - x + const
        // log p(e) - log p(1) = 2*log(e) - e - (2*log(1) - 1)
        //                     = 2*1 - e - (0 - 1)
        //                     = 2 - e + 1
        //                     = 3 - e
        let expected_prior_diff = 3.0 - std::f64::consts::E;
        let expected_total_diff = expected_prior_diff + 1.0; // +1 for Jacobian

        println!("Expected prior diff: {expected_prior_diff:.4}");
        println!("Expected total diff: {expected_total_diff:.4}");

        // Check that the difference is close to expected
        assert!(
            (diff - expected_total_diff).abs() < 0.01,
            "Jacobian correction not applied correctly: diff = {diff}, expected = {expected_total_diff}",
        );
    }
}
