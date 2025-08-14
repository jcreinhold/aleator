//! Integration test showing the complete Value system workflow.
//!
//! This test demonstrates the seamless interface where users can write
//! natural mathematical expressions that automatically build computation graphs.

#[cfg(test)]
mod tests {
    use crate::autodiff::GradientEngine;
    use crate::autodiff::context::GradientContext;
    use crate::autodiff::distributions::normal;
    use std::sync::Arc;

    #[test]
    fn test_value_integration_execution_mode() {
        // Test in execution mode - should work like regular f64
        let engine = Arc::new(GradientEngine::new());
        let mut ctx = GradientContext::new::<()>(engine);

        // Sample using the new Value-based method
        let log_sigma = ctx.sample("log_sigma", &normal(0.0, 1.0)).unwrap();
        assert!(log_sigma.is_immediate());

        // Apply mathematical operations with context
        let sigma = log_sigma.clone().exp_ctx(&mut ctx).unwrap();
        assert!(sigma.is_immediate());

        // Verify mathematical correctness
        let log_val = log_sigma.into_immediate();
        let sigma_val = sigma.into_immediate();
        assert!((sigma_val - log_val.exp()).abs() < 1e-10);
    }

    #[test]
    fn test_value_integration_recording_mode() {
        // Test in recording mode - should build graph nodes
        let mut ctx = GradientContext::new_recording();

        // Sample using the new Value-based method
        let log_sigma = ctx.sample("log_sigma", &normal(0.0, 1.0)).unwrap();
        assert!(log_sigma.is_node());

        // Apply mathematical operations with context - should create graph nodes
        let sigma = log_sigma.clone().exp_ctx(&mut ctx).unwrap();
        assert!(sigma.is_node());

        // Different node IDs indicate graph was built
        let log_sigma_node = log_sigma.into_node();
        let sigma_node = sigma.into_node();
        assert_ne!(log_sigma_node, sigma_node);

        // Verify we can build the graph
        let _graph = ctx.into_graph().expect("Should build valid computation graph");
    }

    #[test]
    fn test_mixed_operations() {
        // Test mixing Value operations with f64 constants
        let engine = Arc::new(GradientEngine::new());
        let mut ctx = GradientContext::new::<()>(engine);

        let x = ctx.sample("x", &normal(0.0, 1.0)).unwrap();
        let y = x.clone() * 2.0.into(); // Convert f64 to Value
        let z = (x + 1.0.into()).sqrt_ctx(&mut ctx).unwrap();

        // Should all work in execution mode
        assert!(y.is_immediate());
        assert!(z.is_immediate());
    }

    #[test]
    fn test_chain_rule_setup() {
        // Test that sets up a chain rule scenario that should work with gradients
        let mut ctx = GradientContext::new_recording();

        // This models: y ~ Normal(exp(log_sigma), 1) where log_sigma ~ Normal(0, 1)
        let log_sigma = ctx.sample("log_sigma", &normal(0.0, 1.0)).unwrap();
        let _sigma = log_sigma.exp_ctx(&mut ctx).unwrap();

        // For complete integration, we'd need:
        // ctx.observe("y", &normal(0.0, sigma), 2.0)?;
        // But this requires Value-aware distribution constructors

        let _graph = ctx.into_graph().expect("Chain rule graph should build successfully");
    }
}
