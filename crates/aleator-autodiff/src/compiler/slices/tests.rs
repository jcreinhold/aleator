//! Tests for the vertical slice architecture.

#[cfg(test)]
mod tests {
    use crate::api::GradientContext;
    use crate::compiler::slices::{
        DifferentiationSlice, ModelComplexity, SliceConfig, SliceSelector,
        tape_based::{TapeBasedSlice, TapeConfig},
    };

    #[test]
    fn test_tape_based_slice_creation() {
        let config = TapeConfig::new();
        let slice = TapeBasedSlice::new(config);
        
        assert_eq!(slice.name(), "tape_based");
        assert!(slice.supports_model(ModelComplexity::Simple));
        assert!(slice.supports_model(ModelComplexity::Complex));
    }

    #[test]
    fn test_slice_selector() {
        let selector = SliceSelector::new();
        
        // Since no slices are registered yet, should return None
        let selected = selector.select(ModelComplexity::Simple);
        assert!(selected.is_none());
    }

    #[test]
    fn test_tape_config_with_gradient_checking() {
        let config = TapeConfig::new()
            .with_gradient_checking(1e-6);
        
        assert!(config.check_gradients);
        assert_eq!(config.fd_epsilon, 1e-6);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_model_complexity_selection() {
        // Test that different complexity levels are handled appropriately
        let complexities = [
            ModelComplexity::Simple,
            ModelComplexity::Moderate,
            ModelComplexity::Complex,
            ModelComplexity::Symbolic,
        ];
        
        for complexity in &complexities {
            // Tape-based should support all complexities
            let tape_config = TapeConfig::new();
            let tape_slice = TapeBasedSlice::new(tape_config);
            assert!(
                tape_slice.supports_model(*complexity),
                "Tape-based should support {:?}",
                complexity
            );
        }
    }

    #[test]
    fn test_vertical_slice_independence() {
        // Test that slices can be created and used independently
        let tape_slice = TapeBasedSlice::new(TapeConfig::new());
        
        // Each slice should have its own configuration and state
        assert_eq!(tape_slice.name(), "tape_based");
        assert!(!tape_slice.is_checking_enabled());
        
        // Create another with different config
        let checking_slice = TapeBasedSlice::new(
            TapeConfig::new().with_gradient_checking(1e-8)
        );
        assert!(checking_slice.is_checking_enabled());
    }
}

/// Integration tests for the tape-based slice.
#[cfg(test)]
mod tape_integration_tests {
    use super::*;
    use crate::compiler::slices::tape_based::{TapeBuilder, Operation};
    use crate::compiler::graphs::nodes::{Constraint, NodeId, OpType};

    #[test]
    fn test_tape_builder_basic() {
        let mut builder = TapeBuilder::new();
        
        // Add a simple computation: y = 2x + 1
        let x = builder.parameter(0, Constraint::Unconstrained, 3.0);
        let two = builder.constant(2.0);
        let one = builder.constant(1.0);
        
        let two_x = builder.operation(OpType::Mul, vec![x, two]).unwrap();
        let y = builder.operation(OpType::Add, vec![two_x, one]).unwrap();
        
        builder.mark_output(y);
        
        let tape = builder.build();
        assert_eq!(tape.num_parameters, 1);
        assert_eq!(tape.operations.len(), 2);
        
        // Verify the computation
        let y_value = tape.get_value(y);
        assert!(y_value.is_some());
        assert_eq!(y_value.unwrap(), 7.0); // 2*3 + 1 = 7
    }

    #[test]
    fn test_tape_gradient_computation() {
        use crate::compiler::slices::tape_based::TapeReplayer;
        
        let mut builder = TapeBuilder::new();
        
        // f(x) = x^2
        let x = builder.parameter(0, Constraint::Unconstrained, 4.0);
        let x_squared = builder.operation(OpType::Mul, vec![x, x]).unwrap();
        builder.mark_output(x_squared);
        
        let tape = builder.build();
        let replayer = TapeReplayer::new();
        
        // Compute gradient at x=4
        let (value, gradients) = replayer.compute_gradients(&tape, &[4.0]).unwrap();
        
        // f(4) = 16
        assert!((value - 16.0).abs() < 1e-10);
        // f'(4) = 2*4 = 8
        assert!((gradients[0] - 8.0).abs() < 1e-10);
    }

    #[test]
    fn test_constraint_gradient_adjustment() {
        use crate::compiler::slices::tape_based::TapeReplayer;
        
        let mut builder = TapeBuilder::new();
        
        // Parameter with positive constraint
        // Unconstrained value u=1.0 maps to constrained value exp(1.0)
        let u = builder.parameter(0, Constraint::Positive, 1.0_f64.exp());
        builder.mark_output(u);
        
        let tape = builder.build();
        let replayer = TapeReplayer::new();
        
        // Compute gradient with constraint adjustment
        let (value, gradients) = replayer.compute_gradients(&tape, &[1.0]).unwrap();
        
        // Value should be exp(1.0)
        assert!((value - 1.0_f64.exp()).abs() < 1e-10);
        
        // Gradient includes Jacobian adjustment:
        // For positive constraint: grad * exp(u) + 1
        let expected_grad = 1.0 * 1.0_f64.exp() + 1.0;
        assert!((gradients[0] - expected_grad).abs() < 1e-10);
    }
}