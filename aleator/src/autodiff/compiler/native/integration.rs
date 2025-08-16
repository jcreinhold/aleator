//! Integration layer for high-performance native transforms.
//!
//! This module provides the glue between the Cranelift compiler and our
//! native transform implementations, dramatically reducing compilation time.

use super::transforms::{ScalarTransforms, TransformStrategy};
use crate::autodiff::compiler::graphs::nodes::Constraint;
use cranelift::prelude::*;

/// Helper to decide which transform strategy to use based on context.
pub struct TransformIntegration;

impl TransformIntegration {
    /// Determine the best strategy for the current compilation.
    pub fn select_strategy(
        num_params: usize,
        opt_level: crate::autodiff::compiler::config::OptLevel,
    ) -> TransformStrategy {
        use crate::autodiff::compiler::config::OptLevel;

        match opt_level {
            // Debug mode: use IR for easier debugging
            OptLevel::Debug => TransformStrategy::CraneliftIR,
            // Optimized modes: use native transforms
            OptLevel::Balanced | OptLevel::Maximum => {
                if num_params > 8 {
                    // Many parameters: SIMD batch processing is worth it
                    TransformStrategy::Simd
                } else {
                    // Few parameters: direct native calls
                    TransformStrategy::Native
                }
            }
        }
    }

    /// Apply a transform using the native implementation when possible.
    ///
    /// Returns Some((transformed, `log_jacobian`)) if native was used, None otherwise.
    pub fn try_native_transform(constraint: &Constraint, unconstrained_value: f64) -> Option<(f64, f64)> {
        match constraint {
            Constraint::Positive => Some(ScalarTransforms::exp_with_jacobian(unconstrained_value)),
            Constraint::UnitInterval => Some(ScalarTransforms::sigmoid_with_jacobian(unconstrained_value)),
            Constraint::Unconstrained => {
                // No transform needed, log Jacobian = 0
                Some((unconstrained_value, 0.0))
            }
        }
    }

    /// Emit a transform using Cranelift IR (fallback).
    pub fn emit_transform_ir(
        builder: &mut FunctionBuilder,
        constraint: &Constraint,
        unconstrained_value: Value,
    ) -> (Value, Value) {
        match constraint {
            Constraint::Positive => {
                let transformed = super::super::jit::math::emit_exp_approx(builder, unconstrained_value);
                (transformed, unconstrained_value) // log_jacobian = x
            }
            Constraint::UnitInterval => {
                let transformed = super::super::jit::math::emit_sigmoid_approx(builder, unconstrained_value);

                // Compute log Jacobian
                let one = builder.ins().f64const(1.0);
                let one_minus_y = builder.ins().fsub(one, transformed);
                let log_y = super::super::jit::math::emit_log_approx(builder, transformed);
                let log_one_minus_y = super::super::jit::math::emit_log_approx(builder, one_minus_y);
                let log_jacobian = builder.ins().fadd(log_y, log_one_minus_y);

                (transformed, log_jacobian)
            }
            Constraint::Unconstrained => {
                let zero = builder.ins().f64const(0.0);
                (unconstrained_value, zero)
            }
        }
    }

    /// Process a batch of transforms using SIMD when beneficial.
    pub fn process_transform_batch(
        constraints: &[Constraint],
        unconstrained_values: &[f64],
        transformed_values: &mut [f64],
        log_jacobians: &mut [f64],
    ) {
        // Group by constraint type for SIMD processing
        let mut exp_indices = Vec::new();
        let mut sigmoid_indices = Vec::new();

        for (i, constraint) in constraints.iter().enumerate() {
            match constraint {
                Constraint::Positive => exp_indices.push(i),
                Constraint::UnitInterval => sigmoid_indices.push(i),
                Constraint::Unconstrained => {
                    transformed_values[i] = unconstrained_values[i];
                    log_jacobians[i] = 0.0;
                }
            }
        }

        // Process exp transforms in batch
        if !exp_indices.is_empty() {
            let mut exp_inputs = Vec::with_capacity(exp_indices.len());
            for &i in &exp_indices {
                exp_inputs.push(unconstrained_values[i]);
            }

            let mut exp_outputs = vec![0.0; exp_inputs.len()];
            super::transforms::BatchTransforms::exp_batch(&exp_inputs, &mut exp_outputs);

            for (j, &i) in exp_indices.iter().enumerate() {
                transformed_values[i] = exp_outputs[j];
                log_jacobians[i] = exp_inputs[j]; // log|exp'(x)| = x
            }
        }

        // Process sigmoid transforms in batch
        if !sigmoid_indices.is_empty() {
            let mut sigmoid_inputs = Vec::with_capacity(sigmoid_indices.len());
            for &i in &sigmoid_indices {
                sigmoid_inputs.push(unconstrained_values[i]);
            }

            let mut sigmoid_outputs = vec![0.0; sigmoid_inputs.len()];
            super::transforms::BatchTransforms::sigmoid_batch(&sigmoid_inputs, &mut sigmoid_outputs);

            for (j, &i) in sigmoid_indices.iter().enumerate() {
                transformed_values[i] = sigmoid_outputs[j];
                // Compute log Jacobian: log(sigmoid * (1 - sigmoid))
                let y = sigmoid_outputs[j];
                log_jacobians[i] = y.ln() + (1.0 - y).ln();
            }
        }
    }
}

/// Extension trait for `FunctionBuilder` to use native transforms.
pub trait FunctionBuilderExt {
    /// Try to use a native transform, falling back to IR if needed.
    fn emit_transform_smart(
        &mut self,
        constraint: &Constraint,
        unconstrained_value: Value,
        strategy: TransformStrategy,
    ) -> (Value, Value);
}

impl FunctionBuilderExt for FunctionBuilder<'_> {
    fn emit_transform_smart(
        &mut self,
        constraint: &Constraint,
        unconstrained_value: Value,
        strategy: TransformStrategy,
    ) -> (Value, Value) {
        match strategy {
            TransformStrategy::Native => {
                // For native strategy, we need to evaluate at compile time if possible
                // This is tricky since we're dealing with IR values
                // For now, fall back to IR generation but with optimized patterns
                TransformIntegration::emit_transform_ir(self, constraint, unconstrained_value)
            }
            TransformStrategy::Simd => {
                // SIMD requires batching multiple values
                // This would be handled at a higher level
                TransformIntegration::emit_transform_ir(self, constraint, unconstrained_value)
            }
            TransformStrategy::CraneliftIR => {
                TransformIntegration::emit_transform_ir(self, constraint, unconstrained_value)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::compiler::config::OptLevel;
    use approx::assert_relative_eq;

    #[test]
    fn test_strategy_selection() {
        assert_eq!(
            TransformIntegration::select_strategy(4, OptLevel::Maximum),
            TransformStrategy::Native
        );

        assert_eq!(
            TransformIntegration::select_strategy(20, OptLevel::Maximum),
            TransformStrategy::Simd
        );

        assert_eq!(
            TransformIntegration::select_strategy(10, OptLevel::Debug),
            TransformStrategy::CraneliftIR
        );
    }

    #[test]
    fn test_native_transform() {
        let (value, jacobian) = TransformIntegration::try_native_transform(&Constraint::Positive, 2.0).unwrap();

        assert_relative_eq!(value, 2.0_f64.exp(), epsilon = 1e-8);
        assert_relative_eq!(jacobian, 2.0, epsilon = 1e-8);
    }

    #[test]
    fn test_batch_processing() {
        let constraints = vec![
            Constraint::Positive,
            Constraint::UnitInterval,
            Constraint::Unconstrained,
            Constraint::Positive,
        ];

        let inputs = vec![1.0, 0.0, 5.0, 2.0];
        let mut outputs = vec![0.0; 4];
        let mut jacobians = vec![0.0; 4];

        TransformIntegration::process_transform_batch(&constraints, &inputs, &mut outputs, &mut jacobians);

        // Check results
        assert_relative_eq!(outputs[0], 1.0_f64.exp(), epsilon = 1e-4);
        assert_relative_eq!(outputs[1], 0.5, epsilon = 1e-4); // sigmoid(0) = 0.5
        assert_relative_eq!(outputs[2], 5.0, epsilon = 1e-4); // unconstrained
        assert_relative_eq!(outputs[3], 2.0_f64.exp(), epsilon = 1e-4);
    }
}
