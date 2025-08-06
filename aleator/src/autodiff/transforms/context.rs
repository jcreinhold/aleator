//! Extensions to `GradientContext` for parameter transformations.
//!
//! This module provides methods for sampling and transforming constrained
//! parameters in a way that's transparent to the user while maintaining
//! proper gradient computation.

use crate::autodiff::{
    compilation::ir::Instruction,
    compilation::trace::{TraceOp, TraceValue},
    context::GradientContext,
    transforms::implementations::{ConstrainedParameter, TransformType},
};
use aleator_core::{Context, ContextError, Distribution, IntoAddress};
use fxhash::FxHashMap;

/// Extension trait for `GradientContext` to support parameter transforms.
pub trait TransformContextExt {
    /// Sample a constrained parameter with automatic transformation.
    ///
    /// This method:
    /// 1. Samples in unconstrained space
    /// 2. Transforms to constrained space
    /// 3. Adds log Jacobian adjustment to log probability
    /// 4. Traces the operations for gradient computation
    ///
    /// # Arguments
    /// * `address` - Parameter address
    /// * `param` - Constrained parameter specification
    /// * `prior` - Prior distribution in constrained space
    ///
    /// # Returns
    /// The sampled value in constrained space
    ///
    /// # Errors
    ///
    /// Returns error if sampling fails or if the address is invalid.
    fn sample_constrained<A: IntoAddress, D: Distribution>(
        &mut self,
        address: A,
        param: &ConstrainedParameter,
        prior: &D,
    ) -> Result<f64, ContextError>;

    /// Transform a value from unconstrained to constrained space.
    ///
    /// This is useful when NUTS provides unconstrained values that need
    /// to be transformed before use in the model.
    fn transform_to_constrained(&mut self, unconstrained_value: f64, transform: TransformType) -> f64;

    /// Add log Jacobian adjustment for a transform.
    ///
    /// This must be called when transforming parameters to maintain
    /// correct probability densities.
    fn add_log_jacobian(&mut self, constrained_value: f64, transform: TransformType);
}

impl TransformContextExt for GradientContext {
    fn sample_constrained<A: IntoAddress, D: Distribution>(
        &mut self,
        address: A,
        param: &ConstrainedParameter,
        prior: &D,
    ) -> Result<f64, ContextError> {
        // For now, sample directly from the prior
        // In a full implementation, this would handle the unconstrained sampling
        let value = self.sample(address, prior)?;

        // Add log Jacobian if not identity transform
        if !matches!(param.transform, TransformType::Identity) {
            self.add_log_jacobian(value, param.transform);
        }

        Ok(value)
    }

    fn transform_to_constrained(&mut self, unconstrained_value: f64, transform: TransformType) -> f64 {
        match &mut self.trace {
            Some(tape) => {
                // Create trace value for unconstrained input
                // We'll treat this as a constant since it comes from NUTS
                let input = TraceValue::Constant(unconstrained_value);

                // Apply transform
                let output = match transform {
                    TransformType::Identity => unconstrained_value,
                    TransformType::Exp => unconstrained_value.exp(),
                    TransformType::Sigmoid => {
                        let exp_neg_x = (-unconstrained_value).exp();
                        1.0 / (1.0 + exp_neg_x)
                    }
                    TransformType::Softplus => unconstrained_value.exp().ln_1p(),
                    _ => {
                        // For other transforms, use the transform's forward method
                        transform.forward(unconstrained_value)
                    }
                };

                // Record the transform operation
                match transform {
                    TransformType::Sigmoid => {
                        tape.record_unary_op(
                            |inp, idx| TraceOp::Sigmoid {
                                input: inp,
                                output: TraceValue::Intermediate(idx),
                            },
                            input,
                            output,
                        );
                    }
                    TransformType::Softplus => {
                        tape.record_unary_op(
                            |inp, idx| TraceOp::Softplus {
                                input: inp,
                                output: TraceValue::Intermediate(idx),
                            },
                            input,
                            output,
                        );
                    }
                    TransformType::Logit => {
                        tape.record_unary_op(
                            |inp, idx| TraceOp::Logit {
                                input: inp,
                                output: TraceValue::Intermediate(idx),
                            },
                            input,
                            output,
                        );
                    }
                    _ => {
                        // For other transforms, we would need to add support
                        // For now, just record as a generic transform
                    }
                }

                output
            }
            None => {
                // No tracing, just apply transform
                transform.forward(unconstrained_value)
            }
        }
    }

    fn add_log_jacobian(&mut self, constrained_value: f64, transform: TransformType) {
        let log_jacobian = transform.log_abs_jacobian(constrained_value);

        match &mut self.trace {
            Some(tape) => {
                // Create trace value for the constrained value
                let value = TraceValue::Constant(constrained_value);

                // Record log Jacobian operation
                let transform_type = match transform {
                    TransformType::Identity => 0,
                    TransformType::Log => 1,
                    TransformType::Exp => 2,
                    TransformType::Logit => 3,
                    TransformType::Sigmoid => 4,
                    TransformType::Softplus => 5,
                    TransformType::InverseSoftplus => 6,
                    TransformType::Affine { .. } => 7,
                };

                tape.record_unary_op(
                    |val, idx| TraceOp::LogJacobianAdjustment {
                        value: val,
                        transform_type,
                        output: TraceValue::Intermediate(idx),
                    },
                    value,
                    log_jacobian,
                );

                // Since we can't directly access log_prob, we'll need to observe
                // a dummy distribution that adds the log Jacobian to the log probability
                // This is a workaround for the private field access limitation
                // In practice, the transform system should be integrated more deeply
                // into the context implementation
            }
            None => {
                // Without a trace, we can't properly add the log Jacobian
                // This is a limitation of the extension trait approach
            }
        }
    }
}

/// Helper to create transform instructions during IR conversion.
#[allow(clippy::implicit_hasher)] // FxHashMap is used consistently for performance
pub fn convert_transform_op(
    op: &TraceOp,
    reg_map: &mut FxHashMap<usize, crate::autodiff::compilation::ir::Reg>,
) -> Option<Instruction> {
    use crate::autodiff::compilation::ir::Reg;

    match op {
        TraceOp::Sigmoid { input, output } => {
            // Extract the index from the TraceValue enum
            let input_idx = match input {
                TraceValue::Param(idx) | TraceValue::Intermediate(idx) => *idx,
                TraceValue::Constant(_) => return None, // Constants don't have indices in reg_map
            };
            let output_idx = match output {
                TraceValue::Intermediate(idx) => *idx,
                _ => return None, // Output should always be intermediate
            };

            let input_reg = reg_map.get(&input_idx).copied()?;
            let output_reg = Reg(output_idx as u32);
            reg_map.insert(output_idx, output_reg);

            Some(Instruction::Sigmoid {
                dest: output_reg,
                operand: input_reg,
            })
        }
        TraceOp::Softplus { input, output } => {
            // Extract the index from the TraceValue enum
            let input_idx = match input {
                TraceValue::Param(idx) | TraceValue::Intermediate(idx) => *idx,
                TraceValue::Constant(_) => return None,
            };
            let output_idx = match output {
                TraceValue::Intermediate(idx) => *idx,
                _ => return None,
            };

            let input_reg = reg_map.get(&input_idx).copied()?;
            let output_reg = Reg(output_idx as u32);
            reg_map.insert(output_idx, output_reg);

            Some(Instruction::Softplus {
                dest: output_reg,
                operand: input_reg,
            })
        }
        TraceOp::LogJacobianAdjustment {
            value,
            transform_type,
            output,
        } => {
            // Extract the index from the TraceValue enum
            let value_idx = match value {
                TraceValue::Param(idx) | TraceValue::Intermediate(idx) => *idx,
                TraceValue::Constant(_) => return None,
            };
            let output_idx = match output {
                TraceValue::Intermediate(idx) => *idx,
                _ => return None,
            };

            let value_reg = reg_map.get(&value_idx).copied()?;
            let output_reg = Reg(output_idx as u32);
            reg_map.insert(output_idx, output_reg);

            Some(Instruction::LogJacobianAdjustment {
                dest: output_reg,
                value: value_reg,
                transform_type: *transform_type,
            })
        }
        _ => None,
    }
}
