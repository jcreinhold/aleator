//! Common subexpression elimination optimization.

use crate::autodiff::compilation::ir::{IR, Instruction, TypedReg};
use crate::autodiff::error::AutodiffError;
use fxhash::FxHashMap;

use super::OptimizationPass;

/// Common subexpression elimination pass.
///
/// This optimization identifies and eliminates duplicate computations by
/// reusing previously computed values.
#[allow(dead_code)]
pub struct CommonSubexpressionElimination {
    /// Enable aggressive CSE (may change floating point precision).
    aggressive: bool,
}

impl CommonSubexpressionElimination {
    /// Create a new CSE pass.
    pub const fn new() -> Self {
        Self { aggressive: false }
    }

    /// Create a CSE pass with aggressive optimizations.
    pub const fn aggressive() -> Self {
        Self { aggressive: true }
    }
}

impl Default for CommonSubexpressionElimination {
    fn default() -> Self {
        Self::new()
    }
}

/// A normalized representation of an instruction for CSE.
/// Uses raw register indices for comparison, but tracks type compatibility.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum NormalizedOp {
    LoadConst(u64), // Use bit representation for exact comparison
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    Neg(u32),
    Sqrt(u32),
    Log(u32),
    Exp(u32),
    // Transform operations (type-aware)
    Sigmoid(u32),
    Logit(u32),
    Softplus(u32),
    // Fused operations
    Fma(u32, u32, u32), // mul_lhs, mul_rhs, add_val
}

impl OptimizationPass for CommonSubexpressionElimination {
    fn optimize(&mut self, ir: &mut IR) -> Result<(), AutodiffError> {
        // Map from normalized operations to their result TypedReg
        let mut expr_to_reg: FxHashMap<NormalizedOp, TypedReg> = FxHashMap::default();

        // Map from old register index to new TypedReg (for substitution)
        let mut reg_map: FxHashMap<u32, TypedReg> = FxHashMap::default();

        // New instruction list
        let mut new_instructions = Vec::new();

        for inst in &ir.instructions {
            // Try to normalize and check for existing computation
            let (normalized, dest_reg) = match inst {
                Instruction::LoadConst { dest, value } => {
                    let bits = value.to_bits();
                    (Some(NormalizedOp::LoadConst(bits)), Some(*dest))
                }

                Instruction::Add { dest, lhs, rhs } => {
                    let lhs_mapped = reg_map.get(&lhs.reg()).copied().unwrap_or(*lhs);
                    let rhs_mapped = reg_map.get(&rhs.reg()).copied().unwrap_or(*rhs);

                    // Normalize: sort operands for commutative operations
                    let (lhs_reg, rhs_reg) = if lhs_mapped.reg() <= rhs_mapped.reg() {
                        (lhs_mapped.reg(), rhs_mapped.reg())
                    } else {
                        (rhs_mapped.reg(), lhs_mapped.reg())
                    };
                    (Some(NormalizedOp::Add(lhs_reg, rhs_reg)), Some(*dest))
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    let lhs_mapped = reg_map.get(&lhs.reg()).copied().unwrap_or(*lhs);
                    let rhs_mapped = reg_map.get(&rhs.reg()).copied().unwrap_or(*rhs);

                    // Normalize: sort operands for commutative operations
                    let (lhs_reg, rhs_reg) = if lhs_mapped.reg() <= rhs_mapped.reg() {
                        (lhs_mapped.reg(), rhs_mapped.reg())
                    } else {
                        (rhs_mapped.reg(), lhs_mapped.reg())
                    };
                    (Some(NormalizedOp::Mul(lhs_reg, rhs_reg)), Some(*dest))
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    let lhs_mapped = reg_map.get(&lhs.reg()).copied().unwrap_or(*lhs);
                    let rhs_mapped = reg_map.get(&rhs.reg()).copied().unwrap_or(*rhs);
                    (Some(NormalizedOp::Sub(lhs_mapped.reg(), rhs_mapped.reg())), Some(*dest))
                }

                Instruction::Div { dest, lhs, rhs } => {
                    let lhs_mapped = reg_map.get(&lhs.reg()).copied().unwrap_or(*lhs);
                    let rhs_mapped = reg_map.get(&rhs.reg()).copied().unwrap_or(*rhs);
                    (Some(NormalizedOp::Div(lhs_mapped.reg(), rhs_mapped.reg())), Some(*dest))
                }

                Instruction::Neg { dest, operand } => {
                    let operand_mapped = reg_map.get(&operand.reg()).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Neg(operand_mapped.reg())), Some(*dest))
                }

                Instruction::Sqrt { dest, operand } => {
                    let operand_mapped = reg_map.get(&operand.reg()).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Sqrt(operand_mapped.reg())), Some(*dest))
                }

                Instruction::Log { dest, operand } => {
                    let operand_mapped = reg_map.get(&operand.reg()).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Log(operand_mapped.reg())), Some(*dest))
                }

                Instruction::Exp { dest, operand } => {
                    let operand_mapped = reg_map.get(&operand.reg()).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Exp(operand_mapped.reg())), Some(*dest))
                }

                Instruction::Sigmoid { dest, operand } => {
                    let operand_mapped = reg_map.get(&operand.reg()).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Sigmoid(operand_mapped.reg())), Some(*dest))
                }

                Instruction::Logit { dest, operand } => {
                    let operand_mapped = reg_map.get(&operand.reg()).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Logit(operand_mapped.reg())), Some(*dest))
                }

                Instruction::Softplus { dest, operand } => {
                    let operand_mapped = reg_map.get(&operand.reg()).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Softplus(operand_mapped.reg())), Some(*dest))
                }

                Instruction::Fma {
                    dest,
                    mul_lhs,
                    mul_rhs,
                    add_val,
                } => {
                    let lhs_mapped = reg_map.get(&mul_lhs.reg()).copied().unwrap_or(*mul_lhs);
                    let rhs_mapped = reg_map.get(&mul_rhs.reg()).copied().unwrap_or(*mul_rhs);
                    let add_mapped = reg_map.get(&add_val.reg()).copied().unwrap_or(*add_val);
                    (
                        Some(NormalizedOp::Fma(lhs_mapped.reg(), rhs_mapped.reg(), add_mapped.reg())),
                        Some(*dest),
                    )
                }

                _ => (None, None),
            };

            // Check if we've seen this expression before
            if let (Some(norm_op), Some(dest)) = (normalized, dest_reg) {
                if let Some(&existing_reg) = expr_to_reg.get(&norm_op) {
                    // Only reuse if types are compatible
                    if Self::are_types_compatible(&dest, &existing_reg) {
                        // Reuse existing computation
                        reg_map.insert(dest.reg(), existing_reg);
                        tracing::trace!("CSE: Reusing {:?} -> {:?}", dest, existing_reg);
                        // Don't add instruction - we're reusing an existing result
                        continue;
                    }
                }
                // First time seeing this expression
                expr_to_reg.insert(norm_op, dest);
            }

            // Add the instruction (with substituted registers)
            let new_inst = Self::substitute_registers(inst, &reg_map);
            new_instructions.push(new_inst);
        }

        tracing::debug!(
            "CSE: Eliminated {} instructions",
            ir.instructions.len().saturating_sub(new_instructions.len())
        );

        ir.instructions = new_instructions;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "Common Subexpression Elimination"
    }
}

impl CommonSubexpressionElimination {
    /// Check if two `TypedReg` variants are compatible for CSE.
    ///
    /// Rules:
    /// - Intermediate values can be reused by any type
    /// - Unconstrained can reuse from unconstrained with same `param_idx`
    /// - Constrained can reuse from constrained with same transform
    fn are_types_compatible(dest: &TypedReg, existing: &TypedReg) -> bool {
        match (dest, existing) {
            // Intermediate results can always be reused
            (_, TypedReg::Intermediate { .. }) | (TypedReg::Intermediate { .. }, _) => true,

            // Unconstrained must match param_idx
            (TypedReg::Unconstrained { param_idx: p1, .. }, TypedReg::Unconstrained { param_idx: p2, .. }) => p1 == p2,

            // Constrained must match transform
            (
                TypedReg::Constrained {
                    transform_id: t1,
                    param_idx: p1,
                    ..
                },
                TypedReg::Constrained {
                    transform_id: t2,
                    param_idx: p2,
                    ..
                },
            ) => t1 == t2 && p1 == p2,

            // Different types are incompatible
            _ => false,
        }
    }

    /// Map a `TypedReg` using the CSE register map.
    fn map_typed_reg(typed_reg: &TypedReg, reg_map: &FxHashMap<u32, TypedReg>) -> TypedReg {
        // Try to map this register if it's been substituted
        reg_map.get(&typed_reg.reg()).copied().unwrap_or(*typed_reg)
    }

    /// Substitute registers in an instruction according to the mapping.
    fn substitute_registers(inst: &Instruction, reg_map: &FxHashMap<u32, TypedReg>) -> Instruction {
        match inst {
            Instruction::LoadParam { dest, param_idx } => Instruction::LoadParam {
                dest: *dest,
                param_idx: *param_idx,
            },

            Instruction::LoadConst { dest, value } => Instruction::LoadConst {
                dest: *dest,
                value: *value,
            },

            Instruction::Add { dest, lhs, rhs } => Instruction::Add {
                dest: *dest,
                lhs: Self::map_typed_reg(lhs, reg_map),
                rhs: Self::map_typed_reg(rhs, reg_map),
            },

            Instruction::Sub { dest, lhs, rhs } => Instruction::Sub {
                dest: *dest,
                lhs: Self::map_typed_reg(lhs, reg_map),
                rhs: Self::map_typed_reg(rhs, reg_map),
            },

            Instruction::Mul { dest, lhs, rhs } => Instruction::Mul {
                dest: *dest,
                lhs: Self::map_typed_reg(lhs, reg_map),
                rhs: Self::map_typed_reg(rhs, reg_map),
            },

            Instruction::Div { dest, lhs, rhs } => Instruction::Div {
                dest: *dest,
                lhs: Self::map_typed_reg(lhs, reg_map),
                rhs: Self::map_typed_reg(rhs, reg_map),
            },

            Instruction::Neg { dest, operand } => Instruction::Neg {
                dest: *dest,
                operand: Self::map_typed_reg(operand, reg_map),
            },

            Instruction::Sqrt { dest, operand } => Instruction::Sqrt {
                dest: *dest,
                operand: Self::map_typed_reg(operand, reg_map),
            },

            Instruction::Log { dest, operand } => Instruction::Log {
                dest: *dest,
                operand: Self::map_typed_reg(operand, reg_map),
            },

            Instruction::Exp { dest, operand } => Instruction::Exp {
                dest: *dest,
                operand: Self::map_typed_reg(operand, reg_map),
            },

            Instruction::Sigmoid { dest, operand } => Instruction::Sigmoid {
                dest: *dest,
                operand: Self::map_typed_reg(operand, reg_map),
            },

            Instruction::Logit { dest, operand } => Instruction::Logit {
                dest: *dest,
                operand: Self::map_typed_reg(operand, reg_map),
            },

            Instruction::Softplus { dest, operand } => Instruction::Softplus {
                dest: *dest,
                operand: Self::map_typed_reg(operand, reg_map),
            },

            Instruction::Fma {
                dest,
                mul_lhs,
                mul_rhs,
                add_val,
            } => Instruction::Fma {
                dest: *dest,
                mul_lhs: Self::map_typed_reg(mul_lhs, reg_map),
                mul_rhs: Self::map_typed_reg(mul_rhs, reg_map),
                add_val: Self::map_typed_reg(add_val, reg_map),
            },

            Instruction::LogSumExp { dest, operands } => Instruction::LogSumExp {
                dest: *dest,
                operands: operands.iter().map(|reg| Self::map_typed_reg(reg, reg_map)).collect(),
            },

            Instruction::LogJacobianAdjustment {
                dest,
                value,
                transform_type,
            } => Instruction::LogJacobianAdjustment {
                dest: *dest,
                value: Self::map_typed_reg(value, reg_map),
                transform_type: *transform_type,
            },

            // Distribution instructions - map all TypedReg parameters
            Instruction::NormalLogPdf { dest, x, mu, sigma } => Instruction::NormalLogPdf {
                dest: *dest,
                x: Self::map_typed_reg(x, reg_map),
                mu: Self::map_typed_reg(mu, reg_map),
                sigma: Self::map_typed_reg(sigma, reg_map),
            },

            Instruction::GammaLogPdf { dest, x, alpha, beta } => Instruction::GammaLogPdf {
                dest: *dest,
                x: Self::map_typed_reg(x, reg_map),
                alpha: Self::map_typed_reg(alpha, reg_map),
                beta: Self::map_typed_reg(beta, reg_map),
            },

            Instruction::BetaLogPdf { dest, x, alpha, beta } => Instruction::BetaLogPdf {
                dest: *dest,
                x: Self::map_typed_reg(x, reg_map),
                alpha: Self::map_typed_reg(alpha, reg_map),
                beta: Self::map_typed_reg(beta, reg_map),
            },

            Instruction::UniformLogPdf { dest, x, min, max } => Instruction::UniformLogPdf {
                dest: *dest,
                x: Self::map_typed_reg(x, reg_map),
                min: Self::map_typed_reg(min, reg_map),
                max: Self::map_typed_reg(max, reg_map),
            },

            Instruction::BernoulliLogProb { dest, x, p } => Instruction::BernoulliLogProb {
                dest: *dest,
                x: Self::map_typed_reg(x, reg_map),
                p: Self::map_typed_reg(p, reg_map),
            },

            // Gradient and memory instructions
            Instruction::AccumulateGradient { param_idx, gradient } => Instruction::AccumulateGradient {
                param_idx: *param_idx,
                gradient: Self::map_typed_reg(gradient, reg_map),
            },

            Instruction::Store { dest_ptr, value } => Instruction::Store {
                dest_ptr: Self::map_typed_reg(dest_ptr, reg_map),
                value: Self::map_typed_reg(value, reg_map),
            },

            Instruction::Load { dest, src_ptr } => Instruction::Load {
                dest: *dest,
                src_ptr: Self::map_typed_reg(src_ptr, reg_map),
            },

            // Sufficient statistics instructions
            Instruction::NormalSufficientStats {
                dest,
                sum,
                sum_sq,
                count,
                mu,
                sigma,
            } => Instruction::NormalSufficientStats {
                dest: *dest,
                sum: *sum,
                sum_sq: *sum_sq,
                count: *count,
                mu: Self::map_typed_reg(mu, reg_map),
                sigma: Self::map_typed_reg(sigma, reg_map),
            },

            Instruction::BernoulliSufficientStats {
                dest,
                successes,
                count,
                p,
            } => Instruction::BernoulliSufficientStats {
                dest: *dest,
                successes: *successes,
                count: *count,
                p: Self::map_typed_reg(p, reg_map),
            },

            Instruction::GammaSufficientStats {
                dest,
                sum,
                sum_log,
                count,
                alpha,
                beta,
            } => Instruction::GammaSufficientStats {
                dest: *dest,
                sum: *sum,
                sum_log: *sum_log,
                count: *count,
                alpha: Self::map_typed_reg(alpha, reg_map),
                beta: Self::map_typed_reg(beta, reg_map),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use crate::autodiff::compilation::ir::TransformId;
    use crate::autodiff::memory::pool::MemoryRequirements;

    use super::*;

    #[test]
    fn test_cse_duplicate_constants() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 0 },
                    value: 3.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 1 },
                    value: 3.0,
                },
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 2 },
                    lhs: TypedReg::Intermediate { reg: 0 },
                    rhs: TypedReg::Intermediate { reg: 1 },
                },
            ],
            num_params: 0,
            num_registers: 3,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut cse = CommonSubexpressionElimination::new();
        cse.optimize(&mut ir).unwrap();

        // Should eliminate the duplicate constant load
        assert_eq!(ir.instructions.len(), 2);
    }

    #[test]
    fn test_cse_commutative_operations() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 0 },
                    value: 1.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 1 },
                    value: 2.0,
                },
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 2 },
                    lhs: TypedReg::Intermediate { reg: 0 },
                    rhs: TypedReg::Intermediate { reg: 1 },
                },
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 3 },
                    lhs: TypedReg::Intermediate { reg: 1 },
                    rhs: TypedReg::Intermediate { reg: 0 },
                }, // Same as above (commutative)
            ],
            num_params: 0,
            num_registers: 4,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut cse = CommonSubexpressionElimination::new();
        cse.optimize(&mut ir).unwrap();

        // Should eliminate the duplicate addition
        assert_eq!(ir.instructions.len(), 3);
    }

    #[test]
    fn test_cse_type_aware() {
        // Test that CSE respects TypedReg variants
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadParam {
                    dest: TypedReg::Unconstrained {
                        reg: 0,
                        param_idx: Some(0),
                    },
                    param_idx: 0,
                },
                Instruction::Exp {
                    dest: TypedReg::Constrained {
                        reg: 1,
                        source: 0,
                        transform_id: TransformId::Exp,
                        param_idx: Some(0),
                    },
                    operand: TypedReg::Unconstrained {
                        reg: 0,
                        param_idx: Some(0),
                    },
                },
                // Same operation but different type context
                Instruction::Exp {
                    dest: TypedReg::Intermediate { reg: 2 },
                    operand: TypedReg::Unconstrained {
                        reg: 0,
                        param_idx: Some(0),
                    },
                },
            ],
            num_params: 1,
            num_registers: 3,
            gradient_regs: vec![TypedReg::Unconstrained {
                reg: 0,
                param_idx: Some(0),
            }],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut cse = CommonSubexpressionElimination::new();
        cse.optimize(&mut ir).unwrap();

        // Should eliminate one Exp since they compute the same value
        assert_eq!(ir.instructions.len(), 2);
    }

    #[test]
    fn test_cse_preserve_transforms() {
        // Test that CSE preserves transform metadata
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadParam {
                    dest: TypedReg::Unconstrained {
                        reg: 0,
                        param_idx: Some(0),
                    },
                    param_idx: 0,
                },
                Instruction::Sigmoid {
                    dest: TypedReg::Constrained {
                        reg: 1,
                        source: 0,
                        transform_id: TransformId::Sigmoid,
                        param_idx: Some(0),
                    },
                    operand: TypedReg::Unconstrained {
                        reg: 0,
                        param_idx: Some(0),
                    },
                },
                // Same sigmoid operation
                Instruction::Sigmoid {
                    dest: TypedReg::Constrained {
                        reg: 2,
                        source: 0,
                        transform_id: TransformId::Sigmoid,
                        param_idx: Some(0),
                    },
                    operand: TypedReg::Unconstrained {
                        reg: 0,
                        param_idx: Some(0),
                    },
                },
            ],
            num_params: 1,
            num_registers: 3,
            gradient_regs: vec![TypedReg::Unconstrained {
                reg: 0,
                param_idx: Some(0),
            }],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut cse = CommonSubexpressionElimination::new();
        cse.optimize(&mut ir).unwrap();

        // Should eliminate duplicate sigmoid
        assert_eq!(ir.instructions.len(), 2);
    }
}
