//! Common subexpression elimination optimization.

use fxhash::FxHashMap;

use crate::autodiff::invisible::error::AutodiffError;
use crate::autodiff::invisible::ir::{IR, Instruction, Reg};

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
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum NormalizedOp {
    LoadConst(u64), // Use bit representation for exact comparison
    Add(Reg, Reg),
    Sub(Reg, Reg),
    Mul(Reg, Reg),
    Div(Reg, Reg),
    Neg(Reg),
    Sqrt(Reg),
    Log(Reg),
    Exp(Reg),
}

impl OptimizationPass for CommonSubexpressionElimination {
    fn optimize(&mut self, ir: &mut IR) -> Result<(), AutodiffError> {
        // Map from normalized operations to their result registers
        let mut expr_to_reg: FxHashMap<NormalizedOp, Reg> = FxHashMap::default();

        // Map from old register to new register (for substitution)
        let mut reg_map: FxHashMap<Reg, Reg> = FxHashMap::default();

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
                    let lhs = reg_map.get(lhs).copied().unwrap_or(*lhs);
                    let rhs = reg_map.get(rhs).copied().unwrap_or(*rhs);

                    // Normalize: sort operands for commutative operations
                    let (lhs, rhs) = if lhs.0 <= rhs.0 { (lhs, rhs) } else { (rhs, lhs) };
                    (Some(NormalizedOp::Add(lhs, rhs)), Some(*dest))
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    let lhs = reg_map.get(lhs).copied().unwrap_or(*lhs);
                    let rhs = reg_map.get(rhs).copied().unwrap_or(*rhs);

                    // Normalize: sort operands for commutative operations
                    let (lhs, rhs) = if lhs.0 <= rhs.0 { (lhs, rhs) } else { (rhs, lhs) };
                    (Some(NormalizedOp::Mul(lhs, rhs)), Some(*dest))
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    let lhs = reg_map.get(lhs).copied().unwrap_or(*lhs);
                    let rhs = reg_map.get(rhs).copied().unwrap_or(*rhs);
                    (Some(NormalizedOp::Sub(lhs, rhs)), Some(*dest))
                }

                Instruction::Div { dest, lhs, rhs } => {
                    let lhs = reg_map.get(lhs).copied().unwrap_or(*lhs);
                    let rhs = reg_map.get(rhs).copied().unwrap_or(*rhs);
                    (Some(NormalizedOp::Div(lhs, rhs)), Some(*dest))
                }

                Instruction::Neg { dest, operand } => {
                    let operand = reg_map.get(operand).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Neg(operand)), Some(*dest))
                }

                Instruction::Sqrt { dest, operand } => {
                    let operand = reg_map.get(operand).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Sqrt(operand)), Some(*dest))
                }

                Instruction::Log { dest, operand } => {
                    let operand = reg_map.get(operand).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Log(operand)), Some(*dest))
                }

                Instruction::Exp { dest, operand } => {
                    let operand = reg_map.get(operand).copied().unwrap_or(*operand);
                    (Some(NormalizedOp::Exp(operand)), Some(*dest))
                }

                _ => (None, None),
            };

            // Check if we've seen this expression before
            if let (Some(norm_op), Some(dest)) = (normalized, dest_reg) {
                if let Some(&existing_reg) = expr_to_reg.get(&norm_op) {
                    // Reuse existing computation
                    reg_map.insert(dest, existing_reg);
                    tracing::trace!("CSE: Reusing {:?} -> {:?}", dest, existing_reg);
                    // Don't add instruction - we're reusing an existing result
                    continue;
                }
                // First time seeing this expression
                expr_to_reg.insert(norm_op, dest);
            }

            // Add the instruction (with substituted registers)
            let new_inst = substitute_registers(inst, &reg_map);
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

/// Substitute registers in an instruction according to the mapping.
fn substitute_registers(inst: &Instruction, reg_map: &FxHashMap<Reg, Reg>) -> Instruction {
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
            lhs: reg_map.get(lhs).copied().unwrap_or(*lhs),
            rhs: reg_map.get(rhs).copied().unwrap_or(*rhs),
        },

        Instruction::Sub { dest, lhs, rhs } => Instruction::Sub {
            dest: *dest,
            lhs: reg_map.get(lhs).copied().unwrap_or(*lhs),
            rhs: reg_map.get(rhs).copied().unwrap_or(*rhs),
        },

        Instruction::Mul { dest, lhs, rhs } => Instruction::Mul {
            dest: *dest,
            lhs: reg_map.get(lhs).copied().unwrap_or(*lhs),
            rhs: reg_map.get(rhs).copied().unwrap_or(*rhs),
        },

        Instruction::Div { dest, lhs, rhs } => Instruction::Div {
            dest: *dest,
            lhs: reg_map.get(lhs).copied().unwrap_or(*lhs),
            rhs: reg_map.get(rhs).copied().unwrap_or(*rhs),
        },

        Instruction::Neg { dest, operand } => Instruction::Neg {
            dest: *dest,
            operand: reg_map.get(operand).copied().unwrap_or(*operand),
        },

        Instruction::Sqrt { dest, operand } => Instruction::Sqrt {
            dest: *dest,
            operand: reg_map.get(operand).copied().unwrap_or(*operand),
        },

        Instruction::Log { dest, operand } => Instruction::Log {
            dest: *dest,
            operand: reg_map.get(operand).copied().unwrap_or(*operand),
        },

        Instruction::Exp { dest, operand } => Instruction::Exp {
            dest: *dest,
            operand: reg_map.get(operand).copied().unwrap_or(*operand),
        },

        Instruction::NormalLogPdf { dest, x, mu, sigma } => Instruction::NormalLogPdf {
            dest: *dest,
            x: reg_map.get(x).copied().unwrap_or(*x),
            mu: reg_map.get(mu).copied().unwrap_or(*mu),
            sigma: reg_map.get(sigma).copied().unwrap_or(*sigma),
        },

        Instruction::GammaLogPdf { dest, x, alpha, beta } => Instruction::GammaLogPdf {
            dest: *dest,
            x: reg_map.get(x).copied().unwrap_or(*x),
            alpha: reg_map.get(alpha).copied().unwrap_or(*alpha),
            beta: reg_map.get(beta).copied().unwrap_or(*beta),
        },

        Instruction::BetaLogPdf { dest, x, alpha, beta } => Instruction::BetaLogPdf {
            dest: *dest,
            x: reg_map.get(x).copied().unwrap_or(*x),
            alpha: reg_map.get(alpha).copied().unwrap_or(*alpha),
            beta: reg_map.get(beta).copied().unwrap_or(*beta),
        },

        Instruction::UniformLogPdf { dest, x, min, max } => Instruction::UniformLogPdf {
            dest: *dest,
            x: reg_map.get(x).copied().unwrap_or(*x),
            min: reg_map.get(min).copied().unwrap_or(*min),
            max: reg_map.get(max).copied().unwrap_or(*max),
        },

        Instruction::BernoulliLogProb { dest, x, p } => Instruction::BernoulliLogProb {
            dest: *dest,
            x: reg_map.get(x).copied().unwrap_or(*x),
            p: reg_map.get(p).copied().unwrap_or(*p),
        },

        Instruction::AccumulateGradient { param_idx, gradient } => Instruction::AccumulateGradient {
            param_idx: *param_idx,
            gradient: reg_map.get(gradient).copied().unwrap_or(*gradient),
        },

        Instruction::Store { dest_ptr, value } => Instruction::Store {
            dest_ptr: reg_map.get(dest_ptr).copied().unwrap_or(*dest_ptr),
            value: reg_map.get(value).copied().unwrap_or(*value),
        },

        Instruction::Load { dest, src_ptr } => Instruction::Load {
            dest: *dest,
            src_ptr: reg_map.get(src_ptr).copied().unwrap_or(*src_ptr),
        },

        Instruction::Fma {
            dest,
            mul_lhs,
            mul_rhs,
            add_val,
        } => Instruction::Fma {
            dest: *dest,
            mul_lhs: reg_map.get(mul_lhs).copied().unwrap_or(*mul_lhs),
            mul_rhs: reg_map.get(mul_rhs).copied().unwrap_or(*mul_rhs),
            add_val: reg_map.get(add_val).copied().unwrap_or(*add_val),
        },

        Instruction::LogSumExp { dest, operands } => Instruction::LogSumExp {
            dest: *dest,
            operands: operands
                .iter()
                .map(|reg| reg_map.get(reg).copied().unwrap_or(*reg))
                .collect(),
        },

        // Transform instructions
        Instruction::Logit { dest, operand } => Instruction::Logit {
            dest: *dest,
            operand: reg_map.get(operand).copied().unwrap_or(*operand),
        },

        Instruction::Sigmoid { dest, operand } => Instruction::Sigmoid {
            dest: *dest,
            operand: reg_map.get(operand).copied().unwrap_or(*operand),
        },

        Instruction::Softplus { dest, operand } => Instruction::Softplus {
            dest: *dest,
            operand: reg_map.get(operand).copied().unwrap_or(*operand),
        },

        Instruction::LogJacobianAdjustment {
            dest,
            value,
            transform_type,
        } => Instruction::LogJacobianAdjustment {
            dest: *dest,
            value: reg_map.get(value).copied().unwrap_or(*value),
            transform_type: *transform_type,
        },
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use crate::autodiff::invisible::memory::MemoryRequirements;

    use super::*;

    #[test]
    fn test_cse_duplicate_constants() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: Reg(0),
                    value: 3.0,
                },
                Instruction::LoadConst {
                    dest: Reg(1),
                    value: 3.0,
                },
                Instruction::Add {
                    dest: Reg(2),
                    lhs: Reg(0),
                    rhs: Reg(1),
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
                    dest: Reg(0),
                    value: 1.0,
                },
                Instruction::LoadConst {
                    dest: Reg(1),
                    value: 2.0,
                },
                Instruction::Add {
                    dest: Reg(2),
                    lhs: Reg(0),
                    rhs: Reg(1),
                },
                Instruction::Add {
                    dest: Reg(3),
                    lhs: Reg(1),
                    rhs: Reg(0),
                }, // Same as above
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
}
