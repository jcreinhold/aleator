//! Operation fusion optimization pass.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use crate::autodiff::compilation::ir::{IR, Instruction};
use crate::autodiff::error::AutodiffError;

use super::OptimizationPass;

/// Fuses multiple operations into more efficient combined operations.
pub struct OperationFusion {
    /// Enable FMA (fused multiply-add) instructions.
    enable_fma: bool,

    /// Enable log-sum-exp fusion.
    enable_logsumexp: bool,
}

impl OperationFusion {
    /// Create a new operation fusion pass.
    pub const fn new() -> Self {
        Self {
            enable_fma: true,
            enable_logsumexp: true,
        }
    }
}

impl Default for OperationFusion {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizationPass for OperationFusion {
    fn optimize(&mut self, ir: &mut IR) -> Result<(), AutodiffError> {
        if self.enable_fma {
            self.fuse_multiply_add(ir)?;
        }

        if self.enable_logsumexp {
            self.fuse_log_sum_exp(ir)?;
        }

        Ok(())
    }

    fn name(&self) -> &'static str {
        "Operation Fusion"
    }
}

impl OperationFusion {
    /// Fuse multiply-add sequences into FMA instructions.
    #[allow(clippy::unused_self)] // Future extension point for stateful fusion
    fn fuse_multiply_add(&self, ir: &mut IR) -> Result<(), AutodiffError> {
        let mut new_instructions = Vec::new();
        let mut i = 0;

        while i < ir.instructions.len() {
            if i + 1 < ir.instructions.len() {
                // Look for multiply followed by add pattern
                match (&ir.instructions[i], &ir.instructions[i + 1]) {
                    (
                        Instruction::Mul {
                            dest: mul_dest,
                            lhs: mul_lhs,
                            rhs: mul_rhs,
                        },
                        Instruction::Add {
                            dest: add_dest,
                            lhs: add_lhs,
                            rhs: add_rhs,
                        },
                    ) => {
                        // Check if the multiply result is used in the add
                        if mul_dest == add_lhs {
                            // Pattern: (a * b) + c
                            new_instructions.push(Instruction::Fma {
                                dest: *add_dest,
                                mul_lhs: *mul_lhs,
                                mul_rhs: *mul_rhs,
                                add_val: *add_rhs,
                            });
                            i += 2; // Skip both instructions
                            continue;
                        } else if mul_dest == add_rhs {
                            // Pattern: c + (a * b)
                            new_instructions.push(Instruction::Fma {
                                dest: *add_dest,
                                mul_lhs: *mul_lhs,
                                mul_rhs: *mul_rhs,
                                add_val: *add_lhs,
                            });
                            i += 2; // Skip both instructions
                            continue;
                        }
                    }

                    (
                        Instruction::Mul {
                            dest: mul_dest,
                            lhs: _mul_lhs,
                            rhs: _mul_rhs,
                        },
                        Instruction::Sub {
                            dest: _sub_dest,
                            lhs: _sub_lhs,
                            rhs: sub_rhs,
                        },
                    ) => {
                        // Check for multiply followed by subtract: a - (b * c)
                        if mul_dest == sub_rhs {
                            // Create negative FMA: a + (-b * c)
                            // This would need a negated multiply or separate negation
                            // For now, keep as separate instructions
                        }
                    }

                    _ => {}
                }
            }

            // No fusion possible, keep the instruction
            new_instructions.push(ir.instructions[i].clone());
            i += 1;
        }

        let fused_count = (ir.instructions.len() - new_instructions.len()) / 2;
        if fused_count > 0 {
            tracing::debug!("Fused {} multiply-add operations", fused_count);
        }

        ir.instructions = new_instructions;
        Ok(())
    }

    /// Fuse log-sum-exp patterns for numerical stability.
    #[allow(clippy::unused_self)] // Future extension point for stateful fusion
    fn fuse_log_sum_exp(&self, ir: &mut IR) -> Result<(), AutodiffError> {
        // Look for patterns like:
        // exp(a), exp(b), ..., add all, log(sum)
        // Can be replaced with numerically stable log-sum-exp

        // This is a complex optimization that would require:
        // 1. Tracking exp() operations and their results
        // 2. Finding sequences of adds that sum exp results
        // 3. Detecting log() of the sum
        // 4. Replacing with a stable log-sum-exp implementation

        // For now, we implement a simple version that detects:
        // exp(a) -> r1, exp(b) -> r2, add(r1, r2) -> r3, log(r3) -> result

        let mut new_instructions = Vec::new();
        let mut i = 0;

        while i < ir.instructions.len() {
            // Look for exp-exp-add-log pattern (simplest case with 2 values)
            if i + 3 < ir.instructions.len() {
                if let (
                    Instruction::Exp {
                        dest: exp1_dest,
                        operand: exp1_op,
                    },
                    Instruction::Exp {
                        dest: exp2_dest,
                        operand: exp2_op,
                    },
                    Instruction::Add {
                        dest: add_dest,
                        lhs: add_lhs,
                        rhs: add_rhs,
                    },
                    Instruction::Log {
                        dest: log_dest,
                        operand: log_op,
                    },
                ) = (
                    &ir.instructions[i],
                    &ir.instructions[i + 1],
                    &ir.instructions[i + 2],
                    &ir.instructions[i + 3],
                ) {
                    // Check if this forms a log-sum-exp pattern
                    if (*add_lhs == *exp1_dest && *add_rhs == *exp2_dest
                        || *add_lhs == *exp2_dest && *add_rhs == *exp1_dest)
                        && *log_op == *add_dest
                    {
                        // Found log(exp(a) + exp(b)) pattern - replace with LogSumExp
                        tracing::debug!(
                            "Fusing log-sum-exp pattern with operands {:?} and {:?}",
                            exp1_op,
                            exp2_op
                        );

                        new_instructions.push(Instruction::LogSumExp {
                            dest: *log_dest,
                            operands: vec![*exp1_op, *exp2_op],
                        });
                        i += 4; // Skip all 4 instructions (exp, exp, add, log)
                        continue;
                    }
                }
            }

            // No fusion possible, keep the instruction
            new_instructions.push(ir.instructions[i].clone());
            i += 1;
        }

        ir.instructions = new_instructions;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use crate::autodiff::compilation::ir::Reg;
    use crate::autodiff::memory::pool::MemoryRequirements;

    #[test]
    fn test_fma_fusion() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: Reg(0),
                    value: 2.0,
                },
                Instruction::LoadConst {
                    dest: Reg(1),
                    value: 3.0,
                },
                Instruction::LoadConst {
                    dest: Reg(2),
                    value: 4.0,
                },
                Instruction::Mul {
                    dest: Reg(3),
                    lhs: Reg(0),
                    rhs: Reg(1),
                }, // 2 * 3
                Instruction::Add {
                    dest: Reg(4),
                    lhs: Reg(3),
                    rhs: Reg(2),
                }, // (2 * 3) + 4
            ],
            num_params: 0,
            num_registers: 5,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut fusion = OperationFusion::new();
        fusion.optimize(&mut ir).unwrap();

        // Should fuse the multiply-add into FMA
        assert_eq!(ir.instructions.len(), 4); // 3 loads + 1 FMA

        // Check that the last instruction is FMA
        match &ir.instructions[3] {
            Instruction::Fma {
                dest,
                mul_lhs,
                mul_rhs,
                add_val,
            } => {
                assert_eq!(*dest, Reg(4));
                assert_eq!(*mul_lhs, Reg(0));
                assert_eq!(*mul_rhs, Reg(1));
                assert_eq!(*add_val, Reg(2));
            }
            _ => panic!("Expected FMA instruction"),
        }
    }

    #[test]
    fn test_fma_fusion_commutative() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: Reg(0),
                    value: 2.0,
                },
                Instruction::LoadConst {
                    dest: Reg(1),
                    value: 3.0,
                },
                Instruction::LoadConst {
                    dest: Reg(2),
                    value: 4.0,
                },
                Instruction::Mul {
                    dest: Reg(3),
                    lhs: Reg(0),
                    rhs: Reg(1),
                }, // 2 * 3
                Instruction::Add {
                    dest: Reg(4),
                    lhs: Reg(2),
                    rhs: Reg(3),
                }, // 4 + (2 * 3)
            ],
            num_params: 0,
            num_registers: 5,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut fusion = OperationFusion::new();
        fusion.optimize(&mut ir).unwrap();

        // Should fuse the multiply-add into FMA
        assert_eq!(ir.instructions.len(), 4); // 3 loads + 1 FMA
    }

    #[test]
    fn test_log_sum_exp_fusion() {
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
                Instruction::Exp {
                    dest: Reg(2),
                    operand: Reg(0),
                }, // exp(1.0)
                Instruction::Exp {
                    dest: Reg(3),
                    operand: Reg(1),
                }, // exp(2.0)
                Instruction::Add {
                    dest: Reg(4),
                    lhs: Reg(2),
                    rhs: Reg(3),
                }, // exp(1.0) + exp(2.0)
                Instruction::Log {
                    dest: Reg(5),
                    operand: Reg(4),
                }, // log(exp(1.0) + exp(2.0))
            ],
            num_params: 0,
            num_registers: 6,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut fusion = OperationFusion::new();
        fusion.optimize(&mut ir).unwrap();

        // Should fuse exp-exp-add-log into LogSumExp
        assert_eq!(ir.instructions.len(), 3); // 2 loads + 1 LogSumExp

        // Check that the last instruction is LogSumExp
        match &ir.instructions[2] {
            Instruction::LogSumExp { dest, operands } => {
                assert_eq!(*dest, Reg(5));
                assert_eq!(operands.len(), 2);
                assert!(operands.contains(&Reg(0)));
                assert!(operands.contains(&Reg(1)));
            }
            _ => panic!("Expected LogSumExp instruction"),
        }
    }
}
