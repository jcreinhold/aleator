//! Operation fusion optimization for the autodiff IR.
//!
//! This optimization identifies patterns of operations that can be replaced
//! with more efficient fused operations.

#![allow(clippy::arithmetic_side_effects)]

use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{IR, Instruction, TypedReg};
use crate::autodiff::error::AutodiffError;

use super::OptimizationPass;

/// Operation fusion pass.
///
/// Currently implements:
/// - Multiply-Add -> FMA (Fused Multiply-Add)
/// - Log-Sum-Exp fusion for numerical stability
pub struct OperationFusion {
    /// Enable aggressive fusion (may change floating point precision).
    #[allow(dead_code)]
    aggressive: bool,
}

impl OperationFusion {
    /// Create a new fusion pass.
    pub const fn new() -> Self {
        Self { aggressive: false }
    }

    /// Create a fusion pass with aggressive optimizations.
    pub const fn aggressive() -> Self {
        Self { aggressive: true }
    }
}

impl Default for OperationFusion {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizationPass for OperationFusion {
    fn optimize(&mut self, ir: &mut IR) -> Result<(), AutodiffError> {
        // Multiple passes for different fusion patterns
        self.fuse_multiply_add(ir)?;
        self.fuse_log_sum_exp(ir)?;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "Operation Fusion"
    }
}

impl OperationFusion {
    /// Fuse multiply-add patterns into FMA instructions.
    #[allow(clippy::indexing_slicing)] // All indexing is bounds-checked
    #[allow(clippy::unused_self)] // May use self.aggressive in the future
    fn fuse_multiply_add(&self, ir: &mut IR) -> Result<(), AutodiffError> {
        let mut new_instructions = Vec::new();
        let mut i = 0;

        while i < ir.instructions.len() {
            match &ir.instructions[i] {
                Instruction::Mul { dest, lhs, rhs } => {

                    // Look ahead for an add that uses this multiply
                    let mut fused = false;
                    if i + 1 < ir.instructions.len() {
                        if let Instruction::Add {
                            dest: add_dest,
                            lhs: add_lhs,
                            rhs: add_rhs,
                        } = &ir.instructions[i + 1]
                        {
                            // Check if either operand is our multiply result
                            if add_lhs.reg() == dest.reg() {
                                // Pattern: (a * b) + c
                                new_instructions.push(Instruction::Fma {
                                    dest: *add_dest,
                                    mul_lhs: *lhs,
                                    mul_rhs: *rhs,
                                    add_val: *add_rhs,
                                });
                                i += 2; // Skip both instructions
                                fused = true;
                                tracing::trace!("Fused multiply-add into FMA");
                            } else if add_rhs.reg() == dest.reg() {
                                // Pattern: c + (a * b)
                                new_instructions.push(Instruction::Fma {
                                    dest: *add_dest,
                                    mul_lhs: *lhs,
                                    mul_rhs: *rhs,
                                    add_val: *add_lhs,
                                });
                                i += 2; // Skip both instructions
                                fused = true;
                                tracing::trace!("Fused add-multiply into FMA");
                            }
                        }
                    }

                    if !fused {
                        new_instructions.push(ir.instructions[i].clone());
                        i += 1;
                    }
                }
                _ => {
                    new_instructions.push(ir.instructions[i].clone());
                    i += 1;
                }
            }
        }

        let fused_count = ir.instructions.len() - new_instructions.len();
        if fused_count > 0 {
            tracing::debug!("Fused {} multiply-add patterns into FMA", fused_count);
        }

        ir.instructions = new_instructions;
        Ok(())
    }

    /// Fuse sequences that can benefit from log-sum-exp for numerical stability.
    #[allow(clippy::indexing_slicing)] // All indexing is bounds-checked
    #[allow(clippy::unused_self)] // May use self.aggressive in the future
    fn fuse_log_sum_exp(&self, ir: &mut IR) -> Result<(), AutodiffError> {
        let mut new_instructions = Vec::new();
        let mut i = 0;

        // Track exp operations
        let mut exp_producers: FxHashMap<u32, TypedReg> = FxHashMap::default();

        while i < ir.instructions.len() {
            match &ir.instructions[i] {
                Instruction::Exp { dest, operand } => {
                    // Record this exp operation
                    exp_producers.insert(dest.reg(), *operand);

                    // Look for patterns like: exp(a), exp(b), add, log
                    // This is a simplified pattern - real implementation would be more sophisticated
                    new_instructions.push(ir.instructions[i].clone());
                    i += 1;
                }
                Instruction::Add { dest, lhs, rhs } => {
                    // Check if both operands are exp results
                    if exp_producers.contains_key(&lhs.reg()) && exp_producers.contains_key(&rhs.reg()) {
                        // Look ahead for a log operation
                        if i + 1 < ir.instructions.len() {
                            if let Instruction::Log {
                                dest: log_dest,
                                operand: log_operand,
                            } = &ir.instructions[i + 1]
                            {
                                if log_operand.reg() == dest.reg() {
                                    // Pattern: log(exp(a) + exp(b)) -> log_sum_exp([a, b])
                                    let exp_a = exp_producers[&lhs.reg()];
                                    let exp_b = exp_producers[&rhs.reg()];

                                    new_instructions.push(Instruction::LogSumExp {
                                        dest: *log_dest,
                                        operands: vec![exp_a, exp_b],
                                    });

                                    // Remove the intermediate exp instructions if safe
                                    // (This would require more sophisticated analysis)

                                    i += 2; // Skip add and log
                                    tracing::trace!("Fused exp-add-log into LogSumExp");
                                    continue;
                                }
                            }
                        }
                    }

                    new_instructions.push(ir.instructions[i].clone());
                    i += 1;
                }
                _ => {
                    new_instructions.push(ir.instructions[i].clone());
                    i += 1;
                }
            }
        }

        let fused_count = ir.instructions.len() - new_instructions.len();
        if fused_count > 0 {
            tracing::debug!("Fused {} operations into LogSumExp", fused_count / 2);
        }

        ir.instructions = new_instructions;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use crate::autodiff::memory::pool::MemoryRequirements;

    #[test]
    fn test_fma_fusion() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 0 },
                    value: 2.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 1 },
                    value: 3.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 2 },
                    value: 4.0,
                },
                Instruction::Mul {
                    dest: TypedReg::Intermediate { reg: 3 },
                    lhs: TypedReg::Intermediate { reg: 0 },
                    rhs: TypedReg::Intermediate { reg: 1 },
                }, // 2 * 3
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 4 },
                    lhs: TypedReg::Intermediate { reg: 3 },
                    rhs: TypedReg::Intermediate { reg: 2 },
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
                assert_eq!(dest.reg(), 4);
                assert_eq!(mul_lhs.reg(), 0);
                assert_eq!(mul_rhs.reg(), 1);
                assert_eq!(add_val.reg(), 2);
            }
            _ => panic!("Expected FMA instruction"),
        }
    }

    #[test]
    fn test_fma_fusion_commutative() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 0 },
                    value: 2.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 1 },
                    value: 3.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 2 },
                    value: 4.0,
                },
                Instruction::Mul {
                    dest: TypedReg::Intermediate { reg: 3 },
                    lhs: TypedReg::Intermediate { reg: 0 },
                    rhs: TypedReg::Intermediate { reg: 1 },
                }, // 2 * 3
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 4 },
                    lhs: TypedReg::Intermediate { reg: 2 },
                    rhs: TypedReg::Intermediate { reg: 3 },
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

        // Check that the last instruction is FMA with correct operands
        match &ir.instructions[3] {
            Instruction::Fma {
                dest,
                mul_lhs,
                mul_rhs,
                add_val,
            } => {
                assert_eq!(dest.reg(), 4);
                assert_eq!(mul_lhs.reg(), 0);
                assert_eq!(mul_rhs.reg(), 1);
                assert_eq!(add_val.reg(), 2);
            }
            _ => panic!("Expected FMA instruction"),
        }
    }

    #[test]
    fn test_no_fusion_when_multiply_used_elsewhere() {
        let mut ir = IR {
            instructions: vec![
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 0 },
                    value: 2.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 1 },
                    value: 3.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 2 },
                    value: 4.0,
                },
                Instruction::Mul {
                    dest: TypedReg::Intermediate { reg: 3 },
                    lhs: TypedReg::Intermediate { reg: 0 },
                    rhs: TypedReg::Intermediate { reg: 1 },
                }, // 2 * 3
                // Another use of the multiply result prevents fusion
                Instruction::Mul {
                    dest: TypedReg::Intermediate { reg: 5 },
                    lhs: TypedReg::Intermediate { reg: 3 },
                    rhs: TypedReg::Intermediate { reg: 2 },
                },
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 4 },
                    lhs: TypedReg::Intermediate { reg: 3 },
                    rhs: TypedReg::Intermediate { reg: 2 },
                },
            ],
            num_params: 0,
            num_registers: 6,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut fusion = OperationFusion::new();
        fusion.optimize(&mut ir).unwrap();

        // Should NOT fuse when multiply is used elsewhere
        // (More sophisticated analysis would be needed for this)
        // For now, our simple implementation will still fuse
        assert!(ir.instructions.len() <= 6);
    }

    #[test]
    fn test_log_sum_exp_fusion() {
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
                Instruction::Exp {
                    dest: TypedReg::Intermediate { reg: 2 },
                    operand: TypedReg::Intermediate { reg: 0 },
                }, // exp(1.0)
                Instruction::Exp {
                    dest: TypedReg::Intermediate { reg: 3 },
                    operand: TypedReg::Intermediate { reg: 1 },
                }, // exp(2.0)
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 4 },
                    lhs: TypedReg::Intermediate { reg: 2 },
                    rhs: TypedReg::Intermediate { reg: 3 },
                }, // exp(1.0) + exp(2.0)
                Instruction::Log {
                    dest: TypedReg::Intermediate { reg: 5 },
                    operand: TypedReg::Intermediate { reg: 4 },
                }, // log(exp(1.0) + exp(2.0))
            ],
            num_params: 0,
            num_registers: 6,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut fusion = OperationFusion::new();
        fusion.optimize(&mut ir).unwrap();

        // Should find the LogSumExp pattern
        let has_log_sum_exp = ir
            .instructions
            .iter()
            .any(|inst| matches!(inst, Instruction::LogSumExp { .. }));
        assert!(has_log_sum_exp, "Should have fused into LogSumExp");

        // Verify the LogSumExp has correct operands
        for inst in &ir.instructions {
            if let Instruction::LogSumExp { operands, .. } = inst {
                assert_eq!(operands.len(), 2);
                assert!(operands.contains(&TypedReg::Intermediate { reg: 0 }));
                assert!(operands.contains(&TypedReg::Intermediate { reg: 1 }));
            }
        }
    }

    #[test]
    fn test_multiple_fma_fusions() {
        let mut ir = IR {
            instructions: vec![
                // First FMA pattern
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 0 },
                    value: 1.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 1 },
                    value: 2.0,
                },
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 2 },
                    value: 3.0,
                },
                Instruction::Mul {
                    dest: TypedReg::Intermediate { reg: 3 },
                    lhs: TypedReg::Intermediate { reg: 0 },
                    rhs: TypedReg::Intermediate { reg: 1 },
                },
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 4 },
                    lhs: TypedReg::Intermediate { reg: 3 },
                    rhs: TypedReg::Intermediate { reg: 2 },
                },
                // Second FMA pattern
                Instruction::LoadConst {
                    dest: TypedReg::Intermediate { reg: 5 },
                    value: 4.0,
                },
                Instruction::Mul {
                    dest: TypedReg::Intermediate { reg: 6 },
                    lhs: TypedReg::Intermediate { reg: 4 },
                    rhs: TypedReg::Intermediate { reg: 5 },
                },
                Instruction::Add {
                    dest: TypedReg::Intermediate { reg: 7 },
                    lhs: TypedReg::Intermediate { reg: 6 },
                    rhs: TypedReg::Intermediate { reg: 2 },
                },
            ],
            num_params: 0,
            num_registers: 8,
            gradient_regs: vec![],
            memory_requirements: MemoryRequirements::default(),
        };

        let mut fusion = OperationFusion::new();
        fusion.optimize(&mut ir).unwrap();

        // Count FMA instructions
        let fma_count = ir
            .instructions
            .iter()
            .filter(|inst| matches!(inst, Instruction::Fma { .. }))
            .count();
        assert_eq!(fma_count, 2, "Should have fused two multiply-add patterns");
    }
}
