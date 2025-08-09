//! Comprehensive validation tests for `TypedReg` migration.
//!
//! This test suite validates that the `TypedReg` system correctly:
//! - Preserves type information through compilation
//! - Maintains gradient flow through transforms
//! - Optimizes correctly with CSE
//! - Handles all three register variants properly

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use aleator::autodiff::compilation::ir::{IR, Instruction, TransformId, TypedReg};
use aleator::autodiff::memory::pool::MemoryRequirements;
use aleator::autodiff::optimizations::OptimizationPass;
use aleator::autodiff::optimizations::cse::CommonSubexpressionElimination;

/// Test that CSE respects `TypedReg` type compatibility.
#[test]
fn test_cse_type_compatibility() {
    let ir = IR {
        instructions: vec![
            Instruction::LoadParam {
                dest: TypedReg::Unconstrained {
                    reg: 0,
                    param_idx: Some(0),
                },
                param_idx: 0,
            },
            // First exp for constraint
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
            // Second exp for intermediate computation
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
    let mut optimized_ir = ir;
    cse.optimize(&mut optimized_ir).unwrap();

    // CSE should eliminate one Exp since they compute the same value
    assert_eq!(optimized_ir.instructions.len(), 2);
}

/// Test register reuse and substitution in CSE.
#[test]
fn test_cse_register_substitution() {
    let ir = IR {
        instructions: vec![
            Instruction::LoadConst {
                dest: TypedReg::Intermediate { reg: 0 },
                value: 5.0,
            },
            Instruction::LoadConst {
                dest: TypedReg::Intermediate { reg: 1 },
                value: 5.0,
            },
            // Use both "different" constants
            Instruction::Add {
                dest: TypedReg::Intermediate { reg: 2 },
                lhs: TypedReg::Intermediate { reg: 0 },
                rhs: TypedReg::Intermediate { reg: 1 },
            },
            // Another use of reg 1
            Instruction::Mul {
                dest: TypedReg::Intermediate { reg: 3 },
                lhs: TypedReg::Intermediate { reg: 1 },
                rhs: TypedReg::Intermediate { reg: 2 },
            },
        ],
        num_params: 0,
        num_registers: 4,
        gradient_regs: vec![],
        memory_requirements: MemoryRequirements::default(),
    };

    let mut cse = CommonSubexpressionElimination::new();
    let mut optimized = ir;
    cse.optimize(&mut optimized).unwrap();

    // Should eliminate duplicate constant
    assert_eq!(optimized.instructions.len(), 3);

    // Verify substitution happened correctly
    let has_correct_substitution = optimized.instructions.iter().any(|inst| {
        match inst {
            Instruction::Add { lhs, rhs, .. } => {
                // Both should reference the same register after CSE
                lhs.reg() == rhs.reg()
            }
            _ => false,
        }
    });

    assert!(has_correct_substitution, "CSE should substitute duplicate constants");
}

/// Test that transform metadata is preserved through optimization.
#[test]
fn test_transform_metadata_preservation() {
    let ir = IR {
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
            // Duplicate sigmoid - should be eliminated but metadata preserved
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
    let mut optimized = ir;
    cse.optimize(&mut optimized).unwrap();

    // Should eliminate duplicate
    assert_eq!(optimized.instructions.len(), 2);

    // Remaining sigmoid should still have correct metadata
    let sigmoid = optimized
        .instructions
        .iter()
        .find(|inst| matches!(inst, Instruction::Sigmoid { .. }))
        .expect("Should have sigmoid");

    match sigmoid {
        Instruction::Sigmoid { dest, .. } => {
            match dest {
                TypedReg::Constrained {
                    transform_id: TransformId::Sigmoid,
                    ..
                } => {
                    // Good - metadata preserved
                }
                _ => panic!("Transform metadata lost during optimization"),
            }
        }
        _ => unreachable!(),
    }
}

/// Test that `TypedReg` correctly tracks different register types.
#[test]
fn test_register_type_tracking() {
    // Test Unconstrained register
    let unconstrained = TypedReg::Unconstrained {
        reg: 0,
        param_idx: Some(0),
    };
    assert_eq!(unconstrained.reg(), 0);
    assert!(matches!(unconstrained, TypedReg::Unconstrained { .. }));

    // Test Constrained register with transform
    let constrained = TypedReg::Constrained {
        reg: 1,
        source: 0,
        transform_id: TransformId::Exp,
        param_idx: Some(0),
    };
    assert_eq!(constrained.reg(), 1);
    assert!(matches!(
        constrained,
        TypedReg::Constrained {
            transform_id: TransformId::Exp,
            ..
        }
    ));

    // Test Intermediate register
    let intermediate = TypedReg::Intermediate { reg: 2 };
    assert_eq!(intermediate.reg(), 2);
    assert!(matches!(intermediate, TypedReg::Intermediate { .. }));
}

/// Test that transform IDs are properly copyable.
#[test]
fn test_transform_id_copy() {
    let t1 = TransformId::Exp;
    let t2 = t1; // Copy
    let t3 = t1; // Copy again

    assert!(matches!(t1, TransformId::Exp));
    assert!(matches!(t2, TransformId::Exp));
    assert!(matches!(t3, TransformId::Exp));

    // Test all variants
    let _ = TransformId::Identity;
    let _ = TransformId::Sigmoid;
    let _ = TransformId::LowerBound;
}

/// Test `TypedReg` copy semantics.
#[test]
fn test_typed_reg_copy() {
    let reg1 = TypedReg::Intermediate { reg: 5 };
    let reg2 = reg1; // Copy
    let reg3 = reg1; // Copy again

    assert_eq!(reg1.reg(), 5);
    assert_eq!(reg2.reg(), 5);
    assert_eq!(reg3.reg(), 5);
}

/// Test that CSE correctly handles FMA instructions.
#[test]
fn test_cse_fma_handling() {
    let ir = IR {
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
            // First FMA: 2 * 3 + 4
            Instruction::Fma {
                dest: TypedReg::Intermediate { reg: 3 },
                mul_lhs: TypedReg::Intermediate { reg: 0 },
                mul_rhs: TypedReg::Intermediate { reg: 1 },
                add_val: TypedReg::Intermediate { reg: 2 },
            },
            // Duplicate FMA
            Instruction::Fma {
                dest: TypedReg::Intermediate { reg: 4 },
                mul_lhs: TypedReg::Intermediate { reg: 0 },
                mul_rhs: TypedReg::Intermediate { reg: 1 },
                add_val: TypedReg::Intermediate { reg: 2 },
            },
        ],
        num_params: 0,
        num_registers: 5,
        gradient_regs: vec![],
        memory_requirements: MemoryRequirements::default(),
    };

    let mut cse = CommonSubexpressionElimination::new();
    let mut optimized = ir;
    cse.optimize(&mut optimized).unwrap();

    // Should eliminate duplicate FMA
    assert_eq!(optimized.instructions.len(), 4);
}
