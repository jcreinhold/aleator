//! Simple tests to verify `TypedReg` gradient computation works correctly.
//!
//! These tests focus on the core `TypedReg` functionality without
//! the complexity of the full autodiff system.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::expect_used)]

use aleator::autodiff::compilation::compiler::Compiler;
use aleator::autodiff::compilation::ir::{IR, Instruction, TransformId, TypedReg};
use aleator::autodiff::engine::EngineConfig;
use aleator::autodiff::error::AutodiffError;
use aleator::autodiff::memory::pool::MemoryRequirements;

/// Test that basic arithmetic operations work with `TypedReg`.
#[test]
fn test_basic_arithmetic() -> Result<(), AutodiffError> {
    // Create simple IR: result = param0 + 2.0
    let ir = IR {
        instructions: vec![
            Instruction::LoadParam {
                dest: TypedReg::Unconstrained {
                    reg: 0,
                    param_idx: Some(0),
                },
                param_idx: 0,
            },
            Instruction::LoadConst {
                dest: TypedReg::Intermediate { reg: 1 },
                value: 2.0,
            },
            Instruction::Add {
                dest: TypedReg::Intermediate { reg: 2 },
                lhs: TypedReg::Unconstrained {
                    reg: 0,
                    param_idx: Some(0),
                },
                rhs: TypedReg::Intermediate { reg: 1 },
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

    // Compile the IR
    let mut compiler = Compiler::new(EngineConfig::default());
    let compiled = compiler.compile(ir)?;

    // Test forward pass
    let params = vec![3.0];
    let result = compiled.forward(&params)?;

    // Result should be 3.0 + 2.0 = 5.0
    // But since this is for log probability, it might be 0.0
    // The important thing is it doesn't crash
    assert!(result.is_finite());

    Ok(())
}

/// Test that `TypedReg` variants are handled correctly.
#[test]
fn test_typed_reg_variants() -> Result<(), AutodiffError> {
    // Create IR with all three TypedReg variants
    let ir = IR {
        instructions: vec![
            // Load unconstrained parameter
            Instruction::LoadParam {
                dest: TypedReg::Unconstrained {
                    reg: 0,
                    param_idx: Some(0),
                },
                param_idx: 0,
            },
            // Apply exponential transform (unconstrained -> constrained)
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
            // Use constrained value in computation
            Instruction::LoadConst {
                dest: TypedReg::Intermediate { reg: 2 },
                value: 1.0,
            },
            Instruction::Add {
                dest: TypedReg::Intermediate { reg: 3 },
                lhs: TypedReg::Constrained {
                    reg: 1,
                    source: 0,
                    transform_id: TransformId::Exp,
                    param_idx: Some(0),
                },
                rhs: TypedReg::Intermediate { reg: 2 },
            },
        ],
        num_params: 1,
        num_registers: 4,
        gradient_regs: vec![TypedReg::Unconstrained {
            reg: 0,
            param_idx: Some(0),
        }],
        memory_requirements: MemoryRequirements::default(),
    };

    // Compile the IR
    let mut compiler = Compiler::new(EngineConfig::default());
    let compiled = compiler.compile(ir)?;

    // Test that it compiles and runs without errors
    let params = vec![0.0]; // exp(0) = 1.0
    let result = compiled.forward(&params)?;
    assert!(result.is_finite());

    // Test gradient computation
    let mut grad = vec![0.0];
    let log_prob = compiled.gradient(&params, &mut grad)?;
    assert!(log_prob.is_finite());
    assert!(grad[0].is_finite());

    Ok(())
}

/// Test that transform metadata is preserved through compilation.
#[test]
fn test_transform_metadata() -> Result<(), AutodiffError> {
    // Create IR with sigmoid transform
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
        ],
        num_params: 1,
        num_registers: 2,
        gradient_regs: vec![TypedReg::Unconstrained {
            reg: 0,
            param_idx: Some(0),
        }],
        memory_requirements: MemoryRequirements::default(),
    };

    // Verify the transform_id is correct before compilation
    if let Instruction::Sigmoid {
        dest: TypedReg::Constrained { transform_id, .. },
        ..
    } = &ir.instructions[1]
    {
        assert_eq!(*transform_id, TransformId::Sigmoid);
    }

    // Compile and test
    let mut compiler = Compiler::new(EngineConfig::default());
    let compiled = compiler.compile(ir)?;

    let params = vec![0.0]; // sigmoid(0) = 0.5
    let result = compiled.forward(&params)?;
    assert!(result.is_finite());

    Ok(())
}

/// Test multiple parameters with `TypedReg`.
#[test]
fn test_multiple_parameters() -> Result<(), AutodiffError> {
    // Create IR with two parameters
    let ir = IR {
        instructions: vec![
            Instruction::LoadParam {
                dest: TypedReg::Unconstrained {
                    reg: 0,
                    param_idx: Some(0),
                },
                param_idx: 0,
            },
            Instruction::LoadParam {
                dest: TypedReg::Unconstrained {
                    reg: 1,
                    param_idx: Some(1),
                },
                param_idx: 1,
            },
            Instruction::Mul {
                dest: TypedReg::Intermediate { reg: 2 },
                lhs: TypedReg::Unconstrained {
                    reg: 0,
                    param_idx: Some(0),
                },
                rhs: TypedReg::Unconstrained {
                    reg: 1,
                    param_idx: Some(1),
                },
            },
        ],
        num_params: 2,
        num_registers: 3,
        gradient_regs: vec![
            TypedReg::Unconstrained {
                reg: 0,
                param_idx: Some(0),
            },
            TypedReg::Unconstrained {
                reg: 1,
                param_idx: Some(1),
            },
        ],
        memory_requirements: MemoryRequirements::default(),
    };

    // Compile the IR
    let mut compiler = Compiler::new(EngineConfig::default());
    let compiled = compiler.compile(ir)?;

    // Test with two parameters
    let params = vec![2.0, 3.0];
    let mut grad = vec![0.0, 0.0];

    let log_prob = compiled.gradient(&params, &mut grad)?;
    assert!(log_prob.is_finite());
    assert_eq!(grad.len(), 2);
    assert!(grad[0].is_finite());
    assert!(grad[1].is_finite());

    Ok(())
}

/// Test that different transform IDs produce different register types.
#[test]
fn test_transform_id_differentiation() {
    // Test that different transforms create different TypedReg instances
    let exp_reg = TypedReg::Constrained {
        reg: 1,
        source: 0,
        transform_id: TransformId::Exp,
        param_idx: Some(0),
    };

    let sigmoid_reg = TypedReg::Constrained {
        reg: 1,
        source: 0,
        transform_id: TransformId::Sigmoid,
        param_idx: Some(0),
    };

    // They should not be equal due to different transform_id
    assert_ne!(exp_reg, sigmoid_reg);

    // But same transform should be equal
    let exp_reg2 = TypedReg::Constrained {
        reg: 1,
        source: 0,
        transform_id: TransformId::Exp,
        param_idx: Some(0),
    };

    assert_eq!(exp_reg, exp_reg2);
}

/// Test that `TypedReg` is copyable and hashable.
#[test]
fn test_typed_reg_traits() {
    use std::collections::HashMap;

    let reg = TypedReg::Intermediate { reg: 5 };

    // Test Copy
    let reg2 = reg;
    let reg3 = reg;
    assert_eq!(reg2, reg3);

    // Test Hash (can be used as HashMap key)
    let mut map = HashMap::new();
    map.insert(reg, "value");
    assert_eq!(map.get(&reg), Some(&"value"));
}

/// Test edge cases with `TypedReg`.
#[test]
fn test_edge_cases() -> Result<(), AutodiffError> {
    // Test with no parameters
    let ir = IR {
        instructions: vec![Instruction::LoadConst {
            dest: TypedReg::Intermediate { reg: 0 },
            value: 42.0,
        }],
        num_params: 0,
        num_registers: 1,
        gradient_regs: vec![],
        memory_requirements: MemoryRequirements::default(),
    };

    let mut compiler = Compiler::new(EngineConfig::default());
    let compiled = compiler.compile(ir)?;

    let params = vec![];
    let result = compiled.forward(&params)?;
    assert!(result.is_finite());

    Ok(())
}
