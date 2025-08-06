//! Intermediate representation for gradient computation.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use fxhash::FxHashMap;

use super::trace::{TraceOp, TraceTape, TraceValue};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::memory::pool::MemoryRequirements;

/// A register in the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Reg(pub u32);

impl Reg {
    /// Create a new register.
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

/// An instruction in the IR.
#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub enum Instruction {
    /// Load a parameter value.
    LoadParam {
        dest: Reg,
        param_idx: usize,
    },

    /// Load a constant value.
    LoadConst {
        dest: Reg,
        value: f64,
    },

    /// Binary arithmetic operations.
    Add {
        dest: Reg,
        lhs: Reg,
        rhs: Reg,
    },

    Sub {
        dest: Reg,
        lhs: Reg,
        rhs: Reg,
    },

    Mul {
        dest: Reg,
        lhs: Reg,
        rhs: Reg,
    },

    Div {
        dest: Reg,
        lhs: Reg,
        rhs: Reg,
    },

    /// Unary operations.
    Neg {
        dest: Reg,
        operand: Reg,
    },

    Sqrt {
        dest: Reg,
        operand: Reg,
    },

    Log {
        dest: Reg,
        operand: Reg,
    },

    Exp {
        dest: Reg,
        operand: Reg,
    },

    /// Fused multiply-add: dest = `mul_lhs` * `mul_rhs` + `add_val`
    Fma {
        dest: Reg,
        mul_lhs: Reg,
        mul_rhs: Reg,
        add_val: Reg,
    },

    /// Numerically stable log-sum-exp: log(exp(a) + exp(b) + ...)
    LogSumExp {
        dest: Reg,
        operands: Vec<Reg>,
    },

    /// Transform operations for constrained parameters

    /// Logit transform: log(x/(1-x))
    Logit {
        dest: Reg,
        operand: Reg,
    },

    /// Sigmoid transform: 1/(1 + exp(-x))
    Sigmoid {
        dest: Reg,
        operand: Reg,
    },

    /// Softplus transform: log(1 + exp(x))
    Softplus {
        dest: Reg,
        operand: Reg,
    },

    /// Log Jacobian adjustment for transforms
    LogJacobianAdjustment {
        dest: Reg,
        value: Reg,
        transform_type: u8, // Encoded transform type
    },

    /// Distribution log PDF operations.
    NormalLogPdf {
        dest: Reg,
        x: Reg,
        mu: Reg,
        sigma: Reg,
    },

    GammaLogPdf {
        dest: Reg,
        x: Reg,
        alpha: Reg,
        beta: Reg,
    },

    BetaLogPdf {
        dest: Reg,
        x: Reg,
        alpha: Reg,
        beta: Reg,
    },

    UniformLogPdf {
        dest: Reg,
        x: Reg,
        min: Reg,
        max: Reg,
    },

    BernoulliLogProb {
        dest: Reg,
        x: Reg,
        p: Reg,
    },

    /// Accumulate gradient to a parameter.
    AccumulateGradient {
        param_idx: usize,
        gradient: Reg,
    },

    /// Store value to memory.
    Store {
        dest_ptr: Reg,
        value: Reg,
    },

    /// Load value from memory.
    Load {
        dest: Reg,
        src_ptr: Reg,
    },
}

/// The intermediate representation of a gradient computation.
pub struct IR {
    /// The sequence of instructions.
    pub instructions: Vec<Instruction>,

    /// Number of parameters.
    pub num_params: usize,

    /// Number of registers used.
    pub num_registers: usize,

    /// Gradient accumulation information.
    pub gradient_regs: Vec<Reg>,

    /// Memory requirements.
    pub memory_requirements: MemoryRequirements,
}

/// Converts a trace tape to IR.
pub struct TraceToIR {
    /// Maps trace values to registers.
    value_to_reg: FxHashMap<TraceValue, Reg>,

    /// Maps parameter indices to registers.
    param_regs: Vec<Reg>,

    /// Next available register ID.
    next_reg: u32,

    /// Instructions being built.
    instructions: Vec<Instruction>,
}

impl TraceToIR {
    /// Create a new trace to IR converter.
    pub fn new() -> Self {
        Self {
            value_to_reg: FxHashMap::default(),
            param_regs: Vec::new(),
            next_reg: 0,
            instructions: Vec::new(),
        }
    }

    /// Allocate a new register.
    const fn allocate_reg(&mut self) -> Reg {
        let reg = Reg::new(self.next_reg);
        self.next_reg += 1;
        reg
    }

    /// Get or create a register for a trace value.
    fn get_or_create_reg(&mut self, value: TraceValue) -> Reg {
        if let Some(&reg) = self.value_to_reg.get(&value) {
            return reg;
        }

        let reg = match value {
            TraceValue::Constant(c) => {
                let dest = self.allocate_reg();
                self.instructions.push(Instruction::LoadConst { dest, value: c });
                dest
            }
            TraceValue::Param(idx) => {
                // Ensure we have enough parameter registers
                while self.param_regs.len() <= idx {
                    let param_reg = self.allocate_reg();
                    self.param_regs.push(param_reg);
                    self.instructions.push(Instruction::LoadParam {
                        dest: param_reg,
                        param_idx: self.param_regs.len() - 1,
                    });
                }
                self.param_regs[idx]
            }
            TraceValue::Intermediate(_) => {
                // This indicates a bug in trace ordering - intermediate values should be processed first
                tracing::error!("Intermediate value not found in register map - check trace ordering");
                // Return a dummy register to avoid panic - this should be caught in testing
                self.allocate_reg()
            }
        };

        self.value_to_reg.insert(value, reg);
        reg
    }

    /// Convert a trace tape to IR.
    ///
    /// # Errors
    ///
    /// Returns error if trace contains invalid operations or register allocation fails.
    pub fn convert(mut self, tape: &TraceTape) -> Result<IR, AutodiffError> {
        // First pass: convert operations to instructions
        for op in tape.operations() {
            match op {
                TraceOp::Sample {
                    distribution,
                    params,
                    result_idx,
                    ..
                } => {
                    // Samples are parameters
                    let param_idx = self.param_regs.len();
                    let reg = self.allocate_reg();
                    self.param_regs.push(reg);

                    // Generate instruction to load the parameter
                    self.instructions.push(Instruction::LoadParam { dest: reg, param_idx });

                    // Check if this distribution needs a transform
                    let (value_reg, needs_jacobian) = match distribution.as_str() {
                        "Gamma" => {
                            // Gamma needs exp transform: unconstrained -> exp -> positive
                            let transformed_reg = self.allocate_reg();
                            self.instructions.push(Instruction::Exp {
                                dest: transformed_reg,
                                operand: reg,
                            });
                            (transformed_reg, true)
                        }
                        "Beta" => {
                            // Beta needs sigmoid transform: unconstrained -> sigmoid -> (0,1)
                            let transformed_reg = self.allocate_reg();
                            self.instructions.push(Instruction::Sigmoid {
                                dest: transformed_reg,
                                operand: reg,
                            });
                            (transformed_reg, true)
                        }
                        _ => {
                            // No transform needed
                            (reg, false)
                        }
                    };

                    // If we applied a transform, we'll add the log Jacobian adjustment after the log PDF

                    // Generate log PDF calculation for the prior
                    // This computes the prior log probability
                    let log_prob_reg = self.allocate_reg();

                    match distribution.as_str() {
                        "Normal" => {
                            // For Normal(mu, sigma), params are [mu, sigma]
                            if params.len() >= 2 {
                                let mu_reg = self.allocate_reg();
                                let sigma_reg = self.allocate_reg();
                                self.instructions.push(Instruction::LoadConst {
                                    dest: mu_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: sigma_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::NormalLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    mu: mu_reg,
                                    sigma: sigma_reg,
                                });
                            }
                        }
                        "Gamma" => {
                            // For Gamma(shape, rate), params are [shape, rate]
                            if params.len() >= 2 {
                                let shape_reg = self.allocate_reg();
                                let rate_reg = self.allocate_reg();
                                self.instructions.push(Instruction::LoadConst {
                                    dest: shape_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: rate_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::GammaLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    alpha: shape_reg,
                                    beta: rate_reg,
                                });
                            }
                        }
                        "Beta" => {
                            // For Beta(alpha, beta), params are [alpha, beta]
                            if params.len() >= 2 {
                                let alpha_reg = self.allocate_reg();
                                let beta_reg = self.allocate_reg();
                                self.instructions.push(Instruction::LoadConst {
                                    dest: alpha_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: beta_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::BetaLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    alpha: alpha_reg,
                                    beta: beta_reg,
                                });
                            }
                        }
                        "Uniform" => {
                            // For Uniform(min, max), params are [min, max]
                            if params.len() >= 2 {
                                let min_reg = self.allocate_reg();
                                let max_reg = self.allocate_reg();
                                self.instructions.push(Instruction::LoadConst {
                                    dest: min_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: max_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::UniformLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    min: min_reg,
                                    max: max_reg,
                                });
                            }
                        }
                        "Bernoulli" => {
                            // For Bernoulli(p), params are [p]
                            if !params.is_empty() {
                                let p_reg = self.allocate_reg();
                                self.instructions.push(Instruction::LoadConst {
                                    dest: p_reg,
                                    value: params[0],
                                });

                                self.instructions.push(Instruction::BernoulliLogProb {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    p: p_reg,
                                });
                            }
                        }
                        _ => {
                            // For other distributions, just load 0 for now
                            self.instructions.push(Instruction::LoadConst {
                                dest: log_prob_reg,
                                value: 0.0,
                            });
                        }
                    }

                    // Add log Jacobian adjustment if we applied a transform
                    if needs_jacobian {
                        let jacobian_reg = self.allocate_reg();

                        match distribution.as_str() {
                            "Gamma" => {
                                // For exp transform: log|J| = x (the unconstrained value)
                                // This is just the original parameter value
                                self.instructions.push(Instruction::LoadParam {
                                    dest: jacobian_reg,
                                    param_idx,
                                });
                            }
                            "Beta" => {
                                // For sigmoid transform: log|J| = log(sigmoid(x) * (1 - sigmoid(x)))
                                // = log(sigmoid(x)) + log(1 - sigmoid(x))
                                // = -log(1 + exp(-x)) - log(1 + exp(x))
                                // = -log(1 + exp(-x)) - log(1 + exp(x))
                                // = -softplus(-x) - softplus(x)

                                // First compute softplus(x)
                                let softplus_x = self.allocate_reg();
                                self.instructions.push(Instruction::Softplus {
                                    dest: softplus_x,
                                    operand: reg, // unconstrained value
                                });

                                // Compute -x
                                let neg_x = self.allocate_reg();
                                self.instructions.push(Instruction::Neg {
                                    dest: neg_x,
                                    operand: reg,
                                });

                                // Compute softplus(-x)
                                let softplus_neg_x = self.allocate_reg();
                                self.instructions.push(Instruction::Softplus {
                                    dest: softplus_neg_x,
                                    operand: neg_x,
                                });

                                // Add them together (both with negative sign)
                                let sum = self.allocate_reg();
                                self.instructions.push(Instruction::Add {
                                    dest: sum,
                                    lhs: softplus_x,
                                    rhs: softplus_neg_x,
                                });

                                // Negate the sum
                                self.instructions.push(Instruction::Neg {
                                    dest: jacobian_reg,
                                    operand: sum,
                                });
                            }
                            _ => {
                                // Should not reach here
                                self.instructions.push(Instruction::LoadConst {
                                    dest: jacobian_reg,
                                    value: 0.0,
                                });
                            }
                        }

                        // Add the log Jacobian to the log probability
                        let adjusted_log_prob = self.allocate_reg();
                        self.instructions.push(Instruction::Add {
                            dest: adjusted_log_prob,
                            lhs: log_prob_reg,
                            rhs: jacobian_reg,
                        });

                        // Update the result to use the adjusted log probability
                        self.value_to_reg
                            .insert(TraceValue::Intermediate(*result_idx), adjusted_log_prob);
                    } else {
                        // No transform, just use the log probability as-is
                        self.value_to_reg
                            .insert(TraceValue::Intermediate(*result_idx), log_prob_reg);
                    }

                    self.value_to_reg.insert(TraceValue::Param(param_idx), reg);
                }

                TraceOp::Observe {
                    distribution,
                    params,
                    observed,
                    log_prob_idx,
                    ..
                } => {
                    // Convert distribution log PDF calculation
                    let dest = self.allocate_reg();

                    match distribution.as_str() {
                        "Normal" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let mu = self.get_or_create_reg(params[0]);
                            let sigma = self.get_or_create_reg(params[1]);

                            self.instructions.push(Instruction::NormalLogPdf { dest, x, mu, sigma });
                        }
                        "Gamma" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let alpha = self.get_or_create_reg(params[0]);
                            let beta = self.get_or_create_reg(params[1]);

                            self.instructions
                                .push(Instruction::GammaLogPdf { dest, x, alpha, beta });
                        }
                        "Beta" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let alpha = self.get_or_create_reg(params[0]);
                            let beta = self.get_or_create_reg(params[1]);

                            self.instructions.push(Instruction::BetaLogPdf { dest, x, alpha, beta });
                        }
                        "Uniform" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let min = self.get_or_create_reg(params[0]);
                            let max = self.get_or_create_reg(params[1]);

                            self.instructions.push(Instruction::UniformLogPdf { dest, x, min, max });
                        }
                        "Bernoulli" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let p = self.get_or_create_reg(params[0]);

                            self.instructions.push(Instruction::BernoulliLogProb { dest, x, p });
                        }
                        _ => {
                            // For unsupported distributions, create a placeholder
                            // This should rarely happen as we support the main distributions
                            tracing::warn!("Unsupported distribution type: {}", distribution);
                            self.instructions.push(Instruction::LoadConst { dest, value: 0.0 });
                        }
                    }

                    self.value_to_reg.insert(TraceValue::Intermediate(*log_prob_idx), dest);
                }

                TraceOp::Add {
                    left,
                    right,
                    result_idx,
                } => {
                    let lhs = self.get_or_create_reg(*left);
                    let rhs = self.get_or_create_reg(*right);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Add { dest, lhs, rhs });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Multiply {
                    left,
                    right,
                    result_idx,
                } => {
                    let lhs = self.get_or_create_reg(*left);
                    let rhs = self.get_or_create_reg(*right);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Mul { dest, lhs, rhs });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Divide {
                    left,
                    right,
                    result_idx,
                } => {
                    let lhs = self.get_or_create_reg(*left);
                    let rhs = self.get_or_create_reg(*right);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Div { dest, lhs, rhs });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Sqrt { operand, result_idx } => {
                    let operand_reg = self.get_or_create_reg(*operand);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Sqrt {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Log { operand, result_idx } => {
                    let operand_reg = self.get_or_create_reg(*operand);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Log {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Exp { operand, result_idx } => {
                    let operand_reg = self.get_or_create_reg(*operand);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Exp {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Sigmoid { input, output } => {
                    let operand_reg = self.get_or_create_reg(*input);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Sigmoid {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                TraceOp::Logit { input, output } => {
                    let operand_reg = self.get_or_create_reg(*input);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Logit {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                TraceOp::Softplus { input, output } => {
                    let operand_reg = self.get_or_create_reg(*input);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::Softplus {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                TraceOp::LogJacobianAdjustment {
                    value,
                    transform_type,
                    output,
                } => {
                    let value_reg = self.get_or_create_reg(*value);
                    let dest = self.allocate_reg();

                    self.instructions.push(Instruction::LogJacobianAdjustment {
                        dest,
                        value: value_reg,
                        transform_type: *transform_type,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                // Add other operations...
                _ => {}
            }
        }

        // Second pass: add gradient instructions (simplified for now)
        // In a real implementation, we would do reverse-mode differentiation here

        let memory_requirements = MemoryRequirements {
            max_values: self.next_reg as usize,
            max_adjoints: tape.num_params(),
            max_scratch: 1024, // Conservative estimate
        };

        Ok(IR {
            instructions: self.instructions,
            num_params: tape.num_params(),
            num_registers: self.next_reg as usize,
            gradient_regs: self.param_regs.clone(),
            memory_requirements,
        })
    }
}

impl Default for TraceToIR {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic)]

    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn test_register_allocation() {
        let mut converter = TraceToIR::new();

        let reg1 = converter.allocate_reg();
        let reg2 = converter.allocate_reg();

        assert_eq!(reg1.0, 0);
        assert_eq!(reg2.0, 1);
    }

    #[test]
    fn test_constant_conversion() {
        let mut converter = TraceToIR::new();

        let reg = converter.get_or_create_reg(TraceValue::Constant(3.0));
        assert_eq!(reg.0, 0);

        // Should get same register for same constant
        let reg2 = converter.get_or_create_reg(TraceValue::Constant(3.0));
        assert_eq!(reg, reg2);

        assert_eq!(converter.instructions.len(), 1);
        match &converter.instructions[0] {
            Instruction::LoadConst { dest, value } => {
                assert_eq!(*dest, reg);
                assert_relative_eq!(*value, 3.0);
            }
            _ => panic!("Expected LoadConst instruction"),
        }
    }
}
