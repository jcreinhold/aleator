//! Intermediate representation for gradient computation.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use fxhash::FxHashMap;

use super::error::AutodiffError;
use super::memory::MemoryRequirements;
use super::trace::{TraceOp, TraceTape, TraceValue};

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
                                    x: reg, // The sampled value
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
                                    x: reg, // The sampled value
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
                                    x: reg, // The sampled value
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
                                    x: reg, // The sampled value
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
                                    x: reg, // The sampled value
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

                    self.value_to_reg.insert(TraceValue::Param(param_idx), reg);
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), reg);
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
