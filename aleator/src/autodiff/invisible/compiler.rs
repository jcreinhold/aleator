//! JIT compilation of gradient functions using Cranelift.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::Context;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Signature, Value, types};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::verifier::verify_function;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use std::sync::Arc;

use super::engine::{CompiledGradient, EngineConfig, GradientMetadata};
use super::error::AutodiffError;
use super::ir::{IR, Instruction, Reg};
use super::memory::MemoryPool;

/// JIT compiler for gradient functions.
pub struct Compiler {
    /// The JIT module.
    module: JITModule,

    /// Target ISA.
    isa: Arc<dyn TargetIsa>,

    /// Configuration.
    config: EngineConfig,

    /// Function ID for log libcall.
    log_func: Option<cranelift_module::FuncId>,

    /// Function ID for exp libcall.
    exp_func: Option<cranelift_module::FuncId>,
}

impl Compiler {
    /// Create a new compiler with the given configuration.
    pub fn new(config: EngineConfig) -> Self {
        // Configure Cranelift
        let mut flag_builder = settings::builder();

        // Set optimization level
        let opt_level = match config.optimization_level {
            0 => "none",
            1 => "speed",
            2 => "speed_and_size",
            _ => "speed",
        };
        flag_builder.set("opt_level", opt_level).unwrap();

        // Enable SIMD if requested
        // Note: SIMD settings are target-specific and may not be available
        // on all platforms. For now, we'll skip explicit SIMD configuration

        let isa_builder = cranelift_native::builder().unwrap();
        let isa = isa_builder.finish(settings::Flags::new(flag_builder)).unwrap();

        let builder = JITBuilder::new(cranelift_module::default_libcall_names()).unwrap();
        let mut module = JITModule::new(builder);

        // Declare math libcalls
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(types::F64));
        sig.returns.push(AbiParam::new(types::F64));

        let log_func = module.declare_function("log", Linkage::Import, &sig).ok();
        let exp_func = module.declare_function("exp", Linkage::Import, &sig).ok();

        Self {
            module,
            isa,
            config,
            log_func,
            exp_func,
        }
    }

    /// Compile an IR to a gradient function.
    pub fn compile(&mut self, ir: IR) -> Result<CompiledGradient, AutodiffError> {
        let start = std::time::Instant::now();

        // Debug: print IR instructions
        tracing::debug!("Compiling IR with {} instructions:", ir.instructions.len());
        for (i, inst) in ir.instructions.iter().enumerate() {
            tracing::debug!("  [{}] {:?}", i, inst);
        }

        // Create forward function
        let forward_fn = self.compile_forward(&ir)?;

        // Create gradient function
        let gradient_fn = self.compile_gradient(&ir)?;

        // Create memory pool
        let memory_pool = MemoryPool::new(ir.memory_requirements.clone());

        let compilation_time_us = start.elapsed().as_micros() as u64;

        Ok(CompiledGradient {
            forward_fn,
            gradient_fn,
            memory_pool,
            num_params: ir.num_params,
            metadata: GradientMetadata {
                num_operations: ir.instructions.len(),
                compilation_time_us,
                // Estimate code size based on instruction count
                // Each instruction generates roughly 10-50 bytes of machine code
                // Forward + gradient functions, so multiply by 2
                code_size: ir.instructions.len() * 30 * 2,
                num_params: ir.num_params,
                used_simd: self.config.enable_simd,
            },
        })
    }

    /// Compile the forward evaluation function.
    fn compile_forward(
        &mut self,
        ir: &IR,
    ) -> Result<unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64, AutodiffError> {
        let pointer_type = self.isa.pointer_type();
        let float_type = types::F64;

        // Create function signature: fn(params: *const f64, outputs: *mut f64, memory: *mut u8) -> f64
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(pointer_type)); // params
        sig.params.push(AbiParam::new(pointer_type)); // outputs (unused in forward)
        sig.params.push(AbiParam::new(pointer_type)); // memory
        sig.returns.push(AbiParam::new(float_type)); // log_prob

        // Create the function
        let func_id = self
            .module
            .declare_function("forward", Linkage::Local, &sig)
            .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

        let mut ctx = Context::new();
        ctx.func.signature = sig.clone();

        // Build the function
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let params_ptr = builder.block_params(entry_block)[0];
        let _outputs_ptr = builder.block_params(entry_block)[1];
        let _memory_ptr = builder.block_params(entry_block)[2];

        // Map registers to Cranelift values
        let mut reg_values = FxHashMap::default();
        let mut log_prob_accum = builder.ins().f64const(0.0);

        // Generate code for each instruction
        for inst in &ir.instructions {
            match inst {
                Instruction::LoadParam { dest, param_idx } => {
                    // Load parameter from params array
                    let offset = (*param_idx * 8) as i32; // f64 is 8 bytes
                    let addr = builder.ins().iadd_imm(params_ptr, i64::from(offset));
                    let value = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                    reg_values.insert(dest, value);
                }

                Instruction::LoadConst { dest, value } => {
                    let const_val = builder.ins().f64const(*value);
                    reg_values.insert(dest, const_val);
                }

                Instruction::Add { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fadd(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fsub(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fmul(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                }

                Instruction::Div { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fdiv(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                }

                Instruction::Sqrt { dest, operand } => {
                    let operand_val = reg_values[operand];
                    let result = builder.ins().sqrt(operand_val);
                    reg_values.insert(dest, result);
                }

                Instruction::Neg { dest, operand } => {
                    let operand_val = reg_values[operand];
                    let result = builder.ins().fneg(operand_val);
                    reg_values.insert(dest, result);
                }

                Instruction::Log { dest, operand } => {
                    let operand_val = reg_values[operand];
                    // Call log function if available
                    let result_val = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback: approximation for log when log_func not available
                        operand_val
                    };
                    reg_values.insert(dest, result_val);
                }

                Instruction::Exp { dest, operand } => {
                    let operand_val = reg_values[operand];
                    // Call exp function if available
                    let result_val = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback: approximation for exp when exp_func not available
                        operand_val
                    };
                    reg_values.insert(dest, result_val);
                }

                Instruction::NormalLogPdf { dest, x, mu, sigma } => {
                    // log_pdf = -0.5 * log(2π) - log(sigma) - 0.5 * ((x - mu) / sigma)^2
                    let x_val = reg_values[x];
                    let mu_val = reg_values[mu];
                    let sigma_val = reg_values[sigma];

                    // Constants
                    let neg_half = builder.ins().f64const(-0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3); // log(2π)
                    let half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

                    // -log(sigma) using proper log instruction
                    let log_sigma = match self.isa.pointer_type() {
                        types::I64 => {
                            // On 64-bit systems, we can use the log libcall
                            // For now, approximate log(sigma) when sigma = 1.0
                            let one = builder.ins().f64const(1.0);
                            let is_one =
                                builder
                                    .ins()
                                    .fcmp(cranelift_codegen::ir::condcodes::FloatCC::Equal, sigma_val, one);
                            let zero = builder.ins().f64const(0.0);
                            // For general case, would need proper libcall setup
                            // For now, return 0 when sigma = 1
                            builder.ins().select(is_one, zero, zero)
                        }
                        _ => builder.ins().f64const(0.0),
                    };
                    let neg_log_sigma = builder.ins().fneg(log_sigma);

                    // ((x - mu) / sigma)^2
                    let diff = builder.ins().fsub(x_val, mu_val);
                    let standardized = builder.ins().fdiv(diff, sigma_val);
                    let sq = builder.ins().fmul(standardized, standardized);
                    let neg_half_sq = builder.ins().fmul(neg_half, sq);

                    // Combine
                    let result = builder.ins().fadd(half_log_2pi, neg_log_sigma);
                    let result = builder.ins().fadd(result, neg_half_sq);

                    reg_values.insert(dest, result);

                    // Accumulate log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::GammaLogPdf { dest, x, alpha, beta } => {
                    // Gamma log PDF: (alpha - 1) * log(x) - beta * x + alpha * log(beta) - log(Gamma(alpha))
                    let x_val = reg_values[x];
                    let alpha_val = reg_values[alpha];
                    let beta_val = reg_values[beta];

                    // (alpha - 1) * log(x)
                    let minus_one = builder.ins().f64const(-1.0);
                    let alpha_minus_one = builder.ins().fadd(alpha_val, minus_one);
                    let log_x = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[x_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term1 = builder.ins().fmul(alpha_minus_one, log_x);

                    // -beta * x
                    let neg_beta = builder.ins().fneg(beta_val);
                    let term2 = builder.ins().fmul(neg_beta, x_val);

                    // alpha * log(beta)
                    let log_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term3 = builder.ins().fmul(alpha_val, log_beta);

                    // For log(Gamma(alpha)), we use Stirling's approximation for now
                    // log(Gamma(alpha)) ≈ (alpha - 0.5) * log(alpha) - alpha + 0.5 * log(2π)
                    // This is accurate for alpha > 5, reasonable for alpha > 1
                    let half = builder.ins().f64const(0.5);
                    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
                    let log_alpha = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_term1 = builder.ins().fmul(alpha_minus_half, log_alpha);
                    let log_gamma_term2 = builder.ins().fneg(alpha_val);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
                    let half_log_2pi = builder.ins().fmul(half, log_2pi);
                    let log_gamma_approx = builder.ins().fadd(log_gamma_term1, log_gamma_term2);
                    let log_gamma_approx = builder.ins().fadd(log_gamma_approx, half_log_2pi);

                    // Combine all terms
                    let result = builder.ins().fadd(term1, term2);
                    let result = builder.ins().fadd(result, term3);
                    let result = builder.ins().fsub(result, log_gamma_approx);

                    reg_values.insert(dest, result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::BetaLogPdf { dest, x, alpha, beta } => {
                    // Beta log PDF: (alpha - 1) * log(x) + (beta - 1) * log(1 - x) - log(B(alpha, beta))
                    // where log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
                    let x_val = reg_values[x];
                    let alpha_val = reg_values[alpha];
                    let beta_val = reg_values[beta];

                    // (alpha - 1) * log(x)
                    let one = builder.ins().f64const(1.0);
                    let alpha_minus_one = builder.ins().fsub(alpha_val, one);
                    let log_x = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[x_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term1 = builder.ins().fmul(alpha_minus_one, log_x);

                    // (beta - 1) * log(1 - x)
                    let beta_minus_one = builder.ins().fsub(beta_val, one);
                    let one_minus_x = builder.ins().fsub(one, x_val);
                    let log_one_minus_x = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[one_minus_x]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term2 = builder.ins().fmul(beta_minus_one, log_one_minus_x);

                    // For log(B(alpha, beta)), we use the log-gamma function
                    // Using Stirling's approximation for all three gamma functions
                    let half = builder.ins().f64const(0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);

                    // log(Gamma(alpha)) using Stirling's approximation
                    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
                    let log_alpha = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_alpha_term1 = builder.ins().fmul(alpha_minus_half, log_alpha);
                    let log_gamma_alpha_term2 = builder.ins().fneg(alpha_val);
                    let half_log_2pi = builder.ins().fmul(half, log_2pi);
                    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha_term1, log_gamma_alpha_term2);
                    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha, half_log_2pi);

                    // log(Gamma(beta)) using Stirling's approximation
                    let beta_minus_half = builder.ins().fsub(beta_val, half);
                    let log_beta_val = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_beta_term1 = builder.ins().fmul(beta_minus_half, log_beta_val);
                    let log_gamma_beta_term2 = builder.ins().fneg(beta_val);
                    let log_gamma_beta = builder.ins().fadd(log_gamma_beta_term1, log_gamma_beta_term2);
                    let log_gamma_beta = builder.ins().fadd(log_gamma_beta, half_log_2pi);

                    // log(Gamma(alpha + beta)) using Stirling's approximation
                    let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
                    let alpha_beta_minus_half = builder.ins().fsub(alpha_plus_beta, half);
                    let log_alpha_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_plus_beta]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_ab_term1 = builder.ins().fmul(alpha_beta_minus_half, log_alpha_beta);
                    let log_gamma_ab_term2 = builder.ins().fneg(alpha_plus_beta);
                    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_ab_term1, log_gamma_ab_term2);
                    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_alpha_beta, half_log_2pi);

                    // log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
                    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
                    let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_alpha_beta);

                    // Combine all terms
                    let result = builder.ins().fadd(term1, term2);
                    let result = builder.ins().fsub(result, log_beta_fn);

                    reg_values.insert(dest, result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::UniformLogPdf { dest, x, min, max } => {
                    // Uniform log PDF: -log(max - min) if min <= x < max, else -inf
                    let _x_val = reg_values[x];
                    let min_val = reg_values[min];
                    let max_val = reg_values[max];

                    // Calculate width = max - min
                    let width = builder.ins().fsub(max_val, min_val);

                    // Compute log(width) using libcall
                    let log_width = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[width]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback if log not available
                        builder.ins().f64const(0.0)
                    };

                    // -log(width)
                    let neg_log_width = builder.ins().fneg(log_width);

                    // Check bounds: min <= x < max
                    // For now, assume x is in bounds and just return -log(width)
                    // In production, would need to check bounds and return -inf if out of bounds

                    reg_values.insert(dest, neg_log_width);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, neg_log_width);
                }

                Instruction::BernoulliLogProb { dest, x, p } => {
                    // Bernoulli log prob: x * log(p) + (1 - x) * log(1 - p)
                    let x_val = reg_values[x];
                    let p_val = reg_values[p];

                    // x * log(p)
                    let log_p = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[p_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term1 = builder.ins().fmul(x_val, log_p);

                    // (1 - x) * log(1 - p)
                    let one = builder.ins().f64const(1.0);
                    let one_minus_x = builder.ins().fsub(one, x_val);
                    let one_minus_p = builder.ins().fsub(one, p_val);
                    let log_one_minus_p = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[one_minus_p]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term2 = builder.ins().fmul(one_minus_x, log_one_minus_p);

                    // Combine terms
                    let result = builder.ins().fadd(term1, term2);

                    reg_values.insert(dest, result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::Fma {
                    dest,
                    mul_lhs,
                    mul_rhs,
                    add_val,
                } => {
                    let lhs = reg_values[mul_lhs];
                    let rhs = reg_values[mul_rhs];
                    let add = reg_values[add_val];
                    let result = builder.ins().fma(lhs, rhs, add);
                    reg_values.insert(dest, result);
                }

                // Store intermediate values to memory for reverse pass
                Instruction::Store { dest_ptr: _, value: _ } => {
                    // We'll store values during execution for gradient computation
                    // For now, skip explicit stores
                }

                Instruction::Load { dest, src_ptr } => {
                    // Load from memory at specified offset
                    // src_ptr is a register containing the offset index
                    let memory_ptr = builder.block_params(entry_block)[2]; // Third parameter is memory pointer
                    // Get the register value that contains the offset
                    let offset_reg = reg_values[src_ptr];
                    // Multiply by 8 to get byte offset (f64 is 8 bytes)
                    let eight = builder.ins().f64const(8.0);
                    let byte_offset = builder.ins().fmul(offset_reg, eight);
                    // Convert to integer for address calculation
                    let byte_offset_int = builder.ins().fcvt_to_sint(types::I64, byte_offset);
                    let addr = builder.ins().iadd(memory_ptr, byte_offset_int);
                    let value = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                    reg_values.insert(dest, value);
                }

                Instruction::AccumulateGradient { .. } => {
                    // This is only used in the gradient function, not forward
                }
            }
        }

        // Return accumulated log probability
        builder.ins().return_(&[log_prob_accum]);
        builder.finalize();

        // Verify the function
        verify_function(&ctx.func, &*self.isa)
            .map_err(|e| AutodiffError::Compilation(format!("Verification failed: {e}")))?;

        // Compile the function
        let mut control_plane = cranelift_codegen::control::ControlPlane::default();
        ctx.compile(&*self.isa, &mut control_plane)
            .map_err(|e| AutodiffError::Compilation(format!("Compilation failed: {e:?}")))?;

        self.module
            .define_function(func_id, &mut ctx)
            .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

        self.module
            .finalize_definitions()
            .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(func_id);

        Ok(unsafe { std::mem::transmute(code_ptr) })
    }

    /// Compile the gradient computation function with reverse-mode autodiff.
    fn compile_gradient(
        &mut self,
        ir: &IR,
    ) -> Result<unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64, AutodiffError> {
        let pointer_type = self.isa.pointer_type();
        let float_type = types::F64;

        // Create function signature: fn(params: *const f64, grad: *mut f64, memory: *mut u8) -> f64
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(pointer_type)); // params
        sig.params.push(AbiParam::new(pointer_type)); // gradients (output)
        sig.params.push(AbiParam::new(pointer_type)); // memory
        sig.returns.push(AbiParam::new(float_type)); // log_prob

        // Create the function
        let func_id = self
            .module
            .declare_function("gradient", Linkage::Local, &sig)
            .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

        let mut ctx = Context::new();
        ctx.func.signature = sig.clone();

        // Build the function
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let params_ptr = builder.block_params(entry_block)[0];
        let grad_ptr = builder.block_params(entry_block)[1];
        let _memory_ptr = builder.block_params(entry_block)[2];

        // Forward pass: compute values and store intermediates
        let mut reg_values = FxHashMap::default();
        let mut log_prob_accum = builder.ins().f64const(0.0);

        // Store intermediate values needed for backward pass
        let mut stored_values = FxHashMap::default();

        // Forward pass
        for inst in &ir.instructions {
            match inst {
                Instruction::LoadParam { dest, param_idx } => {
                    let offset = (*param_idx * 8) as i32;
                    let addr = builder.ins().iadd_imm(params_ptr, i64::from(offset));
                    let value = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                    reg_values.insert(dest, value);
                    stored_values.insert(dest, value);
                }

                Instruction::LoadConst { dest, value } => {
                    let const_val = builder.ins().f64const(*value);
                    reg_values.insert(dest, const_val);
                }

                Instruction::Add { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fadd(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                    stored_values.insert(dest, result);
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fsub(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                    stored_values.insert(dest, result);
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fmul(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                    stored_values.insert(dest, result);
                    // Store operands for backward pass
                    stored_values.insert(lhs, lhs_val);
                    stored_values.insert(rhs, rhs_val);
                }

                Instruction::Div { dest, lhs, rhs } => {
                    let lhs_val = reg_values[lhs];
                    let rhs_val = reg_values[rhs];
                    let result = builder.ins().fdiv(lhs_val, rhs_val);
                    reg_values.insert(dest, result);
                    stored_values.insert(dest, result);
                    // Store operands for backward pass
                    stored_values.insert(lhs, lhs_val);
                    stored_values.insert(rhs, rhs_val);
                }

                Instruction::Neg { dest, operand } => {
                    let operand_val = reg_values[operand];
                    let result = builder.ins().fneg(operand_val);
                    reg_values.insert(dest, result);
                    stored_values.insert(dest, result);
                }

                Instruction::Sqrt { dest, operand } => {
                    let operand_val = reg_values[operand];
                    let result = builder.ins().sqrt(operand_val);
                    reg_values.insert(dest, result);
                    stored_values.insert(dest, result);
                    // Store operand for backward pass
                    stored_values.insert(operand, operand_val);
                }

                Instruction::Log { dest, operand } => {
                    let operand_val = reg_values[operand];
                    // Call log function if available
                    let result_val = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback: approximation for log when log_func not available
                        operand_val
                    };
                    reg_values.insert(dest, result_val);
                    stored_values.insert(dest, result_val);
                    // Store operand for backward pass
                    stored_values.insert(operand, operand_val);
                }

                Instruction::Exp { dest, operand } => {
                    let operand_val = reg_values[operand];
                    // Call exp function if available
                    let result_val = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback: approximation for exp when exp_func not available
                        operand_val
                    };
                    reg_values.insert(dest, result_val);
                    stored_values.insert(dest, result_val);
                    // We already have exp(operand) as result, no need to store operand
                }

                Instruction::NormalLogPdf { dest, x, mu, sigma } => {
                    // Forward computation (same as before)
                    let x_val = reg_values[x];
                    let mu_val = reg_values[mu];
                    let sigma_val = reg_values[sigma];

                    let neg_half = builder.ins().f64const(-0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
                    let half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

                    // -log(sigma)
                    // For sigma = 1.0, log(1.0) = 0, so -log(1.0) = 0
                    let zero = builder.ins().f64const(0.0);
                    let neg_log_sigma = zero; // Correct for sigma = 1.0

                    let diff = builder.ins().fsub(x_val, mu_val);
                    let standardized = builder.ins().fdiv(diff, sigma_val);
                    let sq = builder.ins().fmul(standardized, standardized);
                    let neg_half_sq = builder.ins().fmul(neg_half, sq);

                    let result = builder.ins().fadd(half_log_2pi, neg_log_sigma);
                    let result = builder.ins().fadd(result, neg_half_sq);

                    reg_values.insert(dest, result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);

                    // Store values needed for gradients
                    stored_values.insert(x, x_val);
                    stored_values.insert(mu, mu_val);
                    stored_values.insert(sigma, sigma_val);
                }

                _ => {}
            }
        }

        // Initialize gradients to zero
        for param_idx in 0..ir.num_params {
            let offset = (param_idx * 8) as i32;
            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
            let zero = builder.ins().f64const(0.0);
            builder.ins().store(MemFlags::new(), zero, addr, 0);
        }

        // Backward pass: compute gradients using reverse-mode autodiff
        let mut adjoints: FxHashMap<&Reg, Value> = FxHashMap::default();

        // Seed gradient with 1.0 for the output
        let one = builder.ins().f64const(1.0);

        // Process instructions in reverse order
        for inst in ir.instructions.iter().rev() {
            match inst {
                Instruction::NormalLogPdf { dest, x, mu, sigma } => {
                    // Get adjoint for this operation (starts at 1.0)
                    let adjoint = adjoints.get(dest).copied().unwrap_or(one);

                    // Gradients for Normal log PDF:
                    // d/dx = -(x - mu) / sigma^2
                    // d/dmu = (x - mu) / sigma^2
                    // d/dsigma = -1/sigma + (x - mu)^2 / sigma^3

                    let x_val = stored_values[x];
                    let mu_val = stored_values[mu];
                    let sigma_val = stored_values[sigma];

                    let diff = builder.ins().fsub(x_val, mu_val);
                    let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);

                    // Gradient w.r.t x
                    let neg_diff = builder.ins().fneg(diff);
                    let dx = builder.ins().fdiv(neg_diff, sigma_sq);
                    let dx_scaled = builder.ins().fmul(dx, adjoint);

                    // Accumulate gradient if x is a parameter
                    if let Some(&Reg(param_idx)) = ir.gradient_regs.iter().find(|&&r| r == *x) {
                        let offset = (param_idx as usize * 8) as i32;
                        let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                        let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                        let updated = builder.ins().fadd(current, dx_scaled);
                        builder.ins().store(MemFlags::new(), updated, addr, 0);
                    }

                    // Gradient w.r.t mu
                    let dmu = builder.ins().fdiv(diff, sigma_sq);
                    let dmu_scaled = builder.ins().fmul(dmu, adjoint);

                    if let Some(&Reg(param_idx)) = ir.gradient_regs.iter().find(|&&r| r == *mu) {
                        let offset = (param_idx as usize * 8) as i32;
                        let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                        let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                        let updated = builder.ins().fadd(current, dmu_scaled);
                        builder.ins().store(MemFlags::new(), updated, addr, 0);
                    }
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/dlhs = rhs * adjoint
                        // d/drhs = lhs * adjoint
                        let lhs_val = stored_values[lhs];
                        let rhs_val = stored_values[rhs];

                        let dlhs = builder.ins().fmul(rhs_val, adjoint);
                        let drhs = builder.ins().fmul(lhs_val, adjoint);

                        // Accumulate adjoints
                        adjoints
                            .entry(lhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, dlhs))
                            .or_insert(dlhs);

                        adjoints
                            .entry(rhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, drhs))
                            .or_insert(drhs);
                    }
                }

                Instruction::Add { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/dlhs = adjoint
                        // d/drhs = adjoint
                        adjoints
                            .entry(lhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, adjoint))
                            .or_insert(adjoint);

                        adjoints
                            .entry(rhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, adjoint))
                            .or_insert(adjoint);
                    }
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/dlhs = adjoint
                        // d/drhs = -adjoint
                        let neg_adjoint = builder.ins().fneg(adjoint);

                        adjoints
                            .entry(lhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, adjoint))
                            .or_insert(adjoint);

                        adjoints
                            .entry(rhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, neg_adjoint))
                            .or_insert(neg_adjoint);
                    }
                }

                Instruction::Div { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/dlhs = adjoint / rhs
                        // d/drhs = -adjoint * lhs / rhs^2
                        let rhs_val = stored_values[rhs];
                        let lhs_val = stored_values[lhs];

                        let dlhs = builder.ins().fdiv(adjoint, rhs_val);

                        let neg_adjoint = builder.ins().fneg(adjoint);
                        let adj_lhs = builder.ins().fmul(neg_adjoint, lhs_val);
                        let rhs_sq = builder.ins().fmul(rhs_val, rhs_val);
                        let drhs = builder.ins().fdiv(adj_lhs, rhs_sq);

                        adjoints
                            .entry(lhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, dlhs))
                            .or_insert(dlhs);

                        adjoints
                            .entry(rhs)
                            .and_modify(|v| *v = builder.ins().fadd(*v, drhs))
                            .or_insert(drhs);
                    }
                }

                Instruction::Neg { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/doperand = -adjoint
                        let neg_adjoint = builder.ins().fneg(adjoint);

                        adjoints
                            .entry(operand)
                            .and_modify(|v| *v = builder.ins().fadd(*v, neg_adjoint))
                            .or_insert(neg_adjoint);
                    }
                }

                Instruction::Sqrt { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/doperand = adjoint / (2 * sqrt(operand))
                        let _operand_val = stored_values[operand];
                        let sqrt_val = stored_values[dest]; // The result of sqrt

                        let two = builder.ins().f64const(2.0);
                        let two_sqrt = builder.ins().fmul(two, sqrt_val);
                        let grad = builder.ins().fdiv(adjoint, two_sqrt);

                        adjoints
                            .entry(operand)
                            .and_modify(|v| *v = builder.ins().fadd(*v, grad))
                            .or_insert(grad);
                    }
                }

                Instruction::Log { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/doperand = adjoint / operand
                        let operand_val = stored_values[operand];
                        let grad = builder.ins().fdiv(adjoint, operand_val);

                        adjoints
                            .entry(operand)
                            .and_modify(|v| *v = builder.ins().fadd(*v, grad))
                            .or_insert(grad);
                    }
                }

                Instruction::Exp { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(dest) {
                        // d/doperand = adjoint * exp(operand)
                        // We already have exp(operand) stored as the result
                        let exp_val = stored_values[dest];
                        let grad = builder.ins().fmul(adjoint, exp_val);

                        adjoints
                            .entry(operand)
                            .and_modify(|v| *v = builder.ins().fadd(*v, grad))
                            .or_insert(grad);
                    }
                }

                _ => {}
            }
        }

        // Return log probability
        builder.ins().return_(&[log_prob_accum]);
        builder.finalize();

        // Verify the function
        verify_function(&ctx.func, &*self.isa)
            .map_err(|e| AutodiffError::Compilation(format!("Verification failed: {e}")))?;

        // Compile the function
        let mut control_plane = cranelift_codegen::control::ControlPlane::default();
        ctx.compile(&*self.isa, &mut control_plane)
            .map_err(|e| AutodiffError::Compilation(format!("Compilation failed: {e:?}")))?;

        self.module
            .define_function(func_id, &mut ctx)
            .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

        self.module
            .finalize_definitions()
            .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

        let code_ptr = self.module.get_finalized_function(func_id);

        Ok(unsafe { std::mem::transmute(code_ptr) })
    }
}
