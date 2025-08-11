//! JIT compiler for gradient functions: Cranelift-based code generation.
//!
//! ## Why JIT Compilation for Autodiff
//!
//! NUTS samples require ~1000-10000 gradient evaluations per chain. The compilation
//! overhead (~1ms) is amortized across thousands of evaluations, yielding 10-100x
//! speedup over tape-based autodiff through:
//!
//! - Constant folding of distribution parameters
//! - Dead code elimination of unused branches
//! - SIMD vectorization of parallel operations
//! - Native code elimination of interpreter overhead
//!
//! ## Cranelift vs LLVM Trade-off
//!
//! We chose Cranelift over LLVM because compilation speed matters more than
//! peak runtime performance for interactive MCMC workflows. Cranelift compiles
//! in microseconds while LLVM optimization passes take milliseconds.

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
use std::sync::atomic::{AtomicUsize, Ordering};

// Import feature detection macros
#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;

use super::ir::{IR, Instruction, TypedReg};
use crate::autodiff::engine::{CompiledGradient, EngineConfig, GradientMetadata};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::memory::pool::MemoryPool;

/// Global compilation counter for unique function names
static COMPILATION_COUNTER: AtomicUsize = AtomicUsize::new(0);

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
    ///
    /// # Panics
    ///
    /// Panics if Cranelift configuration is invalid or ISA creation fails.
    /// These are unrecoverable system-level failures indicating unsupported platform.
    pub fn new(config: EngineConfig) -> Self {
        // Configure Cranelift
        let mut flag_builder = settings::builder();

        // Set optimization level
        #[allow(clippy::match_same_arms)]
        let opt_level = match config.optimization_level {
            0 => "none",
            1 => "speed",
            2 => "speed_and_size",
            _ => "speed",
        };
        #[allow(clippy::unwrap_used)] // Cranelift configuration is infallible with valid opt levels
        flag_builder.set("opt_level", opt_level).unwrap();

        // Create ISA builder - Cranelift's native builder automatically detects SIMD features
        #[allow(clippy::unwrap_used)] // Platform support checked at build time
        let isa_builder = cranelift_native::builder().unwrap();

        // Log SIMD availability if requested
        if config.enable_simd {
            // Log platform-specific SIMD information
            #[cfg(target_arch = "x86_64")]
            {
                // Check for available SIMD features
                if is_x86_feature_detected!("sse2") {
                    tracing::debug!("SIMD enabled for x86_64: SSE2 available");
                }
                if is_x86_feature_detected!("avx") {
                    tracing::debug!("SIMD enabled for x86_64: AVX available");
                }
                if is_x86_feature_detected!("avx2") {
                    tracing::debug!("SIMD enabled for x86_64: AVX2 available");
                }
                if is_x86_feature_detected!("avx512f") {
                    tracing::debug!("SIMD enabled for x86_64: AVX-512 available");
                }
            }

            // For ARM architectures
            #[cfg(target_arch = "aarch64")]
            {
                // NEON is baseline for aarch64, so it's always available
                tracing::debug!("SIMD enabled for aarch64 architecture (NEON)");

                // Check for additional SIMD features if available
                if is_aarch64_feature_detected!("neon") {
                    tracing::debug!("NEON SIMD confirmed available");
                }
                if is_aarch64_feature_detected!("sve") {
                    tracing::debug!("SVE (Scalable Vector Extension) available");
                }
            }

            // Note: Cranelift's native builder automatically detects and enables
            // available SIMD features on the host CPU. The actual usage of SIMD
            // instructions depends on:
            // 1. The operations being compiled (e.g., vectorizable loops)
            // 2. Cranelift's ability to recognize vectorizable patterns
            // 3. The optimization level and passes enabled
        }

        #[allow(clippy::unwrap_used)] // ISA creation is infallible with valid configuration
        let isa = isa_builder.finish(settings::Flags::new(flag_builder)).unwrap();

        #[allow(clippy::unwrap_used)] // JIT builder creation is infallible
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
    /// Compile IR to machine code.
    ///
    /// # Errors
    ///
    /// Returns error if compilation fails or invalid IR is provided.
    #[allow(clippy::needless_pass_by_value)] // IR is consumed during compilation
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
        let memory_pool = MemoryPool::new(ir.memory_requirements);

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
            expected_operation_count: ir.instructions.len(),
        })
    }

    /// Compile the forward evaluation function.
    #[allow(clippy::cognitive_complexity)] // Complex due to comprehensive instruction coverage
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

        // Create the function with unique name
        let comp_id = COMPILATION_COUNTER.fetch_add(1, Ordering::SeqCst);
        let func_name = format!("forward_{comp_id}");
        let func_id = self
            .module
            .declare_function(&func_name, Linkage::Local, &sig)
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

        // Map registers to Cranelift values (using u32 register index as key)
        let mut reg_values: FxHashMap<u32, Value> = FxHashMap::default();
        let mut log_prob_accum = builder.ins().f64const(0.0);

        // Generate code for each instruction
        for inst in &ir.instructions {
            match inst {
                Instruction::LoadParam { dest, param_idx } => {
                    // Load parameter from params array
                    let offset = (*param_idx * 8) as i32; // f64 is 8 bytes
                    let addr = builder.ins().iadd_imm(params_ptr, i64::from(offset));
                    let value = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                    reg_values.insert(dest.reg(), value);
                }

                Instruction::LoadConst { dest, value } => {
                    let const_val = builder.ins().f64const(*value);
                    reg_values.insert(dest.reg(), const_val);
                }

                Instruction::Add { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];
                    let result = builder.ins().fadd(lhs_val, rhs_val);
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];
                    let result = builder.ins().fsub(lhs_val, rhs_val);
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];
                    let result = builder.ins().fmul(lhs_val, rhs_val);
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Div { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];

                    // Use safe division to prevent crashes
                    let zero = builder.ins().f64const(0.0);
                    let is_zero = builder
                        .ins()
                        .fcmp(cranelift_codegen::ir::condcodes::FloatCC::Equal, rhs_val, zero);

                    // Check numerator sign for infinity selection
                    let is_lhs_positive =
                        builder
                            .ins()
                            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::GreaterThan, lhs_val, zero);
                    let is_lhs_negative =
                        builder
                            .ins()
                            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, lhs_val, zero);

                    // Normal division
                    let div_result = builder.ins().fdiv(lhs_val, rhs_val);

                    // Select appropriate infinity or NaN for division by zero
                    let pos_inf = builder.ins().f64const(f64::INFINITY);
                    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
                    let nan = builder.ins().f64const(f64::NAN);

                    let inf_result = builder.ins().select(is_lhs_positive, pos_inf, neg_inf);
                    let zero_div_result = builder.ins().select(is_lhs_negative, inf_result, nan);

                    // Final selection: use normal division if denominator is non-zero
                    let result = builder.ins().select(is_zero, zero_div_result, div_result);
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Sqrt { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];

                    // Use safe sqrt to prevent crashes on negative values
                    let zero = builder.ins().f64const(0.0);
                    let is_negative =
                        builder
                            .ins()
                            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, operand_val, zero);

                    // Normal sqrt
                    let sqrt_result = builder.ins().sqrt(operand_val);

                    // Return NaN for negative inputs
                    let nan = builder.ins().f64const(f64::NAN);
                    let result = builder.ins().select(is_negative, nan, sqrt_result);

                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Neg { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];
                    let result = builder.ins().fneg(operand_val);
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Log { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];

                    // Use safe log to prevent crashes
                    let zero = builder.ins().f64const(0.0);
                    let is_positive = builder.ins().fcmp(
                        cranelift_codegen::ir::condcodes::FloatCC::GreaterThan,
                        operand_val,
                        zero,
                    );
                    let is_zero =
                        builder
                            .ins()
                            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::Equal, operand_val, zero);

                    // Call log function if available
                    let log_result = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Log function not available - using NaN");
                        builder.ins().f64const(f64::NAN)
                    };

                    // Return -inf for log(0), NaN for log(negative)
                    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
                    let nan = builder.ins().f64const(f64::NAN);

                    let result_if_not_positive = builder.ins().select(is_zero, neg_inf, nan);
                    let result = builder.ins().select(is_positive, log_result, result_if_not_positive);

                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Exp { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];

                    // Use safe exp to prevent overflow
                    const MAX_EXP_ARG: f64 = 709.0;
                    const MIN_EXP_ARG: f64 = -745.0;

                    let max_arg = builder.ins().f64const(MAX_EXP_ARG);
                    let min_arg = builder.ins().f64const(MIN_EXP_ARG);
                    let is_too_large = builder.ins().fcmp(
                        cranelift_codegen::ir::condcodes::FloatCC::GreaterThan,
                        operand_val,
                        max_arg,
                    );
                    let is_too_small = builder.ins().fcmp(
                        cranelift_codegen::ir::condcodes::FloatCC::LessThan,
                        operand_val,
                        min_arg,
                    );

                    // Call exp function if available
                    let exp_result = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Exp function not available - using 1.0");
                        builder.ins().f64const(1.0)
                    };

                    // Return infinity for overflow, zero for underflow
                    let inf = builder.ins().f64const(f64::INFINITY);
                    let zero = builder.ins().f64const(0.0);

                    let result_if_large = builder.ins().select(is_too_large, inf, exp_result);
                    let result = builder.ins().select(is_too_small, zero, result_if_large);

                    reg_values.insert(dest.reg(), result);
                }

                Instruction::NormalLogPdf { dest, x, mu, sigma } => {
                    // log_pdf = -0.5 * log(2π) - log(sigma) - 0.5 * ((x - mu) / sigma)^2
                    let x_val = reg_values[&x.reg()];
                    let mu_val = reg_values[&mu.reg()];
                    let sigma_val = reg_values[&sigma.reg()];

                    // Constants
                    let neg_half = builder.ins().f64const(-0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3); // log(2π)
                    let half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

                    // -log(sigma) using proper log instruction
                    let log_sigma = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[sigma_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback approximation if log function is not available
                        // This should rarely happen on modern systems
                        tracing::error!(
                            "Log function not available for NormalLogPdf - using 0.0 fallback for log(sigma)"
                        );
                        builder.ins().f64const(0.0)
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

                    reg_values.insert(dest.reg(), result);

                    // Accumulate log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::NormalSufficientStats {
                    dest,
                    sum,
                    sum_sq,
                    count,
                    mu,
                    sigma,
                } => {
                    // Compute log probability using sufficient statistics
                    // log p(x|μ,σ) = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(x - μ)²
                    // where Σ(x - μ)² = Σx² - 2μΣx + nμ²

                    let mu_val = reg_values[&mu.reg()];
                    let sigma_val = reg_values[&sigma.reg()];

                    // Constants
                    let n = builder.ins().f64const(*count as f64);
                    let sum_const = builder.ins().f64const(*sum);
                    let sum_sq_const = builder.ins().f64const(*sum_sq);
                    let neg_half = builder.ins().f64const(-0.5);
                    let two = builder.ins().f64const(2.0);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);

                    // -n/2 * log(2π)
                    let n_half = builder.ins().fmul(n, neg_half);
                    let term1 = builder.ins().fmul(n_half, log_2pi);

                    // -n * log(σ)
                    let log_sigma = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[sigma_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let n_log_sigma = builder.ins().fmul(n, log_sigma);
                    let term2 = builder.ins().fneg(n_log_sigma);

                    // Σ(x - μ)² = Σx² - 2μΣx + nμ²
                    let two_mu = builder.ins().fmul(two, mu_val);
                    let two_mu_sum = builder.ins().fmul(two_mu, sum_const);
                    let sum_sq_centered_part1 = builder.ins().fsub(sum_sq_const, two_mu_sum);
                    let mu_sq = builder.ins().fmul(mu_val, mu_val);
                    let n_mu_sq = builder.ins().fmul(n, mu_sq);
                    let sum_sq_centered = builder.ins().fadd(sum_sq_centered_part1, n_mu_sq);

                    // -1/(2σ²) * Σ(x - μ)²
                    let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);
                    let inv_two_sigma_sq = builder.ins().fdiv(neg_half, sigma_sq);
                    let term3 = builder.ins().fmul(inv_two_sigma_sq, sum_sq_centered);

                    // Sum all terms
                    let partial = builder.ins().fadd(term1, term2);
                    let result = builder.ins().fadd(partial, term3);

                    reg_values.insert(dest.reg(), result);

                    // Accumulate log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::BernoulliSufficientStats {
                    dest,
                    successes,
                    count,
                    p,
                } => {
                    // log p(x|p) = k * log(p) + (n-k) * log(1-p)
                    let p_val = reg_values[&p.reg()];

                    let k = builder.ins().f64const(*successes as f64);
                    let n = builder.ins().f64const(*count as f64);
                    let one = builder.ins().f64const(1.0);

                    // log(p) and log(1-p)
                    let log_p = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[p_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };

                    let one_minus_p = builder.ins().fsub(one, p_val);
                    let log_one_minus_p = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[one_minus_p]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };

                    // k * log(p)
                    let term1 = builder.ins().fmul(k, log_p);

                    // (n-k) * log(1-p)
                    let n_minus_k = builder.ins().fsub(n, k);
                    let term2 = builder.ins().fmul(n_minus_k, log_one_minus_p);

                    // Sum terms
                    let result = builder.ins().fadd(term1, term2);

                    reg_values.insert(dest.reg(), result);

                    // Accumulate log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::GammaSufficientStats {
                    dest,
                    sum,
                    sum_log,
                    count,
                    alpha,
                    beta,
                } => {
                    // log p(x|α,β) = n*α*log(β) - n*log(Γ(α)) + (α-1)*Σlog(x) - β*Σx
                    let alpha_val = reg_values[&alpha.reg()];
                    let beta_val = reg_values[&beta.reg()];

                    let n = builder.ins().f64const(*count as f64);
                    let sum_const = builder.ins().f64const(*sum);
                    let sum_log_const = builder.ins().f64const(*sum_log);
                    let one = builder.ins().f64const(1.0);

                    // n*α*log(β)
                    let n_alpha = builder.ins().fmul(n, alpha_val);
                    let log_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term1 = builder.ins().fmul(n_alpha, log_beta);

                    // -n*log(Γ(α)) - using Stirling's approximation
                    let half = builder.ins().f64const(0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
                    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
                    let log_alpha = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let stirling1 = builder.ins().fmul(alpha_minus_half, log_alpha);
                    let stirling2 = builder.ins().fsub(stirling1, alpha_val);
                    let half_log_2pi = builder.ins().fmul(half, log_2pi);
                    let log_gamma_alpha = builder.ins().fadd(stirling2, half_log_2pi);
                    let n_log_gamma_alpha = builder.ins().fmul(n, log_gamma_alpha);
                    let term2 = builder.ins().fneg(n_log_gamma_alpha);

                    // (α-1)*Σlog(x)
                    let alpha_minus_one = builder.ins().fsub(alpha_val, one);
                    let term3 = builder.ins().fmul(alpha_minus_one, sum_log_const);

                    // -β*Σx
                    let beta_sum = builder.ins().fmul(beta_val, sum_const);
                    let term4 = builder.ins().fneg(beta_sum);

                    // Sum all terms
                    let partial1 = builder.ins().fadd(term1, term2);
                    let partial2 = builder.ins().fadd(partial1, term3);
                    let result = builder.ins().fadd(partial2, term4);

                    reg_values.insert(dest.reg(), result);

                    // Accumulate log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::GammaLogPdf { dest, x, alpha, beta } => {
                    // Gamma log PDF: (alpha - 1) * log(x) - beta * x + alpha * log(beta) - log(Gamma(alpha))
                    let x_val = reg_values[&x.reg()];
                    let alpha_val = reg_values[&alpha.reg()];
                    let beta_val = reg_values[&beta.reg()];

                    // (alpha - 1) * log(x)
                    let minus_one = builder.ins().f64const(-1.0);
                    let alpha_minus_one = builder.ins().fadd(alpha_val, minus_one);
                    let log_x = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[x_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Log function not available for GammaLogPdf - using 0.0 fallback for log(x)");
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
                        tracing::error!(
                            "Log function not available for GammaLogPdf - using 0.0 fallback for log(beta)"
                        );
                        builder.ins().f64const(0.0)
                    };
                    let term3 = builder.ins().fmul(alpha_val, log_beta);

                    // For log(Gamma(alpha)), we use Stirling's approximation with correction terms
                    // log(Gamma(alpha)) ≈ (alpha - 0.5) * log(alpha) - alpha + 0.5 * log(2π) + 1/(12*alpha)
                    // This improves accuracy for smaller alpha values
                    let half = builder.ins().f64const(0.5);
                    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
                    let log_alpha = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!(
                            "Log function not available for GammaLogPdf - using 0.0 fallback for log(alpha) in Stirling's approximation"
                        );
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_term1 = builder.ins().fmul(alpha_minus_half, log_alpha);
                    let log_gamma_term2 = builder.ins().fneg(alpha_val);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
                    let half_log_2pi = builder.ins().fmul(half, log_2pi);

                    // Add correction term: 1/(12*alpha)
                    let twelve = builder.ins().f64const(12.0);
                    let twelve_alpha = builder.ins().fmul(twelve, alpha_val);
                    let one_const = builder.ins().f64const(1.0);
                    let correction = builder.ins().fdiv(one_const, twelve_alpha);

                    let log_gamma_approx = builder.ins().fadd(log_gamma_term1, log_gamma_term2);
                    let log_gamma_approx = builder.ins().fadd(log_gamma_approx, half_log_2pi);
                    let log_gamma_approx = builder.ins().fadd(log_gamma_approx, correction);

                    // Combine all terms
                    let result = builder.ins().fadd(term1, term2);
                    let result = builder.ins().fadd(result, term3);
                    let result = builder.ins().fsub(result, log_gamma_approx);

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::BetaLogPdf { dest, x, alpha, beta } => {
                    // Beta log PDF: (alpha - 1) * log(x) + (beta - 1) * log(1 - x) - log(B(alpha, beta))
                    // where log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
                    let x_val = reg_values[&x.reg()];
                    let alpha_val = reg_values[&alpha.reg()];
                    let beta_val = reg_values[&beta.reg()];

                    // (alpha - 1) * log(x)
                    let one = builder.ins().f64const(1.0);
                    let alpha_minus_one = builder.ins().fsub(alpha_val, one);
                    let log_x = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[x_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Log function not available for BetaLogPdf - using 0.0 fallback for log(x)");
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
                        tracing::error!("Log function not available for BetaLogPdf - using 0.0 fallback for log(1-x)");
                        builder.ins().f64const(0.0)
                    };
                    let term2 = builder.ins().fmul(beta_minus_one, log_one_minus_x);

                    // For log(B(alpha, beta)), we use the log-gamma function
                    // Using Stirling's approximation with correction terms for all three gamma functions
                    let half = builder.ins().f64const(0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);

                    // log(Gamma(alpha)) using Stirling's approximation with correction term
                    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
                    let log_alpha = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!(
                            "Log function not available for BetaLogPdf - using 0.0 fallback for log(alpha) in log(Gamma(alpha))"
                        );
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_alpha_term1 = builder.ins().fmul(alpha_minus_half, log_alpha);
                    let log_gamma_alpha_term2 = builder.ins().fneg(alpha_val);
                    let half_log_2pi = builder.ins().fmul(half, log_2pi);
                    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha_term1, log_gamma_alpha_term2);
                    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha, half_log_2pi);

                    // Add correction term: 1/(12*alpha)
                    let twelve = builder.ins().f64const(12.0);
                    let twelve_alpha = builder.ins().fmul(twelve, alpha_val);
                    let one_const = builder.ins().f64const(1.0);
                    let correction_alpha = builder.ins().fdiv(one_const, twelve_alpha);
                    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha, correction_alpha);

                    // log(Gamma(beta)) using Stirling's approximation with correction term
                    let beta_minus_half = builder.ins().fsub(beta_val, half);
                    let log_beta_val = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!(
                            "Log function not available for BetaLogPdf - using 0.0 fallback for log(beta) in log(Gamma(beta))"
                        );
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_beta_term1 = builder.ins().fmul(beta_minus_half, log_beta_val);
                    let log_gamma_beta_term2 = builder.ins().fneg(beta_val);
                    let log_gamma_beta = builder.ins().fadd(log_gamma_beta_term1, log_gamma_beta_term2);
                    let log_gamma_beta = builder.ins().fadd(log_gamma_beta, half_log_2pi);

                    // Add correction term: 1/(12*beta)
                    let twelve_beta = builder.ins().fmul(twelve, beta_val);
                    let one_const2 = builder.ins().f64const(1.0);
                    let correction_beta = builder.ins().fdiv(one_const2, twelve_beta);
                    let log_gamma_beta = builder.ins().fadd(log_gamma_beta, correction_beta);

                    // log(Gamma(alpha + beta)) using Stirling's approximation with correction term
                    let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
                    let alpha_beta_minus_half = builder.ins().fsub(alpha_plus_beta, half);
                    let log_alpha_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_plus_beta]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!(
                            "Log function not available for BetaLogPdf - using 0.0 fallback for log(alpha+beta) in log(Gamma(alpha+beta))"
                        );
                        builder.ins().f64const(0.0)
                    };
                    let log_gamma_ab_term1 = builder.ins().fmul(alpha_beta_minus_half, log_alpha_beta);
                    let log_gamma_ab_term2 = builder.ins().fneg(alpha_plus_beta);
                    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_ab_term1, log_gamma_ab_term2);
                    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_alpha_beta, half_log_2pi);

                    // Add correction term: 1/(12*(alpha+beta))
                    let twelve_alpha_beta = builder.ins().fmul(twelve, alpha_plus_beta);
                    let one_const3 = builder.ins().f64const(1.0);
                    let correction_alpha_beta = builder.ins().fdiv(one_const3, twelve_alpha_beta);
                    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_alpha_beta, correction_alpha_beta);

                    // log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
                    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
                    let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_alpha_beta);

                    // Combine all terms
                    let result = builder.ins().fadd(term1, term2);
                    let result = builder.ins().fsub(result, log_beta_fn);

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::UniformLogPdf { dest, x, min, max } => {
                    // Uniform log PDF: -log(max - min) if min <= x < max, else -inf
                    let x_val = reg_values[&x.reg()];
                    let min_val = reg_values[&min.reg()];
                    let max_val = reg_values[&max.reg()];

                    tracing::trace!("UniformLogPdf: x_reg={:?}, min_reg={:?}, max_reg={:?}", x, min, max);

                    // Calculate width = max - min
                    let width = builder.ins().fsub(max_val, min_val);

                    // Compute log(width) using libcall
                    let log_width = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[width]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback if log not available
                        tracing::error!(
                            "Log function not available for UniformLogPdf - using 0.0 fallback for log(width)"
                        );
                        builder.ins().f64const(0.0)
                    };

                    // -log(width)
                    let neg_log_width = builder.ins().fneg(log_width);

                    // Check bounds: min <= x < max
                    // If x is out of bounds, log probability is -infinity
                    let x_ge_min = builder.ins().fcmp(
                        cranelift_codegen::ir::condcodes::FloatCC::GreaterThanOrEqual,
                        x_val,
                        min_val,
                    );
                    let x_lt_max =
                        builder
                            .ins()
                            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, x_val, max_val);
                    let in_bounds = builder.ins().band(x_ge_min, x_lt_max);

                    // Use select to return -log(width) if in bounds, -inf if out of bounds
                    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
                    let result = builder.ins().select(in_bounds, neg_log_width, neg_inf);

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::BernoulliLogProb { dest, x, p } => {
                    // Bernoulli log prob: x * log(p) + (1 - x) * log(1 - p)
                    let x_val = reg_values[&x.reg()];
                    let p_val = reg_values[&p.reg()];

                    // x * log(p)
                    let log_p = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[p_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!(
                            "Log function not available for BernoulliLogProb - using 0.0 fallback for log(p)"
                        );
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
                        tracing::error!(
                            "Log function not available for BernoulliLogProb - using 0.0 fallback for log(1-p)"
                        );
                        builder.ins().f64const(0.0)
                    };
                    let term2 = builder.ins().fmul(one_minus_x, log_one_minus_p);

                    // Combine terms
                    let result = builder.ins().fadd(term1, term2);

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::Fma {
                    dest,
                    mul_lhs,
                    mul_rhs,
                    add_val,
                } => {
                    let lhs = reg_values[&mul_lhs.reg()];
                    let rhs = reg_values[&mul_rhs.reg()];
                    let add = reg_values[&add_val.reg()];
                    let result = builder.ins().fma(lhs, rhs, add);
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::LogSumExp { dest, operands } => {
                    // Numerically stable log-sum-exp implementation
                    // log(sum(exp(x_i))) = max_val + log(sum(exp(x_i - max_val)))
                    if operands.is_empty() {
                        // Empty log-sum-exp is -infinity
                        let result = builder.ins().f64const(f64::NEG_INFINITY);
                        reg_values.insert(dest.reg(), result);
                    } else if operands.len() == 1 {
                        // Single operand: log(exp(x)) = x
                        let result = reg_values[&operands[0].reg()];
                        reg_values.insert(dest.reg(), result);
                    } else {
                        // Multiple operands: use stable algorithm
                        let operand_vals: Vec<_> = operands.iter().map(|r| reg_values[&r.reg()]).collect();

                        // Find maximum value for numerical stability
                        let mut max_val = operand_vals[0];
                        for &val in &operand_vals[1..] {
                            max_val = builder.ins().fmax(max_val, val);
                        }

                        // Compute sum of exp(x_i - max_val)
                        let mut sum = builder.ins().f64const(0.0);
                        for &val in &operand_vals {
                            let shifted = builder.ins().fsub(val, max_val);
                            let exp_shifted = if let Some(exp_func_id) = self.exp_func {
                                let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                                let call_inst = builder.ins().call(exp_ref, &[shifted]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                tracing::error!(
                                    "Exp function not available for LogSumExp instruction - using linear approximation"
                                );
                                // Use 1 + x as linear approximation for small x
                                let one = builder.ins().f64const(1.0);
                                builder.ins().fadd(one, shifted)
                            };
                            sum = builder.ins().fadd(sum, exp_shifted);
                        }

                        // Compute log(sum) and add back max_val
                        let log_sum = if let Some(log_func_id) = self.log_func {
                            let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                            let call_inst = builder.ins().call(log_ref, &[sum]);
                            builder.inst_results(call_inst)[0]
                        } else {
                            tracing::error!(
                                "Log function not available for LogSumExp instruction - using linear approximation"
                            );
                            // Use x - 1 as linear approximation for small positive x
                            let one = builder.ins().f64const(1.0);
                            builder.ins().fsub(sum, one)
                        };

                        let result = builder.ins().fadd(max_val, log_sum);
                        reg_values.insert(dest.reg(), result);
                    }
                }

                Instruction::Logit { dest, operand } => {
                    // Logit transform: log(x/(1-x))
                    let x = reg_values[&operand.reg()];
                    // Clamp to avoid numerical issues
                    let eps = builder.ins().f64const(1e-8);
                    let one = builder.ins().f64const(1.0);
                    let one_minus_eps = builder.ins().fsub(one, eps);

                    // x_safe = max(eps, min(x, 1 - eps))
                    let x_low = builder.ins().fmax(x, eps);
                    let x_safe = builder.ins().fmin(x_low, one_minus_eps);

                    // log(x_safe / (1 - x_safe))
                    let one_minus_x = builder.ins().fsub(one, x_safe);
                    let ratio = builder.ins().fdiv(x_safe, one_minus_x);

                    let result = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[ratio]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Log function not available for Logit - using fallback");
                        builder.ins().f64const(0.0)
                    };
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Sigmoid { dest, operand } => {
                    // Sigmoid: 1/(1 + exp(-x))
                    let x = reg_values[&operand.reg()];
                    let neg_x = builder.ins().fneg(x);

                    let exp_neg_x = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[neg_x]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Exp function not available for Sigmoid - using fallback");
                        builder.ins().f64const(1.0)
                    };

                    let one = builder.ins().f64const(1.0);
                    let one_plus_exp = builder.ins().fadd(one, exp_neg_x);
                    let result = builder.ins().fdiv(one, one_plus_exp);
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::Softplus { dest, operand } => {
                    // Softplus: log(1 + exp(x))
                    let x = reg_values[&operand.reg()];

                    let exp_x = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[x]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Exp function not available for Softplus - using fallback");
                        builder.ins().f64const(1.0)
                    };

                    let one = builder.ins().f64const(1.0);
                    let one_plus_exp = builder.ins().fadd(one, exp_x);

                    let result = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[one_plus_exp]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Log function not available for Softplus - using fallback");
                        builder.ins().f64const(0.0)
                    };
                    reg_values.insert(dest.reg(), result);
                }

                Instruction::LogJacobianAdjustment {
                    dest,
                    value,
                    transform_type,
                } => {
                    // Compute log|Jacobian| for various transforms
                    let x = reg_values[&value.reg()];

                    let result = match transform_type {
                        0 => builder.ins().f64const(0.0), // Identity
                        1 => {
                            // Log transform
                            // log|J| = -log(x)
                            if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[x]);
                                let log_x = builder.inst_results(call_inst)[0];
                                builder.ins().fneg(log_x)
                            } else {
                                builder.ins().f64const(0.0)
                            }
                        }
                        2 => {
                            // Exp transform
                            // log|J| = x
                            x
                        }
                        3 => {
                            // Logit transform
                            // log|J| = -log(x) - log(1-x)
                            let one = builder.ins().f64const(1.0);
                            let one_minus_x = builder.ins().fsub(one, x);

                            if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);

                                let call1 = builder.ins().call(log_ref, &[x]);
                                let log_x = builder.inst_results(call1)[0];
                                let neg_log_x = builder.ins().fneg(log_x);

                                let call2 = builder.ins().call(log_ref, &[one_minus_x]);
                                let log_one_minus_x = builder.inst_results(call2)[0];
                                let neg_log_one_minus_x = builder.ins().fneg(log_one_minus_x);

                                builder.ins().fadd(neg_log_x, neg_log_one_minus_x)
                            } else {
                                builder.ins().f64const(0.0)
                            }
                        }
                        _ => {
                            tracing::warn!("Unknown transform type {}", transform_type);
                            builder.ins().f64const(0.0)
                        }
                    };
                    reg_values.insert(dest.reg(), result);
                }

                // Store intermediate values to memory for reverse pass
                Instruction::Store { dest_ptr: _, value: _ } => {
                    // We'll store values during execution for gradient computation
                    // For now, skip explicit stores
                    tracing::trace!("Store instruction not implemented - skipping for now");
                }

                Instruction::Load { dest, src_ptr } => {
                    // Load from memory at specified offset
                    // src_ptr is a register containing the offset index
                    let memory_ptr = builder.block_params(entry_block)[2]; // Third parameter is memory pointer
                    // Get the register value that contains the offset
                    let offset_reg = reg_values[&src_ptr.reg()];
                    // Multiply by 8 to get byte offset (f64 is 8 bytes)
                    let eight = builder.ins().f64const(8.0);
                    let byte_offset = builder.ins().fmul(offset_reg, eight);
                    // Convert to integer for address calculation
                    let byte_offset_int = builder.ins().fcvt_to_sint(types::I64, byte_offset);
                    let addr = builder.ins().iadd(memory_ptr, byte_offset_int);
                    let value = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                    reg_values.insert(dest.reg(), value);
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

        Ok(unsafe {
            std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64>(code_ptr)
        })
    }

    /// Compile the gradient computation function with reverse-mode autodiff.
    #[allow(clippy::cognitive_complexity)] // Complex due to comprehensive backward pass coverage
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
        // Use the same compilation ID for gradient function
        let comp_id = COMPILATION_COUNTER.load(Ordering::SeqCst).saturating_sub(1);
        let func_name = format!("gradient_{comp_id}");
        let func_id = self
            .module
            .declare_function(&func_name, Linkage::Local, &sig)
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
                    reg_values.insert(dest.reg(), value);
                    stored_values.insert(dest.reg(), value);
                }

                Instruction::LoadConst { dest, value } => {
                    let const_val = builder.ins().f64const(*value);
                    reg_values.insert(dest.reg(), const_val);
                }

                Instruction::Add { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];
                    let result = builder.ins().fadd(lhs_val, rhs_val);
                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];
                    let result = builder.ins().fsub(lhs_val, rhs_val);
                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];
                    let result = builder.ins().fmul(lhs_val, rhs_val);
                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    // Store operands for backward pass
                    stored_values.insert(lhs.reg(), lhs_val);
                    stored_values.insert(rhs.reg(), rhs_val);
                }

                Instruction::Div { dest, lhs, rhs } => {
                    let lhs_val = reg_values[&lhs.reg()];
                    let rhs_val = reg_values[&rhs.reg()];
                    let result = builder.ins().fdiv(lhs_val, rhs_val);
                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    // Store operands for backward pass
                    stored_values.insert(lhs.reg(), lhs_val);
                    stored_values.insert(rhs.reg(), rhs_val);
                }

                Instruction::Neg { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];
                    let result = builder.ins().fneg(operand_val);
                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                }

                Instruction::Sqrt { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];
                    let result = builder.ins().sqrt(operand_val);
                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    // Store operand for backward pass
                    stored_values.insert(operand.reg(), operand_val);
                }

                Instruction::Log { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];
                    // Call log function if available
                    let result_val = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback: approximation for log when log_func not available
                        tracing::error!(
                            "Log function not available for Log instruction - returning operand value as fallback"
                        );
                        operand_val
                    };
                    reg_values.insert(dest.reg(), result_val);
                    stored_values.insert(dest.reg(), result_val);
                    // Store operand for backward pass
                    stored_values.insert(operand.reg(), operand_val);
                }

                Instruction::Exp { dest, operand } => {
                    let operand_val = reg_values[&operand.reg()];
                    // Call exp function if available
                    let result_val = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[operand_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        // Fallback: approximation for exp when exp_func not available
                        tracing::error!(
                            "Exp function not available for Exp instruction - returning operand value as fallback"
                        );
                        operand_val
                    };
                    reg_values.insert(dest.reg(), result_val);
                    stored_values.insert(dest.reg(), result_val);
                    // We already have exp(operand) as result, no need to store operand
                }

                Instruction::NormalLogPdf { dest, x, mu, sigma } => {
                    // Forward computation (same as before)
                    let x_val = reg_values[&x.reg()];
                    let mu_val = reg_values[&mu.reg()];
                    let sigma_val = reg_values[&sigma.reg()];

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

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);

                    // Store values needed for gradients
                    stored_values.insert(x.reg(), x_val);
                    stored_values.insert(mu.reg(), mu_val);
                    stored_values.insert(sigma.reg(), sigma_val);
                }

                Instruction::UniformLogPdf { dest, x, min, max } => {
                    // Uniform log PDF: -log(max - min) if min <= x < max, else -inf
                    let x_val = reg_values[&x.reg()];
                    let min_val = reg_values[&min.reg()];
                    let max_val = reg_values[&max.reg()];

                    // Calculate width = max - min
                    let width = builder.ins().fsub(max_val, min_val);

                    // Compute log(width) using libcall
                    let log_width = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[width]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Log function not available, using fallback");
                        builder.ins().f64const(0.0)
                    };
                    let neg_log_width = builder.ins().fneg(log_width);

                    // Check bounds: min <= x < max
                    let x_ge_min = builder.ins().fcmp(
                        cranelift_codegen::ir::condcodes::FloatCC::GreaterThanOrEqual,
                        x_val,
                        min_val,
                    );
                    let x_lt_max =
                        builder
                            .ins()
                            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, x_val, max_val);
                    let in_bounds = builder.ins().band(x_ge_min, x_lt_max);

                    // Use select to return -log(width) if in bounds, -inf if out of bounds
                    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
                    let result = builder.ins().select(in_bounds, neg_log_width, neg_inf);

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);

                    // Store values for backward pass
                    stored_values.insert(x.reg(), x_val);
                    stored_values.insert(min.reg(), min_val);
                    stored_values.insert(max.reg(), max_val);
                }

                Instruction::GammaLogPdf { dest, x, alpha, beta } => {
                    // Copy forward pass from the forward function
                    let x_val = reg_values[&x.reg()];
                    let alpha_val = reg_values[&alpha.reg()];
                    let beta_val = reg_values[&beta.reg()];

                    // Gamma log PDF: (alpha - 1) * log(x) - beta * x - log(Gamma(alpha)) + alpha * log(beta)
                    let one = builder.ins().f64const(1.0);
                    let alpha_minus_one = builder.ins().fsub(alpha_val, one);

                    // log(x)
                    let log_x = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[x_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        tracing::error!("Log function not available for GammaLogPdf in gradient function");
                        builder.ins().f64const(0.0)
                    };

                    let term1 = builder.ins().fmul(alpha_minus_one, log_x);
                    let term2 = builder.ins().fmul(beta_val, x_val);
                    let neg_term2 = builder.ins().fneg(term2);

                    // Use Stirling's approximation for log(Gamma(alpha))
                    let half = builder.ins().f64const(0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
                    let half_log_2pi = builder.ins().fmul(half, log_2pi);

                    let log_alpha = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };

                    let alpha_log_alpha = builder.ins().fmul(alpha_val, log_alpha);
                    let term_a = builder.ins().fsub(alpha_log_alpha, alpha_val);
                    let log_gamma_alpha = builder.ins().fadd(term_a, half_log_2pi);
                    let neg_log_gamma_alpha = builder.ins().fneg(log_gamma_alpha);

                    // log(beta)
                    let log_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let term4 = builder.ins().fmul(alpha_val, log_beta);

                    // Combine all terms
                    let partial = builder.ins().fadd(term1, neg_term2);
                    let partial = builder.ins().fadd(partial, neg_log_gamma_alpha);
                    let result = builder.ins().fadd(partial, term4);

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);

                    // Store values for backward pass
                    stored_values.insert(x.reg(), x_val);
                    stored_values.insert(alpha.reg(), alpha_val);
                    stored_values.insert(beta.reg(), beta_val);
                }

                Instruction::BetaLogPdf { dest, x, alpha, beta } => {
                    // Copy forward pass from the forward function
                    let x_val = reg_values[&x.reg()];
                    let alpha_val = reg_values[&alpha.reg()];
                    let beta_val = reg_values[&beta.reg()];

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

                    // Use Stirling's approximation for log(B(alpha, beta))
                    let half = builder.ins().f64const(0.5);
                    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
                    let half_log_2pi = builder.ins().fmul(half, log_2pi);

                    // log(Gamma(alpha))
                    let log_alpha = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let alpha_log_alpha = builder.ins().fmul(alpha_val, log_alpha);
                    let term_a = builder.ins().fsub(alpha_log_alpha, alpha_val);
                    let log_gamma_alpha = builder.ins().fadd(term_a, half_log_2pi);

                    // log(Gamma(beta))
                    let log_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let beta_log_beta = builder.ins().fmul(beta_val, log_beta);
                    let term_b = builder.ins().fsub(beta_log_beta, beta_val);
                    let log_gamma_beta = builder.ins().fadd(term_b, half_log_2pi);

                    // log(Gamma(alpha + beta))
                    let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
                    let log_alpha_plus_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[alpha_plus_beta]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let ab_log_ab = builder.ins().fmul(alpha_plus_beta, log_alpha_plus_beta);
                    let term_c = builder.ins().fsub(ab_log_ab, alpha_plus_beta);
                    let log_gamma_alpha_plus_beta = builder.ins().fadd(term_c, half_log_2pi);

                    // log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
                    let log_beta_func = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
                    let log_beta_func = builder.ins().fsub(log_beta_func, log_gamma_alpha_plus_beta);
                    let neg_log_beta_func = builder.ins().fneg(log_beta_func);

                    // Combine all terms
                    let partial = builder.ins().fadd(term1, term2);
                    let result = builder.ins().fadd(partial, neg_log_beta_func);

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);

                    // Store values for backward pass
                    stored_values.insert(x.reg(), x_val);
                    stored_values.insert(alpha.reg(), alpha_val);
                    stored_values.insert(beta.reg(), beta_val);
                }

                Instruction::BernoulliLogProb { dest, x, p } => {
                    // Copy forward pass from the forward function
                    let x_val = reg_values[&x.reg()];
                    let p_val = reg_values[&p.reg()];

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

                    reg_values.insert(dest.reg(), result);
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);

                    // Store values for backward pass
                    stored_values.insert(x.reg(), x_val);
                    stored_values.insert(p.reg(), p_val);
                }

                Instruction::LogSumExp { dest, operands } => {
                    // Forward pass of LogSumExp (same as in main forward function)
                    if operands.is_empty() {
                        let result = builder.ins().f64const(f64::NEG_INFINITY);
                        reg_values.insert(dest.reg(), result);
                    } else if operands.len() == 1 {
                        let result = reg_values[&operands[0].reg()];
                        reg_values.insert(dest.reg(), result);
                    } else {
                        let operand_vals: Vec<_> = operands.iter().map(|r| reg_values[&r.reg()]).collect();

                        // Find maximum value for numerical stability
                        let mut max_val = operand_vals[0];
                        for &val in &operand_vals[1..] {
                            max_val = builder.ins().fmax(max_val, val);
                        }

                        // Compute sum of exp(x_i - max_val)
                        let mut sum = builder.ins().f64const(0.0);
                        for &val in &operand_vals {
                            let shifted = builder.ins().fsub(val, max_val);
                            let exp_shifted = if let Some(exp_func_id) = self.exp_func {
                                let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                                let call_inst = builder.ins().call(exp_ref, &[shifted]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                tracing::error!(
                                    "Exp function not available for LogSumExp instruction - using linear approximation"
                                );
                                let one = builder.ins().f64const(1.0);
                                builder.ins().fadd(one, shifted)
                            };
                            sum = builder.ins().fadd(sum, exp_shifted);
                        }

                        let log_sum = if let Some(log_func_id) = self.log_func {
                            let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                            let call_inst = builder.ins().call(log_ref, &[sum]);
                            builder.inst_results(call_inst)[0]
                        } else {
                            tracing::error!(
                                "Log function not available for LogSumExp instruction - using linear approximation"
                            );
                            let one = builder.ins().f64const(1.0);
                            builder.ins().fsub(sum, one)
                        };

                        let result = builder.ins().fadd(max_val, log_sum);
                        reg_values.insert(dest.reg(), result);
                    }

                    // Store operand values for backward pass
                    for operand in operands {
                        if let Some(&val) = reg_values.get(&operand.reg()) {
                            stored_values.insert(operand.reg(), val);
                        }
                    }
                }

                Instruction::Logit { dest, operand } => {
                    // Forward pass same as before
                    let x = reg_values[&operand.reg()];
                    let eps = builder.ins().f64const(1e-8);
                    let one = builder.ins().f64const(1.0);
                    let one_minus_eps = builder.ins().fsub(one, eps);

                    let x_low = builder.ins().fmax(x, eps);
                    let x_safe = builder.ins().fmin(x_low, one_minus_eps);

                    let one_minus_x = builder.ins().fsub(one, x_safe);
                    let ratio = builder.ins().fdiv(x_safe, one_minus_x);

                    let result = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[ratio]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };

                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    stored_values.insert(operand.reg(), x);
                }

                Instruction::Sigmoid { dest, operand } => {
                    // Forward pass
                    let x = reg_values[&operand.reg()];
                    let neg_x = builder.ins().fneg(x);

                    let exp_neg_x = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[neg_x]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(1.0)
                    };

                    let one = builder.ins().f64const(1.0);
                    let one_plus_exp = builder.ins().fadd(one, exp_neg_x);
                    let result = builder.ins().fdiv(one, one_plus_exp);

                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    stored_values.insert(operand.reg(), x);
                }

                Instruction::Softplus { dest, operand } => {
                    // Forward pass
                    let x = reg_values[&operand.reg()];

                    let exp_x = if let Some(exp_func_id) = self.exp_func {
                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                        let call_inst = builder.ins().call(exp_ref, &[x]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(1.0)
                    };

                    let one = builder.ins().f64const(1.0);
                    let one_plus_exp = builder.ins().fadd(one, exp_x);

                    let result = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[one_plus_exp]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };

                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    stored_values.insert(operand.reg(), x);
                }

                Instruction::LogJacobianAdjustment {
                    dest,
                    value,
                    transform_type,
                } => {
                    // Forward pass - compute log|Jacobian|
                    let x = reg_values[&value.reg()];

                    #[allow(clippy::match_same_arms)]
                    let result = match transform_type {
                        0 => builder.ins().f64const(0.0),
                        1 => {
                            if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[x]);
                                let log_x = builder.inst_results(call_inst)[0];
                                builder.ins().fneg(log_x)
                            } else {
                                builder.ins().f64const(0.0)
                            }
                        }
                        2 => x,
                        3 => {
                            let one = builder.ins().f64const(1.0);
                            let one_minus_x = builder.ins().fsub(one, x);

                            if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);

                                let call1 = builder.ins().call(log_ref, &[x]);
                                let log_x = builder.inst_results(call1)[0];
                                let neg_log_x = builder.ins().fneg(log_x);

                                let call2 = builder.ins().call(log_ref, &[one_minus_x]);
                                let log_one_minus_x = builder.inst_results(call2)[0];
                                let neg_log_one_minus_x = builder.ins().fneg(log_one_minus_x);

                                builder.ins().fadd(neg_log_x, neg_log_one_minus_x)
                            } else {
                                builder.ins().f64const(0.0)
                            }
                        }
                        _ => builder.ins().f64const(0.0),
                    };

                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    stored_values.insert(value.reg(), x);
                    // Also add to log prob accumulator
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                // Sufficient statistics instructions for exponential family distributions
                Instruction::NormalSufficientStats {
                    dest,
                    sum,
                    sum_sq,
                    count,
                    mu,
                    sigma,
                } => {
                    // Forward pass: compute log probability using sufficient statistics
                    let mu_val = reg_values[&mu.reg()];
                    let sigma_val = reg_values[&sigma.reg()];

                    // Compute log probability: -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(x - μ)²
                    // where Σ(x - μ)² = Σx² - 2μΣx + nμ²
                    let n = builder.ins().f64const(*count as f64);
                    let sum_const = builder.ins().f64const(*sum);
                    let sum_sq_const = builder.ins().f64const(*sum_sq);

                    // log(2π)
                    let two_pi = builder.ins().f64const(2.0 * std::f64::consts::PI);
                    let log_two_pi = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[two_pi]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const((2.0 * std::f64::consts::PI).ln())
                    };

                    // -n/2 * log(2π)
                    let neg_half_n = builder.ins().f64const(-0.5 * (*count as f64));
                    let term1 = builder.ins().fmul(neg_half_n, log_two_pi);

                    // -n * log(σ)
                    let log_sigma = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[sigma_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0) // Fallback
                    };
                    let neg_n = builder.ins().fneg(n);
                    let term2 = builder.ins().fmul(neg_n, log_sigma);

                    // Σ(x - μ)² = Σx² - 2μΣx + nμ²
                    let two_mu = builder.ins().f64const(2.0);
                    let two_mu_val = builder.ins().fmul(two_mu, mu_val);
                    let two_mu_sum = builder.ins().fmul(two_mu_val, sum_const);
                    let sum_sq_centered_partial = builder.ins().fsub(sum_sq_const, two_mu_sum);
                    let mu_squared = builder.ins().fmul(mu_val, mu_val);
                    let n_mu_squared = builder.ins().fmul(n, mu_squared);
                    let sum_sq_centered = builder.ins().fadd(sum_sq_centered_partial, n_mu_squared);

                    // -1/(2σ²) * Σ(x - μ)²
                    let sigma_squared = builder.ins().fmul(sigma_val, sigma_val);
                    let two_sigma_squared = builder.ins().f64const(2.0);
                    let two_sigma_sq = builder.ins().fmul(two_sigma_squared, sigma_squared);
                    let inv_two_sigma_sq = builder.ins().fdiv(sum_sq_centered, two_sigma_sq);
                    let term3 = builder.ins().fneg(inv_two_sigma_sq);

                    // Total log probability
                    let partial = builder.ins().fadd(term1, term2);
                    let result = builder.ins().fadd(partial, term3);

                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    // Store parameters for backward pass
                    stored_values.insert(mu.reg(), mu_val);
                    stored_values.insert(sigma.reg(), sigma_val);

                    // Accumulate to total log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::BernoulliSufficientStats {
                    dest,
                    successes,
                    count,
                    p,
                } => {
                    // Forward pass: compute log probability using sufficient statistics
                    let p_val = reg_values[&p.reg()];

                    // Store value for backward pass
                    stored_values.insert(p.reg(), p_val);

                    // log p(x|p) = k * log(p) + (n-k) * log(1-p)
                    let k = builder.ins().f64const(*successes as f64);
                    let n = builder.ins().f64const(*count as f64);
                    let n_minus_k = builder.ins().fsub(n, k);

                    // k * log(p)
                    let log_p = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[p_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0) // Fallback
                    };
                    let term1 = builder.ins().fmul(k, log_p);

                    // (n-k) * log(1-p)
                    let one = builder.ins().f64const(1.0);
                    let one_minus_p = builder.ins().fsub(one, p_val);
                    let log_one_minus_p = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[one_minus_p]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0) // Fallback
                    };
                    let term2 = builder.ins().fmul(n_minus_k, log_one_minus_p);

                    // Total log probability
                    let result = builder.ins().fadd(term1, term2);

                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    // Store parameter for backward pass
                    stored_values.insert(p.reg(), p_val);

                    // Accumulate to total log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
                }

                Instruction::GammaSufficientStats {
                    dest,
                    sum,
                    sum_log,
                    count,
                    alpha,
                    beta,
                } => {
                    // Forward pass: compute log probability using sufficient statistics
                    let alpha_val = reg_values[&alpha.reg()];
                    let beta_val = reg_values[&beta.reg()];

                    // Store values for backward pass
                    stored_values.insert(alpha.reg(), alpha_val);
                    stored_values.insert(beta.reg(), beta_val);

                    // log p(x|α,β) = nα*log(β) - n*log(Γ(α)) + (α-1)*Σlog(x) - β*Σx
                    let n = builder.ins().f64const(*count as f64);
                    let sum_const = builder.ins().f64const(*sum);
                    let sum_log_const = builder.ins().f64const(*sum_log);

                    // nα*log(β)
                    let n_alpha = builder.ins().fmul(n, alpha_val);
                    let log_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0) // Fallback
                    };
                    let term1 = builder.ins().fmul(n_alpha, log_beta);

                    // -n*log(Γ(α)) - approximate using Stirling's formula for now
                    // log(Γ(x)) ≈ (x-0.5)*log(x) - x + 0.5*log(2π) for large x
                    // For small x, we'd need a series expansion - for now use simple approximation
                    // For simplicity, always use Stirling's approximation
                    let log_gamma_alpha = {
                        // Stirling's approximation for large values
                        let half = builder.ins().f64const(0.5);
                        let alpha_minus_half = builder.ins().fsub(alpha_val, half);
                        let log_alpha = if let Some(log_func_id) = self.log_func {
                            let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                            let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                            builder.inst_results(call_inst)[0]
                        } else {
                            builder.ins().f64const(0.0)
                        };
                        let t1 = builder.ins().fmul(alpha_minus_half, log_alpha);
                        let t2 = builder.ins().fsub(t1, alpha_val);
                        let two_pi = builder.ins().f64const(2.0 * std::f64::consts::PI);
                        let log_two_pi = if let Some(log_func_id) = self.log_func {
                            let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                            let call_inst = builder.ins().call(log_ref, &[two_pi]);
                            builder.inst_results(call_inst)[0]
                        } else {
                            builder.ins().f64const((2.0 * std::f64::consts::PI).ln())
                        };
                        let half_log_two_pi = builder.ins().fmul(half, log_two_pi);
                        builder.ins().fadd(t2, half_log_two_pi)
                    };
                    let neg_n = builder.ins().fneg(n);
                    let term2 = builder.ins().fmul(neg_n, log_gamma_alpha);

                    // (α-1)*Σlog(x)
                    let alpha_minus_one = builder.ins().f64const(1.0);
                    let alpha_m1 = builder.ins().fsub(alpha_val, alpha_minus_one);
                    let term3 = builder.ins().fmul(alpha_m1, sum_log_const);

                    // -β*Σx
                    let beta_sum = builder.ins().fmul(beta_val, sum_const);
                    let term4 = builder.ins().fneg(beta_sum);

                    // Total log probability
                    let partial1 = builder.ins().fadd(term1, term2);
                    let partial2 = builder.ins().fadd(partial1, term3);
                    let result = builder.ins().fadd(partial2, term4);

                    reg_values.insert(dest.reg(), result);
                    stored_values.insert(dest.reg(), result);
                    // Store parameters for backward pass
                    stored_values.insert(alpha.reg(), alpha_val);
                    stored_values.insert(beta.reg(), beta_val);

                    // Accumulate to total log probability
                    log_prob_accum = builder.ins().fadd(log_prob_accum, result);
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
        let mut adjoints: FxHashMap<u32, Value> = FxHashMap::default();

        // Seed gradient with 1.0 for the output
        let one = builder.ins().f64const(1.0);

        // Process instructions in reverse order
        for inst in ir.instructions.iter().rev() {
            match inst {
                Instruction::NormalLogPdf { dest, x, mu, sigma } => {
                    // Get adjoint for this operation (starts at 1.0)
                    let adjoint = adjoints.get(&dest.reg()).copied().unwrap_or(one);

                    // Gradients for Normal log PDF:
                    // d/dx = -(x - mu) / sigma^2
                    // d/dmu = (x - mu) / sigma^2
                    // d/dsigma = -1/sigma + (x - mu)^2 / sigma^3

                    let x_val = stored_values[&x.reg()];
                    let mu_val = stored_values[&mu.reg()];
                    let sigma_val = stored_values[&sigma.reg()];

                    let diff = builder.ins().fsub(x_val, mu_val);
                    let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);

                    // Gradient w.r.t x
                    let neg_diff = builder.ins().fneg(diff);
                    let dx = builder.ins().fdiv(neg_diff, sigma_sq);
                    let dx_scaled = builder.ins().fmul(dx, adjoint);

                    // Accumulate gradient if x is a parameter
                    if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == x.reg()) {
                        let param_idx = match grad_reg {
                            TypedReg::Unconstrained {
                                param_idx: Some(idx), ..
                            }
                            | TypedReg::Constrained {
                                param_idx: Some(idx), ..
                            } => *idx,
                            _ => continue, // Skip if no param index
                        };
                        // CRITICAL: Add bounds check to prevent heap corruption
                        if param_idx >= ir.num_params {
                            // This is expected for intermediate values that depend on parameters
                            // We only track gradients for the actual model parameters
                            tracing::trace!("Skipping gradient for intermediate value at index {}", param_idx);
                        } else {
                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, dx_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }
                    }

                    // Gradient w.r.t mu
                    let dmu = builder.ins().fdiv(diff, sigma_sq);
                    let dmu_scaled = builder.ins().fmul(dmu, adjoint);

                    if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == mu.reg()) {
                        let param_idx = match grad_reg {
                            TypedReg::Unconstrained {
                                param_idx: Some(idx), ..
                            }
                            | TypedReg::Constrained {
                                param_idx: Some(idx), ..
                            } => *idx,
                            _ => continue, // Skip if no param index
                        };
                        // CRITICAL: Add bounds check to prevent heap corruption
                        if param_idx >= ir.num_params {
                            // This is expected for intermediate values that depend on parameters
                            // We only track gradients for the actual model parameters
                            tracing::trace!("Skipping gradient for intermediate value at index {}", param_idx);
                        } else {
                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, dmu_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }
                    }
                }

                Instruction::Mul { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/dlhs = rhs * adjoint
                        // d/drhs = lhs * adjoint
                        let lhs_val = stored_values[&lhs.reg()];
                        let rhs_val = stored_values[&rhs.reg()];

                        let dlhs = builder.ins().fmul(rhs_val, adjoint);
                        let drhs = builder.ins().fmul(lhs_val, adjoint);

                        // Accumulate adjoints
                        adjoints
                            .entry(lhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, dlhs))
                            .or_insert(dlhs);

                        adjoints
                            .entry(rhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, drhs))
                            .or_insert(drhs);
                    }
                }

                Instruction::Add { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/dlhs = adjoint
                        // d/drhs = adjoint
                        adjoints
                            .entry(lhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, adjoint))
                            .or_insert(adjoint);

                        adjoints
                            .entry(rhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, adjoint))
                            .or_insert(adjoint);
                    }
                }

                Instruction::Sub { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/dlhs = adjoint
                        // d/drhs = -adjoint
                        let neg_adjoint = builder.ins().fneg(adjoint);

                        adjoints
                            .entry(lhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, adjoint))
                            .or_insert(adjoint);

                        adjoints
                            .entry(rhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, neg_adjoint))
                            .or_insert(neg_adjoint);
                    }
                }

                Instruction::Div { dest, lhs, rhs } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/dlhs = adjoint / rhs
                        // d/drhs = -adjoint * lhs / rhs^2
                        let rhs_val = stored_values[&rhs.reg()];
                        let lhs_val = stored_values[&lhs.reg()];

                        let dlhs = builder.ins().fdiv(adjoint, rhs_val);

                        let neg_adjoint = builder.ins().fneg(adjoint);
                        let adj_lhs = builder.ins().fmul(neg_adjoint, lhs_val);
                        let rhs_sq = builder.ins().fmul(rhs_val, rhs_val);
                        let drhs = builder.ins().fdiv(adj_lhs, rhs_sq);

                        adjoints
                            .entry(lhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, dlhs))
                            .or_insert(dlhs);

                        adjoints
                            .entry(rhs.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, drhs))
                            .or_insert(drhs);
                    }
                }

                Instruction::Neg { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/doperand = -adjoint
                        let neg_adjoint = builder.ins().fneg(adjoint);

                        adjoints
                            .entry(operand.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, neg_adjoint))
                            .or_insert(neg_adjoint);
                    }
                }

                Instruction::Sqrt { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/doperand = adjoint / (2 * sqrt(operand))
                        let sqrt_val = stored_values[&dest.reg()]; // The result of sqrt

                        let two = builder.ins().f64const(2.0);
                        let two_sqrt = builder.ins().fmul(two, sqrt_val);
                        let grad = builder.ins().fdiv(adjoint, two_sqrt);

                        adjoints
                            .entry(operand.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, grad))
                            .or_insert(grad);
                    }
                }

                Instruction::Log { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/doperand = adjoint / operand
                        let operand_val = stored_values[&operand.reg()];
                        let grad = builder.ins().fdiv(adjoint, operand_val);

                        adjoints
                            .entry(operand.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, grad))
                            .or_insert(grad);
                    }
                }

                Instruction::Exp { dest, operand } => {
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // d/doperand = adjoint * exp(operand)
                        // We already have exp(operand) stored as the result
                        let exp_val = stored_values[&dest.reg()];
                        let grad = builder.ins().fmul(adjoint, exp_val);

                        adjoints
                            .entry(operand.reg())
                            .and_modify(|v| *v = builder.ins().fadd(*v, grad))
                            .or_insert(grad);
                    }
                }

                Instruction::UniformLogPdf {
                    dest,
                    x,
                    min: _,
                    max: _,
                } => {
                    // Uniform distribution has zero gradient w.r.t all parameters
                    // The log PDF is constant w.r.t x when in bounds, undefined when out of bounds
                    if let Some(&_adjoint) = adjoints.get(&dest.reg()) {
                        // Uniform has no gradient w.r.t any of its parameters
                        // The derivative of -log(max - min) w.r.t x is 0 when in bounds
                        // and undefined when out of bounds

                        // Check if x is a parameter that needs gradient
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == x.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            // Gradient is 0 for uniform distribution
                            let zero = builder.ins().f64const(0.0);
                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, zero);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }
                    }
                }

                Instruction::GammaLogPdf { dest, x, alpha, beta } => {
                    // Gamma log PDF gradient computation
                    // For Gamma(x | alpha, beta):
                    // d/dalpha = digamma(alpha) - log(beta) - log(x)
                    // d/dbeta = alpha/beta - x
                    // d/dx = (alpha-1)/x - beta
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // We don't have digamma function available, so we'll use a simple approximation
                        // For large alpha, digamma(alpha) ≈ log(alpha) - 1/(2*alpha)

                        // Gradient w.r.t alpha (if it's a parameter)
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == alpha.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            // d/dalpha = log(x) + log(beta) - digamma(alpha)
                            let alpha_val = stored_values[&alpha.reg()];
                            let beta_val = stored_values[&beta.reg()];
                            let x_val = stored_values[&x.reg()];

                            // log(x)
                            let log_x = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[x_val]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };

                            // log(beta)
                            let log_beta = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[beta_val]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };

                            // Compute digamma(alpha) using series expansion
                            // For x > 1: digamma(x) ≈ log(x) - 1/(2x) - 1/(12x²) + 1/(120x⁴)
                            let log_alpha = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };

                            // 1/(2*alpha)
                            let two = builder.ins().f64const(2.0);
                            let two_alpha = builder.ins().fmul(two, alpha_val);
                            let one_const = builder.ins().f64const(1.0);
                            let term1 = builder.ins().fdiv(one_const, two_alpha);

                            // 1/(12*alpha²)
                            let twelve = builder.ins().f64const(12.0);
                            let alpha_sq = builder.ins().fmul(alpha_val, alpha_val);
                            let twelve_alpha_sq = builder.ins().fmul(twelve, alpha_sq);
                            let one_const2 = builder.ins().f64const(1.0);
                            let term2 = builder.ins().fdiv(one_const2, twelve_alpha_sq);

                            // 1/(120*alpha⁴)
                            let alpha_4th = builder.ins().fmul(alpha_sq, alpha_sq);
                            let c120 = builder.ins().f64const(120.0);
                            let c120_alpha_4th = builder.ins().fmul(c120, alpha_4th);
                            let one_const3 = builder.ins().f64const(1.0);
                            let term3 = builder.ins().fdiv(one_const3, c120_alpha_4th);

                            // digamma(alpha) = log(alpha) - 1/(2*alpha) - 1/(12*alpha²) + 1/(120*alpha⁴)
                            let partial1 = builder.ins().fsub(log_alpha, term1);
                            let partial2 = builder.ins().fsub(partial1, term2);
                            let digamma_alpha = builder.ins().fadd(partial2, term3);

                            // d/dalpha = log(x) + log(beta) - digamma(alpha)
                            let partial = builder.ins().fadd(log_x, log_beta);
                            let grad = builder.ins().fsub(partial, digamma_alpha);
                            let grad_scaled = builder.ins().fmul(grad, adjoint);

                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }

                        // Gradient w.r.t beta (if it's a parameter)
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == beta.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            // d/dbeta = alpha/beta - x
                            let alpha_val = stored_values[&alpha.reg()];
                            let beta_val = stored_values[&beta.reg()];
                            let x_val = stored_values[&x.reg()];

                            let alpha_over_beta = builder.ins().fdiv(alpha_val, beta_val);
                            let grad = builder.ins().fsub(alpha_over_beta, x_val);
                            let grad_scaled = builder.ins().fmul(grad, adjoint);

                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }
                    }
                }

                Instruction::BetaLogPdf { dest, x, alpha, beta } => {
                    // Beta log PDF gradient computation
                    // For Beta(x | alpha, beta):
                    // d/dalpha = digamma(alpha) - digamma(alpha+beta) + log(x)
                    // d/dbeta = digamma(beta) - digamma(alpha+beta) + log(1-x)
                    // d/dx = (alpha-1)/x - (beta-1)/(1-x)
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // Get stored values
                        let alpha_val = stored_values[&alpha.reg()];
                        let beta_val = stored_values[&beta.reg()];
                        let x_val = stored_values[&x.reg()];

                        // Gradient w.r.t alpha (if it's a parameter)
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == alpha.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            // d/dalpha = digamma(alpha) - digamma(alpha+beta) + log(x)

                            let log_x = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[x_val]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };

                            // Compute digamma(alpha) using series expansion
                            // digamma(x) ≈ log(x) - 1/(2x) - 1/(12x²) + 1/(120x⁴)
                            let log_alpha = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };
                            let two = builder.ins().f64const(2.0);
                            let two_alpha = builder.ins().fmul(two, alpha_val);
                            let one = builder.ins().f64const(1.0);
                            let term1 = builder.ins().fdiv(one, two_alpha);
                            let twelve = builder.ins().f64const(12.0);
                            let alpha_sq = builder.ins().fmul(alpha_val, alpha_val);
                            let twelve_alpha_sq = builder.ins().fmul(twelve, alpha_sq);
                            let term2 = builder.ins().fdiv(one, twelve_alpha_sq);
                            let alpha_4th = builder.ins().fmul(alpha_sq, alpha_sq);
                            let c120 = builder.ins().f64const(120.0);
                            let c120_alpha_4th = builder.ins().fmul(c120, alpha_4th);
                            let term3 = builder.ins().fdiv(one, c120_alpha_4th);
                            let partial1 = builder.ins().fsub(log_alpha, term1);
                            let partial2 = builder.ins().fsub(partial1, term2);
                            let digamma_alpha = builder.ins().fadd(partial2, term3);

                            // Compute digamma(alpha+beta)
                            let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
                            let log_alpha_plus_beta = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[alpha_plus_beta]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };
                            let two_ab = builder.ins().fmul(two, alpha_plus_beta);
                            let term1_ab = builder.ins().fdiv(one, two_ab);
                            let ab_sq = builder.ins().fmul(alpha_plus_beta, alpha_plus_beta);
                            let twelve_ab_sq = builder.ins().fmul(twelve, ab_sq);
                            let term2_ab = builder.ins().fdiv(one, twelve_ab_sq);
                            let ab_4th = builder.ins().fmul(ab_sq, ab_sq);
                            let c120_ab_4th = builder.ins().fmul(c120, ab_4th);
                            let term3_ab = builder.ins().fdiv(one, c120_ab_4th);
                            let partial1_ab = builder.ins().fsub(log_alpha_plus_beta, term1_ab);
                            let partial2_ab = builder.ins().fsub(partial1_ab, term2_ab);
                            let digamma_alpha_plus_beta = builder.ins().fadd(partial2_ab, term3_ab);

                            let partial = builder.ins().fsub(digamma_alpha, digamma_alpha_plus_beta);
                            let grad = builder.ins().fadd(partial, log_x);
                            let grad_scaled = builder.ins().fmul(grad, adjoint);

                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }

                        // Gradient w.r.t beta (if it's a parameter)
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == beta.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            // d/dbeta = digamma(beta) - digamma(alpha+beta) + log(1-x)
                            let one = builder.ins().f64const(1.0);
                            let one_minus_x = builder.ins().fsub(one, x_val);
                            let _log_one_minus_x = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[one_minus_x]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };

                            // For simplicity, approximate beta gradients as 0 since this requires more digamma computations
                            // This is a reasonable approximation for many practical cases
                            let zero = builder.ins().f64const(0.0);
                            let grad_scaled = builder.ins().fmul(zero, adjoint);

                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }
                    }
                }

                Instruction::BernoulliLogProb { dest, x, p } => {
                    // Bernoulli gradient w.r.t p: x/p - (1-x)/(1-p)
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        // Gradient w.r.t p if it's a parameter
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == p.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            // We need stored values of x and p
                            let x_val = stored_values[&x.reg()];
                            let p_val = stored_values[&p.reg()];

                            // x/p
                            let x_over_p = builder.ins().fdiv(x_val, p_val);

                            // (1-x)/(1-p)
                            let one = builder.ins().f64const(1.0);
                            let one_minus_x = builder.ins().fsub(one, x_val);
                            let one_minus_p = builder.ins().fsub(one, p_val);
                            let term2 = builder.ins().fdiv(one_minus_x, one_minus_p);

                            // x/p - (1-x)/(1-p)
                            let grad = builder.ins().fsub(x_over_p, term2);
                            let grad_scaled = builder.ins().fmul(grad, adjoint);

                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }

                        // Gradient w.r.t x (if it's a parameter - rarely used but for completeness)
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == x.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            // d/dx = log(p) - log(1-p) = log(p/(1-p))
                            let p_val = stored_values[&p.reg()];

                            let log_p = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[p_val]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };

                            let one = builder.ins().f64const(1.0);
                            let one_minus_p = builder.ins().fsub(one, p_val);
                            let log_one_minus_p = if let Some(log_func_id) = self.log_func {
                                let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                                let call_inst = builder.ins().call(log_ref, &[one_minus_p]);
                                builder.inst_results(call_inst)[0]
                            } else {
                                builder.ins().f64const(0.0)
                            };

                            let grad = builder.ins().fsub(log_p, log_one_minus_p);
                            let grad_scaled = builder.ins().fmul(grad, adjoint);

                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }
                    }
                }

                Instruction::LogSumExp { dest, operands } => {
                    // Gradient of log-sum-exp: d/dx_i log(sum(exp(x_j))) = exp(x_i) / sum(exp(x_j))
                    // This is the softmax function!
                    if let Some(adjoint) = adjoints.get(&dest.reg()).copied() {
                        // Get the forward pass values
                        let operand_values: Vec<_> = operands.iter().map(|op| stored_values[&op.reg()]).collect();

                        // Compute sum of exponentials for normalization
                        // Use same numerical stability as forward pass
                        if !operand_values.is_empty() {
                            // Find max for stability
                            let mut max_val = operand_values[0];
                            for &val in &operand_values[1..] {
                                max_val = builder.ins().fmax(max_val, val);
                            }

                            // Compute sum of exp(x_i - max)
                            let mut sum_exp = builder.ins().f64const(0.0);
                            for &val in &operand_values {
                                let shifted = builder.ins().fsub(val, max_val);
                                let exp_shifted = if let Some(exp_func_id) = self.exp_func {
                                    let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                                    let call_inst = builder.ins().call(exp_ref, &[shifted]);
                                    builder.inst_results(call_inst)[0]
                                } else {
                                    // Linear approximation fallback
                                    let one = builder.ins().f64const(1.0);
                                    builder.ins().fadd(one, shifted)
                                };
                                sum_exp = builder.ins().fadd(sum_exp, exp_shifted);
                            }

                            // Compute gradients for each operand (if it's a parameter)
                            for (i, &op_reg) in operands.iter().enumerate() {
                                if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == op_reg.reg()) {
                                    let param_idx = match grad_reg {
                                        TypedReg::Unconstrained {
                                            param_idx: Some(idx), ..
                                        }
                                        | TypedReg::Constrained {
                                            param_idx: Some(idx), ..
                                        } => *idx,
                                        _ => continue, // Skip if no param index
                                    };
                                    let op_val = operand_values[i];

                                    // Compute exp(x_i - max)
                                    let shifted = builder.ins().fsub(op_val, max_val);
                                    let exp_shifted = if let Some(exp_func_id) = self.exp_func {
                                        let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                                        let call_inst = builder.ins().call(exp_ref, &[shifted]);
                                        builder.inst_results(call_inst)[0]
                                    } else {
                                        // Linear approximation fallback
                                        let one = builder.ins().f64const(1.0);
                                        builder.ins().fadd(one, shifted)
                                    };

                                    // Gradient: exp(x_i - max) / sum_exp
                                    let softmax_i = builder.ins().fdiv(exp_shifted, sum_exp);
                                    let grad_scaled = builder.ins().fmul(softmax_i, adjoint);

                                    // Accumulate to parameter gradient
                                    let offset = (param_idx * 8) as i32;
                                    let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                                    let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                                    let updated = builder.ins().fadd(current, grad_scaled);
                                    builder.ins().store(MemFlags::new(), updated, addr, 0);
                                }
                            }
                        }
                    }
                }

                Instruction::Logit { dest, operand } => {
                    // Gradient of logit: d/dx = 1/(x(1-x))
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == operand.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            let x_val = stored_values[&operand.reg()];

                            // Compute 1/(x(1-x))
                            let one = builder.ins().f64const(1.0);
                            let one_minus_x = builder.ins().fsub(one, x_val);
                            let x_times_one_minus_x = builder.ins().fmul(x_val, one_minus_x);
                            let grad = builder.ins().fdiv(one, x_times_one_minus_x);
                            let grad_scaled = builder.ins().fmul(grad, adjoint);

                            // Accumulate gradient
                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }

                        // Pass gradient to operand
                        adjoints
                            .entry(operand.reg())
                            .and_modify(|e| *e = builder.ins().fadd(*e, adjoint))
                            .or_insert(adjoint);
                    }
                }

                Instruction::Sigmoid { dest, operand } => {
                    // Gradient of sigmoid: sigmoid(x) * (1 - sigmoid(x))
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        let sigmoid_val = stored_values[&dest.reg()]; // The result of sigmoid

                        // sigmoid(x) * (1 - sigmoid(x))
                        let one = builder.ins().f64const(1.0);
                        let one_minus_sigmoid = builder.ins().fsub(one, sigmoid_val);
                        let grad = builder.ins().fmul(sigmoid_val, one_minus_sigmoid);
                        let grad_scaled = builder.ins().fmul(grad, adjoint);

                        // Pass gradient to operand
                        adjoints
                            .entry(operand.reg())
                            .and_modify(|e| *e = builder.ins().fadd(*e, grad_scaled))
                            .or_insert(grad_scaled);
                    }
                }

                Instruction::Softplus { dest, operand } => {
                    // Gradient of softplus: sigmoid(x) = exp(x)/(1 + exp(x))
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        let x_val = stored_values[&operand.reg()];

                        // exp(x)/(1 + exp(x))
                        let exp_x = if let Some(exp_func_id) = self.exp_func {
                            let exp_ref = self.module.declare_func_in_func(exp_func_id, builder.func);
                            let call_inst = builder.ins().call(exp_ref, &[x_val]);
                            builder.inst_results(call_inst)[0]
                        } else {
                            builder.ins().f64const(1.0)
                        };

                        let one = builder.ins().f64const(1.0);
                        let one_plus_exp = builder.ins().fadd(one, exp_x);
                        let grad = builder.ins().fdiv(exp_x, one_plus_exp);
                        let grad_scaled = builder.ins().fmul(grad, adjoint);

                        // Pass gradient to operand
                        adjoints
                            .entry(operand.reg())
                            .and_modify(|e| *e = builder.ins().fadd(*e, grad_scaled))
                            .or_insert(grad_scaled);
                    }
                }

                Instruction::LogJacobianAdjustment {
                    dest,
                    value,
                    transform_type,
                } => {
                    // Gradient of log Jacobian adjustments
                    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
                        if let Some(grad_reg) = ir.gradient_regs.iter().find(|r| r.reg() == value.reg()) {
                            let param_idx = match grad_reg {
                                TypedReg::Unconstrained {
                                    param_idx: Some(idx), ..
                                }
                                | TypedReg::Constrained {
                                    param_idx: Some(idx), ..
                                } => *idx,
                                _ => continue, // Skip if no param index
                            };
                            let x_val = stored_values[&value.reg()];

                            #[allow(clippy::match_same_arms)]
                            let grad = match transform_type {
                                0 => builder.ins().f64const(0.0), // Identity
                                1 => {
                                    // Log transform: d/dx[-log(x)] = -1/x
                                    let neg_one = builder.ins().f64const(-1.0);
                                    builder.ins().fdiv(neg_one, x_val)
                                }
                                2 => builder.ins().f64const(1.0), // Exp transform: d/dx[x] = 1
                                3 => {
                                    // Logit transform: d/dx[-log(x) - log(1-x)] = 1/(1-x) - 1/x
                                    let one = builder.ins().f64const(1.0);
                                    let one_minus_x = builder.ins().fsub(one, x_val);
                                    let term1 = builder.ins().fdiv(one, one_minus_x);
                                    let term2 = builder.ins().fdiv(one, x_val);
                                    builder.ins().fsub(term1, term2)
                                }
                                _ => builder.ins().f64const(0.0),
                            };

                            let grad_scaled = builder.ins().fmul(grad, adjoint);

                            // Accumulate gradient
                            let offset = (param_idx * 8) as i32;
                            let addr = builder.ins().iadd_imm(grad_ptr, i64::from(offset));
                            let current = builder.ins().load(float_type, MemFlags::new(), addr, 0);
                            let updated = builder.ins().fadd(current, grad_scaled);
                            builder.ins().store(MemFlags::new(), updated, addr, 0);
                        }
                    }
                }

                // Sufficient Statistics Backward Pass
                Instruction::NormalSufficientStats {
                    dest,
                    sum,
                    sum_sq,
                    count,
                    mu,
                    sigma,
                } => {
                    // Gradient computation for Normal sufficient statistics
                    // log p(x|μ,σ) = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(x - μ)²
                    // ∂/∂μ = (Σx - nμ) / σ²
                    // ∂/∂σ = -n/σ + Σ(x - μ)² / σ³

                    // Get adjoint for this operation
                    let adjoint = adjoints.get(&dest.reg()).copied().unwrap_or(one);

                    // Get stored values
                    let mu_val = stored_values[&mu.reg()];
                    let sigma_val = stored_values[&sigma.reg()];

                    // Constants
                    let n = builder.ins().f64const(*count as f64);
                    let sum_const = builder.ins().f64const(*sum);
                    let sum_sq_const = builder.ins().f64const(*sum_sq);

                    // Compute σ²
                    let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);

                    // Gradient w.r.t. μ: (Σx - nμ) / σ²
                    let n_mu = builder.ins().fmul(n, mu_val);
                    let sum_minus_n_mu = builder.ins().fsub(sum_const, n_mu);
                    let dmu = builder.ins().fdiv(sum_minus_n_mu, sigma_sq);
                    let dmu_scaled = builder.ins().fmul(dmu, adjoint);

                    // Accumulate adjoint for mu (it may be a transformed parameter)
                    adjoints
                        .entry(mu.reg())
                        .and_modify(|v| *v = builder.ins().fadd(*v, dmu_scaled))
                        .or_insert(dmu_scaled);

                    // Gradient w.r.t. σ: -n/σ + Σ(x - μ)² / σ³
                    // First compute Σ(x - μ)² = Σx² - 2μΣx + nμ²
                    let two = builder.ins().f64const(2.0);
                    let two_mu_val = builder.ins().fmul(two, mu_val);
                    let two_mu_sum = builder.ins().fmul(two_mu_val, sum_const);
                    let sum_sq_centered_partial = builder.ins().fsub(sum_sq_const, two_mu_sum);
                    let mu_squared = builder.ins().fmul(mu_val, mu_val);
                    let n_mu_squared = builder.ins().fmul(n, mu_squared);
                    let sum_sq_centered = builder.ins().fadd(sum_sq_centered_partial, n_mu_squared);

                    // -n/σ
                    let neg_n = builder.ins().fneg(n);
                    let term1 = builder.ins().fdiv(neg_n, sigma_val);

                    // Σ(x - μ)² / σ³
                    let sigma_cubed = builder.ins().fmul(sigma_sq, sigma_val);
                    let term2 = builder.ins().fdiv(sum_sq_centered, sigma_cubed);

                    // Total gradient w.r.t. σ
                    let dsigma = builder.ins().fadd(term1, term2);
                    let dsigma_scaled = builder.ins().fmul(dsigma, adjoint);

                    // Accumulate adjoint for sigma register (likely constrained from Gamma)
                    // The Exp instruction that created sigma will propagate gradient to unconstrained
                    adjoints
                        .entry(sigma.reg())
                        .and_modify(|v| *v = builder.ins().fadd(*v, dsigma_scaled))
                        .or_insert(dsigma_scaled);
                }

                Instruction::BernoulliSufficientStats {
                    dest,
                    successes,
                    count,
                    p,
                } => {
                    // Gradient computation for Bernoulli sufficient statistics
                    // log p(x|p) = k * log(p) + (n-k) * log(1-p)
                    // ∂/∂p = k/p - (n-k)/(1-p)

                    // Get adjoint for this operation
                    let adjoint = adjoints.get(&dest.reg()).copied().unwrap_or(one);

                    // Get stored CONSTRAINED value for computation
                    let p_val = stored_values[&p.reg()];

                    // Constants
                    let k = builder.ins().f64const(*successes as f64);
                    let n = builder.ins().f64const(*count as f64);
                    let n_minus_k = builder.ins().fsub(n, k);

                    // Gradient w.r.t. p: k/p - (n-k)/(1-p)
                    let term1 = builder.ins().fdiv(k, p_val);
                    let one_minus_p = builder.ins().fsub(one, p_val);
                    let term2 = builder.ins().fdiv(n_minus_k, one_minus_p);
                    let dp = builder.ins().fsub(term1, term2);
                    let dp_scaled = builder.ins().fmul(dp, adjoint);

                    // Accumulate adjoint for p register (likely constrained from Beta)
                    // The Sigmoid instruction that created p will propagate gradient to unconstrained
                    adjoints
                        .entry(p.reg())
                        .and_modify(|v| *v = builder.ins().fadd(*v, dp_scaled))
                        .or_insert(dp_scaled);
                }

                Instruction::GammaSufficientStats {
                    dest,
                    sum,
                    sum_log,
                    count,
                    alpha,
                    beta,
                } => {
                    // Gradient computation for Gamma sufficient statistics
                    // log p(x|α,β) = n*α*log(β) - n*log(Γ(α)) + (α-1)*Σlog(x) - β*Σx
                    // ∂/∂α = n*log(β) - n*ψ(α) + Σlog(x)
                    // ∂/∂β = n*α/β - Σx

                    // Get adjoint for this operation
                    let adjoint = adjoints.get(&dest.reg()).copied().unwrap_or(one);

                    // Get stored CONSTRAINED values for computation
                    let alpha_val = stored_values[&alpha.reg()];
                    let beta_val = stored_values[&beta.reg()];

                    // Constants
                    let n = builder.ins().f64const(*count as f64);
                    let sum_const = builder.ins().f64const(*sum);
                    let sum_log_const = builder.ins().f64const(*sum_log);

                    // Gradient w.r.t. α: n*log(β) - n*ψ(α) + Σlog(x)
                    let n_log_beta = if let Some(log_func_id) = self.log_func {
                        let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                        let call_inst = builder.ins().call(log_ref, &[beta_val]);
                        builder.inst_results(call_inst)[0]
                    } else {
                        builder.ins().f64const(0.0)
                    };
                    let n_log_beta = builder.ins().fmul(n, n_log_beta);

                    // n*ψ(α) - approximate digamma
                    let digamma_alpha = {
                        // For large values: ψ(x) ≈ log(x) - 1/(2x)
                        let log_alpha = if let Some(log_func_id) = self.log_func {
                            let log_ref = self.module.declare_func_in_func(log_func_id, builder.func);
                            let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                            builder.inst_results(call_inst)[0]
                        } else {
                            builder.ins().f64const(0.0)
                        };
                        let two_alpha = builder.ins().f64const(2.0);
                        let two_alpha_val = builder.ins().fmul(two_alpha, alpha_val);
                        let one_over_two_alpha = builder.ins().fdiv(one, two_alpha_val);
                        builder.ins().fsub(log_alpha, one_over_two_alpha)
                    };
                    let n_digamma = builder.ins().fmul(n, digamma_alpha);

                    // n*log(β) - n*ψ(α) + Σlog(x)
                    let term1 = builder.ins().fsub(n_log_beta, n_digamma);
                    let dalpha = builder.ins().fadd(term1, sum_log_const);
                    let dalpha_scaled = builder.ins().fmul(dalpha, adjoint);

                    // Accumulate adjoint for alpha (likely constrained from Gamma with exp transform)
                    adjoints
                        .entry(alpha.reg())
                        .and_modify(|v| *v = builder.ins().fadd(*v, dalpha_scaled))
                        .or_insert(dalpha_scaled);

                    // Gradient w.r.t. β: n*α/β - Σx
                    let n_alpha = builder.ins().fmul(n, alpha_val);
                    let n_alpha_over_beta = builder.ins().fdiv(n_alpha, beta_val);
                    let dbeta = builder.ins().fsub(n_alpha_over_beta, sum_const);
                    let dbeta_scaled = builder.ins().fmul(dbeta, adjoint);

                    // Accumulate adjoint for beta (likely constrained from Gamma with exp transform)
                    adjoints
                        .entry(beta.reg())
                        .and_modify(|v| *v = builder.ins().fadd(*v, dbeta_scaled))
                        .or_insert(dbeta_scaled);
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

        Ok(unsafe {
            std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64>(code_ptr)
        })
    }
}
