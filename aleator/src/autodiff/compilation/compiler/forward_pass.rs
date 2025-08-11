//! Forward pass compilation for gradient functions.
//!
//! This module handles the translation of IR instructions to machine code
//! for computing the forward values. All forward computation logic is
//! contained here to maintain locality and readability.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::cognitive_complexity)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::Context;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Signature, Value, types as ir_types};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::verifier::verify_function;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::types::COMPILATION_COUNTER;
use crate::autodiff::compilation::ir::{IR, Instruction};
use crate::autodiff::error::AutodiffError;

/// Compile the forward evaluation function.
///
/// This function takes the IR and generates machine code that:
/// 1. Loads parameters from the input array
/// 2. Executes all forward computations
/// 3. Stores intermediate values for gradient computation
/// 4. Returns the final log probability
///
/// The forward pass handles all value computations including:
/// - Arithmetic operations (add, sub, mul, div)
/// - Unary functions (exp, log, sqrt, neg)
/// - Transform operations (sigmoid, logit, softplus)
/// - Distribution log PDFs (normal, gamma, beta, uniform, bernoulli)
/// - Sufficient statistics for batch observations
pub fn compile_forward_pass(
    module: &mut JITModule,
    isa: &Arc<dyn TargetIsa>,
    ir: &IR,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
) -> Result<unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64, AutodiffError> {
    let pointer_type = isa.pointer_type();
    let float_type = ir_types::F64;

    // Create function signature: fn(params: *const f64, outputs: *mut f64, memory: *mut u8) -> f64
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(pointer_type)); // params
    sig.params.push(AbiParam::new(pointer_type)); // outputs (unused in forward)
    sig.params.push(AbiParam::new(pointer_type)); // memory
    sig.returns.push(AbiParam::new(float_type)); // log_prob

    // Create the function with unique name
    let comp_id = COMPILATION_COUNTER.fetch_add(1, Ordering::SeqCst);
    let func_name = format!("forward_{comp_id}");
    let func_id = module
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
                let is_zero = builder
                    .ins()
                    .fcmp(cranelift_codegen::ir::condcodes::FloatCC::Equal, operand_val, zero);

                // Call log function if available
                let log_result = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let exp_result = if let Some(exp_func_id) = exp_func {
                    let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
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
                let log_sigma = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[sigma_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    // Fallback approximation if log function is not available
                    // This should rarely happen on modern systems
                    tracing::error!("Log function not available for NormalLogPdf - using 0.0 fallback for log(sigma)");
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
                let log_sigma = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_p = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[p_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };

                let one_minus_p = builder.ins().fsub(one, p_val);
                let log_one_minus_p = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_beta = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_alpha = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_x = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_beta = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[beta_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    tracing::error!("Log function not available for GammaLogPdf - using 0.0 fallback for log(beta)");
                    builder.ins().f64const(0.0)
                };
                let term3 = builder.ins().fmul(alpha_val, log_beta);

                // For log(Gamma(alpha)), we use Stirling's approximation with correction terms
                // log(Gamma(alpha)) ≈ (alpha - 0.5) * log(alpha) - alpha + 0.5 * log(2π) + 1/(12*alpha)
                // This improves accuracy for smaller alpha values
                let half = builder.ins().f64const(0.5);
                let alpha_minus_half = builder.ins().fsub(alpha_val, half);
                let log_alpha = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_x = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_one_minus_x = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_alpha = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_beta_val = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_alpha_beta = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                let log_width = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[width]);
                    builder.inst_results(call_inst)[0]
                } else {
                    // Fallback if log not available
                    tracing::error!("Log function not available for UniformLogPdf - using 0.0 fallback for log(width)");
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
                let x_lt_max = builder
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
                let log_p = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[p_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    tracing::error!("Log function not available for BernoulliLogProb - using 0.0 fallback for log(p)");
                    builder.ins().f64const(0.0)
                };
                let term1 = builder.ins().fmul(x_val, log_p);

                // (1 - x) * log(1 - p)
                let one = builder.ins().f64const(1.0);
                let one_minus_x = builder.ins().fsub(one, x_val);
                let one_minus_p = builder.ins().fsub(one, p_val);
                let log_one_minus_p = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                        let exp_shifted = if let Some(exp_func_id) = exp_func {
                            let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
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
                    let log_sum = if let Some(log_func_id) = log_func {
                        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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

                let result = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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

                let exp_neg_x = if let Some(exp_func_id) = exp_func {
                    let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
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

                let exp_x = if let Some(exp_func_id) = exp_func {
                    let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
                    let call_inst = builder.ins().call(exp_ref, &[x]);
                    builder.inst_results(call_inst)[0]
                } else {
                    tracing::error!("Exp function not available for Softplus - using fallback");
                    builder.ins().f64const(1.0)
                };

                let one = builder.ins().f64const(1.0);
                let one_plus_exp = builder.ins().fadd(one, exp_x);

                let result = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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
                        if let Some(log_func_id) = log_func {
                            let log_ref = module.declare_func_in_func(log_func_id, builder.func);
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

                        if let Some(log_func_id) = log_func {
                            let log_ref = module.declare_func_in_func(log_func_id, builder.func);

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
                let byte_offset_int = builder.ins().fcvt_to_sint(ir_types::I64, byte_offset);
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
    verify_function(&ctx.func, &**isa).map_err(|e| AutodiffError::Compilation(format!("Verification failed: {e}")))?;

    // Compile the function
    let mut control_plane = cranelift_codegen::control::ControlPlane::default();
    ctx.compile(&**isa, &mut control_plane)
        .map_err(|e| AutodiffError::Compilation(format!("Compilation failed: {e:?}")))?;

    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

    module
        .finalize_definitions()
        .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

    let code_ptr = module.get_finalized_function(func_id);

    Ok(unsafe {
        std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64>(code_ptr)
    })
}
