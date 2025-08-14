//! Direct trace-to-Cranelift compiler.
//!
//! This compiler generates machine code directly from trace operations
//! without any intermediate register abstractions. The trace indices
//! are the only source of truth.

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};

use super::config::CompilerConfig;
use super::math::{emit_exp_approx, emit_sigmoid_approx};
use super::optimizations::{OptimizationConfig, optimize_memory_layout};
use super::safe_math::SafetyConfig;
use super::trace::{DirectTrace, TraceOp};
use super::{batch_distributions, distributions};

/// Compiled gradient function.
#[derive(Clone)]
pub struct CompiledGradient {
    /// Function pointer: (`params_ptr`, `grad_ptr`) -> `log_prob`
    gradient_fn: unsafe extern "C" fn(*const f64, *mut f64) -> f64,
    num_params: usize,
}

impl CompiledGradient {
    /// Compute gradient for given parameters.
    ///
    /// # Panics
    /// Panics if params length doesn't match expected number of parameters
    pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(params.len(), self.num_params);

        // Optimize memory layout for cache performance
        let aligned_size = optimize_memory_layout(self.num_params);
        let mut gradients = vec![0.0; aligned_size];
        let log_prob = unsafe { (self.gradient_fn)(params.as_ptr(), gradients.as_mut_ptr()) };
        gradients.truncate(self.num_params);

        (log_prob, gradients)
    }
}

/// Direct compiler that generates Cranelift IR from trace.
pub struct DirectCompiler {
    module: JITModule,
    #[allow(dead_code)] // Config used for optimization flags, may be expanded later
    config: OptimizationConfig,
    #[allow(dead_code)] // Safety config for mathematical operations
    safety_config: SafetyConfig,
}

impl Default for DirectCompiler {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectCompiler {
    /// Create a new compiler with default optimizations.
    pub fn new() -> Self {
        Self::with_config(OptimizationConfig::default())
    }

    /// Create a new compiler with custom safety configuration.
    pub fn with_safety_config(safety_config: SafetyConfig) -> Self {
        Self::with_configs(OptimizationConfig::default(), safety_config)
    }

    /// Create a new compiler with unified configuration.
    ///
    /// # Panics
    /// Panics if host machine is not supported or ISA builder fails
    pub fn with_compiler_config(config: CompilerConfig) -> Self {
        Self::with_configs(config.optimization, config.safety)
    }

    /// Create a new compiler with custom optimization config.
    ///
    /// # Panics
    /// Panics if host machine is not supported or ISA builder fails
    pub fn with_config(config: OptimizationConfig) -> Self {
        Self::with_configs(config, SafetyConfig::default())
    }

    /// Create a new compiler with custom optimization and safety configs.
    ///
    /// # Panics
    /// Panics if host machine is not supported or ISA builder fails
    pub fn with_configs(config: OptimizationConfig, safety_config: SafetyConfig) -> Self {
        let mut flag_builder = settings::builder();
        config.apply_to_flags(&mut flag_builder);

        #[allow(clippy::panic)] // Host platform unsupported is unrecoverable system error
        let isa_builder = cranelift_native::builder().unwrap_or_else(|msg| {
            panic!("host machine is not supported: {msg}");
        });
        #[allow(clippy::unwrap_used)] // ISA build failure is unrecoverable
        let isa = isa_builder.finish(settings::Flags::new(flag_builder)).unwrap();

        let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        let module = JITModule::new(builder);

        Self {
            module,
            config,
            safety_config,
        }
    }

    /// Compile a trace to machine code.
    ///
    /// # Panics
    /// Panics if compilation fails due to internal Cranelift errors
    pub fn compile(&mut self, trace: &DirectTrace) -> CompiledGradient {
        // Create function context
        let mut ctx = self.module.make_context();
        ctx.func
            .signature
            .params
            .push(AbiParam::new(self.module.target_config().pointer_type())); // params
        ctx.func
            .signature
            .params
            .push(AbiParam::new(self.module.target_config().pointer_type())); // gradients
        ctx.func.signature.returns.push(AbiParam::new(types::F64)); // log_prob

        // Build the function
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);
        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        #[allow(clippy::indexing_slicing)] // Block params guaranteed to have exactly 2 elements by construction above
        let params_ptr = builder.block_params(entry_block)[0];
        #[allow(clippy::indexing_slicing)] // Block params guaranteed to have exactly 2 elements by construction above
        let grads_ptr = builder.block_params(entry_block)[1];

        // Map trace indices to Cranelift Values (direct 1:1 mapping)
        let mut trace_values: Vec<Value> = Vec::new();
        let mut log_prob = builder.ins().f64const(0.0);

        // Track transforms for chain rule (indexed by trace index)
        let mut trace_transforms: Vec<Option<String>> = Vec::new();

        // Process each operation
        for op in trace.operations() {
            match op {
                TraceOp::Sample {
                    result_idx, transform, ..
                } => {
                    // Load parameter from array with aligned memory access
                    #[allow(clippy::arithmetic_side_effects)] // Index multiplication by 8 bytes for f64 is safe
                    let offset = builder.ins().iconst(types::I64, (*result_idx as i64) * 8);
                    let addr = builder.ins().iadd(params_ptr, offset);
                    let mut value = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);

                    // Apply transform if needed
                    if let Some(transform_type) = transform {
                        value = match transform_type.as_str() {
                            "exp" => emit_exp_approx(&mut builder, value),
                            "sigmoid" => emit_sigmoid_approx(&mut builder, value),
                            _ => value,
                        };
                    }

                    // Store in trace_values at the correct index
                    while trace_values.len() <= *result_idx {
                        trace_values.push(builder.ins().f64const(0.0));
                    }
                    #[allow(clippy::indexing_slicing)] // Index guaranteed valid by resize loop above
                    {
                        trace_values[*result_idx] = value;
                    }

                    // Track transform for backward pass
                    while trace_transforms.len() <= *result_idx {
                        trace_transforms.push(None);
                    }
                    #[allow(clippy::indexing_slicing)] // Index guaranteed valid by resize loop above
                    #[allow(clippy::assigning_clones)] // Clone is necessary for owned storage
                    {
                        trace_transforms[*result_idx] = transform.clone();
                    }
                }

                TraceOp::Observe {
                    distribution,
                    param_indices,
                    observed,
                    ..
                } => {
                    // Delegate to distribution-specific function
                    match distribution.as_str() {
                        "Normal" => {
                            let log_pdf = distributions::emit_normal_log_pdf_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                *observed,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_pdf);
                        }
                        "Gamma" => {
                            let log_pdf = distributions::emit_gamma_log_pdf_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                *observed,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_pdf);
                        }
                        "Beta" => {
                            let log_pdf = distributions::emit_beta_log_pdf_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                *observed,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_pdf);
                        }
                        "Uniform" => {
                            let log_pdf = distributions::emit_uniform_log_pdf_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                *observed,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_pdf);
                        }
                        "Bernoulli" => {
                            let log_prob_val = distributions::emit_bernoulli_log_prob_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                *observed,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_prob_val);
                        }
                        _ => {} // Add other distributions as needed
                    }
                }

                TraceOp::ObserveBatch {
                    distribution,
                    param_indices,
                    sufficient_stats,
                    ..
                } => {
                    // Delegate to distribution-specific batch function
                    match distribution.as_str() {
                        "Normal" => {
                            let log_pdf = batch_distributions::emit_normal_batch_log_pdf_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                sufficient_stats,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_pdf);
                        }
                        "Gamma" => {
                            let log_pdf = batch_distributions::emit_gamma_batch_log_pdf_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                sufficient_stats,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_pdf);
                        }
                        "Bernoulli" => {
                            let log_prob_val = batch_distributions::emit_bernoulli_batch_log_prob_and_gradient(
                                &mut builder,
                                grads_ptr,
                                param_indices,
                                sufficient_stats,
                                &trace_values,
                                &trace_transforms,
                            );
                            log_prob = builder.ins().fadd(log_prob, log_prob_val);
                        }
                        _ => {} // Add other batch distributions as needed
                    }
                }

                TraceOp::ObserveCategorical {
                    param_indices,
                    observed_category,
                    ..
                } => {
                    let log_prob_val = distributions::emit_categorical_log_prob_and_gradient(
                        &mut builder,
                        grads_ptr,
                        param_indices,
                        *observed_category,
                        &trace_values,
                        &trace_transforms,
                    );
                    log_prob = builder.ins().fadd(log_prob, log_prob_val);
                }

                TraceOp::Constant { value, result_idx } => {
                    // Load constant value
                    let val = builder.ins().f64const(*value);

                    // Ensure trace_values is large enough
                    while trace_values.len() <= *result_idx {
                        trace_values.push(builder.ins().f64const(0.0));
                    }
                    #[allow(clippy::indexing_slicing)] // Index guaranteed valid by resize loop above
                    {
                        trace_values[*result_idx] = val;
                    }

                    // Constants don't need transforms
                    while trace_transforms.len() <= *result_idx {
                        trace_transforms.push(None);
                    }
                }

                _ => {} // Math operations for future
            }
        }

        // Return log probability
        builder.ins().return_(&[log_prob]);
        builder.finalize();

        // Compile to machine code
        #[allow(clippy::unwrap_used)] // Function declaration failure is unrecoverable compilation error
        let id = self
            .module
            .declare_function("gradient", Linkage::Local, &ctx.func.signature)
            .unwrap();
        #[allow(clippy::unwrap_used)] // Function definition failure is unrecoverable compilation error
        self.module.define_function(id, &mut ctx).unwrap();
        self.module.clear_context(&mut ctx);
        #[allow(clippy::unwrap_used)] // Finalization failure is unrecoverable compilation error
        self.module.finalize_definitions().unwrap();

        let code = self.module.get_finalized_function(id);

        CompiledGradient {
            gradient_fn: unsafe {
                std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64, *mut f64) -> f64>(code)
            },
            num_params: trace.num_params(),
        }
    }
}
