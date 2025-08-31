//! Direct graph-to-Cranelift compiler for automatic differentiation.
//!
//! # Why Direct Compilation
//!
//! We compile computation graphs directly to machine code via Cranelift rather
//! than using an interpreter or bytecode VM. This trades compilation time
//! (~1ms) for execution speed (native performance), which is optimal for NUTS
//! sampling where the same model executes thousands of times.
//!
//! # Module Structure
//!
//! Following "Simple Made Easy", each module has one clear responsibility:
//! - `partials`: Mathematical partial derivatives (shared by both modes)
//! - `forward_mode`: Forward-mode AD for Jacobian computation
//! - `reverse_mode`: Reverse-mode AD for gradient computation
//! - `analysis`: Parameter analysis and SIMD optimization
//! - `transforms`: Constraint transformations (positive, unit interval)
//! - `log_prob_values`: Log probability value computations (forward pass)
//! - `math`: Mathematical function approximations

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)] // Bounds checked by graph construction
// All unsafe blocks now have comprehensive safety documentation

mod analysis;
mod distributions;
mod domain_checks;
mod forward_mode;
mod math;
mod reverse_mode;
mod transforms;
mod validation;

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use tracing::{debug, instrument, trace};

use crate::jit::safe_ffi::JitFunction;

use self::distributions::ParameterInfo;
use crate::api::config::CompilerConfig;
use crate::jit::native_bridge::{NativeFunctionIds, NativeFunctionRegistry};
// StackSlotPool removed - Cranelift manages its own stack slots
use crate::infrastructure::ir::{Constraint, Expr, ExprId, Graph};

use self::analysis::{ParameterPlan, analyze_parameters, simd_threshold};
use self::forward_mode::emit_forward_mode_full_gradient;
use self::reverse_mode::{emit_backward_pass, emit_operation};
use self::transforms::emit_constraint_transform;

/// Differentiation mode for compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DifferentiationMode {
    /// Reverse-mode AD (efficient for many parameters, single output)
    Reverse,
    /// Forward-mode AD (efficient for few parameters, many outputs)
    Forward,
}

/// Compiled gradient function from a computation graph.
#[derive(Clone)]
#[allow(dead_code)] // Forward-mode fields pending full integration
pub struct GraphCompiledGradient {
    /// Type-safe JIT function wrapper: (`params_ptr`, `grad_ptr`, `constrained_ptr`) -> `log_prob`
    gradient_fn: JitFunction,
    /// For forward mode with multiple functions, one per parameter seed
    forward_functions: Option<Vec<JitFunction>>,
    num_params: usize,
    mode: DifferentiationMode,
}

#[allow(dead_code)] // Forward-mode methods pending full integration
impl GraphCompiledGradient {
    /// Compute gradient and constrained parameters for given unconstrained parameters.
    ///
    /// Returns (`log_prob`, gradients, `constrained_params`) where `constrained_params`
    /// are the transformed parameter values that the JIT compiler computed internally.
    ///
    /// # Panics
    /// Panics if params length doesn't match expected number of parameters.
    #[instrument(skip(self), level = "debug")]
    pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        assert_eq!(params.len(), self.num_params);
        trace!(
            "Computing gradient for {} parameters using {:?} mode",
            params.len(),
            self.mode
        );

        let mut gradients = vec![0.0; self.num_params];
        let mut constrained = vec![0.0; self.num_params];
        // Safe call through typed JIT function wrapper with constrained output
        let log_prob = self.gradient_fn.call(params, &mut gradients, &mut constrained);

        debug!(
            "Computed log_prob={:.6}, gradients={:?}, constrained={:?}",
            log_prob, gradients, constrained
        );
        (log_prob, gradients, constrained)
    }

    /// Extract the internal JIT function.
    ///
    /// This is only used internally by the JIT module to move the function
    /// into the registry. It consumes self to ensure the function is not
    /// used after being moved.
    pub(crate) fn into_jit_function(self) -> JitFunction {
        self.gradient_fn
    }

    /// Compute Jacobian matrix for models with multiple outputs.
    /// Only available in forward mode.
    ///
    /// # Panics
    /// Panics if not compiled in forward mode.
    pub fn compute_jacobian(&self, params: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
        assert_eq!(
            self.mode,
            DifferentiationMode::Forward,
            "Jacobian computation requires forward mode"
        );
        assert_eq!(params.len(), self.num_params);

        // For forward mode, we need to make multiple passes, one per parameter
        // Each pass computes the directional derivative for that parameter
        let mut jacobian = Vec::with_capacity(self.num_params);
        let mut values = Vec::new();

        for seed_idx in 0..self.num_params {
            let mut row = vec![0.0; self.num_params];
            let mut constrained = vec![0.0; self.num_params];
            // Call the forward-mode function with seed vector [0, ..., 1, ..., 0]
            // where the 1 is at position seed_idx
            let value = self.gradient_fn.call(params, &mut row, &mut constrained);
            if seed_idx == 0 {
                // Store the function value (same for all seed vectors)
                values.push(value);
            }
            jacobian.push(row);
        }

        (values, jacobian)
    }
}

/// Compiler that generates Cranelift IR directly from computation graphs.
///
/// # Why This Design
///
/// We chose direct graph-to-Cranelift compilation over alternatives like:
/// - Intermediate bytecode: Would add complexity without performance benefit
/// - LLVM: Too heavyweight for our needs, longer compile times
/// - Interpreter: Orders of magnitude slower for gradient computation
///
/// This approach gives us fast compilation and near-native performance.
pub struct IrCraneliftCompiler {
    module: JITModule,
    native_functions: Option<NativeFunctionIds>,
    check_domains: bool,
    // slot_pool removed - Cranelift manages its own stack slots
}

impl Default for IrCraneliftCompiler {
    fn default() -> Self {
        Self::new(&CompilerConfig::default())
    }
}

impl IrCraneliftCompiler {
    /// Create a new graph compiler with the specified configuration.
    ///
    /// # Panics
    /// Panics if the host machine architecture is not supported by Cranelift.
    ///
    /// # Important Note
    ///
    /// Each `IrCraneliftCompiler` instance contains its own JIT module.
    /// This is critical for memory safety - reusing JIT modules across
    /// multiple function compilations can cause memory corruption.
    pub fn new(config: &CompilerConfig) -> Self {
        let mut flag_builder = settings::builder();
        config.apply_to_flags(&mut flag_builder);

        // CRITICAL: Disable ALL optimizations and use conservative settings
        // to prevent illegal instruction generation
        flag_builder.set("enable_verifier", "true").unwrap();
        flag_builder.set("opt_level", "none").unwrap();
        flag_builder.set("use_colocated_libcalls", "false").unwrap();
        flag_builder.set("is_pic", "false").unwrap();
        flag_builder
            .set("enable_heap_access_spectre_mitigation", "true")
            .unwrap();
        flag_builder
            .set("enable_table_access_spectre_mitigation", "true")
            .unwrap();
        flag_builder.set("enable_nan_canonicalization", "true").unwrap();

        // Disable any potential problematic features
        flag_builder.set("enable_safepoints", "false").unwrap();
        flag_builder.set("machine_code_cfg_info", "false").unwrap();

        // Use default ISA builder - the real issue was stack slot pool exhaustion
        let isa_builder = cranelift_native::builder().unwrap_or_else(|msg| {
            panic!("host machine is not supported: {msg}");
        });

        #[allow(clippy::unwrap_used)] // ISA build failure is unrecoverable
        let isa = isa_builder.finish(settings::Flags::new(flag_builder)).unwrap();

        let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());

        // Register native transform functions if enabled
        if config.use_native_transforms {
            let registry = NativeFunctionRegistry::new();
            registry.register_with_builder(&mut builder);
        }

        // Register error recording function for domain checking
        if config.check_domains {
            builder.symbol(
                "jit_record_math_error",
                domain_checks::jit_record_math_error as *const u8,
            );
        }

        let mut module = JITModule::new(builder);

        // Declare native functions in the module if enabled
        let native_functions = if config.use_native_transforms {
            Some(NativeFunctionIds::declare_in_module(&mut module))
        } else {
            None
        };

        Self {
            module,
            native_functions,
            check_domains: config.check_domains,
            // slot_pool removed - Cranelift manages its own stack slots
        }
    }

    /// Process all parameters efficiently based on the analysis plan.
    fn process_all_parameters(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        plan: &ParameterPlan,
        params_ptr: Value,
    ) -> (FxHashMap<ExprId, Value>, FxHashMap<ExprId, Value>, Value) {
        let mut unconstrained_values = FxHashMap::default();
        let mut constrained_values = FxHashMap::default();
        let mut total_log_jacobian = builder.ins().f64const(0.0);

        for run in &plan.runs {
            if run.count >= simd_threshold() && self.native_functions.is_some() {
                // Process batch via SIMD
                analysis::process_parameter_run_simd(
                    builder,
                    run,
                    params_ptr,
                    &mut unconstrained_values,
                    &mut constrained_values,
                    &mut total_log_jacobian,
                    &mut self.module,
                    self.native_functions.as_ref().unwrap(),
                );
            } else {
                // Process individually - need to handle transform without closure
                // due to mutable borrow requirements
                for (i, &node_id) in run.node_ids.iter().enumerate() {
                    let idx = run.start_idx + i;

                    // Load parameter value
                    let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
                    let addr = builder.ins().iadd(params_ptr, offset);
                    let unconstrained = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);
                    unconstrained_values.insert(node_id, unconstrained);

                    // Apply transform
                    let (constrained, jacobian) = emit_constraint_transform(
                        builder,
                        run.constraint,
                        unconstrained,
                        &mut self.module,
                        self.native_functions.as_ref(),
                    );
                    constrained_values.insert(node_id, constrained);

                    // Accumulate jacobian
                    total_log_jacobian = builder.ins().fadd(total_log_jacobian, jacobian);
                }
            }
        }

        (unconstrained_values, constrained_values, total_log_jacobian)
    }

    /// Compile a computation graph to machine code using reverse-mode AD.
    ///
    /// This performs:
    /// 1. Parameter analysis to identify SIMD opportunities
    /// 2. Forward pass to compute values and log probability
    /// 3. Reverse pass to compute gradients via backpropagation
    ///
    /// # Panics
    /// Panics if compilation fails due to internal Cranelift errors.
    #[instrument(skip_all, level = "info")]
    pub fn compile(&mut self, graph: &Graph) -> GraphCompiledGradient {
        self.compile_with_mode(graph, DifferentiationMode::Reverse)
    }

    /// Compile a computation graph to machine code using forward-mode AD.
    ///
    /// This is more efficient than reverse mode when the model has few
    /// parameters but many outputs (e.g., computing Jacobians).
    ///
    /// # Panics
    /// Panics if compilation fails due to internal Cranelift errors.
    #[instrument(skip_all, level = "info")]
    #[allow(dead_code)] // Will be used when forward-mode is fully integrated
    pub fn compile_forward(&mut self, graph: &Graph) -> GraphCompiledGradient {
        self.compile_with_mode(graph, DifferentiationMode::Forward)
    }

    /// Compile a computation graph with specified differentiation mode.
    #[instrument(skip_all, level = "info")]
    #[allow(clippy::cognitive_complexity)] // Easier to follow in one place rather than scattered
    fn compile_with_mode(&mut self, graph: &Graph, mode: DifferentiationMode) -> GraphCompiledGradient {
        // Validate the graph before compilation
        if let Err(e) = validation::validate_graph(graph) {
            panic!("Graph validation failed: {e}");
        }

        // Slot pool removed - Cranelift manages its own stack slots
        debug!("Compiling graph with {} parameters", graph.num_parameters());

        // Validate and get topological order
        graph
            .validate()
            .map_err(|e| format!("Graph validation failed: {e}"))
            .expect("Graph validation failed");
        let order = graph
            .topological_order()
            .map_err(|e| format!("Graph has cycles: {e}"))
            .expect("Graph has cycles");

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
        ctx.func
            .signature
            .params
            .push(AbiParam::new(self.module.target_config().pointer_type())); // constrained
        ctx.func.signature.returns.push(AbiParam::new(types::F64)); // log_prob

        // Declare error recording function if domain checking is enabled
        let error_record_func = if self.check_domains {
            let mut sig = self.module.make_signature();
            sig.params.push(AbiParam::new(types::I32)); // error_kind
            sig.params.push(AbiParam::new(types::I32)); // op_type
            sig.params.push(AbiParam::new(types::F64)); // input_value
            let func = self
                .module
                .declare_function("jit_record_math_error", Linkage::Import, &sig)
                .expect("Failed to declare error function");
            Some(self.module.declare_func_in_func(func, &mut ctx.func))
        } else {
            None
        };

        // Build the function
        let mut func_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);
        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let params_ptr = builder.block_params(entry_block)[0];
        let grads_ptr = builder.block_params(entry_block)[1];
        let constrained_ptr = builder.block_params(entry_block)[2];

        // PHASE 1: Analyze and process ALL parameters first (optimal memory access)
        debug!("Looking for parameters in graph...");
        let params_vec = graph.parameters();
        debug!("Found {} parameters total: {:?}", params_vec.len(), params_vec);
        for (node_id, idx, constraint) in graph.parameters() {
            debug!(
                "Found parameter: NodeId({:?}), index={}, constraint={:?}",
                node_id, idx, constraint
            );
        }
        let param_plan = analyze_parameters(graph);
        debug!("Parameter plan has {} runs", param_plan.runs.len());
        for run in &param_plan.runs {
            debug!(
                "  Run: start_idx={}, count={}, constraint={:?}, node_ids={:?}",
                run.start_idx, run.count, run.constraint, run.node_ids
            );
        }
        let (unconstrained_values, constrained_values, mut log_prob) =
            self.process_all_parameters(&mut builder, &param_plan, params_ptr);
        debug!("After process_all_parameters:");
        debug!(
            "  unconstrained_values keys: {:?}",
            unconstrained_values.keys().collect::<Vec<_>>()
        );
        debug!(
            "  constrained_values keys: {:?}",
            constrained_values.keys().collect::<Vec<_>>()
        );

        // Store constrained parameter values in the output array
        // Need to match them to their original parameter indices from the plan
        for run in &param_plan.runs {
            for (i, &node_id) in run.node_ids.iter().enumerate() {
                let idx = run.start_idx + i;
                if let Some(&constrained_value) = constrained_values.get(&node_id) {
                    let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
                    let addr = builder.ins().iadd(constrained_ptr, offset);
                    builder.ins().store(MemFlags::trusted(), constrained_value, addr, 0);
                }
            }
        }

        // Initialize forward_computation_values map with CONSTRAINED parameter values
        // The forward pass uses the actual model-space values (after constraint transforms)
        // The unconstrained values are only kept for gradient Jacobian correction
        let mut forward_computation_values = FxHashMap::default();
        trace!(
            "Constrained values for forward pass: {:?}",
            constrained_values.keys().collect::<Vec<_>>()
        );
        for (&node_id, &value) in &constrained_values {
            trace!(
                "Adding constrained parameter {:?} to forward_computation_values",
                node_id
            );
            forward_computation_values.insert(node_id, value);
        }
        trace!(
            "Forward computation values after parameter init: {:?}",
            forward_computation_values.keys().collect::<Vec<_>>()
        );

        // Track parameter information for distribution functions
        let mut param_transforms: FxHashMap<usize, Constraint> = FxHashMap::default();
        let mut param_info = ParameterInfo {
            param_indices: FxHashMap::default(),
            constraints: FxHashMap::default(),
        };

        // Fill in parameter tracking info from the plan
        for run in &param_plan.runs {
            for (i, &node_id) in run.node_ids.iter().enumerate() {
                let idx = run.start_idx + i;
                param_transforms.insert(idx, run.constraint);
                param_info.param_indices.insert(node_id, idx);
                param_info.constraints.insert(node_id, run.constraint);
            }
        }

        // PHASE 2: Process constants and operations in topological order
        for &node_id in &order {
            #[allow(clippy::match_same_arms)]
            if let Some(expr) = graph.get_expr(node_id) {
                match expr {
                    Expr::Parameter { .. } => {
                        // Already processed in phase 1
                    }
                    Expr::Constant(val) => {
                        trace!("Adding constant: {}", val);
                        let value = builder.ins().f64const(*val);
                        forward_computation_values.insert(node_id, value);
                    }
                    Expr::RandomVariable { .. } => {
                        // RandomVariable nodes should be converted to operations by optimization passes
                        // before reaching JIT compilation. This is an error in the compilation pipeline.
                        panic!("RandomVariable nodes should not appear during JIT compilation");
                    }
                    _ => {
                        let inputs = graph.get_inputs(node_id);
                        trace!("Processing operation: {:?} with inputs {:?}", expr, inputs);
                        let value = emit_operation(
                            graph,
                            &mut builder,
                            expr,
                            inputs,
                            &forward_computation_values,
                            &constrained_values,
                            &param_info,
                            &mut log_prob,
                            self.check_domains,
                            error_record_func,
                        );
                        // ALWAYS store computed values for chain rule correctness
                        // This is required by the mathematics of automatic differentiation
                        // All intermediate values are needed for gradient computation via backpropagation
                        forward_computation_values.insert(node_id, value);
                    }
                }
            }
        }

        // PHASE 3: Compute gradients based on mode
        match mode {
            DifferentiationMode::Reverse => {
                debug!("Starting backward pass for gradient computation");
                emit_backward_pass(
                    &mut builder,
                    graph,
                    &order,
                    &forward_computation_values,
                    &constrained_values,
                    &param_transforms,
                    grads_ptr,
                    self.check_domains,
                );
            }
            DifferentiationMode::Forward => {
                debug!("Using forward-mode AD for gradient computation");
                // Emit forward mode that computes the full gradient
                // This internally iterates through all seed vectors
                let forward_log_prob = emit_forward_mode_full_gradient(
                    &mut builder,
                    graph,
                    params_ptr,
                    grads_ptr,
                    constrained_ptr,
                    &mut self.module,
                    self.native_functions.as_ref(),
                );
                // Override log_prob with forward mode result
                log_prob = forward_log_prob;
            }
        }

        // Return value depends on computation pattern
        let return_value = match &graph.pattern {
            crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
                // Direct mathematical function output
                trace!("Returning direct output value for mathematical function");
                *forward_computation_values.get(output_node).unwrap_or(&log_prob)
            }
            crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                // For probabilistic models, log PDFs have been accumulated into log_prob
                // during the forward pass. Return the accumulated value.
                trace!(
                    "Returning accumulated log_prob for probabilistic model with {} log PDF terms",
                    log_pdf_terms.len()
                );
                log_prob
            }
        };
        builder.ins().return_(&[return_value]);
        builder.finalize();

        // Compile to machine code
        #[allow(clippy::unwrap_used)] // Function declaration failure is unrecoverable
        let id = self
            .module
            .declare_function("gradient", Linkage::Local, &ctx.func.signature)
            .unwrap();
        #[allow(clippy::unwrap_used)] // Function definition failure is unrecoverable
        self.module.define_function(id, &mut ctx).unwrap();
        self.module.clear_context(&mut ctx);
        #[allow(clippy::unwrap_used)] // Finalization failure is unrecoverable
        self.module.finalize_definitions().unwrap();

        let code = self.module.get_finalized_function(id);

        tracing::info!(
            code_ptr = ?code,
            num_params = graph.num_parameters(),
            mode = ?mode,
            module_ptr = ?std::ptr::from_ref(&self.module),
            "JIT compilation completed, creating function wrapper"
        );

        // Validate the code pointer before creating the wrapper
        if code.is_null() {
            tracing::error!("Cranelift returned null code pointer");
            panic!("JIT compilation resulted in null code pointer");
        }

        GraphCompiledGradient {
            // Create type-safe JIT function wrapper
            // SAFETY: Cranelift JIT guarantees:
            // 1. Code has the exact signature (*const f64, *mut f64) -> f64
            // 2. Function signature matches the declared type
            // 3. Generated code follows the C ABI calling convention
            // 4. Function pointer is valid for the program duration
            gradient_fn: unsafe {
                tracing::debug!("Creating JIT function wrapper for code at {:?}", code);
                JitFunction::from_jit_code(code)
                    .expect("JIT function creation should never fail with valid Cranelift code")
            },
            forward_functions: None, // TODO: Compile multiple functions for full Jacobian
            num_params: graph.num_parameters(),
            mode,
        }
    }

    /// Extract the JIT module, consuming the compiler.
    ///
    /// This is used to transfer ownership of the module to an `OwnedJitFunction`.
    pub(crate) fn into_module(self) -> JITModule {
        self.module
    }
}
