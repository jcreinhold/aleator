//! Direct graph-to-Cranelift compiler for automatic differentiation.
//!
//! This compiler generates machine code directly from computation graphs,
//! preserving the dependency structure needed for correct reverse-mode AD.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)] // Bounds checked by graph construction
#![allow(clippy::undocumented_unsafe_blocks)] // JIT compilation is inherently unsafe

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use std::collections::BTreeMap;
use tracing::{debug, instrument, trace};

use super::super::config::CompilerConfig;
use super::super::graphs::graph::ComputationGraph;
use super::super::graphs::nodes::{Constraint, Node, NodeId, OpType};
use super::distributions::{self, ParameterInfo};
use super::math::{
    emit_cos_approx, emit_digamma_approx, emit_exp_approx, emit_log_approx, emit_log_gamma_approx, emit_sigmoid_approx,
    emit_sin_approx, emit_trigamma_approx,
};
use super::native_bridge::{NativeFunctionIds, NativeFunctionRegistry};
use super::stack_slot_pool::StackSlotPool;

/// Compiled gradient function from a computation graph.
#[derive(Clone)]
pub struct GraphCompiledGradient {
    /// Function pointer: (`params_ptr`, `grad_ptr`) -> `log_prob`
    gradient_fn: unsafe extern "C" fn(*const f64, *mut f64) -> f64,
    num_params: usize,
}

impl GraphCompiledGradient {
    /// Compute gradient for given parameters.
    ///
    /// # Panics
    /// Panics if params length doesn't match expected number of parameters.
    #[instrument(skip(self), level = "debug")]
    pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(params.len(), self.num_params);
        trace!("Computing gradient for {} parameters", params.len());

        let mut gradients = vec![0.0; self.num_params];
        let log_prob = unsafe { (self.gradient_fn)(params.as_ptr(), gradients.as_mut_ptr()) };

        debug!("Computed log_prob={:.6}, gradients={:?}", log_prob, gradients);
        (log_prob, gradients)
    }
}

/// Describes a contiguous run of parameters with the same constraint.
#[derive(Debug, Clone)]
struct ParameterRun {
    /// The constraint type for this run
    constraint: Constraint,
    /// Starting parameter index in the input array
    start_idx: usize,
    /// Number of consecutive parameters
    count: usize,
    /// `NodeIds` for value mapping (in parameter index order)
    node_ids: Vec<NodeId>,
}

/// Compile-time plan for processing parameters efficiently.
#[derive(Debug)]
struct ParameterPlan {
    /// Runs of consecutive same-constraint parameters
    runs: Vec<ParameterRun>,
}

/// Compiler that generates Cranelift IR directly from computation graphs.
pub struct CraneliftGraphCompiler {
    module: JITModule,
    native_functions: Option<NativeFunctionIds>,
    slot_pool: StackSlotPool,
}

impl Default for CraneliftGraphCompiler {
    fn default() -> Self {
        Self::new(&CompilerConfig::default())
    }
}

impl CraneliftGraphCompiler {
    /// Create a new graph compiler with the specified configuration.
    ///
    /// # Panics
    /// Panics if the host machine architecture is not supported by Cranelift.
    pub fn new(config: &CompilerConfig) -> Self {
        let mut flag_builder = settings::builder();
        config.apply_to_flags(&mut flag_builder);

        #[allow(clippy::panic)] // Host platform unsupported is unrecoverable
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
            slot_pool: StackSlotPool::new(),
        }
    }

    /// Analyze graph parameters to find optimal processing order.
    ///
    /// We extract all parameter nodes, sort them by index for sequential memory access,
    /// and identify consecutive runs of parameters with the same constraint.
    /// This allows us to use SIMD batch processing for runs that are large enough.
    fn analyze_parameters(graph: &ComputationGraph) -> ParameterPlan {
        // Use BTreeMap to automatically sort by parameter index
        let mut params_by_idx: BTreeMap<usize, (NodeId, Constraint)> = BTreeMap::new();

        // Extract all parameter nodes
        for i in 0..graph.nodes().count() {
            let node_id = NodeId(i);
            if let Some(Node::Parameter { idx, constraint }) = graph.get_node(node_id) {
                params_by_idx.insert(*idx, (node_id, constraint.clone()));
            }
        }

        let total_params = params_by_idx.len();
        let mut runs = Vec::new();

        if total_params == 0 {
            return ParameterPlan { runs };
        }

        // Identify consecutive runs of same-constraint parameters
        let mut current_run: Option<ParameterRun> = None;

        for (idx, (node_id, constraint)) in params_by_idx {
            match &mut current_run {
                Some(run) if run.constraint == constraint && run.start_idx + run.count == idx => {
                    // Extend current run
                    run.count += 1;
                    run.node_ids.push(node_id);
                }
                _ => {
                    // Finish previous run and start new one
                    if let Some(run) = current_run.take() {
                        runs.push(run);
                    }
                    current_run = Some(ParameterRun {
                        constraint,
                        start_idx: idx,
                        count: 1,
                        node_ids: vec![node_id],
                    });
                }
            }
        }

        // Add the last run
        if let Some(run) = current_run {
            runs.push(run);
        }

        debug!(
            "Parameter analysis: {} params in {} runs. Runs: {:?}",
            total_params,
            runs.len(),
            runs.iter().map(|r| (r.constraint.clone(), r.count)).collect::<Vec<_>>()
        );

        ParameterPlan { runs }
    }

    /// Get the minimum batch size for SIMD processing based on platform.
    fn simd_threshold() -> usize {
        #[cfg(target_arch = "aarch64")]
        {
            2
        } // ARM NEON processes 2 f64s
        #[cfg(target_arch = "x86_64")]
        {
            4
        } // AVX2 processes 4 f64s
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            usize::MAX
        } // No SIMD on other platforms
    }

    /// Process a run of parameters with SIMD batch operations.
    fn process_parameter_run_simd(
        &mut self,
        builder: &mut FunctionBuilder,
        run: &ParameterRun,
        params_ptr: Value,
        unconstrained_values: &mut FxHashMap<NodeId, Value>,
        constrained_values: &mut FxHashMap<NodeId, Value>,
        total_log_jacobian: &mut Value,
    ) {
        debug!(
            "Processing SIMD batch: {} {:?} params starting at index {}",
            run.count, run.constraint, run.start_idx
        );

        // Get the batch function IDs
        let funcs = self
            .native_functions
            .as_ref()
            .expect("Native functions required for SIMD");

        // Allocate stack space for outputs (8-byte aligned)
        let output_slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (run.count * 8) as u32,
            3, // 2^3 = 8-byte alignment
        ));

        // Calculate pointer to this run's parameters
        let offset = builder.ins().iconst(types::I64, (run.start_idx * 8) as i64);
        let input_ptr = builder.ins().iadd(params_ptr, offset);
        let output_ptr = builder
            .ins()
            .stack_addr(self.module.target_config().pointer_type(), output_slot, 0);
        let count = builder
            .ins()
            .iconst(self.module.target_config().pointer_type(), run.count as i64);

        // Call appropriate batch function
        let func_id = match run.constraint {
            Constraint::Positive => funcs.exp_batch,
            Constraint::UnitInterval => funcs.sigmoid_batch,
            Constraint::Unconstrained => {
                // No transform needed - just copy values directly
                for (i, &node_id) in run.node_ids.iter().enumerate() {
                    let idx = run.start_idx + i;
                    let offset = builder.ins().iconst(types::I64, (idx * 8) as i64);
                    let addr = builder.ins().iadd(params_ptr, offset);
                    let value = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);
                    unconstrained_values.insert(node_id, value);
                    constrained_values.insert(node_id, value);
                }
                return;
            }
        };

        let func_ref = self.module.declare_func_in_func(func_id, builder.func);
        builder.ins().call(func_ref, &[input_ptr, output_ptr, count]);

        // Load results and compute jacobians
        for (i, &node_id) in run.node_ids.iter().enumerate() {
            // Load unconstrained value
            let idx = run.start_idx + i;
            let input_offset = builder.ins().iconst(types::I64, (idx * 8) as i64);
            let input_addr = builder.ins().iadd(params_ptr, input_offset);
            let unconstrained = builder.ins().load(types::F64, MemFlags::trusted(), input_addr, 0);
            unconstrained_values.insert(node_id, unconstrained);

            // Load transformed value
            let output_offset = builder.ins().iconst(types::I64, (i * 8) as i64);
            let output_addr = builder.ins().iadd(output_ptr, output_offset);
            let constrained = builder.ins().load(types::F64, MemFlags::trusted(), output_addr, 0);
            constrained_values.insert(node_id, constrained);

            // Compute jacobian
            let jacobian = match run.constraint {
                Constraint::Positive => unconstrained, // log|exp'(x)| = x
                Constraint::UnitInterval => {
                    // log|sigmoid'(x)| = log(y) + log(1-y)
                    let one = builder.ins().f64const(1.0);
                    let one_minus_y = builder.ins().fsub(one, constrained);
                    let log_y = emit_log_approx(builder, constrained);
                    let log_one_minus_y = emit_log_approx(builder, one_minus_y);
                    builder.ins().fadd(log_y, log_one_minus_y)
                }
                Constraint::Unconstrained => builder.ins().f64const(0.0),
            };

            *total_log_jacobian = builder.ins().fadd(*total_log_jacobian, jacobian);
        }
    }

    /// Process a run of parameters with scalar operations.
    fn process_parameter_run_scalar(
        &mut self,
        builder: &mut FunctionBuilder,
        run: &ParameterRun,
        params_ptr: Value,
        unconstrained_values: &mut FxHashMap<NodeId, Value>,
        constrained_values: &mut FxHashMap<NodeId, Value>,
        total_log_jacobian: &mut Value,
    ) {
        for (i, &node_id) in run.node_ids.iter().enumerate() {
            let idx = run.start_idx + i;

            // Load parameter value
            let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
            let addr = builder.ins().iadd(params_ptr, offset);
            let unconstrained = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);
            unconstrained_values.insert(node_id, unconstrained);

            // Apply transform
            let (constrained, jacobian) = self.emit_constraint_transform(builder, &run.constraint, unconstrained);
            constrained_values.insert(node_id, constrained);

            // Accumulate jacobian
            *total_log_jacobian = builder.ins().fadd(*total_log_jacobian, jacobian);
        }
    }

    /// Process all parameters efficiently based on the analysis plan.
    fn process_all_parameters(
        &mut self,
        builder: &mut FunctionBuilder,
        plan: &ParameterPlan,
        params_ptr: Value,
    ) -> (FxHashMap<NodeId, Value>, FxHashMap<NodeId, Value>, Value) {
        let mut unconstrained_values = FxHashMap::default();
        let mut constrained_values = FxHashMap::default();
        let mut total_log_jacobian = builder.ins().f64const(0.0);

        for run in &plan.runs {
            if run.count >= Self::simd_threshold() && self.native_functions.is_some() {
                // Process batch via SIMD
                self.process_parameter_run_simd(
                    builder,
                    run,
                    params_ptr,
                    &mut unconstrained_values,
                    &mut constrained_values,
                    &mut total_log_jacobian,
                );
            } else {
                // Process individually
                self.process_parameter_run_scalar(
                    builder,
                    run,
                    params_ptr,
                    &mut unconstrained_values,
                    &mut constrained_values,
                    &mut total_log_jacobian,
                );
            }
        }

        (unconstrained_values, constrained_values, total_log_jacobian)
    }

    /// Compile a computation graph to machine code.
    ///
    /// This performs:
    /// 1. Forward pass to compute values and log probability
    /// 2. Reverse pass to compute gradients via backpropagation
    ///
    /// # Panics
    /// Panics if compilation fails due to internal Cranelift errors.
    #[instrument(skip_all, level = "info")]
    pub fn compile(&mut self, graph: &ComputationGraph) -> GraphCompiledGradient {
        // Clear slot pool for fresh compilation
        self.slot_pool.clear();
        debug!("Compiling graph with {} parameters", graph.num_parameters());

        // Validate and get topological order
        graph.validate().expect("Graph validation failed");
        let order = graph.topological_order().expect("Graph has cycles");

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

        let params_ptr = builder.block_params(entry_block)[0];
        let grads_ptr = builder.block_params(entry_block)[1];

        // PHASE 1: Analyze and process ALL parameters first (optimal memory access)
        let param_plan = Self::analyze_parameters(graph);
        let (unconstrained_values, constrained_values, mut log_prob) =
            self.process_all_parameters(&mut builder, &param_plan, params_ptr);

        // Initialize node_values map and populate with parameter values
        // Operations need unconstrained values for correct gradient computation
        let mut node_values = FxHashMap::default();
        for (&node_id, &value) in &unconstrained_values {
            node_values.insert(node_id, value);
        }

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
                param_transforms.insert(idx, run.constraint.clone());
                param_info.param_indices.insert(node_id, idx);
                param_info.constraints.insert(node_id, run.constraint.clone());
            }
        }

        // PHASE 2: Process constants and operations in topological order
        for &node_id in &order {
            #[allow(clippy::match_same_arms)]
            match graph.get_node(node_id) {
                Some(Node::Parameter { .. }) => {
                    // Already processed in phase 1
                }
                Some(Node::Constant(val)) => {
                    trace!("Adding constant: {}", val);
                    let value = builder.ins().f64const(*val);
                    node_values.insert(node_id, value);
                }
                Some(Node::Operation { op, inputs }) => {
                    trace!("Processing operation: {:?}", op);
                    let value = Self::emit_operation(
                        graph,
                        &mut builder,
                        op,
                        inputs,
                        &node_values,
                        &constrained_values,
                        &param_info,
                        &mut log_prob,
                    );
                    if !matches!(
                        op,
                        OpType::NormalLogPdf { .. }
                            | OpType::GammaLogPdf { .. }
                            | OpType::BetaLogPdf { .. }
                            | OpType::BernoulliLogPmf { .. }
                            | OpType::UniformLogPdf { .. }
                    ) {
                        // Only store value for non-observation operations
                        node_values.insert(node_id, value);
                    }
                }
                None => {}
            }
        }

        debug!("Starting backward pass for gradient computation");

        // PHASE 3: Backward pass - compute gradients via backpropagation
        Self::emit_backward_pass(
            &mut builder,
            graph,
            &order,
            &node_values,
            &constrained_values,
            &param_transforms,
            grads_ptr,
        );

        // Return log probability
        trace!("Returning final log_prob value");
        builder.ins().return_(&[log_prob]);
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

        GraphCompiledGradient {
            gradient_fn: unsafe {
                std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64, *mut f64) -> f64>(code)
            },
            num_params: graph.num_parameters(),
        }
    }

    /// Emit constraint transform using native functions or IR.
    ///
    /// This method decides whether to use native transform functions (fast)
    /// or generate IR instructions (debuggable) based on configuration.
    fn emit_constraint_transform(
        &mut self,
        builder: &mut FunctionBuilder,
        constraint: &Constraint,
        unconstrained: Value,
    ) -> (Value, Value) {
        // Use native transforms if configured and available
        if self.native_functions.is_some() {
            // Get the function IDs without borrowing self
            let (exp_jac_id, sigmoid_jac_id) = {
                let funcs = self.native_functions.as_ref().unwrap();
                (funcs.exp_with_jacobian, funcs.sigmoid_with_jacobian)
            };

            match constraint {
                Constraint::Positive => {
                    // Get pooled stack slots for outputs
                    let (slot_value, slot_jacobian) = self.slot_pool.acquire_pair(builder);

                    // Get stack addresses
                    let addr_value =
                        builder
                            .ins()
                            .stack_addr(self.module.target_config().pointer_type(), slot_value, 0);
                    let addr_jacobian =
                        builder
                            .ins()
                            .stack_addr(self.module.target_config().pointer_type(), slot_jacobian, 0);

                    // Call native exp_with_jacobian
                    let func_ref = self.module.declare_func_in_func(exp_jac_id, builder.func);
                    builder
                        .ins()
                        .call(func_ref, &[unconstrained, addr_value, addr_jacobian]);

                    // Load results from stack
                    let value = builder.ins().load(types::F64, MemFlags::trusted(), addr_value, 0);
                    let jacobian = builder.ins().load(types::F64, MemFlags::trusted(), addr_jacobian, 0);

                    (value, jacobian)
                }
                Constraint::UnitInterval => {
                    // Get pooled stack slots for outputs
                    let (slot_value, slot_jacobian) = self.slot_pool.acquire_pair(builder);

                    // Get stack addresses
                    let addr_value =
                        builder
                            .ins()
                            .stack_addr(self.module.target_config().pointer_type(), slot_value, 0);
                    let addr_jacobian =
                        builder
                            .ins()
                            .stack_addr(self.module.target_config().pointer_type(), slot_jacobian, 0);

                    // Call native sigmoid_with_jacobian
                    let func_ref = self.module.declare_func_in_func(sigmoid_jac_id, builder.func);
                    builder
                        .ins()
                        .call(func_ref, &[unconstrained, addr_value, addr_jacobian]);

                    // Load results from stack
                    let value = builder.ins().load(types::F64, MemFlags::trusted(), addr_value, 0);
                    let jacobian = builder.ins().load(types::F64, MemFlags::trusted(), addr_jacobian, 0);

                    (value, jacobian)
                }
                Constraint::Unconstrained => {
                    // No transform needed
                    let zero = builder.ins().f64const(0.0);
                    (unconstrained, zero)
                }
            }
        } else {
            // Fall back to IR generation (original implementation)
            match constraint {
                Constraint::Positive => {
                    let transformed = emit_exp_approx(builder, unconstrained);
                    (transformed, unconstrained) // log_jacobian = x
                }
                Constraint::UnitInterval => {
                    let transformed = emit_sigmoid_approx(builder, unconstrained);
                    let one = builder.ins().f64const(1.0);
                    let one_minus_y = builder.ins().fsub(one, transformed);
                    let log_y = emit_log_approx(builder, transformed);
                    let log_one_minus_y = emit_log_approx(builder, one_minus_y);
                    let log_jacobian = builder.ins().fadd(log_y, log_one_minus_y);
                    (transformed, log_jacobian)
                }
                Constraint::Unconstrained => {
                    let zero = builder.ins().f64const(0.0);
                    (unconstrained, zero)
                }
            }
        }
    }

    /// Emit IR for an operation node.
    fn emit_operation(
        _graph: &ComputationGraph,
        builder: &mut FunctionBuilder,
        op: &OpType,
        inputs: &[NodeId],
        node_values: &FxHashMap<NodeId, Value>,
        constrained_values: &FxHashMap<NodeId, Value>,
        param_info: &ParameterInfo,
        log_prob: &mut Value,
    ) -> Value {
        // Get input values
        let input_vals: Vec<Value> = inputs
            .iter()
            .map(|&id| *node_values.get(&id).expect("Input must be computed"))
            .collect();

        match op {
            // Unary operations
            OpType::Neg => builder.ins().fneg(input_vals[0]),
            OpType::Exp => emit_exp_approx(builder, input_vals[0]),
            OpType::Log => emit_log_approx(builder, input_vals[0]),
            OpType::Sqrt => builder.ins().sqrt(input_vals[0]),
            OpType::Inv => {
                let one = builder.ins().f64const(1.0);
                builder.ins().fdiv(one, input_vals[0])
            }
            OpType::Sin => emit_sin_approx(builder, input_vals[0]),
            OpType::Cos => emit_cos_approx(builder, input_vals[0]),
            OpType::LogGamma => emit_log_gamma_approx(builder, input_vals[0]),
            OpType::Abs => {
                // Absolute value: max(x, -x)
                let neg_x = builder.ins().fneg(input_vals[0]);
                builder.ins().fmax(input_vals[0], neg_x)
            }
            OpType::Exp2 => {
                // 2^x = exp(x * ln(2))
                let ln2 = builder.ins().f64const(2.0_f64.ln());
                let x_ln2 = builder.ins().fmul(input_vals[0], ln2);
                emit_exp_approx(builder, x_ln2)
            }
            OpType::ExpM1 => {
                // exp(x) - 1 - for now, just use exp(x) - 1
                let exp_x = emit_exp_approx(builder, input_vals[0]);
                let one = builder.ins().f64const(1.0);
                builder.ins().fsub(exp_x, one)
            }
            OpType::Log2 => {
                // log₂(x) = log(x) / log(2)
                let log_x = emit_log_approx(builder, input_vals[0]);
                let log2 = builder.ins().f64const(2.0_f64.ln());
                builder.ins().fdiv(log_x, log2)
            }
            OpType::Log10 => {
                // log₁₀(x) = log(x) / log(10)
                let log_x = emit_log_approx(builder, input_vals[0]);
                let log10 = builder.ins().f64const(10.0_f64.ln());
                builder.ins().fdiv(log_x, log10)
            }
            OpType::Ln1p => {
                // ln(1 + x) - for now, use log(1 + x)
                let one = builder.ins().f64const(1.0);
                let one_plus_x = builder.ins().fadd(one, input_vals[0]);
                emit_log_approx(builder, one_plus_x)
            }
            OpType::Cbrt => {
                // x^(1/3) = sign(x) * |x|^(1/3)
                // For now, use pow(abs(x), 1/3) * sign(x)
                let neg_x = builder.ins().fneg(input_vals[0]);
                let abs_x = builder.ins().fmax(input_vals[0], neg_x);
                let third = builder.ins().f64const(1.0 / 3.0);
                // Use exp(log(x) * y) for x^y
                let log_abs = emit_log_approx(builder, abs_x);
                let log_pow = builder.ins().fmul(log_abs, third);
                let pow_result = emit_exp_approx(builder, log_pow);
                // Restore sign
                let zero = builder.ins().f64const(0.0);
                let is_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[0], zero);
                let neg_result = builder.ins().fneg(pow_result);
                builder.ins().select(is_neg, neg_result, pow_result)
            }
            OpType::Signum => {
                // signum(x) = if x > 0 { 1 } else if x < 0 { -1 } else { 0 }
                let zero = builder.ins().f64const(0.0);
                let one = builder.ins().f64const(1.0);
                let neg_one = builder.ins().f64const(-1.0);
                let is_pos = builder.ins().fcmp(FloatCC::GreaterThan, input_vals[0], zero);
                let is_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[0], zero);
                let pos_val = builder.ins().select(is_pos, one, zero);
                builder.ins().select(is_neg, neg_one, pos_val)
            }
            OpType::Tan => {
                // tan(x) = sin(x) / cos(x)
                let sin_x = emit_sin_approx(builder, input_vals[0]);
                let cos_x = emit_cos_approx(builder, input_vals[0]);
                builder.ins().fdiv(sin_x, cos_x)
            }
            OpType::Floor => builder.ins().floor(input_vals[0]),
            OpType::Ceil => builder.ins().ceil(input_vals[0]),
            OpType::Round => builder.ins().nearest(input_vals[0]),
            OpType::Trunc => builder.ins().trunc(input_vals[0]),
            OpType::Fract => {
                // fract(x) = x - floor(x)
                let floor_x = builder.ins().floor(input_vals[0]);
                builder.ins().fsub(input_vals[0], floor_x)
            }
            OpType::Tanh => {
                // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
                // Or: tanh(x) = 2*sigmoid(2x) - 1
                let two = builder.ins().f64const(2.0);
                let two_x = builder.ins().fmul(two, input_vals[0]);
                let sigmoid_2x = emit_sigmoid_approx(builder, two_x);
                let two_sigmoid = builder.ins().fmul(two, sigmoid_2x);
                let one = builder.ins().f64const(1.0);
                builder.ins().fsub(two_sigmoid, one)
            }
            OpType::Sinh => {
                // sinh(x) = (exp(x) - exp(-x)) / 2
                let exp_x = emit_exp_approx(builder, input_vals[0]);
                let neg_x = builder.ins().fneg(input_vals[0]);
                let exp_neg_x = emit_exp_approx(builder, neg_x);
                let diff = builder.ins().fsub(exp_x, exp_neg_x);
                let two = builder.ins().f64const(2.0);
                builder.ins().fdiv(diff, two)
            }
            OpType::Cosh => {
                // cosh(x) = (exp(x) + exp(-x)) / 2
                let exp_x = emit_exp_approx(builder, input_vals[0]);
                let neg_x = builder.ins().fneg(input_vals[0]);
                let exp_neg_x = emit_exp_approx(builder, neg_x);
                let sum = builder.ins().fadd(exp_x, exp_neg_x);
                let two = builder.ins().f64const(2.0);
                builder.ins().fdiv(sum, two)
            }
            OpType::Sigmoid => emit_sigmoid_approx(builder, input_vals[0]),
            OpType::Digamma => emit_digamma_approx(builder, input_vals[0]),

            // Binary operations
            OpType::Add => builder.ins().fadd(input_vals[0], input_vals[1]),
            OpType::Sub => builder.ins().fsub(input_vals[0], input_vals[1]),
            OpType::Mul => builder.ins().fmul(input_vals[0], input_vals[1]),
            OpType::Div => builder.ins().fdiv(input_vals[0], input_vals[1]),
            OpType::Pow => {
                // x^y = exp(y * log(x))
                let log_x = emit_log_approx(builder, input_vals[0]);
                let y_log_x = builder.ins().fmul(input_vals[1], log_x);
                emit_exp_approx(builder, y_log_x)
            }
            OpType::Max => builder.ins().fmax(input_vals[0], input_vals[1]),
            OpType::Min => builder.ins().fmin(input_vals[0], input_vals[1]),
            OpType::Atan2 => {
                // atan2(y, x) - we'll use a simplified approximation for now
                // This would ideally use a proper atan2 implementation
                // For now, just return atan(y/x) with quadrant adjustment
                builder.ins().fdiv(input_vals[0], input_vals[1]) // Placeholder
            }
            OpType::Copysign => builder.ins().fcopysign(input_vals[0], input_vals[1]),
            OpType::MulAdd => {
                // x * y + z
                let product = builder.ins().fmul(input_vals[0], input_vals[1]);
                builder.ins().fadd(product, input_vals[2])
            }

            // Observation operations (contribute to log probability)
            OpType::NormalLogPdf { observed } => {
                let obs_log_prob = distributions::emit_normal_observation(
                    builder,
                    inputs,
                    node_values,
                    constrained_values,
                    param_info,
                    *observed,
                );
                *log_prob = builder.ins().fadd(*log_prob, obs_log_prob);
                obs_log_prob
            }
            OpType::GammaLogPdf { observed } => {
                let obs_log_prob = distributions::emit_gamma_observation(
                    builder,
                    inputs,
                    node_values,
                    constrained_values,
                    param_info,
                    *observed,
                );
                *log_prob = builder.ins().fadd(*log_prob, obs_log_prob);
                obs_log_prob
            }
            OpType::BetaLogPdf { observed } => {
                let obs_log_prob = distributions::emit_beta_observation(
                    builder,
                    inputs,
                    node_values,
                    constrained_values,
                    param_info,
                    *observed,
                );
                *log_prob = builder.ins().fadd(*log_prob, obs_log_prob);
                obs_log_prob
            }
            OpType::BernoulliLogPmf { observed } => {
                // Get the probability value (use constrained if it's a parameter)
                let p_value = if param_info.param_indices.contains_key(&inputs[0]) {
                    *constrained_values
                        .get(&inputs[0])
                        .expect("Constrained value must exist")
                } else {
                    *node_values.get(&inputs[0]).expect("Node value must exist")
                };

                let obs_val = if *observed { 1.0 } else { 0.0 };
                let obs_const = builder.ins().f64const(obs_val);

                // Bernoulli log PMF: observed * log(p) + (1 - observed) * log(1 - p)
                let one = builder.ins().f64const(1.0);
                let one_minus_p = builder.ins().fsub(one, p_value);
                let one_minus_obs = builder.ins().fsub(one, obs_const);

                let log_p = emit_log_approx(builder, p_value);
                let log_one_minus_p = emit_log_approx(builder, one_minus_p);

                let term1 = builder.ins().fmul(obs_const, log_p);
                let term2 = builder.ins().fmul(one_minus_obs, log_one_minus_p);
                let log_pmf = builder.ins().fadd(term1, term2);

                *log_prob = builder.ins().fadd(*log_prob, log_pmf);
                log_pmf
            }
            OpType::UniformLogPdf { observed: _ } => {
                // Get low and high values (use constrained if they're parameters)
                let low = if param_info.param_indices.contains_key(&inputs[0]) {
                    *constrained_values
                        .get(&inputs[0])
                        .expect("Constrained value must exist")
                } else {
                    *node_values.get(&inputs[0]).expect("Node value must exist")
                };
                let high = if param_info.param_indices.contains_key(&inputs[1]) {
                    *constrained_values
                        .get(&inputs[1])
                        .expect("Constrained value must exist")
                } else {
                    *node_values.get(&inputs[1]).expect("Node value must exist")
                };

                // Uniform log PDF: -log(high - low) if low <= observed <= high, else -inf
                let diff = builder.ins().fsub(high, low);
                let log_diff = emit_log_approx(builder, diff);
                let log_pdf = builder.ins().fneg(log_diff);

                *log_prob = builder.ins().fadd(*log_prob, log_pdf);
                log_pdf
            }

            // Prior operations
            OpType::NormalPriorLogPdf => {
                let log_pdf =
                    distributions::emit_normal_prior(builder, inputs, node_values, constrained_values, param_info);
                *log_prob = builder.ins().fadd(*log_prob, log_pdf);
                log_pdf
            }
            OpType::GammaPriorLogPdf => {
                let log_pdf =
                    distributions::emit_gamma_prior(builder, inputs, node_values, constrained_values, param_info);
                *log_prob = builder.ins().fadd(*log_prob, log_pdf);
                log_pdf
            }
            OpType::BetaPriorLogPdf => {
                let log_pdf =
                    distributions::emit_beta_prior(builder, inputs, node_values, constrained_values, param_info);
                *log_prob = builder.ins().fadd(*log_prob, log_pdf);
                log_pdf
            }
            OpType::UniformPriorLogPdf => {
                let log_pdf =
                    distributions::emit_uniform_prior(builder, inputs, node_values, constrained_values, param_info);
                *log_prob = builder.ins().fadd(*log_prob, log_pdf);
                log_pdf
            }
            OpType::Factor => {
                // Factor is a direct log probability contribution
                // Add its input value to the total log probability
                let factor_value = input_vals[0];
                *log_prob = builder.ins().fadd(*log_prob, factor_value);
                factor_value
            }
        }
    }

    /// Emit backward pass to compute gradients via reverse-mode AD.
    fn emit_backward_pass(
        builder: &mut FunctionBuilder,
        graph: &ComputationGraph,
        order: &[NodeId],
        node_values: &FxHashMap<NodeId, Value>,
        constrained_values: &FxHashMap<NodeId, Value>,
        param_transforms: &FxHashMap<usize, Constraint>,
        grads_ptr: Value,
    ) {
        let mut node_grads: FxHashMap<NodeId, Value> = FxHashMap::default();

        // Seed gradients for output nodes (observations contribute 1.0 to log prob gradient)
        for &output_id in graph.output_nodes() {
            node_grads.insert(output_id, builder.ins().f64const(1.0));
        }

        // Traverse in reverse topological order for backpropagation
        for &node_id in order.iter().rev() {
            let node = graph.get_node(node_id).expect("Node must exist");

            // Only process if this node has a gradient
            if let Some(&grad) = node_grads.get(&node_id) {
                match node {
                    Node::Parameter { idx, .. } => {
                        // Apply chain rule through constraint transform AND add Jacobian adjustment gradient
                        let final_grad = if let Some(constraint) = param_transforms.get(idx) {
                            match constraint {
                                Constraint::Positive => {
                                    // Total log prob = log p(exp(x)) + x
                                    // Gradient = grad_from_prior * exp(x) + 1
                                    let constrained_val =
                                        constrained_values.get(&node_id).expect("Must have constrained value");
                                    let prior_grad = builder.ins().fmul(grad, *constrained_val);
                                    let jacobian_grad = builder.ins().f64const(1.0);
                                    builder.ins().fadd(prior_grad, jacobian_grad)
                                }
                                Constraint::UnitInterval => {
                                    // Total log prob = log p(sigmoid(x)) + log(sigmoid(x)) + log(1-sigmoid(x))
                                    // Gradient from prior: grad * sigmoid'(x)
                                    let constrained_val =
                                        constrained_values.get(&node_id).expect("Must have constrained value");
                                    let one = builder.ins().f64const(1.0);
                                    let one_minus_sig = builder.ins().fsub(one, *constrained_val);
                                    let derivative = builder.ins().fmul(*constrained_val, one_minus_sig);
                                    let prior_grad = builder.ins().fmul(grad, derivative);

                                    // Gradient from Jacobian: d/dx [log(sigmoid(x)) + log(1-sigmoid(x))] = 1 - 2*sigmoid(x)
                                    let two = builder.ins().f64const(2.0);
                                    let two_sig = builder.ins().fmul(two, *constrained_val);
                                    let jacobian_grad = builder.ins().fsub(one, two_sig);

                                    builder.ins().fadd(prior_grad, jacobian_grad)
                                }
                                Constraint::Unconstrained => grad,
                            }
                        } else {
                            grad
                        };

                        // Store gradient to output array
                        let offset = builder.ins().iconst(types::I64, (*idx as i64) * 8);
                        let addr = builder.ins().iadd(grads_ptr, offset);
                        builder.ins().store(MemFlags::trusted(), final_grad, addr, 0);
                    }

                    Node::Constant(_) => {
                        // Constants have no gradient to propagate
                    }

                    Node::Operation { op, inputs } => {
                        // Get input values for operations that need them
                        // For prior operations, we need to use the correct value selection logic
                        let input_vals: Vec<Value> = inputs
                            .iter()
                            .map(|&id| {
                                // For prior operations, use the same value selection as forward pass
                                if matches!(
                                    op,
                                    OpType::GammaPriorLogPdf
                                        | OpType::BetaPriorLogPdf
                                        | OpType::NormalPriorLogPdf
                                        | OpType::UniformPriorLogPdf
                                ) {
                                    // Use get_value_for_node logic: constrained for parameters, regular for others
                                    if param_transforms.values().any(|_| true) && constrained_values.contains_key(&id) {
                                        *constrained_values
                                            .get(&id)
                                            .unwrap_or_else(|| node_values.get(&id).expect("Value must exist"))
                                    } else {
                                        *node_values.get(&id).expect("Value must exist")
                                    }
                                } else {
                                    *node_values.get(&id).expect("Input must be computed")
                                }
                            })
                            .collect();

                        // Propagate gradients based on operation type
                        #[allow(clippy::match_same_arms)]
                        match op {
                            // Unary operations
                            OpType::Neg => {
                                // d/dx (-x) = -1
                                let neg_grad = builder.ins().fneg(grad);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], neg_grad, builder);
                            }
                            OpType::Exp => {
                                // d/dx exp(x) = exp(x)
                                // Use the computed exp(x) value from forward pass instead of recomputing
                                let exp_x = *node_values.get(&node_id).expect("Exp value must exist");
                                let grad_contrib = builder.ins().fmul(grad, exp_x);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Log => {
                                // d/dx log(x) = 1/x
                                let one = builder.ins().f64const(1.0);
                                let inv_x = builder.ins().fdiv(one, input_vals[0]);
                                let grad_contrib = builder.ins().fmul(grad, inv_x);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Sqrt => {
                                // d/dx sqrt(x) = 1/(2*sqrt(x))
                                let sqrt_x = builder.ins().sqrt(input_vals[0]);
                                let two = builder.ins().f64const(2.0);
                                let two_sqrt_x = builder.ins().fmul(two, sqrt_x);
                                let one = builder.ins().f64const(1.0);
                                let derivative = builder.ins().fdiv(one, two_sqrt_x);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Sigmoid => {
                                // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
                                let sig_x = emit_sigmoid_approx(builder, input_vals[0]);
                                let one = builder.ins().f64const(1.0);
                                let one_minus_sig = builder.ins().fsub(one, sig_x);
                                let derivative = builder.ins().fmul(sig_x, one_minus_sig);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Sin => {
                                // d/dx sin(x) = cos(x)
                                let cos_x = emit_cos_approx(builder, input_vals[0]);
                                let grad_contrib = builder.ins().fmul(grad, cos_x);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Cos => {
                                // d/dx cos(x) = -sin(x)
                                let sin_x = emit_sin_approx(builder, input_vals[0]);
                                let neg_sin_x = builder.ins().fneg(sin_x);
                                let grad_contrib = builder.ins().fmul(grad, neg_sin_x);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Tan => {
                                // d/dx tan(x) = sec²(x) = 1/cos²(x)
                                let cos_x = emit_cos_approx(builder, input_vals[0]);
                                let cos_sq = builder.ins().fmul(cos_x, cos_x);
                                let one = builder.ins().f64const(1.0);
                                let sec_sq = builder.ins().fdiv(one, cos_sq);
                                let grad_contrib = builder.ins().fmul(grad, sec_sq);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }

                            // Binary operations
                            OpType::Add => {
                                // d/dx (x + y) = 1, d/dy (x + y) = 1
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad, builder);
                            }
                            OpType::Sub => {
                                // d/dx (x - y) = 1, d/dy (x - y) = -1
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad, builder);
                                let neg_grad = builder.ins().fneg(grad);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], neg_grad, builder);
                            }
                            OpType::Mul => {
                                // d/dx (x * y) = y, d/dy (x * y) = x
                                let grad_x = builder.ins().fmul(grad, input_vals[1]);
                                let grad_y = builder.ins().fmul(grad, input_vals[0]);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_x, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_y, builder);
                            }
                            OpType::Div => {
                                // d/dx (x / y) = 1/y, d/dy (x / y) = -x/y²
                                let one = builder.ins().f64const(1.0);
                                let inv_y = builder.ins().fdiv(one, input_vals[1]);
                                let grad_x = builder.ins().fmul(grad, inv_y);

                                let x_div_y = builder.ins().fdiv(input_vals[0], input_vals[1]);
                                let neg_x_div_y = builder.ins().fneg(x_div_y);
                                let neg_x_div_y2 = builder.ins().fdiv(neg_x_div_y, input_vals[1]);
                                let grad_y = builder.ins().fmul(grad, neg_x_div_y2);

                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_x, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_y, builder);
                            }

                            // Observation operations
                            OpType::NormalLogPdf { observed } => {
                                // Gradients for Normal observation
                                let observed_val = builder.ins().f64const(*observed);
                                let mu = input_vals[0];
                                let sigma = input_vals[1];

                                // d/dμ log p = (x - μ) / σ²
                                let diff = builder.ins().fsub(observed_val, mu);
                                let sigma_sq = builder.ins().fmul(sigma, sigma);
                                let dmu = builder.ins().fdiv(diff, sigma_sq);
                                let grad_mu = builder.ins().fmul(grad, dmu);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_mu, builder);

                                // d/dσ log p = -1/σ + (x - μ)² / σ³
                                let one = builder.ins().f64const(1.0);
                                let inv_sigma = builder.ins().fdiv(one, sigma);
                                let neg_inv_sigma = builder.ins().fneg(inv_sigma);
                                let diff_sq = builder.ins().fmul(diff, diff);
                                let sigma_cubed = builder.ins().fmul(sigma_sq, sigma);
                                let term2 = builder.ins().fdiv(diff_sq, sigma_cubed);
                                let dsigma = builder.ins().fadd(neg_inv_sigma, term2);
                                let grad_sigma = builder.ins().fmul(grad, dsigma);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_sigma, builder);
                            }
                            OpType::GammaLogPdf { .. } | OpType::BetaLogPdf { .. } => {
                                // Simplified gradients for Gamma and Beta observations
                                // For now, just pass through gradients to parameters
                                if inputs.len() >= 2 {
                                    Self::accumulate_gradient(&mut node_grads, inputs[0], grad, builder);
                                    Self::accumulate_gradient(&mut node_grads, inputs[1], grad, builder);
                                }
                            }
                            OpType::BernoulliLogPmf { observed } => {
                                // Gradient for Bernoulli observation w.r.t. probability p
                                let p = input_vals[0];
                                let obs_val = if *observed { 1.0 } else { 0.0 };
                                let obs_const = builder.ins().f64const(obs_val);
                                let one = builder.ins().f64const(1.0);
                                let one_minus_p = builder.ins().fsub(one, p);

                                // d/dp log PMF = observed/p - (1-observed)/(1-p)
                                let term1 = builder.ins().fdiv(obs_const, p);
                                let one_minus_obs = builder.ins().fsub(one, obs_const);
                                let term2 = builder.ins().fdiv(one_minus_obs, one_minus_p);
                                let dp = builder.ins().fsub(term1, term2);
                                let grad_p = builder.ins().fmul(grad, dp);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_p, builder);
                            }
                            OpType::UniformLogPdf { .. } => {
                                // Uniform has zero gradient w.r.t. parameters (constant density)
                                // No gradient to propagate
                            }

                            // Prior operations
                            OpType::NormalPriorLogPdf => {
                                // Prior gradient: param is first input, mean is second, std is third
                                let param_val = input_vals[0];
                                let mean = input_vals[1];
                                let std = input_vals[2];

                                // d/d(param) log p = -(param - mean) / std²
                                let diff = builder.ins().fsub(param_val, mean);
                                let std_sq = builder.ins().fmul(std, std);
                                let neg_diff = builder.ins().fneg(diff);
                                let dparam = builder.ins().fdiv(neg_diff, std_sq);
                                let grad_param = builder.ins().fmul(grad, dparam);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_param, builder);

                                // d/d(mean) log p = (param - mean) / std²
                                let dmean = builder.ins().fdiv(diff, std_sq);
                                let grad_mean = builder.ins().fmul(grad, dmean);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_mean, builder);

                                // d/d(std) log p = -1/std + (param - mean)²/std³
                                let one = builder.ins().f64const(1.0);
                                let inv_std = builder.ins().fdiv(one, std);
                                let neg_inv_std = builder.ins().fneg(inv_std);
                                let diff_sq = builder.ins().fmul(diff, diff);
                                let std_cubed = builder.ins().fmul(std_sq, std);
                                let term2 = builder.ins().fdiv(diff_sq, std_cubed);
                                let dstd = builder.ins().fadd(neg_inv_std, term2);
                                let grad_std = builder.ins().fmul(grad, dstd);
                                Self::accumulate_gradient(&mut node_grads, inputs[2], grad_std, builder);
                            }
                            OpType::GammaPriorLogPdf => {
                                // Gamma prior gradient: inputs = [param_value, shape, rate]
                                // Mathematical formula: log p(x|α,β) = α*log(β) - log(Γ(α)) + (α-1)*log(x) - β*x
                                let param_val = input_vals[0];
                                let shape = input_vals[1];
                                let rate = input_vals[2];

                                // ∂/∂x log p(x|α,β) = (α - 1)/x - β
                                let one = builder.ins().f64const(1.0);
                                let shape_minus_1 = builder.ins().fsub(shape, one);
                                let term1 = builder.ins().fdiv(shape_minus_1, param_val);
                                let dparam = builder.ins().fsub(term1, rate);
                                let grad_param = builder.ins().fmul(grad, dparam);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_param, builder);

                                // ∂/∂α log p(x|α,β) = log(β) - ψ(α) + log(x)
                                let log_rate = emit_log_approx(builder, rate);
                                let digamma_shape = emit_digamma_approx(builder, shape);
                                let log_param = emit_log_approx(builder, param_val);
                                let dshape_term1 = builder.ins().fsub(log_rate, digamma_shape);
                                let dshape = builder.ins().fadd(dshape_term1, log_param);
                                let grad_shape = builder.ins().fmul(grad, dshape);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_shape, builder);

                                // ∂/∂β log p(x|α,β) = α/β - x
                                let shape_over_rate = builder.ins().fdiv(shape, rate);
                                let drate = builder.ins().fsub(shape_over_rate, param_val);
                                let grad_rate = builder.ins().fmul(grad, drate);
                                Self::accumulate_gradient(&mut node_grads, inputs[2], grad_rate, builder);
                            }
                            OpType::BetaPriorLogPdf => {
                                // Beta prior gradient: inputs = [param_value, alpha, beta]
                                let param_val = input_vals[0];
                                let alpha = input_vals[1];
                                let beta = input_vals[2];

                                // d/d(param) log p = (alpha - 1)/param - (beta - 1)/(1 - param)
                                let one = builder.ins().f64const(1.0);
                                let alpha_minus_1 = builder.ins().fsub(alpha, one);
                                let beta_minus_1 = builder.ins().fsub(beta, one);
                                let one_minus_param = builder.ins().fsub(one, param_val);

                                let term1 = builder.ins().fdiv(alpha_minus_1, param_val);
                                let term2 = builder.ins().fdiv(beta_minus_1, one_minus_param);
                                let dparam = builder.ins().fsub(term1, term2);
                                let grad_param = builder.ins().fmul(grad, dparam);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_param, builder);
                            }

                            // More unary operations
                            OpType::Inv => {
                                // d/dx (1/x) = -1/x²
                                let neg_one = builder.ins().f64const(-1.0);
                                let x_sq = builder.ins().fmul(input_vals[0], input_vals[0]);
                                let derivative = builder.ins().fdiv(neg_one, x_sq);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Abs => {
                                // d/dx |x| = sign(x) (except at x=0 where it's undefined)
                                let zero = builder.ins().f64const(0.0);
                                let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, input_vals[0], zero);
                                let one = builder.ins().f64const(1.0);
                                let neg_one = builder.ins().f64const(-1.0);
                                let sign = builder.ins().select(is_positive, one, neg_one);
                                let grad_contrib = builder.ins().fmul(grad, sign);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::LogGamma => {
                                // d/dx log(Γ(x)) = ψ(x) (digamma function)
                                let digamma = emit_digamma_approx(builder, input_vals[0]);
                                let grad_contrib = builder.ins().fmul(grad, digamma);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Exp2 => {
                                // d/dx 2^x = 2^x * ln(2)
                                // 2^x = exp(x * ln(2))
                                let ln_2 = builder.ins().f64const(std::f64::consts::LN_2);
                                let x_ln_2 = builder.ins().fmul(input_vals[0], ln_2);
                                let two_pow_x = emit_exp_approx(builder, x_ln_2);
                                let derivative = builder.ins().fmul(two_pow_x, ln_2);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::ExpM1 => {
                                // d/dx (exp(x) - 1) = exp(x)
                                let exp_x = emit_exp_approx(builder, input_vals[0]);
                                let grad_contrib = builder.ins().fmul(grad, exp_x);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Log2 => {
                                // d/dx log₂(x) = 1/(x * ln(2))
                                let ln_2 = builder.ins().f64const(std::f64::consts::LN_2);
                                let x_ln_2 = builder.ins().fmul(input_vals[0], ln_2);
                                let one = builder.ins().f64const(1.0);
                                let derivative = builder.ins().fdiv(one, x_ln_2);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Log10 => {
                                // d/dx log₁₀(x) = 1/(x * ln(10))
                                let ln_10 = builder.ins().f64const(std::f64::consts::LN_10);
                                let x_ln_10 = builder.ins().fmul(input_vals[0], ln_10);
                                let one = builder.ins().f64const(1.0);
                                let derivative = builder.ins().fdiv(one, x_ln_10);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Ln1p => {
                                // d/dx ln(1 + x) = 1/(1 + x)
                                let one = builder.ins().f64const(1.0);
                                let one_plus_x = builder.ins().fadd(one, input_vals[0]);
                                let derivative = builder.ins().fdiv(one, one_plus_x);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Cbrt => {
                                // d/dx ∛x = 1/(3∛x²) = (1/3) * x^(-2/3)
                                // We need the current cbrt value from forward pass
                                // cbrt(x) = x^(1/3), so x^(-2/3) = 1/(x^(2/3)) = 1/(cbrt(x)^2)
                                // Get the value of cbrt(x) from the current node
                                let cbrt_x = *node_values.get(&node_id).expect("Must have cbrt value");
                                let cbrt_x_sq = builder.ins().fmul(cbrt_x, cbrt_x);
                                let three = builder.ins().f64const(3.0);
                                let three_cbrt_x_sq = builder.ins().fmul(three, cbrt_x_sq);
                                let one = builder.ins().f64const(1.0);
                                let derivative = builder.ins().fdiv(one, three_cbrt_x_sq);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Signum => {
                                // d/dx sign(x) = 0 everywhere (undefined at x=0)
                                // No gradient to propagate
                            }
                            OpType::Sinh => {
                                // d/dx sinh(x) = cosh(x)
                                let exp_x = emit_exp_approx(builder, input_vals[0]);
                                let neg_x = builder.ins().fneg(input_vals[0]);
                                let exp_neg_x = emit_exp_approx(builder, neg_x);
                                let sum = builder.ins().fadd(exp_x, exp_neg_x);
                                let two = builder.ins().f64const(2.0);
                                let cosh_x = builder.ins().fdiv(sum, two);
                                let grad_contrib = builder.ins().fmul(grad, cosh_x);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Cosh => {
                                // d/dx cosh(x) = sinh(x)
                                let exp_x = emit_exp_approx(builder, input_vals[0]);
                                let neg_x = builder.ins().fneg(input_vals[0]);
                                let exp_neg_x = emit_exp_approx(builder, neg_x);
                                let diff = builder.ins().fsub(exp_x, exp_neg_x);
                                let two = builder.ins().f64const(2.0);
                                let sinh_x = builder.ins().fdiv(diff, two);
                                let grad_contrib = builder.ins().fmul(grad, sinh_x);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Tanh => {
                                // d/dx tanh(x) = sech²(x) = 1 - tanh²(x)
                                // Compute tanh(x) first
                                let exp_x = emit_exp_approx(builder, input_vals[0]);
                                let neg_x = builder.ins().fneg(input_vals[0]);
                                let exp_neg_x = emit_exp_approx(builder, neg_x);
                                let diff = builder.ins().fsub(exp_x, exp_neg_x);
                                let sum = builder.ins().fadd(exp_x, exp_neg_x);
                                let tanh_x = builder.ins().fdiv(diff, sum);
                                // Compute 1 - tanh²(x)
                                let tanh_sq = builder.ins().fmul(tanh_x, tanh_x);
                                let one = builder.ins().f64const(1.0);
                                let derivative = builder.ins().fsub(one, tanh_sq);
                                let grad_contrib = builder.ins().fmul(grad, derivative);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contrib, builder);
                            }
                            OpType::Floor | OpType::Ceil | OpType::Round | OpType::Trunc => {
                                // Step functions have zero gradient everywhere (undefined at discontinuities)
                                // No gradient to propagate
                            }
                            OpType::Fract => {
                                // d/dx fract(x) = 1 (except at discontinuities)
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad, builder);
                            }
                            OpType::Digamma => {
                                // d/dx ψ(x) = ψ'(x) = trigamma(x)
                                let input_val = *node_values.get(&inputs[0]).expect("Input must be computed");
                                let trigamma_val = emit_trigamma_approx(builder, input_val);
                                let grad_contribution = builder.ins().fmul(grad, trigamma_val);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_contribution, builder);
                            }
                            OpType::Pow => {
                                // d/dx x^y = y * x^(y-1)
                                // d/dy x^y = x^y * ln(x)
                                let x = input_vals[0];
                                let y = input_vals[1];

                                // Get x^y from the forward pass
                                let x_pow_y = *node_values.get(&node_id).expect("Must have pow value");

                                // Gradient w.r.t. x: y * x^(y-1) = y * x^y / x
                                let grad_x = builder.ins().fmul(y, x_pow_y);
                                let grad_x = builder.ins().fdiv(grad_x, x);
                                let grad_x = builder.ins().fmul(grad, grad_x);

                                // Gradient w.r.t. y: x^y * ln(x)
                                let ln_x = emit_log_approx(builder, x);
                                let grad_y = builder.ins().fmul(x_pow_y, ln_x);
                                let grad_y = builder.ins().fmul(grad, grad_y);

                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_x, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_y, builder);
                            }
                            OpType::Max => {
                                // Subgradient: gradient flows to the larger input
                                let x = input_vals[0];
                                let y = input_vals[1];
                                let is_x_greater = builder.ins().fcmp(FloatCC::GreaterThan, x, y);
                                let zero = builder.ins().f64const(0.0);
                                let grad_x = builder.ins().select(is_x_greater, grad, zero);
                                let grad_y = builder.ins().select(is_x_greater, zero, grad);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_x, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_y, builder);
                            }
                            OpType::Min => {
                                // Subgradient: gradient flows to the smaller input
                                let x = input_vals[0];
                                let y = input_vals[1];
                                let is_x_less = builder.ins().fcmp(FloatCC::LessThan, x, y);
                                let zero = builder.ins().f64const(0.0);
                                let grad_x = builder.ins().select(is_x_less, grad, zero);
                                let grad_y = builder.ins().select(is_x_less, zero, grad);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_x, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_y, builder);
                            }
                            OpType::Atan2 => {
                                // d/dy atan2(y, x) = x/(x² + y²)
                                // d/dx atan2(y, x) = -y/(x² + y²)
                                let y = input_vals[0];
                                let x = input_vals[1];
                                let x_sq = builder.ins().fmul(x, x);
                                let y_sq = builder.ins().fmul(y, y);
                                let denom = builder.ins().fadd(x_sq, y_sq);

                                let grad_y = builder.ins().fdiv(x, denom);
                                let grad_y = builder.ins().fmul(grad, grad_y);

                                let neg_y = builder.ins().fneg(y);
                                let grad_x = builder.ins().fdiv(neg_y, denom);
                                let grad_x = builder.ins().fmul(grad, grad_x);

                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_y, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_x, builder);
                            }
                            OpType::Copysign => {
                                // Gradient flows only through magnitude (first argument)
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad, builder);
                                // Second argument (sign) has no gradient
                            }
                            OpType::MulAdd => {
                                // d/dx (x * y + z) = y
                                // d/dy (x * y + z) = x
                                // d/dz (x * y + z) = 1
                                let grad_x = builder.ins().fmul(grad, input_vals[1]);
                                let grad_y = builder.ins().fmul(grad, input_vals[0]);
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad_x, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[1], grad_y, builder);
                                Self::accumulate_gradient(&mut node_grads, inputs[2], grad, builder);
                            }
                            OpType::UniformPriorLogPdf => {
                                // Uniform distribution has zero gradient w.r.t. all parameters
                                // No gradient to propagate
                            }
                            OpType::Factor => {
                                // Factor is an identity operation for gradients
                                // Gradient passes through unchanged to the input
                                Self::accumulate_gradient(&mut node_grads, inputs[0], grad, builder);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Helper to accumulate gradient contributions.
    fn accumulate_gradient(
        node_grads: &mut FxHashMap<NodeId, Value>,
        node_id: NodeId,
        grad_contrib: Value,
        builder: &mut FunctionBuilder,
    ) {
        node_grads
            .entry(node_id)
            .and_modify(|existing| {
                *existing = builder.ins().fadd(*existing, grad_contrib);
            })
            .or_insert(grad_contrib);
    }
}
