//! Direct graph-to-Cranelift compiler for automatic differentiation.
//!
//! This compiler generates machine code directly from computation graphs,
//! preserving the dependency structure needed for correct reverse-mode AD.

#![allow(clippy::indexing_slicing)] // Bounds checked by graph construction

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use tracing::{debug, instrument, trace};

use super::super::config::CompilerConfig;
use super::super::graphs::graph::ComputationGraph;
use super::super::graphs::nodes::{Constraint, Node, NodeId, OpType};
use super::graph_distributions::{self, ParameterInfo};
use super::math::{
    emit_cos_approx, emit_digamma_approx, emit_exp_approx, emit_log_approx, emit_log_gamma_approx, emit_sigmoid_approx,
    emit_sin_approx,
};
use super::native_bridge::{NativeFunctionIds, NativeFunctionRegistry};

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

/// Compiler that generates Cranelift IR directly from computation graphs.
pub struct CraneliftGraphCompiler {
    module: JITModule,
    native_functions: Option<NativeFunctionIds>,
}

impl Default for CraneliftGraphCompiler {
    fn default() -> Self {
        Self::new(&CompilerConfig::default())
    }
}

impl CraneliftGraphCompiler {
    /// Create a new graph compiler with the specified configuration.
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
        }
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

        // FORWARD PASS: Compute values for all nodes
        let mut node_values: FxHashMap<NodeId, Value> = FxHashMap::default();
        let mut constrained_values: FxHashMap<NodeId, Value> = FxHashMap::default();
        let mut param_transforms: FxHashMap<usize, Constraint> = FxHashMap::default();

        // Track parameter information for distribution functions
        let mut param_info = ParameterInfo {
            param_indices: FxHashMap::default(),
            constraints: FxHashMap::default(),
        };

        let mut log_prob = builder.ins().f64const(0.0);

        for &node_id in &order {
            let node = graph.get_node(node_id).expect("Node must exist");

            match node {
                Node::Parameter { idx, constraint } => {
                    trace!("Processing parameter {} with constraint {:?}", idx, constraint);

                    // Load parameter from input array (in unconstrained space)
                    let offset = builder.ins().iconst(types::I64, (*idx as i64) * 8);
                    let addr = builder.ins().iadd(params_ptr, offset);
                    let unconstrained_value = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);

                    // Store unconstrained value for gradients
                    node_values.insert(node_id, unconstrained_value);

                    // Apply constraint transform and compute Jacobian
                    trace!("  Applying constraint transform: {:?}", constraint);
                    let (constrained_value, log_jacobian) =
                        self.emit_constraint_transform(&mut builder, constraint, unconstrained_value);

                    // Store constrained value for distribution operations
                    constrained_values.insert(node_id, constrained_value);

                    // Add Jacobian adjustment to log probability
                    log_prob = builder.ins().fadd(log_prob, log_jacobian);

                    trace!("  Applied transform {:?} with Jacobian adjustment", constraint);

                    // Track parameter information
                    param_transforms.insert(*idx, constraint.clone());
                    param_info.param_indices.insert(node_id, *idx);
                    param_info.constraints.insert(node_id, constraint.clone());
                }

                Node::Constant(val) => {
                    trace!("Adding constant: {}", val);
                    let value = builder.ins().f64const(*val);
                    node_values.insert(node_id, value);
                }

                Node::Operation { op, inputs } => {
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
            }
        }

        debug!("Starting backward pass for gradient computation");

        // REVERSE PASS: Compute gradients via backpropagation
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
                    // Allocate stack space for outputs (8 bytes, 8-byte aligned)
                    let slot_value =
                        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
                    let slot_jacobian =
                        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));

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
                    // Allocate stack space for outputs (8 bytes, 8-byte aligned)
                    let slot_value =
                        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
                    let slot_jacobian =
                        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));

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
                let ln2 = builder.ins().f64const(2.0_f64.ln());
                builder.ins().fdiv(log_x, ln2)
            }
            OpType::Log10 => {
                // log₁₀(x) = log(x) / log(10)
                let log_x = emit_log_approx(builder, input_vals[0]);
                let ln10 = builder.ins().f64const(10.0_f64.ln());
                builder.ins().fdiv(log_x, ln10)
            }
            OpType::Ln1p => {
                // ln(1 + x) - for now, just use ln(1 + x)
                let one = builder.ins().f64const(1.0);
                let one_plus_x = builder.ins().fadd(one, input_vals[0]);
                emit_log_approx(builder, one_plus_x)
            }
            OpType::Cbrt => {
                // ∛x = x^(1/3)
                let one_third = builder.ins().f64const(1.0 / 3.0);
                let log_x = emit_log_approx(builder, input_vals[0]);
                let third_log_x = builder.ins().fmul(log_x, one_third);
                emit_exp_approx(builder, third_log_x)
            }
            OpType::Signum => {
                // signum(x) = sign of x (-1, 0, 1)
                let zero = builder.ins().f64const(0.0);
                let one = builder.ins().f64const(1.0);
                let neg_one = builder.ins().f64const(-1.0);

                // This is a simplified implementation
                // For proper signum: if x > 0 then 1, if x < 0 then -1, else 0
                let is_pos = builder
                    .ins()
                    .fcmp(cranelift::prelude::FloatCC::GreaterThan, input_vals[0], zero);
                let is_neg = builder
                    .ins()
                    .fcmp(cranelift::prelude::FloatCC::LessThan, input_vals[0], zero);

                let pos_result = builder.ins().select(is_pos, one, zero);
                builder.ins().select(is_neg, neg_one, pos_result)
            }

            // Binary operations
            OpType::Add => builder.ins().fadd(input_vals[0], input_vals[1]),
            OpType::Sub => builder.ins().fsub(input_vals[0], input_vals[1]),
            OpType::Mul => builder.ins().fmul(input_vals[0], input_vals[1]),
            OpType::Div => builder.ins().fdiv(input_vals[0], input_vals[1]),
            OpType::Pow => {
                // For now, use exp(y * log(x)) approximation
                let log_x = emit_log_approx(builder, input_vals[0]);
                let y_log_x = builder.ins().fmul(input_vals[1], log_x);
                emit_exp_approx(builder, y_log_x)
            }
            OpType::Max => builder.ins().fmax(input_vals[0], input_vals[1]),
            OpType::Min => builder.ins().fmin(input_vals[0], input_vals[1]),

            // Ternary operations
            OpType::MulAdd => {
                // Fused multiply-add: x * a + b
                let product = builder.ins().fmul(input_vals[0], input_vals[1]);
                builder.ins().fadd(product, input_vals[2])
            }

            // Observation operations (contribute to log probability)
            OpType::NormalLogPdf { observed } => {
                let obs_log_prob = graph_distributions::emit_normal_observation(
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
                let obs_log_prob = graph_distributions::emit_gamma_observation(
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
                let obs_log_prob = graph_distributions::emit_beta_observation(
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
                let observed_val = builder.ins().f64const(if *observed { 1.0 } else { 0.0 });
                let p = input_vals[0];

                // log p(x) = x * log(p) + (1 - x) * log(1 - p)
                let one = builder.ins().f64const(1.0);
                let one_minus_p = builder.ins().fsub(one, p);
                let one_minus_x = builder.ins().fsub(one, observed_val);

                let log_p = emit_log_approx(builder, p);
                let log_one_minus_p = emit_log_approx(builder, one_minus_p);

                let term1 = builder.ins().fmul(observed_val, log_p);
                let term2 = builder.ins().fmul(one_minus_x, log_one_minus_p);

                let obs_log_prob = builder.ins().fadd(term1, term2);
                *log_prob = builder.ins().fadd(*log_prob, obs_log_prob);
                obs_log_prob
            }

            OpType::UniformLogPdf { observed } => {
                // Simplified Uniform log PDF
                let _observed_val = builder.ins().f64const(*observed);
                let low = input_vals[0];
                let high = input_vals[1];

                let width = builder.ins().fsub(high, low);
                let log_width = emit_log_approx(builder, width);
                let obs_log_prob = builder.ins().fneg(log_width);

                *log_prob = builder.ins().fadd(*log_prob, obs_log_prob);
                obs_log_prob
            }

            // Prior operations (contribute to log probability)
            OpType::NormalPriorLogPdf => {
                let prior_log_prob = graph_distributions::emit_normal_prior(
                    builder,
                    inputs,
                    node_values,
                    constrained_values,
                    param_info,
                );
                *log_prob = builder.ins().fadd(*log_prob, prior_log_prob);
                prior_log_prob
            }

            OpType::GammaPriorLogPdf => {
                let prior_log_prob =
                    graph_distributions::emit_gamma_prior(builder, inputs, node_values, constrained_values, param_info);
                *log_prob = builder.ins().fadd(*log_prob, prior_log_prob);
                prior_log_prob
            }

            OpType::BetaPriorLogPdf => {
                trace!("Computing Beta prior log PDF");
                let prior_log_prob =
                    graph_distributions::emit_beta_prior(builder, inputs, node_values, constrained_values, param_info);
                trace!("Adding Beta prior log prob to total");
                *log_prob = builder.ins().fadd(*log_prob, prior_log_prob);
                prior_log_prob
            }

            OpType::UniformPriorLogPdf => {
                let prior_log_prob = graph_distributions::emit_uniform_prior(
                    builder,
                    inputs,
                    node_values,
                    constrained_values,
                    param_info,
                );
                *log_prob = builder.ins().fadd(*log_prob, prior_log_prob);
                prior_log_prob
            }
        }
    }

    /// Emit the backward pass for gradient computation.
    fn emit_backward_pass(
        builder: &mut FunctionBuilder,
        graph: &ComputationGraph,
        order: &[NodeId],
        node_values: &FxHashMap<NodeId, Value>,
        constrained_values: &FxHashMap<NodeId, Value>,
        _param_transforms: &FxHashMap<usize, Constraint>,
        grads_ptr: Value,
    ) {
        // Initialize gradient accumulator for each node
        let mut node_grads: FxHashMap<NodeId, Value> = FxHashMap::default();

        // Seed gradients for output nodes (observations contribute 1.0 to log prob gradient)
        for &output_id in graph.output_nodes() {
            node_grads.insert(output_id, builder.ins().f64const(1.0));
        }

        // Traverse in reverse topological order for backpropagation
        for &node_id in order.iter().rev() {
            let node = graph.get_node(node_id).expect("Node must exist");

            match node {
                Node::Parameter { idx, constraint } => {
                    trace!(
                        "Computing gradient for parameter {} with constraint {:?}",
                        idx, constraint
                    );

                    // Get the parameter's unconstrained value (for exp transform gradient)
                    let unconstrained_val = *node_values.get(&node_id).unwrap();

                    // Get the parameter's constrained value (for sigmoid/unit interval)
                    let constrained_val = *constrained_values.get(&node_id).unwrap_or(&unconstrained_val);

                    // Get gradient from the computation graph
                    // Prior contributions are now handled as explicit graph operations
                    let grad_from_graph = node_grads
                        .get(&node_id)
                        .copied()
                        .unwrap_or_else(|| builder.ins().f64const(0.0));

                    // Apply chain rule for constraint transform and add gradient of log Jacobian
                    let final_grad = match constraint {
                        Constraint::Positive => {
                            // Transform gradient: d/dx[exp(x)] = exp(x)
                            // constrained_val = exp(unconstrained_val), so this is correct
                            let transform_grad = builder.ins().fmul(grad_from_graph, constrained_val);

                            // Log Jacobian gradient: d/dx[log|exp(x)|] = d/dx[x] = 1
                            // The gradient contribution from log probability is always 1.0
                            let one = builder.ins().f64const(1.0);

                            // Total gradient = transform gradient + log Jacobian gradient
                            builder.ins().fadd(transform_grad, one)
                        }
                        Constraint::UnitInterval => {
                            // Transform gradient: d/dx[sigmoid(x)] = sigmoid(x) * (1 - sigmoid(x))
                            // constrained_val = sigmoid(unconstrained_val)
                            let one = builder.ins().f64const(1.0);
                            let one_minus_val = builder.ins().fsub(one, constrained_val);
                            let sigmoid_grad = builder.ins().fmul(constrained_val, one_minus_val);
                            let transform_grad = builder.ins().fmul(grad_from_graph, sigmoid_grad);

                            // Log Jacobian gradient: d/dx[log(y) + log(1-y)] where y = sigmoid(x)
                            // = d/dx[log(y)] + d/dx[log(1-y)]
                            // = (1/y)(dy/dx) + (1/(1-y))(-dy/dx)
                            // = sigmoid_grad * (1/y - 1/(1-y))
                            // = sigmoid_grad * ((1-y) - y)/(y(1-y))
                            // = sigmoid_grad * (1 - 2y)/(y(1-y))
                            // = (1 - 2y) since sigmoid_grad = y(1-y)
                            let two = builder.ins().f64const(2.0);
                            let two_y = builder.ins().fmul(two, constrained_val);
                            let one_minus_2y = builder.ins().fsub(one, two_y);

                            // Total gradient = transform gradient + log Jacobian gradient
                            builder.ins().fadd(transform_grad, one_minus_2y)
                        }
                        Constraint::Unconstrained => grad_from_graph,
                    };

                    // Store gradient in output array
                    let offset = builder.ins().iconst(types::I64, (*idx as i64) * 8);
                    let addr = builder.ins().iadd(grads_ptr, offset);
                    builder.ins().store(MemFlags::new(), final_grad, addr, 0);

                    trace!("  Stored gradient for parameter {}", idx);
                }

                Node::Operation { op, inputs } => {
                    // Skip if this node has no gradient (not on path to output)
                    let Some(&node_grad) = node_grads.get(&node_id) else {
                        continue;
                    };

                    // Compute gradients with respect to inputs
                    let zero_val = builder.ins().f64const(0.0);

                    // For prior operations, use constrained values for parameter inputs
                    let input_vals: Vec<Value> = if matches!(
                        op,
                        OpType::NormalPriorLogPdf
                            | OpType::GammaPriorLogPdf
                            | OpType::BetaPriorLogPdf
                            | OpType::UniformPriorLogPdf
                    ) {
                        inputs
                            .iter()
                            .enumerate()
                            .map(|(i, &id)| {
                                if i == 0 {
                                    // First input is the parameter value - use constrained value
                                    *constrained_values
                                        .get(&id)
                                        .unwrap_or_else(|| node_values.get(&id).unwrap_or(&zero_val))
                                } else {
                                    // Other inputs are hyperparameters - use regular values
                                    *node_values.get(&id).unwrap_or(&zero_val)
                                }
                            })
                            .collect()
                    } else {
                        inputs
                            .iter()
                            .map(|&id| *node_values.get(&id).unwrap_or(&zero_val))
                            .collect()
                    };

                    let input_grads = Self::compute_operation_gradients(builder, op, &input_vals, node_grad);

                    // Accumulate gradients to input nodes
                    for (i, &input_id) in inputs.iter().enumerate() {
                        let grad = input_grads
                            .get(i)
                            .copied()
                            .unwrap_or_else(|| builder.ins().f64const(0.0));
                        let current = node_grads
                            .entry(input_id)
                            .or_insert_with(|| builder.ins().f64const(0.0));
                        *current = builder.ins().fadd(*current, grad);
                    }
                }

                Node::Constant(_) => {
                    // Constants have no gradient to propagate
                }
            }
        }
    }

    /// Compute gradients for an operation with respect to its inputs.
    fn compute_operation_gradients(
        builder: &mut FunctionBuilder,
        op: &OpType,
        input_vals: &[Value],
        output_grad: Value,
    ) -> Vec<Value> {
        match op {
            // Unary operations
            OpType::Neg => vec![builder.ins().fneg(output_grad)],
            OpType::Exp => {
                let exp_val = emit_exp_approx(builder, input_vals[0]);
                vec![builder.ins().fmul(output_grad, exp_val)]
            }
            OpType::Log => {
                let one = builder.ins().f64const(1.0);
                let inv_x = builder.ins().fdiv(one, input_vals[0]);
                vec![builder.ins().fmul(output_grad, inv_x)]
            }
            OpType::Sqrt => {
                let half = builder.ins().f64const(0.5);
                let sqrt_x = builder.ins().sqrt(input_vals[0]);
                let grad = builder.ins().fdiv(half, sqrt_x);
                vec![builder.ins().fmul(output_grad, grad)]
            }
            OpType::Inv => {
                let neg_one = builder.ins().f64const(-1.0);
                let x_sq = builder.ins().fmul(input_vals[0], input_vals[0]);
                let grad = builder.ins().fdiv(neg_one, x_sq);
                vec![builder.ins().fmul(output_grad, grad)]
            }
            OpType::Sin => {
                // d/dx[sin(x)] = cos(x)
                let cos_x = emit_cos_approx(builder, input_vals[0]);
                vec![builder.ins().fmul(output_grad, cos_x)]
            }
            OpType::Cos => {
                // d/dx[cos(x)] = -sin(x)
                let sin_x = emit_sin_approx(builder, input_vals[0]);
                let neg_sin_x = builder.ins().fneg(sin_x);
                vec![builder.ins().fmul(output_grad, neg_sin_x)]
            }
            OpType::LogGamma => {
                // d/dx[ln(Γ(x))] = ψ(x) (digamma function)
                let digamma_x = emit_digamma_approx(builder, input_vals[0]);
                vec![builder.ins().fmul(output_grad, digamma_x)]
            }

            // Binary operations
            OpType::Add => vec![output_grad, output_grad],
            OpType::Sub => vec![output_grad, builder.ins().fneg(output_grad)],
            OpType::Mul => vec![
                builder.ins().fmul(output_grad, input_vals[1]),
                builder.ins().fmul(output_grad, input_vals[0]),
            ],
            OpType::Div => {
                let x = input_vals[0];
                let y = input_vals[1];
                let y_sq = builder.ins().fmul(y, y);

                let dx = builder.ins().fdiv(output_grad, y);
                let neg_x = builder.ins().fneg(x);
                let neg_x_over_y_sq = builder.ins().fdiv(neg_x, y_sq);
                let dy = builder.ins().fmul(output_grad, neg_x_over_y_sq);

                vec![dx, dy]
            }
            OpType::Pow => {
                // d/dx[x^y] = y * x^(y-1)
                // d/dy[x^y] = x^y * log(x)
                let x = input_vals[0];
                let y = input_vals[1];

                let one = builder.ins().f64const(1.0);
                let y_minus_1 = builder.ins().fsub(y, one);
                let log_x = emit_log_approx(builder, x);
                let y_minus_1_log_x = builder.ins().fmul(y_minus_1, log_x);
                let x_pow_y_minus_1 = emit_exp_approx(builder, y_minus_1_log_x);
                let output_grad_y = builder.ins().fmul(output_grad, y);
                let dx = builder.ins().fmul(output_grad_y, x_pow_y_minus_1);

                let y_log_x = builder.ins().fmul(y, log_x);
                let x_pow_y = emit_exp_approx(builder, y_log_x);
                let output_grad_x_pow_y = builder.ins().fmul(output_grad, x_pow_y);
                let dy = builder.ins().fmul(output_grad_x_pow_y, log_x);

                vec![dx, dy]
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

                // d/dσ log p = -1/σ + (x - μ)² / σ³
                let one = builder.ins().f64const(1.0);
                let inv_sigma = builder.ins().fdiv(one, sigma);
                let neg_inv_sigma = builder.ins().fneg(inv_sigma);
                let diff_sq = builder.ins().fmul(diff, diff);
                let sigma_cubed = builder.ins().fmul(sigma_sq, sigma);
                let term2 = builder.ins().fdiv(diff_sq, sigma_cubed);
                let dsigma = builder.ins().fadd(neg_inv_sigma, term2);

                vec![
                    builder.ins().fmul(output_grad, dmu),
                    builder.ins().fmul(output_grad, dsigma),
                ]
            }

            // Prior operations (gradients w.r.t. parameter value and hyperparameters)
            OpType::NormalPriorLogPdf => {
                let param_value = input_vals[0];
                let mean = input_vals[1];
                let std = input_vals[2];

                // For Normal(μ, σ) prior: log p(x) = -0.5*(x-μ)²/σ² - log(σ) - 0.5*log(2π)
                // ∂/∂x = -(x-μ)/σ²
                let diff = builder.ins().fsub(param_value, mean);
                let sigma_sq = builder.ins().fmul(std, std);
                let neg_diff_over_sigma_sq = builder.ins().fdiv(diff, sigma_sq);
                let dparam = builder.ins().fneg(neg_diff_over_sigma_sq);

                // ∂/∂μ = (x-μ)/σ²
                let dmean = builder.ins().fneg(dparam);

                // ∂/∂σ = -1/σ + (x-μ)²/σ³
                let one = builder.ins().f64const(1.0);
                let inv_std = builder.ins().fdiv(one, std);
                let neg_inv_std = builder.ins().fneg(inv_std);
                let diff_sq = builder.ins().fmul(diff, diff);
                let std_cubed = builder.ins().fmul(sigma_sq, std);
                let term2 = builder.ins().fdiv(diff_sq, std_cubed);
                let dstd = builder.ins().fadd(neg_inv_std, term2);

                vec![
                    builder.ins().fmul(output_grad, dparam),
                    builder.ins().fmul(output_grad, dmean),
                    builder.ins().fmul(output_grad, dstd),
                ]
            }

            OpType::GammaPriorLogPdf => {
                // CRITICAL: Gamma distribution operates on CONSTRAINED values (positive)
                // input_vals[0] already contains the constrained value for prior operations
                let param_value = input_vals[0];
                let shape = input_vals[1];
                let rate = input_vals[2];

                // For Gamma(α, β) prior: log p(x) = α*log(β) - log(Γ(α)) + (α-1)*log(x) - β*x
                // ∂/∂x = (α-1)/x - β
                let one = builder.ins().f64const(1.0);
                let shape_minus_1 = builder.ins().fsub(shape, one);
                let term1 = builder.ins().fdiv(shape_minus_1, param_value);
                let dparam = builder.ins().fsub(term1, rate);

                // ∂/∂α = log(β) + log(x) - ψ(α) (simplified)
                let log_rate = emit_log_approx(builder, rate);
                let log_param = emit_log_approx(builder, param_value);
                let dshape = builder.ins().fadd(log_rate, log_param);

                // ∂/∂β = α/β - x
                let alpha_over_beta = builder.ins().fdiv(shape, rate);
                let drate = builder.ins().fsub(alpha_over_beta, param_value);

                vec![
                    builder.ins().fmul(output_grad, dparam),
                    builder.ins().fmul(output_grad, dshape),
                    builder.ins().fmul(output_grad, drate),
                ]
            }

            OpType::BetaPriorLogPdf => {
                // CRITICAL: Beta distribution operates on CONSTRAINED values in (0,1)
                // input_vals[0] already contains the constrained value for prior operations
                let param_value = input_vals[0];
                let alpha = input_vals[1];
                let beta = input_vals[2];

                // For Beta(α, β) prior: log p(x) = (α-1)*log(x) + (β-1)*log(1-x) - log(B(α,β))
                // ∂/∂x = (α-1)/x - (β-1)/(1-x)
                let one = builder.ins().f64const(1.0);
                let alpha_minus_1 = builder.ins().fsub(alpha, one);
                let beta_minus_1 = builder.ins().fsub(beta, one);
                let one_minus_x = builder.ins().fsub(one, param_value);

                let term1 = builder.ins().fdiv(alpha_minus_1, param_value);
                let term2 = builder.ins().fdiv(beta_minus_1, one_minus_x);
                let dparam = builder.ins().fsub(term1, term2);

                // ∂/∂α = log(x) (simplified)
                let log_param = emit_log_approx(builder, param_value);
                let dalpha = log_param;

                // ∂/∂β = log(1-x) (simplified)
                let log_one_minus_x = emit_log_approx(builder, one_minus_x);
                let dbeta = log_one_minus_x;

                vec![
                    builder.ins().fmul(output_grad, dparam),
                    builder.ins().fmul(output_grad, dalpha),
                    builder.ins().fmul(output_grad, dbeta),
                ]
            }

            OpType::UniformPriorLogPdf => {
                // For Uniform(a,b) prior: log p(x) = -log(b-a)
                // ∂/∂x = 0 (when inside bounds)
                // ∂/∂a = 1/(b-a)
                // ∂/∂b = -1/(b-a)
                let low = input_vals[1];
                let high = input_vals[2];

                let width = builder.ins().fsub(high, low);
                let one = builder.ins().f64const(1.0);
                let inv_width = builder.ins().fdiv(one, width);
                let neg_inv_width = builder.ins().fneg(inv_width);

                vec![
                    builder.ins().f64const(0.0),                    // ∂/∂x = 0
                    builder.ins().fmul(output_grad, inv_width),     // ∂/∂a = 1/(b-a)
                    builder.ins().fmul(output_grad, neg_inv_width), // ∂/∂b = -1/(b-a)
                ]
            }

            _ => {
                // For other operation types, return zero gradients for now
                input_vals.iter().map(|_| builder.ins().f64const(0.0)).collect()
            }
        }
    }
}
