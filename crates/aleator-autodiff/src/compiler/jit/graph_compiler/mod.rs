//! Direct graph-to-Cranelift compiler for automatic differentiation.
//!
//! This compiler generates machine code directly from computation graphs,
//! preserving the dependency structure needed for correct reverse-mode AD.
//!
//! # Module Structure
//!
//! This module is split into focused submodules following the "Simple Made Easy" principle:
//! - `analysis`: Parameter analysis and SIMD optimization planning
//! - `transforms`: Constraint transformations (positive, unit interval)
//! - `forward`: Forward pass emission for value computation
//! - `backward`: Backward pass for gradient computation
//!
//! Each module has a single, clear responsibility while the main module
//! orchestrates their interaction.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)] // Bounds checked by graph construction
#![allow(clippy::undocumented_unsafe_blocks)] // JIT compilation is inherently unsafe

mod analysis;
mod backward;
mod forward;
mod transforms;

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use tracing::{debug, instrument, trace};

use crate::compiler::config::CompilerConfig;
use crate::compiler::graphs::graph::ComputationGraph;
use crate::compiler::graphs::nodes::{Constraint, Node, NodeId};
use crate::compiler::jit::distributions::ParameterInfo;
use crate::compiler::jit::native_bridge::{NativeFunctionIds, NativeFunctionRegistry};
use crate::compiler::jit::stack_slot_pool::StackSlotPool;

use self::analysis::{ParameterPlan, analyze_parameters, simd_threshold};
use self::backward::emit_backward_pass;
use self::forward::emit_operation;
use self::transforms::emit_constraint_transform;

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
///
/// # Why This Design
///
/// We chose direct graph-to-Cranelift compilation over alternatives like:
/// - Intermediate bytecode: Would add complexity without performance benefit
/// - LLVM: Too heavyweight for our needs, longer compile times
/// - Interpreter: Orders of magnitude slower for gradient computation
///
/// This approach gives us fast compilation and near-native performance.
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
                        &run.constraint,
                        unconstrained,
                        &mut self.module,
                        self.native_functions.as_ref(),
                        &mut self.slot_pool,
                    );
                    constrained_values.insert(node_id, constrained);

                    // Accumulate jacobian
                    total_log_jacobian = builder.ins().fadd(total_log_jacobian, jacobian);
                }
            }
        }

        (unconstrained_values, constrained_values, total_log_jacobian)
    }

    /// Compile a computation graph to machine code.
    ///
    /// This performs:
    /// 1. Parameter analysis to identify SIMD opportunities
    /// 2. Forward pass to compute values and log probability
    /// 3. Reverse pass to compute gradients via backpropagation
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
        let param_plan = analyze_parameters(graph);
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
                    let value = emit_operation(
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
                        crate::compiler::graphs::nodes::OpType::NormalLogPdf { .. }
                            | crate::compiler::graphs::nodes::OpType::GammaLogPdf { .. }
                            | crate::compiler::graphs::nodes::OpType::BetaLogPdf { .. }
                            | crate::compiler::graphs::nodes::OpType::BernoulliLogPmf { .. }
                            | crate::compiler::graphs::nodes::OpType::UniformLogPdf { .. }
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
        emit_backward_pass(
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
}
