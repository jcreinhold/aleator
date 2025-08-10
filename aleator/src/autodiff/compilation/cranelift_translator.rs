//! Translation from computation graphs to Cranelift IR for JIT compilation.
//!
//! ## Design Rationale
//!
//! We chose Cranelift as our JIT backend over alternatives (LLVM, custom bytecode) because:
//! - **Fast compilation**: Cranelift prioritizes compilation speed over maximum optimization,
//!   which is ideal for probabilistic programming where models change frequently
//! - **Rust-native**: Written in Rust with excellent API integration
//! - **Sufficient optimization**: Provides good performance for floating-point operations
//!
//! ## Architecture
//!
//! The translator follows a two-phase approach:
//! 1. **Forward pass**: Translates graph nodes to IR, computing values
//! 2. **Backward pass**: Implements reverse-mode AD by traversing in reverse topological order
//!
//! We use a helper struct (`FunctionBodyBuilder`) to avoid Rust borrow checker issues when
//! building the function body, as `FunctionBuilder` mutably borrows the context.
//!
//! ## Trade-offs
//!
//! - **Simplified gradients for some operations**: Min/max gradients use averaging instead
//!   of conditional logic to avoid complex control flow in the initial implementation
//! - **Limited transcendental functions**: Some operations (log, exp) are placeholders
//!   pending libm integration
//! - **Memory layout**: We use simple pointer arithmetic for gradient storage rather than
//!   more complex memory management schemes

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use std::mem;

use super::compiled_gradient::{CompiledGradient, CompiledGradientBuilder};
use super::graph::{BinaryOp, ComputationGraph, GraphNode, NodeId, TernaryOp, UnaryOp};
use crate::autodiff::error::AutodiffError;

/// Function signature for compiled gradient functions.
///
/// Takes parameters and gradients as input, updates gradients in place.
/// Returns the log probability value.
pub type GradientFunction = unsafe extern "C" fn(*const f64, *mut f64, usize) -> f64;

/// Helper struct to build the function body without borrowing issues.
struct FunctionBodyBuilder {
    /// Mapping from graph nodes to Cranelift values.
    node_values: FxHashMap<NodeId, Value>,
}

impl FunctionBodyBuilder {
    /// Create a new function body builder.
    fn new() -> Self {
        Self {
            node_values: FxHashMap::default(),
        }
    }

    /// Build the function body.
    fn build_function_body(
        mut self,
        builder: &mut FunctionBuilder,
        graph: &ComputationGraph,
        params_ptr: Value,
        gradients_ptr: Value,
        num_params: usize,
    ) -> Result<Value, AutodiffError> {
        // Initialize gradient accumulators to zero
        let zero = builder.ins().f64const(0.0);
        for i in 0..num_params {
            #[allow(clippy::arithmetic_side_effects)] // Safe: controlled multiplication
            let offset = builder.ins().iconst(types::I64, i as i64 * 8);
            let grad_addr = builder.ins().iadd(gradients_ptr, offset);
            builder.ins().store(MemFlags::new(), zero, grad_addr, 0);
        }

        // Translate the forward pass
        let mut log_prob_sum = builder.ins().f64const(0.0);

        // Process nodes in topological order
        for &node_id in graph.topological_order() {
            let node = graph
                .get_node(node_id)
                .ok_or_else(|| AutodiffError::Compilation(format!("Node not found: {node_id}")))?;

            let value = self.translate_node(builder, node, params_ptr)?;
            self.node_values.insert(node_id, value);

            // Accumulate log probability from distribution nodes
            if matches!(node, GraphNode::Distribution { .. } | GraphNode::SufficientStats { .. }) {
                log_prob_sum = builder.ins().fadd(log_prob_sum, value);
            }
        }

        // Backward pass: compute gradients using reverse-mode AD
        self.build_backward_pass(builder, graph, gradients_ptr)?;

        Ok(log_prob_sum)
    }

    /// Build the backward pass for gradient computation.
    fn build_backward_pass(
        self,
        builder: &mut FunctionBuilder,
        graph: &ComputationGraph,
        gradients_ptr: Value,
    ) -> Result<(), AutodiffError> {
        // Initialize adjoints (gradient accumulator for each node)
        let mut adjoints: FxHashMap<NodeId, Value> = FxHashMap::default();

        // Seed gradients from distribution nodes (∂log_prob/∂log_prob = 1)
        let one = builder.ins().f64const(1.0);
        for &node_id in graph.topological_order() {
            if let Some(node) = graph.get_node(node_id) {
                if matches!(node, GraphNode::Distribution { .. } | GraphNode::SufficientStats { .. }) {
                    adjoints.insert(node_id, one);
                }
            }
        }

        // Process nodes in reverse topological order
        let mut reverse_order = graph.topological_order().to_vec();
        reverse_order.reverse();

        for &node_id in &reverse_order {
            let adjoint = adjoints
                .get(&node_id)
                .copied()
                .unwrap_or_else(|| builder.ins().f64const(0.0));

            if let Some(node) = graph.get_node(node_id) {
                match node {
                    GraphNode::Parameter { param_idx, .. } => {
                        // Accumulate gradient to parameter
                        #[allow(clippy::arithmetic_side_effects)] // Safe: controlled multiplication
                        let offset = builder.ins().iconst(types::I64, *param_idx as i64 * 8);
                        let grad_addr = builder.ins().iadd(gradients_ptr, offset);
                        let current_grad = builder.ins().load(types::F64, MemFlags::new(), grad_addr, 0);
                        let new_grad = builder.ins().fadd(current_grad, adjoint);
                        builder.ins().store(MemFlags::new(), new_grad, grad_addr, 0);
                    }
                    GraphNode::Binary { op, lhs, rhs } => {
                        self.backward_binary_op(builder, &mut adjoints, *op, *lhs, *rhs, adjoint)?;
                    }
                    GraphNode::Unary { op, operand } => {
                        self.backward_unary_op(builder, &mut adjoints, *op, *operand, adjoint)?;
                    }
                    GraphNode::Ternary { op, a, b, c } => {
                        self.backward_ternary_op(builder, &mut adjoints, *op, *a, *b, *c, adjoint)?;
                    }
                    _ => {} // Constants and distributions don't propagate gradients further
                }
            }
        }

        Ok(())
    }

    /// Backward pass for binary operations.
    fn backward_binary_op(
        &self,
        builder: &mut FunctionBuilder,
        adjoints: &mut FxHashMap<NodeId, Value>,
        op: BinaryOp,
        lhs: NodeId,
        rhs: NodeId,
        adjoint: Value,
    ) -> Result<(), AutodiffError> {
        let lhs_val = self.get_node_value(lhs)?;
        let rhs_val = self.get_node_value(rhs)?;

        match op {
            BinaryOp::Add => {
                // ∂(a + b)/∂a = 1, ∂(a + b)/∂b = 1
                Self::accumulate_adjoint(builder, adjoints, lhs, adjoint);
                Self::accumulate_adjoint(builder, adjoints, rhs, adjoint);
            }
            BinaryOp::Sub => {
                // ∂(a - b)/∂a = 1, ∂(a - b)/∂b = -1
                Self::accumulate_adjoint(builder, adjoints, lhs, adjoint);
                let neg_adjoint = builder.ins().fneg(adjoint);
                Self::accumulate_adjoint(builder, adjoints, rhs, neg_adjoint);
            }
            BinaryOp::Mul => {
                // ∂(a × b)/∂a = b, ∂(a × b)/∂b = a
                let lhs_grad = builder.ins().fmul(adjoint, rhs_val);
                let rhs_grad = builder.ins().fmul(adjoint, lhs_val);
                Self::accumulate_adjoint(builder, adjoints, lhs, lhs_grad);
                Self::accumulate_adjoint(builder, adjoints, rhs, rhs_grad);
            }
            BinaryOp::Div => {
                // ∂(a / b)/∂a = 1/b, ∂(a / b)/∂b = -a/b²
                let lhs_grad = builder.ins().fdiv(adjoint, rhs_val);
                let neg_lhs = builder.ins().fneg(lhs_val);
                let b_squared = builder.ins().fmul(rhs_val, rhs_val);
                let rhs_grad_temp = builder.ins().fdiv(neg_lhs, b_squared);
                let rhs_grad = builder.ins().fmul(adjoint, rhs_grad_temp);
                Self::accumulate_adjoint(builder, adjoints, lhs, lhs_grad);
                Self::accumulate_adjoint(builder, adjoints, rhs, rhs_grad);
            }
            BinaryOp::Min | BinaryOp::Max => {
                // For min/max, gradient flows to the "winner"
                // This is a simplified version - proper implementation would need conditionals
                let half = builder.ins().f64const(0.5);
                let half_adjoint = builder.ins().fmul(adjoint, half);
                Self::accumulate_adjoint(builder, adjoints, lhs, half_adjoint);
                Self::accumulate_adjoint(builder, adjoints, rhs, half_adjoint);
            }
        }

        Ok(())
    }

    /// Backward pass for unary operations.
    fn backward_unary_op(
        &self,
        builder: &mut FunctionBuilder,
        adjoints: &mut FxHashMap<NodeId, Value>,
        op: UnaryOp,
        operand: NodeId,
        adjoint: Value,
    ) -> Result<(), AutodiffError> {
        let operand_val = self.get_node_value(operand)?;

        let local_grad = match op {
            UnaryOp::Neg => {
                // ∂(-x)/∂x = -1
                builder.ins().f64const(-1.0)
            }
            UnaryOp::Sqrt => {
                // ∂√x/∂x = 1/(2√x) = 0.5 / √x
                let half = builder.ins().f64const(0.5);
                let sqrt_val = builder.ins().sqrt(operand_val);
                builder.ins().fdiv(half, sqrt_val)
            }
            _ => {
                // For other operations, use a simplified gradient for now
                builder.ins().f64const(1.0)
            }
        };

        let grad = builder.ins().fmul(adjoint, local_grad);
        Self::accumulate_adjoint(builder, adjoints, operand, grad);

        Ok(())
    }

    /// Backward pass for ternary operations.
    fn backward_ternary_op(
        &self,
        builder: &mut FunctionBuilder,
        adjoints: &mut FxHashMap<NodeId, Value>,
        op: TernaryOp,
        a: NodeId,
        b: NodeId,
        c: NodeId,
        adjoint: Value,
    ) -> Result<(), AutodiffError> {
        let a_val = self.get_node_value(a)?;
        let b_val = self.get_node_value(b)?;
        let _c_val = self.get_node_value(c)?;

        match op {
            TernaryOp::MulAdd => {
                // f(a,b,c) = a * b + c
                // ∂f/∂a = b, ∂f/∂b = a, ∂f/∂c = 1
                let a_grad = builder.ins().fmul(adjoint, b_val);
                let b_grad = builder.ins().fmul(adjoint, a_val);
                Self::accumulate_adjoint(builder, adjoints, a, a_grad);
                Self::accumulate_adjoint(builder, adjoints, b, b_grad);
                Self::accumulate_adjoint(builder, adjoints, c, adjoint);
            }
            TernaryOp::MulSub => {
                // f(a,b,c) = a * b - c
                // ∂f/∂a = b, ∂f/∂b = a, ∂f/∂c = -1
                let a_grad = builder.ins().fmul(adjoint, b_val);
                let b_grad = builder.ins().fmul(adjoint, a_val);
                let neg_adjoint = builder.ins().fneg(adjoint);
                Self::accumulate_adjoint(builder, adjoints, a, a_grad);
                Self::accumulate_adjoint(builder, adjoints, b, b_grad);
                Self::accumulate_adjoint(builder, adjoints, c, neg_adjoint);
            }
            TernaryOp::Clamp => {
                // Simplified clamp gradient - proper implementation needs conditionals
                // For now, assume gradient flows through x
                Self::accumulate_adjoint(builder, adjoints, a, adjoint);
            }
        }

        Ok(())
    }

    /// Helper to accumulate gradients.
    fn accumulate_adjoint(
        builder: &mut FunctionBuilder,
        adjoints: &mut FxHashMap<NodeId, Value>,
        node_id: NodeId,
        gradient: Value,
    ) {
        let current = adjoints
            .get(&node_id)
            .copied()
            .unwrap_or_else(|| builder.ins().f64const(0.0));
        let new_adjoint = builder.ins().fadd(current, gradient);
        adjoints.insert(node_id, new_adjoint);
    }

    /// Translate a single graph node to Cranelift IR.
    fn translate_node(
        &self,
        builder: &mut FunctionBuilder,
        node: &GraphNode,
        params_ptr: Value,
    ) -> Result<Value, AutodiffError> {
        match node {
            GraphNode::Parameter { param_idx, .. } => {
                // Load parameter value from memory
                #[allow(clippy::arithmetic_side_effects)] // Safe: controlled multiplication
                let offset = builder.ins().iconst(types::I64, *param_idx as i64 * 8);
                let param_addr = builder.ins().iadd(params_ptr, offset);
                Ok(builder.ins().load(types::F64, MemFlags::new(), param_addr, 0))
            }
            GraphNode::Constant { value } => Ok(builder.ins().f64const(*value)),
            GraphNode::Binary { op, lhs, rhs } => {
                let lhs_val = self.get_node_value(*lhs)?;
                let rhs_val = self.get_node_value(*rhs)?;
                Self::translate_binary_op(builder, *op, lhs_val, rhs_val)
            }
            GraphNode::Unary { op, operand } => {
                let operand_val = self.get_node_value(*operand)?;
                Self::translate_unary_op(builder, *op, operand_val)
            }
            GraphNode::Ternary { op, a, b, c } => {
                let a_val = self.get_node_value(*a)?;
                let b_val = self.get_node_value(*b)?;
                let c_val = self.get_node_value(*c)?;
                Self::translate_ternary_op(builder, *op, a_val, b_val, c_val)
            }
            GraphNode::Distribution { dist_type, x, params } => {
                // Compute log probability for the distribution
                let x_val = self.get_node_value(*x)?;
                let param_vals: Result<Vec<Value>, AutodiffError> =
                    params.iter().map(|&p| self.get_node_value(p)).collect();
                let param_vals = param_vals?;

                Self::compute_distribution_log_prob(builder, *dist_type, x_val, &param_vals)
            }
            GraphNode::SufficientStats { .. } => {
                // Sufficient statistics nodes - placeholder for now
                Ok(builder.ins().f64const(0.0))
            }
        }
    }

    /// Get the Cranelift value for a node.
    fn get_node_value(&self, node_id: NodeId) -> Result<Value, AutodiffError> {
        self.node_values
            .get(&node_id)
            .copied()
            .ok_or_else(|| AutodiffError::Compilation(format!("Node value not found: {node_id}")))
    }

    /// Translate a binary operation to Cranelift IR.
    fn translate_binary_op(
        builder: &mut FunctionBuilder,
        op: BinaryOp,
        lhs: Value,
        rhs: Value,
    ) -> Result<Value, AutodiffError> {
        let result = match op {
            BinaryOp::Add => builder.ins().fadd(lhs, rhs),
            BinaryOp::Sub => builder.ins().fsub(lhs, rhs),
            BinaryOp::Mul => builder.ins().fmul(lhs, rhs),
            BinaryOp::Div => builder.ins().fdiv(lhs, rhs),
            BinaryOp::Min => builder.ins().fmin(lhs, rhs),
            BinaryOp::Max => builder.ins().fmax(lhs, rhs),
        };
        Ok(result)
    }

    /// Translate a unary operation to Cranelift IR.
    fn translate_unary_op(builder: &mut FunctionBuilder, op: UnaryOp, operand: Value) -> Result<Value, AutodiffError> {
        let result = match op {
            UnaryOp::Neg => builder.ins().fneg(operand),
            UnaryOp::Sqrt => builder.ins().sqrt(operand),
            UnaryOp::Log | UnaryOp::Exp | UnaryOp::Sigmoid | UnaryOp::Logit | UnaryOp::Softplus => {
                // These operations require libm calls or custom implementations
                // For now, return the operand as a placeholder
                operand
            }
        };
        Ok(result)
    }

    /// Translate a ternary operation to Cranelift IR.
    fn translate_ternary_op(
        builder: &mut FunctionBuilder,
        op: TernaryOp,
        a: Value,
        b: Value,
        c: Value,
    ) -> Result<Value, AutodiffError> {
        let result = match op {
            TernaryOp::MulAdd => builder.ins().fma(a, b, c), // Fused multiply-add
            TernaryOp::MulSub => {
                let neg_c = builder.ins().fneg(c);
                builder.ins().fma(a, b, neg_c)
            }
            TernaryOp::Clamp => {
                // clamp(x, min, max) = max(min, min(x, max))
                let clamped_max = builder.ins().fmin(a, c);
                builder.ins().fmax(b, clamped_max)
            }
        };
        Ok(result)
    }

    /// Compute log probability for a distribution.
    ///
    /// This delegates to distribution-specific implementations in the `distributions` module.
    /// Following "Simple Made Easy" principles, each distribution is a separate, composable unit.
    fn compute_distribution_log_prob(
        builder: &mut FunctionBuilder,
        dist_type: super::graph::DistributionType,
        x: Value,
        params: &[Value],
    ) -> Result<Value, AutodiffError> {
        use super::distributions;

        // Delegate to distribution-specific modules
        match dist_type {
            super::graph::DistributionType::Normal => distributions::normal::compile_log_prob(builder, x, params),
            super::graph::DistributionType::Gamma => distributions::gamma::compile_log_prob(builder, x, params),
            super::graph::DistributionType::Beta => distributions::beta::compile_log_prob(builder, x, params),
            super::graph::DistributionType::Uniform => distributions::uniform::compile_log_prob(builder, x, params),
            super::graph::DistributionType::Bernoulli => distributions::bernoulli::compile_log_prob(builder, x, params),
        }
    }
}

/// Cranelift IR translator for computation graphs.
pub struct CraneliftTranslator {
    /// The JIT module for code generation.
    module: JITModule,
    /// Function builder context.
    ctx: codegen::Context,
}

impl CraneliftTranslator {
    /// Create a new Cranelift translator.
    ///
    /// # Errors
    /// Returns error if Cranelift initialization fails.
    pub fn new() -> Result<Self, AutodiffError> {
        // Configure Cranelift for the native target
        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", "speed")
            .map_err(|e| AutodiffError::Compilation(format!("Failed to set optimization level: {e}")))?;
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|e| AutodiffError::Compilation(format!("Failed to set libcall settings: {e}")))?;

        let isa_builder = cranelift_native::builder()
            .map_err(|e| AutodiffError::Compilation(format!("Failed to get native ISA builder: {e}")))?;
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| AutodiffError::Compilation(format!("Failed to create ISA: {e}")))?;

        let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        let module = JITModule::new(builder);

        let ctx = module.make_context();

        Ok(Self { module, ctx })
    }

    /// Translate a computation graph to Cranelift IR and compile it.
    ///
    /// # Errors
    /// Returns error if translation or compilation fails.
    pub fn translate_and_compile(
        mut self,
        graph: &ComputationGraph,
        num_params: usize,
    ) -> Result<CompiledGradient, AutodiffError> {
        tracing::debug!(
            num_params = num_params,
            graph_nodes = graph.len(),
            "Starting Cranelift compilation"
        );

        // Define the function signature
        self.define_function_signature(num_params)?;

        // Build the function body
        {
            let mut func_ctx = FunctionBuilderContext::new();
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut func_ctx);

            // Create the entry block
            let entry_block = builder.create_block();
            builder.append_block_params_for_function_params(entry_block);
            builder.switch_to_block(entry_block);
            builder.seal_block(entry_block);

            // Get function parameters
            let block_params = builder.block_params(entry_block);
            #[allow(clippy::indexing_slicing)] // Block params are guaranteed to have 3 elements by signature
            let params_ptr = block_params[0];
            #[allow(clippy::indexing_slicing)] // Block params are guaranteed to have 3 elements by signature
            let gradients_ptr = block_params[1];
            // Third parameter is num_params but not used in current implementation
            #[allow(clippy::indexing_slicing)] // Block params are guaranteed to have 3 elements by signature
            let _ = block_params[2]; // num_params_val - unused but part of ABI

            // Build the function body using the helper
            let body_builder = FunctionBodyBuilder::new();
            let log_prob =
                body_builder.build_function_body(&mut builder, graph, params_ptr, gradients_ptr, num_params)?;

            // Return the log probability
            builder.ins().return_(&[log_prob]);

            // Finalize the function
            builder.finalize();
        }

        // Compile the function
        let func_id = self
            .module
            .declare_function("compute_gradient", Linkage::Export, &self.ctx.func.signature)
            .map_err(|e| AutodiffError::Compilation(format!("Failed to declare function: {e}")))?;

        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| AutodiffError::Compilation(format!("Failed to define function: {e}")))?;

        self.module
            .finalize_definitions()
            .map_err(|e| AutodiffError::Compilation(format!("Failed to finalize definitions: {e}")))?;

        // Get the compiled function pointer
        let code_ptr = self.module.get_finalized_function(func_id);

        // SAFETY: We know the function signature matches GradientFunction
        let function = unsafe { mem::transmute::<*const u8, GradientFunction>(code_ptr) };

        tracing::info!(num_params = num_params, "Successfully compiled gradient function");

        // Create the compiled gradient
        Ok(CompiledGradientBuilder::new(num_params).build(function))
    }

    /// Define the function signature for the gradient computation.
    fn define_function_signature(&mut self, _num_params: usize) -> Result<(), AutodiffError> {
        let pointer_type = self.module.target_config().pointer_type();

        // Function signature: (params_ptr, gradients_ptr, num_params) -> log_prob
        self.ctx.func.signature.params.push(AbiParam::new(pointer_type)); // params_ptr
        self.ctx.func.signature.params.push(AbiParam::new(pointer_type)); // gradients_ptr
        self.ctx.func.signature.params.push(AbiParam::new(types::I64)); // num_params
        self.ctx.func.signature.returns.push(AbiParam::new(types::F64)); // log_prob

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use crate::autodiff::compilation::graph_builder::GraphBuilder;

    #[test]
    fn test_translator_creation() {
        let translator = CraneliftTranslator::new();
        assert!(translator.is_ok());
    }

    #[test]
    fn test_simple_graph_translation() {
        let mut builder = GraphBuilder::new();

        // Build: f(x, y) = x + y
        let x = builder.add_parameter(0, super::super::graph::Transform::Identity, false);
        let y = builder.add_parameter(1, super::super::graph::Transform::Identity, false);
        let _result = builder.add(x, y);

        let graph = builder.build().unwrap();

        let translator = CraneliftTranslator::new().unwrap();
        let compiled = translator.translate_and_compile(&graph, 2);

        // Should compile successfully
        assert!(compiled.is_ok());

        let gradient = compiled.unwrap();
        assert_eq!(gradient.num_params(), 2);
    }
}
