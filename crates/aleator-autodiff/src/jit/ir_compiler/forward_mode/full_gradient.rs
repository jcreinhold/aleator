//! Full gradient computation using forward-mode AD.
//!
//! This module orchestrates the computation of the complete gradient vector
//! by internally iterating through all seed vectors.
//!
//! # Design Rationale
//!
//! We compute the full gradient by running forward-mode AD once for each parameter.
//! While this requires O(n) passes through the graph (vs O(1) for reverse mode),
//! it's simpler to implement correctly and avoids the complexity of backpropagation.
//!
//! The key insight that fixed our earlier bugs: we must apply constraint
//! transformations before propagating derivatives, not after.

use cranelift::prelude::*;
use cranelift_module::Module;

use super::directional::compute_directional_derivative;
use crate::infrastructure::ir::Graph;
use crate::jit::native_bridge::NativeFunctionIds;

/// Emit forward-mode code that computes the full gradient vector.
///
/// This generates code that:
/// 1. Computes all partial derivatives by running forward-mode AD for each parameter
/// 2. Stores gradients in the output array
/// 3. Stores constrained parameter values in the constrained output array
/// 4. Returns the log probability (including Jacobian adjustments)
pub fn emit_forward_mode_full_gradient(
    builder: &mut FunctionBuilder<'_>,
    graph: &Graph,
    params_ptr: Value,
    grad_ptr: Value,
    constrained_ptr: Value,
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> Value {
    let num_params = graph.num_parameters();

    tracing::debug!(
        num_params = num_params,
        "Emitting forward-mode full gradient computation"
    );

    // We'll store the log probability from the first computation
    let mut log_prob = builder.ins().f64const(0.0);

    // Get topological order once (same for all seeds)
    let ordered_nodes = graph.topological_order().expect("Graph should not have cycles");

    // Store constrained values during first pass
    // We need to compute them once and store for all parameters
    let mut first_pass = true;

    // For each parameter, compute its gradient component
    for seed_idx in 0..num_params {
        // Compute the directional derivative for this seed
        let (seed_log_prob, seed_gradient) = compute_directional_derivative(
            builder,
            graph,
            params_ptr,
            seed_idx,
            &ordered_nodes,
            module,
            native_functions,
        );

        // Store the gradient for this parameter
        let offset = builder.ins().iconst(types::I64, (seed_idx as i64) * 8);
        let addr = builder.ins().iadd(grad_ptr, offset);
        builder.ins().store(MemFlags::trusted(), seed_gradient, addr, 0);

        // On first iteration, save log probability and compute constrained values
        if first_pass {
            log_prob = seed_log_prob;
            first_pass = false;

            // Also need to store constrained parameter values
            // This is done during the directional computation
            emit_constrained_params_storage(builder, graph, params_ptr, constrained_ptr);
        }
    }

    tracing::debug!("Forward-mode full gradient computation complete");

    log_prob
}

/// Store constrained parameter values.
///
/// This is called once during the first directional derivative computation
/// to store the constrained values for all parameters.
fn emit_constrained_params_storage(
    builder: &mut FunctionBuilder<'_>,
    graph: &Graph,
    params_ptr: Value,
    constrained_ptr: Value,
) {
    use super::super::transforms::emit_constraint_transform_ir;

    for (_, idx, constraint) in graph.parameters() {
        // Load unconstrained value
        let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
        let addr = builder.ins().iadd(params_ptr, offset);
        let unconstrained = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);

        // Apply constraint transformation (we only need the constrained value, not jacobian)
        let (constrained, _jacobian) = emit_constraint_transform_ir(builder, constraint, unconstrained);

        // Store constrained value
        let constrained_addr = builder.ins().iadd(constrained_ptr, offset);
        builder
            .ins()
            .store(MemFlags::trusted(), constrained, constrained_addr, 0);
    }
}
