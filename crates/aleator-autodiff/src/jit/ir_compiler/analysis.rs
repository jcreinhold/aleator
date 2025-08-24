//! Parameter analysis and SIMD optimization planning for graph compilation.
//!
//! This module analyzes computation graphs to identify optimal parameter processing
//! strategies, including identification of consecutive parameter runs suitable for
//! SIMD batch operations.

use cranelift::prelude::*;
use cranelift_module::Module;
use fxhash::FxHashMap;
use std::collections::BTreeMap;
use tracing::debug;

use super::math::emit_log_approx;
use crate::infrastructure::ir::{Constraint, Graph, NodeId};
use crate::jit::native_bridge::NativeFunctionIds;
// TODO: Use these safety helpers when we can emit runtime checks in Cranelift IR
#[allow(unused_imports)]
use crate::jit::safety_helpers::{verify_simd_alignment, verify_vectorized_bounds};

/// Describes a contiguous run of parameters with the same constraint.
#[derive(Debug, Clone)]
pub struct ParameterRun {
    /// The constraint type for this run
    pub constraint: Constraint,
    /// Starting parameter index in the input array
    pub start_idx: usize,
    /// Number of consecutive parameters
    pub count: usize,
    /// `NodeIds` for value mapping (in parameter index order)
    pub node_ids: Vec<NodeId>,
}

/// Compile-time plan for processing parameters efficiently.
#[derive(Debug)]
pub struct ParameterPlan {
    /// Runs of consecutive same-constraint parameters
    pub runs: Vec<ParameterRun>,
}

/// Analyze graph parameters to find optimal processing order.
///
/// We extract all parameter nodes, sort them by index for sequential memory access,
/// and identify consecutive runs of parameters with the same constraint.
/// This allows us to use SIMD batch processing for runs that are large enough.
pub fn analyze_parameters(graph: &Graph) -> ParameterPlan {
    // Use BTreeMap to automatically sort by parameter index
    let mut params_by_idx: BTreeMap<usize, (NodeId, Constraint)> = BTreeMap::new();

    // Extract all parameter nodes using the new iterator
    for (node_id, idx, constraint) in graph.parameters() {
        debug!(
            "analyze_parameters: Found parameter NodeId({:?}) at index {}",
            node_id, idx
        );
        params_by_idx.insert(idx, (node_id, constraint));
    }

    let total_params = params_by_idx.len();
    debug!("Found {} parameters in graph: {:?}", total_params, params_by_idx);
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
        runs.iter().map(|r| (r.constraint, r.count)).collect::<Vec<_>>()
    );

    ParameterPlan { runs }
}

/// Get the minimum batch size for SIMD processing based on platform.
pub fn simd_threshold() -> usize {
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
pub fn process_parameter_run_simd<M: Module>(
    builder: &mut FunctionBuilder,
    run: &ParameterRun,
    params_ptr: Value,
    unconstrained_values: &mut FxHashMap<NodeId, Value>,
    constrained_values: &mut FxHashMap<NodeId, Value>,
    total_log_jacobian: &mut Value,
    module: &mut M,
    native_functions: &NativeFunctionIds,
) {
    debug!(
        "Processing SIMD batch: {} {:?} params starting at index {}",
        run.count, run.constraint, run.start_idx
    );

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
        .stack_addr(module.target_config().pointer_type(), output_slot, 0);
    let count = builder
        .ins()
        .iconst(module.target_config().pointer_type(), run.count as i64);

    // Call appropriate batch function
    let func_id = match run.constraint {
        Constraint::Positive => native_functions.exp_batch,
        Constraint::UnitInterval => native_functions.sigmoid_batch,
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

    let func_ref = module.declare_func_in_func(func_id, builder.func);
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
