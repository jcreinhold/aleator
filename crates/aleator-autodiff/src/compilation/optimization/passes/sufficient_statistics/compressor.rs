//! Compression algorithms for different distribution types.
//!
//! This module contains the actual compression logic for transforming
//! groups of IID observations into sufficient statistics.

use crate::infrastructure::distributions::DistributionKind;
use crate::infrastructure::ir::{ComputationPattern, Expr, Graph, MathOp, Node, NodeId, OpType};
use fxhash::FxHashSet;

/// Compress Normal observations using sample mean.
pub fn compress_normal_observations(graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
    if params.len() != 2 {
        return;
    }

    let mean_param = params[0];
    let std_param = params[1];

    // Compute sufficient statistics
    let n = observations.len() as f64;
    let sum: f64 = observations.iter().map(|(_, v)| v).sum();
    let sample_mean = sum / n;

    // Create new std for sample mean: σ/√n
    let sqrt_n_id = graph.next_node_id();
    graph.add_node(sqrt_n_id, Node::Constant(n.sqrt()));

    let new_std = graph.next_node_id();
    graph.add_node(
        new_std,
        Node::Computation {
            expression: Expr::Math(MathOp::Div),
            inputs: vec![std_param, sqrt_n_id],
        },
    );

    // Create single observation of sample mean
    let summary_id = graph.next_node_id();
    graph.add_node(
        summary_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![mean_param, new_std],
            is_observed: true,
            observed_value: Some(sample_mean),
        },
    );

    // Remove original observations and update pattern
    replace_observations_with_summary(graph, observations, summary_id);
}

/// Compress Exponential observations using sum.
pub fn compress_exponential_observations(graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
    if params.len() != 1 {
        return;
    }

    let rate_param = params[0];

    // For exponential, the sum follows Gamma(n, rate)
    let n = observations.len() as f64;
    let sum: f64 = observations.iter().map(|(_, v)| v).sum();

    let n_id = graph.next_node_id();
    graph.add_node(n_id, Node::Constant(n));

    // Create Gamma observation
    let summary_id = graph.next_node_id();
    graph.add_node(
        summary_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Gamma,
            parameters: vec![n_id, rate_param],
            is_observed: true,
            observed_value: Some(sum),
        },
    );

    replace_observations_with_summary(graph, observations, summary_id);
}

/// Compress Poisson observations using sum.
pub fn compress_poisson_observations(graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
    if params.len() != 1 {
        return;
    }

    let rate_param = params[0];

    // Sum of Poisson(λ) is Poisson(nλ)
    let n = observations.len() as f64;
    let sum: f64 = observations.iter().map(|(_, v)| v).sum();

    let n_id = graph.next_node_id();
    graph.add_node(n_id, Node::Constant(n));

    let n_rate = graph.next_node_id();
    graph.add_node(
        n_rate,
        Node::Computation {
            expression: Expr::Math(MathOp::Mul),
            inputs: vec![n_id, rate_param],
        },
    );

    // Create summary Poisson observation
    let summary_id = graph.next_node_id();
    graph.add_node(
        summary_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Poisson,
            parameters: vec![n_rate],
            is_observed: true,
            observed_value: Some(sum),
        },
    );

    replace_observations_with_summary(graph, observations, summary_id);
}

/// Compress Gamma observations (placeholder for future implementation).
pub fn compress_gamma_observations(_graph: &mut Graph, params: &[NodeId], _observations: &[(NodeId, f64)]) {
    if params.len() != 2 {}

    // For Gamma, sufficient statistics are (n, Σxᵢ, Σlog(xᵢ))
    // This is complex to represent in our current framework
    // TODO: Implement when we have better support for log operations
}

/// Compress Beta observations (placeholder for future implementation).
pub fn compress_beta_observations(_graph: &mut Graph, params: &[NodeId], _observations: &[(NodeId, f64)]) {
    if params.len() != 2 {
        return;
    }

    // For Beta, sufficient statistics are (n, Σlog(xᵢ), Σlog(1-xᵢ))
    // This is complex to represent in our current framework
    // TODO: Implement when we have better support for log operations
    tracing::debug!("Beta sufficient statistics compression not yet implemented");
}

/// Compress Bernoulli observations using sum (count of successes).
pub fn compress_bernoulli_observations(graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
    if params.len() != 1 {
        return;
    }

    let p_param = params[0];

    // For Bernoulli, sum follows Binomial(n, p)
    let n = observations.len() as f64;
    let sum: f64 = observations.iter().map(|(_, v)| v).sum();

    let n_id = graph.next_node_id();
    graph.add_node(n_id, Node::Constant(n));

    // Create Binomial observation for the sum
    let summary_id = graph.next_node_id();
    graph.add_node(
        summary_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Binomial,
            parameters: vec![n_id, p_param],
            is_observed: true,
            observed_value: Some(sum),
        },
    );

    replace_observations_with_summary(graph, observations, summary_id);
}

/// Compress Binomial observations using sum.
pub fn compress_binomial_observations(graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
    if params.len() != 2 {
        return;
    }

    let n_param = params[0];
    let p_param = params[1];

    // For Binomial(n,p), sum follows Binomial(k*n, p) where k is number of observations
    // Only valid if all observations have the same n
    let sum: f64 = observations.iter().map(|(_, v)| v).sum();
    let k = observations.len() as f64;

    // Create k*n
    let k_id = graph.next_node_id();
    graph.add_node(k_id, Node::Constant(k));

    let total_n = graph.next_node_id();
    graph.add_node(
        total_n,
        Node::Computation {
            expression: Expr::Math(MathOp::Mul),
            inputs: vec![n_param, k_id],
        },
    );

    // Create Binomial observation for the sum
    let summary_id = graph.next_node_id();
    graph.add_node(
        summary_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Binomial,
            parameters: vec![total_n, p_param],
            is_observed: true,
            observed_value: Some(sum),
        },
    );

    replace_observations_with_summary(graph, observations, summary_id);
}

/// Compress Uniform observations using min and max.
pub fn compress_uniform_observations(graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
    if params.len() != 2 {
        return;
    }

    // For Uniform, sufficient statistics are (min, max) of observations
    // The order statistics have a known distribution
    // For simplicity, we keep the original observations but could optimize further

    // Log that we're not compressing Uniform for now
    tracing::debug!(
        "Uniform sufficient statistics compression not fully implemented (keeping {} observations)",
        observations.len()
    );

    // In the future, we could use Beta distributions for the order statistics
}

/// Replace original observations with the summary statistic.
fn replace_observations_with_summary(graph: &mut Graph, observations: &[(NodeId, f64)], summary_id: NodeId) {
    // Collect observation IDs
    let obs_ids: FxHashSet<_> = observations.iter().map(|(id, _)| *id).collect();

    // Remove original observations
    for &obs_id in &obs_ids {
        graph.remove_node(obs_id);
    }

    // Update log_pdf_terms in the computation pattern
    if let ComputationPattern::LogProbAccumulation { ref mut log_pdf_terms } = graph.pattern {
        // Remove old observations
        log_pdf_terms.retain(|id| !obs_ids.contains(id));
        // Add summary
        if !log_pdf_terms.contains(&summary_id) {
            log_pdf_terms.push(summary_id);
        }
    }
}
