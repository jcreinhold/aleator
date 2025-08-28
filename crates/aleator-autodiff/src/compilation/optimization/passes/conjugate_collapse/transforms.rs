//! Transformation functions for conjugate collapse.
//!
//! This module contains the actual transformation logic for updating
//! parameters when collapsing conjugate prior-likelihood pairs.

use crate::infrastructure::distributions::DistributionKind;
use crate::infrastructure::ir::{Expr, Graph, MathOp, Node, NodeId};

/// Apply conjugate transformation to create analytical posterior.
pub fn apply_conjugate_transform(graph: &mut Graph, prior_id: NodeId, likelihood_id: NodeId, observation: f64) -> bool {
    // Extract distribution kinds and parameters from both nodes
    let (prior_kind, prior_params, likelihood_kind, likelihood_params) = match (
        graph.get_node(prior_id).cloned(),
        graph.get_node(likelihood_id).cloned(),
    ) {
        (
            Some(Node::RandomVariable {
                distribution_kind: prior_kind,
                parameters: prior_params,
                ..
            }),
            Some(Node::RandomVariable {
                distribution_kind: likelihood_kind,
                parameters: likelihood_params,
                ..
            }),
        ) => (prior_kind, prior_params, likelihood_kind, likelihood_params),
        _ => return false,
    };

    // Apply the appropriate conjugate formula based on distribution kinds
    match (prior_kind, likelihood_kind) {
        // Beta-Binomial conjugacy
        // Beta(alpha, beta) prior with Binomial(n, p) likelihood
        (DistributionKind::Beta, DistributionKind::Binomial) => {
            if prior_params.len() >= 2 && likelihood_params.len() >= 2 {
                let alpha = prior_params[0];
                let beta = prior_params[1];
                let n = likelihood_params[0]; // n is first param in Binomial
                apply_beta_binomial_transform(graph, prior_id, likelihood_id, alpha, beta, n, observation)
            } else {
                false
            }
        }

        // Beta-Bernoulli conjugacy (special case of Beta-Binomial with n=1)
        // Beta(alpha, beta) prior with Bernoulli(p) likelihood
        (DistributionKind::Beta, DistributionKind::Bernoulli) => {
            if prior_params.len() >= 2 {
                let alpha = prior_params[0];
                let beta = prior_params[1];
                apply_beta_bernoulli_transform(graph, prior_id, likelihood_id, alpha, beta, observation)
            } else {
                false
            }
        }

        // Gamma-Poisson conjugacy
        // Gamma(shape, rate) prior with Poisson(lambda) likelihood
        (DistributionKind::Gamma, DistributionKind::Poisson) => {
            if prior_params.len() >= 2 {
                let shape = prior_params[0];
                let rate = prior_params[1];
                apply_gamma_poisson_transform(graph, prior_id, likelihood_id, shape, rate, observation)
            } else {
                false
            }
        }

        // Gamma-Exponential conjugacy
        // Gamma(shape, rate) prior with Exponential(rate) likelihood
        (DistributionKind::Gamma, DistributionKind::Exponential) => {
            if prior_params.len() >= 2 {
                let shape = prior_params[0];
                let rate = prior_params[1];
                apply_gamma_exponential_transform(graph, prior_id, likelihood_id, shape, rate, observation)
            } else {
                false
            }
        }

        // Normal-Normal conjugacy (known variance case)
        // Normal(mean, std) prior with Normal(mean, std) likelihood
        (DistributionKind::Normal, DistributionKind::Normal) => {
            if prior_params.len() >= 2 && likelihood_params.len() >= 2 {
                let prior_mean = prior_params[0];
                let prior_std = prior_params[1];
                let likelihood_std = likelihood_params[1]; // std is second param in Normal
                apply_normal_normal_transform(
                    graph,
                    prior_id,
                    likelihood_id,
                    prior_mean,
                    prior_std,
                    likelihood_std,
                    observation,
                )
            } else {
                false
            }
        }

        _ => false, // Not a recognized conjugate pair
    }
}

// Individual transformation functions

fn apply_beta_binomial_transform(
    graph: &mut Graph,
    prior_id: NodeId,
    likelihood_id: NodeId,
    alpha: NodeId,
    beta: NodeId,
    n: NodeId,
    x: f64,
) -> bool {
    // Posterior: Beta(α + x, β + n - x)
    let x_const = add_constant(graph, x);
    let new_alpha = add_nodes(graph, alpha, x_const);

    let n_minus_x = {
        if let Some(Node::Constant(n_val)) = graph.get_node(n) {
            add_constant(graph, n_val - x)
        } else {
            // n is not constant, create subtraction node
            let x_const = add_constant(graph, x);
            subtract_nodes(graph, n, x_const)
        }
    };
    let new_beta = add_nodes(graph, beta, n_minus_x);

    // Replace prior with posterior
    graph.update_node_in_place(
        prior_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Beta,
            parameters: vec![new_alpha, new_beta],
            is_observed: false,
            observed_value: None,
        },
    );

    // Remove likelihood node
    graph.remove_node(likelihood_id);
    true
}

fn apply_beta_bernoulli_transform(
    graph: &mut Graph,
    prior_id: NodeId,
    likelihood_id: NodeId,
    alpha: NodeId,
    beta: NodeId,
    x: f64,
) -> bool {
    // Posterior: Beta(α + x, β + 1 - x) where x ∈ {0, 1}
    let new_alpha = if x > 0.5 {
        // x = 1
        add_constant_to_node(graph, alpha, 1.0)
    } else {
        // x = 0
        alpha
    };

    let new_beta = if x > 0.5 {
        // x = 1
        beta
    } else {
        // x = 0
        add_constant_to_node(graph, beta, 1.0)
    };

    graph.update_node_in_place(
        prior_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Beta,
            parameters: vec![new_alpha, new_beta],
            is_observed: false,
            observed_value: None,
        },
    );

    graph.remove_node(likelihood_id);
    true
}

fn apply_gamma_poisson_transform(
    graph: &mut Graph,
    prior_id: NodeId,
    likelihood_id: NodeId,
    shape: NodeId,
    rate: NodeId,
    x: f64,
) -> bool {
    // Posterior: Gamma(α + x, β + 1)
    let new_shape = add_constant_to_node(graph, shape, x);
    let new_rate = add_constant_to_node(graph, rate, 1.0);

    graph.update_node_in_place(
        prior_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Gamma,
            parameters: vec![new_shape, new_rate],
            is_observed: false,
            observed_value: None,
        },
    );

    graph.remove_node(likelihood_id);
    true
}

fn apply_gamma_exponential_transform(
    graph: &mut Graph,
    prior_id: NodeId,
    likelihood_id: NodeId,
    shape: NodeId,
    rate: NodeId,
    x: f64,
) -> bool {
    // Posterior: Gamma(α + 1, β + x)
    let new_shape = add_constant_to_node(graph, shape, 1.0);
    let new_rate = add_constant_to_node(graph, rate, x);

    graph.update_node_in_place(
        prior_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Gamma,
            parameters: vec![new_shape, new_rate],
            is_observed: false,
            observed_value: None,
        },
    );

    graph.remove_node(likelihood_id);
    true
}

fn apply_normal_normal_transform(
    graph: &mut Graph,
    prior_id: NodeId,
    likelihood_id: NodeId,
    prior_mean: NodeId,
    prior_std: NodeId,
    likelihood_std: NodeId,
    x: f64,
) -> bool {
    // Convert to precision parameterization
    let prior_prec = reciprocal_squared(graph, prior_std);
    let likelihood_prec = reciprocal_squared(graph, likelihood_std);

    // Posterior precision: τ_post = τ_prior + τ_likelihood
    let post_prec = add_nodes(graph, prior_prec, likelihood_prec);

    // Posterior mean: μ_post = (τ_prior * μ_prior + τ_likelihood * x) / τ_post
    let weighted_prior = multiply_nodes(graph, prior_prec, prior_mean);
    let x_const = add_constant(graph, x);
    let weighted_obs = multiply_nodes(graph, likelihood_prec, x_const);
    let numerator = add_nodes(graph, weighted_prior, weighted_obs);
    let post_mean = divide_nodes(graph, numerator, post_prec);

    // Convert precision back to standard deviation
    let post_std = sqrt_reciprocal(graph, post_prec);

    graph.update_node_in_place(
        prior_id,
        Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![post_mean, post_std],
            is_observed: false,
            observed_value: None,
        },
    );

    graph.remove_node(likelihood_id);
    true
}

// Helper functions for graph manipulation

pub fn add_constant(graph: &mut Graph, value: f64) -> NodeId {
    let id = graph.next_node_id();
    graph.add_node(id, Node::Constant(value));
    id
}

pub fn add_constant_to_node(graph: &mut Graph, node: NodeId, value: f64) -> NodeId {
    let const_id = add_constant(graph, value);
    add_nodes(graph, node, const_id)
}

pub fn add_nodes(graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
    let id = graph.next_node_id();
    graph.add_node(
        id,
        Node::Computation {
            expression: Expr::Math(MathOp::Add),
            inputs: vec![a, b],
        },
    );
    id
}

pub fn subtract_nodes(graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
    let id = graph.next_node_id();
    graph.add_node(
        id,
        Node::Computation {
            expression: Expr::Math(MathOp::Sub),
            inputs: vec![a, b],
        },
    );
    id
}

pub fn multiply_nodes(graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
    let id = graph.next_node_id();
    graph.add_node(
        id,
        Node::Computation {
            expression: Expr::Math(MathOp::Mul),
            inputs: vec![a, b],
        },
    );
    id
}

pub fn divide_nodes(graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
    let id = graph.next_node_id();
    graph.add_node(
        id,
        Node::Computation {
            expression: Expr::Math(MathOp::Div),
            inputs: vec![a, b],
        },
    );
    id
}

pub fn reciprocal_squared(graph: &mut Graph, node: NodeId) -> NodeId {
    // 1/x^2 = (1/x)^2
    let inv = graph.next_node_id();
    graph.add_node(
        inv,
        Node::Computation {
            expression: Expr::Math(MathOp::Inv),
            inputs: vec![node],
        },
    );

    let squared = graph.next_node_id();
    graph.add_node(
        squared,
        Node::Computation {
            expression: Expr::Math(MathOp::Mul),
            inputs: vec![inv, inv],
        },
    );

    squared
}

pub fn sqrt_reciprocal(graph: &mut Graph, node: NodeId) -> NodeId {
    // sqrt(1/x) = 1/sqrt(x) but we compute as sqrt(1/x) for stability
    let inv = graph.next_node_id();
    graph.add_node(
        inv,
        Node::Computation {
            expression: Expr::Math(MathOp::Inv),
            inputs: vec![node],
        },
    );

    let sqrt = graph.next_node_id();
    graph.add_node(
        sqrt,
        Node::Computation {
            expression: Expr::Math(MathOp::Sqrt),
            inputs: vec![inv],
        },
    );

    sqrt
}
