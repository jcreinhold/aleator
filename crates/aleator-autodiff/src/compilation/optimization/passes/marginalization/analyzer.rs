//! Discrete variable analysis for marginalization opportunities.
//!
//! This module identifies discrete variables in computation graphs and analyzes
//! opportunities for analytical marginalization to enable proper HMC/NUTS sampling.

use cranelift_codegen::gimli::write::Expression;
use fxhash::{FxHashMap, FxHashSet};
use tracing::debug;

use crate::infrastructure::{
    distributions::{BernoulliFamily, BinomialFamily, NormalFamily},
    ir::{Expr, Graph, Node, NodeId},
};

/// Identifies discrete variables and analyzes marginalization opportunities.
///
/// This analyzer examines the computation graph to find discrete distributions
/// and determines the feasibility of analytical marginalization based on
/// support size, computational complexity, and conjugacy patterns.
pub struct DiscreteVariableAnalyzer {
    /// Nodes representing discrete variables or discrete distributions
    discrete_nodes: FxHashSet<NodeId>,
    /// Identified opportunities for analytical marginalization
    marginalization_opportunities: Vec<MarginalizationOpportunity>,
    /// Dependencies between variables (discrete -> continuous)
    variable_dependencies: FxHashMap<NodeId, Vec<NodeId>>,
    /// Statistics for reporting
    analysis_stats: AnalysisStats,
}

/// An opportunity to marginalize a discrete variable analytically.
#[derive(Debug, Clone)]
pub struct MarginalizationOpportunity {
    /// The discrete distribution node to marginalize
    pub discrete_node: NodeId,
    /// Size of discrete support (None if infinite/very large)
    pub support_size: Option<usize>,
    /// Computational complexity of marginalization
    pub complexity: MarginalizationComplexity,
    /// Nodes affected by this marginalization.
    /// Future use: Track dependencies for optimization ordering and debugging.
    #[allow(dead_code)]
    pub affected_nodes: Vec<NodeId>,
    /// Pattern type for conjugacy matching
    pub pattern: Option<ConjugatePattern>,
}

/// Classification of marginalization computational complexity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarginalizationComplexity {
    /// Very fast, should always marginalize (e.g., Bernoulli)
    Trivial,
    /// Moderately expensive but tractable (e.g., Categorical with K≤20)
    Moderate,
    /// Expensive but may be worth it (e.g., Binomial with large n)
    Expensive,
    /// Too expensive or infinite support (use mixed sampling)
    Intractable,
}

/// Recognized conjugate patterns for analytical marginalization.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConjugatePattern {
    /// Beta prior with Binomial likelihood
    BetaBinomial { beta_node: NodeId, binomial_node: NodeId },
    /// Gamma prior with Poisson likelihood
    GammaPoisson { gamma_node: NodeId, poisson_node: NodeId },
    /// Dirichlet prior with Categorical likelihood
    DirichletCategorical {
        dirichlet_node: NodeId,
        categorical_node: NodeId,
    },
    /// Beta prior with Geometric likelihood
    BetaGeometric { beta_node: NodeId, geometric_node: NodeId },
    /// `InverseGamma` prior with Normal likelihood (variance parameterization)
    InverseGammaNormal {
        inverse_gamma_node: NodeId,
        normal_node: NodeId,
    },
}

/// Analysis statistics for reporting and debugging.
#[derive(Debug, Default)]
pub struct AnalysisStats {
    total_nodes: usize,
    discrete_nodes: usize,
    trivial_opportunities: usize,
    moderate_opportunities: usize,
    expensive_opportunities: usize,
    intractable_nodes: usize,
    conjugate_patterns: usize,
}

impl DiscreteVariableAnalyzer {
    /// Create a new discrete variable analyzer.
    pub fn new() -> Self {
        Self {
            discrete_nodes: FxHashSet::default(),
            marginalization_opportunities: Vec::new(),
            variable_dependencies: FxHashMap::default(),
            analysis_stats: AnalysisStats::default(),
        }
    }

    /// Analyze a graph for discrete variables and marginalization opportunities.
    ///
    /// Returns true if any discrete variables were found that could benefit
    /// from marginalization.
    pub fn analyze(&mut self, graph: &Graph) -> bool {
        debug!(
            "Starting discrete variable analysis on graph with {} nodes",
            graph.nodes().count()
        );

        // Reset state for new analysis
        self.reset();
        self.analysis_stats.total_nodes = graph.nodes().count();

        // First pass: identify discrete distribution nodes
        self.identify_discrete_nodes(graph);

        // Second pass: analyze marginalization opportunities
        self.analyze_marginalization_opportunities(graph);

        // Third pass: detect conjugate patterns
        self.detect_conjugate_patterns(graph);

        let found_opportunities = !self.marginalization_opportunities.is_empty();

        debug!(
            "Discrete analysis complete: {} discrete nodes, {} opportunities ({} trivial, {} moderate, {} expensive, {} intractable), {} conjugate patterns",
            self.analysis_stats.discrete_nodes,
            self.marginalization_opportunities.len(),
            self.analysis_stats.trivial_opportunities,
            self.analysis_stats.moderate_opportunities,
            self.analysis_stats.expensive_opportunities,
            self.analysis_stats.intractable_nodes,
            self.analysis_stats.conjugate_patterns
        );

        found_opportunities
    }

    /// Get the identified marginalization opportunities.
    pub fn opportunities(&self) -> &[MarginalizationOpportunity] {
        &self.marginalization_opportunities
    }

    /// Get the set of discrete nodes.
    /// Future use: Debugging marginalization passes and understanding graph structure.
    #[allow(dead_code)]
    pub fn discrete_nodes(&self) -> &FxHashSet<NodeId> {
        &self.discrete_nodes
    }

    /// Get variable dependencies (discrete -> continuous).
    pub fn variable_dependencies(&self) -> &FxHashMap<NodeId, Vec<NodeId>> {
        &self.variable_dependencies
    }

    /// Get analysis statistics.
    /// Future use: Performance monitoring and optimization pass reporting.
    #[allow(dead_code)]
    pub fn stats(&self) -> &AnalysisStats {
        &self.analysis_stats
    }

    /// Reset internal state for new analysis.
    fn reset(&mut self) {
        self.discrete_nodes.clear();
        self.marginalization_opportunities.clear();
        self.variable_dependencies.clear();
        self.analysis_stats = AnalysisStats::default();
    }

    /// First pass: identify nodes that represent discrete distributions.
    fn identify_discrete_nodes(&mut self, graph: &Graph) {
        for (node_id, node) in graph.nodes() {
            if let Node::Computation { computation, .. } = node
                && Self::is_discrete_distribution_op(computation)
            {
                debug!("Found discrete distribution node: {:?} ({:?})", node_id, computation);
                self.discrete_nodes.insert(node_id);
                self.analysis_stats.discrete_nodes += 1;
            }
        }
    }

    /// Second pass: analyze each discrete node for marginalization feasibility.
    fn analyze_marginalization_opportunities(&mut self, graph: &Graph) {
        let discrete_nodes: Vec<_> = self.discrete_nodes.iter().copied().collect();
        for discrete_node in discrete_nodes {
            if let Some(opportunity) = self.create_marginalization_opportunity(discrete_node, graph) {
                match opportunity.complexity {
                    MarginalizationComplexity::Trivial => self.analysis_stats.trivial_opportunities += 1,
                    MarginalizationComplexity::Moderate => self.analysis_stats.moderate_opportunities += 1,
                    MarginalizationComplexity::Expensive => self.analysis_stats.expensive_opportunities += 1,
                    MarginalizationComplexity::Intractable => self.analysis_stats.intractable_nodes += 1,
                }

                self.marginalization_opportunities.push(opportunity);
            }
        }
    }

    /// Third pass: detect conjugate patterns that can be handled analytically.
    fn detect_conjugate_patterns(&mut self, graph: &Graph) {
        // Collect patterns first to avoid borrowing conflicts
        let mut patterns_found = Vec::new();

        // Check discrete distributions for conjugate patterns
        for opportunity in &self.marginalization_opportunities {
            if let Some(pattern) = self.find_conjugate_pattern(opportunity.discrete_node, graph) {
                debug!(
                    "Found conjugate pattern: {:?} for node {:?}",
                    pattern, opportunity.discrete_node
                );
                patterns_found.push((opportunity.discrete_node, pattern));
            }
        }

        // Also check continuous distributions for conjugate patterns (e.g., InverseGamma-Normal)
        for (node_id, node) in graph.nodes() {
            if let Node::Computation {
                expression: Expr::LogDensity { kind: NormalFamily, .. },
                ..
            } = node
                && let Some(pattern) = self.find_conjugate_pattern(node_id, graph)
            {
                debug!(
                    "Found continuous conjugate pattern: {:?} for node {:?}",
                    pattern, node_id
                );
                // Create an opportunity for continuous marginalization
                let opportunity = MarginalizationOpportunity {
                    discrete_node: node_id, // Using the Normal node as the "marginalized" node
                    complexity: MarginalizationComplexity::Moderate,
                    support_size: None,
                    affected_nodes: vec![],
                    pattern: Some(pattern.clone()),
                };
                self.marginalization_opportunities.push(opportunity);
                self.analysis_stats.conjugate_patterns += 1;
            }
        }

        // Apply patterns to opportunities for discrete patterns
        for (discrete_node, pattern) in patterns_found {
            for opportunity in &mut self.marginalization_opportunities {
                if opportunity.discrete_node == discrete_node {
                    opportunity.pattern = Some(pattern.clone());
                    self.analysis_stats.conjugate_patterns += 1;
                    break;
                }
            }
        }
    }

    /// Create a marginalization opportunity for a discrete node.
    fn create_marginalization_opportunity(
        &mut self,
        discrete_node: NodeId,
        graph: &Graph,
    ) -> Option<MarginalizationOpportunity> {
        let node = graph.get_node(discrete_node)?;

        if let Node::Computation { expression, inputs } = node {
            // Check if any inputs are observed data - if so, don't marginalize
            for &input_id in inputs {
                if graph.is_observed(input_id) {
                    tracing::debug!(
                        "Node {:?} has observed input {:?}, skipping marginalization",
                        discrete_node,
                        input_id
                    );
                    return None;
                }
            }

            // Also check if the node itself is marked as observed
            if graph.is_observed(discrete_node) {
                tracing::debug!("Node {:?} is observed, skipping marginalization", discrete_node);
                return None;
            }

            // Convert computation to OpType for legacy analysis
            let (support_size, complexity) = match expression.to_op_type() {
                Some(op) => self.analyze_discrete_distribution(&op, inputs, graph),
                None => {
                    // Can't analyze non-OpType computations
                    return None;
                }
            };
            let affected_nodes = self.find_affected_nodes(discrete_node, graph);

            // Track dependencies
            let continuous_deps = self.find_continuous_dependencies(discrete_node, graph);
            if !continuous_deps.is_empty() {
                self.variable_dependencies.insert(discrete_node, continuous_deps);
            }

            Some(MarginalizationOpportunity {
                discrete_node,
                support_size,
                complexity,
                affected_nodes,
                pattern: None, // Will be filled in later pass
            })
        } else {
            None
        }
    }

    /// Analyze the complexity of marginalizing a discrete distribution.
    fn analyze_discrete_distribution(
        &self,
        expr: &Expression,
        inputs: &[NodeId],
        graph: &Graph,
    ) -> (Option<usize>, MarginalizationComplexity) {
        match expr {
            Expr::LogDensity {
                kind: BernoulliFamily, ..
            } => {
                // Bernoulli: support size = 2, always trivial to marginalize
                (Some(2), MarginalizationComplexity::Trivial)
            }

            Expr::LogDensity {
                kind: BinomialFamily, ..
            } => {
                // Binomial: support size = n+1, complexity depends on n
                if let Some(support_size) = self.estimate_binomial_support_size(inputs, graph) {
                    let complexity = if support_size <= 10 {
                        MarginalizationComplexity::Trivial
                    } else if support_size <= 100 {
                        MarginalizationComplexity::Moderate
                    } else if support_size <= 1000 {
                        MarginalizationComplexity::Expensive
                    } else {
                        MarginalizationComplexity::Intractable
                    };
                    (Some(support_size), complexity)
                } else {
                    // Unknown n, assume expensive
                    (None, MarginalizationComplexity::Expensive)
                }
            }

            OpType::CategoricalLogPmf => {
                // Categorical: support size = K (number of categories)
                if let Some(support_size) = self.estimate_categorical_support_size(inputs, graph) {
                    let complexity = if support_size <= 5 {
                        MarginalizationComplexity::Trivial
                    } else if support_size <= 20 {
                        MarginalizationComplexity::Moderate
                    } else if support_size <= 100 {
                        MarginalizationComplexity::Expensive
                    } else {
                        MarginalizationComplexity::Intractable
                    };
                    (Some(support_size), complexity)
                } else {
                    // Unknown K, assume moderate
                    (None, MarginalizationComplexity::Moderate)
                }
            }

            OpType::GeometricLogPmf => {
                // Geometric: infinite support but may have conjugate patterns
                (None, MarginalizationComplexity::Expensive)
            }

            OpType::PoissonLogPmf => {
                // Poisson: infinite support but has conjugate patterns
                (None, MarginalizationComplexity::Expensive)
            }

            OpType::DiscreteUniformLogPmf => {
                // DiscreteUniform: support = high - low + 1
                if let Some(support_size) = self.estimate_discrete_uniform_support_size(inputs, graph) {
                    let complexity = if support_size <= 20 {
                        MarginalizationComplexity::Moderate
                    } else if support_size <= 100 {
                        MarginalizationComplexity::Expensive
                    } else {
                        MarginalizationComplexity::Intractable
                    };
                    (Some(support_size), complexity)
                } else {
                    (None, MarginalizationComplexity::Expensive)
                }
            }

            OpType::NegativeBinomialLogPmf => {
                // NegativeBinomial: infinite support
                (None, MarginalizationComplexity::Expensive)
            }

            _ => {
                // Unknown discrete distribution
                (None, MarginalizationComplexity::Intractable)
            }
        }
    }

    /// Find nodes that would be affected by marginalizing a discrete variable.
    fn find_affected_nodes(&self, discrete_node: NodeId, graph: &Graph) -> Vec<NodeId> {
        let mut affected = Vec::new();
        let mut visited = FxHashSet::default();
        let mut to_visit = vec![discrete_node];

        while let Some(node_id) = to_visit.pop() {
            if !visited.insert(node_id) {
                continue;
            }

            if let Some(dependents) = graph.get_dependents(node_id) {
                for &dep in dependents {
                    affected.push(dep);
                    to_visit.push(dep);
                }
            }
        }

        affected
    }

    /// Find continuous variables that this discrete variable depends on.
    fn find_continuous_dependencies(&self, discrete_node: NodeId, graph: &Graph) -> Vec<NodeId> {
        let mut continuous_deps = Vec::new();

        if let Some(node) = graph.get_node(discrete_node) {
            // Check the parameters of the discrete distribution (skip first input which is the observation)
            for (i, &input_id) in node.inputs().iter().enumerate() {
                if i > 0 && !self.discrete_nodes.contains(&input_id) {
                    // This is likely a continuous parameter (skip observation variable)
                    continuous_deps.push(input_id);
                }
            }
        }

        continuous_deps
    }

    /// Try to find a conjugate pattern for a distribution.
    fn find_conjugate_pattern(&self, node_id: NodeId, graph: &Graph) -> Option<ConjugatePattern> {
        if let Some(Node::Computation { computation, inputs }) = graph.get_node(node_id) {
            // Convert computation back to OpType for pattern matching
            if let Some(op) = computation.to_op_type() {
                match op {
                    OpType::BinomialLogPmf => {
                        // Check if the observation (first input) is observed data
                        if !inputs.is_empty() && graph.is_observed(inputs[0]) {
                            tracing::debug!(
                                "Binomial node {:?} has observed data {:?}, not creating conjugate pattern",
                                node_id,
                                inputs[0]
                            );
                            return None;
                        }

                        // Look for Beta prior on the probability parameter
                        if inputs.len() >= 3 {
                            let p_param = inputs[2]; // binomial(x, n, p)
                            if let Some(beta_node) = self.find_beta_prior(p_param, graph) {
                                return Some(ConjugatePattern::BetaBinomial {
                                    beta_node,
                                    binomial_node: node_id,
                                });
                            }
                        }
                    }

                    OpType::PoissonLogPmf => {
                        // Check if the observation (first input) is observed data
                        if !inputs.is_empty() && graph.is_observed(inputs[0]) {
                            tracing::debug!(
                                "Poisson node {:?} has observed data {:?}, not creating conjugate pattern",
                                node_id,
                                inputs[0]
                            );
                            return None;
                        }

                        // Look for Gamma prior on the lambda parameter
                        if inputs.len() >= 2 {
                            let lambda_param = inputs[1]; // poisson(x, lambda)
                            if let Some(gamma_node) = self.find_gamma_prior(lambda_param, graph) {
                                return Some(ConjugatePattern::GammaPoisson {
                                    gamma_node,
                                    poisson_node: node_id,
                                });
                            }
                        }
                    }

                    OpType::NormalLogPdf => {
                        // Check if the observation (first input) is observed data
                        if !inputs.is_empty() && graph.is_observed(inputs[0]) {
                            tracing::debug!(
                                "Normal node {:?} has observed data {:?}, not creating InverseGamma-Normal conjugate pattern",
                                node_id,
                                inputs[0]
                            );
                            return None;
                        }

                        // Look for InverseGamma prior on the variance parameter
                        // Normal(x, mean, std) where std = sqrt(variance)
                        if inputs.len() >= 3 {
                            let std_param = inputs[2]; // normal(x, mean, std)
                            // Check if std comes from a sqrt operation
                            if let Some(Node::Computation {
                                computation:
                                    crate::infrastructure::ir::Expr::Math(crate::infrastructure::ir::MathOp::Sqrt),
                                inputs: sqrt_inputs,
                            }) = graph.get_node(std_param)
                                && !sqrt_inputs.is_empty()
                            {
                                let variance_param = sqrt_inputs[0];
                                if let Some(inverse_gamma_node) = self.find_inverse_gamma_prior(variance_param, graph) {
                                    return Some(ConjugatePattern::InverseGammaNormal {
                                        inverse_gamma_node,
                                        normal_node: node_id,
                                    });
                                }
                            }
                        }
                    }

                    OpType::CategoricalLogPmf => {
                        // Check if the observation is observed data
                        if !inputs.is_empty() && graph.is_observed(inputs[0]) {
                            tracing::debug!(
                                "Categorical node {:?} has observed data, not creating conjugate pattern",
                                node_id
                            );
                            return None;
                        }

                        // Look for Dirichlet prior on probability vector
                        // This is more complex as it involves vector parameters
                        // For now, skip this pattern
                    }

                    OpType::GeometricLogPmf => {
                        // Check if the observation is observed data
                        if !inputs.is_empty() && graph.is_observed(inputs[0]) {
                            tracing::debug!(
                                "Geometric node {:?} has observed data, not creating conjugate pattern",
                                node_id
                            );
                            return None;
                        }

                        // Look for Beta prior on the probability parameter
                        if inputs.len() >= 2 {
                            let p_param = inputs[1]; // geometric(x, p)
                            if let Some(beta_node) = self.find_beta_prior(p_param, graph) {
                                return Some(ConjugatePattern::BetaGeometric {
                                    beta_node,
                                    geometric_node: node_id,
                                });
                            }
                        }
                    }

                    _ => {}
                }
            } // Close the if let Some(op) block
        }

        None
    }

    /// Look for a Beta distribution node that generates the given parameter.
    fn find_beta_prior(&self, param_node: NodeId, graph: &Graph) -> Option<NodeId> {
        // Traverse backwards to find if this parameter comes from a Beta distribution
        self.find_distribution_source(param_node, &OpType::BetaLogPdf, graph)
    }

    /// Look for a Gamma distribution node that generates the given parameter.
    fn find_gamma_prior(&self, param_node: NodeId, graph: &Graph) -> Option<NodeId> {
        // Traverse backwards to find if this parameter comes from a Gamma distribution
        self.find_distribution_source(param_node, &OpType::GammaLogPdf, graph)
    }

    /// Look for an `InverseGamma` distribution node that generates the given parameter.
    fn find_inverse_gamma_prior(&self, param_node: NodeId, graph: &Graph) -> Option<NodeId> {
        // Traverse backwards to find if this parameter comes from an InverseGamma distribution
        self.find_distribution_source(param_node, &OpType::InverseGammaLogPdf, graph)
    }

    /// Find the source distribution for a parameter by traversing backwards.
    fn find_distribution_source(&self, param_node: NodeId, target_op: &OpType, graph: &Graph) -> Option<NodeId> {
        // Look for distributions where param_node is the first input (the sampled variable)
        // This represents p ~ Distribution(params)
        for (node_id, node) in graph.nodes() {
            if let Node::Computation { computation, inputs } = node
                && computation.to_op_type() == Some(target_op.clone())
                && !inputs.is_empty()
                && inputs[0] == param_node
            {
                return Some(node_id);
            }
        }
        None
    }

    /// Estimate support size for Binomial distribution.
    fn estimate_binomial_support_size(&self, inputs: &[NodeId], graph: &Graph) -> Option<usize> {
        if inputs.len() >= 2 {
            // Try to extract n parameter (second input: binomial(x, n, p))
            if let Some(Node::Constant(n)) = graph.get_node(inputs[1])
                && *n >= 0.0
                && n.fract() == 0.0
            {
                return Some(*n as usize + 1);
            }
        }
        None
    }

    /// Estimate support size for Categorical distribution.
    fn estimate_categorical_support_size(&self, inputs: &[NodeId], _graph: &Graph) -> Option<usize> {
        // Categorical has variable number of probability parameters
        // inputs[0] is x, rest are probabilities
        if inputs.len() > 1 { Some(inputs.len() - 1) } else { None }
    }

    /// Estimate support size for `DiscreteUniform` distribution.
    fn estimate_discrete_uniform_support_size(&self, inputs: &[NodeId], graph: &Graph) -> Option<usize> {
        if inputs.len() >= 3 {
            // Try to extract low and high parameters: discrete_uniform(x, low, high)
            let low_node = graph.get_node(inputs[1]);
            let high_node = graph.get_node(inputs[2]);

            if let (Some(Node::Constant(low)), Some(Node::Constant(high))) = (low_node, high_node)
                && low.fract() == 0.0
                && high.fract() == 0.0
                && *high >= *low
            {
                return Some((*high as i32 - *low as i32 + 1) as usize);
            }
        }
        None
    }

    /// Check if a node should be marginalized based on observation status.
    fn should_marginalize_node(&self, node_id: NodeId, graph: &Graph) -> bool {
        // Don't marginalize observed data
        if graph.is_observed(node_id) {
            tracing::debug!("Node {:?} is observed data, skipping marginalization", node_id);
            return false;
        }

        // Don't marginalize if it's the first input (observation) to a distribution
        if let Some(Node::Computation { inputs, .. }) = graph.get_node(node_id) {
            for &input_id in inputs {
                if graph.is_observed(input_id) {
                    tracing::debug!(
                        "Node {:?} has observed input {:?}, skipping marginalization",
                        node_id,
                        input_id
                    );
                    return false;
                }
            }
        }

        true
    }

    /// Check if a computation represents a discrete distribution.
    fn is_discrete_distribution_op(computation: &crate::infrastructure::ir::Expr) -> bool {
        use crate::infrastructure::distributions::DistributionKind;
        use crate::infrastructure::ir::Expr;

        matches!(
            computation,
            Expr::LogDensity {
                kind: DistributionKind::Bernoulli,
                ..
            } | Expr::LogDensity {
                kind: DistributionKind::Binomial,
                ..
            } | Expr::LogDensity {
                kind: DistributionKind::Categorical,
                ..
            } | Expr::LogDensity {
                kind: DistributionKind::DiscreteUniform,
                ..
            } | Expr::LogDensity {
                kind: DistributionKind::Geometric,
                ..
            } | Expr::LogDensity {
                kind: DistributionKind::NegativeBinomial,
                ..
            } | Expr::LogDensity {
                kind: DistributionKind::Poisson,
                ..
            } | Expr::LogDensity {
                kind: DistributionKind::Multinomial,
                ..
            }
        )
    }
}

impl Default for DiscreteVariableAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_identifies_bernoulli_as_trivial() {
        let mut builder = GraphBuilder::new();

        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let p = builder.add_parameter(1, Constraint::UnitInterval);
        let bernoulli = builder.add_expression(OpType::BernoulliLogPmf, vec![x, p]);
        builder.mark_as_log_pdf_term(bernoulli);

        let graph = builder.build().unwrap();
        let mut analyzer = DiscreteVariableAnalyzer::new();

        assert!(analyzer.analyze(&graph));

        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1);
        assert_eq!(opportunities[0].complexity, MarginalizationComplexity::Trivial);
        assert_eq!(opportunities[0].support_size, Some(2));
    }

    #[test]
    fn test_observed_data_not_marginalized() {
        // Create a graph with observed Poisson data
        let mut builder = GraphBuilder::new();

        // Prior: λ ~ Gamma(2, 1)
        let lambda = builder.add_parameter(0, Constraint::Positive);
        let alpha = builder.add_constant(2.0);
        let beta = builder.add_constant(1.0);
        let gamma_pdf = builder.add_expression(OpType::GammaLogPdf, vec![lambda, alpha, beta]);
        builder.mark_as_log_pdf_term(gamma_pdf);

        // Observed data: x ~ Poisson(λ)
        let observed_value = builder.add_constant(5.0);
        builder.mark_as_observed(observed_value); // Mark as observed!
        let poisson_pmf = builder.add_expression(OpType::PoissonLogPmf, vec![observed_value, lambda]);
        builder.mark_as_log_pdf_term(poisson_pmf);

        let graph = builder.build().unwrap();
        let mut analyzer = DiscreteVariableAnalyzer::new();
        analyzer.analyze(&graph);

        // Should NOT find marginalization opportunities because data is observed
        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 0, "Should not marginalize observed data");
    }

    #[test]
    fn test_latent_discrete_is_marginalized() {
        // Create a graph with latent Poisson variable
        let mut builder = GraphBuilder::new();

        // Prior: λ ~ Gamma(2, 1)
        let lambda = builder.add_parameter(0, Constraint::Positive);
        let alpha = builder.add_constant(2.0);
        let beta = builder.add_constant(1.0);
        let gamma_pdf = builder.add_expression(OpType::GammaLogPdf, vec![lambda, alpha, beta]);
        builder.mark_as_log_pdf_term(gamma_pdf);

        // Latent variable: z ~ Poisson(λ)
        let z = builder.add_parameter(1, Constraint::Unconstrained); // Latent, not observed
        let poisson_pmf = builder.add_expression(OpType::PoissonLogPmf, vec![z, lambda]);
        builder.mark_as_log_pdf_term(poisson_pmf);

        let graph = builder.build().unwrap();
        let mut analyzer = DiscreteVariableAnalyzer::new();
        analyzer.analyze(&graph);

        // Should find marginalization opportunity for latent discrete variable
        let opportunities = analyzer.opportunities();
        assert!(!opportunities.is_empty(), "Should marginalize latent discrete variable");
    }

    #[test]
    fn test_identifies_binomial_complexity_by_size() {
        // Test small binomial (n=5)
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let n = builder.add_constant(5.0);
        let p = builder.add_parameter(1, Constraint::UnitInterval);
        let binomial = builder.add_expression(OpType::BinomialLogPmf, vec![x, n, p]);
        builder.mark_as_log_pdf_term(binomial);

        let graph = builder.build().unwrap();
        let mut analyzer = DiscreteVariableAnalyzer::new();

        assert!(analyzer.analyze(&graph));
        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1);
        assert_eq!(opportunities[0].complexity, MarginalizationComplexity::Trivial);
        assert_eq!(opportunities[0].support_size, Some(6)); // n+1
    }

    #[test]
    fn test_detects_beta_binomial_conjugacy() {
        let mut builder = GraphBuilder::new();

        // Create Beta(2, 3) prior
        let alpha = builder.add_constant(2.0);
        let beta_param = builder.add_constant(3.0);
        let p = builder.add_parameter(0, Constraint::UnitInterval);
        let beta_dist = builder.add_expression(OpType::BetaLogPdf, vec![p, alpha, beta_param]);
        builder.mark_as_log_pdf_term(beta_dist);

        // Create Binomial likelihood
        let x = builder.add_parameter(1, Constraint::Unconstrained);
        let n = builder.add_constant(10.0);
        let binomial = builder.add_expression(OpType::BinomialLogPmf, vec![x, n, p]);
        builder.mark_as_log_pdf_term(binomial);

        let graph = builder.build().unwrap();
        let mut analyzer = DiscreteVariableAnalyzer::new();

        assert!(analyzer.analyze(&graph));

        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1);

        if let Some(ConjugatePattern::BetaBinomial {
            beta_node,
            binomial_node,
        }) = &opportunities[0].pattern
        {
            assert_eq!(*binomial_node, binomial);
            assert_eq!(*beta_node, beta_dist);
        } else {
            panic!("Expected BetaBinomial conjugate pattern");
        }
    }

    #[test]
    fn test_finds_variable_dependencies() {
        let mut builder = GraphBuilder::new();

        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let lambda = builder.add_parameter(1, Constraint::Positive);
        let poisson = builder.add_expression(OpType::PoissonLogPmf, vec![x, lambda]);
        builder.mark_as_log_pdf_term(poisson);

        let graph = builder.build().unwrap();
        let mut analyzer = DiscreteVariableAnalyzer::new();

        analyzer.analyze(&graph);

        let deps = analyzer.variable_dependencies();
        assert!(deps.contains_key(&poisson));
        assert_eq!(deps[&poisson], vec![lambda]);
    }
}
