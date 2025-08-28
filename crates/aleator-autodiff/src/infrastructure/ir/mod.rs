//! Shared intermediate representation for automatic differentiation.
//!
//! This module provides a common graph representation that can be used
//! by different differentiation slices, promoting consistency while
//! allowing each slice to optimize for its specific needs.

use crate::infrastructure::distributions::DistributionKind;
use fxhash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;
use std::fmt;

// Core types module
mod types;
pub use types::{Constraint, NodeId, OpType};

// Hierarchical computation types
mod expressions;
pub use expressions::{Expr, MarginalOp, MathOp};

// Invariant checking module
pub mod invariants;

/// A node in the computation graph.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// A parameter (model input).
    Parameter {
        /// Parameter index in the input array.
        index: usize,
        /// Constraint on this parameter.
        constraint: Constraint,
    },
    /// A constant value.
    Constant(f64),
    /// A computation node.
    /// Uses the hierarchical Computation type for better exhaustiveness checking.
    Computation {
        /// The computation to perform.
        expression: Expr,
        /// Input node IDs.
        inputs: Vec<NodeId>,
    },
    /// A random variable with a probability distribution.
    /// This represents a random variable, not a log-pdf computation.
    ///
    /// Using the unified distribution system, we store the distribution kind
    /// and its parameters as node IDs. This eliminates the need for a separate
    /// Distribution enum and ensures consistency across all layers.
    RandomVariable {
        /// Which distribution family this random variable follows.
        distribution_kind: DistributionKind,
        /// Parameters of the distribution as node IDs.
        /// The number and meaning of parameters depends on `distribution_kind`.
        /// For example, Normal has [mean, std], Beta has [alpha, beta].
        parameters: Vec<NodeId>,
        /// Whether this variable is observed (has data).
        is_observed: bool,
        /// The observed value, if any.
        observed_value: Option<f64>,
    },
}

impl Node {
    /// Get the inputs of this node (empty for parameters and constants).
    pub fn inputs(&self) -> &[NodeId] {
        match self {
            Self::Computation { inputs, .. } => inputs,
            Self::Constant { .. } | Self::Parameter { .. } | Self::RandomVariable { .. } => &[], // RandomVariable inputs are handled via distribution.inputs()
        }
    }

    /// Get all inputs including those from distributions.
    pub fn all_inputs(&self) -> Vec<NodeId> {
        match self {
            Self::Computation { inputs, .. } => inputs.clone(),
            Self::RandomVariable { parameters, .. } => parameters.clone(),
            Self::Constant { .. } | Self::Parameter { .. } => vec![],
        }
    }
}

/// Describes the computation pattern of the graph.
/// This determines how gradients flow during backpropagation.
#[derive(Debug, Clone)]
pub enum ComputationPattern {
    /// Direct output computation (e.g., f(x) = x^2).
    /// The gradient flows from a specific output node.
    #[allow(dead_code)] // Reserved for future direct computation features
    DirectOutput {
        /// The node that produces the final output.
        output_node: NodeId,
    },
    /// Log probability accumulation for probabilistic models.
    /// Multiple log PDFs are accumulated into an implicit total.
    LogProbAccumulation {
        /// Nodes that compute log PDFs to be summed.
        /// These are NOT independent outputs - they contribute to a single accumulated value.
        log_pdf_terms: Vec<NodeId>,
    },
}

impl Default for ComputationPattern {
    fn default() -> Self {
        Self::LogProbAccumulation {
            log_pdf_terms: Vec::new(),
        }
    }
}

/// A simplified computation graph for shared use.
///
/// This is a deep module that encapsulates graph complexity behind a simple interface.
/// The internal structure maintains three synchronized data structures (nodes, dependencies, dependents)
/// but presents a clean API that automatically maintains invariants.
#[derive(Debug, Clone)]
pub struct Graph {
    /// All nodes in the graph.
    nodes: FxHashMap<NodeId, Node>,
    /// Explicit parameter registry: index -> `NodeId`.
    /// Using `BTreeMap` for deterministic iteration and O(log n) lookups.
    parameter_registry: BTreeMap<usize, NodeId>,
    /// Edges from nodes to their dependents.
    dependents: FxHashMap<NodeId, Vec<NodeId>>,
    /// Edges from nodes to their dependencies.
    dependencies: FxHashMap<NodeId, Vec<NodeId>>,
    /// The computation pattern determining gradient flow.
    pub pattern: ComputationPattern,
    /// Total number of parameters.
    num_parameters: usize,
    /// Next available node ID (monotonically increasing).
    next_id: usize,
    /// Nodes that represent observed data (not to be marginalized).
    observed_nodes: FxHashSet<NodeId>,

    /// Debug names for nodes (only in debug builds for development convenience)
    #[cfg(debug_assertions)]
    debug_names: FxHashMap<NodeId, String>,

    // Temporary compatibility field - will be removed once migration is complete
    #[deprecated(note = "Use pattern field instead")]
    pub outputs: Vec<NodeId>,
}

#[allow(dead_code)] // These methods provide a complete Graph API for future use
impl Graph {
    /// Create a new empty graph.
    pub fn new() -> Self {
        Self {
            nodes: FxHashMap::default(),
            parameter_registry: BTreeMap::new(),
            dependents: FxHashMap::default(),
            dependencies: FxHashMap::default(),
            pattern: ComputationPattern::default(),
            num_parameters: 0,
            next_id: 0,
            observed_nodes: FxHashSet::default(),
            #[cfg(debug_assertions)]
            debug_names: FxHashMap::default(),
            #[allow(deprecated)]
            outputs: Vec::new(),
        }
    }

    /// Add a node to the graph.
    pub fn add_node(&mut self, id: NodeId, node: Node) {
        // Update parameter count and registry
        if let Node::Parameter { index, .. } = &node {
            self.num_parameters = self.num_parameters.max(index + 1);
            self.parameter_registry.insert(*index, id);
        }

        // Track the highest ID seen
        self.next_id = self.next_id.max(id.0 + 1);

        // Generate debug name in debug builds
        #[cfg(debug_assertions)]
        {
            let debug_name = self.generate_debug_name(&node, id);
            self.debug_names.insert(id, debug_name);
        }

        // Add edges based on inputs
        // Use all_inputs() to include distribution parameters for RandomVariable nodes
        for input_id in node.all_inputs() {
            self.dependents.entry(input_id).or_default().push(id);
            self.dependencies.entry(id).or_default().push(input_id);
        }

        // Track observed nodes
        if let Node::RandomVariable { is_observed: true, .. } = &node {
            self.observed_nodes.insert(id);
        }

        self.nodes.insert(id, node);
    }

    /// Generate a meaningful debug name for a node (debug builds only).
    #[cfg(debug_assertions)]
    fn generate_debug_name(&self, node: &Node, id: NodeId) -> String {
        match node {
            Node::Parameter { index, constraint } => match constraint {
                Constraint::Unconstrained => format!("param_{index}"),
                Constraint::Positive => format!("param_{index}_pos"),
                Constraint::UnitInterval => format!("param_{index}_unit"),
            },
            Node::Constant(value) => {
                if value.fract() == 0.0 && *value >= 0.0 && *value <= 10.0 {
                    format!("const_{}", *value as i32)
                } else {
                    format!("const_{value:.3}")
                }
            }
            Node::Computation { expression, .. } => match expression {
                Expr::Math(math_op) => {
                    use MathOp::*;
                    match math_op {
                        Add => format!("add_{}", id.0),
                        Sub => format!("sub_{}", id.0),
                        Mul => format!("mul_{}", id.0),
                        Div => format!("div_{}", id.0),
                        Neg => format!("neg_{}", id.0),
                        Exp => format!("exp_{}", id.0),
                        Log => format!("log_{}", id.0),
                        Sin => format!("sin_{}", id.0),
                        Cos => format!("cos_{}", id.0),
                        _ => format!("{:?}_{}", math_op, id.0).to_lowercase(),
                    }
                }
                Expr::LogDensity { kind, .. } => format!("{:?}_pdf_{}", kind, id.0).to_lowercase(),
                Expr::BatchLogDensity { kind, .. } => format!("{:?}_batch_{}", kind, id.0).to_lowercase(),
                Expr::Marginalized(marginal_op) => format!("{:?}_marginal_{}", marginal_op, id.0).to_lowercase(),
                Expr::Factor(_) => format!("factor_{}", id.0),
            },
            Node::RandomVariable {
                distribution_kind,
                is_observed,
                ..
            } => {
                let status = if *is_observed { "obs" } else { "latent" };
                match distribution_kind {
                    DistributionKind::Normal => format!("normal_{}_{}", status, id.0),
                    DistributionKind::Beta => format!("beta_{}_{}", status, id.0),
                    DistributionKind::Gamma => format!("gamma_{}_{}", status, id.0),
                    _ => format!("rv_{}_{}", status, id.0),
                }
            }
        }
    }

    /// Get debug name for a node (debug builds only), fallback to `NodeId` format.
    #[cfg(debug_assertions)]
    fn get_debug_name(&self, id: NodeId) -> String {
        self.debug_names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("node_{}", id.0))
    }

    /// Set a custom debug name for a node (debug builds only).
    #[cfg(debug_assertions)]
    pub fn set_debug_name(&mut self, id: NodeId, name: String) {
        self.debug_names.insert(id, name);
    }

    /// Get the debug name for a node (debug builds only).
    #[cfg(debug_assertions)]
    pub fn debug_name(&self, id: NodeId) -> Option<&str> {
        self.debug_names.get(&id).map(std::string::String::as_str)
    }

    /// Get a formatted debug representation of a `NodeId` with its name (debug builds only).
    #[cfg(debug_assertions)]
    pub fn format_node_debug(&self, id: NodeId) -> String {
        if let Some(name) = self.debug_name(id) {
            format!("{}[{}]", name, id.0)
        } else {
            format!("NodeId({})", id.0)
        }
    }

    /// Mark a node as the direct output of the computation.
    /// Use this for mathematical functions that return a specific value.
    #[allow(dead_code)] // Reserved for future direct computation features
    pub fn mark_as_direct_output(&mut self, id: NodeId) {
        self.pattern = ComputationPattern::DirectOutput { output_node: id };
        #[allow(deprecated)]
        {
            self.outputs = vec![id];
        }
    }

    /// Add a log PDF term for accumulation.
    /// Use this for probabilistic models where multiple log PDFs are summed.
    pub fn add_log_pdf_term(&mut self, id: NodeId) {
        match &mut self.pattern {
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                if !log_pdf_terms.contains(&id) {
                    log_pdf_terms.push(id);
                }
            }
            ComputationPattern::DirectOutput { .. } => {
                // Switch to accumulation pattern if adding log PDF terms
                self.pattern = ComputationPattern::LogProbAccumulation {
                    log_pdf_terms: vec![id],
                };
            }
        }

        #[allow(deprecated)]
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }
    }

    /// Mark a node as observed data.
    /// Observed data should not be marginalized during optimization.
    pub fn mark_observed(&mut self, id: NodeId) {
        self.observed_nodes.insert(id);
    }

    /// Check if a node is marked as observed data.
    pub fn is_observed(&self, id: NodeId) -> bool {
        self.observed_nodes.contains(&id)
    }

    /// Get a node by ID.
    pub fn get_node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    /// Check if a node exists.
    pub fn contains_node(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Get the total number of nodes in the graph.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Get the number of parameters.
    pub fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    /// Iterate over all nodes.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> + '_ {
        self.nodes.iter().map(|(&id, node)| (id, node))
    }

    /// Get the dependencies of a node.
    pub fn get_dependencies(&self, id: NodeId) -> Option<&[NodeId]> {
        self.dependencies.get(&id).map(std::vec::Vec::as_slice)
    }

    /// Get the dependents of a node.
    pub fn get_dependents(&self, id: NodeId) -> Option<&[NodeId]> {
        self.dependents.get(&id).map(std::vec::Vec::as_slice)
    }

    /// Get all nodes (for compatibility during migration).
    #[deprecated(note = "Use nodes() iterator instead")]
    pub fn all_nodes(&self) -> &FxHashMap<NodeId, Node> {
        &self.nodes
    }

    /// Get dependencies map (for compatibility during migration).
    #[deprecated(note = "Use get_dependencies() instead")]
    pub fn dependencies_map(&self) -> &FxHashMap<NodeId, Vec<NodeId>> {
        &self.dependencies
    }

    /// Get dependents map (for compatibility during migration).
    #[deprecated(note = "Use get_dependents() instead")]
    pub fn dependents_map(&self) -> &FxHashMap<NodeId, Vec<NodeId>> {
        &self.dependents
    }

    /// Get the next available node ID.
    pub fn next_node_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Remove a node from the graph, maintaining consistency.
    ///
    /// This method properly cleans up all references to the node in:
    /// - The nodes map
    /// - Dependencies and dependents maps
    /// - Other nodes' dependency/dependent lists
    pub fn remove_node(&mut self, id: NodeId) {
        // Get the node's inputs before removing it
        let node_inputs = self.nodes.get(&id).map(|n| n.inputs().to_vec());

        // If this is a parameter, remove it from the registry
        if let Some(Node::Parameter { index, .. }) = self.nodes.get(&id) {
            self.parameter_registry.remove(index);
        }

        // Remove the node itself
        self.nodes.remove(&id);

        // Remove debug name in debug builds
        #[cfg(debug_assertions)]
        self.debug_names.remove(&id);

        // Get and remove dependencies
        let _node_deps = self.dependencies.remove(&id);

        // Get and remove dependents
        let node_dependents = self.dependents.remove(&id);

        // Clean up references from inputs (they should no longer have this node as dependent)
        if let Some(inputs) = node_inputs {
            for input_id in inputs {
                if let Some(deps) = self.dependents.get_mut(&input_id) {
                    deps.retain(|&dep_id| dep_id != id);
                }
            }
        }

        // Clean up references from dependents (they should no longer have this node as dependency)
        if let Some(dependents) = node_dependents {
            for dependent_id in dependents {
                if let Some(deps) = self.dependencies.get_mut(&dependent_id) {
                    deps.retain(|&dep_id| dep_id != id);
                }
            }
        }

        // Clean up any other references in all dependency/dependent lists
        // This is a safety measure in case there are any inconsistencies
        for deps in self.dependencies.values_mut() {
            deps.retain(|&dep_id| dep_id != id);
        }
        for deps in self.dependents.values_mut() {
            deps.retain(|&dep_id| dep_id != id);
        }
    }

    /// Get all parameter nodes, sorted by parameter index for deterministic iteration.
    pub fn parameters(&self) -> Vec<(NodeId, usize, Constraint)> {
        // Use the parameter registry for O(n) iteration in sorted order
        self.parameter_registry
            .iter()
            .filter_map(|(&index, &node_id)| {
                if let Some(Node::Parameter { constraint, .. }) = self.get_node(node_id) {
                    Some((node_id, index, *constraint))
                } else {
                    // This should never happen if registry is maintained correctly
                    None
                }
            })
            .collect()
    }

    /// Get parameter node by index directly.
    pub fn get_parameter_node(&self, index: usize) -> Option<NodeId> {
        self.parameter_registry.get(&index).copied()
    }

    /// Compute topological order of nodes.
    ///
    /// Returns nodes in an order where dependencies come before dependents.
    ///
    /// # Errors
    /// Returns error if the graph contains cycles.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        let mut visited = FxHashSet::default();
        let mut order = Vec::new();
        let mut temp_mark = FxHashSet::default();

        fn visit(
            node: NodeId,
            graph: &Graph,
            visited: &mut FxHashSet<NodeId>,
            temp_mark: &mut FxHashSet<NodeId>,
            order: &mut Vec<NodeId>,
        ) -> Result<(), GraphError> {
            if visited.contains(&node) {
                return Ok(());
            }
            if temp_mark.contains(&node) {
                return Err(GraphError::CyclicDependency);
            }

            temp_mark.insert(node);

            if let Some(deps) = graph.dependencies.get(&node) {
                for &dep in deps {
                    visit(dep, graph, visited, temp_mark, order)?;
                }
            }

            temp_mark.remove(&node);
            visited.insert(node);
            order.push(node);

            Ok(())
        }

        // Visit all nodes
        for &node_id in self.nodes.keys() {
            visit(node_id, self, &mut visited, &mut temp_mark, &mut order)?;
        }

        Ok(order)
    }

    /// Get nodes required to compute the outputs.
    pub fn required_nodes(&self) -> FxHashSet<NodeId> {
        let mut required = FxHashSet::default();

        // Get starting nodes based on computation pattern
        let mut to_visit = match &self.pattern {
            ComputationPattern::DirectOutput { output_node } => vec![*output_node],
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => log_pdf_terms.clone(),
        };

        while let Some(node) = to_visit.pop() {
            if required.insert(node)
                && let Some(deps) = self.dependencies.get(&node)
            {
                to_visit.extend(deps);
            }
        }

        required
    }

    /// Update a node in place without changing its ID.
    ///
    /// This is useful for optimization passes that need to update node inputs
    /// without creating new nodes.
    pub fn update_node_in_place(&mut self, id: NodeId, new_node: Node) {
        if let Some(existing) = self.nodes.get_mut(&id) {
            // Update dependencies based on the new node
            if let Some(old_deps) = self.dependencies.remove(&id) {
                // Remove this node from old dependencies' dependents
                for dep in old_deps {
                    if let Some(dependents) = self.dependents.get_mut(&dep) {
                        dependents.retain(|&d| d != id);
                    }
                }
            }

            // Set the new node
            *existing = new_node;

            // Add new dependencies
            let new_deps = existing.inputs().to_vec();
            if !new_deps.is_empty() {
                self.dependencies.insert(id, new_deps.clone());
                // Add this node to new dependencies' dependents
                for dep in new_deps {
                    self.dependents.entry(dep).or_default().push(id);
                }
            }
        }
    }

    /// Replace multiple nodes with a single new node.
    ///
    /// This is the primary API for optimization passes that merge nodes.
    /// It handles all bookkeeping automatically, including:
    /// - Removing old nodes from the graph
    /// - Updating pattern references
    /// - Maintaining dependency/dependent consistency
    pub fn replace_nodes(&mut self, old_ids: &[NodeId], new_node: Node) -> NodeId {
        let new_id = self.next_node_id();

        // Add the new node
        self.add_node(new_id, new_node);

        // Update pattern if needed
        if let ComputationPattern::LogProbAccumulation { log_pdf_terms } = &mut self.pattern {
            // Check if any old node was a log PDF term
            let was_log_pdf = old_ids.iter().any(|id| log_pdf_terms.contains(id));

            // Remove old nodes from log_pdf_terms
            log_pdf_terms.retain(|id| !old_ids.contains(id));

            // Add new node if any old node was a log PDF term
            if was_log_pdf {
                log_pdf_terms.push(new_id);
            }
        }

        // Remove old nodes
        for &old_id in old_ids {
            self.remove_node(old_id);
        }

        new_id
    }

    /// Merge nodes using a custom merger function.
    ///
    /// The merger function receives the nodes to merge and produces a new node.
    /// This is useful for optimizations that need to inspect nodes before merging.
    pub fn merge_nodes<F>(&mut self, ids: &[NodeId], merger: F) -> Result<NodeId, GraphError>
    where
        F: FnOnce(Vec<&Node>) -> Node,
    {
        // Collect nodes to merge
        let nodes_to_merge: Result<Vec<_>, _> = ids
            .iter()
            .map(|&id| {
                self.nodes.get(&id).ok_or_else(|| {
                    #[cfg(debug_assertions)]
                    {
                        let name = self.debug_names.get(&id).cloned();
                        GraphError::MissingOutput(id, name)
                    }
                    #[cfg(not(debug_assertions))]
                    GraphError::MissingOutput(id)
                })
            })
            .collect();

        let nodes_to_merge = nodes_to_merge?;
        let new_node = merger(nodes_to_merge);

        Ok(self.replace_nodes(ids, new_node))
    }

    /// Validate the graph structure.
    ///
    /// # Errors
    /// Returns error if the graph structure is invalid.
    pub fn validate(&self) -> Result<(), GraphError> {
        // Check for cycles
        self.topological_order()?;

        // Check that all referenced nodes exist
        for (id, node) in &self.nodes {
            for &input_id in node.inputs() {
                if !self.nodes.contains_key(&input_id) {
                    #[cfg(debug_assertions)]
                    {
                        let from_name = self.debug_names.get(id).cloned();
                        let to_name = self.debug_names.get(&input_id).cloned();
                        return Err(GraphError::MissingNode(*id, input_id, from_name, to_name));
                    }
                    #[cfg(not(debug_assertions))]
                    return Err(GraphError::MissingNode(*id, input_id));
                }
            }
        }

        // Check that pattern-specific nodes exist
        match &self.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                if !self.nodes.contains_key(output_node) {
                    #[cfg(debug_assertions)]
                    {
                        let name = self.debug_names.get(output_node).cloned();
                        return Err(GraphError::MissingOutput(*output_node, name));
                    }
                    #[cfg(not(debug_assertions))]
                    return Err(GraphError::MissingOutput(*output_node));
                }
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for &term_id in log_pdf_terms {
                    if !self.nodes.contains_key(&term_id) {
                        #[cfg(debug_assertions)]
                        {
                            let name = self.debug_names.get(&term_id).cloned();
                            return Err(GraphError::MissingOutput(term_id, name));
                        }
                        #[cfg(not(debug_assertions))]
                        return Err(GraphError::MissingOutput(term_id));
                    }
                }
            }
        }

        Ok(())
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors that can occur in graph operations.
#[derive(Debug, Clone)]
pub enum GraphError {
    /// Graph contains a cycle.
    CyclicDependency,
    /// Referenced node doesn't exist.
    /// In debug builds, includes debug names if available.
    #[cfg(debug_assertions)]
    MissingNode(NodeId, NodeId, Option<String>, Option<String>), // (from_id, to_id, from_name, to_name)
    #[cfg(not(debug_assertions))]
    MissingNode(NodeId, NodeId),
    /// Output node doesn't exist.
    /// In debug builds, includes debug name if available.
    #[cfg(debug_assertions)]
    MissingOutput(NodeId, Option<String>), // (id, debug_name)
    #[cfg(not(debug_assertions))]
    MissingOutput(NodeId),
    /// Invalid operation.
    #[allow(dead_code)] // Reserved for future validation features
    InvalidOperation(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CyclicDependency => write!(f, "Graph contains a cycle"),
            #[cfg(debug_assertions)]
            Self::MissingNode(from, to, from_name, to_name) => match (from_name.as_deref(), to_name.as_deref()) {
                (Some(from_str), Some(to_str)) => {
                    write!(
                        f,
                        "Node {from_str} (id={from:?}) references missing node {to_str} (id={to:?})"
                    )
                }
                (Some(from_str), None) => {
                    write!(f, "Node {from_str} (id={from:?}) references missing node {to:?}")
                }
                (None, Some(to_str)) => {
                    write!(f, "Node {from:?} references missing node {to_str} (id={to:?})")
                }
                (None, None) => {
                    write!(f, "Node {from:?} references missing node {to:?}")
                }
            },
            #[cfg(not(debug_assertions))]
            Self::MissingNode(from, to) => write!(f, "Node {from:?} references missing node {to:?}"),
            #[cfg(debug_assertions)]
            Self::MissingOutput(id, name) => match name.as_deref() {
                Some(node_str) => write!(f, "Output node {node_str} (id={id:?}) doesn't exist"),
                None => write!(f, "Output node {id:?} doesn't exist"),
            },
            #[cfg(not(debug_assertions))]
            Self::MissingOutput(id) => write!(f, "Output node {id:?} doesn't exist"),
            Self::InvalidOperation(msg) => write!(f, "Invalid operation: {msg}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// Builder for constructing graphs incrementally.
pub struct GraphBuilder {
    graph: Graph,
    next_id: usize,
}

impl GraphBuilder {
    /// Create a new graph builder.
    pub fn new() -> Self {
        Self {
            graph: Graph::new(),
            next_id: 0,
        }
    }

    /// Get the next available node ID.
    pub fn next_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Add a parameter node.
    pub fn add_parameter(&mut self, index: usize, constraint: Constraint) -> NodeId {
        let id = self.next_id();
        self.graph.add_node(id, Node::Parameter { index, constraint });
        id
    }

    /// Add a constant node.
    pub fn add_constant(&mut self, value: f64) -> NodeId {
        let id = self.next_id();
        self.graph.add_node(id, Node::Constant(value));
        id
    }

    /// Add an operation node.
    /// Uses the old OpType for compatibility but converts to Computation internally.
    pub fn add_expression(&mut self, op: OpType, inputs: Vec<NodeId>) -> NodeId {
        let id = self.next_id();
        let expression = Expr::from_op_type(op, &inputs);
        self.graph.add_node(id, Node::Computation { expression, inputs });
        id
    }

    /// Add a random variable node using the unified distribution system.
    ///
    /// # Parameters
    /// - `distribution_kind`: Which distribution family this variable follows
    /// - `parameters`: Node IDs for the distribution's parameters (e.g., [mean, std] for Normal)
    /// - `is_observed`: Whether this variable has observed data
    /// - `observed_value`: The observed value if any
    pub fn add_random_variable(
        &mut self,
        distribution_kind: DistributionKind,
        parameters: Vec<NodeId>,
        is_observed: bool,
        observed_value: Option<f64>,
    ) -> NodeId {
        // Validate parameter count matches distribution expectations
        let expected_count = distribution_kind.param_count();
        // 0 means variable parameter count (e.g., Categorical)
        assert!(
            !(expected_count != 0 && parameters.len() != expected_count),
            "Distribution {:?} expects {} parameters, got {}",
            distribution_kind,
            expected_count,
            parameters.len()
        );

        let id = self.next_id();
        self.graph.add_node(
            id,
            Node::RandomVariable {
                distribution_kind,
                parameters,
                is_observed,
                observed_value,
            },
        );
        id
    }

    /// Add any node directly.
    pub fn add_node(&mut self, node: Node) -> NodeId {
        let id = self.next_id();
        self.graph.add_node(id, node);
        id
    }

    /// Mark a node as the direct output of the computation.
    /// Use this for mathematical functions that return a specific value.
    #[allow(dead_code)] // Reserved for future direct computation features
    pub fn mark_as_direct_output(&mut self, id: NodeId) {
        self.graph.mark_as_direct_output(id);
    }

    /// Mark a node as a log PDF term for accumulation.
    /// Use this for probabilistic models where multiple log PDFs are summed.
    pub fn mark_as_log_pdf_term(&mut self, id: NodeId) {
        self.graph.add_log_pdf_term(id);
    }

    /// Mark a node as observed data.
    /// Observed data should not be marginalized during optimization.
    pub fn mark_as_observed(&mut self, id: NodeId) {
        self.graph.mark_observed(id);
    }

    /// Build the final graph.
    ///
    /// # Errors
    /// Returns error if the graph is invalid or incomplete.
    pub fn build(mut self) -> Result<Graph, GraphError> {
        // Ensure the graph's next_id matches the builder's
        self.graph.next_id = self.next_id;
        self.graph.validate()?;
        Ok(self.graph)
    }

    /// Get the number of nodes in the graph so far.
    pub fn num_nodes(&self) -> usize {
        self.graph.nodes.len()
    }
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_construction() {
        let mut builder = GraphBuilder::new();

        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let c = builder.add_constant(2.0);
        let y = builder.add_expression(OpType::Mul, vec![x, c]);
        builder.mark_as_direct_output(y);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters, 1);
        assert!(matches!(graph.pattern, ComputationPattern::DirectOutput { .. }));
    }

    #[test]
    fn test_topological_order() {
        let mut builder = GraphBuilder::new();

        let a = builder.add_parameter(0, Constraint::Unconstrained);
        let b = builder.add_parameter(1, Constraint::Unconstrained);
        let c = builder.add_expression(OpType::Add, vec![a, b]);
        let d = builder.add_expression(OpType::Mul, vec![c, a]);
        builder.mark_as_direct_output(d);

        let graph = builder.build().unwrap();
        let order = graph.topological_order().unwrap();

        // a and b should come before c, c should come before d
        let a_pos = order.iter().position(|&n| n == a).unwrap();
        let b_pos = order.iter().position(|&n| n == b).unwrap();
        let c_pos = order.iter().position(|&n| n == c).unwrap();
        let d_pos = order.iter().position(|&n| n == d).unwrap();

        assert!(a_pos < c_pos);
        assert!(b_pos < c_pos);
        assert!(c_pos < d_pos);
    }

    #[test]
    fn test_required_nodes() {
        let mut builder = GraphBuilder::new();

        let used = builder.add_parameter(0, Constraint::Unconstrained);
        let unused = builder.add_parameter(1, Constraint::Unconstrained);
        let output = builder.add_expression(OpType::Exp, vec![used]);
        builder.mark_as_direct_output(output);

        let graph = builder.build().unwrap();
        let required = graph.required_nodes();

        assert!(required.contains(&used));
        assert!(required.contains(&output));
        assert!(!required.contains(&unused));
    }

    #[test]
    fn test_graph_consistency_after_node_removal() {
        let mut graph = Graph::new();

        // Create a simple graph: c = a + b
        let a = NodeId(0);
        let b = NodeId(1);
        let c = NodeId(2);

        graph.add_node(
            a,
            Node::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
        );
        graph.add_node(
            b,
            Node::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
        );
        graph.add_node(
            c,
            Node::Computation {
                expression: Expr::Math(MathOp::Add),
                inputs: vec![a, b],
            },
        );

        // Verify initial structure
        assert!(graph.contains_node(a));
        assert!(graph.contains_node(b));
        assert!(graph.contains_node(c));
        assert_eq!(graph.get_dependents(a), Some(&[c][..]));
        assert_eq!(graph.get_dependents(b), Some(&[c][..]));
        assert_eq!(graph.get_dependencies(c), Some(&[a, b][..]));

        // Remove node c
        graph.remove_node(c);

        // Verify consistency after removal
        assert!(graph.contains_node(a));
        assert!(graph.contains_node(b));
        assert!(!graph.contains_node(c));
        assert_eq!(graph.get_dependents(a), Some(&[][..])); // No more dependents
        assert_eq!(graph.get_dependents(b), Some(&[][..])); // No more dependents
        assert_eq!(graph.get_dependencies(c), None); // Node doesn't exist

        // Graph should still validate
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn test_replace_nodes_maintains_pattern() {
        let mut graph = Graph::new();

        // Create nodes
        let a = NodeId(0);
        let b = NodeId(1);
        let c = NodeId(2);

        graph.add_node(a, Node::Constant(1.0));
        graph.add_node(b, Node::Constant(2.0));
        graph.add_node(
            c,
            Node::Computation {
                expression: Expr::Math(MathOp::Add),
                inputs: vec![a, b],
            },
        );

        // Mark c as a log PDF term
        graph.add_log_pdf_term(c);

        // Replace a and b with a single constant
        let new_id = graph.replace_nodes(&[a, b], Node::Constant(3.0));

        // Verify structure
        assert!(!graph.contains_node(a));
        assert!(!graph.contains_node(b));
        assert!(graph.contains_node(new_id));
        assert!(graph.contains_node(c)); // c should still exist

        // Pattern should still contain c
        if let ComputationPattern::LogProbAccumulation { log_pdf_terms } = &graph.pattern {
            assert!(log_pdf_terms.contains(&c));
        } else {
            panic!("Wrong pattern type");
        }
    }

    #[test]
    fn test_merge_nodes_with_custom_merger() {
        let mut graph = Graph::new();

        // Create constant nodes
        let a = NodeId(0);
        let b = NodeId(1);
        let c = NodeId(2);

        graph.add_node(a, Node::Constant(1.0));
        graph.add_node(b, Node::Constant(2.0));
        graph.add_node(c, Node::Constant(3.0));

        // Merge nodes by summing their values
        let result = graph.merge_nodes(&[a, b, c], |nodes| {
            let sum = nodes.iter().fold(
                0.0,
                |acc, node| {
                    if let Node::Constant(v) = node { acc + v } else { acc }
                },
            );
            Node::Constant(sum)
        });

        assert!(result.is_ok());
        let new_id = result.unwrap();

        // Verify the merge
        assert!(!graph.contains_node(a));
        assert!(!graph.contains_node(b));
        assert!(!graph.contains_node(c));
        assert!(graph.contains_node(new_id));

        // Check the merged value
        if let Some(Node::Constant(v)) = graph.get_node(new_id) {
            assert_eq!(*v, 6.0);
        } else {
            panic!("Expected constant node");
        }
    }

    #[test]
    fn test_graph_validation_detects_missing_references() {
        let mut graph = Graph::new();

        // Create an operation that references a non-existent node
        let a = NodeId(0);
        let b = NodeId(1); // This won't be added
        let c = NodeId(2);

        graph.add_node(
            a,
            Node::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
        );
        // Deliberately not adding b
        graph.add_node(
            c,
            Node::Computation {
                expression: Expr::Math(MathOp::Add),
                inputs: vec![a, b],
            },
        );

        // Validation should fail
        let result = graph.validate();
        assert!(result.is_err());

        #[cfg(debug_assertions)]
        if let Err(GraphError::MissingNode(from, to, _, _)) = result {
            assert_eq!(from, c);
            assert_eq!(to, b);
        } else {
            panic!("Expected MissingNode error");
        }
        #[cfg(not(debug_assertions))]
        if let Err(GraphError::MissingNode(from, to)) = result {
            assert_eq!(from, c);
            assert_eq!(to, b);
        } else {
            panic!("Expected MissingNode error");
        }
    }

    #[test]
    fn test_node_iteration() {
        let mut graph = Graph::new();

        // Add some nodes
        graph.add_node(NodeId(0), Node::Constant(1.0));
        graph.add_node(NodeId(1), Node::Constant(2.0));
        graph.add_node(
            NodeId(2),
            Node::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
        );

        // Count nodes
        assert_eq!(graph.nodes().count(), 3);

        // Check we can iterate and access nodes
        for (id, node) in graph.nodes() {
            assert!(graph.contains_node(id));
            assert_eq!(graph.get_node(id), Some(node));
        }
    }

    #[test]
    fn test_monotonic_node_id_generation() {
        let mut graph = Graph::new();

        let id1 = graph.next_node_id();
        let id2 = graph.next_node_id();
        let id3 = graph.next_node_id();

        assert_eq!(id1, NodeId(0));
        assert_eq!(id2, NodeId(1));
        assert_eq!(id3, NodeId(2));

        // Add nodes with higher IDs manually
        graph.add_node(NodeId(10), Node::Constant(1.0));

        // Next ID should be after the highest seen
        let id4 = graph.next_node_id();
        assert_eq!(id4, NodeId(11));
    }
}
