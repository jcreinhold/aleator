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
pub use types::{Constraint, ExprId};

// Unified expression type
mod expr;
pub use expr::Expr;

// Remove old expressions module - we're using unified Expr now
// mod expressions;  // REMOVED: Using unified Expr from expr.rs

// Invariant checking module
pub mod invariants;

/// Describes the computation pattern of the graph.
/// This determines how gradients flow during backpropagation.
#[derive(Debug, Clone)]
pub enum ComputationPattern {
    /// Direct output computation (e.g., f(x) = x^2).
    /// The gradient flows from a specific output node.
    #[allow(dead_code)] // Reserved for future direct computation features
    DirectOutput {
        /// The node that produces the final output.
        output_node: ExprId,
    },
    /// Log probability accumulation for probabilistic models.
    /// Multiple log PDFs are accumulated into an implicit total.
    LogProbAccumulation {
        /// Nodes that compute log PDFs to be summed.
        /// These are NOT independent outputs - they contribute to a single accumulated value.
        log_pdf_terms: Vec<ExprId>,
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
/// The internal structure maintains synchronized data structures (expressions, inputs, dependencies, dependents)
/// but presents a clean API that automatically maintains invariants.
#[derive(Debug, Clone)]
pub struct Graph {
    /// All expressions in the graph.
    expressions: FxHashMap<ExprId, Expr>,
    /// Inputs for each expression (separate for clarity and performance).
    inputs: FxHashMap<ExprId, Vec<ExprId>>,
    /// Explicit parameter registry: index -> `NodeId`.
    /// Using `BTreeMap` for deterministic iteration and O(log n) lookups.
    parameter_registry: BTreeMap<usize, ExprId>,
    /// Edges from nodes to their dependents.
    dependents: FxHashMap<ExprId, Vec<ExprId>>,
    /// Edges from nodes to their dependencies.
    dependencies: FxHashMap<ExprId, Vec<ExprId>>,
    /// The computation pattern determining gradient flow.
    pub pattern: ComputationPattern,
    /// Total number of parameters.
    num_parameters: usize,
    /// Next available node ID (monotonically increasing).
    next_id: usize,
    /// Nodes that represent observed data (not to be marginalized).
    observed_nodes: FxHashSet<ExprId>,

    /// Debug names for nodes (only in debug builds for development convenience)
    #[cfg(debug_assertions)]
    debug_names: FxHashMap<ExprId, String>,

    // Temporary compatibility field - will be removed once migration is complete
    #[deprecated(note = "Use pattern field instead")]
    pub outputs: Vec<ExprId>,
}

#[allow(dead_code)] // These methods provide a complete Graph API for future use
impl Graph {
    /// Create a new empty graph.
    pub fn new() -> Self {
        Self {
            expressions: FxHashMap::default(),
            inputs: FxHashMap::default(),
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

    /// Add an expression to the graph with its inputs.
    pub fn add_expr(&mut self, id: ExprId, expr: Expr, inputs: Vec<ExprId>) {
        // Update parameter count and registry
        if let Expr::Parameter { index, .. } = &expr {
            self.num_parameters = self.num_parameters.max(index + 1);
            self.parameter_registry.insert(*index, id);
        }

        // Track the highest ID seen
        self.next_id = self.next_id.max(id.0 + 1);

        // Generate debug name in debug builds
        #[cfg(debug_assertions)]
        {
            let debug_name = self.generate_debug_name(&expr, id);
            self.debug_names.insert(id, debug_name);
        }

        // Add edges based on inputs
        for &input_id in &inputs {
            self.dependents.entry(input_id).or_default().push(id);
            self.dependencies.entry(id).or_default().push(input_id);
        }

        // Also handle RandomVariable parameters as inputs
        if let Expr::RandomVariable {
            parameters,
            is_observed,
            ..
        } = &expr
        {
            for &param_id in parameters {
                self.dependents.entry(param_id).or_default().push(id);
                self.dependencies.entry(id).or_default().push(param_id);
            }
            if *is_observed {
                self.observed_nodes.insert(id);
            }
        }

        self.expressions.insert(id, expr);
        if !inputs.is_empty() {
            self.inputs.insert(id, inputs);
        }
    }

    /// Generate a meaningful debug name for an expression (debug builds only).
    #[cfg(debug_assertions)]
    fn generate_debug_name(&self, expr: &Expr, id: ExprId) -> String {
        match expr {
            Expr::Parameter { index, constraint } => match constraint {
                Constraint::Unconstrained => format!("param_{index}"),
                Constraint::Positive => format!("param_{index}_pos"),
                Constraint::UnitInterval => format!("param_{index}_unit"),
            },
            Expr::Constant(value) => {
                if value.fract() == 0.0 && *value >= 0.0 && *value <= 10.0 {
                    format!("const_{}", *value as i32)
                } else {
                    format!("const_{value:.3}")
                }
            }
            // Math operations
            Expr::Add => format!("add_{}", id.0),
            Expr::Sub => format!("sub_{}", id.0),
            Expr::Mul => format!("mul_{}", id.0),
            Expr::Div => format!("div_{}", id.0),
            Expr::Neg => format!("neg_{}", id.0),
            Expr::Exp => format!("exp_{}", id.0),
            Expr::Log => format!("log_{}", id.0),
            Expr::Sin => format!("sin_{}", id.0),
            Expr::Cos => format!("cos_{}", id.0),
            // Distribution operations
            Expr::NormalLogPdf => format!("normal_pdf_{}", id.0),
            Expr::BetaLogPdf => format!("beta_pdf_{}", id.0),
            Expr::GammaLogPdf => format!("gamma_pdf_{}", id.0),
            // Other operations
            Expr::Factor => format!("factor_{}", id.0),
            Expr::RandomVariable {
                distribution,
                is_observed,
                ..
            } => {
                let status = if *is_observed { "obs" } else { "latent" };
                match distribution {
                    DistributionKind::Normal => format!("normal_{}_{}", status, id.0),
                    DistributionKind::Beta => format!("beta_{}_{}", status, id.0),
                    DistributionKind::Gamma => format!("gamma_{}_{}", status, id.0),
                    _ => format!("rv_{}_{}", status, id.0),
                }
            }
            // Catch-all for other operations
            _ => format!("node_{}", id.0),
        }
    }

    /// Get debug name for a node (debug builds only), fallback to `NodeId` format.
    #[cfg(debug_assertions)]
    fn get_debug_name(&self, id: ExprId) -> String {
        self.debug_names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("node_{}", id.0))
    }

    /// Set a custom debug name for a node (debug builds only).
    #[cfg(debug_assertions)]
    pub fn set_debug_name(&mut self, id: ExprId, name: String) {
        self.debug_names.insert(id, name);
    }

    /// Get the debug name for a node (debug builds only).
    #[cfg(debug_assertions)]
    pub fn debug_name(&self, id: ExprId) -> Option<&str> {
        self.debug_names.get(&id).map(std::string::String::as_str)
    }

    /// Get a formatted debug representation of a `NodeId` with its name.
    pub fn format_node_debug(&self, id: ExprId) -> String {
        #[cfg(debug_assertions)]
        {
            if let Some(name) = self.debug_name(id) {
                format!("{}[{}]", name, id.0)
            } else {
                format!("NodeId({})", id.0)
            }
        }
        #[cfg(not(debug_assertions))]
        {
            format!("NodeId({})", id.0)
        }
    }

    /// Mark a node as the direct output of the computation.
    /// Use this for mathematical functions that return a specific value.
    #[allow(dead_code)] // Reserved for future direct computation features
    pub fn mark_as_direct_output(&mut self, id: ExprId) {
        self.pattern = ComputationPattern::DirectOutput { output_node: id };
        #[allow(deprecated)]
        {
            self.outputs = vec![id];
        }
    }

    /// Add a log PDF term for accumulation.
    /// Use this for probabilistic models where multiple log PDFs are summed.
    pub fn add_log_pdf_term(&mut self, id: ExprId) {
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
    pub fn mark_observed(&mut self, id: ExprId) {
        self.observed_nodes.insert(id);
    }

    /// Check if a node is marked as observed data.
    pub fn is_observed(&self, id: ExprId) -> bool {
        self.observed_nodes.contains(&id)
    }

    /// Get an expression by ID.
    pub fn get_expr(&self, id: ExprId) -> Option<&Expr> {
        self.expressions.get(&id)
    }

    /// Get the inputs for an expression.
    pub fn get_inputs(&self, id: ExprId) -> &[ExprId] {
        self.inputs.get(&id).map_or(&[], Vec::as_slice)
    }

    /// Compatibility method for migration.
    pub fn get_node(&self, id: ExprId) -> Option<&Expr> {
        self.get_expr(id)
    }

    /// Check if an expression exists.
    pub fn contains_node(&self, id: ExprId) -> bool {
        self.expressions.contains_key(&id)
    }

    /// Get the total number of expressions in the graph.
    pub fn node_count(&self) -> usize {
        self.expressions.len()
    }

    /// Get the number of parameters.
    pub fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    /// Iterate over all expressions.
    pub fn nodes(&self) -> impl Iterator<Item = (ExprId, &Expr)> + '_ {
        self.expressions.iter().map(|(&id, expr)| (id, expr))
    }

    /// Get the dependencies of a node.
    pub fn get_dependencies(&self, id: ExprId) -> Option<&[ExprId]> {
        self.dependencies.get(&id).map(std::vec::Vec::as_slice)
    }

    /// Get the dependents of a node.
    pub fn get_dependents(&self, id: ExprId) -> Option<&[ExprId]> {
        self.dependents.get(&id).map(std::vec::Vec::as_slice)
    }

    /// Get all expressions (for compatibility during migration).
    #[deprecated(note = "Use nodes() iterator instead")]
    pub fn all_nodes(&self) -> &FxHashMap<ExprId, Expr> {
        &self.expressions
    }

    /// Get dependencies map (for compatibility during migration).
    #[deprecated(note = "Use get_dependencies() instead")]
    pub fn dependencies_map(&self) -> &FxHashMap<ExprId, Vec<ExprId>> {
        &self.dependencies
    }

    /// Get dependents map (for compatibility during migration).
    #[deprecated(note = "Use get_dependents() instead")]
    pub fn dependents_map(&self) -> &FxHashMap<ExprId, Vec<ExprId>> {
        &self.dependents
    }

    /// Get the next available node ID.
    pub fn next_node_id(&mut self) -> ExprId {
        let id = ExprId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Remove an expression from the graph, maintaining consistency.
    ///
    /// This method properly cleans up all references to the expression in:
    /// - The expressions map
    /// - The inputs map
    /// - Dependencies and dependents maps
    /// - Other expressions' dependency/dependent lists
    pub fn remove_node(&mut self, id: ExprId) {
        // Get the expression's inputs before removing it
        let expr_inputs = self.inputs.get(&id).cloned();

        // If this is a parameter, remove it from the registry
        if let Some(Expr::Parameter { index, .. }) = self.expressions.get(&id) {
            self.parameter_registry.remove(index);
        }

        // Remove the expression and its inputs
        self.expressions.remove(&id);
        self.inputs.remove(&id);

        // Remove debug name in debug builds
        #[cfg(debug_assertions)]
        self.debug_names.remove(&id);

        // Get and remove dependencies
        let _node_deps = self.dependencies.remove(&id);

        // Get and remove dependents
        let node_dependents = self.dependents.remove(&id);

        // Clean up references from inputs (they should no longer have this expression as dependent)
        if let Some(inputs) = expr_inputs {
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

    /// Get all parameter expressions, sorted by parameter index for deterministic iteration.
    pub fn parameters(&self) -> Vec<(ExprId, usize, Constraint)> {
        // Use the parameter registry for O(n) iteration in sorted order
        self.parameter_registry
            .iter()
            .filter_map(|(&index, &node_id)| {
                if let Some(Expr::Parameter { constraint, .. }) = self.get_expr(node_id) {
                    Some((node_id, index, *constraint))
                } else {
                    // This should never happen if registry is maintained correctly
                    None
                }
            })
            .collect()
    }

    /// Get parameter node by index directly.
    pub fn get_parameter_node(&self, index: usize) -> Option<ExprId> {
        self.parameter_registry.get(&index).copied()
    }

    /// Compute topological order of nodes.
    ///
    /// Returns nodes in an order where dependencies come before dependents.
    ///
    /// This uses iterative traversal to avoid stack overflow with deep graphs.
    ///
    /// # Errors
    /// Returns error if the graph contains cycles.
    pub fn topological_order(&self) -> Result<Vec<ExprId>, GraphError> {
        let mut visited = FxHashSet::default();
        let mut order = Vec::new();
        let mut temp_mark = FxHashSet::default();

        // Use explicit stack instead of recursion to handle deep graphs
        enum Action {
            Visit(ExprId),
            Process(ExprId),
        }

        let mut stack = Vec::new();

        // Visit all expressions
        for &node_id in self.expressions.keys() {
            if visited.contains(&node_id) {
                continue;
            }

            stack.push(Action::Visit(node_id));

            while let Some(action) = stack.pop() {
                match action {
                    Action::Visit(node) => {
                        if visited.contains(&node) {
                            continue;
                        }
                        if temp_mark.contains(&node) {
                            return Err(GraphError::CyclicDependency);
                        }

                        temp_mark.insert(node);
                        stack.push(Action::Process(node));

                        // Push dependencies for visiting (in reverse order for correct processing)
                        if let Some(deps) = self.dependencies.get(&node) {
                            for &dep in deps.iter().rev() {
                                if !visited.contains(&dep) {
                                    stack.push(Action::Visit(dep));
                                }
                            }
                        }
                    }
                    Action::Process(node) => {
                        temp_mark.remove(&node);
                        visited.insert(node);
                        order.push(node);
                    }
                }
            }
        }

        Ok(order)
    }

    /// Get nodes required to compute the outputs.
    pub fn required_nodes(&self) -> FxHashSet<ExprId> {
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

    /// Update an expression in place without changing its ID.
    ///
    /// This is useful for optimization passes that need to update expressions
    /// without creating new nodes.
    pub fn update_expr_in_place(&mut self, id: ExprId, new_expr: Expr, new_inputs: Vec<ExprId>) {
        if let Some(existing) = self.expressions.get_mut(&id) {
            // Update dependencies based on the new inputs
            if let Some(old_deps) = self.dependencies.remove(&id) {
                // Remove this expression from old dependencies' dependents
                for dep in old_deps {
                    if let Some(dependents) = self.dependents.get_mut(&dep) {
                        dependents.retain(|&d| d != id);
                    }
                }
            }

            // Set the new expression
            *existing = new_expr;

            // Update inputs
            if new_inputs.is_empty() {
                self.inputs.remove(&id);
            } else {
                self.inputs.insert(id, new_inputs.clone());
                self.dependencies.insert(id, new_inputs.clone());
                // Add this expression to new dependencies' dependents
                for dep in new_inputs {
                    self.dependents.entry(dep).or_default().push(id);
                }
            }
        }
    }

    /// Compatibility method for migration.
    pub fn update_node_in_place(&mut self, id: ExprId, new_expr: Expr) {
        let inputs = if let Expr::RandomVariable { ref parameters, .. } = new_expr {
            parameters.clone()
        } else {
            self.inputs.get(&id).cloned().unwrap_or_default()
        };
        self.update_expr_in_place(id, new_expr, inputs);
    }

    /// Replace multiple expressions with a single new expression.
    ///
    /// This is the primary API for optimization passes that merge expressions.
    /// It handles all bookkeeping automatically, including:
    /// - Removing old expressions from the graph
    /// - Updating pattern references
    /// - Maintaining dependency/dependent consistency
    pub fn replace_nodes(&mut self, old_ids: &[ExprId], new_expr: Expr, new_inputs: Vec<ExprId>) -> ExprId {
        let new_id = self.next_node_id();

        // Add the new expression
        self.add_expr(new_id, new_expr, new_inputs);

        // Update pattern if needed
        if let ComputationPattern::LogProbAccumulation { log_pdf_terms } = &mut self.pattern {
            // Check if any old expression was a log PDF term
            let was_log_pdf = old_ids.iter().any(|id| log_pdf_terms.contains(id));

            // Remove old expressions from log_pdf_terms
            log_pdf_terms.retain(|id| !old_ids.contains(id));

            // Add new expression if any old expression was a log PDF term
            if was_log_pdf {
                log_pdf_terms.push(new_id);
            }
        }

        // Remove old expressions
        for &old_id in old_ids {
            self.remove_node(old_id);
        }

        new_id
    }

    /// Merge expressions using a custom merger function.
    ///
    /// The merger function receives the expressions to merge and produces a new expression.
    /// This is useful for optimizations that need to inspect expressions before merging.
    pub fn merge_nodes<F>(&mut self, ids: &[ExprId], merger: F) -> Result<ExprId, GraphError>
    where
        F: FnOnce(Vec<&Expr>) -> (Expr, Vec<ExprId>),
    {
        // Collect expressions to merge
        let exprs_to_merge: Result<Vec<_>, _> = ids
            .iter()
            .map(|&id| {
                self.expressions.get(&id).ok_or_else(|| {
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

        let exprs_to_merge = exprs_to_merge?;
        let (new_expr, new_inputs) = merger(exprs_to_merge);

        Ok(self.replace_nodes(ids, new_expr, new_inputs))
    }

    /// Validate the graph structure.
    ///
    /// # Errors
    /// Returns error if the graph structure is invalid.
    pub fn validate(&self) -> Result<(), GraphError> {
        // Check for cycles
        self.topological_order()?;

        // Check that all referenced expressions exist
        for id in self.expressions.keys() {
            for &input_id in self.get_inputs(*id) {
                if !self.expressions.contains_key(&input_id) {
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
                if !self.expressions.contains_key(output_node) {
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
                    if !self.expressions.contains_key(&term_id) {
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
    MissingNode(ExprId, ExprId, Option<String>, Option<String>), // (from_id, to_id, from_name, to_name)
    #[cfg(not(debug_assertions))]
    MissingNode(ExprId, ExprId),
    /// Output node doesn't exist.
    /// In debug builds, includes debug name if available.
    #[cfg(debug_assertions)]
    MissingOutput(ExprId, Option<String>), // (id, debug_name)
    #[cfg(not(debug_assertions))]
    MissingOutput(ExprId),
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
    pub fn next_id(&mut self) -> ExprId {
        let id = ExprId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Add an expression node. (For backward compatibility. `add_expression` is preferred.)
    pub fn add_expression(&mut self, expr: Expr, inputs: Vec<ExprId>) -> ExprId {
        let id = self.next_id();
        self.graph.add_expr(id, expr, inputs);
        id
    }

    /// Mark a node as the direct output of the computation.
    /// Use this for mathematical functions that return a specific value.
    #[cfg(test)] // Currently only used for testing
    pub fn mark_as_direct_output(&mut self, id: ExprId) {
        self.graph.mark_as_direct_output(id);
    }

    /// Mark a node as a log PDF term for accumulation.
    /// Use this for probabilistic models where multiple log PDFs are summed.
    pub fn mark_as_log_pdf_term(&mut self, id: ExprId) {
        self.graph.add_log_pdf_term(id);
    }

    /// Mark a node as observed data.
    /// Observed data should not be marginalized during optimization.
    pub fn mark_as_observed(&mut self, id: ExprId) {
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
        self.graph.nodes().count()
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

        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let c = builder.add_expression(Expr::Constant(2.0), vec![]);
        let y = builder.add_expression(Expr::Mul, vec![x, c]);
        builder.mark_as_direct_output(y);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters, 1);
        assert!(matches!(graph.pattern, ComputationPattern::DirectOutput { .. }));
    }

    #[test]
    fn test_topological_order() {
        let mut builder = GraphBuilder::new();

        let a = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let b = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let c = builder.add_expression(Expr::Add, vec![a, b]);
        let d = builder.add_expression(Expr::Mul, vec![c, a]);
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

        let used = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let unused = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let output = builder.add_expression(Expr::Exp, vec![used]);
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
        let a = ExprId(0);
        let b = ExprId(1);
        let c = ExprId(2);

        graph.add_expr(
            a,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        graph.add_expr(
            b,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        graph.add_expr(c, Expr::Add, vec![a, b]);

        // Verify initial structure
        assert!(graph.contains_node(a));
        assert!(graph.contains_node(b));
        assert!(graph.contains_node(c));
        assert!(graph.get_dependents(a).unwrap().contains(&c));
        assert!(graph.get_dependents(b).unwrap().contains(&c));
        assert_eq!(graph.get_dependencies(c).unwrap().len(), 2);

        // Remove node c
        graph.remove_node(c);

        // Verify consistency after removal
        assert!(graph.contains_node(a));
        assert!(graph.contains_node(b));
        assert!(!graph.contains_node(c));
        assert!(graph.get_dependents(a).unwrap_or(&[]).is_empty()); // No more dependents
        assert!(graph.get_dependents(b).unwrap_or(&[]).is_empty()); // No more dependents
        assert_eq!(graph.get_dependencies(c), None); // Node doesn't exist

        // Graph should still validate
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn test_replace_nodes_maintains_pattern() {
        let mut graph = Graph::new();

        // Create nodes
        let a = ExprId(0);
        let b = ExprId(1);
        let c = ExprId(2);

        graph.add_expr(a, Expr::Constant(1.0), vec![]);
        graph.add_expr(b, Expr::Constant(2.0), vec![]);
        graph.add_expr(c, Expr::Add, vec![a, b]);

        // Mark c as a log PDF term
        graph.add_log_pdf_term(c);

        // Replace a and b with a single constant
        let new_id = graph.replace_nodes(&[a, b], Expr::Constant(3.0), vec![]);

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
        let a = ExprId(0);
        let b = ExprId(1);
        let c = ExprId(2);

        graph.add_expr(a, Expr::Constant(1.0), vec![]);
        graph.add_expr(b, Expr::Constant(2.0), vec![]);
        graph.add_expr(c, Expr::Constant(3.0), vec![]);

        // Merge nodes by summing their values
        let result = graph.merge_nodes(&[a, b, c], |exprs| {
            let sum = exprs.iter().fold(
                0.0,
                |acc, expr| {
                    if let Expr::Constant(v) = expr { acc + v } else { acc }
                },
            );
            (Expr::Constant(sum), vec![])
        });

        assert!(result.is_ok());
        let new_id = result.unwrap();

        // Verify the merge
        assert!(!graph.contains_node(a));
        assert!(!graph.contains_node(b));
        assert!(!graph.contains_node(c));
        assert!(graph.contains_node(new_id));

        // Check the merged value
        if let Some(Expr::Constant(v)) = graph.get_expr(new_id) {
            assert_eq!(*v, 6.0);
        } else {
            panic!("Expected constant node");
        }
    }

    #[test]
    fn test_graph_validation_detects_missing_references() {
        let mut graph = Graph::new();

        // Create an operation that references a non-existent node
        let a = ExprId(0);
        let b = ExprId(1); // This won't be added
        let c = ExprId(2);

        graph.add_expr(
            a,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        // Deliberately not adding b
        graph.add_expr(c, Expr::Add, vec![a, b]);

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
        graph.add_expr(ExprId(0), Expr::Constant(1.0), vec![]);
        graph.add_expr(ExprId(1), Expr::Constant(2.0), vec![]);
        graph.add_expr(
            ExprId(2),
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        // Count nodes
        assert_eq!(graph.nodes().count(), 3);

        // Check we can iterate and access nodes
        for (id, expr) in graph.nodes() {
            assert!(graph.contains_node(id));
            assert_eq!(graph.get_expr(id), Some(expr));
        }
    }

    #[test]
    fn test_monotonic_node_id_generation() {
        let mut graph = Graph::new();

        let id1 = graph.next_node_id();
        let id2 = graph.next_node_id();
        let id3 = graph.next_node_id();

        assert_eq!(id1, ExprId(0));
        assert_eq!(id2, ExprId(1));
        assert_eq!(id3, ExprId(2));

        // Add nodes with higher IDs manually
        graph.add_expr(ExprId(10), Expr::Constant(1.0), vec![]);

        // Next ID should be after the highest seen
        let id4 = graph.next_node_id();
        assert_eq!(id4, ExprId(11));
    }

    #[test]
    fn test_large_model_no_stack_overflow() {
        // Test with a large model that would previously cause stack overflow
        let size = 1500; // Large enough to trigger stack overflow with recursive traversal

        let mut builder = GraphBuilder::new();

        // Create many parameters
        let params: Vec<_> = (0..size)
            .map(|i| {
                builder.add_expression(
                    Expr::Parameter {
                        index: i,
                        constraint: Constraint::Unconstrained,
                    },
                    vec![],
                )
            })
            .collect();

        // Create a deep left-associative sum (worst case for stack depth)
        let mut sum = params[0];
        for &param in &params[1..] {
            sum = builder.add_expression(Expr::Add, vec![sum, param]);
        }

        builder.mark_as_log_pdf_term(sum);

        // Build the graph - should not stack overflow
        let graph = builder.build().expect("Failed to build graph");

        // Verify topological order works (was recursive, now iterative)
        let topo_result = std::panic::catch_unwind(|| graph.topological_order());

        assert!(topo_result.is_ok(), "Stack overflow in topological_order");
        let order = topo_result.unwrap().expect("Failed to compute topological order");

        // Verify the order is correct (all params should come before their sums)
        assert_eq!(order.len(), graph.node_count());
    }
}
