//! Recording context for building computation graphs from probabilistic programs.
//!
//! This module provides a context that records operations as they happen,
//! building up a computation graph that can be compiled to machine code.

use super::graph::ComputationGraph;
use super::{Constraint, Distribution, GraphBuilder, NodeId, OpType};
use crate::autodiff::error::AutodiffError;
use std::cell::RefCell;
use std::rc::Rc;

/// A value in the computation graph that supports operator overloading.
///
/// This type allows users to write natural mathematical expressions like
/// `sigma = 1 / tau.sqrt()` which automatically build the computation graph.
#[derive(Debug, Clone)]
pub struct Value {
    /// The node ID in the computation graph
    node_id: NodeId,
    /// Reference to the recording context (for building more nodes)
    context: Rc<RefCell<RecordingContext>>,
}

impl Value {
    /// Create a new value wrapping a node ID.
    pub fn new(node_id: NodeId, context: Rc<RefCell<RecordingContext>>) -> Self {
        Self { node_id, context }
    }

    /// Get the underlying node ID.
    pub fn node_id(&self) -> NodeId {
        self.node_id
    }

    /// Square root of the value.
    pub fn sqrt(&self) -> Self {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Sqrt, vec![self.node_id]);
        Self::new(node_id, self.context.clone())
    }

    /// Natural logarithm of the value.
    pub fn ln(&self) -> Self {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Log, vec![self.node_id]);
        Self::new(node_id, self.context.clone())
    }

    /// Exponential of the value.
    pub fn exp(&self) -> Self {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Exp, vec![self.node_id]);
        Self::new(node_id, self.context.clone())
    }

    /// Sine of the value.
    pub fn sin(&self) -> Self {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Sin, vec![self.node_id]);
        Self::new(node_id, self.context.clone())
    }

    /// Cosine of the value.
    pub fn cos(&self) -> Self {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Cos, vec![self.node_id]);
        Self::new(node_id, self.context.clone())
    }

    /// Power function: self^exponent
    pub fn pow(&self, exponent: f64) -> Self {
        let mut ctx = self.context.borrow_mut();
        let exp_node = ctx.builder.constant(exponent);
        let node_id = ctx.builder.operation(OpType::Pow, vec![self.node_id, exp_node]);
        Self::new(node_id, self.context.clone())
    }
}

// Operator overloading for natural mathematical expressions

impl std::ops::Neg for &Value {
    type Output = Value;

    fn neg(self) -> Value {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Neg, vec![self.node_id]);
        Value::new(node_id, self.context.clone())
    }
}

impl std::ops::Add for &Value {
    type Output = Value;

    fn add(self, rhs: Self) -> Value {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Add, vec![self.node_id, rhs.node_id]);
        Value::new(node_id, self.context.clone())
    }
}

impl std::ops::Sub for &Value {
    type Output = Value;

    fn sub(self, rhs: Self) -> Value {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Sub, vec![self.node_id, rhs.node_id]);
        Value::new(node_id, self.context.clone())
    }
}

impl std::ops::Sub<&Self> for Value {
    type Output = Self;

    fn sub(self, rhs: &Self) -> Self {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Sub, vec![self.node_id, rhs.node_id]);
        Self::new(node_id, self.context.clone())
    }
}

impl std::ops::Mul for &Value {
    type Output = Value;

    fn mul(self, rhs: Self) -> Value {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Mul, vec![self.node_id, rhs.node_id]);
        Value::new(node_id, self.context.clone())
    }
}

impl std::ops::Div for &Value {
    type Output = Value;

    fn div(self, rhs: Self) -> Value {
        let mut ctx = self.context.borrow_mut();
        let node_id = ctx.builder.operation(OpType::Div, vec![self.node_id, rhs.node_id]);
        Value::new(node_id, self.context.clone())
    }
}

// Operations with f64 constants

impl std::ops::Add<f64> for &Value {
    type Output = Value;

    fn add(self, rhs: f64) -> Value {
        let mut ctx = self.context.borrow_mut();
        let rhs_node = ctx.builder.constant(rhs);
        let node_id = ctx.builder.operation(OpType::Add, vec![self.node_id, rhs_node]);
        Value::new(node_id, self.context.clone())
    }
}

impl std::ops::Sub<f64> for &Value {
    type Output = Value;

    fn sub(self, rhs: f64) -> Value {
        let mut ctx = self.context.borrow_mut();
        let rhs_node = ctx.builder.constant(rhs);
        let node_id = ctx.builder.operation(OpType::Sub, vec![self.node_id, rhs_node]);
        Value::new(node_id, self.context.clone())
    }
}

impl std::ops::Mul<f64> for &Value {
    type Output = Value;

    fn mul(self, rhs: f64) -> Value {
        let mut ctx = self.context.borrow_mut();
        let rhs_node = ctx.builder.constant(rhs);
        let node_id = ctx.builder.operation(OpType::Mul, vec![self.node_id, rhs_node]);
        Value::new(node_id, self.context.clone())
    }
}

impl std::ops::Div<f64> for &Value {
    type Output = Value;

    fn div(self, rhs: f64) -> Value {
        let mut ctx = self.context.borrow_mut();
        let rhs_node = ctx.builder.constant(rhs);
        let node_id = ctx.builder.operation(OpType::Div, vec![self.node_id, rhs_node]);
        Value::new(node_id, self.context.clone())
    }
}

// Reverse operations (f64 op Value)

impl std::ops::Add<&Value> for f64 {
    type Output = Value;

    fn add(self, rhs: &Value) -> Value {
        let mut ctx = rhs.context.borrow_mut();
        let lhs_node = ctx.builder.constant(self);
        let node_id = ctx.builder.operation(OpType::Add, vec![lhs_node, rhs.node_id]);
        Value::new(node_id, rhs.context.clone())
    }
}

impl std::ops::Sub<&Value> for f64 {
    type Output = Value;

    fn sub(self, rhs: &Value) -> Value {
        let mut ctx = rhs.context.borrow_mut();
        let lhs_node = ctx.builder.constant(self);
        let node_id = ctx.builder.operation(OpType::Sub, vec![lhs_node, rhs.node_id]);
        Value::new(node_id, rhs.context.clone())
    }
}

impl std::ops::Mul<&Value> for f64 {
    type Output = Value;

    fn mul(self, rhs: &Value) -> Value {
        let mut ctx = rhs.context.borrow_mut();
        let lhs_node = ctx.builder.constant(self);
        let node_id = ctx.builder.operation(OpType::Mul, vec![lhs_node, rhs.node_id]);
        Value::new(node_id, rhs.context.clone())
    }
}

impl std::ops::Div<&Value> for f64 {
    type Output = Value;

    fn div(self, rhs: &Value) -> Value {
        let mut ctx = rhs.context.borrow_mut();
        let lhs_node = ctx.builder.constant(self);
        let node_id = ctx.builder.operation(OpType::Div, vec![lhs_node, rhs.node_id]);
        Value::new(node_id, rhs.context.clone())
    }
}

/// Context for recording a computation graph from a probabilistic program.
#[derive(Debug)]
pub struct RecordingContext {
    /// The graph builder
    builder: GraphBuilder,
    /// Number of parameters sampled
    num_params: usize,
}

impl RecordingContext {
    /// Create a new recording context.
    pub fn new() -> Self {
        Self {
            builder: GraphBuilder::new(),
            num_params: 0,
        }
    }

    /// Create a shared reference for use with Value types.
    pub fn shared(self) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(self))
    }

    /// Create a constant value.
    pub fn constant(ctx: &Rc<RefCell<Self>>, value: f64) -> Value {
        let node_id = ctx.borrow_mut().builder.constant(value);
        Value::new(node_id, ctx.clone())
    }

    /// Sample from a distribution.
    ///
    /// This creates a parameter node in the graph with the appropriate
    /// constraint and prior distribution.
    pub fn sample(&mut self, _name: &str, distribution: Distribution) -> Result<Value, AutodiffError> {
        // Determine constraint based on distribution
        let constraint = match &distribution {
            Distribution::Normal { .. } | Distribution::Uniform { .. } => Constraint::Unconstrained,
            Distribution::Gamma { .. } => Constraint::Positive,
            Distribution::Beta { .. } => Constraint::UnitInterval,
        };

        let node_id = self.builder.parameter(constraint, distribution);
        self.num_params += 1;

        // Create a Value that can be used in expressions
        // Note: This is a simplified version - in practice we'd need to handle
        // the Rc<RefCell> pattern properly
        Ok(Value {
            node_id,
            context: Rc::new(RefCell::new(Self::new())), // Placeholder
        })
    }

    /// Sample with a specific context reference.
    pub fn sample_with_context(
        ctx: &Rc<RefCell<Self>>,
        _name: &str,
        distribution: Distribution,
    ) -> Result<Value, AutodiffError> {
        let constraint = match &distribution {
            Distribution::Normal { .. } | Distribution::Uniform { .. } => Constraint::Unconstrained,
            Distribution::Gamma { .. } => Constraint::Positive,
            Distribution::Beta { .. } => Constraint::UnitInterval,
        };

        let node_id = {
            let mut ctx_mut = ctx.borrow_mut();
            ctx_mut.num_params += 1;
            ctx_mut.builder.parameter(constraint, distribution)
        };

        Ok(Value::new(node_id, ctx.clone()))
    }

    /// Observe a value from a distribution.
    ///
    /// This creates an observation node (log-pdf) in the graph.
    pub fn observe(
        &mut self,
        _name: &str,
        distribution_type: &str,
        params: Vec<NodeId>,
        observed: f64,
    ) -> Result<(), AutodiffError> {
        let op = match distribution_type {
            "Normal" => OpType::NormalLogPdf { observed },
            "Gamma" => OpType::GammaLogPdf { observed },
            "Beta" => OpType::BetaLogPdf { observed },
            "Bernoulli" => OpType::BernoulliLogPmf {
                observed: observed != 0.0,
            },
            "Uniform" => OpType::UniformLogPdf { observed },
            _ => return Err(AutodiffError::UnsupportedDistribution(distribution_type.to_string())),
        };

        self.builder.operation(op, params);
        Ok(())
    }

    /// Observe with Value types.
    pub fn observe_value(
        ctx: &Rc<RefCell<Self>>,
        _name: &str,
        distribution_type: &str,
        params: Vec<Value>,
        observed: f64,
    ) -> Result<(), AutodiffError> {
        let param_ids: Vec<NodeId> = params.iter().map(|v| v.node_id).collect();

        let op = match distribution_type {
            "Normal" => OpType::NormalLogPdf { observed },
            "Gamma" => OpType::GammaLogPdf { observed },
            "Beta" => OpType::BetaLogPdf { observed },
            "Bernoulli" => OpType::BernoulliLogPmf {
                observed: observed != 0.0,
            },
            "Uniform" => OpType::UniformLogPdf { observed },
            _ => return Err(AutodiffError::UnsupportedDistribution(distribution_type.to_string())),
        };

        ctx.borrow_mut().builder.operation(op, param_ids);
        Ok(())
    }

    /// Build the final computation graph.
    pub fn build(self) -> Result<ComputationGraph, AutodiffError> {
        self.builder
            .build()
            .map_err(|e| AutodiffError::GraphConstruction(e.to_string()))
    }

    /// Build the final computation graph from a shared reference.
    ///
    /// This extracts the builder without requiring ownership of the context.
    pub fn build_from_shared(ctx: Rc<RefCell<Self>>) -> Result<ComputationGraph, AutodiffError> {
        // Clone the builder to avoid ownership issues
        let builder = {
            let ctx_borrow = ctx.borrow();
            // We need to clone the builder here
            ctx_borrow.builder.clone()
        };

        builder
            .build()
            .map_err(|e| AutodiffError::GraphConstruction(e.to_string()))
    }
}

impl Default for RecordingContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper functions for creating distributions.
pub mod distributions {
    use super::Distribution;

    /// Create a Normal distribution.
    pub fn normal(mean: f64, std: f64) -> Distribution {
        Distribution::Normal { mean, std }
    }

    /// Create a Gamma distribution.
    pub fn gamma(shape: f64, rate: f64) -> Distribution {
        Distribution::Gamma { shape, rate }
    }

    /// Create a Beta distribution.
    pub fn beta(alpha: f64, beta: f64) -> Distribution {
        Distribution::Beta { alpha, beta }
    }

    /// Create a Uniform distribution.
    pub fn uniform(low: f64, high: f64) -> Distribution {
        Distribution::Uniform { low, high }
    }
}

#[cfg(test)]
mod tests {
    use super::distributions::*;
    use super::*;

    #[test]
    fn test_simple_model() {
        let ctx = RecordingContext::new().shared();

        // mu ~ Normal(0, 10)
        let mu = RecordingContext::sample_with_context(&ctx, "mu", normal(0.0, 10.0)).unwrap();

        // sigma = 1.0
        let sigma = {
            let mut ctx_mut = ctx.borrow_mut();
            let node_id = ctx_mut.builder.constant(1.0);
            Value::new(node_id, ctx.clone())
        };

        // observe y ~ Normal(mu, sigma) with y = 2.5
        RecordingContext::observe_value(&ctx, "y", "Normal", vec![mu, sigma], 2.5).unwrap();

        let graph = Rc::try_unwrap(ctx).unwrap().into_inner().build().unwrap();

        assert_eq!(graph.num_parameters(), 1);
    }

    #[test]
    fn test_dependent_model() {
        let ctx = RecordingContext::new().shared();

        // mu ~ Normal(0, 10)
        let mu = RecordingContext::sample_with_context(&ctx, "mu", normal(0.0, 10.0)).unwrap();

        // tau ~ Gamma(2, 2)
        let tau = RecordingContext::sample_with_context(&ctx, "tau", gamma(2.0, 2.0)).unwrap();

        // sigma = 1 / sqrt(tau)
        let sigma = 1.0 / &tau.sqrt();

        // observe y ~ Normal(mu, sigma) with y = 1.75
        RecordingContext::observe_value(&ctx, "y", "Normal", vec![mu, sigma], 1.75).unwrap();

        let graph = Rc::try_unwrap(ctx).unwrap().into_inner().build().unwrap();

        assert_eq!(graph.num_parameters(), 2);
    }

    #[test]
    fn test_value_operations() {
        let ctx = RecordingContext::new().shared();

        let a = RecordingContext::sample_with_context(&ctx, "a", normal(0.0, 1.0)).unwrap();
        let b = RecordingContext::sample_with_context(&ctx, "b", normal(0.0, 1.0)).unwrap();

        // Test various operations
        let _c = &a + &b;
        let _d = &a - &b;
        let _e = &a * &b;
        let _f = &a / &b;
        let _g = -&a;
        let _h = a.sqrt();
        let _i = b.exp();

        // Operations with constants
        let _j = &a + 1.0;
        let _k = 2.0 * &b;
        let _l = 3.0 / &a;

        let graph = Rc::try_unwrap(ctx).unwrap().into_inner().build().unwrap();

        assert_eq!(graph.num_parameters(), 2);
    }
}
