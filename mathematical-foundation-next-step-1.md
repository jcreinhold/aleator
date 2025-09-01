# Mathematical Foundation Migration: Step 1 Implementation Plan

## Overview

This document outlines the detailed implementation plan for Step 1 of migrating Aleator to the mathematically grounded framework defined in `docs/design/semantic-requirements.md` and `docs/design/semantic-minimal-requirements.md`. This step focuses on implementing the core mathematical foundation and migrating `aleator-forward` while leaving other inference methods temporarily broken.

## Step 1 Objectives

**Primary Goal**: Implement the core mathematical foundation (R, I, P, G) and migrate `aleator-forward` to the label-based system.

**Success Criteria**:
1. Core types (`Label`, `Randomness`, `Interventions`, `Context`) implemented with mathematical rigor
2. `aleator-forward` successfully migrated to label-based system
3. Basic counterfactual query support functional
4. Performance comparable to current address-based system
5. Clear migration path established for `aleator-mcmc` in Step 2

**Acceptable Breakage**:
- `aleator-mcmc`, `aleator-nuts`, `aleator-smc` temporarily broken
- Complete API change requiring model rewrites (pre-release acceptable)
- Address-based system deprecated but not removed

## Mathematical Foundation Implementation

### Core Types Design

```rust
// crates/aleator-foundation/src/lib.rs

//! Mathematical foundation for probabilistic programming with counterfactual inference
//!
//! This crate implements the core mathematical objects defined in our formal framework:
//! - R: Label → Value (Persistent randomness)
//! - I: Label ⇀ Value (Interventions - partial function)
//! - P: (R, I) → ℝ (Probability density)
//! - G: (R, I, Label) → ℝ (Gradient mapping)

use std::collections::HashMap;
use std::rc::Rc;
use std::cell::RefCell;

/// Label for persistent randomness
///
/// Mathematical correspondence: Element of set L in mapping R: L → V
///
/// Design rationale: We use &'static str to ensure labels are compile-time
/// constants, preventing accidental dynamic allocation and ensuring deterministic
/// program structure across executions.
#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct Label(&'static str);

impl Label {
    /// Create a new label from a string literal
    pub const fn new(name: &'static str) -> Self {
        Label(name)
    }

    /// Get the string representation
    pub const fn as_str(&self) -> &'static str {
        self.0
    }
}

/// Value type for probabilistic programming
///
/// Mathematical correspondence: Implements the codomain V in R: L → V
/// 
/// Instead of type erasure, we use a concrete enum of all value types
/// that can appear in probabilistic programs. This provides:
/// - Compile-time type safety
/// - Better performance (no heap allocation for primitives)
/// - Clear semantics about what types are supported
/// - Easier debugging and serialization
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Continuous values (parameters, observations)
    F64(f64),
    
    /// Integer values (counts, discrete parameters)  
    I64(i64),
    
    /// Boolean values (binary outcomes, flags)
    Bool(bool),
    
    /// Vectors of continuous values (multivariate parameters)
    VecF64(Vec<f64>),
    
    /// Vectors of integers (count vectors)
    VecI64(Vec<i64>),
    
    /// Vectors of booleans (binary sequences)
    VecBool(Vec<bool>),
    
    /// String values (categorical outcomes, labels)
    String(String),
    
    /// Unit type (for side-effects only)
    Unit,
}

impl Value {
    /// Extract f64 value, returning error if wrong type
    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Value::F64(x) => Ok(*x),
            _ => Err(format!("Expected f64, found {:?}", self.type_name())),
        }
    }
    
    /// Extract bool value, returning error if wrong type
    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            Value::Bool(b) => Ok(*b),
            _ => Err(format!("Expected bool, found {:?}", self.type_name())),
        }
    }
    
    /// Extract i64 value, returning error if wrong type
    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            Value::I64(x) => Ok(*x),
            _ => Err(format!("Expected i64, found {:?}", self.type_name())),
        }
    }
    
    /// Extract Vec<f64> value, returning error if wrong type
    pub fn as_vec_f64(&self) -> Result<&[f64], String> {
        match self {
            Value::VecF64(v) => Ok(v),
            _ => Err(format!("Expected Vec<f64>, found {:?}", self.type_name())),
        }
    }
    
    /// Extract String value, returning error if wrong type  
    pub fn as_string(&self) -> Result<&str, String> {
        match self {
            Value::String(s) => Ok(s),
            _ => Err(format!("Expected String, found {:?}", self.type_name())),
        }
    }
    
    /// Get the type name for error messages
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::F64(_) => "f64",
            Value::I64(_) => "i64", 
            Value::Bool(_) => "bool",
            Value::VecF64(_) => "Vec<f64>",
            Value::VecI64(_) => "Vec<i64>",
            Value::VecBool(_) => "Vec<bool>",
            Value::String(_) => "String",
            Value::Unit => "Unit",
        }
    }
    
    /// Check if value is continuous (has meaningful gradients)
    pub fn is_continuous(&self) -> bool {
        matches!(self, Value::F64(_) | Value::VecF64(_))
    }
}

/// Conversion traits for ergonomic value creation
impl From<f64> for Value {
    fn from(x: f64) -> Self { Value::F64(x) }
}

impl From<bool> for Value {
    fn from(b: bool) -> Self { Value::Bool(b) }
}

impl From<i64> for Value {
    fn from(x: i64) -> Self { Value::I64(x) }
}

impl From<Vec<f64>> for Value {
    fn from(v: Vec<f64>) -> Self { Value::VecF64(v) }
}

impl From<String> for Value {
    fn from(s: String) -> Self { Value::String(s) }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self { Value::String(s.to_string()) }
}

/// Macro to generate type-specific getter methods
///
/// This eliminates the boilerplate of writing repetitive getter methods
/// for each Value variant. Natural fit for macros since the pattern is:
/// 1. Get the Value from the map
/// 2. Try to convert to the specific type  
/// 3. Return with appropriate error message if conversion fails
macro_rules! value_getters {
    ( $( $name:ident -> $typ:ty: $converter:ident ),* $(,)? ) => {
        $(
            /// Get strongly-typed value with clear error messages
            pub fn $name(&self, label: &Label) -> Result<$typ, String> {
                match self.get(label) {
                    Some(value) => value.$converter(),
                    None => Err(format!("Label {:?} not found in mapping", label.as_str())),
                }
            }
        )*
    };
}

/// Macro to generate type-specific setter methods
///
/// This eliminates boilerplate for setting values while maintaining
/// mathematical correspondence and error checking.
macro_rules! value_setters {
    ( $( $name:ident($typ:ty) -> $variant:ident ),* $(,)? ) => {
        $(
            /// Set strongly-typed value in mapping
            pub fn $name(&self, label: Label, value: $typ) -> Result<(), String> {
                self.set(label, Value::$variant(value))
            }
        )*
    };
}

/// Macro for intervention-specific getters that return Option
///
/// Interventions are optional by nature (partial function), so we return
/// Option instead of Result to indicate domain membership naturally.
macro_rules! intervention_getters {
    ( $( $name:ident -> $typ:ty: $converter:ident ),* $(,)? ) => {
        $(
            /// Get strongly-typed intervened value
            pub fn $name(&self, label: &Label) -> Option<$typ> {
                self.get(label).and_then(|v| v.$converter().ok())
            }
        )*
    };
}

/// Macro for intervention-specific setters (no error checking needed)
///
/// Unlike randomness, interventions can be overwritten freely.
macro_rules! intervention_setters {
    ( $( $name:ident($typ:ty) -> $variant:ident ),* $(,)? ) => {
        $(
            /// Set strongly-typed intervention value
            pub fn $name(&self, label: Label, value: $typ) {
                self.set(label, Value::$variant(value));
            }
        )*
    };
}

/// Distribution trait for continuous random variables
///
/// Mathematical correspondence: Continuous probability distributions with 
/// differentiable log probability density functions.
pub trait ContinuousDistribution {
    /// Sample a value from the distribution
    fn sample(&self, rng: &mut fastrand::Rng) -> f64;
    
    /// Compute log probability density
    fn log_prob(&self, value: f64) -> f64;
    
    /// Compute gradient of log probability density
    /// 
    /// Mathematical correspondence: ∂log p(x) / ∂x
    fn log_prob_grad(&self, value: f64) -> f64;
}

/// Distribution trait for discrete random variables
///
/// Mathematical correspondence: Discrete probability distributions.
/// No gradients since discrete values don't have meaningful gradients.
pub trait DiscreteDistribution<T> {
    /// Sample a value from the distribution
    fn sample(&self, rng: &mut fastrand::Rng) -> T;
    
    /// Compute log probability mass
    fn log_prob(&self, value: T) -> f64;
}

/// The persistent randomness mapping R: Label → Value
///
/// Mathematical correspondence: Implements mapping R from our formal framework.
/// Property 1 (Randomness Persistence) requires that once R(ℓ) is defined,
/// it remains fixed throughout all evaluations within the same execution context.
pub struct Randomness {
    /// Internal storage for the Label → Value mapping
    ///
    /// We use RefCell for interior mutability to support the sample operation
    /// updating R while maintaining shared references to the Context.
    /// Now using concrete Value enum instead of type erasure.
    values: RefCell<HashMap<Label, Value>>,
}

impl Randomness {
    /// Create empty randomness mapping
    ///
    /// Mathematical correspondence: R = ∅ (empty function)
    pub fn new() -> Self {
        Randomness {
            values: RefCell::new(HashMap::new()),
        }
    }

    /// Check if label is in domain of R
    ///
    /// Mathematical correspondence: ℓ ∈ dom(R)
    pub fn contains(&self, label: &Label) -> bool {
        self.values.borrow().contains_key(label)
    }

    /// Get value from randomness mapping
    ///
    /// Mathematical correspondence: Evaluate R(ℓ)
    /// Returns None if ℓ ∉ dom(R)
    pub fn get(&self, label: &Label) -> Option<Value> {
        self.values.borrow().get(label).cloned()
    }

    // Use macro to generate type-specific getters - eliminates boilerplate
    value_getters!(
        get_f64 -> f64: as_f64,
        get_bool -> bool: as_bool,
        get_i64 -> i64: as_i64,
        get_vec_f64 -> Vec<f64>: as_vec_f64,
        get_vec_bool -> Vec<bool>: as_vec_bool,
        get_vec_i64 -> Vec<i64>: as_vec_i64,
        get_string -> String: as_string
    );

    /// Set value in randomness mapping
    ///
    /// Mathematical correspondence: R' = R[ℓ := v]
    ///
    /// CRITICAL: This violates Property 1 if ℓ ∈ dom(R). We panic to catch
    /// implementation bugs where persistence is violated.
    pub fn set(&self, label: Label, value: Value) -> Result<(), String> {
        let mut values = self.values.borrow_mut();

        // Enforce Property 1: Randomness Persistence
        if values.contains_key(&label) {
            return Err(format!(
                "Randomness persistence violation: attempted to overwrite R[{:?}]",
                label.as_str()
            ));
        }

        values.insert(label, value);
        Ok(())
    }
    
    // Use macro to generate type-specific setters - eliminates boilerplate
    value_setters!(
        set_f64(f64) -> F64,
        set_bool(bool) -> Bool,
        set_i64(i64) -> I64,
        set_vec_f64(Vec<f64>) -> VecF64,
        set_vec_bool(Vec<bool>) -> VecBool,
        set_vec_i64(Vec<i64>) -> VecI64,
        set_string(String) -> String
    );

    /// Create a deep copy for counterfactual forking
    ///
    /// Mathematical correspondence: Create R' = R for counterfactual contexts
    /// This is essential for Property 5 (Counterfactual Consistency)
    pub fn fork(&self) -> Self {
        // Clone the HashMap structure and all Values
        // This is efficient because Value enum variants are small
        Randomness {
            values: RefCell::new(self.values.borrow().clone()),
        }
    }
}

/// The intervention mapping I: Label ⇀ Value (partial function)
///
/// Mathematical correspondence: Implements partial function I from formal framework.
/// Property 2 (Intervention Priority) requires eval(ℓ) = I(ℓ) when ℓ ∈ dom(I).
pub struct Interventions {
    /// Internal storage for the Label ⇀ Value partial mapping
    /// Now using concrete Value enum instead of type erasure
    overrides: RefCell<HashMap<Label, Value>>,
}

impl Interventions {
    /// Create empty intervention set
    ///
    /// Mathematical correspondence: I = ∅ (empty partial function)
    /// This represents the factual world with no interventions.
    pub fn new() -> Self {
        Interventions {
            overrides: RefCell::new(HashMap::new()),
        }
    }

    /// Check if label is in domain of I
    ///
    /// Mathematical correspondence: ℓ ∈ dom(I)
    pub fn contains(&self, label: &Label) -> bool {
        self.overrides.borrow().contains_key(label)
    }

    /// Get intervened value
    ///
    /// Mathematical correspondence: Evaluate I(ℓ)
    /// Returns None if ℓ ∉ dom(I)
    pub fn get(&self, label: &Label) -> Option<Value> {
        self.overrides.borrow().get(label).cloned()
    }
    
    // Use macro to generate type-specific getters for interventions
    intervention_getters!(
        get_f64 -> f64: as_f64,
        get_bool -> bool: as_bool,
        get_i64 -> i64: as_i64,
        get_vec_f64 -> Vec<f64>: as_vec_f64,
        get_vec_bool -> Vec<bool>: as_vec_bool,
        get_vec_i64 -> Vec<i64>: as_vec_i64,
        get_string -> String: as_string
    );

    /// Add intervention
    ///
    /// Mathematical correspondence: I' = I[ℓ := v]
    /// Unlike randomness, interventions can be overwritten (counterfactuals
    /// may modify interventions during exploration).
    pub fn set(&self, label: Label, value: Value) {
        self.overrides.borrow_mut().insert(label, value);
    }
    
    // Use macro to generate type-specific setters for interventions
    intervention_setters!(
        set_f64(f64) -> F64,
        set_bool(bool) -> Bool,
        set_i64(i64) -> I64,
        set_vec_f64(Vec<f64>) -> VecF64,
        set_vec_bool(Vec<bool>) -> VecBool,
        set_vec_i64(Vec<i64>) -> VecI64,
        set_string(String) -> String
    );

    /// Remove intervention
    ///
    /// Mathematical correspondence: I' = I \ {ℓ} (remove ℓ from domain)
    pub fn remove(&self, label: &Label) {
        self.overrides.borrow_mut().remove(label);
    }
}

/// Abstract gradient computation capability
///
/// Mathematical correspondence: Represents ability to compute G(R, I, ℓ).
/// We make this a trait to support multiple implementation strategies:
/// - NoGradients: For gradient-free inference
/// - TapeGradients: Record-and-replay automatic differentiation
/// - ClosureGradients: Store gradient functions
/// - DualNumbers: Forward-mode automatic differentiation
pub trait GradientCapability: Clone {
    /// Record a sampling operation for gradient computation
    ///
    /// Mathematical correspondence: When R(ℓ) ~ d, record information
    /// needed to compute ∂log P(R, I) / ∂R(ℓ) via chain rule.
    fn record_sample(
        &mut self,
        label: Label,
        value: f64,           // R(ℓ)
        log_density: f64,     // log d.density(R(ℓ))
        log_density_grad: f64, // ∂log d.density(R(ℓ)) / ∂R(ℓ)
    );

    /// Record an observation for gradient computation
    ///
    /// Mathematical correspondence: When observe(e, d), record contribution
    /// to gradient through the likelihood term.
    fn record_observation(
        &mut self,
        log_likelihood: f64,
        // For full implementation, would need gradient of e w.r.t. all labels
        // For Step 1, we simplify to empty vector
        gradient_contributions: Vec<(Label, f64)>,
    );

    /// Compute gradient with respect to specific label
    ///
    /// Mathematical correspondence: Evaluate G(R, I, ℓ) = ∂log P(R, I) / ∂R(ℓ)
    /// Returns 0.0 if ℓ ∉ dom(R) or ℓ ∈ dom(I) (Property 4)
    fn gradient(&self, label: &Label) -> f64;

    /// Get all non-zero gradients
    ///
    /// Mathematical correspondence: {(ℓ, G(R, I, ℓ)) | G(R, I, ℓ) ≠ 0}
    fn all_gradients(&self) -> HashMap<Label, f64>;
}

/// Minimal gradient capability that doesn't track gradients
///
/// For Step 1, we implement the simplest possible gradient capability.
/// This allows the mathematical framework to work without automatic differentiation.
#[derive(Clone, Debug)]
pub struct NoGradients;

impl GradientCapability for NoGradients {
    fn record_sample(&mut self, _: Label, _: f64, _: f64, _: f64) {
        // No-op: not tracking gradients
    }

    fn record_observation(&mut self, _: f64, _: Vec<(Label, f64)>) {
        // No-op: not tracking gradients
    }

    fn gradient(&self, _: &Label) -> f64 {
        0.0 // No gradients available
    }

    fn all_gradients(&self) -> HashMap<Label, f64> {
        HashMap::new() // Empty gradient vector
    }
}

/// The evaluation context for probabilistic programs
///
/// Mathematical correspondence: Represents state σ = (R, I, P, G) from
/// operational semantics. This is the core abstraction that maintains
/// all four fundamental mappings.
pub struct Context<G: GradientCapability> {
    /// R: Persistent randomness mapping
    ///
    /// Shared via Rc because counterfactual contexts fork and share the same R
    randomness: Rc<Randomness>,

    /// I: Intervention mapping (defines counterfactual world)
    ///
    /// Each context has its own interventions - this is what distinguishes
    /// factual from counterfactual evaluation
    interventions: Interventions,

    /// P: Accumulated log probability
    ///
    /// Mathematical correspondence: log P(R, I)
    /// We use log probability for numerical stability
    log_prob: RefCell<f64>,

    /// G: Gradient computation capability
    ///
    /// Optional because not all inference algorithms need gradients
    gradients: Option<RefCell<G>>,
}

impl<G: GradientCapability> Context<G> {
    /// Create new context with empty R, I, P=1 (log P=0), fresh G
    ///
    /// Mathematical correspondence: σ₀ = (∅, ∅, 0, G₀)
    pub fn new() -> Self {
        Context {
            randomness: Rc::new(Randomness::new()),
            interventions: Interventions::new(),
            log_prob: RefCell::new(0.0),
            gradients: None,
        }
    }

    /// Create context with gradient tracking enabled
    pub fn with_gradients(gradient_capability: G) -> Self {
        Context {
            randomness: Rc::new(Randomness::new()),
            interventions: Interventions::new(),
            log_prob: RefCell::new(0.0),
            gradients: Some(RefCell::new(gradient_capability)),
        }
    }

    /// Fork context for counterfactual evaluation
    ///
    /// Mathematical correspondence: Create σ' = (R, ∅, 0, G₀)
    /// This implements Property 5 (Counterfactual Consistency) by preserving R
    /// while resetting I, P, and G.
    pub fn fork_counterfactual(&self) -> Self {
        Context {
            randomness: Rc::clone(&self.randomness), // Share same R
            interventions: Interventions::new(),      // Empty I
            log_prob: RefCell::new(0.0),             // Reset P
            gradients: self.gradients.as_ref().map(|g| {
                RefCell::new(g.borrow().clone())     // Fresh G
            }),
        }
    }

    /// Get current log probability
    ///
    /// Mathematical correspondence: Evaluate log P(R, I)
    pub fn log_probability(&self) -> f64 {
        *self.log_prob.borrow()
    }

    /// Get probability (exponentiates log probability)
    ///
    /// Warning: Can underflow to 0 for very small probabilities
    pub fn probability(&self) -> f64 {
        self.log_probability().exp()
    }

    /// Access randomness mapping (read-only)
    pub fn randomness(&self) -> &Randomness {
        &self.randomness
    }

    /// Access interventions mapping
    pub fn interventions(&self) -> &Interventions {
        &self.interventions
    }

    /// Get gradient capability if available
    pub fn gradients(&self) -> Option<std::cell::Ref<G>> {
        self.gradients.as_ref().map(|g| g.borrow())
    }
}

/// Error type for context operations
#[derive(Debug, Clone)]
pub enum ContextError {
    /// Randomness persistence violation
    RandomnessPersistenceViolation(String),

    /// Type mismatch in value retrieval
    TypeMismatch {
        label: String,
        expected: &'static str,
        found: &'static str,
    },

    /// Distribution error during sampling
    DistributionError(String),

    /// Gradient computation error
    GradientError(String),

    /// General operation error
    OperationError(String),
}

impl std::fmt::Display for ContextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ContextError::RandomnessPersistenceViolation(msg) => {
                write!(f, "Randomness persistence violation: {}", msg)
            }
            ContextError::TypeMismatch { label, expected, found } => {
                write!(f, "Type mismatch at label '{}': expected {}, found {}",
                       label, expected, found)
            }
            ContextError::DistributionError(msg) => {
                write!(f, "Distribution error: {}", msg)
            }
            ContextError::GradientError(msg) => {
                write!(f, "Gradient error: {}", msg)
            }
            ContextError::OperationError(msg) => {
                write!(f, "Operation error: {}", msg)
            }
        }
    }
}

impl std::error::Error for ContextError {}

/// Macro to generate type-specific sampling operations
///
/// This eliminates the repetitive pattern across sample_f64, sample_bool, sample_i64.
/// Each follows the same 3-step process from our operational semantics:
/// 1. Check interventions (I overrides R)  
/// 2. Check cached randomness (R persistence)
/// 3. Sample fresh if needed
macro_rules! sample_operations {
    // For continuous distributions (support gradients)
    (continuous: $( ($name:ident, $typ:ty, $getter:ident, $setter:ident, $trait:ident) ),* $(,)?) => {
        $(
            /// Core sampling operation for strongly-typed values
            ///
            /// Mathematical correspondence: Implements sample(ℓ, d) semantic rules
            pub fn $name<D>(
                ctx: &Context<impl GradientCapability>,
                label: Label,
                distribution: &D,
            ) -> Result<$typ, ContextError>
            where
                D: $trait,
            {
                // Step 1: Check intervention (Property 2: Intervention Priority)
                if let Some(value) = ctx.interventions.$getter(&label) {
                    return Ok(value);
                }

                // Step 2: Check cached randomness (Property 1: Randomness Persistence)
                if let Some(value) = ctx.randomness.$getter(&label).ok() {
                    return Ok(value);
                }

                // Step 3: Sample fresh value
                let value = distribution.sample(&mut fastrand::Rng::new());
                
                // Cache in randomness (Property 1: Persistence)
                ctx.randomness.$setter(label.clone(), value)
                    .map_err(|e| ContextError::RandomnessPersistenceViolation(e))?;

                // Update probability (Property 3: Probability Factorization)
                let log_density = distribution.log_prob(value);
                *ctx.log_prob.borrow_mut() += log_density;

                // Record for gradient computation (Property 4: Gradient Computability)
                if let Some(gradients) = &ctx.gradients {
                    let log_grad = distribution.log_prob_grad(value);
                    gradients.borrow_mut().record_sample(
                        label,
                        value,
                        log_density,
                        log_grad,
                    );
                }

                Ok(value)
            }
        )*
    };
    
    // For discrete distributions (no gradients)  
    (discrete: $( ($name:ident, $typ:ty, $getter:ident, $setter:ident, $trait:ident) ),* $(,)?) => {
        $(
            /// Core sampling operation for discrete values
            pub fn $name<D>(
                ctx: &Context<impl GradientCapability>,
                label: Label,
                distribution: &D,
            ) -> Result<$typ, ContextError>
            where
                D: $trait,
            {
                // Step 1: Check intervention
                if let Some(value) = ctx.interventions.$getter(&label) {
                    return Ok(value);
                }

                // Step 2: Check cached randomness
                if let Some(value) = ctx.randomness.$getter(&label).ok() {
                    return Ok(value);
                }

                // Step 3: Sample fresh value
                let value = distribution.sample(&mut fastrand::Rng::new());
                
                // Cache in randomness
                ctx.randomness.$setter(label.clone(), value)
                    .map_err(|e| ContextError::RandomnessPersistenceViolation(e))?;

                // Update probability (no gradients for discrete)
                let log_density = distribution.log_prob(value);
                *ctx.log_prob.borrow_mut() += log_density;

                Ok(value)
            }
        )*
    };
}

/// Macro to generate type-specific observation and intervention operations
///
/// Eliminates repetitive patterns in observe_* and intervene_* functions
macro_rules! operation_functions {
    (observe_continuous: $( ($name:ident, $typ:ty, $trait:ident) ),* $(,)?) => {
        $(
            /// Core observation operation for continuous values
            pub fn $name<D>(
                ctx: &Context<impl GradientCapability>,
                value: $typ,
                distribution: &D,
            ) -> Result<(), ContextError>
            where
                D: $trait,
            {
                let log_likelihood = distribution.log_prob(value);
                *ctx.log_prob.borrow_mut() += log_likelihood;

                if let Some(gradients) = &ctx.gradients {
                    gradients.borrow_mut().record_observation(log_likelihood, vec![]);
                }

                Ok(())
            }
        )*
    };
    
    (observe_discrete: $( ($name:ident, $typ:ty, $trait:ident) ),* $(,)?) => {
        $(
            /// Core observation operation for discrete values
            pub fn $name<D>(
                ctx: &Context<impl GradientCapability>,
                value: $typ,
                distribution: &D,
            ) -> Result<(), ContextError>
            where
                D: $trait,
            {
                let log_likelihood = distribution.log_prob(value);
                *ctx.log_prob.borrow_mut() += log_likelihood;
                Ok(())
            }
        )*
    };
    
    (intervene: $( ($name:ident, $typ:ty, $setter:ident) ),* $(,)?) => {
        $(
            /// Core intervention operation
            pub fn $name(
                ctx: &Context<impl GradientCapability>,
                label: Label,
                value: $typ,
            ) {
                ctx.interventions.$setter(label, value);
            }
        )*
    };
}

// Generate all the type-specific operations using macros
sample_operations!(
    continuous: (sample_f64, f64, get_f64, set_f64, ContinuousDistribution)
);

sample_operations!(
    discrete: 
        (sample_bool, bool, get_bool, set_bool, DiscreteDistribution<bool>),
        (sample_i64, i64, get_i64, set_i64, DiscreteDistribution<i64>)
);

operation_functions!(
    observe_continuous: (observe_f64, f64, ContinuousDistribution)
);

operation_functions!(
    observe_discrete: 
        (observe_bool, bool, DiscreteDistribution<bool>),
        (observe_i64, i64, DiscreteDistribution<i64>)
);

operation_functions!(
    intervene:
        (intervene_f64, f64, set_f64),
        (intervene_bool, bool, set_bool),
        (intervene_i64, i64, set_i64)
);

/// Core sampling operation for f64 values
///
/// Mathematical correspondence: Implements semantic rules for sample(ℓ, d)
/// from operational semantics. This function embodies the core logic:
/// 1. Check interventions (I overrides R)
/// 2. Check cached randomness (R persistence)
/// 3. Sample fresh if needed
pub fn sample_f64<D>(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    distribution: &D,
) -> Result<f64, ContextError>
where
    D: ContinuousDistribution,
{
    // Step 1: Check intervention (Property 2: Intervention Priority)
    // Mathematical correspondence: ℓ ∈ dom(I) ⇒ return I(ℓ)
    if let Some(value) = ctx.interventions.get_f64(&label) {
        return Ok(value);
    }

    // Step 2: Check cached randomness (Property 1: Randomness Persistence)  
    // Mathematical correspondence: ℓ ∈ dom(R) ⇒ return R(ℓ)
    if let Some(value) = ctx.randomness.get_f64(&label).ok() {
        return Ok(value);
    }

    // Step 3: Sample fresh value
    // Mathematical correspondence: v ~ d, R' = R[ℓ := v], P' = P × d.density(v)

    // Sample from distribution
    let value = distribution.sample(&mut fastrand::Rng::new());

    // Cache in randomness (Property 1: Persistence)
    ctx.randomness.set_f64(label.clone(), value)
        .map_err(|e| ContextError::RandomnessPersistenceViolation(e))?;

    // Update probability (Property 3: Probability Factorization)
    let log_density = distribution.log_prob(value);
    *ctx.log_prob.borrow_mut() += log_density;

    // Record for gradient computation (Property 4: Gradient Computability)
    if let Some(gradients) = &ctx.gradients {
        let log_grad = distribution.log_prob_grad(value);
        gradients.borrow_mut().record_sample(
            label,
            value,
            log_density,
            log_grad,
        );
    }

    Ok(value)
}

/// Core sampling operation for boolean values
pub fn sample_bool<D>(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    distribution: &D,
) -> Result<bool, ContextError>
where
    D: DiscreteDistribution<bool>,
{
    // Step 1: Check intervention
    if let Some(value) = ctx.interventions.get_bool(&label) {
        return Ok(value);
    }

    // Step 2: Check cached randomness
    if let Some(value) = ctx.randomness.get_bool(&label).ok() {
        return Ok(value);
    }

    // Step 3: Sample fresh value
    let value = distribution.sample(&mut fastrand::Rng::new());

    // Cache in randomness
    ctx.randomness.set_bool(label.clone(), value)
        .map_err(|e| ContextError::RandomnessPersistenceViolation(e))?;

    // Update probability
    let log_density = distribution.log_prob(value);
    *ctx.log_prob.borrow_mut() += log_density;

    // No gradients for discrete distributions
    
    Ok(value)
}

/// Core sampling operation for integer values
pub fn sample_i64<D>(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    distribution: &D,
) -> Result<i64, ContextError>
where
    D: DiscreteDistribution<i64>,
{
    // Step 1: Check intervention
    if let Some(value) = ctx.interventions.get_i64(&label) {
        return Ok(value);
    }

    // Step 2: Check cached randomness
    if let Some(value) = ctx.randomness.get_i64(&label).ok() {
        return Ok(value);
    }

    // Step 3: Sample fresh value
    let value = distribution.sample(&mut fastrand::Rng::new());

    // Cache in randomness
    ctx.randomness.set_i64(label.clone(), value)
        .map_err(|e| ContextError::RandomnessPersistenceViolation(e))?;

    // Update probability
    let log_density = distribution.log_prob(value);
    *ctx.log_prob.borrow_mut() += log_density;

    // No gradients for discrete distributions
    
    Ok(value)
}

/// Core observation operation for continuous values
///
/// Mathematical correspondence: Implements observe(e, d) from operational semantics
pub fn observe_f64<D>(
    ctx: &Context<impl GradientCapability>,
    value: f64,
    distribution: &D,
) -> Result<(), ContextError>
where
    D: ContinuousDistribution,
{
    // Compute likelihood (Property 3: Probability Factorization)
    let log_likelihood = distribution.log_prob(value);

    // Update probability
    *ctx.log_prob.borrow_mut() += log_likelihood;

    // Record for gradient computation
    if let Some(gradients) = &ctx.gradients {
        // For Step 1, we don't track observation gradients
        // This would require automatic differentiation of the observed value
        gradients.borrow_mut().record_observation(log_likelihood, vec![]);
    }

    Ok(())
}

/// Core observation operation for boolean values
pub fn observe_bool<D>(
    ctx: &Context<impl GradientCapability>,
    value: bool,
    distribution: &D,
) -> Result<(), ContextError>
where
    D: DiscreteDistribution<bool>,
{
    let log_likelihood = distribution.log_prob(value);
    *ctx.log_prob.borrow_mut() += log_likelihood;
    
    // No gradient tracking for discrete observations
    
    Ok(())
}

/// Core observation operation for integer values
pub fn observe_i64<D>(
    ctx: &Context<impl GradientCapability>,
    value: i64,
    distribution: &D,
) -> Result<(), ContextError>
where
    D: DiscreteDistribution<i64>,
{
    let log_likelihood = distribution.log_prob(value);
    *ctx.log_prob.borrow_mut() += log_likelihood;
    
    // No gradient tracking for discrete observations
    
    Ok(())
}

/// Core intervention operations
///
/// Mathematical correspondence: Implements intervene(ℓ, v) which sets I(ℓ) = v
/// This is Pearl's do-operator: do(X = x)

/// Intervene to set a continuous variable
pub fn intervene_f64(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    value: f64,
) {
    ctx.interventions.set_f64(label, value);
}

/// Intervene to set a boolean variable
pub fn intervene_bool(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    value: bool,
) {
    ctx.interventions.set_bool(label, value);
}

/// Intervene to set an integer variable
pub fn intervene_i64(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    value: i64,
) {
    ctx.interventions.set_i64(label, value);
}

```

### Aleator-Forward Migration

```rust
// crates/aleator-forward/src/lib.rs

//! Forward sampling using the mathematical foundation
//!
//! This crate implements prior sampling (forward sampling from the generative model)
//! using the label-based mathematical framework.

use aleator_foundation::{Context, Label, GradientCapability, NoGradients, ContextError};
use aleator_foundation::{sample_f64, sample_bool, sample_i64, observe_f64, observe_bool, intervene_f64, intervene_bool};
use aleator_distributions::{ContinuousDistribution, DiscreteDistribution};

/// Configuration for forward sampling
#[derive(Debug, Clone)]
pub struct ForwardConfig {
    /// Number of samples to generate
    pub num_samples: usize,

    /// Random seed for reproducibility
    pub seed: Option<u64>,

    /// Whether to track log probabilities
    pub track_probabilities: bool,
}

impl Default for ForwardConfig {
    fn default() -> Self {
        ForwardConfig {
            num_samples: 1000,
            seed: None,
            track_probabilities: false,
        }
    }
}

/// Result of forward sampling
pub struct ForwardResult<T> {
    /// Generated samples
    pub samples: Vec<T>,

    /// Log probabilities (if tracked)
    pub log_probabilities: Option<Vec<f64>>,
}

/// A probabilistic program that can be executed for forward sampling
pub trait ForwardProgram<T> {
    /// Execute the program in a forward sampling context
    fn execute(&self, ctx: &Context<NoGradients>) -> Result<T, ContextError>;
}

/// Blanket implementation for closures
impl<T, F> ForwardProgram<T> for F
where
    F: Fn(&Context<NoGradients>) -> Result<T, ContextError>,
{
    fn execute(&self, ctx: &Context<NoGradients>) -> Result<T, ContextError> {
        self(ctx)
    }
}

/// Run forward sampling on a probabilistic program
///
/// Mathematical correspondence: This samples from the prior p(R) without
/// conditioning on any observations. In the notation P(R, I) with I = ∅,
/// this generates samples from P(R, ∅) ∝ ∏ᵢ P(Rᵢ).
pub fn forward<T, P>(
    program: P,
    config: ForwardConfig,
) -> Result<ForwardResult<T>, ContextError>
where
    T: Clone,
    P: ForwardProgram<T>,
{
    let mut samples = Vec::with_capacity(config.num_samples);
    let mut log_probabilities = if config.track_probabilities {
        Some(Vec::with_capacity(config.num_samples))
    } else {
        None
    };

    // Set up RNG with optional seeding
    if let Some(seed) = config.seed {
        fastrand::seed(seed);
    }

    for _ in 0..config.num_samples {
        // Create fresh context for each sample
        // Mathematical correspondence: σ₀ = (∅, ∅, 0, NoGradients)
        let ctx = Context::<NoGradients>::new();

        // Execute program
        let sample = program.execute(&ctx)?;
        samples.push(sample);

        // Record log probability if requested
        if let Some(ref mut log_probs) = log_probabilities {
            log_probs.push(ctx.log_probability());
        }
    }

    Ok(ForwardResult {
        samples,
        log_probabilities,
    })
}

/// Convenience function for simple forward sampling without configuration
pub fn sample_prior<T, P>(program: P) -> Result<T, ContextError>
where
    T: Clone,
    P: ForwardProgram<T>,
{
    let result = forward(program, ForwardConfig {
        num_samples: 1,
        ..Default::default()
    })?;

    Ok(result.samples.into_iter().next().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_distributions::{Normal, Bernoulli};

    #[test]
    fn test_simple_forward_sampling() {
        let program = |ctx: &Context<NoGradients>| -> Result<f64, ContextError> {
            // Use strongly-typed sample_f64 function instead of generic sample
            let x = sample_f64(ctx, Label::new("x"), &Normal::new(0.0, 1.0))?;
            Ok(x)
        };

        let result = forward(program, ForwardConfig {
            num_samples: 100,
            track_probabilities: true,
            ..Default::default()
        }).unwrap();

        assert_eq!(result.samples.len(), 100);
        assert!(result.log_probabilities.is_some());

        // Basic sanity check - samples should be roughly normal
        let mean: f64 = result.samples.iter().sum::<f64>() / 100.0;
        assert!(mean.abs() < 0.5, "Sample mean {} too far from 0", mean);
    }

    #[test]
    fn test_conditional_forward_sampling() {
        let program = |ctx: &Context<NoGradients>| -> Result<(bool, f64), ContextError> {
            // Use strongly-typed sample_bool for discrete coin flip
            let coin = sample_bool(ctx, Label::new("coin"), &Bernoulli::new(0.7))?;
            // Use strongly-typed sample_f64 for continuous values
            let value = if coin {
                sample_f64(ctx, Label::new("value_heads"), &Normal::new(1.0, 0.5))?
            } else {
                sample_f64(ctx, Label::new("value_tails"), &Normal::new(-1.0, 0.5))?
            };
            Ok((coin, value))
        };

        let result = forward(program, ForwardConfig {
            num_samples: 1000,
            ..Default::default()
        }).unwrap();

        let heads_count = result.samples.iter().filter(|(coin, _)| *coin).count();
        let heads_ratio = heads_count as f64 / 1000.0;

        // Should be approximately 0.7
        assert!((heads_ratio - 0.7).abs() < 0.05,
                "Heads ratio {} too far from 0.7", heads_ratio);
    }

    #[test]
    fn test_observation_and_intervention_api() {
        // Demonstrate the strongly-typed observation and intervention API
        let program = |ctx: &Context<NoGradients>| -> Result<f64, ContextError> {
            // Sample a parameter
            let mu = sample_f64(ctx, Label::new("mu"), &Normal::new(0.0, 10.0))?;
            
            // Observe some data (in forward mode this doesn't change sampling, but shows API)
            observe_f64(ctx, 0.8, &Normal::new(mu, 0.1))?;
            
            // Return the parameter
            Ok(mu)
        };

        // Test intervention capability
        let intervention_program = |ctx: &Context<NoGradients>| -> Result<f64, ContextError> {
            // Intervene to fix the parameter value
            intervene_f64(ctx, Label::new("mu"), 5.0);
            
            // This will return the intervened value, not a sample
            let mu = sample_f64(ctx, Label::new("mu"), &Normal::new(0.0, 10.0))?;
            Ok(mu)
        };

        // Test basic observation
        let result = sample_prior(program).unwrap();
        // Result should be a sample from Normal(0, 10), observation doesn't affect it in forward mode
        assert!(result.is_finite());

        // Test intervention
        let intervened_result = sample_prior(intervention_program).unwrap();
        assert_eq!(intervened_result, 5.0, "Intervention should fix value to 5.0");
    }

    #[test]
    fn test_mixed_types_strongly_typed() {
        // Test program with multiple different value types
        let program = |ctx: &Context<NoGradients>| -> Result<(f64, bool, i64), ContextError> {
            // Continuous variable
            let temperature = sample_f64(ctx, Label::new("temperature"), &Normal::new(20.0, 5.0))?;
            
            // Discrete boolean
            let is_sunny = sample_bool(ctx, Label::new("sunny"), &Bernoulli::new(0.6))?;
            
            // Integer variable (placeholder - would need Poisson or similar discrete dist)
            // For now, just sample 0 or 1 and cast to i64
            let count = if sample_bool(ctx, Label::new("count_flip"), &Bernoulli::new(0.3))? { 1 } else { 0 };
            
            Ok((temperature, is_sunny, count))
        };

        let result = sample_prior(program).unwrap();
        
        // Basic sanity checks
        let (temp, sunny, count) = result;
        assert!(temp.is_finite());
        assert!(count == 0 || count == 1);
        println!("Sample: temp={:.1}°C, sunny={}, count={}", temp, sunny, count);
    }
}
```

## Risk Analysis and Mitigation

### Critical Risks

#### Risk 1: Type System Complexity Explosion
**Problem**: The type-erased storage system (`TypeErasedValue`) might introduce subtle runtime type errors or performance issues.

**Indicators**:
- Runtime panics on type mismatches
- Significant performance regression vs current system
- Memory leaks from improper `Any` handling

**Mitigation Strategy**:
- Extensive unit testing of type erasure/downcasting
- Property-based testing with random types
- Benchmarks comparing to current address-based system
- Consider compile-time type-indexed approach if performance inadequate

**Contingency Plan**: If type erasure proves problematic, fall back to code generation approach where each label has a compile-time type association.

#### Risk 2: Randomness Persistence Violations
**Problem**: The mathematical framework requires strict persistence (Property 1), but implementation bugs could violate this, leading to incorrect counterfactual reasoning.

**Indicators**:
- Panic on `R.set()` for existing labels
- Inconsistent results between repeated runs with same randomness
- Counterfactual queries giving impossible results

**Mitigation Strategy**:
- Debug assertions in `Randomness::set()` to catch violations
- Comprehensive test suite verifying persistence across complex control flow
- Property-based testing of counterfactual consistency

**Contingency Plan**: Add runtime tracing mode that logs all R and I operations for debugging persistence violations.

#### Risk 3: Performance Regression
**Problem**: The new system might be significantly slower than the current address-based approach due to hash map overhead and type erasure.

**Indicators**:
- Forward sampling >2x slower than current system
- Memory usage significantly higher
- Hash map operations dominating profiles

**Mitigation Strategy**:
- Benchmark against current system before migration
- Profile critical paths with `criterion` and `flamegraph`
- Consider optimizations: SmallVec for small contexts, specialized storage for f64
- Use `FxHashMap` instead of `HashMap` for better performance

**Contingency Plan**: Implement specialized fast paths for common types (f64, bool) while maintaining general type-erased fallback.

#### Risk 4: Label Design Limitations
**Problem**: Static string labels might be too restrictive for complex models with loops or dynamic structure.

**Indicators**:
- Users unable to express models that worked with address system
- Collision issues with programmatically generated labels
- Complex workarounds needed for hierarchical models

**Mitigation Strategy**:
- Start with simple models and gradually test more complex cases
- Design label macro system for hierarchical labels: `label!("param", i, j)`
- Document best practices for label naming

**Contingency Plan**: Extend label system to support structured labels with dynamic components while maintaining compile-time guarantees where possible.

### Development Risks

#### Risk 5: Integration Complexity
**Problem**: Integrating the new system with existing `aleator-distributions` and other crates might require extensive changes.

**Mitigation Strategy**:
- Maintain backward compatibility in `aleator-distributions` by adding new trait methods as default implementations
- Use adapter patterns to bridge old and new systems during transition
- Implement new traits alongside existing ones initially

#### Risk 6: Testing Coverage Gaps
**Problem**: The mathematical properties are complex and might be under-tested, leading to subtle correctness bugs.

**Mitigation Strategy**:
- Property-based testing of all five mathematical properties
- Formal verification using model checkers for critical properties where feasible
- Cross-validation against reference implementations

## Implementation Timeline

### Phase 1 (Week 1): Core Foundation
1. **Days 1-2**: Implement `aleator-foundation` crate with basic types
2. **Days 3-4**: Implement `sample`, `observe`, `intervene` operations
3. **Days 5-7**: Comprehensive testing and benchmarking vs current system

### Phase 2 (Week 2): Forward Migration
1. **Days 1-3**: Implement new `aleator-forward` with label-based API
2. **Days 4-5**: Port existing forward sampling tests to new system
3. **Days 6-7**: Performance optimization and documentation

### Phase 3 (Week 3): Integration and Validation
1. **Days 1-2**: Integration testing with `aleator-distributions`
2. **Days 3-4**: Complex model testing (hierarchical, conditional)
3. **Days 5-7**: Documentation, examples, and preparation for Step 2

## Success Metrics

### Functional Correctness
- [ ] All mathematical properties verified via property-based tests
- [ ] Forward sampling produces statistically correct results
- [ ] Complex models (hierarchical, conditional) work correctly
- [ ] Counterfactual queries produce reasonable results

### Performance Benchmarks
- [ ] Forward sampling within 50% of current performance
- [ ] Memory usage within 2x of current system
- [ ] No memory leaks in long-running programs

### Code Quality
- [ ] >90% test coverage on core mathematical operations
- [ ] Comprehensive documentation with mathematical correspondence
- [ ] No clippy warnings
- [ ] Property-based tests pass for 10,000+ iterations

## Migration Guide for Users

### Before (Current System)
```rust
use aleator_mcmc::{mcmc, MCMCConfig};
use aleator_distributions::{normal, beta};

let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    let p = ctx.sample(&beta(1.0, 1.0))?;
    ctx.observe(&normal(p, 0.1), 0.8)?;
    Ok(p)
};

let result = mcmc(model, MCMCConfig::default())?;
```

### After (New System)
```rust
use aleator_forward::{forward, ForwardConfig};
use aleator_foundation::{Context, Label, NoGradients, sample, observe};
use aleator_distributions::{Normal, Beta};

let model = |ctx: &Context<NoGradients>| -> Result<f64, ContextError> {
    let p = sample(ctx, Label::new("p"), &Beta::new(1.0, 1.0))?;
    observe(ctx, 0.8, &Normal::new(p, 0.1))?;
    Ok(p)
};

let result = forward(model, ForwardConfig::default())?;
```

### Key Changes
1. **Labels instead of automatic addressing**: Must provide explicit labels
2. **Context type parameter**: `Context<G>` where `G: GradientCapability`
3. **Explicit function calls**: `sample()`, `observe()` instead of methods
4. **Different result types**: Forward sampling returns `ForwardResult<T>`

## Step 2 Preparation

This Step 1 implementation sets up for Step 2 (MCMC migration) by:

1. **Establishing core mathematical foundation** that MCMC will build upon
2. **Proving label-based system works** for forward sampling
3. **Validating performance** is acceptable for production use
4. **Creating migration patterns** that MCMC can follow

**Critical Step 2 Dependencies**:
- Trace system must be redesigned for labels instead of addresses
- Proposal mechanisms need label-based parameter selection
- Gradient capability must be extended for continuous distributions
- Counterfactual queries must integrate with MCMC inference

The success of Step 1 is measured not just by its own functionality, but by how well it enables Step 2's MCMC migration while maintaining the mathematical rigor that motivates this entire effort.

## Conclusion

This implementation plan provides a mathematically rigorous foundation while being pragmatic about engineering constraints. The focus on `aleator-forward` first allows us to validate the core concepts without the complexity of MCMC trace replay, while the comprehensive risk analysis ensures we can adapt if our assumptions prove incorrect.

The key insight is that we're not just changing APIs - we're implementing a fundamentally different mathematical model of probabilistic computation that enables counterfactual reasoning. This Step 1 lays the groundwork for that transformation while keeping the engineering risk manageable.
