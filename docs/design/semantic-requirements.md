# A Mathematical Foundation for Probabilistic Programming with Counterfactual Inference

## Introduction: What Are We Building and Why?

Imagine you're writing a program that needs to reason about uncertainty. Perhaps you're modeling a medical diagnosis system that must consider various symptoms and their probabilities, or you're building a robot that needs to infer the locations of objects from noisy sensor data. Traditional programming languages force us to handle this uncertainty manually, often leading to complex, error-prone code. A probabilistic programming language (PPL) extends a regular programming language with primitives for expressing and reasoning about uncertainty in a principled way.

But we want to go further. We also want our language to answer counterfactual questions—questions about what would have happened if things had been different. For instance, "Given that a patient recovered after taking a medication, would they have recovered if they hadn't taken it?" These questions are fundamental to causal reasoning and decision-making, yet they require careful mathematical treatment to answer correctly.

This document presents the minimal mathematical foundation needed to build such a language. We'll develop this foundation step by step, explaining not just what structures we need, but why we need them and how they fit together.

## Part I: Mathematical Preliminaries

### Probability Spaces and Random Variables

Let's begin with the basic mathematical objects we'll need. A **probability space** is a triple (Ω, F, P) where:

- **Ω** (capital omega) is the _sample space_—the set of all possible outcomes
- **F** is a _σ-algebra_ (sigma-algebra) on Ω—a collection of subsets of Ω that we can assign probabilities to
- **P** is a _probability measure_—a function that assigns probabilities to events in F

Don't worry if the σ-algebra seems abstract; for our purposes, you can think of it as "the collection of events we care about measuring." The key insight is that P tells us the probability of events, and it must satisfy three axioms:

1. P(A) ≥ 0 for all events A (probabilities are non-negative)
2. P(Ω) = 1 (something must happen)
3. For disjoint events A₁, A₂, ..., we have P(A₁ ∪ A₂ ∪ ...) = P(A₁) + P(A₂) + ... (probabilities add for mutually exclusive events)

A **random variable** X is a function X: Ω → V that maps outcomes to values. For instance, if we're rolling a die, Ω might be {⚀, ⚁, ⚂, ⚃, ⚄, ⚅} and X might map each face to its number of dots. The notation X ~ D means "X is distributed according to distribution D."

### Conditional Probability and Independence

**Conditional probability** P(A|B) represents the probability of event A given that we know B has occurred. It's defined as:

P(A|B) = P(A ∩ B) / P(B)

This formula captures the intuition that we're "zooming in" on the world where B is true and asking about A's probability in that restricted world.

Two events A and B are **independent** if P(A ∩ B) = P(A) × P(B), which is equivalent to saying P(A|B) = P(A)—knowing B doesn't change our belief about A.

### The Challenge of Counterfactuals

Here's where things get subtle. Consider this question: "If I had taken an umbrella this morning (when in fact I didn't), would I have stayed dry in the rain?" This is a **counterfactual** question—it asks about an alternative world that didn't actually occur.

The challenge is that standard probability theory doesn't directly handle such questions. We can compute P(dry | took umbrella) using conditional probability, but this conditions on people who actually took umbrellas. The counterfactual asks about _the same day_ (with the same weather patterns, the same everything else) but with a different action. This requires us to maintain some aspects of the world while changing others—a concept we'll formalize using **persistent randomness**.

## Part II: The Core Mathematical Framework

### 1. The Fundamental Mappings

Our framework rests on four fundamental mathematical objects. Think of these as the "state" that our probabilistic program maintains:

#### Mapping R: Label → Value (Persistent Randomness)

The mapping **R** (for "randomness") associates labels with values. Formally:

R: L → V

where L is the set of labels and V is the set of all possible values. This mapping captures all the random choices made during program execution. The crucial property is that R remains fixed across different evaluations of the same program, including counterfactual evaluations.

Why do we need this? Consider a simple program:

```
x = flip(0.5)  // 50% chance of true/false
y = flip(0.5)
```

If we run this program twice, we might get different values for x and y each time. But for counterfactual reasoning, we need to ask: "In the specific run where x was true and y was false, what would have happened if we forced x to be false?" This requires us to remember that y was false in that particular run—hence the need for persistent randomness.

#### Mapping I: Label ⇀ Value (Interventions)

The mapping **I** (for "interventions") is a partial function that overrides certain random values. The notation ⇀ indicates a partial function—I is only defined for some labels, not all. Formally:

I: L ⇀ V

This represents our counterfactual modifications. When we ask "what if x had been 5?", we're defining I(x) = 5.

#### Function P: (R, I) → ℝ (Probability Density)

The function **P** computes the probability (or probability density) of the current state. It takes both R and I as inputs because the probability depends on both the random choices and any interventions. Formally:

P: (R × I) → [0, ∞)

Note that P can exceed 1 because it might be a probability density rather than a probability. For discrete distributions, P gives probabilities; for continuous distributions, it gives densities.

#### Function G: (R, I, Label) → ℝ (Gradient Mapping)

The function **G** computes gradients of the log probability with respect to continuous random variables. Formally:

G: (R × I × L) → ℝ

For a continuous random variable at label ℓ, G(R, I, ℓ) = ∂log P(R, I) / ∂R(ℓ).

This is essential for gradient-based inference algorithms like Hamiltonian Monte Carlo (HMC), which need to know how the probability changes as we vary continuous parameters.

### 2. The Required Properties

Now let's formalize the properties these mappings must satisfy for correct probabilistic and counterfactual inference.

#### Property 1: Randomness Persistence

**Statement**: Once R(ℓ) is defined for a label ℓ, it remains fixed throughout all evaluations within the same execution context.

**Formal notation**: If R(ℓ) = v at time t₁, then R(ℓ) = v at all times t > t₁ within the same execution.

**Why this is necessary**: This property ensures that when we ask counterfactual questions, we're asking about the same "random seed" or "possible world." Without this, we'd be comparing different random events rather than the same event under different conditions.

Consider a medical example: A patient has a certain genetic makeup (random), receives treatment (intervention), and recovers (outcome). To ask "would they have recovered without treatment?", we must maintain the same genetic makeup (same R) while changing only the treatment (different I).

#### Property 2: Intervention Priority

**Statement**: When evaluating a random variable at label ℓ, interventions override randomness.

**Formal notation**:

```
eval(ℓ) = {
    I(ℓ)  if ℓ ∈ dom(I)
    R(ℓ)  if ℓ ∉ dom(I) and ℓ ∈ dom(R)
    draw(distribution(ℓ))  otherwise
}
```

where dom(f) denotes the domain of function f (the set of inputs for which f is defined).

**Why this is necessary**: This property formalizes how counterfactuals work. When we intervene to set x = 5, this intervention must override whatever random value x would have had. This is Pearl's do-operator: do(X = x) forces X to take value x regardless of its natural distribution.

#### Property 3: Probability Factorization

**Statement**: The total probability factorizes into the product of individual sampling probabilities for non-intervened variables and observation likelihoods.

**Formal notation**:
P(R, I) = ∏*{ℓ ∉ dom(I)} P*ℓ(R(ℓ)) × ∏\_{observations o} P(o | R, I)

where P_ℓ is the probability distribution for the random variable at label ℓ.

**Why this is necessary**: This property ensures that probability calculations are compositional—we can build up the total probability by multiplying individual probabilities. This is fundamental to probabilistic inference because it allows us to:

1. Score different possible worlds (different R values) by their probability
2. Correctly account for evidence through observation likelihoods
3. Ensure interventions don't contribute to the probability (since we're forcing them)

#### Property 4: Gradient Computability

**Statement**: For continuous random variables that aren't intervened upon, we can compute the gradient of the log probability.

**Formal notation**: For ℓ ∉ dom(I) where R(ℓ) is continuous:
G(R, I, ℓ) = ∂log P(R, I) / ∂R(ℓ) is well-defined and computable.

**Why this is necessary**: Many modern inference algorithms use gradients to efficiently explore the space of possible values. Without gradients, we're limited to:

- Discrete enumeration (only works for small discrete spaces)
- Random walk proposals (inefficient for high dimensions)
- Grid search (suffers from the curse of dimensionality)

Gradients enable algorithms like:

- Hamiltonian Monte Carlo (uses gradients to propose distant but high-probability samples)
- Variational inference (uses gradients to optimize an approximation)
- Maximum likelihood estimation (uses gradients to find the most likely parameters)

#### Property 5: Counterfactual Consistency

**Statement**: Counterfactual queries preserve randomness while applying interventions.

**Formal notation**: For a counterfactual query CF(obs, I, query):

1. First evaluate obs with state (R, ∅) to constrain R based on observations
2. Then evaluate query with state (R, I) using the same R but with interventions I

**Why this is necessary**: This property captures the three-step process of counterfactual reasoning that Pearl identified:

1. **Abduction**: Given observations, infer what the random state must have been
2. **Action**: Apply interventions to create a counterfactual world
3. **Prediction**: Evaluate the query in this counterfactual world

Without this consistency, we wouldn't be answering counterfactual questions correctly—we'd either be using different randomness (giving us a different individual) or not properly conditioning on observations (ignoring evidence).

### 3. Operational Semantics

Now let's formally specify how programs execute in our framework. Operational semantics define the precise rules for how each operation transforms the program state.

#### State Definition

The state σ (sigma) of our system is a 4-tuple:

σ = (R, I, P, G)

where:

- R is the randomness mapping (as defined above)
- I is the intervention mapping (as defined above)
- P ∈ ℝ is the accumulated log probability (we use log for numerical stability)
- G is an optional gradient tracking mechanism

The notation σ.R means "the R component of state σ."

#### Semantic Rules

We'll use inference rules notation. A rule like:

```
premise₁    premise₂    ...
─────────────────────────────
        conclusion
```

means "if all the premises are true, then the conclusion follows."

**Sample Operation**

```
ℓ ∈ dom(I)
─────────────────────────────────
⟨sample(ℓ, d), σ⟩ → ⟨I(ℓ), σ⟩
```

This rule says: if label ℓ has an intervention, return the intervened value without changing the state. The notation ⟨e, σ⟩ → ⟨v, σ'⟩ means "expression e in state σ evaluates to value v and new state σ'."

```
ℓ ∉ dom(I)    ℓ ∈ dom(R)
─────────────────────────────────
⟨sample(ℓ, d), σ⟩ → ⟨R(ℓ), σ⟩
```

If there's no intervention but we've already sampled this label, return the cached value.

```
ℓ ∉ dom(I)    ℓ ∉ dom(R)    v ~ d
σ' = σ[R(ℓ) := v, P := P + log d.density(v)]
───────────────────────────────────────────────
⟨sample(ℓ, d), σ⟩ → ⟨v, σ'⟩
```

If this is a fresh sample, draw from the distribution, cache it, and update the probability. The notation σ[R(ℓ) := v] means "σ with R updated to map ℓ to v."

**Observe Operation**

```
P' = P + log d.density(e)
─────────────────────────────────────
⟨observe(e, d), σ⟩ → ⟨(), σ[P := P']⟩
```

Observations add their log likelihood to the accumulated probability. The () represents "unit" or "void"—observe doesn't return a value.

**Intervention Operation**

```
I' = I[ℓ := v]
───────────────────────────────────
⟨intervene(ℓ, v), σ⟩ → ⟨(), σ[I := I']⟩
```

Interventions update the I mapping.

**Counterfactual Query**

```
σ₁ = (R, ∅, 0, G)           // Fresh state with empty interventions
⟨obs, σ₁⟩ →* ⟨_, σ₂⟩        // Execute observations (→* means multiple steps)
σ₃ = (σ₂.R, int, 0, G)      // Keep R, apply interventions, reset probability
⟨query, σ₃⟩ →* ⟨v, σ₄⟩      // Execute query
─────────────────────────────────────────────────────────────────
⟨counterfactual(obs, int, query), σ⟩ → ⟨v, σ₄⟩
```

This complex rule captures the three-step counterfactual process we discussed earlier.

## Part III: Why Each Component Is Necessary

Let's examine why we can't eliminate any component from our minimal framework.

### Why We Need Labels (Not Just Sequential Sampling)

You might wonder: why not just sample in order and remember the sequence? Consider this program:

```
if flip(0.5):
    x = normal(0, 1)
else:
    x = normal(10, 1)
y = normal(x, 1)
```

The number and identity of random variables depends on runtime values. Without labels, we can't reliably identify "which random choice is which" across different execution paths. Labels give us a stable way to refer to specific random choices regardless of control flow.

### Why Interventions Must Be Separate from Randomness

You might think: why not just modify R directly for interventions? The problem is that we need to distinguish between:

1. Values that happened to occur (R)
2. Values we're forcing to occur (I)

This distinction matters for probability calculations. If x randomly happened to be 5, it contributes log P(x=5) to our probability. But if we intervened to set x=5, it contributes 0 to the log probability (probability 1 corresponds to log probability 0). The separation between R and I lets us track this distinction.

### Why We Need Explicit Probability Tracking

Couldn't we just replay the program and recalculate probabilities when needed? While possible, this would be inefficient and would complicate the semantics. By accumulating probability as we go:

1. We can detect impossible conditions early (when P becomes 0)
2. We can use the accumulated probability for algorithms like importance sampling
3. We maintain a clear separation between sampling and scoring

### Why Gradients Must Be Part of the Framework

You might argue that gradients are an implementation detail. However, gradients fundamentally change what operations are meaningful. Consider:

```
x = normal(0, 1)
if x > 0:
    y = 1
else:
    y = 0
```

This program is valid, but we can't compute ∂y/∂x because y is discontinuous in x. If we want to support gradient-based inference, we must:

1. Track which operations preserve differentiability
2. Ensure continuous distributions are sampled with continuous representations
3. Provide a mechanism to compute and propagate gradients

By including gradients in our formal framework, we make these requirements explicit rather than discovering them as implementation surprises.

## Part IV: Implementation in Rust

Now let's implement this mathematical framework in Rust. The challenge is to maintain mathematical rigor while providing an ergonomic interface. We'll build up the implementation piece by piece, with extensive documentation explaining how each part connects to our mathematical foundation.

### Core Type Definitions

```rust
use std::collections::HashMap;
use std::any::Any;
use std::rc::Rc;
use std::cell::RefCell;

/// A Label identifies a specific random choice in the program.
///
/// Mathematical correspondence: This is an element of the set L in our
/// mapping R: L → V. We use &'static str for efficiency and to ensure
/// labels can be used as compile-time constants.
///
/// The label must uniquely identify a random choice across all possible
/// execution paths. In practice, this means using descriptive names or
/// source locations.
#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct Label(pub &'static str);

/// The persistent randomness mapping R: Label → Value
///
/// Mathematical correspondence: This implements the mapping R from our
/// formal framework. Once a label is associated with a value, that
/// association persists throughout the execution context.
///
/// We use Box<dyn Any> to store heterogeneous types, which corresponds
/// to our mathematical framework where V is the universe of all possible
/// values. The downcast operations ensure type safety at runtime.
pub struct Randomness {
    /// The actual mapping from labels to values
    ///
    /// We use RefCell for interior mutability because we need to update
    /// this mapping during execution while maintaining multiple references
    /// to the containing structure.
    values: RefCell<HashMap<Label, Box<dyn Any>>>,
}

impl Randomness {
    /// Create an empty randomness mapping
    ///
    /// Mathematical correspondence: R = ∅ (empty function)
    pub fn new() -> Self {
        Randomness {
            values: RefCell::new(HashMap::new()),
        }
    }

    /// Look up a value in the randomness mapping
    ///
    /// Mathematical correspondence: Evaluating R(ℓ)
    ///
    /// Returns None if ℓ ∉ dom(R), corresponding to the mathematical
    /// case where R is undefined at ℓ.
    ///
    /// The type parameter T allows us to maintain type safety despite
    /// the heterogeneous storage. If the stored type doesn't match T,
    /// this will return None (or panic in a debug build).
    pub fn get<T>(&self, label: &Label) -> Option<T>
    where
        T: Clone + 'static,
    {
        self.values
            .borrow()
            .get(label)
            .and_then(|boxed_value| {
                // Attempt to downcast the stored Any to the requested type T
                boxed_value.downcast_ref::<T>().cloned()
            })
    }

    /// Set a value in the randomness mapping
    ///
    /// Mathematical correspondence: R' = R[ℓ := v]
    ///
    /// This operation extends R with a new mapping. If ℓ was already
    /// in dom(R), this violates our persistence property and indicates
    /// a bug in the implementation.
    pub fn set<T>(&self, label: Label, value: T)
    where
        T: 'static,
    {
        let mut values = self.values.borrow_mut();

        // In a production implementation, we might want to check if
        // the label already exists and panic or return an error
        if values.contains_key(&label) {
            panic!("Attempting to overwrite persistent randomness at {:?}", label);
        }

        values.insert(label, Box::new(value));
    }

    /// Create a copy of this randomness mapping
    ///
    /// Mathematical correspondence: Creating a new mapping R' = R
    ///
    /// This is necessary for counterfactual queries where we need to
    /// preserve R across different evaluation contexts.
    ///
    /// Note: This is a shallow clone of the HashMap structure, but the
    /// Box<dyn Any> values are shared. This is safe because we never
    /// mutate values, only add new ones.
    pub fn fork(&self) -> Self {
        Randomness {
            values: RefCell::new(self.values.borrow().clone()),
        }
    }
}

/// The intervention mapping I: Label ⇀ Value
///
/// Mathematical correspondence: This implements the partial function I
/// from our formal framework. I represents the counterfactual modifications
/// we want to make to the execution.
///
/// The key difference from Randomness is that Interventions represents
/// external modifications rather than natural random outcomes.
pub struct Interventions {
    /// The mapping from labels to intervened values
    ///
    /// This uses the same heterogeneous storage strategy as Randomness
    overrides: RefCell<HashMap<Label, Box<dyn Any>>>,
}

impl Interventions {
    /// Create an empty intervention set
    ///
    /// Mathematical correspondence: I = ∅ (empty partial function)
    ///
    /// This represents the factual world with no interventions
    pub fn new() -> Self {
        Interventions {
            overrides: RefCell::new(HashMap::new()),
        }
    }

    /// Check if a label has an intervention
    ///
    /// Mathematical correspondence: ℓ ∈ dom(I)
    pub fn has(&self, label: &Label) -> bool {
        self.overrides.borrow().contains_key(label)
    }

    /// Get an intervened value
    ///
    /// Mathematical correspondence: Evaluating I(ℓ)
    ///
    /// Returns None if ℓ ∉ dom(I)
    pub fn get<T>(&self, label: &Label) -> Option<T>
    where
        T: Clone + 'static,
    {
        self.overrides
            .borrow()
            .get(label)
            .and_then(|boxed_value| {
                boxed_value.downcast_ref::<T>().cloned()
            })
    }

    /// Add an intervention
    ///
    /// Mathematical correspondence: I' = I[ℓ := v]
    ///
    /// This extends I to map ℓ to v. If ℓ was already in dom(I),
    /// this overwrites the previous intervention.
    pub fn set<T>(&self, label: Label, value: T)
    where
        T: 'static,
    {
        self.overrides
            .borrow_mut()
            .insert(label, Box::new(value));
    }
}
```

### Gradient Capability Abstraction

```rust
/// Abstract representation of gradient computation capability
///
/// Mathematical correspondence: This trait represents the ability to
/// compute G(R, I, ℓ) = ∂log P(R, I) / ∂R(ℓ).
///
/// We make this a trait rather than a concrete type because there are
/// multiple valid implementation strategies:
/// - Tape-based: Record operations and replay backwards
/// - Closure-based: Store gradient functions at each operation
/// - Dual numbers: Use automatic differentiation
/// - Symbolic: Build expression trees
///
/// The trait abstraction lets us choose the appropriate strategy without
/// changing the core semantics.
pub trait GradientCapability: Clone {
    /// Record that we sampled a value
    ///
    /// Mathematical correspondence: When we sample R(ℓ) ~ d, we need
    /// to record:
    /// - The contribution log d.density(R(ℓ)) to log P
    /// - The gradient ∂log d.density(R(ℓ)) / ∂R(ℓ)
    ///
    /// This information is sufficient to later compute ∂log P / ∂R(ℓ)
    /// using the chain rule.
    fn record_sample(
        &mut self,
        label: Label,
        value: f64,           // The sampled value
        log_density: f64,     // log d.density(value)
        log_density_grad: f64, // ∂log d.density(value) / ∂value
    );

    /// Record an observation
    ///
    /// Mathematical correspondence: When we observe e ~ d, we need
    /// to record the contribution to the gradient through e.
    ///
    /// This is more complex than sampling because e might depend on
    /// multiple random variables through a complex computation.
    fn record_observation(
        &mut self,
        log_likelihood: f64,
        gradient_contributions: Vec<(Label, f64)>,
    );

    /// Compute the gradient with respect to a specific label
    ///
    /// Mathematical correspondence: Evaluate G(R, I, ℓ)
    ///
    /// This should return 0 if:
    /// - ℓ ∉ dom(R) (never sampled)
    /// - ℓ ∈ dom(I) (intervened, so gradient is 0)
    /// - R(ℓ) is discrete (no gradient exists)
    fn gradient(&self, label: &Label) -> f64;

    /// Get all non-zero gradients
    ///
    /// Mathematical correspondence: Evaluate G(R, I, ·) for all labels
    ///
    /// This returns the gradient vector needed for algorithms like HMC
    fn all_gradients(&self) -> HashMap<Label, f64>;
}

/// A trivial gradient capability that doesn't actually track gradients
///
/// This is useful when we don't need gradients (e.g., for discrete models
/// or when using gradient-free inference algorithms).
#[derive(Clone)]
pub struct NoGradients;

impl GradientCapability for NoGradients {
    fn record_sample(&mut self, _: Label, _: f64, _: f64, _: f64) {
        // Do nothing - we're not tracking gradients
    }

    fn record_observation(&mut self, _: f64, _: Vec<(Label, f64)>) {
        // Do nothing
    }

    fn gradient(&self, _: &Label) -> f64 {
        0.0 // No gradients available
    }

    fn all_gradients(&self) -> HashMap<Label, f64> {
        HashMap::new() // Empty gradient vector
    }
}
```

### The Evaluation Context

```rust
/// The evaluation context for probabilistic programs
///
/// Mathematical correspondence: This represents the state σ = (R, I, P, G)
/// from our operational semantics.
///
/// The context maintains all the information needed to execute a
/// probabilistic program and compute its probability.
pub struct Context<G: GradientCapability> {
    /// R: The persistent randomness mapping
    ///
    /// This is shared via Rc (reference counting) because multiple
    /// contexts might share the same randomness (e.g., in counterfactual
    /// queries). The RefCell provides interior mutability.
    pub randomness: Rc<Randomness>,

    /// I: The intervention mapping
    ///
    /// Each context has its own interventions because different
    /// counterfactual queries apply different interventions to the
    /// same underlying randomness.
    pub interventions: Interventions,

    /// P: The accumulated log probability
    ///
    /// We use log probability instead of probability for numerical
    /// stability. Since probabilities multiply, log probabilities add,
    /// avoiding underflow for small probabilities.
    ///
    /// Mathematical correspondence: P = log ∏ P(R(ℓ)) × ∏ P(observations)
    pub log_prob: RefCell<f64>,

    /// G: The gradient tracking capability
    ///
    /// This is optional because not all inference algorithms need
    /// gradients. When present, it tracks the information needed
    /// to compute ∂log P / ∂R(ℓ).
    pub gradients: Option<RefCell<G>>,
}

impl<G: GradientCapability> Context<G> {
    /// Create a new context with empty randomness and interventions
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

    /// Create a new context with gradient tracking
    ///
    /// Use this when you need gradient-based inference
    pub fn with_gradients(gradient_capability: G) -> Self {
        Context {
            randomness: Rc::new(Randomness::new()),
            interventions: Interventions::new(),
            log_prob: RefCell::new(0.0),
            gradients: Some(RefCell::new(gradient_capability)),
        }
    }

    /// Fork this context for a counterfactual query
    ///
    /// Mathematical correspondence: Creating σ' = (R, ∅, 0, G₀)
    ///
    /// This preserves the randomness R (ensuring counterfactual consistency)
    /// while resetting interventions, probability, and gradients.
    ///
    /// This operation is crucial for implementing the three-step
    /// counterfactual process: abduction, action, prediction.
    pub fn fork_counterfactual(&self) -> Self {
        Context {
            randomness: Rc::clone(&self.randomness), // Share the same R
            interventions: Interventions::new(),      // Fresh interventions
            log_prob: RefCell::new(0.0),             // Reset probability
            gradients: self.gradients.as_ref().map(|g| {
                RefCell::new(g.borrow().clone())     // Fresh gradient tracker
            }),
        }
    }

    /// Get the current log probability
    ///
    /// Mathematical correspondence: Evaluate P(R, I)
    pub fn log_probability(&self) -> f64 {
        *self.log_prob.borrow()
    }

    /// Get the probability (not log)
    ///
    /// This exponentiates the log probability. Be careful: this can
    /// underflow to 0 for very small probabilities.
    pub fn probability(&self) -> f64 {
        self.log_probability().exp()
    }
}
```

### Core Operations Implementation

```rust
/// A probability distribution that can be sampled
///
/// Mathematical correspondence: This represents a probability distribution
/// d such that we can:
/// 1. Sample values: v ~ d
/// 2. Evaluate densities: d.density(v)
/// 3. Compute gradients: ∂log d.density(v) / ∂v (for continuous distributions)
pub trait Distribution<T> {
    /// Sample a value from this distribution
    ///
    /// Mathematical correspondence: v ~ d
    fn sample(&self, rng: &mut dyn RngSource) -> T;

    /// Compute the log probability density/mass
    ///
    /// Mathematical correspondence: log d.density(v)
    ///
    /// We use log probability for numerical stability
    fn log_prob(&self, value: &T) -> f64;
}

/// A distribution that supports gradient computation
///
/// This extends Distribution with the ability to compute gradients,
/// which is necessary for continuous distributions used with
/// gradient-based inference.
pub trait DifferentiableDistribution<T>: Distribution<T> {
    /// Compute the gradient of log probability
    ///
    /// Mathematical correspondence: ∂log d.density(v) / ∂v
    ///
    /// For vector-valued T, this would return a gradient vector
    fn log_prob_grad(&self, value: &T) -> f64;
}

/// Random number generator abstraction
///
/// We abstract over the RNG source to enable:
/// 1. Deterministic testing with seeded RNGs
/// 2. Different RNG algorithms for different purposes
/// 3. Quasi-random sequences for some inference algorithms
pub trait RngSource {
    fn next_f64(&mut self) -> f64;  // Uniform [0, 1)
    fn next_u64(&mut self) -> u64;  // Uniform integer
}

/// The fundamental sample operation
///
/// Mathematical correspondence: Implements the semantic rules for sample(ℓ, d)
///
/// This function encapsulates the core logic of our probabilistic language:
/// 1. Check for interventions (I overrides R)
/// 2. Check for cached randomness (R persistence)
/// 3. Sample fresh if needed
///
/// The type parameter T allows this to work with any type, maintaining
/// the generality of our mathematical framework where V is arbitrary.
pub fn sample<T, D>(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    dist: D,
    rng: &mut dyn RngSource,
) -> T
where
    T: Clone + 'static,
    D: Distribution<T>,
{
    // Step 1: Check for intervention
    // Mathematical correspondence: ℓ ∈ dom(I) ⇒ return I(ℓ)
    if let Some(value) = ctx.interventions.get::<T>(&label) {
        // Interventions don't contribute to probability
        // This is why P doesn't increase here
        return value;
    }

    // Step 2: Check cached randomness
    // Mathematical correspondence: ℓ ∈ dom(R) ⇒ return R(ℓ)
    if let Some(value) = ctx.randomness.get::<T>(&label) {
        // We've already accounted for this probability when we
        // first sampled it, so we don't update P here
        return value;
    }

    // Step 3: Sample fresh value
    // Mathematical correspondence: v ~ d, R' = R[ℓ := v], P' = P × d.density(v)
    let value = dist.sample(rng);

    // Cache the sampled value for persistence
    ctx.randomness.set(label.clone(), value.clone());

    // Update probability
    let log_p = dist.log_prob(&value);
    *ctx.log_prob.borrow_mut() += log_p;

    // Record for gradient computation if applicable
    // This is where we connect to the gradient capability
    if let Some(gradients) = &ctx.gradients {
        // We only record gradients for continuous distributions
        // For discrete distributions, we might not have a gradient
        if let Some(dist_diff) = (&dist as &dyn Any).downcast_ref::<D>()
            where D: DifferentiableDistribution<T>
        {
            let log_p_grad = dist_diff.log_prob_grad(&value);
            gradients.borrow_mut().record_sample(
                label,
                // Here we'd need to convert value to f64 for continuous vars
                // This is a simplification - in practice we'd handle this better
                0.0, // placeholder
                log_p,
                log_p_grad,
            );
        }
    }

    value
}

/// The observe operation
///
/// Mathematical correspondence: Implements observe(e, d) which conditions
/// the execution on the observed value having come from distribution d.
///
/// This is how we incorporate evidence into our probabilistic programs.
pub fn observe<T, D>(
    ctx: &Context<impl GradientCapability>,
    value: T,
    dist: D,
) where
    T: Clone + 'static,
    D: Distribution<T>,
{
    // Compute the likelihood of observing this value
    // Mathematical correspondence: P' = P × d.density(value)
    let log_likelihood = dist.log_prob(&value);

    // Update the accumulated log probability
    *ctx.log_prob.borrow_mut() += log_likelihood;

    // Record for gradient computation
    if let Some(gradients) = &ctx.gradients {
        // For observations, we need to track how the observed value
        // depends on the random variables. This is more complex than
        // sampling and would require program transformation or
        // automatic differentiation in a full implementation.
        gradients.borrow_mut().record_observation(
            log_likelihood,
            vec![], // Would need actual gradient contributions here
        );
    }
}

/// The intervene operation
///
/// Mathematical correspondence: Implements intervene(ℓ, v) which sets
/// I(ℓ) = v, forcing the random variable at label ℓ to take value v.
///
/// This is Pearl's do-operator: do(X = x).
pub fn intervene<T>(
    ctx: &Context<impl GradientCapability>,
    label: Label,
    value: T,
) where
    T: 'static,
{
    // Simply update the intervention mapping
    // Mathematical correspondence: I' = I[ℓ := v]
    ctx.interventions.set(label, value);

    // Note: Interventions don't affect probability or gradients directly
    // Their effect comes through the sample operation checking I before R
}
```

### Counterfactual Queries

```rust
/// A counterfactual query specification
///
/// Mathematical correspondence: This represents the triple (obs, int, query)
/// from our counterfactual semantics CF(obs, int, query).
///
/// A counterfactual query asks: "Given that we observed obs, what would
/// query evaluate to if we performed interventions int?"
pub struct CounterfactualQuery<O, I, Q> {
    /// The observation program
    ///
    /// This conditions on evidence, constraining the randomness R
    pub observation: O,

    /// The intervention program
    ///
    /// This specifies what interventions to apply in the counterfactual world
    pub intervention: I,

    /// The query program
    ///
    /// This is what we want to evaluate in the counterfactual world
    pub query: Q,
}

/// A program that can be executed in a context
///
/// This trait allows us to treat Rust functions as probabilistic programs
pub trait Program<T> {
    /// Execute this program in the given context
    ///
    /// The program can call sample, observe, and intervene to interact
    /// with the probabilistic context.
    fn execute(&self, ctx: &Context<impl GradientCapability>, rng: &mut dyn RngSource) -> T;
}

// Blanket implementation for closures
impl<T, F> Program<T> for F
where
    F: Fn(&Context<impl GradientCapability>, &mut dyn RngSource) -> T,
{
    fn execute(&self, ctx: &Context<impl GradientCapability>, rng: &mut dyn RngSource) -> T {
        self(ctx, rng)
    }
}

impl<O, I, Q, T> CounterfactualQuery<O, I, Q>
where
    O: Program<()>,  // Observations return unit
    I: Program<()>,  // Interventions return unit
    Q: Program<T>,   // Query returns type T
{
    /// Execute the counterfactual query
    ///
    /// Mathematical correspondence: Implements the three-step process
    /// 1. Abduction: Execute observation to constrain R
    /// 2. Action: Apply interventions
    /// 3. Prediction: Evaluate query
    ///
    /// This is the formal semantics rule for counterfactual queries
    pub fn execute<G: GradientCapability>(
        &self,
        ctx: &Context<G>,
        rng: &mut dyn RngSource,
    ) -> T {
        // Step 1: Abduction
        // Execute observations in the current context to constrain R
        // Mathematical correspondence: ⟨obs, (R, ∅, 0, G)⟩ →* ⟨_, σ'⟩
        self.observation.execute(ctx, rng);

        // Step 2: Action
        // Create a counterfactual context with same R but fresh I
        // Mathematical correspondence: σ_cf = (σ'.R, ∅, 0, G)
        let cf_context = ctx.fork_counterfactual();

        // Apply interventions in the counterfactual context
        // Mathematical correspondence: ⟨int, σ_cf⟩ →* ⟨_, σ_cf'⟩
        self.intervention.execute(&cf_context, rng);

        // Step 3: Prediction
        // Evaluate the query in the counterfactual context
        // Mathematical correspondence: ⟨query, σ_cf'⟩ →* ⟨v, σ_final⟩
        self.query.execute(&cf_context, rng)
    }
}
```

### Example Distributions

```rust
/// Normal distribution
///
/// Mathematical correspondence: The Gaussian distribution with PDF:
/// f(x | μ, σ) = (1 / σ√(2π)) × exp(-(x - μ)² / 2σ²)
pub struct Normal {
    pub mean: f64,
    pub std: f64,
}

impl Distribution<f64> for Normal {
    fn sample(&self, rng: &mut dyn RngSource) -> f64 {
        // Box-Muller transform for sampling
        // This transforms uniform random variables to normal
        let u1 = rng.next_f64();
        let u2 = rng.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        self.mean + z * self.std
    }

    fn log_prob(&self, value: &f64) -> f64 {
        // log f(x | μ, σ) = -log(σ) - log(√(2π)) - (x - μ)² / 2σ²
        let diff = value - self.mean;
        let variance = self.std * self.std;

        -0.5 * (diff * diff) / variance
            - self.std.ln()
            - 0.5 * (2.0 * std::f64::consts::PI).ln()
    }
}

impl DifferentiableDistribution<f64> for Normal {
    fn log_prob_grad(&self, value: &f64) -> f64 {
        // ∂log f(x | μ, σ) / ∂x = -(x - μ) / σ²
        -(value - self.mean) / (self.std * self.std)
    }
}

/// Bernoulli distribution (coin flip)
///
/// Mathematical correspondence: P(X = true) = p, P(X = false) = 1 - p
pub struct Bernoulli {
    pub p: f64,  // Probability of true
}

impl Distribution<bool> for Bernoulli {
    fn sample(&self, rng: &mut dyn RngSource) -> bool {
        rng.next_f64() < self.p
    }

    fn log_prob(&self, value: &bool) -> f64 {
        if *value {
            self.p.ln()
        } else {
            (1.0 - self.p).ln()
        }
    }
}

// Note: Bernoulli is discrete, so we don't implement DifferentiableDistribution
```

## Part V: Putting It All Together

Let's see how our framework handles a complete example that exercises all the concepts we've developed.

```rust
/// Example: Medical diagnosis with counterfactual reasoning
///
/// We'll model:
/// - A patient has an underlying condition (hidden)
/// - The condition affects test results (observed)
/// - Treatment may or may not be given
/// - Recovery depends on condition and treatment
///
/// We want to answer: "Given that the patient recovered with treatment,
/// would they have recovered without treatment?"

fn medical_model<G: GradientCapability>(
    ctx: &Context<G>,
    rng: &mut dyn RngSource,
) -> (bool, bool, bool) {  // (condition, treatment, recovery)

    // Underlying condition (30% probability)
    let condition = sample(
        ctx,
        Label("condition"),
        Bernoulli { p: 0.3 },
        rng,
    );

    // Test result depends on condition
    // If condition is present, test is 90% likely to be positive
    // If condition is absent, test is 10% likely to be positive (false positive)
    let test_prob = if condition { 0.9 } else { 0.1 };
    let test_positive = sample(
        ctx,
        Label("test"),
        Bernoulli { p: test_prob },
        rng,
    );

    // Treatment decision based on test
    // For simplicity, treatment given if test is positive
    let treatment = test_positive;

    // Recovery probability depends on condition and treatment
    let recovery_prob = match (condition, treatment) {
        (false, false) => 0.9,  // No condition, no treatment: usually fine
        (false, true) => 0.85,  // No condition, treatment: slight harm
        (true, false) => 0.3,   // Condition, no treatment: poor outcome
        (true, true) => 0.8,    // Condition, treatment: good outcome
    };

    let recovery = sample(
        ctx,
        Label("recovery"),
        Bernoulli { p: recovery_prob },
        rng,
    );

    (condition, treatment, recovery)
}

/// Counterfactual query: Effect of treatment on the treated
fn treatment_effect_on_treated<G: GradientCapability>(
    rng: &mut dyn RngSource,
) -> f64 {
    // We want: E[recovery(treatment=true) - recovery(treatment=false) | treated & recovered]

    let mut effects = Vec::new();

    // Run multiple samples for Monte Carlo estimation
    for _ in 0..1000 {
        let ctx = Context::<G>::new();

        // Step 1: Run the factual world
        let (_, treatment, recovery) = medical_model(&ctx, rng);

        // We only care about cases where treatment was given and patient recovered
        if treatment && recovery {
            // Step 2: Counterfactual query - what if no treatment?
            let cf_query = CounterfactualQuery {
                // Observation: the factual execution we just did
                observation: |ctx: &Context<G>, rng: &mut dyn RngSource| {
                    let (_, _, recovery) = medical_model(ctx, rng);
                    observe(ctx, recovery, Bernoulli { p: 0.999 }); // Observed recovery
                },

                // Intervention: force no treatment
                intervention: |ctx: &Context<G>, _rng: &mut dyn RngSource| {
                    intervene(ctx, Label("test"), false); // This ensures no treatment
                },

                // Query: would they have recovered?
                query: |ctx: &Context<G>, rng: &mut dyn RngSource| {
                    let (_, _, recovery) = medical_model(ctx, rng);
                    recovery
                },
            };

            let cf_recovery = cf_query.execute(&ctx, rng);

            // Treatment effect: 1 if treatment was necessary, 0 if would recover anyway
            let effect = if cf_recovery { 0.0 } else { 1.0 };
            effects.push(effect);
        }
    }

    // Average treatment effect on the treated
    let sum: f64 = effects.iter().sum();
    sum / effects.len() as f64
}
```

## Part VI: Why This Is Minimal

Let's prove that our framework is truly minimal by showing that removing any component breaks essential functionality.

### Cannot Remove Labels

**Counterexample without labels**: Consider a program with stochastic control flow:

```rust
let x = sample(Normal(0, 1));
if x > 0 {
    let y = sample(Normal(1, 1));
} else {
    let z = sample(Normal(-1, 1));
}
```

Without labels, we can't distinguish between y and z across different executions. If we used positional indexing (first sample, second sample), the second sample would sometimes be y and sometimes be z, making it impossible to maintain consistent randomness for counterfactuals.

### Cannot Remove Separation of R and I

**Counterexample with merged R and I**: If we just modified R directly for interventions:

```rust
let x = sample("x", Normal(0, 1));  // Contributes log_prob
intervene("x", 5.0);  // Modifies R["x"] to 5.0
let y = sample("x", Normal(0, 1));  // Would return 5.0
```

Now we can't distinguish whether x=5 occurred naturally (contributing to probability) or was forced (not contributing). This distinction is crucial for correct probability calculations.

### Cannot Remove Probability Accumulation

**Counterexample without probability tracking**: Consider importance sampling, where we need to weight samples by their probability:

```rust
for _ in 0..1000 {
    let x = sample("x", Normal(0, 1));
    observe(x > 2.0);  // Rare event
    // Need P(x > 2.0) to weight this sample correctly
}
```

Without tracking probability during execution, we'd need to replay the entire program to compute weights, which is inefficient and complicates the semantics.

### Cannot Remove Gradient Capability

**Counterexample without gradients**: Modern inference algorithms require gradients:

- HMC needs ∇log P to simulate Hamiltonian dynamics
- Variational inference needs gradients to optimize the approximation
- Maximum likelihood needs gradients for optimization

Without gradient support in the framework, we'd need to bolt it on later, likely requiring a complete redesign of the semantics.

## Conclusion

We've developed a minimal yet complete mathematical foundation for probabilistic programming with counterfactual inference. Our framework consists of:

1. **Four fundamental mappings** (R, I, P, G) that capture the essential state
2. **Five required properties** that ensure correct probabilistic and counterfactual reasoning
3. **Operational semantics** that precisely specify program execution
4. **A Rust implementation** that maintains mathematical rigor while being practical

The key insights are:

- **Persistent randomness (R)** enables counterfactual consistency
- **Separate interventions (I)** distinguish forced from natural values
- **Probability accumulation (P)** enables efficient inference
- **Gradient capability (G)** supports modern inference algorithms

This framework is minimal in that removing any component breaks essential functionality, yet complete enough to support sophisticated probabilistic and causal reasoning. The implementation in Rust shows that these mathematical concepts can be realized efficiently in a systems programming language while maintaining the rigor necessary for correct inference.

The beauty of this approach is that it cleanly separates concerns:

- The mathematical framework specifies what must be computed
- The implementation strategy determines how to compute it efficiently
- The user interface can hide complexity while preserving correctness

This separation allows us to build probabilistic programming systems that are simultaneously mathematically rigorous, computationally efficient, and ergonomic for users—achieving all three without compromise.
