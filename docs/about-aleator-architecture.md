# About the Aleator Architecture

## The Mathematical Foundation of Design

Aleator's architecture embodies a profound understanding of the mathematical structures underlying probabilistic programming. Every design decision reflects careful consideration of how abstract mathematical concepts—probability distributions, stochastic processes, Bayesian inference—can be realized in computational form while preserving mathematical rigor and enabling efficient computation.

The architecture rests on several key mathematical insights:

**Programs as Probability Distributions**: A probabilistic program defines a joint probability distribution over all random variables it contains. This mathematical fact drives the design of the `Program` trait and the execution model.

**Traces as Samples**: Each execution of a probabilistic program corresponds to a sample from the joint distribution. This insight motivates the central role of the `Trace` data structure in Aleator's architecture.

**Inference as Trace Manipulation**: Sophisticated inference algorithms can be understood as methods for generating traces that respect conditioning constraints. This perspective informs the design of the `TraceReplay` system and the `Inference` trait.

**Compositionality**: Complex probabilistic models can be built by composing simpler components. This mathematical principle is reflected in the hierarchical `Address` system and the composable nature of `Distribution` implementations.

## Core Abstractions and Their Mathematical Significance

### The Distribution Trait: Mathematical Probability Made Computational

The `Distribution` trait serves as the fundamental bridge between mathematical probability theory and computational implementation:

```rust
pub trait Distribution: Send + Sync {
    type Value: Clone + Send + Sync;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value;
    fn log_prob(&self, value: &Self::Value) -> f64;
    fn dist_type(&self) -> &'static str;
    fn params(&self) -> Vec<f64>;
}
```

This deceptively simple interface encapsulates profound mathematical concepts:

**The `sample` method** realizes the mathematical notion of drawing from a probability distribution. It transforms uniform random bits (from the `Rng`) into values distributed according to the specific probability measure defined by the distribution.

**The `log_prob` method** computes the logarithm of the probability density function—a crucial operation for Bayesian inference. Working in log-space addresses the numerical challenges that arise when dealing with products of many small probabilities.

**The associated `Value` type** enables distributions to produce values of different types while maintaining type safety. This design choice reflects the mathematical reality that different probability distributions naturally produce different types of values (continuous vs. discrete, scalars vs. vectors).

**Thread safety constraints** (`Send + Sync`) anticipate parallel inference algorithms that must safely share distribution objects across threads.

### The Address System: Hierarchical Structure for Complex Models

Aleator's `Address` system provides a computational realization of the mathematical concept of hierarchical probabilistic models:

```rust
pub struct Address {
    components: Vec<String>,
}

impl Address {
    pub fn extend(&self, component: &str) -> Self {
        let mut components = self.components.clone();
        components.push(component.to_string());
        Self { components }
    }

    pub fn extend_index(&self, index: usize) -> Self {
        self.extend(&index.to_string())
    }
}
```

This design enables the natural expression of hierarchical dependencies that are common in probabilistic modeling:

```rust
// Model with hierarchical structure
let global_addr = Address::new("global");
let group_addr = global_addr.extend("group").extend_index(i);
let obs_addr = group_addr.extend("observation").extend_index(j);
```

The mathematical significance is profound: hierarchical addressing enables the expression of complex conditional independence structures that would be cumbersome to represent in flat address spaces.

### The Executor: Managing Probabilistic Computation

The `Executor` serves as the computational engine that brings probabilistic programs to life:

```rust
pub struct Executor<R: Rng> {
    trace: Rc<RefCell<Trace>>,
    rng: Rc<RefCell<R>>,
    replay_trace: Option<Rc<RefCell<TraceReplay>>>,
}

impl<R: Rng> Executor<R> {
    pub fn sample<T>(&mut self, address: &str, distribution: &dyn Distribution<Value = T>)
        -> Result<T, ProgramError> {
        // Implementation handles both forward sampling and trace replay
    }

    pub fn observe<T>(&mut self, address: &str, distribution: &dyn Distribution<Value = T>,
                      value: T) -> Result<(), ProgramError> {
        // Implementation records observation and updates trace probability
    }
}
```

The executor's design reflects several key architectural decisions:

**Interior Mutability**: The use of `Rc<RefCell<_>>` enables shared mutable state while maintaining Rust's safety guarantees. This design choice is necessary because probabilistic programs inherently involve stateful computation (building up the execution trace).

**Dual-Mode Operation**: The same executor can operate in forward sampling mode (generating new samples) or replay mode (replaying existing traces with modifications). This design enables the implementation of sophisticated inference algorithms using the same program execution engine.

**Automatic Trace Management**: The executor automatically manages the execution trace, recording sample sites and maintaining the joint log-probability. This design choice hides the complexity of trace management from users while ensuring mathematical correctness.

## Trace Architecture: The Heart of Probabilistic Computation

The trace system represents one of Aleator's most sophisticated architectural achievements, providing a computational realization of the mathematical concept of a sample from a joint probability distribution.

### Trace Structure and Mathematical Interpretation

```rust
pub struct Trace {
    sites: HashMap<String, SampleSite>,
    log_prob: f64,
    observations: HashMap<String, f64>,
}

pub struct SampleSite {
    address: Address,
    value: f64,
    log_prob: f64,
    distribution: Box<dyn Distribution<Value = f64>>,
}
```

Each `SampleSite` represents a random variable in the joint distribution, with its address providing the hierarchical location, its value representing the current sample, and its log-probability contributing to the overall joint probability.

The mathematical interpretation is crucial: a complete trace represents a specific realization of all random variables in the model, with the total log-probability corresponding to the log-density of the joint distribution at that point.

### TraceReplay: Enabling Sophisticated Inference

The `TraceReplay` system enables the implementation of advanced inference algorithms by allowing controlled modification of existing traces:

```rust
pub struct TraceReplay {
    trace: Trace,
    current_site: usize,
}

impl TraceReplay {
    pub fn replay_with_modifications(&mut self, modifications: &HashMap<String, f64>)
        -> Result<Trace, TraceError> {
        // Replay the trace with specified modifications
        // Recompute log-probabilities for affected sites
    }
}
```

This design enables the implementation of algorithms like Metropolis-Hastings MCMC, where we:

1. Propose modifications to the current trace
2. Replay the program with these modifications
3. Compute the acceptance probability based on the change in log-probability
4. Accept or reject the proposal accordingly

The mathematical elegance of this approach lies in its generality: the same trace replay mechanism can support a wide variety of inference algorithms, from simple Gibbs sampling to sophisticated gradient-based methods.

## Type System Integration: Mathematical Correctness Through Static Analysis

Aleator's architecture leverages Rust's type system to enforce mathematical correctness at compile time, preventing entire classes of errors that would otherwise manifest at runtime.

### Distribution Type Safety

The `Distribution` trait's associated type system ensures that only valid values can be sampled from or evaluated under a distribution:

```rust
impl Distribution for Normal {
    type Value = f64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        // Implementation guaranteed to return f64
    }

    fn log_prob(&self, value: &f64) -> f64 {
        // Implementation can assume value is f64
    }
}
```

This design prevents runtime type errors that could occur if, for example, a discrete value were passed to a continuous distribution's `log_prob` method.

### Address Type Safety

The `Address` system provides compile-time guarantees about the structure of hierarchical addresses:

```rust
impl Address {
    pub fn extend(&self, component: &str) -> Self {
        // Creates a new address with additional component
        // Compile-time guarantee that result is well-formed
    }
}
```

This design ensures that all addresses are well-formed and that hierarchical structure is preserved throughout program execution.

### Error Handling and Mathematical Validity

Aleator's error handling system reflects deep consideration of the mathematical constraints inherent in probabilistic programming:

```rust
#[derive(Debug, thiserror::Error)]
pub enum ProgramError {
    #[error("Distribution error: {0}")]
    Distribution(#[from] DistributionError),

    #[error("Trace error: {0}")]
    Trace(#[from] TraceError),

    #[error("Address collision: {address}")]
    AddressCollision { address: String },

    #[error("Type mismatch: expected {expected}, got {actual}")]
    TypeMismatch { expected: String, actual: String },
}
```

Each error type corresponds to a specific mathematical constraint:

- `DistributionError`: Violations of probability distribution constraints (e.g., negative variance)
- `TraceError`: Inconsistencies in trace structure
- `AddressCollision`: Violations of the requirement that each random variable have a unique address
- `TypeMismatch`: Violations of type consistency requirements

## Performance Architecture: Balancing Generality and Efficiency

Aleator's architecture carefully balances the competing demands of generality, correctness, and performance. Several design decisions reflect this balance:

### Memory Management Strategy

The use of `Rc<RefCell<_>>` for shared mutable state provides a middle ground between the performance of raw pointers and the safety of exclusive borrowing:

```rust
pub struct Executor<R: Rng> {
    trace: Rc<RefCell<Trace>>,
    rng: Rc<RefCell<R>>,
    // Other fields...
}
```

This design enables:

- **Shared ownership**: Multiple components can hold references to the same trace
- **Interior mutability**: The trace can be modified even when shared
- **Runtime borrow checking**: Prevents data races and maintains memory safety
- **Reasonable performance**: Minimal overhead compared to raw pointers

### Efficient Trace Operations

The trace system uses `HashMap` for O(1) address lookup while maintaining insertion order through careful key management:

```rust
pub struct Trace {
    sites: HashMap<String, SampleSite>,
    log_prob: f64,
    observations: HashMap<String, f64>,
}
```

This design provides:

- **Fast lookup**: O(1) access to any sample site by address
- **Efficient iteration**: Iteration over all sites without additional overhead
- **Memory efficiency**: Minimal storage overhead per sample site

### Lazy Evaluation and Caching

The architecture supports lazy evaluation of expensive computations, particularly in the context of trace replay:

```rust
impl TraceReplay {
    fn recompute_log_prob(&mut self, address: &str) -> Result<(), TraceError> {
        // Only recompute log-probabilities for sites that have changed
        // Cache results to avoid redundant computation
    }
}
```

This design enables efficient implementation of inference algorithms that make many small changes to traces.

## Alternative Architectural Approaches

Understanding Aleator's architecture requires considering the alternatives and the trade-offs they represent:

### Graph-Based vs. Trace-Based Execution

Many probabilistic programming systems use graph-based representations where the program is compiled into a static computational graph before execution. Aleator's trace-based approach offers several advantages:

**Dynamic Structure**: Traces can represent programs with dynamic control flow, where the structure depends on the values of random variables.

**Debugging and Introspection**: Traces provide a complete record of program execution, making debugging and analysis easier.

**Flexible Inference**: The same trace can be used with different inference algorithms without recompilation.

However, graph-based approaches can offer better performance through static optimization and compilation.

### Embedded DSL vs. Standalone Language

Aleator implements probabilistic programming as an embedded DSL within Rust, rather than as a standalone language with its own compiler. This choice offers:

**Ecosystem Integration**: Full access to Rust's ecosystem, including numerical libraries, parallel computing, and systems programming tools.

**Familiar Syntax**: Rust programmers can use probabilistic programming without learning a new language.

**Incremental Adoption**: Existing Rust programs can gradually incorporate probabilistic components.

The trade-off is that some optimizations available to standalone compilers (such as whole-program analysis) are not available to embedded DSLs.

### Automatic vs. Manual Differentiation

Aleator's current architecture anticipates but doesn't yet implement automatic differentiation. This design choice reflects several considerations:

**Complexity**: Automatic differentiation significantly increases implementation complexity.

**Performance**: Manual differentiation can be more efficient for specific cases.

**Generality**: Not all inference algorithms require gradients.

Future versions may incorporate automatic differentiation as the ecosystem matures.

## Extensibility and Future Evolution

Aleator's architecture is designed for extensibility, anticipating future developments in probabilistic programming:

### New Distribution Types

The `Distribution` trait makes it easy to add new probability distributions:

```rust
pub struct Beta {
    alpha: f64,
    beta: f64,
}

impl Distribution for Beta {
    type Value = f64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        // Implementation using gamma distributions
    }

    fn log_prob(&self, value: &f64) -> f64 {
        // Beta distribution log-probability
    }
}
```

This design enables the community to contribute new distributions while maintaining compatibility with existing inference algorithms.

### New Inference Algorithms

The `Inference` trait provides a clean interface for implementing new inference algorithms:

```rust
pub trait Inference<R: Rng> {
    fn infer<P: Program<R>>(&mut self, program: &P, num_samples: usize)
        -> Result<Vec<Trace>, InferenceError>;
}
```

This design enables:

- **Algorithm research**: Easy experimentation with new inference methods
- **Performance optimization**: Specialized algorithms for specific model types
- **Hybrid approaches**: Combining multiple inference techniques

### Advanced Model Types

The hierarchical address system and flexible trace structure support advanced model types:

**Neural probabilistic models**: Combining neural networks with probabilistic programming

**Streaming models**: Models that process data incrementally

**Hierarchical models**: Complex nested structures with multiple levels of hierarchy

## Philosophical Implications of the Architecture

Aleator's architecture embodies several important philosophical principles:

### Mathematical Rigor

Every component of the architecture has a clear mathematical interpretation. This design principle ensures that the computational implementation faithfully represents the underlying mathematical concepts.

### Correctness by Construction

The type system and error handling are designed to prevent incorrect programs from compiling or running. This approach reflects the philosophy that catching errors early is better than handling them at runtime.

### Compositionality

The architecture supports building complex models from simpler components. This compositionality reflects the mathematical principle that complex probability distributions can be constructed from simpler ones.

### Transparency

The trace system provides complete visibility into program execution. This transparency enables debugging, analysis, and understanding of model behavior.

## Integration with the Rust Ecosystem

Aleator's architecture is designed to integrate seamlessly with the broader Rust ecosystem:

### Numerical Computing

The `Distribution` trait is designed to work with numerical computing libraries:

```rust
use ndarray::Array1;

impl Distribution for MultivariateNormal {
    type Value = Array1<f64>;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Array1<f64> {
        // Implementation using ndarray
    }
}
```

### Parallel Computing

The architecture supports parallel inference through thread-safe design:

```rust
use rayon::prelude::*;

let samples: Vec<Trace> = (0..num_samples)
    .into_par_iter()
    .map(|_| program.run())
    .collect();
```

### Serialization and Persistence

All core types implement `serde` traits for serialization:

```rust
#[derive(Serialize, Deserialize)]
pub struct Trace {
    // Fields automatically serializable
}
```

This enables:

- **Model persistence**: Saving and loading trained models
- **Distributed computing**: Sending traces across network boundaries
- **Debugging**: Exporting traces for analysis in other tools

## Conclusion: Architecture as Mathematical Expression

Aleator's architecture represents more than just a collection of engineering decisions—it embodies a deep understanding of the mathematical structures underlying probabilistic programming. Every design choice, from the `Distribution` trait to the trace replay system, reflects careful consideration of how abstract mathematical concepts can be realized in computational form.

The architecture's strengths—type safety, mathematical rigor, extensibility, and performance—position it well for the future evolution of probabilistic programming. As the field continues to advance, Aleator's architectural foundations will enable researchers and practitioners to explore new frontiers in uncertainty quantification, Bayesian inference, and statistical modeling.

The ultimate test of any architecture is not just whether it works, but whether it enables users to think clearly about the problems they're trying to solve. Aleator's architecture succeeds in this regard by providing abstractions that align closely with the mathematical concepts they represent, making probabilistic programming both more accessible and more powerful.

## Further Reading

### Software Architecture

- Martin, R. C. (2017). _Clean Architecture: A Craftsman's Guide to Software Structure and Design_
- Evans, E. (2003). _Domain-Driven Design: Tackling Complexity in the Heart of Software_

### Programming Language Design

- Pierce, B. C. (2002). _Types and Programming Languages_
- Harper, R. (2016). _Practical Foundations for Programming Languages_

### Probabilistic Programming Systems

- Carpenter, B., et al. (2017). "Stan: A probabilistic programming language." _Journal of Statistical Software_
- Bingham, E., et al. (2019). "Pyro: Deep universal probabilistic programming." _Journal of Machine Learning Research_
- Ge, H., et al. (2018). "Turing: A language for flexible probabilistic inference." _International Conference on Artificial Intelligence and Statistics_

### Rust-Specific Resources

- Klabnik, S., & Nichols, C. (2018). _The Rust Programming Language_
- McNamara, J. (2021). _Rust in Action_
- Blandy, J., et al. (2021). _Programming Rust: Fast, Safe Systems Development_
