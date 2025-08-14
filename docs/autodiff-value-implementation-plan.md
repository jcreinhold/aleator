# Value Wrapper Implementation Plan

## Executive Summary

This document outlines the implementation of a `Value` wrapper type to complete the original autodiff architecture vision. The `Value` type enables natural Rust expressions (including clippy-optimized operations like `mul_add`) to automatically build computation graphs during recording mode while maintaining zero overhead in execution mode.

## Background & Motivation

### Original Architecture Vision

From `docs/autodiff-computation-graph.md`, the system was designed for expression-level tracing:

```python
tau = ctx.sample("tau", gamma(2, 2))  # Returns Value
sigma = 1 / tau.sqrt()                # Builds graph nodes
```

### Current Gap

The autodiff system has working graph compilation but lacks the `Value` wrapper type that enables natural expression recording. This means operations like `x.mul_add(a, b)` don't work with autodiff.

### Design Principles Alignment

- **Simple Made Easy**: `Value` has one concern - building graphs during recording
- **Performance by Default**: Zero overhead in execution mode, native code generation
- **Ergonomic API**: Code looks like the math you're thinking

## Module Architecture

### Directory Structure

```
aleator/src/autodiff/value/
├── mod.rs                    # Value type + core infrastructure  
├── arithmetic.rs             # +, -, *, /, %, mul_add
├── elementary.rs             # exp, log, sqrt, pow, abs
├── trigonometric.rs          # sin, cos, tan + inverses
├── hyperbolic.rs            # sinh, cosh, tanh + inverses  
├── selection.rs             # min, max, clamp
├── rounding.rs              # floor, ceil, round, trunc
├── special_functions.rs     # gamma, erf, statistical functions
└── conversion.rs            # radians/degrees, type conversions
```

### File Size Guidelines

- Each module: 50-150 lines (maintainable, focused)
- Single mathematical domain per module
- Clear separation of Value methods and gradient implementations

## Comprehensive Operations Catalog

### Tier 1: Essential Operations (80% of use cases)

**Arithmetic Operations** (`arithmetic.rs`):
- Basic: `+, -, *, /, %` (most already implemented)
- Fused: `mul_add(a, b)` → `self * a + b`
- Compound assignment: `+=, -=, *=, /=, %=`

**Elementary Functions** (`elementary.rs`):
- Exponential: `exp, exp2, exp_m1`
- Logarithmic: `ln, log2, log10, ln_1p`
- Power/Root: `pow, sqrt, cbrt`
- Sign/Absolute: `abs, signum`

### Tier 2: Common Operations (Robust Modeling)

**Selection Operations** (`selection.rs`):
- Comparison: `min, max`
- Clamping: `clamp(min, max)`
- Conditional: `select(condition, true_val, false_val)`

**Trigonometric Functions** (`trigonometric.rs`):
- Forward: `sin, cos, tan`
- Inverse: `asin, acos, atan, atan2`
- Special cases: `sin_cos` (returns both simultaneously)

### Tier 3: Statistical Functions (Distribution Support)

**Special Mathematical Functions** (`special_functions.rs`):
- Gamma functions: `gamma, lgamma`
- Error functions: `erf, erfc`
- Beta functions: `beta, lbeta`
- Digamma: `digamma` (gamma derivative)

### Tier 4: Completeness Functions

**Hyperbolic Functions** (`hyperbolic.rs`):
- Forward: `sinh, cosh, tanh`
- Inverse: `asinh, acosh, atanh`

**Rounding Operations** (`rounding.rs`):
- Basic: `floor, ceil, round, trunc`
- Fractional: `fract` (fractional part)
- Modular: `div_euclid, rem_euclid`

**Conversion Operations** (`conversion.rs`):
- Angle: `to_radians, to_degrees`
- Sign: `copysign`

## Value Type Design

### Core Value Enum

```rust
#[derive(Debug, Clone)]
pub enum Value {
    /// Execution mode: direct f64 value
    Immediate(f64),
    /// Recording mode: reference to graph node
    Node(NodeId),
}
```

### Key Design Decisions

1. **Mode Detection**: Value knows whether it's in execution or recording mode
2. **Mixed Operations**: Handle `Value + f64`, `f64 + Value` seamlessly
3. **Zero Overhead**: `Value::Immediate(x)` compiles to raw `f64` operations
4. **Error Propagation**: Mathematical errors (NaN, infinity) handled consistently

### Implementation Pattern

Each module follows consistent pattern:

```rust
// Value methods
impl Value {
    pub fn exp(self) -> Value {
        self.unary_op(OpType::Exp)
    }
    
    pub fn mul_add(self, a: Value, b: Value) -> Value {
        self.ternary_op(OpType::MulAdd, a, b)
    }
}

// Gradient implementations  
impl OpType {
    pub(crate) fn elementary_gradients(&self, output_grad: f64, inputs: &[f64]) -> Vec<f64> {
        match self {
            OpType::Exp => vec![output_grad * inputs[0].exp()],
            OpType::MulAdd => vec![
                output_grad * inputs[1],  // ∂/∂self
                output_grad * inputs[0],  // ∂/∂a  
                output_grad,              // ∂/∂b
            ],
        }
    }
}
```

## Gradient Implementation Strategy

### Straightforward Cases

Most operations have well-defined mathematical gradients:

- `exp(x)`: `∂/∂x = exp(x)`
- `mul_add(x, a, b)`: `∂/∂x = a, ∂/∂a = x, ∂/∂b = 1`
- `sin(x)`: `∂/∂x = cos(x)`

### Branch Operations (Min/Max)

Special handling for non-differentiable points:

```rust
OpType::Max => {
    // Use subgradient: gradient flows to the larger input
    if inputs[0] > inputs[1] {
        vec![output_grad, 0.0]
    } else {
        vec![0.0, output_grad]  
    }
}
```

### Undefined Gradients

Some operations have undefined gradients but are still useful:

- Rounding operations (`floor, ceil`): Zero gradient (constant locally)
- Conditionals: Handle via straight-through estimator

### Numerical Stability

Critical for statistical functions:

- Use `ln_1p` instead of `ln(1 + x)` for small `x`
- Use `exp_m1` instead of `exp(x) - 1` for small `x`
- Implement numerically stable gamma function approximations

## OpType Organization

```rust
pub enum OpType {
    // Arithmetic operations (arithmetic.rs)
    Add, Sub, Mul, Div, Rem,
    MulAdd,                    // x * a + b
    
    // Elementary functions (elementary.rs)
    Exp, Exp2, ExpM1,         // Exponentials
    Log, Log2, Log10, Ln1p,   // Logarithms
    Sqrt, Cbrt, Pow,          // Powers/roots
    Abs, Signum,              // Sign operations
    
    // Trigonometric (trigonometric.rs)
    Sin, Cos, Tan,
    Asin, Acos, Atan, Atan2,
    
    // Hyperbolic (hyperbolic.rs)
    Sinh, Cosh, Tanh,
    Asinh, Acosh, Atanh,
    
    // Selection operations (selection.rs)
    Min, Max, Clamp,
    
    // Rounding (rounding.rs)
    Floor, Ceil, Round, Trunc, Fract,
    
    // Special functions (special_functions.rs)
    Gamma, Lgamma, Erf, Erfc,
    
    // Distribution operations (unchanged)
    NormalLogPdf { observed: f64 },
    GammaPriorLogPdf,
    // ...
}
```

## Implementation Phases

### Phase 1: Core Infrastructure

**Files**: `mod.rs`, updates to `node.rs` and `context.rs`

1. Implement `Value` enum with basic infrastructure
2. Add `unary_op()`, `binary_op()`, `ternary_op()` helper methods
3. Update `GradientContext::sample()` to return `Value` in recording mode
4. Create base gradient dispatch system

**Success Criteria**:
- `Value::Immediate(3.14)` compiles to raw f64 operations
- Basic arithmetic operations work in both modes
- Graph building verified for simple expressions

### Phase 2: Tier 1 Operations

**Files**: `arithmetic.rs`, `elementary.rs`

1. Implement all arithmetic operations including `mul_add`
2. Implement elementary mathematical functions
3. Add corresponding OpType variants
4. Implement gradient computation for all operations

**Success Criteria**:
- Clippy-optimized expressions work: `x.mul_add(a, b)`
- Mathematical functions: `x.exp().ln()` round-trips correctly
- Gradient validation via finite differences for all operations

### Phase 3: Tier 2 Operations  

**Files**: `selection.rs`, `trigonometric.rs`

1. Implement min/max with subgradient handling
2. Implement trigonometric functions with stable gradients
3. Add branch operation handling to compiler
4. Comprehensive testing of edge cases

**Success Criteria**:
- `x.max(y)` works correctly in both forward and backward pass
- Trigonometric identities validated: `x.sin().powi(2) + x.cos().powi(2) ≈ 1`
- Numerical stability for extreme inputs

### Phase 4: Statistical Functions

**Files**: `special_functions.rs`

1. Implement gamma, beta, error functions
2. Focus on numerical stability and accuracy
3. Extensive testing against reference implementations
4. Integration with distribution implementations

**Success Criteria**:
- Statistical functions accurate to 1e-12 
- Integration with existing distribution code
- Performance comparable to specialized libraries

### Phase 5: Completeness & Optimization

**Files**: `hyperbolic.rs`, `rounding.rs`, `conversion.rs`

1. Implement remaining function categories
2. Performance optimization and profiling
3. Comprehensive test suite
4. Documentation and examples

**Success Criteria**:
- All common mathematical operations supported
- Performance meets targets (<100ns for typical expressions)
- Zero regressions in existing functionality

## Testing Strategy

### Unit Tests (Per Module)

Each module includes:
- Function correctness tests
- Gradient validation via finite differences
- Edge case handling (NaN, infinity, extreme values)
- Performance regression tests

### Integration Tests

- End-to-end expression evaluation
- Complex probabilistic models
- Performance benchmarks
- NUTS integration validation

### Gradient Validation

All gradients validated against finite differences:
```rust
fn validate_gradient(f: impl Fn(f64) -> f64, df: impl Fn(f64) -> f64, x: f64) {
    let epsilon = 1e-6;
    let numeric = (f(x + epsilon) - f(x - epsilon)) / (2.0 * epsilon);
    let analytic = df(x);
    assert!((numeric - analytic).abs() < 1e-9);
}
```

## Performance Considerations

### Zero Overhead Execution

In execution mode, `Value::Immediate(x)` operations should compile to identical assembly as raw `f64` operations.

### Recording Mode Cost

Recording mode pays one-time cost to build graph:
- Node creation: ~10ns per operation
- Memory allocation: amortized via arena allocation
- Graph traversal: one-time cost, not per-evaluation

### Compilation Optimizations

- Common subexpression elimination for repeated expressions
- Constant folding for operations on constants
- Dead code elimination for unused intermediate values

## Risk Mitigation

### Early Bailout Criteria

Stop implementation if:
- Phase 1: Value wrapper adds >5% overhead in execution mode
- Phase 2: Gradient validation fails for >1% of test cases
- Phase 3: Performance regression >10% on existing benchmarks
- Phase 4: Implementation complexity exceeds 2000 lines total

### Fallback Strategies

1. **Minimal Implementation**: Support only essential operations (Tier 1)
2. **Hybrid Approach**: Manual graph construction for complex expressions
3. **External Library**: Integrate existing autodiff library if needed

## Success Metrics

1. **Correctness**: All gradients within 1e-9 of finite differences
2. **Performance**: Zero overhead in execution mode, <100ns expression compilation
3. **Usability**: Natural Rust expressions work without DSL
4. **Completeness**: Support for 95% of common mathematical operations
5. **Maintainability**: Each module <150 lines, clear separation of concerns

## Integration Points

### Existing Codebase

- `GradientContext`: Modified to return `Value` in recording mode
- `ComputationGraph`: Extended with new operation types
- `CraneliftGraphCompiler`: Updated to handle new operations
- `OpType`: Organized by mathematical domain

### Python Bindings

Value wrapper is internal to Rust implementation - Python interface remains unchanged. Users write normal Python math expressions that get traced through the Value system.

### NUTS Integration

No changes needed - NUTS works with compiled gradient functions regardless of how they were generated.

## Conclusion

This implementation completes the original autodiff architecture vision while maintaining the project's core principles. The modular organization ensures maintainability, the comprehensive operation support enables natural mathematical expressions, and the careful performance considerations maintain the zero-overhead execution philosophy.

The key insight: **We're not adding complexity, we're completing the intended design** - making expressions like `x.mul_add(a, b)` work naturally with autodiff as originally envisioned.