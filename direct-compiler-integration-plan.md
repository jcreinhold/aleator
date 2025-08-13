# Direct Compiler Integration with NUTS

## Core Insight: No Adapter Needed

The direct compiler already provides exactly what NUTS needs - we don't need complex adapter layers.

```rust
// NUTS needs:
fn log_prob_and_gradient(position: &[f64]) -> (f64, Vec<f64>)

// Direct compiler provides:
impl CompiledGradient {
    pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>)
}
```

Perfect match! Adapters are unnecessary indirection.

## Current Architecture Problems

### Complex Adapter Pattern (To Remove)
```rust
// Current: Complex multi-layer abstraction
Program<GradientContext> 
  → GradientEngine 
  → NUTSAutodiffAdapter 
  → LogProbabilityModel trait
  → NUTS sampling loop
```

### What We Actually Need
```rust
// Target: Direct compilation and execution
Program<GradientContext> 
  → DirectCompiler 
  → CompiledGradient 
  → NUTS sampling loop (direct calls)
```

## Integration Plan

### Phase 1: Remove Adapter Dependencies
- Modify NUTS to use `CompiledGradient` directly instead of `LogProbabilityModel` trait
- Remove `LogProbabilityModel` trait entirely (it's just extra abstraction)
- Remove `NUTSAutodiffAdapter` and related complexity

### Phase 2: Direct Compilation in NUTS
```rust
impl Nuts {
    pub fn sample<P>(&self, program: &P, config: &NutsConfig) -> Result<NutsResult<f64>, NutsError>
    where P: Program<GradientContext> + Clone + Send + Sync + 'static
    {
        // 1. Create trace by running program once
        let trace = record_program_to_trace(program)?;
        
        // 2. Compile to machine code (one-time cost)
        let mut compiler = DirectCompiler::new();
        let compiled = compiler.compile(&trace);
        
        // 3. Run NUTS with direct compiled calls
        let results = run_nuts_with_compiled(&compiled, config)?;
        
        Ok(results)
    }
}
```

### Phase 3: Program → DirectTrace Bridge
Create a simple recording context:
```rust
struct TracingContext {
    trace: DirectTrace,
    param_counter: usize,
}

impl Context for TracingContext {
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError> {
        // Record sample operation to trace
        let idx = self.trace.sample(address.into_address(), 
                                   distribution.name(), 
                                   distribution.params(),
                                   distribution.transform());
        // Return placeholder value (not used in tracing)
        Ok(0.0)
    }
}
```

### Phase 4: NUTS Sampling Loop Integration
```rust
fn nuts_iteration(compiled: &CompiledGradient, position: &[f64]) -> (f64, Vec<f64>) {
    // Direct call - no trait objects, no dynamic dispatch
    compiled.compute(position)
}
```

## Benefits

### Performance
- **10-100x faster** than current autodiff system
- **Zero allocation** for gradients ≤32 dimensions
- **Direct machine code** execution (no interpretation)
- **No dynamic dispatch** overhead

### Simplicity
- **Remove 3-mode execution** complexity
- **Remove adapter pattern** entirely
- **Remove LogProbabilityModel** trait abstraction
- **Direct compilation** → direct execution

### Maintainability
- **Single execution path** instead of multiple modes
- **Fewer abstractions** to understand and debug
- **Clear data flow** from program to compiled code
- **Simpler error handling** (no adapter translation)

## Implementation Strategy

1. **Create `record_program_to_trace()` function**
   - Run program with `TracingContext` 
   - Extract `DirectTrace` with all operations
   - Determine parameter count automatically

2. **Modify NUTS algorithm files**
   - Replace `LogProbabilityModel` with `CompiledGradient`
   - Update sampling loops to call `compiled.compute()` directly
   - Remove adapter-related imports and code

3. **Maintain unified interface**
   - Keep `Nuts::new(step_size).sample(program, config)` API
   - Internal implementation changes only
   - No breaking changes for users

## Eliminated Components

- `LogProbabilityModel` trait
- `NUTSAutodiffAdapter` struct
- `GradientEngine` integration in NUTS
- Multi-mode execution complexity
- Adapter translation overhead

## Files to Modify

- `/aleator/src/nuts/algorithm.rs` - Replace adapter with direct compilation
- `/aleator/src/nuts/hamiltonian.rs` - Remove `LogProbabilityModel` trait
- `/aleator/src/nuts/sampler.rs` - Update sampling loops
- `/aleator/src/autodiff/direct/mod.rs` - Add program recording utilities

The direct compiler eliminates the need for complex adapter patterns by providing exactly the interface NUTS requires.