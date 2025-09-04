# Multi-Float Program Pattern

## The Problem

In Rust, we'd ideally want to write a single `Program` implementation that works with any float type:

```rust
// This doesn't work in Rust!
impl Program for MyModel {
    fn run<F: Float, C: Context<Float = F>>(&self, ctx: &mut C) -> Result<F, ContextError> {
        // ...
    }
}
```

The issue is that Rust doesn't support Higher-Ranked Trait Bounds (HRTBs) for type parameters - only for lifetimes. We can write `for<'a>` but not `for<F: Float>`.

## The Solution: Delegation Pattern

The idiomatic Rust solution is to use the delegation pattern, which separates generic logic from trait implementations. This is the same pattern used throughout Rust's standard library for numeric traits.

### Step 1: Write Generic Logic Once

```rust
impl MyModel {
    fn run_generic<F, C>(&self, ctx: &mut C) -> Result<F, ContextError>
    where
        F: Float + FloatConst + FromPrimitive + Send + Sync + 'static,
        C: Context<Float = F>,
    {
        // Your actual implementation here
        let mean = F::from_f64(self.mean).unwrap();
        let dist = Normal::<F>::new(mean, F::one());
        ctx.sample(&dist)
    }
}
```

### Step 2: Generate Trait Implementations

```rust
use aleator_model::impl_program_for_all_floats;

impl_program_for_all_floats!(MyModel);
```

This macro generates:
- `impl Program<f32> for MyModel`
- `impl Program<f64> for MyModel`

Each implementation simply delegates to your generic method.

## Patterns for Different Use Cases

### Basic Float Output

When your program returns the float type directly:

```rust
struct SimpleModel {
    param: f64,
}

impl SimpleModel {
    fn run_generic<F, C>(&self, ctx: &mut C) -> Result<F, ContextError>
    where
        F: Float + FloatConst + FromPrimitive + Send + Sync + 'static,
        C: Context<Float = F>,
    {
        let param = F::from_f64(self.param).unwrap();
        // ... use param with type F
        Ok(param)
    }
}

impl_program_for_all_floats!(SimpleModel);
```

### Custom Output Type

When your program returns something other than the float type:

```rust
struct CountingModel;

impl CountingModel {
    fn run_with_output<F, C>(&self, ctx: &mut C) -> Result<usize, ContextError>
    where
        F: Float + FloatConst + FromPrimitive + Send + Sync + 'static,
        C: Context<Float = F>,
    {
        // Sample with type F, but return usize
        let dist = Uniform::new(F::zero(), F::one());
        let value = ctx.sample(&dist)?;
        Ok(if value > F::from_f64(0.5).unwrap() { 1 } else { 0 })
    }
}

impl_program_for_all_floats!(CountingModel, Output = usize);
```

### F64-Only Programs

For precision-critical scientific computing:

```rust
struct ScientificModel {
    data: Vec<f64>,
}

f64_program! {
    ScientificModel;
    
    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        // Direct f64 implementation
        let mu = ctx.sample(&Normal::new(0.0, 1.0))?;
        // ...
        Ok(mu)
    }
}
```

### Manual Implementation

You can always implement the trait manually for full control:

```rust
impl Program<f32> for MyModel {
    type Output = f32;
    fn run<C: Context<Float = f32>>(&self, ctx: &mut C) -> Result<f32, ContextError> {
        // f32-specific implementation
    }
}

impl Program<f64> for MyModel {
    type Output = f64;
    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        // f64-specific implementation
    }
}
```

## Important Trait Bounds

Different distributions require different traits:

- **All distributions**: `Float + Send + Sync + 'static`
- **Normal, Gamma, Beta**: Also need `FloatConst` (for π, e)
- **When converting from f64**: Need `FromPrimitive`

The full set for maximum compatibility:
```rust
F: Float + FloatConst + FromPrimitive + Send + Sync + 'static
```

## Type Conversions

Use `FromPrimitive` for safe conversions:

```rust
let mean = F::from_f64(10.0).expect("Conversion failed");
let one = F::from_f64(1.0).expect("Conversion failed");
```

For constants, you can also use:
```rust
use num_traits::{Zero, One};
let zero = F::zero();
let one = F::one();
```

## Why This Pattern?

1. **Type Safety**: Each implementation is type-checked separately
2. **No Runtime Overhead**: Monomorphization happens at compile time
3. **Flexibility**: Can specialize implementations if needed
4. **Standard**: Same pattern as `std::ops`, `num-traits`, etc.

## Comparison with Other Languages

- **C++ Templates**: Would use SFINAE or concepts
- **Haskell**: Would use type classes with polymorphic functions
- **Julia**: Multiple dispatch handles this naturally
- **Rust**: Delegation pattern is the idiomatic solution

This pattern is a fundamental Rust idiom that appears throughout the ecosystem whenever generic numeric code is needed.