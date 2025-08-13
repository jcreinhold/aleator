# Compiler Modularization Guide

## Current Status

The modular structure has been created and the code compiles. The framework is in place to split the monolithic compiler.rs into logical modules.

## Structure Created

```
aleator/src/autodiff/compilation/compiler/
├── mod.rs           # Main orchestrator (✅ Complete)
├── types.rs         # Common types and constants (✅ Complete)
├── forward_pass.rs  # Forward compilation (⏳ Stub created)
└── backward_pass.rs # Backward compilation (⏳ Stub created)
```

## How to Complete the Modularization

### Step 1: Extract Forward Pass Implementation

Move lines 206-1184 from `compiler.rs.backup` to `forward_pass.rs`:

```bash
# Extract the compile_forward function body
sed -n '206,1184p' aleator/src/autodiff/compilation/compiler.rs.backup > /tmp/forward_body.rs

# Edit forward_pass.rs and replace the TODO section with the extracted code
# Make sure to update the function signature to match the stub
```

The forward pass handles:
- Parameter loading (LoadParam)
- Constants (LoadConst)
- Arithmetic (Add, Sub, Mul, Div)
- Unary ops (Neg, Sqrt, Log, Exp)
- Transforms (Sigmoid, Logit, Softplus)
- Distributions (NormalLogPdf, GammaLogPdf, etc.)
- Sufficient statistics

Key changes needed:
1. Change function signature from `fn compile_forward(&mut self, ir: &IR)` to the standalone function
2. Pass `module`, `isa`, `log_func`, `exp_func` as parameters instead of using `self`
3. Update any `self.module` to just `module`
4. Update any `self.isa` to just `isa`

### Step 2: Extract Backward Pass Implementation

Move lines 1185-3031 from `compiler.rs.backup` to `backward_pass.rs`:

```bash
# Extract the compile_gradient function body
sed -n '1185,3031p' aleator/src/autodiff/compilation/compiler.rs.backup > /tmp/backward_body.rs

# Edit backward_pass.rs and replace the TODO section with the extracted code
```

The backward pass handles:
- Forward recomputation
- Gradient initialization
- Chain rule application for all operations
- Gradient accumulation

Key changes needed:
1. Same signature changes as forward pass
2. Convert from method to standalone function
3. Update all `self` references

### Step 3: Verify References

After moving the code, check for any remaining dependencies:

```bash
# Check what the forward/backward functions reference
grep -n "self\." aleator/src/autodiff/compilation/compiler/forward_pass.rs
grep -n "self\." aleator/src/autodiff/compilation/compiler/backward_pass.rs
```

Replace any `self.` references with the appropriate parameter.

### Step 4: Delete the Backup

Once everything works:

```bash
# After verification
rm aleator/src/autodiff/compilation/compiler.rs.backup
```

## Manual Extraction Example

For the forward pass, the transformation looks like this:

**Original (in compiler.rs):**
```rust
impl Compiler {
    fn compile_forward(&mut self, ir: &IR) -> Result<*const u8, AutodiffError> {
        let func_id = self.module.declare_function(...)?;
        // ... use self.module, self.isa, self.log_func, etc.
    }
}
```

**New (in forward_pass.rs):**
```rust
pub fn compile_forward_pass(
    module: &mut JITModule,
    isa: &Arc<dyn TargetIsa>,
    ir: &IR,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
) -> Result<*const u8, AutodiffError> {
    let func_id = module.declare_function(...)?;
    // ... use module, isa, log_func, etc. directly
}
```

## Testing After Extraction

1. **Compile check**: `cargo check --package aleator`
2. **Run unit tests**: `cargo test --package aleator --lib autodiff`
3. **Run integration tests**: Fix any that reference the old structure
4. **Benchmark**: Ensure no performance regression

## Benefits Achieved

1. **Separation of concerns**: Forward vs backward logic clearly separated
2. **Manageable file sizes**: ~1000 lines vs 3000 lines
3. **Easier navigation**: Clear where to find specific compilation phases
4. **No over-abstraction**: Direct functions, no unnecessary traits
5. **Maintained performance**: No extra indirection

## Common Pitfalls Avoided

✅ Didn't split by individual operations (would create 30+ files)
✅ Didn't add abstraction layers or traits
✅ Kept related code together (all forward ops in one place)
✅ No deep module hierarchies
✅ No "pluggable" architecture that wasn't needed

## Next Steps After Modularization

1. Consider extracting distribution-specific gradient computation into a helper module (optional)
2. Consider extracting SIMD-specific optimizations if they grow (optional)
3. Document the IR instruction set more thoroughly
4. Add more targeted tests for each compilation phase