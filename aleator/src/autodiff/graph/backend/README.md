# Backend Code Generation

This directory contains the Cranelift JIT compiler backend for generating native machine code from autodiff operations.

## Files

### `cranelift_compiler.rs`
**Purpose**: Main compiler that transforms LinearizedOps into optimized machine code via Cranelift.

**Issue**: Currently works with LinearizedOps instead of ComputationGraph, which loses dependency information.

**Key Types**:
- `CraneliftCompiler` - The main compiler struct
- `CompiledGradient` - Holds compiled function pointer and metadata

**Public API**:
```rust
pub fn compile(&mut self, trace: &LinearizedOps) -> CompiledGradient
pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>)  // Returns (log_prob, gradients)
```

### `distributions.rs`
**Purpose**: Emits Cranelift IR for computing log PDFs and gradients of distributions.

**Functions** (all emit Cranelift IR):
- `emit_normal_log_pdf_and_gradient` - Normal distribution
- `emit_gamma_log_pdf_and_gradient` - Gamma distribution  
- `emit_beta_log_pdf_and_gradient` - Beta distribution
- `emit_bernoulli_log_prob_and_gradient` - Bernoulli distribution
- `emit_uniform_log_pdf_and_gradient` - Uniform distribution
- `emit_categorical_log_prob_and_gradient` - Categorical distribution

### `batch_distributions.rs`
**Purpose**: Optimized batch operations using sufficient statistics for multiple observations.

**Functions**:
- `emit_normal_batch_log_pdf_and_gradient` - Batch Normal using mean/variance
- `emit_gamma_batch_log_pdf_and_gradient` - Batch Gamma using sufficient stats
- `emit_bernoulli_batch_log_prob_and_gradient` - Batch Bernoulli using counts

### `math.rs`
**Purpose**: Mathematical operations with both libm (accurate) and approximation (fast) versions.

**Functions**:
- `emit_log_libm` / `emit_log_approx` - Natural logarithm
- `emit_exp_libm` / `emit_exp_approx` - Exponential
- `emit_sqrt_libm` - Square root
- `emit_sigmoid_libm` / `emit_sigmoid_approx` - Sigmoid transform
- `emit_logit_libm` - Inverse sigmoid
- `emit_softplus_libm` - Softplus activation
- `emit_neg` - Negation
- `emit_fma` - Fused multiply-add
- `emit_log_sum_exp_libm` - Numerically stable log-sum-exp

## Design Issues

The main issue is that this backend expects LinearizedOps (a flat sequence) but should work with ComputationGraph (a DAG with dependencies). The compiler needs to be refactored to traverse the graph directly.