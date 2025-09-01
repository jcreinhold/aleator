# Detailed End-to-End RAM Inference Flow

## Overview

This document provides an exhaustive, step-by-step trace through the entire Robust Adaptive Metropolis (RAM) inference pipeline, from initial user API call to final posterior samples with adaptive covariance learning. RAM implements Vihola (2012)'s algorithm using efficient O(n²) Cholesky factor updates.

## Table of Contents

1. [User API Entry Point](#1-user-api-entry-point)
2. [RAM Initialization](#2-ram-initialization)
3. [Chain Execution](#3-chain-execution)
4. [Adaptive Proposal Generation](#4-adaptive-proposal-generation)
5. [Covariance Adaptation](#5-covariance-adaptation)
6. [Parameter Transforms](#6-parameter-transforms)
7. [Result Collection and Diagnostics](#7-result-collection-and-diagnostics)

## 1. User API Entry Point

### User Code

```rust
// User defines model as a function taking RAMContext
let model = |ctx: &mut RAMContext| -> Result<(), ContextError> {
    // Parameters are sampled without explicit addresses
    let p = ctx.sample(&beta(1.0, 1.0))?;
    ctx.observe(&bernoulli(p), 1.0)?;
    Ok(())
};

// Configure RAM with adaptive covariance learning
let config = RAMConfig::new()
    .with_chains(2)        // Need ≥2 chains for R-hat
    .with_warmup(2000)     // Adaptation period
    .with_samples(3000)    // Post-warmup samples
    .with_step_size(0.5)   // Initial proposal scale
    .with_seed(Some(42));

// Run inference
let result = ram(model, config)?;

// Access results by parameter position
let posterior = result.parameter_at(0).unwrap();
println!("R-hat: {:.4}, ESS: {:.0}", result.r_hat(), result.ess());
```

### Key Design: Concrete RAMContext

Unlike aleator-mcmc's trait-based approach, RAM uses a concrete `RAMContext` struct:

- Implements the `Context` trait from aleator-model
- Provides `set_trace()` method for updating state during MCMC
- Maintains parameter order for position-based result access

### Initial Call Flow

```mermaid
graph TD
    A[User Code] -->|"ram(model, config)"| B[ram function in api/inference.rs]
    B -->|"Validate config"| C[config.validate()]
    B -->|"For each chain"| D[run_single_chain]
    D -->|"Initialize context"| E[RAMContext::with_seed]
    D -->|"Run model once"| F[Determine dimension]
    D -->|"Create RAM sampler"| G[RobustAdaptiveMetropolis::new]
    D -->|"Run MCMC loop"| H[Warmup + Sampling iterations]
    H -->|"Merge results"| I[merge_chain_results]
```

## 2. RAM Initialization

### RobustAdaptiveMetropolis Creation

```rust
// api/inference.rs:136-146
let adaptation_config = crate::adaptation::config::RAMConfig {
    target_acceptance: 0.234,      // Optimal for multivariate
    gamma: 2.0 / 3.0,              // Standard RAM decay rate
    max_adaptation: 0.3,           // Stability bound
    initial_scale_factor: 2.38,    // Roberts & Rosenthal (2009)
    warmup: config.warmup,
    samples: config.samples,
    seed: config.seed,
};

let mut ram_sampler = RobustAdaptiveMetropolis::new(
    dimension,
    config.step_size.unwrap_or(1.0),
    Some(&adaptation_config)
)?;
```

### Internal State Initialization

```rust
// adaptation/ram.rs:59-93
pub fn new(dim: usize, step_size: f64, config: Option<&RAMConfig>) -> Result<Self, RAMError> {
    // Initial scale follows Roberts & Rosenthal (2009)
    // S = step_size * 2.38 / sqrt(d)
    let scale = step_size * ram_config.initial_scale_factor / (dim as f64).sqrt();
    let cholesky_factor = CholeskyFactor::scaled_identity(dim, scale);

    Ok(Self {
        dim,
        target_acceptance: ram_config.target_acceptance,  // 0.234
        gamma: ram_config.gamma,                          // 2/3
        iteration: 0,
        cholesky_factor,                                  // S matrix
        workspace: CholeskyWorkspace::new(dim),
        temp_vector: ParameterVector::zeros(dim),
        last_u_vector: ParameterVector::zeros(dim),       // Stores U_n for adaptation
        max_adaptation: ram_config.max_adaptation,        // 0.3
    })
}
```

## 3. Chain Execution

### Main MCMC Loop Structure

```rust
// api/inference.rs:170-262
for iter in 0..total_iter {
    // Step 1: Propose in unconstrained space
    let proposed_unconstrained = ram_sampler.propose(&current_unconstrained_view, &mut rng)?;

    // Step 2: Transform to constrained space
    let proposed_constrained = transform_from_unconstrained(proposed_unconstrained);

    // Step 3: Compute log probability with Jacobian
    let log_jacobian = compute_jacobian_adjustment(current, proposed);

    // Step 4: Metropolis-Hastings acceptance
    let log_alpha = proposed_log_prob - current_log_prob + log_jacobian;
    let accept = log_alpha >= 0.0 || rng.f64() < log_alpha.exp();

    // Step 5: Adapt covariance during warmup
    if iter < config.warmup {
        ram_sampler.adapt(&current_unconstrained, &proposed_unconstrained, accept);
    }

    // Step 6: Update state if accepted
    if accept {
        current_params = proposed_params;
        ctx.set_trace(final_trace);  // Critical: update context's trace
    }
}
```

## 4. Adaptive Proposal Generation

### Mathematical Foundation

RAM generates proposals using:
$$Y_n = X_{n-1} + S_{n-1} U_n$$

where:

- $X_{n-1}$: Current position (unconstrained space)
- $S_{n-1}$: Current Cholesky factor of covariance
- $U_n \sim \mathcal{N}(0, I)$: Standard normal vector

### Implementation

```rust
// adaptation/ram.rs:102-135
pub fn propose(&mut self, current: &ParameterVectorView<'_>, rng: &mut fastrand::Rng)
    -> Result<ParameterVector, RAMError> {

    // Generate U_n ~ N(0, I) and store for adaptation
    for i in 0..self.dim {
        let u_val = normal(0.0, 1.0).sample(rng);
        self.last_u_vector[i] = u_val;  // Store for adapt()
        self.temp_vector[i] = u_val;
    }

    // Apply Cholesky factor: S_{n-1} * U_n
    let transformed = self.cholesky_factor.apply(
        self.temp_vector.as_slice(),
        &mut self.workspace
    )?;

    // Add to current position: Y_n = X_{n-1} + S_{n-1} * U_n
    let mut proposed = ParameterVector::from_slice(transformed);
    proposed.add_assign(&ParameterVector::from_slice(current.as_slice()));

    Ok(proposed)
}
```

## 5. Covariance Adaptation

### Mathematical Core

The RAM algorithm updates the covariance matrix using:
$$S_n S_n^T = S_{n-1} A_n S_{n-1}^T$$

where $A_n = I + \eta_n(\alpha_n - \alpha^*)\frac{U_n U_n^T}{||U_n||^2}$

### Critical Implementation Detail

The key insight is that we transform $U_n$ by the current Cholesky factor BEFORE the rank-1 update:

```rust
// adaptation/ram_updates.rs:78-89
// Transform U vector by current Cholesky factor: w = S_{n-1} * u
// This is the key to the RAM algorithm!
let transformed_u_slice = cholesky_factor.apply(u_vector, workspace)?;
let transformed_u: Vec<f64> = transformed_u_slice.to_vec();

// Apply rank-1 update/downdate using TRANSFORMED U vector
if bounded_adaptation >= 0.0 {
    // Acceptance rate too high → increase variance
    cholesky_factor.rank1_update(&transformed_u, bounded_adaptation, workspace)?;
} else {
    // Acceptance rate too low → decrease variance
    cholesky_factor.rank1_downdate(&transformed_u, -bounded_adaptation, workspace)?;
}
```

### Adaptation Step Calculation

```rust
// adaptation/ram.rs:142-170
pub fn adapt(&mut self, _current: &ParameterVectorView<'_>,
             _proposed: &ParameterVectorView<'_>, accepted: bool) {

    self.iteration += 1;

    // Robbins-Monro step size: η_n = min(1, d * n^{-γ})
    let eta = ((self.dim as f64) * (self.iteration as f64).powf(-self.gamma)).min(1.0);

    // Acceptance indicator: α_n ∈ {0, 1}
    let alpha_n = if accepted { 1.0 } else { 0.0 };

    // Apply RAM matrix update via Cholesky factor
    ram_cholesky_update(
        &mut self.cholesky_factor,
        self.last_u_vector.as_slice(),  // Original U_n (not transformed!)
        alpha_n,
        self.target_acceptance,         // 0.234
        eta,
        &mut self.workspace,
        self.max_adaptation,            // 0.3 bound
    );
}
```

### Safety Checks for Downdates

```rust
// adaptation/ram_updates.rs:146-157
fn can_safely_downdate_with_transformed(_cholesky_factor: &CholeskyFactor,
                                        transformed_u: &[f64],
                                        magnitude: f64) -> bool {
    // For rank-1 downdate: L' = L * sqrt(I - β * v * v^T)
    // Positive definiteness requires: β * ||v||² < 1
    let v_norm_sq: f64 = transformed_u.iter().map(|&x| x * x).sum();

    // Safety margin for numerical stability
    magnitude * v_norm_sq < 1.0 - 1e-10
}
```

## 6. Parameter Transforms

### Constrained to Unconstrained Space

RAM works in unconstrained space to avoid boundary violations:

```rust
// distributions/transforms.rs
pub fn transform_to_unconstrained(value: f64, distribution: &CompactDistribution) -> f64 {
    match distribution {
        CompactDistribution::Beta { .. } => {
            // logit transform: log(p/(1-p))
            (value / (1.0 - value)).ln()
        }
        CompactDistribution::Gamma { .. } => {
            // log transform
            value.ln()
        }
        CompactDistribution::Uniform { min, max } => {
            // logit of scaled value
            let scaled = (value - min) / (max - min);
            (scaled / (1.0 - scaled)).ln()
        }
        _ => value  // Already unconstrained
    }
}
```

### Jacobian Adjustments

```rust
// api/inference.rs:209-213
// Compute Jacobian adjustment for transform
log_jacobian_adjustment +=
    dist.log_jacobian_adjustment(*current_constrained_value, proposed_constrained_value);
```

The Jacobian accounts for the change of variables when transforming between spaces.

## 7. Result Collection and Diagnostics

### Chain Result Merging

```rust
// api/inference.rs:274-330
fn merge_chain_results(
    all_chains: Vec<(Vec<Vec<f64>>, f64)>,
    all_parameter_orders: Vec<Vec<Address>>,
    all_name_mappings: Vec<FxHashMap<&'static str, Vec<Address>>>,
    elapsed_secs: f64,
) -> Result<RAMResult, RAMError> {
    // Organize samples by parameter
    for (param_idx, &addr) in parameter_order.iter().enumerate() {
        // Collect samples from all chains
        for (chain, _acceptance) in &all_chains {
            let samples = /* extract parameter samples */;
            chain_samples.push(samples);
        }

        // Compute diagnostics
        let r_hat = compute_basic_rhat(&chain_samples, 0);
        let ess = compute_basic_ess(&chain_samples, 0);

        parameter_samples.insert_samples(addr, combined_samples, chain_samples);
    }
}
```

### Convergence Diagnostics

```rust
// Uses aleator-diagnostics for standard MCMC diagnostics
use aleator_diagnostics::{compute_basic_rhat, compute_basic_ess};

// R-hat requires at least 2 chains
if chains.len() < 2 {
    return f64::INFINITY;
}

// Between-chain and within-chain variance computation
let between_variance = /* ... */;
let within_variance = /* ... */;
let r_hat = ((n - 1) / n * within_variance + between_variance / n) / within_variance;
```

## Critical Implementation Issues Identified

### Issue 1: Incorrect Downdate Safety Check

**Problem**: The original `can_safely_downdate_with_magnitude` function used the untransformed `u_vector` but the actual downdate uses the transformed vector.

**Impact**: Many valid downdates were incorrectly rejected, preventing covariance shrinkage.

**Fix**: Created `can_safely_downdate_with_transformed` that properly checks using the transformed vector.

### Issue 2: Acceptance Rate Near Zero

**Symptoms**:

- Acceptance rate of 0.002-0.005 instead of target 0.234
- Only 1 unique sample out of 3000 iterations

**Root Cause Analysis**:

1. Initial covariance is too large for the model
2. When proposals are rejected, RAM tries to shrink covariance (downdate)
3. Downdates are incorrectly rejected due to Issue 1
4. Rare acceptances trigger large UPDATES (bounded to 0.3)
5. Net effect: covariance grows instead of shrinking
6. Proposals become increasingly extreme

### Issue 3: Single Chain R-hat

**Problem**: Tests running with 1 chain return R-hat = infinity

**Solution**: R-hat requires at least 2 chains to compute between-chain variance

## Performance Characteristics

### Computational Complexity

| Operation             | Complexity       | Notes                              |
| --------------------- | ---------------- | ---------------------------------- |
| Proposal generation   | O(d²)            | Cholesky-vector multiply           |
| Covariance adaptation | O(d²)            | Rank-1 update via Givens rotations |
| Log probability       | Problem-specific | Often dominates                    |
| Transform & Jacobian  | O(d)             | Per-parameter transforms           |

### Memory Requirements

- O(d²) for Cholesky factor storage
- O(d) for parameter vectors
- Workspace reuse avoids allocations

## Algorithm Flow Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant R as ram()
    participant C as RAMContext
    participant S as RobustAdaptiveMetropolis
    participant T as Transforms

    U->>R: ram(model, config)
    R->>C: RAMContext::with_seed()
    R->>R: model(&mut ctx) [initialize]
    R->>S: RobustAdaptiveMetropolis::new(dim)

    loop MCMC iterations
        S->>S: Generate U_n ~ N(0,I)
        S->>S: Apply Cholesky: S * U_n
        S->>T: transform_from_unconstrained()
        R->>C: replay_with_trace()
        R->>R: Compute log_alpha with Jacobian

        alt Accept proposal
            R->>C: ctx.set_trace(new_trace)
        end

        alt During warmup
            S->>S: Transform U by S: w = S * U
            S->>S: Update Cholesky factor with w
        end
    end

    R->>R: merge_chain_results()
    R-->>U: RAMResult
```

## Key Insights

1. **Transform Before Update**: The critical RAM innovation is transforming U_n by the current Cholesky factor before the rank-1 update. This maintains the correct covariance structure.

2. **Unconstrained Space**: Working in unconstrained space is essential for bounded parameters (Beta, Gamma) to avoid boundary violations.

3. **Adaptive Decay**: The Robbins-Monro step size η_n = min(1, d \* n^(-2/3)) ensures convergence while allowing sufficient adaptation.

4. **Safety Bounds**: The max_adaptation parameter (0.3) prevents catastrophic updates that could destabilize the sampler.

5. **Deterministic Addressing**: The AddressCounter ensures reproducible parameter ordering across runs with the same seed.
