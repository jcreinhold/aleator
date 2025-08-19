# Detailed End-to-End NUTS Inference Flow

## Overview

This document provides an exhaustive, step-by-step trace through the entire NUTS inference pipeline, from initial user API call to final posterior samples, with exact function calls, data transformations, and mathematical operations. The flow demonstrates how all NUTS components work together to produce valid Bayesian inference.

## Table of Contents

1. [User API Entry Point](#1-user-api-entry-point)
2. [NUTS Sampler Initialization](#2-nuts-sampler-initialization)
3. [Program Recording and Compilation](#3-program-recording-and-compilation)
4. [Chain Execution Strategy](#4-chain-execution-strategy)
5. [NUTS Sampling Iteration](#5-nuts-sampling-iteration)
6. [Tree Building Deep Dive](#6-tree-building-deep-dive)
7. [Adaptation Mechanism Flow](#7-adaptation-mechanism-flow)
8. [Result Collection and Diagnostics](#8-result-collection-and-diagnostics)

## 1. User API Entry Point

### 1.1 User Code Pattern

```rust
// User defines probabilistic program
#[derive(Clone)]
struct BayesianModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for BayesianModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let mu = ctx.sample(auto(), &normal(0.0, 2.0))?;
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(mu, 1.0), obs)?;
        }
        Ok(0.0)
    }
}

// Configure and run NUTS
let model = BayesianModel { observations: vec![1.0, 1.5, 2.0] };
let adapter = NUTSAutodiffAdapter::new(model, 1);
let config = NutsConfig::default();
let mut sampler = NutsSampler::new(1, config)?;
let results = sampler.run(initial_position, 1000, 2000, &adapter)?;
```

### 1.2 Initial Call Flow Diagram

```mermaid
graph TD
    A[User Code] -->|"sampler.run(position, warmup, samples, adapter)"| B[NutsSampler::run]
    B --> C[Validate Parameters]
    C --> D[Initialize First State]
    D --> E[Find Reasonable Step Size]
    E --> F[Main Sampling Loop]
    F --> G[Warmup Phase: 0..warmup]
    G --> H[Sampling Phase: warmup..total]
    H --> I[Collect Results & Diagnostics]
    I --> J[Return NutsSamplingResults]
```

### 1.3 Entry Point Implementation

**Location**: `aleator-nuts/src/sampler.rs:353-423`

```rust
pub fn run(
    &mut self,
    initial_position: ParameterVector,
    num_warmup: usize,
    num_samples: usize,
    model: &dyn LogProbabilityModel,
) -> NutsResult<NutsSamplingResults>
```

**Initial validation and setup**:

```mermaid
sequenceDiagram
    participant U as User
    participant NS as NutsSampler
    participant HS as HamiltonianState
    participant DA as DualAveraging

    U->>NS: run(pos, warmup, samples, model)
    NS->>NS: Validate dimension match
    NS->>HS: new(initial_position, model, mass_matrix, rng)
    HS->>HS: Evaluate log_prob & gradient
    HS->>HS: Sample initial momentum
    HS->>HS: Compute total energy
    HS-->>NS: Initial Hamiltonian state

    alt Default step size (0.1)
        NS->>NS: find_reasonable_step_size()
        NS->>DA: Reset with new step size
    end

    NS->>NS: Start sampling loop
```

## 2. NUTS Sampler Initialization

### 2.1 NutsSampler Creation

**Location**: `aleator-nuts/src/sampler.rs:118-157`

```rust
pub fn new(dimension: usize, config: NutsConfig) -> NutsResult<Self> {
    // Create integrator with mass matrix
    let mass_matrix = CovarianceMatrix::identity(dimension);
    let integrator = LeapfrogIntegrator::new(config.initial_step_size, mass_matrix)?;

    // Initialize dual averaging
    let dual_averaging = DualAveraging::new(
        config.initial_step_size,
        config.target_accept_prob,
        0.05, // gamma
        10.0, // t0
        0.75, // kappa
    )?;

    // Initialize mass matrix adapter
    let mut mass_adapter = MassMatrixAdapter::new(
        dimension,
        config.use_dense_mass_matrix,
        1e-3, // regularization
    )?;

    // Configure diagonal preconditioning
    mass_adapter.set_diagonal_preconditioning(config.diagonal_preconditioning_iters);

    // Initialize windowed adapter
    let windowed_adapter = WindowedAdapter::new(config.max_warmup_iterations)?;

    Ok(Self {
        integrator,
        dual_averaging,
        mass_adapter,
        windowed_adapter,
        rng,
        config,
        sample_count: 0,
        dimension,
    })
}
```

### 2.2 Component Initialization Details

```mermaid
graph LR
    A[NutsConfig] --> B[LeapfrogIntegrator]
    A --> C[DualAveraging]
    A --> D[MassMatrixAdapter]
    A --> E[WindowedAdapter]

    B --> F[CovarianceMatrix::identity]
    B --> G[step_size validation]

    C --> H[target_accept_prob: 0.8]
    C --> I[gamma: 0.05]
    C --> J[t0: 10.0]
    C --> K[kappa: 0.75]

    D --> L[use_dense_matrix flag]
    D --> M[regularization: 1e-3]
    D --> N[diagonal_preconditioning_iters]

    E --> O[max_warmup_iterations]
    E --> P[adaptation windows]
```

## 3. Program Recording and Compilation

### 3.1 NUTSAutodiffAdapter Creation

**Location**: `aleator-nuts/src/integration/adapter.rs`

```rust
impl NUTSAutodiffAdapter {
    pub fn new<P>(program: P, dimension: usize) -> Self
    where
        P: Program<GradientContext> + Clone + Send + Sync + 'static,
    {
        Self {
            program: Arc::new(program),
            dimension,
        }
    }
}
```

### 3.2 Gradient Computation Flow

```mermaid
sequenceDiagram
    participant NS as NutsSampler
    participant NPA as NUTSAutodiffAdapter
    participant GC as GradientContext
    participant AD as AutodiffSystem
    participant P as User Program

    NS->>NPA: log_prob_and_gradient(position)
    NPA->>GC: Create gradient context
    NPA->>P: Run user program
    P->>GC: sample() calls
    P->>GC: observe() calls
    P-->>NPA: Program output
    NPA->>AD: Compute gradients
    AD->>AD: Reverse-mode autodiff
    AD-->>NPA: (log_prob, gradient_vec)
    NPA-->>NS: Return results
```

### 3.3 Autodiff Integration Details

**Location**: `aleator-nuts/src/integration/adapter.rs:52-67`

```rust
impl LogProbabilityModel for NUTSAutodiffAdapter {
    fn log_prob_and_gradient(
        &self,
        position: &ParameterVector,
    ) -> NutsResult<(f64, ParameterVector)> {
        let mut context = GradientContext::new();

        // Set parameter values in context
        for (i, &value) in position.as_slice().iter().enumerate() {
            context.set_parameter_value(i, value);
        }

        // Run program to build computation graph
        self.program
            .run(&mut context)
            .map_err(|e| NutsError::ProgramExecution(e.to_string()))?;

        // Compute log probability and gradients
        let log_prob = context.total_log_prob();
        let gradients = context.compute_gradients()?;
        let gradient_vec = ParameterVector::from_slice(&gradients);

        Ok((log_prob, gradient_vec))
    }
}
```

## 4. Chain Execution Strategy

### 4.1 Main Sampling Loop

**Location**: `aleator-nuts/src/sampler.rs:392-423`

```rust
// Sampling loop
for iteration in 0..total_iterations {
    let (new_state, info) = self.sample(&current_state, model)?;

    // Store sample if past warmup
    if iteration >= num_warmup {
        samples.push(new_state.position.clone());
    }

    sample_info.push(info);
    current_state = new_state;
}
```

### 4.2 Iteration Flow Diagram

```mermaid
flowchart TD
    A[Start Iteration] --> B{In Warmup?}
    B -->|Yes| C[Adaptive Mode]
    B -->|No| D[Fixed Parameters]

    C --> E[NUTS Sample Step]
    D --> E

    E --> F[Update Position]
    F --> G[Record Sample Info]
    G --> H{In Warmup?}

    H -->|Yes| I[Adapt Step Size]
    I --> J[Adapt Mass Matrix]
    J --> K[Update Windows]

    H -->|No| L[Store Sample]
    K --> M[Next Iteration]
    L --> M
```

### 4.3 Warmup vs Sampling Phase

```mermaid
gantt
    title NUTS Sampling Timeline
    dateFormat X
    axisFormat %s

    section Warmup Phase
    Initial Window (Diagonal)     :active, w1, 0, 75
    Base Window                   :active, w2, 75, 100
    Expanding Window 1            :active, w3, 100, 150
    Expanding Window 2            :active, w4, 150, 250
    Final Window                  :active, w5, 250, 1000

    section Sampling Phase
    Production Sampling          :prod, 1000, 3000
```

## 5. NUTS Sampling Iteration

### 5.1 Single Sample Step

**Location**: `aleator-nuts/src/sampler.rs:241-338`

```rust
pub fn sample(
    &mut self,
    current_state: &HamiltonianState,
    model: &dyn LogProbabilityModel,
) -> NutsResult<(HamiltonianState, NutsSampleInfo)>
```

### 5.2 Complete Sample Step Flow

```mermaid
sequenceDiagram
    participant NS as NutsSampler
    participant HS as HamiltonianState
    participant ITB as IterativeTreeBuilder
    participant LI as LeapfrogIntegrator
    participant DA as DualAveraging
    participant MA as MassMatrixAdapter

    NS->>HS: new(current_pos, model, mass_matrix, rng)
    Note over HS: Sample fresh momentum p ~ N(0, M)
    Note over HS: Compute initial energy H₀

    NS->>ITB: build_tree(initial_state, integrator, model, inv_mass)

    loop Tree Building
        ITB->>ITB: Choose random direction
        ITB->>LI: Build subtree via leapfrog steps
        ITB->>ITB: Check U-turn condition
        ITB->>ITB: Multinomial sample from tree
        Note over ITB: Stop if U-turn or max depth
    end

    ITB-->>NS: TreeInfo with proposal state

    Note over NS: Extract accept_prob, final_state

    alt During Warmup
        NS->>DA: update(accept_prob)
        NS->>MA: add_sample(final_state.position)
        Note over NS: Update step size and mass matrix
    end

    NS-->>NS: Return (final_state, sample_info)
```

### 5.3 Hamiltonian State Creation

**Location**: `aleator-nuts/src/hamiltonian.rs:74-113`

```rust
pub fn new(
    position: ParameterVector,
    model: &dyn LogProbabilityModel,
    mass_matrix: &CovarianceMatrix,
    rng: &mut Rng,
) -> NutsResult<Self> {
    // Evaluate model at current position
    let (log_prob, gradient) = model.log_prob_and_gradient(&position)?;

    // Sample momentum: p ~ N(0, M)
    let momentum = sample_momentum(mass_matrix, rng)?;

    // Compute Hamiltonian: H = U + K = -log π(θ) + ½p^T M^(-1) p
    let potential_energy = -log_prob;
    let kinetic_energy = compute_kinetic_energy(&momentum, mass_matrix)?;
    let energy = potential_energy + kinetic_energy;

    Ok(Self {
        position,
        momentum,
        log_prob,
        gradient,
        energy,
    })
}
```

### 5.4 Momentum Sampling Mathematics

```mermaid
graph TD
    A[Mass Matrix M] --> B[Cholesky: M = LL^T]
    C[Sample z ~ N(0,I)] --> D[Transform: p = Lz]
    B --> D
    D --> E[Result: p ~ N(0,M)]

    F[Box-Muller Transform] --> G[z_i ~ N(0,1)]
    G --> C
```

## 6. Tree Building Deep Dive

### 6.1 Iterative Tree Builder Algorithm

**Location**: `aleator-nuts/src/iterative_tree.rs:537-606`

```rust
pub fn build_tree(
    &mut self,
    initial_state: &HamiltonianState,
    integrator: &LeapfrogIntegrator,
    model: &dyn LogProbabilityModel,
    inverse_mass_matrix: &CovarianceMatrix,
) -> NutsResult<TreeInfo>
```

### 6.2 Tree Construction Flow

```mermaid
flowchart TD
    A[Initialize: depth=0, tree=z₀] --> B{depth < max_depth?}
    B -->|No| I[Return Final Tree]
    B -->|Yes| C[Choose Direction: forward/backward]

    C --> D[Build Subtree of size 2^depth]
    D --> E[Combine with Current Tree]
    E --> F{U-turn Detected?}
    F -->|Yes| I
    F -->|No| G{Divergence?}
    G -->|Yes| I
    G -->|No| H[Increment Depth]
    H --> B
```

### 6.3 Subtree Building Details

**Location**: `aleator-nuts/src/iterative_tree.rs:624-716`

```rust
fn build_subtree(
    &mut self,
    prototype_tree: &TreeInfo,
    integrator: &LeapfrogIntegrator,
    model: &dyn LogProbabilityModel,
    inverse_mass_matrix: &CovarianceMatrix,
    going_right: bool,
    energy_current: f64,
    r_checkpoints: &mut [ParameterVector],
    r_sum_checkpoints: &mut [ParameterVector],
) -> NutsResult<TreeInfo>
```

### 6.4 Subtree Construction Process

```mermaid
sequenceDiagram
    participant ITB as IterativeTreeBuilder
    participant BTB as BaseTreeBuilder
    participant TC as TreeCombiner
    participant UD as UturnDetector

    ITB->>ITB: Initialize empty subtree

    loop For each proposal (up to 2^depth)
        ITB->>BTB: build_base_tree(start_state, going_right)
        BTB->>BTB: Take single leapfrog step
        BTB->>BTB: Compute acceptance probability
        BTB->>BTB: Check for divergence
        BTB-->>ITB: TreeInfo with single state

        ITB->>TC: combine_trees(current, new_leaf, uniform_kernel)
        TC->>TC: Multinomial sampling selection
        TC-->>ITB: Combined tree

        ITB->>ITB: Update checkpoints
        ITB->>UD: check_iterative_turning(checkpoints)
        UD-->>ITB: turning status

        alt U-turn detected
            ITB->>ITB: Break loop early
        end
    end

    ITB-->>ITB: Return complete subtree
```

### 6.5 Base Tree Construction

**Location**: `aleator-nuts/src/iterative_tree.rs:140-208`

```rust
pub fn build_base_tree(
    state: &HamiltonianState,
    integrator: &LeapfrogIntegrator,
    model: &dyn LogProbabilityModel,
    going_right: bool,
    energy_current: f64,
    max_delta_energy: f64,
) -> NutsResult<TreeInfo>
```

### 6.6 Leapfrog Integration Step

**Location**: `aleator-nuts/src/leapfrog.rs:106-245`

```mermaid
graph TD
    A[Initial State: (θ₀, p₀)] --> B[Half Momentum Step]
    B --> C["p₁/₂ = p₀ + (ε/2)∇log π(θ₀)"]
    C --> D[Position Step]
    D --> E["θ₁ = θ₀ + ε M⁻¹p₁/₂"]
    E --> F[Evaluate Gradient]
    F --> G["∇log π(θ₁)"]
    G --> H[Final Momentum Step]
    H --> I["p₁ = p₁/₂ + (ε/2)∇log π(θ₁)"]
    I --> J[Compute New Energy]
    J --> K["H₁ = U(θ₁) + K(p₁)"]
    K --> L[Return New State: (θ₁, p₁)]
```

### 6.7 U-Turn Detection Mathematics

**Location**: `aleator-nuts/src/iterative_tree.rs:236-287`

```rust
pub fn momentum_angles(
    inverse_mass_matrix: &CovarianceMatrix,
    r_left: &ParameterVector,
    r_right: &ParameterVector,
    r_sum: &ParameterVector,
) -> NutsResult<(f64, f64)> {
    // Compute velocities: v = M^(-1) * r
    let v_left = Self::compute_velocity(inverse_mass_matrix, r_left)?;
    let v_right = Self::compute_velocity(inverse_mass_matrix, r_right)?;

    // Adjust r_sum (NumPyro's approach)
    let r_sum_adjusted = r_sum - (r_left + r_right) / 2.0;

    // Compute momentum angles
    let left_angle = v_left.dot(&r_sum_adjusted);
    let right_angle = v_right.dot(&r_sum_adjusted);

    Ok((left_angle, right_angle))
}
```

### 6.8 Tree Combination Logic

**Location**: `aleator-nuts/src/iterative_tree.rs:351-405`

```mermaid
graph TD
    A[Current Tree T₁] --> B[New Tree T₂]
    B --> C{Transition Kernel}
    C -->|Biased| D["p = min(1, exp(w₂-w₁))"]
    C -->|Uniform| E["p = exp(w₂)/(exp(w₁)+exp(w₂))"]

    D --> F[Random Choice]
    E --> F
    F -->|p| G[Select T₂ Proposal]
    F -->|1-p| H[Keep T₁ Proposal]

    G --> I[Combined Tree]
    H --> I
    I --> J[Weight: log_add_exp(w₁, w₂)]
    I --> K[Endpoints: from direction]
    I --> L[Momentum Sum: r₁ + r₂]
```

## 7. Adaptation Mechanism Flow

### 7.1 Dual Averaging Step Size Adaptation

**Location**: `aleator-nuts/src/dual_averaging.rs:108-154`

```rust
pub fn update(&mut self, accept_prob: f64) -> NutsResult<(f64, f64)> {
    self.iteration += 1;
    let t = self.iteration as f64;

    // Compute subgradient (error signal)
    let g = self.target_accept_prob - accept_prob;

    // Update weighted running average: ḡₜ = (1-ηₜ)ḡₜ₋₁ + ηₜgₜ
    let weight = 1.0 / (t + self.t0);
    self.g_avg = (1.0 - weight) * self.g_avg + weight * g;

    // Compute current step size: log εₜ = μ - (√t/γ)ḡₜ
    let log_step_size = self.log_step_size_bar - (t.sqrt() / self.gamma) * self.g_avg;

    // Update running average: log ε̄ₜ = (1-ηₜ)log ε̄ₜ₋₁ + ηₜ log εₜ
    let eta = t.powf(-self.kappa);
    self.log_step_size_avg = (1.0 - eta) * self.log_step_size_avg + eta * log_step_size;

    Ok((log_step_size.exp(), self.log_step_size_avg.exp()))
}
```

### 7.2 Step Size Adaptation Flow

```mermaid
sequenceDiagram
    participant NS as NutsSampler
    participant DA as DualAveraging
    participant LI as LeapfrogIntegrator

    Note over NS: After each NUTS sample
    NS->>DA: update(accept_prob)
    DA->>DA: Compute subgradient g = δ - α
    DA->>DA: Update running average ḡₜ
    DA->>DA: Compute new step size εₜ
    DA->>DA: Update step size average ε̄ₜ
    DA-->>NS: (current_step_size, avg_step_size)

    NS->>LI: set_step_size(current_step_size)

    alt End of adaptation window
        NS->>DA: reset(10 * avg_step_size)
        NS->>LI: set_step_size(10 * avg_step_size)
    end
```

### 7.3 Mass Matrix Adaptation

**Location**: `aleator-nuts/src/mass_matrix.rs:86-129`

```rust
pub fn add_sample(&mut self, sample: &ParameterVector) -> NutsResult<()> {
    self.num_samples += 1;
    let n = self.num_samples as f64;

    // Welford's algorithm for numerically stable covariance
    // Step 1: δ_old = x - μ_old
    let delta_old: Vec<f64> = sample
        .iter()
        .zip(self.running_mean.iter())
        .map(|(&x, &mu)| x - mu)
        .collect();

    // Step 2: μ_new = μ_old + δ_old/n
    for (mu, &delta) in self.running_mean.iter_mut().zip(&delta_old) {
        *mu += delta / n;
    }

    // Step 3: δ_new = x - μ_new
    let delta_new: Vec<f64> = sample
        .iter()
        .zip(self.running_mean.iter())
        .map(|(&x, &mu)| x - mu)
        .collect();

    // Step 4: M2 += δ_old ⊗ δ_new
    for i in 0..self.dimension {
        for j in 0..self.dimension {
            self.m2_matrix[i][j] += delta_old[i] * delta_new[j];
        }
    }

    Ok(())
}
```

### 7.4 Windowed Adaptation Schedule

**Location**: `aleator-nuts/src/mass_matrix.rs:AdaptationWindow`

```mermaid
gantt
    title Mass Matrix Adaptation Windows
    dateFormat X
    axisFormat %s

    section Initial Phase
    Diagonal Only (75 iter)     :diag, 0, 75

    section Windowed Estimation
    Base Window (25 iter)       :base, 75, 100
    Window 1 (50 iter)          :w1, 100, 150
    Window 2 (100 iter)         :w2, 150, 250
    Window 3 (200 iter)         :w3, 250, 450
    Final Window (550 iter)     :final, 450, 1000
```

### 7.5 Adaptation Integration

**Location**: `aleator-nuts/src/sampler.rs:425-504`

```rust
fn adapt_parameters(
    &mut self,
    sample: &HamiltonianState,
    accept_prob: f64,
    sample_info: &mut NutsSampleInfo,
) -> NutsResult<()> {
    // Get current window settings
    let adapt_step_size = self.windowed_adapter.current_window().adapt_step_size;
    let adapt_mass_matrix = self.windowed_adapter.current_window().adapt_mass_matrix;

    // Update iteration and check window advancement
    self.windowed_adapter.update_iteration();
    let should_advance = self.windowed_adapter.should_advance_window();

    // Step size adaptation
    if adapt_step_size {
        let (current_step_size, avg_step_size) = self.dual_averaging.update(accept_prob)?;
        self.integrator.set_step_size(current_step_size);
        sample_info.step_size = current_step_size;

        if should_advance {
            // Stan uses 10x the average for next window
            let new_initial_step_size = 10.0 * avg_step_size;
            self.integrator.set_step_size(new_initial_step_size);
            self.dual_averaging.reset(new_initial_step_size)?;
        }
    }

    // Mass matrix adaptation
    if adapt_mass_matrix {
        self.mass_adapter.add_sample(&sample.position)?;

        if should_advance {
            let current_iter = self.windowed_adapter.total_iterations();
            let new_mass_matrix = self.mass_adapter.get_mass_matrix(current_iter)?;
            self.integrator.set_mass_matrix(new_mass_matrix);
            self.mass_adapter.reset();
        }
    }

    // Advance window after all adaptations
    if should_advance {
        self.windowed_adapter.advance_window();
    }

    Ok(())
}
```

## 8. Result Collection and Diagnostics

### 8.1 Sample Collection

**Location**: `aleator-nuts/src/sampler.rs:396-402`

```rust
// Store sample if past warmup
if iteration >= num_warmup {
    samples.push(new_state.position.clone());
}
sample_info.push(info);
current_state = new_state;
```

### 8.2 Diagnostic Computation

**Location**: `aleator-nuts/src/sampler.rs:405-423`

```rust
// Extract warmup info for monitoring
let warmup_sample_info = if num_warmup > 0 && sample_info.len() >= num_warmup {
    sample_info.get(..num_warmup).map(<[NutsSampleInfo]>::to_vec)
} else {
    None
};

// Compute final diagnostics
let diagnostics = NutsDiagnostics::from_sample_info(&sample_info);

Ok(NutsSamplingResults {
    samples,
    sample_info,
    final_step_size: self.integrator.step_size(),
    final_mass_matrix: self.integrator.mass_matrix().clone(),
    diagnostics,
    warmup_sample_info,
})
```

### 8.3 Advanced Diagnostics Flow

**Location**: `aleator-nuts/src/diagnostics.rs:127-180`

```mermaid
graph TD
    A[NutsSampleInfo Vector] --> B[Basic Diagnostics]
    A --> C[Energy Transitions]
    A --> D[Tree Statistics]

    B --> E[Mean Accept Stat]
    B --> F[Divergent Count]
    B --> G[Mean Tree Depth]
    B --> H[E-BFMI Calculation]

    C --> I[Energy Differences]
    C --> J[Energy Autocorrelation]
    C --> K[Max Energy Error]

    D --> L[Depth Histogram]
    D --> M[Depth Fractions]
    D --> N[Median Depth]

    O[Parameter Samples] --> P[Effective Sample Size]
    O --> Q[R-hat Statistics]

    E --> R[Quality Warnings]
    F --> R
    P --> R
    Q --> R
```

### 8.4 E-BFMI Calculation

**Location**: `aleator-nuts/src/sampler.rs:617-647`

```rust
// E-BFMI calculation: Var(E_{t+1} - E_t) / Var(E)
let energy_variance = sample_info
    .iter()
    .map(|info| (info.energy - mean_energy).powi(2))
    .sum::<f64>() / n_samples;

let energy_transition_variance = if sample_info.len() > 1 {
    let energy_diffs: Vec<f64> = sample_info
        .windows(2)
        .map(|w| w[1].energy - w[0].energy)
        .collect();
    let mean_diff = energy_diffs.iter().sum::<f64>() / energy_diffs.len() as f64;
    energy_diffs
        .iter()
        .map(|diff| (diff - mean_diff).powi(2))
        .sum::<f64>() / energy_diffs.len() as f64
} else {
    0.0
};

let e_bfmi = if energy_variance > 0.0 {
    energy_transition_variance / energy_variance
} else {
    0.0
};
```

### 8.5 Final Results Structure

```mermaid
classDiagram
    class NutsSamplingResults {
        +Vec~ParameterVector~ samples
        +Vec~NutsSampleInfo~ sample_info
        +f64 final_step_size
        +CovarianceMatrix final_mass_matrix
        +NutsDiagnostics diagnostics
        +Option~Vec~NutsSampleInfo~~ warmup_sample_info
        +advanced_diagnostics() SamplingMonitor
    }

    class NutsDiagnostics {
        +f64 mean_accept_stat
        +usize n_divergent
        +f64 mean_tree_depth
        +usize n_max_tree_depth
        +f64 mean_step_size
        +f64 mean_energy
        +f64 e_bfmi
        +report() String
    }

    class SamplingMonitor {
        +NutsDiagnostics basic_diagnostics
        +Option~Vec~f64~~ rhat_stats
        +Option~Vec~f64~~ effective_sample_sizes
        +EnergyTransitionStats energy_transitions
        +TreeDepthStatistics tree_stats
        +Vec~QualityWarning~ warnings
    }

    NutsSamplingResults --> NutsDiagnostics
    NutsSamplingResults --> SamplingMonitor
```

### 8.6 Quality Warning Detection

**Location**: `aleator-nuts/src/diagnostics.rs:191-280`

```rust
fn detect_quality_warnings(
    basic_diagnostics: &NutsDiagnostics,
    effective_sample_sizes: &Option<Vec<f64>>,
    rhat_stats: &Option<Vec<f64>>,
    energy_transitions: &EnergyTransitionStats,
    tree_stats: &TreeDepthStatistics,
    final_step_size: f64,
) -> Vec<QualityWarning> {
    let mut warnings = Vec::new();

    // Check E-BFMI
    if energy_transitions.e_bfmi < 0.2 {
        warnings.push(QualityWarning::LowEBFMI {
            value: energy_transitions.e_bfmi,
            threshold: 0.2,
        });
    }

    // Check divergence rate
    let divergence_rate =
        basic_diagnostics.n_divergent as f64 / basic_diagnostics.n_max_tree_depth.max(1) as f64;
    if divergence_rate > 0.01 {
        warnings.push(QualityWarning::HighDivergenceRate {
            rate: divergence_rate,
            threshold: 0.01,
        });
    }

    // Check acceptance rate
    if basic_diagnostics.mean_accept_stat < 0.6 {
        warnings.push(QualityWarning::LowAcceptanceRate {
            rate: basic_diagnostics.mean_accept_stat,
            threshold: 0.6,
        });
    }

    // Additional checks for R-hat, ESS, step size collapse...
    warnings
}
```

## Summary

This end-to-end flow demonstrates how the NUTS implementation orchestrates multiple sophisticated components to produce reliable Bayesian inference:

1. **User Interface**: Clean API that hides implementation complexity
2. **Program Compilation**: Efficient autodiff integration for gradient computation
3. **Hamiltonian Dynamics**: Mathematically correct symplectic integration
4. **Tree Building**: Sophisticated trajectory construction with automatic termination
5. **Adaptation**: Robust tuning of step size and mass matrix during warmup
6. **Diagnostics**: Comprehensive monitoring for quality assessment

The implementation successfully balances mathematical rigor, computational efficiency, and ease of use, making advanced Bayesian inference accessible while maintaining theoretical correctness throughout the entire sampling process.
