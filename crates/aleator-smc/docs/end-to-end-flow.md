# Detailed End-to-End SMC Inference Flow

## Overview

This document provides an exhaustive, step-by-step trace through the entire SMC (Sequential Monte Carlo) inference pipeline, from initial user API call to final posterior samples, with exact function calls and data transformations.

## Table of Contents

1. [User API Entry Point](#1-user-api-entry-point)
2. [SMC Initialization Phase](#2-smc-initialization-phase)
3. [Particle Initialization](#3-particle-initialization)
4. [Sequential Processing Loop](#4-sequential-processing-loop)
5. [Weight Update Mechanism](#5-weight-update-mechanism)
6. [Resampling Decision and Execution](#6-resampling-decision-and-execution)
7. [Result Collection and Diagnostics](#7-result-collection-and-diagnostics)

## 1. User API Entry Point

### User Code Example

```rust
// User defines a state-space model
let model = |ctx: &mut SMCContext, obs: &f64, prev_state: Option<&f64>, t: usize| -> Result<f64, _> {
    let state = if t == 0 {
        ctx.sample(auto(), &normal(0.0, 1.0))?  // Initial state
    } else {
        let prev = prev_state.unwrap();
        ctx.sample(auto(), &normal(prev, 0.1))?  // State transition
    };
    ctx.observe(auto(), &normal(state, 0.5), *obs)?;  // Observation model
    Ok(state)
};

// Configure SMC
let config = SMCConfig::new(1000)
    .resampling_threshold(0.5)
    .seed(42);

// Run inference
let smc = SMC::new();
let result = smc.run(model, &observations, config)?;
```

### Initial Call Flow

```mermaid
graph TD
    A[User Code] -->|"smc.run(model, observations, config)"| B[SMC::run]
    B --> C[Validate Configuration]
    C --> D[Initialize Particles]
    D --> E[Sequential Processing Loop]
    E --> F[Collect Results]
    F --> G[Return SMCResult]
```

## 2. SMC Initialization Phase

### SMC::run Implementation

```rust
// algorithm.rs:87-249
pub fn run<F, T, O>(
    &self,
    program: F,
    observations: &[O],
    config: &SMCConfig
) -> Result<SMCResult<T>, SMCError>
```

```mermaid
sequenceDiagram
    participant U as User
    participant SMC as SMC
    participant CFG as Config
    participant PS as ParticleSet
    participant RNG as RNG

    U->>SMC: run(model, observations, config)
    SMC->>CFG: validate()
    CFG-->>SMC: Ok(()) or Err

    SMC->>SMC: Initialize diagnostics
    Note over SMC: log_marginal_likelihood = 0.0
    Note over SMC: resampling_times = Vec::new()
    Note over SMC: effective_sample_sizes = Vec::new()

    SMC->>PS: ParticleSet::with_capacity(n_particles)
    PS-->>SMC: Empty particle set

    SMC->>RNG: new_rng_seeded(seed)
    RNG-->>SMC: Initialized RNG

    alt Store Genealogy
        SMC->>SMC: AncestorTracker::new(n_particles)
    end

    SMC->>SMC: Enter observation loop
```

## 3. Particle Initialization

### First Observation Processing (t=0)

```rust
// algorithm.rs:142-154
if t == 0 {
    Self::initialize_particles(
        &mut particles,
        &program,
        observation,
        0,
        n_particles,
        &mut rng,
        config.parallel_execution,
        num_threads,
    )?;
}
```

```mermaid
graph TB
    subgraph "Parallel Initialization"
        A[initialize_particles] --> B{Parallel?}
        B -->|Yes| C[Thread-based Parallel]
        B -->|No| D[Sequential]

        C --> E[Calculate chunk_size]
        E --> F[Generate thread seeds]
        F --> G[thread::scope]

        subgraph "Thread Execution"
            G --> H1[Thread 1: particles 0-249]
            G --> H2[Thread 2: particles 250-499]
            G --> H3[Thread 3: particles 500-749]
            G --> H4[Thread 4: particles 750-999]
        end

        H1 --> I[Join threads]
        H2 --> I
        H3 --> I
        H4 --> I

        D --> J[Sequential loop]
        J --> K[Create particles one by one]
    end
```

### Detailed Particle Creation

```mermaid
sequenceDiagram
    participant T as Thread
    participant CTX as SMCContext
    participant MOD as Model
    participant P as Particle

    loop For each particle in chunk
        T->>CTX: SMCContext::with_seed(particle_seed)
        T->>MOD: program(&mut ctx, observation, None, 0)

        activate MOD
        MOD->>CTX: sample(auto(), &normal(0.0, 1.0))
        Note over CTX: Not in replay mode
        CTX->>CTX: distribution.sample(&mut rng)
        CTX->>CTX: Store in trace
        CTX-->>MOD: Ok(value)

        MOD->>CTX: observe(auto(), &normal(state, 0.5), obs)
        CTX->>CTX: distribution.log_prob(obs)
        CTX->>CTX: obs_log_lik += log_prob
        CTX-->>MOD: Ok(())

        MOD-->>T: Ok(state_value)
        deactivate MOD

        T->>CTX: observation_log_likelihood()
        CTX-->>T: obs_log_lik

        T->>P: Create Particle {
        Note over P: trace: ctx.clone_trace()
        Note over P: log_weight: obs_log_lik
        Note over P: value: state_value
        T->>T: particles.push(particle)
    end
```

## 4. Sequential Processing Loop

### Main SMC Loop

```mermaid
stateDiagram-v2
    [*] --> ProcessObservation

    ProcessObservation --> CheckTime: For each t in 0..n_obs

    CheckTime --> Initialize: t == 0
    CheckTime --> Advance: t > 0

    Initialize --> NormalizeWeights
    Advance --> AdvanceParticles

    AdvanceParticles --> NormalizeWeights

    NormalizeWeights --> UpdateMarginalLikelihood
    UpdateMarginalLikelihood --> ComputeESS
    ComputeESS --> CheckResampling

    CheckResampling --> Resample: ESS < threshold * N
    CheckResampling --> Continue: ESS >= threshold * N

    Resample --> UpdateAncestry
    UpdateAncestry --> CheckProgress
    Continue --> CheckProgress

    CheckProgress --> NextObservation: Continue
    CheckProgress --> EarlyStop: Callback returns false

    NextObservation --> ProcessObservation
    EarlyStop --> CollectResults

    CollectResults --> [*]
```

### 4.1 Particle Advancement (t > 0)

```rust
// algorithm.rs:155-164
else {
    Self::advance_particles(
        &mut particles,
        &program,
        observation,
        t,
        config.parallel_execution,
        num_threads,
    )?;
}
```

```mermaid
sequenceDiagram
    participant SMC as SMC
    participant PS as ParticleSet
    participant CTX as SMCContext
    participant MOD as Model

    SMC->>PS: Get particle i
    PS-->>SMC: Particle { trace, value, log_weight }

    SMC->>CTX: SMCContext::new()
    SMC->>CTX: set_replay_trace(particle.trace)
    Note over CTX: Replay mode activated

    SMC->>MOD: program(&mut ctx, obs, Some(&prev_value), t)

    activate MOD
    MOD->>CTX: sample(auto(), &normal(prev, 0.1))
    Note over CTX: Replay mode - use stored value
    CTX->>CTX: replay_trace.get(address)
    CTX-->>MOD: Ok(stored_value)

    MOD->>CTX: sample(auto(), &normal(state, 0.1))
    Note over CTX: New sample - not in replay
    CTX->>CTX: distribution.sample(&mut rng)
    CTX->>CTX: Add to trace
    CTX-->>MOD: Ok(new_value)

    MOD->>CTX: observe(auto(), &normal(state, 0.5), obs)
    CTX->>CTX: distribution.log_prob(obs)
    CTX->>CTX: obs_log_lik += log_prob
    CTX-->>MOD: Ok(())

    MOD-->>SMC: Ok(new_state)
    deactivate MOD

    SMC->>CTX: observation_log_likelihood()
    CTX-->>SMC: obs_log_lik

    SMC->>PS: Update particle
    Note over PS: log_weight += obs_log_lik
    Note over PS: value = new_state
    Note over PS: trace = ctx.clone_trace()
```

## 5. Weight Update Mechanism

### 5.1 Weight Normalization

```rust
// algorithm.rs:167-183
let log_increment = normalize_log_weights(particles.weights_mut());

if t == 0 {
    let n_particles_f64 = n_particles as f64;
    let ml_increment = log_increment - n_particles_f64.ln();
    log_marginal_likelihood += ml_increment;
} else {
    log_marginal_likelihood += log_increment;
}
```

```mermaid
graph LR
    subgraph "normalize_log_weights (weights.rs:41-78)"
        A[Log weights array] --> B[Find max_weight]
        B --> C{max finite?}
        C -->|No| D[Assign uniform]
        C -->|Yes| E[Compute log-sum-exp]

        E --> F["sum = Σ exp(w - max)"]
        F --> G["log_sum = max + ln(sum)"]
        G --> H[Normalize in-place]
        H --> I["w[i] -= log_sum"]

        D --> J[Return -∞]
        I --> K[Return log_sum]
    end
```

### 5.2 ESS Calculation

```mermaid
graph TD
    subgraph "effective_sample_size (weights.rs:102-144)"
        A[Normalized log weights] --> B[Compute 2*log_weights]
        B --> C[Find max_doubled]
        C --> D{max finite?}

        D -->|No| E[Return N]
        D -->|Yes| F["sum = Σ exp(2w - max)"]

        F --> G["log_sum_sq = max + ln(sum)"]
        G --> H["ESS = exp(-log_sum_sq)"]
        H --> I[Return ESS]
    end
```

## 6. Resampling Decision and Execution

### 6.1 Resampling Decision

```rust
// algorithm.rs:192-215
let resampled = if should_resample(particles.weights(), config.resampling_threshold) {
    trace!("Resampling at step {} (ESS = {:.1})", t, ess);

    let strategy = config.resampling_strategy.strategy();
    let indices = strategy.resample(
        &particles.weights().iter().map(|&lw| lw.exp()).collect::<Vec<_>>(),
        &mut rng,
    );

    if let Some(ref mut tracker) = ancestry {
        tracker.record_resampling(&indices)?;
    }

    Self::resample_particles(&mut particles, &indices);
    resampling_times.push(t);
    true
} else {
    false
};
```

```mermaid
graph TB
    subgraph "Resampling Decision"
        A[Calculate ESS] --> B{ESS < threshold * N?}
        B -->|Yes| C[Select Strategy]
        B -->|No| D[Skip resampling]

        C --> E{Strategy Type}
        E -->|Systematic| F[SystematicResampling]
        E -->|Stratified| G[StratifiedResampling]
        E -->|Multinomial| H[MultinomialResampling]
        E -->|Residual| I[ResidualResampling]

        F --> J[Generate indices]
        G --> J
        H --> J
        I --> J

        J --> K[Resample particles]
        K --> L[Reset weights to uniform]
        L --> M[Record ancestry]
    end
```

### 6.2 Systematic Resampling Algorithm

```mermaid
sequenceDiagram
    participant R as Resampler
    participant RNG as RNG
    participant W as Weights
    participant I as Indices

    R->>RNG: Generate U ~ Uniform(0, 1/N)
    RNG-->>R: u = 0.0003

    R->>R: cumsum = 0, i = 0

    loop j = 0 to N-1
        R->>R: target = u + j/N
        Note over R: target = 0.0003 + j/1000

        loop while cumsum < target
            R->>W: weights[i]
            W-->>R: w_i
            R->>R: cumsum += w_i
            R->>R: i++
        end

        R->>I: indices.push(i-1)
    end

    R-->>R: Return indices
```

### 6.3 Particle Resampling

```mermaid
graph LR
    subgraph "resample_particles"
        A[Original particles] --> B[Indices array]
        B --> C[Create new particles]

        C --> D["new[j] = old[indices[j]]"]
        D --> E[Clone selected particles]
        E --> F[Reset log_weight = 0]
        F --> G[Replace particle set]
    end
```

## 7. Result Collection and Diagnostics

### 7.1 Final Processing

```rust
// algorithm.rs:231-248
let final_particles = (0..particles.len())
    .filter_map(|i| particles.get(i))
    .collect();

let elapsed_seconds = start_time.elapsed().as_secs_f64();

Ok(SMCResult {
    particles: final_particles,
    log_marginal_likelihood,
    resampling_times,
    effective_sample_sizes,
    ancestry,
    elapsed_seconds,
    num_observations: n_obs,
})
```

```mermaid
sequenceDiagram
    participant SMC as SMC
    participant PS as ParticleSet
    participant RES as SMCResult

    Note over SMC: All observations processed

    SMC->>PS: Extract final particles
    PS-->>SMC: Vec<Particle<T>>

    SMC->>SMC: Calculate elapsed time

    SMC->>RES: Create SMCResult
    Note over RES: particles: Vec<Particle<T>>
    Note over RES: log_marginal_likelihood: f64
    Note over RES: resampling_times: Vec<usize>
    Note over RES: effective_sample_sizes: Vec<f64>
    Note over RES: ancestry: Option<AncestorTracker>
    Note over RES: elapsed_seconds: f64
    Note over RES: num_observations: usize

    SMC-->>User: SMCResult
```

### 7.2 Result Methods

```mermaid
graph TD
    subgraph "SMCResult Methods"
        A[SMCResult] --> B[mean()]
        A --> C[variance()]
        A --> D[final_ess()]
        A --> E[weights()]
        A --> F[values()]

        B --> G["Σ w_i * x_i"]
        C --> H["Σ w_i * (x_i - μ)²"]
        D --> I["ESS of final weights"]
        E --> J["Vec of final weights"]
        F --> K["Vec of particle values"]
    end
```

## Complete Function Call Hierarchy

```mermaid
graph TD
    A["User: smc.run(model, observations, config)"]
    A --> B["SMC::run()"]

    B --> C["config.validate()"]
    B --> D["ParticleSet::with_capacity()"]
    B --> E["new_rng_seeded()"]

    B --> F["For t in 0..n_obs"]

    F --> G{t == 0?}
    G -->|Yes| H["initialize_particles()"]
    G -->|No| I["advance_particles()"]

    H --> J["thread::scope() [if parallel]"]
    J --> K["SMCContext::with_seed()"]
    K --> L["program(&mut ctx, obs, None, 0)"]
    L --> M["ctx.sample()"]
    L --> N["ctx.observe()"]

    I --> O["For each particle"]
    O --> P["SMCContext::new()"]
    O --> Q["set_replay_trace()"]
    O --> R["program(&mut ctx, obs, Some(prev), t)"]

    F --> S["normalize_log_weights()"]
    S --> T["log-sum-exp calculation"]

    F --> U["effective_sample_size()"]
    U --> V["ESS = 1/Σw²"]

    F --> W["should_resample()"]
    W --> X{ESS < threshold?}
    X -->|Yes| Y["strategy.resample()"]
    Y --> Z["resample_particles()"]

    F --> AA["Update marginal likelihood"]

    B --> AB["Extract final particles"]
    B --> AC["Create SMCResult"]
    AC --> AD["Return to user"]
```

## Memory and Performance Flow

### Memory Allocation Timeline

```mermaid
gantt
    title Memory Allocation During SMC
    dateFormat X
    axisFormat %s

    section Initialization
    ParticleSet allocation      :0, 1
    Trace arena creation        :1, 2
    Thread seed generation      :2, 3

    section Observation 0
    Particle creation (parallel):3, 4
    Weight normalization        :4, 5
    ESS calculation            :5, 6

    section Observations 1-T
    Particle advancement       :6, 100
    In-place weight updates    :6, 100
    Periodic resampling        :20, 21
    Periodic resampling        :50, 51
    Periodic resampling        :80, 81

    section Finalization
    Result collection          :100, 101
    Diagnostic computation     :101, 102
```

### Cache Utilization Pattern

```mermaid
graph LR
    subgraph "L1 Cache (32KB)"
        A[Current particle]
        B[RNG state]
        C[Current weights]
        D[Local variables]
    end

    subgraph "L2 Cache (256KB)"
        E[Particle chunk]
        F[Weight array segment]
        G[Trace data]
    end

    subgraph "RAM"
        H[Full particle set]
        I[Complete traces]
        J[Observation array]
        K[Result storage]
    end

    A -.->|Hot path| B
    B -.->|Every sample| C
    C -.->|Weight update| D

    E -.->|Chunk processing| F
    F -.->|Normalization| G

    H -.->|Resampling only| I
    J -.->|Sequential access| K
```

## SMCContext State Machine

```mermaid
stateDiagram-v2
    [*] --> Created: new() or with_seed()

    Created --> Sampling: sample() called
    Sampling --> Sampling: More samples
    Sampling --> Observing: observe() called

    Observing --> Sampling: sample() called
    Observing --> Observing: More observations

    Created --> ReplayMode: set_replay_trace()
    ReplayMode --> ReplaySampling: sample() with replay
    ReplaySampling --> NewSampling: sample() not in replay

    ReplaySampling --> ReplayObserving: observe()
    NewSampling --> Observing: observe()

    ReplayObserving --> Complete: Model returns
    Observing --> Complete: Model returns

    Complete --> Cleared: clear() called
    Cleared --> Created
```

## Trace Management Flow

```mermaid
graph TB
    subgraph "SMCTrace Operations"
        A[Empty trace] --> B[Add sample site]
        B --> C[Store value + log_prob]
        C --> D[Update total_log_prob]

        D --> E{Observation?}
        E -->|Yes| F[Add to obs_log_prob]
        E -->|No| G[Store in sites]

        G --> H[Consolidate for cloning]
        H --> I[O(1) clone operation]

        I --> J[Replay mode]
        J --> K[Get values by address]
        K --> L[Generate new values if needed]
    end
```

## Parallel Execution Architecture

```mermaid
graph TB
    subgraph "Thread Pool Execution"
        A[Main thread] --> B[Calculate chunks]
        B --> C[Spawn threads]

        C --> D1[Thread 1]
        C --> D2[Thread 2]
        C --> D3[Thread 3]
        C --> D4[Thread 4]

        subgraph "Thread 1 Work"
            D1 --> E1[RNG with seed_1]
            E1 --> F1[Process particles 0-249]
            F1 --> G1[Local results vector]
        end

        subgraph "Thread 2 Work"
            D2 --> E2[RNG with seed_2]
            E2 --> F2[Process particles 250-499]
            F2 --> G2[Local results vector]
        end

        G1 --> H[Join threads]
        G2 --> H
        D3 --> H
        D4 --> H

        H --> I[Merge results]
        I --> J[Handle errors]
    end
```

## Error Propagation Flow

```mermaid
graph TD
    subgraph "Error Handling Chain"
        A[Model error] --> B{Error type}
        B -->|ContextError| C[Propagate up]
        B -->|Sample error| D[Log and skip]
        B -->|Observe error| E[Mark particle invalid]

        C --> F[Accumulate errors]
        D --> F
        E --> F

        F --> G{Error rate}
        G -->|">10%"| H[Fail fast]
        G -->|"<10%"| I[Continue with valid]

        H --> J[Return SMCError]
        I --> K{Enough particles?}
        K -->|No| J
        K -->|Yes| L[Continue processing]
    end
```

## Conclusion

This complete trace shows how:

1. **User API** provides a simple interface for complex sequential inference
2. **Particle initialization** happens in parallel with independent RNGs
3. **Sequential processing** maintains proper weight updates through observations
4. **Weight normalization** uses numerically stable log-space arithmetic
5. **Resampling** prevents particle degeneracy adaptively
6. **Result collection** provides comprehensive diagnostics

The entire pipeline maintains theoretical correctness while achieving high performance through:

- Parallel particle processing
- In-place weight updates
- Efficient trace management with arena allocation
- Cache-friendly sequential access patterns
- Numerically stable log-space computations
