# Detailed End-to-End MCMC Inference Flow

## Overview

This document provides an exhaustive, step-by-step trace through the entire MCMC inference pipeline, from initial user API call to final posterior samples, with exact function calls and data transformations.

## Table of Contents

1. [User API Entry Point](#1-user-api-entry-point)
2. [MCMC Sampler Initialization](#2-mcmc-sampler-initialization)
3. [Chain Execution Strategy](#3-chain-execution-strategy)
4. [Model Initialization Phase](#4-model-initialization-phase)
5. [MCMC Iteration Loop](#5-mcmc-iteration-loop)
6. [Result Collection and Diagnostics](#6-result-collection-and-diagnostics)

## 1. User API Entry Point

### User Code

```rust
// User defines model
let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
    let theta = ctx.sample("theta", &beta(2.0, 2.0))?;
    ctx.observe("obs", &bernoulli(theta), 1.0)?;
    Ok(theta)
};

// Configure MCMC
let mcmc = MetropolisHastings::new(0.1)?;
let config = MCMCConfig::new()
    .chains(4)
    .warmup(1000)
    .samples(2000);

// Run inference
let result = mcmc.sample(model, config)?;
```

### Initial Call Flow

```mermaid
graph TD
    A[User Code] -->|"mcmc.sample(model, config)"| B[MetropolisHastings::sample]
    B --> C{Adaptive Mode?}
    C -->|Yes| D[run_adaptive_chain]
    C -->|No| E[run_random_scan_chain]
    E --> F{Multiple Chains?}
    F -->|Yes| G[thread::scope parallel execution]
    F -->|No| H[Single chain execution]
```

## 2. MCMC Sampler Initialization

### MetropolisHastings::sample Implementation

```rust
// algorithm.rs:1422-1558
fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
where F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync
```

```mermaid
sequenceDiagram
    participant U as User
    participant MH as MetropolisHastings
    participant TC as Thread Controller
    participant CH as Chain Handler
    
    U->>MH: sample(model, config)
    MH->>MH: Calculate total_work
    MH->>MH: Log configuration
    
    alt Adaptive Mode
        MH->>MH: run_adaptive_chain
    else Random Scan Mode
        alt Multiple Chains
            MH->>TC: thread::scope
            loop For each chain
                TC->>CH: spawn(run_random_scan_chain)
            end
            TC->>TC: Join all threads
            TC-->>MH: Vec<ChainResult>
        else Single Chain
            MH->>CH: run_random_scan_chain(0)
            CH-->>MH: ChainResult
        end
    end
    
    MH->>MH: Merge results
    MH->>MH: Compute diagnostics
    MH-->>U: MCMCResult
```

## 3. Chain Execution Strategy

### run_random_scan_chain Function

```rust
// algorithm.rs:416-848
fn run_random_scan_chain<F>(
    program: F,
    config: &MCMCConfig,
    base_step_size: f64,
    chain_id: usize,
    progress: Option<&AtomicUsize>,
) -> Result<ChainResult, InferenceError>
```

```mermaid
graph TB
    subgraph "Chain Initialization"
        A[Create RNG with seed + chain_id] --> B[Calculate capacity hints]
        B --> C[initialize_all_parameters]
        C --> D[Create parameter storage]
    end
    
    subgraph "Main Loop"
        D --> E[For i in 0..total_iterations]
        E --> F{i >= warmup?}
        F -->|Yes| G[Store sample if thinning allows]
        F -->|No| H[Skip storage]
        G --> I[Random parameter selection]
        H --> I
        I --> J[Proposal generation]
        J --> K[Evaluation]
        K --> L{Accept?}
        L -->|Yes| M[Keep new value]
        L -->|No| N[Rollback]
        M --> O[Update progress]
        N --> O
        O --> E
    end
    
    subgraph "Finalization"
        E --> P[Calculate acceptance rate]
        P --> Q[Log statistics]
        Q --> R[Return ChainResult]
    end
```

## 4. Model Initialization Phase

### initialize_all_parameters Function

```rust
// algorithm.rs:863-1028
fn initialize_all_parameters<F>(
    program: &F,
    seed: u64,
    init_method: &InitMethod,
    base_step_size: f64,
    capacity_hint: Option<usize>,
) -> Result<(Vec<ParameterInfo>, ExecutionTrace, usize), InferenceError>
```

```mermaid
sequenceDiagram
    participant MH as MetropolisHastings
    participant CTX as MCMCContext
    participant TR as ExecutionTrace
    participant MOD as Model
    
    MH->>CTX: MCMCContext::with_seed_and_capacity(seed, hint)
    MH->>MOD: program(&mut ctx)
    
    activate MOD
    MOD->>CTX: sample("theta", &beta(2.0, 2.0))
    Note over CTX: First execution (not replay)
    CTX->>CTX: beta.sample(&mut rng) → 0.5
    CTX->>CTX: beta.log_prob(0.5) → -0.288
    CTX->>TR: add(SampleSite{...})
    CTX-->>MOD: Ok(0.5)
    
    MOD->>CTX: observe("obs", &bernoulli(0.5), 1.0)
    CTX->>CTX: bernoulli.log_prob(1.0) → -0.693
    CTX->>TR: add observation to sum
    CTX-->>MOD: Ok(())
    
    MOD-->>MH: Ok(0.5)
    deactivate MOD
    
    MH->>TR: trace.iter().filter(!is_observed)
    TR-->>MH: Vec<SampleSite>
    
    loop For each parameter
        MH->>MH: Create ParameterInfo
        Note over MH: Set step size by distribution type
        Note over MH: Set target acceptance rate
    end
    
    MH-->>MH: (parameters, trace, output_idx)
```

### Context Execution Details

```mermaid
graph LR
    subgraph "MCMCContext::sample"
        A[Check replay_mode] --> B{Mode?}
        B -->|InPlace| C[Use trace pointer]
        B -->|Clone| D[Use replay_trace]
        B -->|None| E[Fresh sample]
        
        C --> F[Get existing value]
        D --> F
        E --> G[distribution.sample]
        
        F --> H[Compute log_prob]
        G --> H
        H --> I[Add to trace]
    end
    
    subgraph "ExecutionTrace::add"
        I --> J{is_observed?}
        J -->|Yes| K[Add to observation_sum]
        J -->|No| L[Store parameter]
        L --> M[Update total_log_prob]
        K --> M
    end
```

## 5. MCMC Iteration Loop

### Detailed Iteration Flow

```mermaid
stateDiagram-v2
    [*] --> SelectParameter
    
    SelectParameter --> GetParameterInfo: uniform(0, n_params)
    
    GetParameterInfo --> CheckDiscrete: get_parameter_mcmc_info()
    
    CheckDiscrete --> ExactSampling: is_discrete_tractable
    CheckDiscrete --> ProposalGeneration: continuous
    
    ExactSampling --> UpdateTrace: sample from exact conditional
    ProposalGeneration --> GenerateProposal: based on distribution
    
    GenerateProposal --> CreateDelta: create_proposal_delta()
    CreateDelta --> EvaluateProposal: evaluate_at_parameter_with_delta()
    
    EvaluateProposal --> ComputeRatio: Calculate MH ratio
    ComputeRatio --> AcceptReject: Draw u ~ Uniform(0,1)
    
    AcceptReject --> Accept: u < accept_prob
    AcceptReject --> Reject: u >= accept_prob
    
    Accept --> UpdateTrace: Keep new value
    Reject --> Rollback: rollback_proposal()
    
    UpdateTrace --> [*]
    Rollback --> [*]
```

### 5.1 Parameter Selection and Retrieval

```rust
// algorithm.rs:580-592
// Randomly select parameter
let param_idx = uniform(0.0, parameters.len() as f64).sample(&mut rng) as usize;
let param = parameters.get_mut(param_idx)?;

// Single optimized lookup
let (current_site, compact_dist, precomputed_delta) = current_trace
    .get_parameter_mcmc_info(&param.address)?;
```

```mermaid
graph TD
    A[Random Selection] --> B[param_idx = uniform(0, n)]
    B --> C[Get parameter at index]
    C --> D[get_parameter_mcmc_info]
    
    subgraph "Optimized Single Lookup"
        D --> E[Linear scan first 32]
        D --> F[Hash lookup if > 32]
        E --> G[Return tuple]
        F --> G
        G --> H["(SampleSite, CompactDistribution, ProposalDelta)"]
    end
```

### 5.2 Proposal Generation

```rust
// algorithm.rs:643-658
let proposal = compact_dist.propose(current_site.value, param.step_size, &mut rng);
```

```mermaid
graph TB
    A[CompactDistribution::propose] --> B{Distribution Type}
    
    B -->|Normal| C["x' = x + N(0, step²)"]
    B -->|Beta| D["logit(x') = logit(x) + N(0, step²)"]
    B -->|Gamma| E["log(x') = log(x) + N(0, step²)"]
    B -->|Bernoulli| F["x' = 1 - x"]
    B -->|Uniform| G["x' = reflect(x + N(0, step²))"]
    
    C --> H[Return proposal]
    D --> I[Transform back: 1/(1+exp(-logit))]
    E --> J[Transform back: exp(log)]
    F --> H
    G --> K[Reflect at boundaries]
    
    I --> H
    J --> H
    K --> H
```

### 5.3 Proposal Evaluation

```rust
// algorithm.rs:1208-1284
fn evaluate_at_parameter_with_delta<F>(
    program: &F,
    parameter_value: f64,
    template_trace: &mut ExecutionTrace,
    delta: ProposalDelta,
) -> Result<(ScalarState, ProposalDelta), InferenceError>
```

```mermaid
sequenceDiagram
    participant MH as MetropolisHastings
    participant TR as ExecutionTrace
    participant CTX as MCMCContext
    participant MOD as Model
    
    MH->>TR: update_value(address, new_value, new_log_prob)
    Note over TR: In-place modification
    
    MH->>TR: reset_total_log_prob()
    
    MH->>CTX: MCMCContext::new()
    MH->>CTX: set_replay_trace_inplace(&mut trace)
    Note over CTX: Sets pointer, no clone!
    
    MH->>MOD: program(&mut ctx)
    activate MOD
    
    MOD->>CTX: sample("theta", &beta(2.0, 2.0))
    Note over CTX: Replay mode - use stored value
    CTX->>TR: get(&address) → new_value
    CTX->>CTX: beta.log_prob(new_value)
    CTX->>TR: update log_prob
    CTX-->>MOD: Ok(new_value)
    
    MOD->>CTX: observe("obs", &bernoulli(new_value), 1.0)
    CTX->>CTX: bernoulli.log_prob(1.0)
    CTX->>TR: Update total_log_prob
    CTX-->>MOD: Ok(())
    
    MOD-->>MH: Ok(new_value)
    deactivate MOD
    
    MH->>CTX: clear_replay_mode()
    MH->>TR: total_log_prob()
    MH-->>MH: (ScalarState, delta)
```

### 5.4 Acceptance Decision

```rust
// algorithm.rs:676-752
let log_jacobian = compact_dist.log_jacobian_adjustment(current_site.value, proposal);
let log_ratio = proposed_state.log_prob - current_log_prob + log_jacobian;
let accept_prob = log_ratio.min(0.0).exp();

let u = uniform(0.0, 1.0).sample(&mut rng);
if u < accept_prob {
    // ACCEPT - trace already updated
    current_log_prob = proposed_state.log_prob;
    param.accepts += 1;
} else {
    // REJECT - rollback
    current_trace.rollback_proposal(&delta)?;
}
```

```mermaid
graph TB
    subgraph "Compute Acceptance Probability"
        A[Get Jacobian adjustment] --> B[Calculate log_ratio]
        B --> C["log_ratio = new_log_prob - old_log_prob + log_jacobian"]
        C --> D["accept_prob = min(1, exp(log_ratio))"]
    end
    
    subgraph "Make Decision"
        D --> E[Draw u ~ Uniform(0,1)]
        E --> F{u < accept_prob?}
        F -->|Yes| G[Accept]
        F -->|No| H[Reject]
    end
    
    subgraph "Update State"
        G --> I[Keep new value in trace]
        I --> J[Update current_log_prob]
        J --> K[Increment accepts counter]
        
        H --> L[rollback_proposal(&delta)]
        L --> M[Restore old_value]
        M --> N[Restore old_log_prob]
        N --> O[Restore old_total_log_prob]
    end
```

### 5.5 Trace Update Operations

```mermaid
graph LR
    subgraph "ExecutionTrace Memory Layout"
        A[SmallVec parameters]
        B[FxHashMap index]
        C[observation_log_prob_sum]
        D[total_log_prob]
    end
    
    subgraph "update_value Operation"
        E[Linear scan ≤32] --> F{Found?}
        F -->|Yes| G[Update in-place]
        F -->|No| H[Hash lookup]
        H --> I[Index into Vec]
        I --> G
        G --> J[Adjust total_log_prob]
    end
    
    subgraph "rollback_proposal Operation"
        K[Use ProposalDelta] --> L[Restore value]
        L --> M[Restore log_prob]
        M --> N[Set exact total]
    end
```

## 6. Result Collection and Diagnostics

### 6.1 Sample Storage During Iterations

```rust
// algorithm.rs:531-577
if i >= config.warmup {
    let post_warmup_iter = i - config.warmup;
    if post_warmup_iter % config.thin == 0 {
        // Store primary output
        samples.push(output_site.value);
        
        // Store all parameters
        for param in &parameters {
            let site = current_trace.get(&param.address)?;
            parameter_samples.get_mut(&param.address)?.push(site.value);
        }
    }
}
```

```mermaid
graph TD
    A[Iteration i] --> B{i >= warmup?}
    B -->|No| C[Continue]
    B -->|Yes| D[Calculate post_warmup_iter]
    D --> E{Thinning check}
    E -->|"iter % thin == 0"| F[Store samples]
    E -->|Skip| C
    
    F --> G[Get output parameter]
    G --> H[samples.push(value)]
    
    F --> I[For each parameter]
    I --> J[Get from trace]
    J --> K[Store in parameter_samples]
    K --> C
```

### 6.2 Chain Result Aggregation

```rust
// algorithm.rs:1559-1672
// Extract from all chains
let chains: Vec<Vec<f64>> = chain_data.iter()
    .map(|(samples, _, _)| samples.clone())
    .collect();

let all_param_samples: Vec<FxHashMap<Address, Vec<f64>>> = chain_data.iter()
    .map(|(_, params, _)| params.clone())
    .collect();

// Compute diagnostics
let diagnostics = if config.compute_diagnostics && chains.len() > 1 {
    ChainDiagnostics::compute(&chains)
} else {
    ChainDiagnostics::default()
};
```

```mermaid
sequenceDiagram
    participant MH as MetropolisHastings
    participant CD as ChainDiagnostics
    participant RES as MCMCResult
    
    Note over MH: All chains complete
    
    MH->>MH: Extract samples from each chain
    MH->>MH: Extract parameter samples
    MH->>MH: Calculate mean acceptance rate
    
    alt Multiple chains
        MH->>CD: compute(&chains)
        CD->>CD: Calculate R-hat
        CD->>CD: Calculate ESS
        CD->>CD: Calculate MCSE
        CD-->>MH: Diagnostics
    else Single chain
        MH->>CD: default()
        CD-->>MH: Empty diagnostics
    end
    
    MH->>RES: Create MCMCResult
    Note over RES: samples: Vec<f64>
    Note over RES: chains: Vec<Vec<f64>>
    Note over RES: parameter_samples: ParameterSamples
    Note over RES: diagnostics: ChainDiagnostics
    
    MH-->>User: MCMCResult
```

### 6.3 Diagnostic Computation

```mermaid
graph TB
    subgraph "R-hat Calculation"
        A[Split each chain in half] --> B[Calculate between-chain variance]
        B --> C[Calculate within-chain variance]
        C --> D["R-hat = sqrt((n-1)/n + B/W)"]
    end
    
    subgraph "ESS Calculation"
        E[Calculate autocorrelation] --> F[Find first negative autocorr]
        F --> G[Sum autocorrelations]
        G --> H["ESS = n / (1 + 2*sum)"]
    end
    
    subgraph "MCSE Calculation"
        I[Calculate batch means] --> J[Calculate batch variance]
        J --> K["MCSE = sqrt(var/n_batches)"]
    end
```

## Complete Function Call Hierarchy

```mermaid
graph TD
    A["User: mcmc.sample(model, config)"]
    A --> B["MetropolisHastings::sample()"]
    
    B --> C{Adaptive?}
    C -->|No| D["run_random_scan_chain()"]
    
    D --> E["initialize_all_parameters()"]
    E --> F["MCMCContext::with_seed_and_capacity()"]
    E --> G["program(&mut ctx) [initial]"]
    G --> H["ctx.sample()"]
    G --> I["ctx.observe()"]
    H --> J["ExecutionTrace::add()"]
    I --> J
    
    D --> K["Main iteration loop"]
    K --> L["uniform() for parameter selection"]
    K --> M["get_parameter_mcmc_info()"]
    K --> N["CompactDistribution::propose()"]
    K --> O["evaluate_at_parameter_with_delta()"]
    
    O --> P["ExecutionTrace::update_value()"]
    O --> Q["MCMCContext::set_replay_trace_inplace()"]
    O --> R["program(&mut ctx) [replay]"]
    R --> S["ctx.sample() [replay mode]"]
    R --> T["ctx.observe() [recompute]"]
    
    K --> U["Accept/Reject decision"]
    U --> V["ExecutionTrace::rollback_proposal()"]
    
    D --> W["Calculate acceptance rate"]
    D --> X["Return ChainResult"]
    
    B --> Y["Merge chain results"]
    B --> Z["ChainDiagnostics::compute()"]
    B --> AA["Create MCMCResult"]
    AA --> AB["Return to user"]
```

## Memory and Performance Flow

### Memory Allocation Timeline

```mermaid
gantt
    title Memory Allocation During MCMC
    dateFormat X
    axisFormat %s
    
    section Initialization
    MCMCContext creation    :0, 1
    ExecutionTrace with capacity :1, 2
    Parameter storage vectors :2, 3
    
    section Warmup Phase
    In-place trace updates :3, 1003
    No sample storage     :3, 1003
    
    section Sampling Phase
    In-place trace updates :1003, 3003
    Sample storage (thinned) :1003, 3003
    Parameter storage      :1003, 3003
    
    section Finalization
    Result aggregation    :3003, 3004
    Diagnostic computation :3004, 3005
```

### Cache Utilization

```mermaid
graph LR
    subgraph "L1 Cache (32KB)"
        A["Parameters (≤32)"]
        B[ProposalDelta]
        C[Current values]
        D[RNG state]
    end
    
    subgraph "L2 Cache (256KB)"
        E[Extended parameters]
        F[Hash map indices]
        G[Observation sum]
    end
    
    subgraph "RAM"
        H[Sample storage]
        I[Multiple chains]
        J[Diagnostic buffers]
    end
    
    A -.->|Hot path| B
    B -.->|Every iteration| C
    C -.->|Proposal| D
    
    E -.->|Rare access| F
    
    H -.->|Post-warmup only| I
    I -.->|End only| J
```

## Conclusion

This complete trace shows how:

1. **User API** calls flow through the MCMC infrastructure
2. **Parallel chains** execute independently with separate RNGs
3. **Model execution** happens twice per parameter update (initial + replay)
4. **Memory efficiency** is achieved through in-place updates
5. **Mathematical correctness** is preserved at every step
6. **Diagnostics** provide convergence assessment

The entire pipeline maintains the Metropolis-Hastings detailed balance condition while achieving high performance through careful optimization of the hot path.