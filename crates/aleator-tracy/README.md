# aleator-tracy

Nanosecond-precision profiling for probabilistic programming workloads.

## What This Crate Provides

This crate integrates Tracy profiler for measuring ultra-fast operations in Aleator. Traditional sampling profilers miss operations that complete in 6-20ns. Tracy's frame-based profiling with ~2.25ns overhead captures these hot paths accurately.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-tracy = "0.1"

# Enable tracy profiling
[features]
tracy = ["aleator-tracy/tracy", "tracy-client"]
```

Profile your code:

```rust
use aleator_tracy::{profile_zone, profile_frame};

// Profile a block
let result = profile_zone!("mcmc_step", {
    sampler.step(&mut context)
});

// Mark iteration boundaries
for i in 0..n_iterations {
    let sample = profile_zone!("sample", {
        model.sample(&mut rng)
    });

    profile_frame!();  // Mark frame boundary
}
```

## Profiling Macros

### Zone Profiling

Instrument code blocks:

```rust
// Basic zone
let value = profile_zone!("computation", {
    expensive_calculation()
});

// Manual lifetime control
let _zone = zone_guard!("long_operation");
do_work();
drop(_zone);  // Explicit end

// Conditional profiling (reduce overhead)
profile_zone_if!(i % 100 == 0, "sampled_iteration", {
    process_iteration(i)
});
```

### Frame Marks

Track iteration timing:

```rust
// Mark MCMC iterations
for iteration in 0..n_iter {
    mcmc_step();
    profile_frame!();  // Tracy tracks frame time
}

// Named frames (for multiple chains)
profile_frame!("chain_0");
```

### Value Plotting

Track metrics over time:

```rust
// Plot acceptance rate
profile_plot!("acceptance_rate", accept_rate);

// Plot log probability
profile_plot!("log_prob", current_log_p);

// Plot ESS
profile_plot!("ess", effective_sample_size);
```

### Thread Naming

Identify threads in the profiler:

```rust
// Name MCMC chains
profile_thread_name!("mcmc_chain_0");

// Name worker threads
profile_thread_name!("particle_worker_2");
```

## What to Profile

### Ultra-Fast Operations (6-20ns)

These need Tracy to measure accurately:

```rust
// Delta trace updates (~8ns)
let log_p = profile_zone!("delta_update", {
    trace.apply_delta(&delta)
});

// Address interning (~5ns)
let addr = profile_zone!("intern_address", {
    intern_string("param_name")
});

// Distribution sampling (~3-15ns)
let sample = profile_zone!("sample_normal", {
    normal(0.0, 1.0).sample(&mut rng)
});
```

### Algorithm Hot Paths

Critical sections in inference:

```rust
impl MCMCSampler {
    fn step(&mut self) -> Sample {
        // Proposal generation
        let proposal = profile_zone!("generate_proposal", {
            self.propose_next()
        });

        // Metropolis-Hastings ratio
        let ratio = profile_zone!("compute_ratio", {
            self.compute_acceptance_ratio(&proposal)
        });

        // Accept/reject decision
        profile_zone!("accept_reject", {
            if ratio.ln() > uniform.sample(&mut self.rng).ln() {
                self.accept(proposal)
            }
        })
    }
}
```

### Memory Operations

Track allocation patterns:

```rust
// Workspace acquisition
let workspace = profile_zone!("acquire_workspace", {
    Workspace::acquire(dim)
});

// Trace cloning
let new_trace = profile_zone!("clone_trace", {
    current_trace.clone()
});
```

## Tracy GUI

### Setup

1. Download Tracy from [github.com/wolfpld/tracy](https://github.com/wolfpld/tracy)
2. Build with tracy feature: `cargo build --features tracy`
3. Start Tracy GUI
4. Run your program - it connects automatically

### Views

- **Timeline**: See zones and their duration
- **Statistics**: Aggregate zone timings
- **Plots**: Track metrics over time
- **Frame Time**: Iteration performance

## Performance Impact

Tracy overhead is minimal:

- Zone creation: ~2.25ns
- Frame mark: ~1ns
- Plot point: ~3ns
- Disabled (no feature): 0ns (compiled out)

Compare to operation costs:

- Address interning: 5ns (tracy adds 45% overhead)
- Normal sampling: 3ns (tracy adds 75% overhead)
- MCMC step: 500ns (tracy adds 0.4% overhead)

⚠️ **Note**: Profile in release mode with optimizations for accurate timings.

## Profiling Patterns

### Selective Profiling

Reduce overhead in tight loops:

```rust
// Profile every 100th iteration
for i in 0..1_000_000 {
    profile_zone_if!(i % 100 == 0, "iteration", {
        process(i)
    });
}
```

### Hierarchical Zones

Nest zones for call stack visualization:

```rust
let result = profile_zone!("inference", {
    let samples = profile_zone!("sampling", {
        let mut samples = Vec::new();
        for _ in 0..n {
            let s = profile_zone!("single_sample", {
                sampler.sample()
            });
            samples.push(s);
        }
        samples
    });

    profile_zone!("diagnostics", {
        compute_diagnostics(&samples)
    })
});
```

### Algorithm Comparison

Profile different implementations:

```rust
// Compare samplers
let mh_sample = profile_zone!("metropolis_hastings", {
    mh_sampler.sample()
});

let nuts_sample = profile_zone!("nuts", {
    nuts_sampler.sample()
});

let smc_sample = profile_zone!("smc", {
    smc_sampler.sample()
});
```

## Why Tracy?

### Nanosecond Precision

Standard profilers sample every ~10ms, missing fast operations entirely. Tracy instruments exact boundaries with minimal overhead.

### Frame-Based Analysis

Tracy understands iteration-based algorithms. Frame marks let you analyze per-iteration performance, find outliers, and track performance over time.

### Zero Allocation

Tracy pre-allocates buffers and uses lock-free queues. No allocation in hot paths means minimal measurement distortion.

### Compile-Time Strings

Zone names are compile-time constants. No string allocation or hashing at runtime.

## Limitations

- Zone names must be string literals (compile-time requirement)
- Plot names must be string literals
- Thread names must be string literals
- No dynamic zone creation

These constraints enable Tracy's low overhead.

## Build Configuration

### Development

```toml
[profile.dev]
opt-level = 2  # Optimize dependencies for better profiling

[features]
tracy = ["dep:tracy-client"]
```

### Release with Profiling

```toml
[profile.release-profile]
inherits = "release"
debug = true  # Keep debug info for tracy
```

Build: `cargo build --profile release-profile --features tracy`

## See Also

- [Tracy Documentation](https://github.com/wolfpld/tracy)
- [aleator-mcmc](../aleator-mcmc) - Profiling MCMC algorithms
- [aleator-autodiff](../aleator-autodiff) - Profiling JIT compilation
