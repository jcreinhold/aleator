# Probabilistic Race Detection Examples

This directory contains examples demonstrating how Sequential Monte Carlo (SMC) can be used for probabilistic race detection in concurrent systems.

## Examples

### probabilistic_race_detection.rs

The main example showing a comprehensive race detection system that models:

- Thread execution as a time series
- Memory access patterns with realistic timing
- System load effects on execution
- Race probability estimation

**Key Features:**

- Models threads accessing shared memory locations
- Incorporates system observations (load, scheduling)
- Tracks race evolution over time
- Provides probabilistic (not binary) race analysis

### probabilistic_race_detection_simple.rs

A simplified version that demonstrates the core SMC concepts without the complexity of full thread simulation.

## Mathematical Model

### State Space

The system state at time t consists of:

- `thread_accesses[i]`: Current memory operation for thread i (if any)
- `race_count`: Cumulative number of detected races
- `time`: Current time step

### Evolution Model

At each time step:

1. Existing operations progress (duration decreases)
2. Completed operations are removed
3. Scheduled threads may start new operations based on:
   - System load (affects probability)
   - Thread-specific parameters
   - Memory access patterns

### Observation Model

System observations include:

- Thread scheduling decisions
- System load metrics

Particles are weighted by how well their execution matches observed system behavior.

### Race Detection

A race occurs when:

- Two or more threads access the same memory location
- At least one access is a write operation
- The accesses overlap in time

## SMC Addressing Challenges

### The Problem

SMC uses trace replay for particle advancement. When a particle advances from time t to t+1:

1. The context replays the trace from time t
2. New samples at t+1 must use addresses that exist in the trace
3. But time-indexed addresses (e.g., "sample_t1_thread0") don't exist at t=0

### Solutions Attempted

1. **Time-indexed addresses**: `format!("sample_t{}_thread{}", time, thread_id)`
   - ❌ Fails during trace replay (addresses don't exist)

2. **Auto addresses**: `ctx.sample(auto(), ...)`
   - ❌ Creates address collisions during replay

3. **Thread-indexed addresses**: `format!("thread_{}_param", thread_id)`
   - ✓ Works but requires careful parameter variation

### Best Practice

For SMC models with sequential dependencies:

- Use consistent addresses across time steps
- Vary behavior through distribution parameters, not addresses
- Keep observation addresses time-specific (they're not replayed)

## Performance Optimization

The example uses several performance optimizations:

1. **Address generation**: String formatting is expensive; use static addresses where possible
2. **State cloning**: Minimize cloning of large state structures
3. **Parallel execution**: Enable SMC parallel particle updates
4. **Distribution choice**: Gamma distribution for timing (more realistic than Poisson)

## Usage

```bash
# Run the main example
cargo run --example probabilistic_race_detection

# Run the simplified version
cargo run --example probabilistic_race_detection_simple
```

## Key Insights

1. **Temporal Analysis**: SMC naturally handles the time evolution of concurrent systems
2. **Probabilistic Results**: Get race likelihood, not just yes/no
3. **System-Aware**: Incorporates realistic system dynamics
4. **Scalable**: Particle count can be adjusted for accuracy vs performance

## Limitations

1. **Synthetic Observations**: Real system integration would require:
   - Performance counter access
   - Scheduler tracing
   - Cache behavior monitoring

2. **Simplified Timing**: Real memory operations have more complex timing:
   - Cache hierarchies
   - NUMA effects
   - Contention at multiple levels

3. **Model Assumptions**: Assumes independent thread scheduling and simplified memory model

## Future Work

- Integration with real concurrent programs via instrumentation
- Incorporation of hardware performance counters
- Automated synchronization recommendations
- Production monitoring integration
