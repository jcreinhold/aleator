# Aleator Examples

This directory contains two types of examples for the Aleator probabilistic programming library:

## Tutorial Examples

These examples follow a progressive learning path for understanding Aleator:

### 1. `tutorial_01_basic_usage.rs`

Introduction to basic Aleator usage with the prelude module. Covers:

- Creating distributions
- Basic sampling and observation
- Running simple inference
- Error handling patterns

### 2. `tutorial_02_auto_addressing.rs`

Demonstrates the zero-cost auto-addressing feature:

- Using `auto()` for compile-time unique addresses
- Performance comparison with string addresses
- Best practices for addressing in loops

### 3. `tutorial_03_observe_many.rs`

Optimization for many similar observations:

- Linear regression with hundreds of data points
- Hierarchical models with bulk observations
- Performance benefits of `observe_many`

### 4. `tutorial_04_adaptive_mcmc.rs`

Advanced MCMC techniques through composition:

- Implementing adaptive sampling with convergence diagnostics
- Using R̂ and ESS for chain monitoring
- "Composition over complexity" design philosophy

### 5. `tutorial_05_memory_optimization.rs`

Memory usage analysis and optimization:

- Trace optimization benefits
- Memory profiling techniques
- Performance benchmarking

## Engineering Examples

Real-world applications demonstrating practical use cases:

### `ab_testing.rs`

Bayesian A/B test analysis using Beta-Binomial conjugacy. Shows how to:

- Model conversion rates
- Calculate posterior probabilities
- Make decisions with uncertainty quantification

### `anomaly_detection.rs`

Production metrics anomaly detection with multiple approaches:

- Z-score based detection
- Probabilistic modeling with adaptive thresholds
- Real-time monitoring patterns

### `retry_strategy.rs`

Intelligent retry decisions using expected value calculations:

- Modeling network reliability
- Cost-benefit analysis of retries
- Adaptive retry policies

### `sensor_calibration.rs`

Sensor drift and calibration modeling:

- Hidden state estimation
- Measurement uncertainty
- Calibration scheduling

### `service_reliability.rs`

Circuit breakers and SLA calculations:

- Health score modeling
- Failure prediction
- SLA compliance estimation

### `hardware_aware_race_detection.rs`

Advanced SMC example integrating hardware performance counters:

- Race condition detection
- Hardware-aware performance analysis
- Streaming inference

## Running Examples

```bash
# Run a specific tutorial
cargo run --example tutorial_01_basic_usage

# Run an engineering example
cargo run --example ab_testing

# Run with release optimizations
cargo run --release --example anomaly_detection
```

## Learning Path

1. Start with tutorials 1-3 for basic concepts
2. Move to tutorial 4-5 for advanced techniques
3. Explore engineering examples for real-world patterns
