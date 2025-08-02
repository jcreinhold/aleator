# Production Deployment Guide

This guide covers best practices for deploying Aleator in production systems.

## Integration Patterns

### 1. Embedded in Services

The most common pattern - run Aleator directly in your service:

```rust
use aleator::prelude::*;
use axum::{extract::State, Json};
use std::sync::Arc;

#[derive(Clone)]
struct AppState {
    retry_threshold: f64,
}

async fn should_retry_endpoint(
    State(state): State<Arc<AppState>>,
    Json(history): Json<RetryHistory>,
) -> Json<RetryDecision> {
    let mut rng = new_rng();

    let success_rate = beta(
        history.successes as f64 + 1.0,
        history.failures as f64 + 1.0,
    );

    let estimate = success_rate.sample(&mut rng);

    Json(RetryDecision {
        should_retry: estimate > state.retry_threshold,
        confidence: estimate,
    })
}
```

### 2. Sidecar Pattern

Run Aleator as a separate service for isolation:

```rust
// Dedicated inference service
use aleator::prelude::*;
use tonic::{transport::Server, Request, Response, Status};

#[tonic::async_trait]
impl InferenceService for MyInferenceService {
    async fn analyze_metrics(
        &self,
        request: Request<MetricsRequest>,
    ) -> Result<Response<AnomalyResponse>, Status> {
        let metrics = request.into_inner().values;

        // Run anomaly detection
        let anomalies = detect_anomalies(&metrics);

        Ok(Response::new(AnomalyResponse { anomalies }))
    }
}
```

### 3. Batch Processing

For analyzing historical data:

```rust
use aleator::metropolis_hastings::{MCMCConfig, MetropolisHastings};
use rayon::prelude::*;

fn batch_analyze(datasets: Vec<Dataset>) -> Vec<AnalysisResult> {
    datasets
        .par_iter()
        .map(|data| {
            let config = MCMCConfig::new().with_chains(4).with_samples(1000);

            let sampler = MetropolisHastings::new(model_for_data(data), config).unwrap();

            sampler.run().unwrap()
        })
        .collect()
}
```

## Performance Optimization

### 1. Reuse RNG Instances

```rust
use std::cell::RefCell;

thread_local! {
    static RNG: RefCell<fastrand::Rng> = RefCell::new(new_rng());
}

fn sample_with_cached_rng() -> f64 {
    RNG.with(|rng| {
        let dist = normal(0.0, 1.0);
        dist.sample(&mut *rng.borrow_mut())
    })
}
```

### 2. Precompute Distributions

```rust
use once_cell::sync::Lazy;

static RETRY_PRIOR: Lazy<Beta> = Lazy::new(|| beta(2.0, 2.0));

fn quick_retry_check(successes: u32, failures: u32) -> bool {
    let mut rng = new_rng();

    // Update with data
    let posterior = beta(
        RETRY_PRIOR.alpha() + successes as f64,
        RETRY_PRIOR.beta() + failures as f64,
    );

    posterior.sample(&mut rng) > 0.3
}
```

### 3. Use Context Pooling for MCMC

```rust
use object_pool::{Pool, Reusable};

type ContextPool = Pool<MCMCContext>;

fn run_inference_pooled(
    pool: &ContextPool,
    model: impl Fn(&mut MCMCContext) -> Result<(), ContextError>,
) -> Result<f64, ContextError> {
    let mut ctx = pool.pull(MCMCContext::new);
    model(&mut ctx)?;
    Ok(ctx.log_prob())
}
```

## Monitoring and Observability

### 1. Metrics Integration

```rust
use metrics::{counter, gauge, histogram};

fn instrumented_inference() {
    let start = std::time::Instant::now();
    counter!("aleator.inference.started", 1);

    let result = run_inference();

    histogram!("aleator.inference.duration", start.elapsed());

    if let Ok(res) = result {
        gauge!("aleator.inference.rhat", res.rhat("param"));
        counter!("aleator.inference.success", 1);
    } else {
        counter!("aleator.inference.failed", 1);
    }
}
```

### 2. Structured Logging

```rust
use tracing::{info, instrument, warn};

#[instrument(skip(data))]
fn analyze_with_logging(data: &[f64]) -> Result<Analysis, Error> {
    info!(data_points = data.len(), "Starting analysis");

    let result = perform_analysis(data)?;

    if result.rhat > 1.01 {
        warn!(
            rhat = result.rhat,
            "Convergence warning: R-hat above threshold"
        );
    }

    info!(mean = result.mean, std = result.std, "Analysis complete");

    Ok(result)
}
```

### 3. Health Checks

```rust
async fn health_check() -> impl IntoResponse {
    // Quick inference to verify system is working
    let test_result = tokio::task::spawn_blocking(|| {
        let mut rng = new_rng();
        let dist = normal(0.0, 1.0);
        dist.sample(&mut rng)
    })
    .await;

    match test_result {
        Ok(_) => (StatusCode::OK, "healthy"),
        Err(_) => (StatusCode::SERVICE_UNAVAILABLE, "unhealthy"),
    }
}
```

## Error Handling

### 1. Graceful Degradation

```rust
fn analyze_with_fallback(data: &[f64]) -> Decision {
    // Try probabilistic analysis
    match run_full_analysis(data) {
        Ok(result) => Decision::from_posterior(result),
        Err(e) => {
            warn!("Falling back to simple heuristic: {}", e);
            // Fall back to simple statistics
            Decision::from_heuristic(data)
        }
    }
}
```

### 2. Circuit Breaking

```rust
use circuit_breaker::{CircuitBreaker, Config};

struct InferenceCircuit {
    breaker: CircuitBreaker,
}

impl InferenceCircuit {
    fn analyze(&self, data: &[f64]) -> Result<Analysis, Error> {
        self.breaker.call(|| {
            // This will be circuit-broken if it fails too often
            expensive_mcmc_analysis(data)
        })
    }
}
```

## Configuration Management

### 1. Environment-Based Config

```toml
# config/production.toml
[inference]
mcmc_chains = 4
mcmc_samples = 10000
mcmc_warmup = 1000
retry_threshold = 0.3

[performance]
inference_timeout_ms = 5000
max_parallel_inferences = 100
```

```rust
use config::{Config, Environment, File};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Settings {
    inference: InferenceConfig,
    performance: PerformanceConfig,
}

impl Settings {
    fn new() -> Result<Self, config::ConfigError> {
        Config::builder()
            .add_source(File::with_name("config/default"))
            .add_source(File::with_name(&format!(
                "config/{}",
                std::env::var("RUN_ENV").unwrap_or_else(|_| "development".into())
            )))
            .add_source(Environment::with_prefix("ALEATOR"))
            .build()?
            .try_deserialize()
    }
}
```

## Resource Management

### 1. Memory Limits

```rust
// Limit chain storage for long-running services
let config = MCMCConfig::new()
    .with_chains(4)
    .with_samples(1000)
    .with_thin(10);  // Keep every 10th sample
```

### 2. CPU Limits

```rust
// Control parallelism
use rayon::ThreadPoolBuilder;

fn init_inference_pool() {
    ThreadPoolBuilder::new()
        .num_threads(4) // Limit to 4 cores
        .thread_name(|i| format!("aleator-{}", i))
        .build_global()
        .unwrap();
}
```

## Production Checklist

- [ ] Set up monitoring and alerting
- [ ] Configure resource limits
- [ ] Implement health checks
- [ ] Add circuit breakers for expensive operations
- [ ] Set up structured logging
- [ ] Configure graceful shutdown
- [ ] Add performance benchmarks
- [ ] Document inference thresholds
- [ ] Set up A/B testing for model changes
- [ ] Plan for model updates without downtime
