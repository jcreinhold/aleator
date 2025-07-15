//! Factory functions for creating distributions with the default backend.
//!
//! These functions provide a simple API for creating distributions without
//! needing to specify type parameters. They all use `SimpleBackend` by default.

use crate::backend::{ComputationBackend, SimpleBackend};
use crate::distributions::{Bernoulli, Beta, Categorical, Gamma, Normal, Uniform};
use crate::types::{PositiveReal, Probability};

/// Creates a normal (Gaussian) distribution.
///
/// Think of this as the classic "bell curve" - most values cluster around
/// the mean, with fewer appearing as you move away.
///
/// # Examples
///
/// **Response time modeling:**
/// ```
/// use aleator_core::distributions::normal;
///
/// // Service typically responds in 100ms, ±20ms variance
/// let response_time = normal(100.0, 20.0);
/// ```
///
/// **LLM token generation uncertainty:**
/// ```
/// use aleator_core::distributions::normal;
///
/// // Model confidence score: typically 0.8, varies by ±0.1
/// let confidence = normal(0.8, 0.1);
/// ```
///
/// # Mathematical Note
///
/// Notation: 𝒩(μ, σ) where μ is mean, σ is standard deviation
/// - 68% of values fall within μ ± σ
/// - 95% of values fall within μ ± 2σ
///
/// # Panics
///
/// Panics if `std` ≤ 0 or if either parameter is non-finite.
///
/// For a non-panicking version, see [`try_normal`](crate::distributions::try_normal).
#[must_use]
#[allow(clippy::panic)]
pub fn normal(mean: f64, std: f64) -> Normal<SimpleBackend> {
    let std_positive =
        PositiveReal::from_f64(std).unwrap_or_else(|| panic!("Normal distribution requires positive std, got {std}"));
    Normal::new(<SimpleBackend as ComputationBackend>::from_f64(mean), std_positive)
}

/// Creates a uniform distribution over [min, max).
///
/// Every value in the range has equal probability. Useful for modeling
/// complete uncertainty within known bounds.
///
/// # Examples
///
/// **Load balancer random selection:**
/// ```
/// use aleator_core::distributions::uniform;
///
/// // Randomly select a weight between 0 and 1
/// let weight = uniform(0.0, 1.0);
/// ```
///
/// **Jitter for retry delays:**
/// ```
/// use aleator_core::distributions::uniform;
///
/// // Add 0-100ms random jitter to prevent thundering herd
/// let jitter = uniform(0.0, 100.0);
/// ```
///
/// # Panics
///
/// Panics if `min` ≥ `max` or if either parameter is non-finite.
#[must_use]
#[allow(clippy::panic)]
pub fn uniform(min: f64, max: f64) -> Uniform<SimpleBackend> {
    assert!(
        min < max,
        "Uniform distribution requires min < max, got min={min}, max={max}"
    );
    Uniform::new(
        <SimpleBackend as ComputationBackend>::from_f64(min),
        <SimpleBackend as ComputationBackend>::from_f64(max),
    )
}

/// Creates a gamma distribution.
///
/// Models waiting times and positive-valued phenomena. Shape controls
/// the distribution's form, rate controls the scale.
///
/// # Examples
///
/// **Request arrival modeling:**
/// ```
/// use aleator_core::distributions::gamma;
///
/// // Requests arrive with shape=2, rate=0.5 (events/second)
/// let inter_arrival_time = gamma(2.0, 0.5);
/// ```
///
/// **Resource usage patterns:**
/// ```
/// use aleator_core::distributions::gamma;
///
/// // CPU usage with shape=3, rate=2
/// let cpu_usage = gamma(3.0, 2.0);
/// ```
///
/// # Mathematical Note
///
/// - Mean = shape / rate
/// - Variance = shape / rate²
/// - When shape = 1, becomes exponential distribution
///
/// # Panics
///
/// Panics if `shape` ≤ 0, `rate` ≤ 0, or if parameters are non-finite.
#[must_use]
#[allow(clippy::panic)]
pub fn gamma(shape: f64, rate: f64) -> Gamma<SimpleBackend> {
    let shape_positive = PositiveReal::from_f64(shape)
        .unwrap_or_else(|| panic!("Gamma distribution requires positive shape, got {shape}"));
    let rate_positive =
        PositiveReal::from_f64(rate).unwrap_or_else(|| panic!("Gamma distribution requires positive rate, got {rate}"));
    Gamma::new(shape_positive, rate_positive)
}

/// Creates a beta distribution.
///
/// Models probabilities and proportions. Concentrated on [0, 1].
/// Alpha and beta control the shape.
///
/// # Examples
///
/// **A/B test conversion rates:**
/// ```
/// use aleator_core::distributions::beta;
///
/// // Prior belief: roughly 10% conversion rate
/// // alpha=2 successes, beta=18 failures
/// let conversion_rate = beta(2.0, 18.0);
/// ```
///
/// **Cache hit rate modeling:**
/// ```
/// use aleator_core::distributions::beta;
///
/// // Well-tuned cache: high hit rate
/// // alpha=80 hits, beta=20 misses
/// let hit_rate = beta(80.0, 20.0);
/// ```
///
/// # Mathematical Note
///
/// - Mean = alpha / (alpha + beta)
/// - When alpha = beta = 1, becomes uniform on [0, 1]
/// - Higher alpha pulls toward 1, higher beta pulls toward 0
///
/// # Panics
///
/// Panics if `alpha` ≤ 0, `beta` ≤ 0, or if parameters are non-finite.
#[must_use]
#[allow(clippy::panic)]
pub fn beta(alpha: f64, beta: f64) -> Beta<SimpleBackend> {
    let alpha_positive = PositiveReal::from_f64(alpha)
        .unwrap_or_else(|| panic!("Beta distribution requires positive alpha, got {alpha}"));
    let beta_positive =
        PositiveReal::from_f64(beta).unwrap_or_else(|| panic!("Beta distribution requires positive beta, got {beta}"));
    Beta::new(alpha_positive, beta_positive)
}

/// Creates a Bernoulli distribution (binary outcomes).
///
/// Models yes/no, success/failure, true/false events.
/// Returns 1 with probability p, 0 with probability 1-p.
///
/// # Examples
///
/// **Feature flag rollout:**
/// ```
/// use aleator_core::distributions::bernoulli;
///
/// // Enable new feature for 30% of users
/// let feature_enabled = bernoulli(0.3);
/// ```
///
/// **Network packet loss:**
/// ```
/// use aleator_core::distributions::bernoulli;
///
/// // 1% packet loss rate
/// let packet_dropped = bernoulli(0.01);
/// ```
///
/// # Panics
///
/// Panics if `p` is not in [0, 1] or is non-finite.
#[must_use]
#[allow(clippy::panic)]
pub fn bernoulli(p: f64) -> Bernoulli<SimpleBackend> {
    let prob = Probability::from_f64(p).unwrap_or_else(|| panic!("Bernoulli requires probability in [0, 1], got {p}"));
    Bernoulli::new(prob)
}

/// Creates a categorical distribution (discrete outcomes).
///
/// Models selection from a finite set of options with given probabilities.
/// Returns indices 0, 1, ..., n-1.
///
/// # Examples
///
/// **Load balancer server selection:**
/// ```
/// use aleator_core::distributions::categorical;
///
/// // Three servers with different capacities
/// // Server 0: 50%, Server 1: 30%, Server 2: 20%
/// let server = categorical(&[0.5, 0.3, 0.2]);
/// ```
///
/// **LLM token sampling:**
/// ```
/// use aleator_core::distributions::categorical;
///
/// // Next token probabilities from model
/// let next_token = categorical(&[0.7, 0.2, 0.08, 0.02]);
/// ```
///
/// # Panics
///
/// Panics if:
/// - `probs` is empty
/// - Any probability is negative or non-finite
/// - Probabilities don't sum to approximately 1.0
#[must_use]
#[allow(clippy::panic)]
pub fn categorical(probs: &[f64]) -> Categorical<SimpleBackend> {
    assert!(
        !probs.is_empty(),
        "Categorical distribution requires at least one probability"
    );

    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() <= 1e-6,
        "Categorical probabilities must sum to 1.0, got {sum}"
    );

    let probabilities: Vec<_> = probs
        .iter()
        .map(|&p| Probability::from_f64(p).unwrap_or_else(|| panic!("Invalid probability: {p}")))
        .collect();

    Categorical::new(probabilities).expect("Valid categorical distribution")
}

/// Creates an exponential distribution.
///
/// Models waiting times between events in a Poisson process.
/// The rate parameter is the average number of events per unit time.
///
/// # Examples
///
/// **Service failure modeling:**
/// ```
/// use aleator_core::distributions::exponential;
///
/// // Average 0.01 failures per hour (MTBF = 100 hours)
/// let time_to_failure = exponential(0.01);
/// ```
///
/// **Request inter-arrival times:**
/// ```
/// use aleator_core::distributions::exponential;
///
/// // 5 requests per second on average
/// let inter_arrival = exponential(5.0);
/// ```
///
/// # Mathematical Note
///
/// - Mean = 1 / rate
/// - Variance = 1 / rate²
/// - Memoryless property: P(X > s + t | X > s) = P(X > t)
///
/// # Panics
///
/// Panics if `rate` ≤ 0 or is non-finite.
#[must_use]
#[allow(clippy::panic)]
pub fn exponential(rate: f64) -> Gamma<SimpleBackend> {
    // Exponential is a special case of Gamma with shape = 1
    gamma(1.0, rate)
}

/// Creates a Poisson distribution.
///
/// Models count data - the number of events in a fixed interval.
/// The rate parameter is the average number of events.
///
/// # Examples
///
/// **Bug reports per sprint:**
/// ```
/// use aleator_core::distributions::poisson;
///
/// // Average 3.5 bugs reported per sprint
/// let bug_count = poisson(3.5);
/// ```
///
/// **Server requests per minute:**
/// ```
/// use aleator_core::distributions::poisson;
///
/// // Average 120 requests per minute
/// let request_count = poisson(120.0);
/// ```
///
/// # Mathematical Note
///
/// - Mean = rate
/// - Variance = rate
/// - For large rates, approximates Normal(rate, √rate)
///
/// # Panics
///
/// Panics if `rate` ≤ 0 or is non-finite.
///
/// # Note
///
/// This is currently implemented as a placeholder.
/// Full Poisson distribution will be added in a future release.
#[must_use]
#[allow(clippy::panic)]
pub fn poisson(rate: f64) -> Gamma<SimpleBackend> {
    // Placeholder: using Gamma as approximation
    // TODO: Implement proper Poisson distribution
    let _rate_positive = PositiveReal::<SimpleBackend>::from_f64(rate)
        .unwrap_or_else(|| panic!("Poisson distribution requires positive rate, got {rate}"));

    // For now, return a Gamma that approximates Poisson for large rates
    gamma(rate, 1.0)
}
