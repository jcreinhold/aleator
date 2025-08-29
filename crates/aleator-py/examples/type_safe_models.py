#!/usr/bin/env python3
"""Type-safe models using aleator's type annotations.

This example demonstrates the correct way to use type hints with aleator,
accounting for the reality that some types are stub-only for IDE support.
"""

import random
from typing import TYPE_CHECKING

import aleator

# Type aliases for cleaner code
# These are not runtime types but help with type checking
if TYPE_CHECKING:
    # These types only exist in the stub file for type checking
    from aleator import MCMCModel, ObserveFunction, SampleFunction


def coin_flip_model(sample: "SampleFunction", observe: "ObserveFunction") -> float:
    """Coin flip model with type hints.

    Args:
        sample: Callback to sample from distributions
        observe: Callback to observe data

    Returns:
        Estimated bias parameter

    """
    # Prior: uniform belief about bias
    bias = sample("bias", aleator.beta(1.0, 1.0))

    # Observed data: 7 heads, 3 tails
    flips = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]

    # Likelihood
    for i, flip in enumerate(flips):
        observe(f"flip_{i}", aleator.bernoulli(bias), flip)

    return bias


def hierarchical_model(sample: "SampleFunction", observe: "ObserveFunction") -> float:
    """Hierarchical model with proper types.

    Args:
        sample: Callback to sample from distributions
        observe: Callback to observe data

    Returns:
        Global mean parameter

    """
    # Hyperpriors
    mu_global = sample("mu_global", aleator.normal(0.0, 10.0))
    sigma_global = sample("sigma_global", aleator.gamma(2.0, 2.0))

    # Group-level parameters
    group_means = []
    for i in range(3):
        mu_i = sample(f"mu_{i}", aleator.normal(mu_global, sigma_global))
        group_means.append(mu_i)

    # Fake data for example
    group_data = [[1.2, 1.3, 1.1], [2.1, 2.3, 2.2], [0.9, 1.0, 0.8]]

    # Observations
    for i, (mu, data) in enumerate(zip(group_means, group_data, strict=False)):
        for j, y in enumerate(data):
            observe(f"y_{i}_{j}", aleator.normal(mu, 1.0), y)

    return mu_global


def state_space_model(
    sample: "SampleFunction", observe: "ObserveFunction", observation: float, prev_state: float | None, index: int
) -> float:
    """State space model for SMC.

    Args:
        sample: Callback to sample from distributions
        observe: Callback to observe data
        observation: Current observation
        prev_state: Previous state (None for first step)
        index: Time index

    Returns:
        Current state

    """
    # State transition
    if prev_state is None:
        state = sample("x_0", aleator.normal(0.0, 1.0))
    else:
        state = sample(f"x_{index}", aleator.normal(prev_state, 0.1))

    # Observation model
    observe(f"y_{index}", aleator.normal(state, 0.5), observation)

    return state


def create_regression_model(x_data: list[float], y_data: list[float]) -> "MCMCModel":
    """Create a typed regression model.

    Args:
        x_data: Predictor values
        y_data: Response values

    Returns:
        Model function with correct signature

    """

    def model(sample: "SampleFunction", observe: "ObserveFunction") -> float:
        # Priors
        intercept = sample("intercept", aleator.normal(0.0, 10.0))
        slope = sample("slope", aleator.normal(0.0, 10.0))
        noise = sample("noise", aleator.gamma(2.0, 2.0))

        # Likelihood
        for i, (x, y) in enumerate(zip(x_data, y_data, strict=False)):
            predicted = intercept + slope * x
            observe(f"y_{i}", aleator.normal(predicted, noise), y)

        return slope  # Return parameter of interest

    return model


def run_type_safe_inference() -> None:
    """Demonstrate type-safe inference."""
    print("1. Coin Flip Model")
    print("-" * 40)

    # MCMC inference
    result = aleator.mcmc(coin_flip_model, samples=2000, chains=4, warmup=1000, seed=42)

    # Access results with proper types
    mean: float = result.mean()
    std: float = result.std()
    samples: list[float] = result.samples

    print(f"Estimated bias: {mean:.3f} ± {std:.3f}")
    print(f"Total samples: {len(samples)}")

    # Access diagnostics
    r_hat = result.diagnostics.r_hat
    ess = result.diagnostics.ess
    print(f"R-hat: {r_hat:.3f}, ESS: {ess:.0f}")

    print("\n2. Hierarchical Model with NUTS")
    print("-" * 40)

    # NUTS inference
    nuts_result = aleator.nuts(hierarchical_model, samples=500, warmup=300, target_accept=0.8, seed=42)

    # NUTS has different interface than MCMC
    # samples is a list of lists (each sample contains all parameters)
    samples = nuts_result.samples
    if samples and samples[0]:
        # Get first parameter from each sample
        first_param_samples = [s for s in samples if s]
        mean_val = sum(first_param_samples) / len(first_param_samples)
        print(f"Global mean: {mean_val:.3f}")

    # NUTS-specific diagnostics
    divergences = nuts_result.num_divergent
    mean_tree_depth = nuts_result.mean_tree_depth
    print(f"Divergences: {divergences}, Mean tree depth: {mean_tree_depth:.1f}")

    print("\n3. State Space Model with SMC")
    print("-" * 40)

    # Sequential observations
    observations = [0.5, 0.8, 1.0, 1.2, 0.9, 0.7, 0.8]

    # SMC inference
    smc_result = aleator.smc(state_space_model, observations, particles=1000, resampling="systematic", seed=42)

    # Access SMC results
    particles = smc_result.particles
    weights = smc_result.weights
    ess = smc_result.ess

    print(f"Final particles: {len(particles)}")
    print(f"ESS: {ess:.1f}")
    print(f"Weights sum: {sum(weights):.3f}")

    print("\n4. Regression Model Factory")
    print("-" * 40)

    # Generate synthetic data

    random.seed(42)
    x_data = [float(i) for i in range(10)]
    y_data = [2.0 + 0.5 * x + random.gauss(0, 0.5) for x in x_data]

    # Create typed model
    regression_model = create_regression_model(x_data, y_data)

    # Run inference
    result = aleator.mcmc(regression_model, samples=1000, chains=2, seed=42)

    print(f"Estimated slope: {result.mean():.3f} (true: 0.5)")


def validate_distribution_types() -> None:
    """Validate that distribution objects have expected methods."""
    # Create distributions
    normal = aleator.normal(0.0, 1.0)
    beta = aleator.beta(2.0, 5.0)
    gamma = aleator.gamma(2.0, 2.0)

    # All distributions have sample() and log_prob()
    distributions = [normal, beta, gamma]

    for dist in distributions:
        # These methods exist at runtime
        sample_value = dist.sample(seed=42)
        log_prob_value = dist.log_prob(0.5)

        # Type checker knows these are floats
        assert isinstance(sample_value, float)
        assert isinstance(log_prob_value, float)

    print("✓ All distributions have expected interface")


if __name__ == "__main__":
    print("Aleator Type-Safe Models Demo")
    print("=" * 50)

    # Validate distribution types
    print("\nValidating distribution types...")
    validate_distribution_types()

    # Run type-safe inference
    print("\nRunning type-safe inference...")
    run_type_safe_inference()

    print("\n" + "=" * 50)
    print("Type safety benefits:")
    print("• IDE autocompletion for all methods")
    print("• Static type checking with mypy")
    print("• Clear function signatures")
    print("• Better error messages at development time")
    print("• Documentation of expected types")
