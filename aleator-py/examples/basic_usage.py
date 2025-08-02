"""Basic usage examples for Aleator Python bindings - scalar-first API."""

import numpy as np

import aleator


def example_distributions():
    """Demonstrate basic distribution usage with direct f64 operations."""
    print("=== Distribution Examples ===\n")

    # Normal distribution
    normal_dist = aleator.normal(mean=0.0, std=1.0)
    print(f"Normal distribution: {normal_dist}")
    print(f"Single sample: {normal_dist.sample()}")
    print(f"Seeded sample: {normal_dist.sample(seed=42)}")
    print(f"Log prob at 0: {normal_dist.log_prob(0.0):.4f}")

    # Beta distribution
    print("\n--- Beta Distribution ---")
    beta_dist = aleator.beta(alpha=2.0, beta=5.0)
    # Sample multiple times to compute empirical mean
    samples = [beta_dist.sample(seed=42 + i) for i in range(1000)]
    empirical_mean = sum(samples) / len(samples)
    print(f"Beta(2, 5) mean (empirical): {empirical_mean:.3f}")
    print(f"Beta(2, 5) mean (theoretical): {2 / (2 + 5):.3f}")

    # Uniform distribution
    print("\n--- Uniform Distribution ---")
    uniform_dist = aleator.uniform(low=0.0, high=10.0)
    samples = [uniform_dist.sample(seed=42 + i) for i in range(1000)]
    print(f"Uniform(0, 10) samples range: [{min(samples):.2f}, {max(samples):.2f}]")

    # Bernoulli distribution
    print("\n--- Bernoulli Distribution ---")
    bernoulli_dist = aleator.bernoulli(p=0.7)
    samples = [bernoulli_dist.sample(seed=42 + i) for i in range(100)]
    success_rate = sum(samples) / len(samples)
    print(f"Bernoulli(0.7) success rate: {success_rate:.2f}")

    # Categorical distribution
    print("\n--- Categorical Distribution ---")
    cat_dist = aleator.categorical(probs=[0.2, 0.5, 0.3])
    samples = [cat_dist.sample(seed=42 + i) for i in range(1000)]
    # Count occurrences
    counts = [0, 0, 0]
    for s in samples:
        counts[int(s)] += 1
    print("Categorical empirical probabilities:")
    for i, count in enumerate(counts):
        print(f"  Category {i}: {count / 1000:.3f}")


def example_context():
    """Demonstrate Context usage for probabilistic programs."""
    print("\n\n=== Context Examples ===\n")

    # Create a context - no backend parameter needed
    ctx = aleator.Context()

    # Sample from distributions
    print("--- Sampling in Context ---")
    x = ctx.sample("x", aleator.normal(0.0, 1.0))
    y = ctx.sample("y", aleator.normal(x, 0.5))
    print(f"Sampled x: {x:.4f}")
    print(f"Sampled y: {y:.4f}")

    # Observe data
    print("\n--- Observations in Context ---")
    ctx.observe("obs1", aleator.normal(y, 0.1), 0.5)
    ctx.observe("obs2", aleator.normal(y, 0.1), 0.6)

    # Access the trace
    trace = ctx.get_trace()
    print(f"Trace length: {len(trace)}")
    print(f"Total log prob: {trace.total_log_prob:.4f}")

    # Examine trace sites
    print("\n--- Trace Sites ---")
    for site in trace.sites():
        print(f"{site.address}: value={site.value:.4f}, log_prob={site.log_prob:.4f}, observed={site.is_observed}")


def example_simple_mcmc():
    """Demonstrate simple MCMC inference."""
    print("\n\n=== Simple MCMC Example ===\n")

    # Define a simple model: estimate mean of normal distribution
    observed_data = [1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4]

    def model(ctx):
        # Prior: Normal(0, 10)
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))

        # Likelihood: observe data
        for i, obs in enumerate(observed_data):
            ctx.observe(f"obs_{i}", aleator.normal(mu, 0.5), obs)

        # Return a value (required for MCMC)
        return mu

    # Configure MCMC - use more samples for better convergence demonstration
    config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000, seed=42)

    # Run MCMC - optimized step size for good acceptance rate
    print("Running MCMC...")
    sampler = aleator.MetropolisHastings(step_size=0.3)
    result = sampler.sample(model, config)

    # Analyze results
    samples = result.samples  # This should be a numpy array
    if hasattr(samples, "__len__"):
        posterior_mean = np.mean(samples)
    else:
        # If it's a different structure, debug it
        print(f"Result type: {type(result)}")
        print(f"Samples type: {type(samples)}")
        print(f"Result attributes: {dir(result)}")
        posterior_mean = 0.0
    print(f"\nPosterior mean: {posterior_mean:.4f}")
    print(f"Data mean: {sum(observed_data) / len(observed_data):.4f}")

    # Check diagnostics
    diag = result.diagnostics
    print("\nDiagnostics:")
    print(f"  R-hat: {diag.r_hat:.3f}")
    print(f"  ESS: {diag.ess:.0f}")
    print(f"  ESS/second: {diag.ess_per_second:.0f}")
    print(f"  Acceptance rate: {diag.acceptance_rate:.3f}")
    print(f"  Divergences: {diag.divergences}")
    print(f"  Converged: {diag.is_converged()}")


def example_coin_flip():
    """Classic coin flip inference example."""
    print("\n\n=== Coin Flip Example ===\n")

    # Observed coin flips: 1 = heads, 0 = tails
    flips = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]  # 7 heads, 3 tails

    def coin_model(ctx):
        # Prior: uniform belief about coin fairness
        p = ctx.sample("p", aleator.beta(1.0, 1.0))

        # Likelihood: observe flips
        for i, flip in enumerate(flips):
            ctx.observe(f"flip_{i}", aleator.bernoulli(p), float(flip))

        # Return the parameter of interest
        return p

    # Run inference
    config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000, seed=42)
    sampler = aleator.MetropolisHastings(step_size=0.1)
    result = sampler.sample(coin_model, config)

    # Results
    samples = result.samples  # This should be a numpy array for parameter "p"
    posterior_mean = np.mean(samples) if hasattr(samples, "__len__") else 0.0
    print(f"Observed: {sum(flips)} heads out of {len(flips)} flips")
    print(f"Posterior mean of p: {posterior_mean:.3f}")

    # Compare to analytical solution
    # Posterior is Beta(heads + 1, tails + 1)
    n_heads = sum(flips)
    n_tails = len(flips) - n_heads
    analytical_mean = (n_heads + 1) / (n_heads + n_tails + 2)
    print(f"Analytical posterior mean: {analytical_mean:.3f}")


def example_hierarchical():
    """Demonstrate hierarchical scopes."""
    print("\n\n=== Hierarchical Scope Example ===\n")

    ctx = aleator.Context()

    # Use hierarchical addressing
    ctx.enter_scope("group_1")
    x1 = ctx.sample("x", aleator.normal(0.0, 1.0))
    y1 = ctx.sample("y", aleator.normal(x1, 0.5))  # noqa: F841
    ctx.exit_scope()

    ctx.enter_scope("group_2")
    x2 = ctx.sample("x", aleator.normal(0.0, 1.0))
    y2 = ctx.sample("y", aleator.normal(x2, 0.5))  # noqa: F841
    ctx.exit_scope()

    # Or use the context manager
    with aleator.scope(ctx, "group_3"):
        x3 = ctx.sample("x", aleator.normal(0.0, 1.0))
        y3 = ctx.sample("y", aleator.normal(x3, 0.5))  # noqa: F841

    # Check the trace
    trace = ctx.get_trace()
    print("Trace sites:")
    for site in trace.sites():
        print(f"  {site.address}: {site.value:.4f}")


def main():
    """Run all examples."""
    print("Aleator Python Bindings - Scalar-First API Examples")
    print("=" * 50)

    example_distributions()
    example_context()
    example_simple_mcmc()
    example_coin_flip()
    example_hierarchical()

    print("\n\nAll examples completed successfully!")


if __name__ == "__main__":
    main()
