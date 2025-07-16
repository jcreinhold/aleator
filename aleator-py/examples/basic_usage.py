"""Basic usage examples for Aleator Python bindings."""

import numpy as np
import aleator_py as aleator


def example_distributions():
    """Demonstrate basic distribution usage."""
    print("=== Distribution Examples ===\n")
    
    # Normal distribution
    normal_dist = aleator.normal(mean=0.0, std=1.0)
    print(f"Normal distribution: {normal_dist}")
    print(f"Single sample: {normal_dist.sample()}")
    print(f"Multiple samples: {normal_dist.sample_n(5, seed=42)}")
    print(f"Log prob at 0: {normal_dist.log_prob(0.0):.4f}")
    
    # Beta distribution
    print("\n--- Beta Distribution ---")
    beta_dist = aleator.beta(alpha=2.0, beta=5.0)
    samples = beta_dist.sample_n(1000, seed=42)
    print(f"Beta(2, 5) mean (empirical): {samples.mean():.3f}")
    print(f"Beta(2, 5) mean (theoretical): {2/(2+5):.3f}")
    
    # Uniform distribution
    print("\n--- Uniform Distribution ---")
    uniform_dist = aleator.uniform(low=0.0, high=10.0)
    samples = uniform_dist.sample_n(1000, seed=42)
    print(f"Uniform(0, 10) samples range: [{samples.min():.2f}, {samples.max():.2f}]")
    
    # Bernoulli distribution
    print("\n--- Bernoulli Distribution ---")
    bernoulli_dist = aleator.bernoulli(p=0.7)
    samples = bernoulli_dist.sample_n(100, seed=42)
    print(f"Bernoulli(0.7) success rate: {samples.mean():.2f}")
    
    # Categorical distribution
    print("\n--- Categorical Distribution ---")
    cat_dist = aleator.categorical(probs=[0.2, 0.5, 0.3])
    samples = cat_dist.sample_n(1000, seed=42)
    unique, counts = np.unique(samples, return_counts=True)
    print("Categorical empirical probabilities:")
    for val, count in zip(unique, counts):
        print(f"  Category {int(val)}: {count/1000:.3f}")


def example_context():
    """Demonstrate Context usage for probabilistic programs."""
    print("\n\n=== Context Examples ===\n")
    
    # Create a context
    ctx = aleator.Context(seed=42)
    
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
    trace = ctx.trace()
    print(f"Trace length: {len(trace)}")
    print(f"Total log prob: {trace.total_log_prob():.4f}")
    
    # Examine trace sites
    print("\n--- Trace Sites ---")
    for site in trace.sites():
        print(f"{site.address}: value={site.value:.4f}, "
              f"log_prob={site.log_prob:.4f}, observed={site.is_observed}")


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
        
        return mu
    
    # Configure MCMC
    config = aleator.MCMCConfig(
        chains=2,
        warmup=500,
        samples=1000,
        seed=42
    )
    
    # Run MCMC
    print("Running MCMC...")
    sampler = aleator.MetropolisHastings(step_size=0.5)
    result = sampler.sample(model, config)
    
    # Analyze results
    print(f"\nPosterior mean: {result.mean():.4f}")
    print(f"Posterior std: {result.std():.4f}")
    print(f"95% HDI: [{result.hdi(0.95)[0]:.4f}, {result.hdi(0.95)[1]:.4f}]")
    print(f"Data mean: {np.mean(observed_data):.4f}")
    
    # Check diagnostics
    diag = result.diagnostics
    print(f"\nDiagnostics:")
    print(f"  R-hat: {diag.r_hat:.3f}")
    print(f"  ESS: {diag.ess:.0f}")
    print(f"  Acceptance rate: {diag.acceptance_rate:.3f}")
    print(f"  Converged: {diag.is_converged()}")
    
    # Check for warnings
    warnings = diag.warnings()
    if warnings:
        print("  Warnings:")
        for warning in warnings:
            print(f"    - {warning}")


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
        
        return p
    
    # Run inference
    sampler = aleator.MetropolisHastings(step_size=0.1)
    config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000, seed=42)
    result = sampler.sample(coin_model, config)
    
    # Results
    print(f"Observed: {sum(flips)} heads out of {len(flips)} flips")
    print(f"Posterior mean of p: {result.mean():.3f}")
    print(f"95% HDI: [{result.hdi(0.95)[0]:.3f}, {result.hdi(0.95)[1]:.3f}]")
    
    # Compare to analytical solution
    # Posterior is Beta(heads + 1, tails + 1)
    n_heads = sum(flips)
    n_tails = len(flips) - n_heads
    analytical_mean = (n_heads + 1) / (n_heads + n_tails + 2)
    print(f"Analytical posterior mean: {analytical_mean:.3f}")


def example_batch_operations():
    """Demonstrate batch sampling and observation."""
    print("\n\n=== Batch Operations Example ===\n")
    
    ctx = aleator.Context(seed=42)
    
    # Batch sampling
    print("--- Batch Sampling ---")
    param_names = ["theta_1", "theta_2", "theta_3"]
    prior = aleator.normal(0.0, 1.0)
    params = ctx.sample_batch(param_names, prior)
    print(f"Sampled parameters: {params}")
    
    # Batch observation
    print("\n--- Batch Observation ---")
    obs_names = ["obs_1", "obs_2", "obs_3"]
    obs_values = np.array([0.5, 1.2, -0.3])
    likelihood = aleator.normal(0.0, 1.0)
    ctx.observe_batch(obs_names, likelihood, obs_values)
    
    # Check trace
    trace = ctx.trace()
    print(f"\nTrace contains {len(trace)} sites")
    print(f"Total log probability: {trace.total_log_prob():.4f}")


def main():
    """Run all examples."""
    print("Aleator Python Bindings - Basic Usage Examples")
    print("=" * 50)
    
    example_distributions()
    example_context()
    example_simple_mcmc()
    example_coin_flip()
    example_batch_operations()
    
    print("\n\nAll examples completed successfully!")


if __name__ == "__main__":
    main()