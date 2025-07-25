#!/usr/bin/env python3
"""Example of using HMC (Hamiltonian Monte Carlo) with aleator.

This example demonstrates how to use HMC for gradient-based MCMC inference
with the burn backend for automatic differentiation.
"""

import aleator
import numpy as np


def main():
    # Configure HMC sampler
    config = aleator.HMCConfig(
        step_size=0.1,
        num_leapfrog_steps=10,
        adapt_step_size=True,
        adapt_mass_matrix=True
    )
    
    # Define a simple model: estimate mean and variance of some data
    observed_data = [2.3, 1.8, 2.9, 3.1, 2.5, 2.7, 1.9, 2.2]
    
    def gaussian_model(ctx):
        # Prior on mean: Normal(2.5, 1.0)
        mu = ctx.sample("mu", aleator.normal(ctx.backend(), 2.5, 1.0))
        
        # Prior on precision (1/variance): Gamma(2.0, 2.0)
        # This ensures variance is positive
        precision = ctx.sample("precision", aleator.gamma(ctx.backend(), 2.0, 2.0))
        
        # Standard deviation is 1/sqrt(precision)
        std = 1.0 / (precision ** 0.5)
        
        # Observe the data
        for i, y in enumerate(observed_data):
            ctx.observe(f"y_{i}", aleator.normal(ctx.backend(), mu, std), y)
    
    # Create HMC sampler with the model
    hmc = aleator.HMC(gaussian_model, config)
    
    # Run MCMC sampling
    print("Running HMC sampling...")
    samples = hmc.sample(num_samples=1000, num_warmup=500)
    
    # Analyze results
    mu_samples = np.array(samples["mu"])
    precision_samples = np.array(samples["precision"])
    variance_samples = 1.0 / precision_samples
    
    print(f"\nPosterior mean of mu: {np.mean(mu_samples):.3f} (true mean: {np.mean(observed_data):.3f})")
    print(f"Posterior std of mu: {np.std(mu_samples):.3f}")
    print(f"\nPosterior mean of variance: {np.mean(variance_samples):.3f} (true variance: {np.var(observed_data):.3f})")
    print(f"Posterior std of variance: {np.std(variance_samples):.3f}")
    
    # Bayesian credible intervals
    mu_ci = np.percentile(mu_samples, [2.5, 97.5])
    var_ci = np.percentile(variance_samples, [2.5, 97.5])
    
    print(f"\n95% Credible interval for mu: [{mu_ci[0]:.3f}, {mu_ci[1]:.3f}]")
    print(f"95% Credible interval for variance: [{var_ci[0]:.3f}, {var_ci[1]:.3f}]")


if __name__ == "__main__":
    main()