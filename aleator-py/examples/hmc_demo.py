#!/usr/bin/env python3
"""Demo of HMC (Hamiltonian Monte Carlo) with burn backend in aleator-py."""

import aleator
import numpy as np
import matplotlib.pyplot as plt


def demo_hmc_normal():
    """Demo HMC sampling from a normal distribution."""
    print("=== HMC Demo: Normal Distribution ===")
    
    # Configure HMC
    config = aleator.HMCConfig(
        step_size=0.1,
        num_leapfrog_steps=10,
        adapt_step_size=True,
        adapt_mass_matrix=True
    )
    
    # Define model
    def normal_model(ctx):
        x = ctx.sample("x", aleator.normal(ctx.backend, 0.0, 1.0))
    
    # Create HMC sampler
    hmc = aleator.HMC(normal_model, config)
    
    # Sample
    samples = hmc.sample(1000, num_warmup=500)
    x_samples = np.array(samples["x"])
    
    print(f"Number of samples: {len(x_samples)}")
    print(f"Mean: {np.mean(x_samples):.4f} (expected: 0.0)")
    print(f"Std: {np.std(x_samples):.4f} (expected: 1.0)")
    
    # Plot histogram
    plt.figure(figsize=(8, 6))
    plt.hist(x_samples, bins=30, density=True, alpha=0.7, label='HMC samples')
    
    # Plot true distribution
    x_range = np.linspace(-4, 4, 100)
    true_pdf = (1/np.sqrt(2*np.pi)) * np.exp(-0.5 * x_range**2)
    plt.plot(x_range, true_pdf, 'r-', linewidth=2, label='True N(0,1)')
    
    plt.xlabel('x')
    plt.ylabel('Density')
    plt.title('HMC Sampling from Normal Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def demo_hmc_beta():
    """Demo HMC sampling from a beta distribution."""
    print("\n=== HMC Demo: Beta Distribution ===")
    
    # Configure HMC with smaller step size for beta
    config = aleator.HMCConfig(
        step_size=0.05,
        num_leapfrog_steps=20,
        adapt_step_size=True
    )
    
    # Define model
    def beta_model(ctx):
        p = ctx.sample("p", aleator.beta(ctx.backend, 2.0, 5.0))
    
    # Create HMC sampler
    hmc = aleator.HMC(beta_model, config)
    
    # Sample
    samples = hmc.sample(1000, num_warmup=500)
    p_samples = np.array(samples["p"])
    
    # Beta(2, 5) has mean = 2/(2+5) = 0.286
    expected_mean = 2.0 / (2.0 + 5.0)
    print(f"Number of samples: {len(p_samples)}")
    print(f"Mean: {np.mean(p_samples):.4f} (expected: {expected_mean:.4f})")
    print(f"Min: {np.min(p_samples):.4f}, Max: {np.max(p_samples):.4f}")
    
    # Plot histogram
    plt.figure(figsize=(8, 6))
    plt.hist(p_samples, bins=30, density=True, alpha=0.7, label='HMC samples')
    
    # Plot true distribution
    from scipy.stats import beta
    x_range = np.linspace(0, 1, 100)
    true_pdf = beta.pdf(x_range, 2, 5)
    plt.plot(x_range, true_pdf, 'r-', linewidth=2, label='True Beta(2,5)')
    
    plt.xlabel('p')
    plt.ylabel('Density')
    plt.title('HMC Sampling from Beta Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.show()


def demo_hmc_posterior():
    """Demo HMC for posterior inference with observations."""
    print("\n=== HMC Demo: Posterior Inference (Coin Flips) ===")
    
    config = aleator.HMCConfig(
        step_size=0.1,
        num_leapfrog_steps=15,
        adapt_step_size=True,
        adapt_mass_matrix=True
    )
    
    # Model: infer bias of a coin from observations
    def coin_model(ctx):
        # Prior: uniform (Beta(1,1))
        bias = ctx.sample("bias", aleator.beta(ctx.backend, 1.0, 1.0))
        
        # Observe coin flips (4 heads, 1 tail)
        for i in range(5):
            outcome = 1.0 if i != 2 else 0.0  # HHTTH
            ctx.observe(f"flip_{i}", aleator.bernoulli(ctx.backend, bias), outcome)
    
    # Create HMC sampler
    hmc = aleator.HMC(coin_model, config)
    
    # Sample from posterior
    samples = hmc.sample(2000, num_warmup=1000)
    bias_samples = np.array(samples["bias"])
    
    print(f"Number of samples: {len(bias_samples)}")
    print(f"Posterior mean: {np.mean(bias_samples):.4f}")
    print(f"Posterior std: {np.std(bias_samples):.4f}")
    print(f"95% credible interval: [{np.percentile(bias_samples, 2.5):.3f}, {np.percentile(bias_samples, 97.5):.3f}]")
    
    # Plot posterior
    plt.figure(figsize=(8, 6))
    plt.hist(bias_samples, bins=30, density=True, alpha=0.7, label='Posterior samples')
    
    # Plot analytical posterior (Beta(5, 2) after observing 4 heads, 1 tail)
    from scipy.stats import beta
    x_range = np.linspace(0, 1, 100)
    posterior_pdf = beta.pdf(x_range, 5, 2)  # Beta(1+4, 1+1)
    plt.plot(x_range, posterior_pdf, 'r-', linewidth=2, label='True posterior Beta(5,2)')
    
    # Plot prior
    prior_pdf = beta.pdf(x_range, 1, 1)  # Uniform
    plt.plot(x_range, prior_pdf, 'g--', linewidth=2, label='Prior Beta(1,1)')
    
    plt.xlabel('Coin bias')
    plt.ylabel('Density')
    plt.title('HMC Posterior Inference for Coin Bias')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.show()


def main():
    """Run all demos."""
    # Create burn backend
    backend = aleator.BurnBackend()
    print(f"Using backend: {backend}")
    print(f"Supports autodiff: {backend.supports_autodiff}")
    
    # Run demos
    demo_hmc_normal()
    demo_hmc_beta()
    demo_hmc_posterior()


if __name__ == "__main__":
    main()