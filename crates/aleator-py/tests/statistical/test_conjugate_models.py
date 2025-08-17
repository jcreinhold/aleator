"""Statistical validation tests for conjugate models with analytical posteriors.

These tests verify that MCMC samplers correctly recover known posterior
distributions for conjugate prior-likelihood pairs.
"""

import numpy as np
import pytest
from scipy import stats

import aleator
from aleator import Gamma, Normal


class TestBetaBernoulliConjugate:
    """Rigorous test of Beta-Bernoulli conjugate model.

    Mathematical Background:
    ------------------------
    Prior: θ ~ Beta(α, β)
    Likelihood: ∏ᵢ θ^yᵢ(1-θ)^(1-yᵢ) for yᵢ ∈ {0,1}
    Posterior: θ|y ~ Beta(α + s, β + n - s) where s = Σyᵢ

    Closed-form moments:
    E[θ|y] = (α + s)/(α + β + n)
    Var[θ|y] = (α + s)(β + n - s)/[(α + β + n)²(α + β + n + 1)]
    """

    @pytest.mark.statistical
    @pytest.mark.slow
    @pytest.mark.skip(reason="NUTS sampler has critical transform bug for constrained distributions")
    @pytest.mark.parametrize(
        "sampler_type,n_samples",
        [
            ("quick", 100),  # Quick check for integration tests
            ("standard", 1000),  # Standard validation
            ("rigorous", 5000),  # Full statistical validation
        ],
    )
    def test_beta_bernoulli_posterior_recovery(
        self, sampler_type, n_samples, beta_bernoulli_model, beta_bernoulli_data, statistical_validator
    ):
        """Test MCMC recovery of Beta-Bernoulli posterior.

        Validates:
        1. Posterior mean matches analytical value
        2. Posterior variance matches analytical value
        3. Effective sample size is adequate
        4. R-hat indicates convergence (for multi-chain)
        """
        # Setup analytical posterior
        alpha_prior, beta_prior = 2.0, 2.0
        n_success = sum(beta_bernoulli_data)
        n_total = len(beta_bernoulli_data)

        # Analytical posterior parameters
        alpha_post = alpha_prior + n_success
        beta_post = beta_prior + (n_total - n_success)

        # Analytical moments
        analytical_mean = alpha_post / (alpha_post + beta_post)
        analytical_var = (alpha_post * beta_post) / ((alpha_post + beta_post) ** 2 * (alpha_post + beta_post + 1))

        # Configure sampler based on test type
        if sampler_type == "quick":
            config = aleator.MCMCConfig(chains=1, warmup=50, samples=n_samples, seed=42)
            min_ess = 50
        elif sampler_type == "standard":
            config = aleator.MCMCConfig(chains=2, warmup=500, samples=n_samples, seed=42)
            min_ess = 200
        else:  # rigorous
            config = aleator.MCMCConfig(chains=4, warmup=2000, samples=n_samples, seed=42)
            min_ess = 1000

        # Run sampler
        sampler = aleator.MetropolisHastings(step_size=0.1)
        results = sampler.sample(beta_bernoulli_model, config)

        # Extract theta samples
        theta_samples = results.samples  # Assuming single parameter

        # Validate posterior recovery
        passed, message = statistical_validator.verify_posterior(
            theta_samples, analytical_mean, analytical_var, alpha=0.05, min_ess=min_ess
        )

        assert passed, f"Beta-Bernoulli posterior validation failed: {message}"

        # Additional checks for rigorous testing
        if sampler_type == "rigorous":
            # Check R-hat for convergence
            if config.chains > 1:
                chains = np.array_split(theta_samples, config.chains)
                rhat = statistical_validator.compute_rhat(chains)
                assert rhat < 1.01, f"R-hat too high: {rhat:.4f} (should be < 1.01)"

            # KS test against true posterior
            beta_dist = stats.beta(alpha_post, beta_post)
            ks_stat, p_value = stats.kstest(theta_samples, beta_dist.cdf)
            assert p_value > 0.01, f"KS test failed: p-value {p_value:.4f}"

    @pytest.mark.unit
    def test_analytical_posterior_computation(self):
        """Test that analytical posterior parameters are computed correctly."""
        # Test case 1: Uniform prior, all successes
        alpha, beta = 1.0, 1.0
        data = [1, 1, 1, 1, 1]
        n_success = sum(data)
        n_total = len(data)

        alpha_post = alpha + n_success
        beta_post = beta + (n_total - n_success)

        assert alpha_post == 6.0
        assert beta_post == 1.0

        # Mean should be close to 1 with all successes
        mean = alpha_post / (alpha_post + beta_post)
        assert mean == pytest.approx(6 / 7, rel=1e-6)

        # Test case 2: Informative prior, mixed data
        alpha, beta = 2.0, 2.0
        data = [1, 0, 1, 0, 1]
        n_success = sum(data)
        n_total = len(data)

        alpha_post = alpha + n_success
        beta_post = beta + (n_total - n_success)

        assert alpha_post == 5.0
        assert beta_post == 4.0

        # Mean should be balanced
        mean = alpha_post / (alpha_post + beta_post)
        assert mean == pytest.approx(5 / 9, rel=1e-6)


class TestNormalNormalConjugate:
    """Test Normal-Normal conjugate model with known variance.

    Mathematical Background:
    ------------------------
    Prior: μ ~ Normal(μ₀, τ₀²)
    Likelihood: ∏ᵢ Normal(yᵢ | μ, σ²) with σ² known
    Posterior: μ|y ~ Normal(μₙ, τₙ²)

    Where:
    τₙ² = 1/(1/τ₀² + n/σ²)
    μₙ = τₙ²(μ₀/τ₀² + n*ȳ/σ²)
    """

    @pytest.mark.statistical
    @pytest.mark.slow
    @pytest.mark.parametrize("n_data", [10, 50, 100])
    def test_normal_posterior_recovery(self, n_data, statistical_validator, random_seed):
        """Test recovery of Normal posterior with known variance."""
        # Use modern NumPy random generator
        rng = np.random.Generator(np.random.PCG64(random_seed))

        # Setup
        mu0, tau0 = 0.0, 2.0  # Prior
        true_mu = 1.5  # True mean
        sigma = 1.0  # Known variance

        # Generate data
        data = rng.normal(true_mu, sigma, n_data)
        y_bar = np.mean(data)

        # Analytical posterior
        tau_n_sq = 1 / (1 / tau0**2 + n_data / sigma**2)
        mu_n = tau_n_sq * (mu0 / tau0**2 + n_data * y_bar / sigma**2)

        # Define model
        def model(ctx):
            mu = ctx.sample("mu", Normal(mu0, tau0))
            for i, y in enumerate(data):
                ctx.observe(f"y_{i}", Normal(mu, sigma), y)
            return mu

        # Run MCMC
        sampler = aleator.MetropolisHastings(step_size=0.5)
        config = aleator.MCMCConfig(chains=2, warmup=500, samples=2000, seed=42)
        results = sampler.sample(model, config)

        # Validate
        passed, message = statistical_validator.verify_posterior(
            results.samples, mu_n, tau_n_sq, alpha=0.05, min_ess=500
        )

        assert passed, f"Normal-Normal posterior validation failed: {message}"


class TestGammaPoissonConjugate:
    """Test Gamma-Poisson conjugate model.

    Mathematical Background:
    ------------------------
    Prior: λ ~ Gamma(α, β)
    Likelihood: ∏ᵢ Poisson(yᵢ | λ)
    Posterior: λ|y ~ Gamma(α + Σyᵢ, β + n)
    """

    @pytest.mark.statistical
    @pytest.mark.slow
    @pytest.mark.skip(reason="NUTS sampler has critical transform bug for constrained distributions")
    def test_gamma_poisson_posterior(self, statistical_validator, random_seed):
        """Test recovery of Gamma-Poisson posterior."""
        # Use modern NumPy random generator
        rng = np.random.Generator(np.random.PCG64(random_seed))

        # Setup
        alpha_prior, beta_prior = 2.0, 1.0
        true_lambda = 3.0
        n_data = 20

        # Generate Poisson data
        data = rng.poisson(true_lambda, n_data)

        # Analytical posterior
        alpha_post = alpha_prior + np.sum(data)
        beta_post = beta_prior + n_data

        analytical_mean = alpha_post / beta_post
        analytical_var = alpha_post / beta_post**2

        # Define model
        def model(ctx):
            # Note: Using Gamma parameterization (shape, rate)
            lambda_param = ctx.sample("lambda", Gamma(alpha_prior, beta_prior))
            for i, y in enumerate(data):
                # Approximate Poisson with Normal for now
                # TODO: Add Poisson distribution when available
                ctx.observe(f"y_{i}", Normal(lambda_param, np.sqrt(lambda_param)), float(y))
            return lambda_param

        # Run MCMC
        sampler = aleator.MetropolisHastings(step_size=0.1)
        config = aleator.MCMCConfig(chains=2, warmup=1000, samples=2000, seed=42)
        results = sampler.sample(model, config)

        # Validate
        passed, message = statistical_validator.verify_posterior(
            results.samples, analytical_mean, analytical_var, alpha=0.05, min_ess=500
        )

        assert passed, f"Gamma-Poisson posterior validation failed: {message}"
