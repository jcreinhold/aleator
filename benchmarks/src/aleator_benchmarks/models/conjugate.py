"""Conjugate prior models with analytical solutions.

These models have known analytical posteriors, allowing exact validation of MCMC accuracy.

Why these models:
- Beta-Bernoulli: Tests discrete likelihood with continuous prior
- Normal-Normal: Tests continuous conjugacy with known variance
- Gamma-Exponential: Tests positive-constrained parameters
- Dirichlet-Multinomial: Tests multivariate discrete distributions
"""

from pathlib import Path
from typing import Any

import numpy as np
import pyro
import pyro.distributions as dist
import torch
from scipy import stats

import aleator

from .base import AleatorModelFunction, AnalyticalResult, BenchmarkModel, PyroModelFunction, ValidationCriteria


class ConjugateModel(BenchmarkModel):
    """Base class for models with conjugate priors and analytical solutions.

    Why stricter validation criteria:
    - We know the exact posterior, so we can demand high accuracy
    - Helps identify subtle bugs in MCMC implementations
    - Validates that samplers converge to the true posterior
    """

    @property
    def validation_criteria(self) -> ValidationCriteria:
        """Stricter criteria for conjugate models since we have exact solutions."""
        return ValidationCriteria(
            ks_test_threshold=0.05,
            mean_absolute_error_threshold=0.001,  # Much stricter for exact solutions
            coverage_probability_threshold=0.95,
            min_ess_ratio=0.9,
            max_memory_ratio=1.1,
            max_time_ratio=1.05,
        )


class BetaBernoulliModel(ConjugateModel):
    """Beta-Bernoulli conjugate model for coin flipping.

    Model: theta ~ Beta(α, β), y_i ~ Bernoulli(theta)
    Posterior: theta | y ~ Beta(α + Σy_i, β + n - Σy_i)

    Why this model:
    - Simple discrete likelihood with continuous parameter
    - Tests handling of bounded parameters (theta ∈ [0,1])
    - Common in A/B testing and conversion rate modeling
    """

    def __init__(self, alpha_prior: float = 2.0, beta_prior: float = 2.0) -> None:
        """Initialize Beta-Bernoulli model with given priors."""
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior

        # Simulated coin flip data: 7 successes, 3 failures
        # Why this data: Provides clear signal while being small enough for fast tests
        self.observations = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0]
        self.successes = sum(self.observations)
        self.failures = len(self.observations) - self.successes

        # Analytical posterior: Beta(alpha + successes, beta + failures)
        self.alpha_post = self.alpha_prior + self.successes
        self.beta_post = self.beta_prior + self.failures

    @property
    def name(self) -> str:
        """Return the model name."""
        return "beta_bernoulli"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Beta({self.alpha_prior}, {self.beta_prior}) prior with {len(self.observations)} coin flips"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": len(self.observations),
            "y": self.observations,
            "alpha_prior": self.alpha_prior,
            "beta_prior": self.beta_prior,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation using actual distribution objects.

        Why this implementation:
        - Uses proper distribution objects (not strings)
        - Supports both native and burn backends
        - Matches the mathematical model exactly
        """
        observations = self.observations

        def model(ctx: Any) -> Any:
            # Get backend from context
            # Why: Allows same model to work with both native and burn backends
            backend = ctx.backend()

            # Sample theta from Beta prior
            theta_dist = aleator.beta(backend, self.alpha_prior, self.beta_prior)
            theta = ctx.sample("theta", theta_dist)

            # Observe coin flips
            for i, obs in enumerate(observations):
                obs_dist = aleator.bernoulli(backend, theta)
                ctx.observe(f"y_{i}", obs_dist, float(obs))

            return theta

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "beta_bernoulli.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        alpha_prior = self.alpha_prior
        beta_prior = self.beta_prior

        def model(observations: torch.Tensor) -> None:
            # Beta prior
            theta = pyro.sample("theta", dist.Beta(alpha_prior, beta_prior))

            # Observed coin flips
            with pyro.plate("observations", len(observations)):
                pyro.sample("y", dist.Bernoulli(theta), obs=observations)

        return model

    def analytical_solution(self) -> AnalyticalResult:
        """Return analytical posterior parameters.

        Why we can compute this exactly:
        Beta-Bernoulli is a conjugate pair, so the posterior is also Beta
        with parameters that can be computed in closed form.
        """
        # Posterior mean: E[theta | y] = alpha_post / (alpha_post + beta_post)
        posterior_mean = self.alpha_post / (self.alpha_post + self.beta_post)

        # Posterior variance: Var[theta | y] = (alpha * beta) / ((alpha + beta)^2 * (alpha + beta + 1))
        ab_sum = self.alpha_post + self.beta_post
        posterior_var = (self.alpha_post * self.beta_post) / (ab_sum**2 * (ab_sum + 1))
        posterior_std = np.sqrt(posterior_var)

        # Compute percentiles using Beta distribution
        percentiles = {}
        for q in [0.025, 0.25, 0.5, 0.75, 0.975]:
            percentiles[q] = stats.beta.ppf(q, self.alpha_post, self.beta_post)

        # Log marginal likelihood (log evidence)
        # log p(y) = log[B(α + s, β + f) / B(α, β)]
        # where B is the beta function
        log_ml = stats.beta.logpdf(0, self.alpha_post, self.beta_post) - stats.beta.logpdf(
            0, self.alpha_prior, self.beta_prior
        )

        return AnalyticalResult(
            mean=posterior_mean,
            std=posterior_std,
            percentiles=percentiles,
            log_marginal_likelihood=log_ml,
        )

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["theta"]


class NormalNormalModel(ConjugateModel):
    """Normal-Normal conjugate model with known variance.

    Model: mu ~ Normal(μ₀, σ₀²), y_i ~ Normal(mu, σ²) with σ known
    Posterior: mu | y ~ Normal(μₙ, σₙ²)

    Why this model:
    - Tests continuous unbounded parameters
    - Common in Bayesian regression and meta-analysis
    - Exact posterior allows validation of MCMC accuracy
    """

    def __init__(
        self,
        prior_mean: float = 0.0,
        prior_std: float = 10.0,
        likelihood_std: float = 1.0,
    ) -> None:
        """Initialize Normal-Normal model."""
        self.prior_mean = prior_mean
        self.prior_std = prior_std
        self.likelihood_std = likelihood_std

        # Generate synthetic data
        # Why: True mean of 2.5 is detectable but not too far from prior
        rng = np.random.default_rng(42)
        true_mean = 2.5
        self.observations = rng.normal(true_mean, likelihood_std, size=20).tolist()
        self.sample_mean = np.mean(self.observations)
        self.n_obs = len(self.observations)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "normal_normal"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Normal({self.prior_mean}, {self.prior_std}²) prior, σ={self.likelihood_std} known"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": self.n_obs,
            "y": self.observations,
            "prior_mean": self.prior_mean,
            "prior_std": self.prior_std,
            "sigma": self.likelihood_std,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation."""
        observations = self.observations
        likelihood_std = self.likelihood_std

        def model(ctx: Any) -> Any:
            # Get backend from context
            backend = ctx.backend()

            # Prior on mean
            mu_dist = aleator.normal(backend, self.prior_mean, self.prior_std)
            mu = ctx.sample("mu", mu_dist)

            # Likelihood
            for i, obs in enumerate(observations):
                obs_dist = aleator.normal(backend, mu, likelihood_std)
                ctx.observe(f"y_{i}", obs_dist, obs)

            return mu

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "normal_normal.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        prior_mean = self.prior_mean
        prior_std = self.prior_std
        likelihood_std = self.likelihood_std

        def model(observations: torch.Tensor) -> None:
            # Prior
            mu = pyro.sample("mu", dist.Normal(prior_mean, prior_std))

            # Likelihood
            with pyro.plate("data", len(observations)):
                pyro.sample("y", dist.Normal(mu, likelihood_std), obs=observations)

        return model

    def analytical_solution(self) -> AnalyticalResult:
        """Return analytical posterior parameters.

        Posterior precision: 1/σₙ² = 1/σ₀² + n/σ²
        Posterior mean: μₙ = (μ₀/σ₀² + n*ȳ/σ²) / (1/σ₀² + n/σ²)
        """
        # Prior precision
        prior_precision = 1 / self.prior_std**2

        # Likelihood precision
        likelihood_precision = self.n_obs / self.likelihood_std**2

        # Posterior precision and variance
        posterior_precision = prior_precision + likelihood_precision
        posterior_variance = 1 / posterior_precision
        posterior_std = np.sqrt(posterior_variance)

        # Posterior mean
        posterior_mean = (
            self.prior_mean * prior_precision + self.sample_mean * self.n_obs / self.likelihood_std**2
        ) / posterior_precision

        # Percentiles
        percentiles = {}
        for q in [0.025, 0.25, 0.5, 0.75, 0.975]:
            percentiles[q] = stats.norm.ppf(q, posterior_mean, posterior_std)

        return AnalyticalResult(
            mean=posterior_mean,
            std=posterior_std,
            percentiles=percentiles,
        )

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["mu"]


class GammaExponentialModel(ConjugateModel):
    """Gamma-Exponential conjugate model.

    Model: λ ~ Gamma(α, β), y_i ~ Exponential(λ)
    Posterior: λ | y ~ Gamma(α + n, β + Σy_i)

    Why this model:
    - Tests positive-constrained parameters
    - Common in survival analysis and queueing theory
    - Different parameterization than Beta (shape-rate vs shape-shape)
    """

    def __init__(self, alpha_prior: float = 2.0, beta_prior: float = 1.0) -> None:
        """Initialize Gamma-Exponential model."""
        self.alpha_prior = alpha_prior  # shape
        self.beta_prior = beta_prior  # rate

        # Generate exponential data
        # Why rate=2.0: Clear signal, fast convergence
        rng = np.random.default_rng(42)
        true_rate = 2.0
        self.observations = rng.exponential(1 / true_rate, size=15).tolist()
        self.sum_observations = sum(self.observations)
        self.n_obs = len(self.observations)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "gamma_exponential"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Gamma({self.alpha_prior}, {self.beta_prior}) prior with {self.n_obs} exponential observations"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": self.n_obs,
            "y": self.observations,
            "alpha_prior": self.alpha_prior,
            "beta_prior": self.beta_prior,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation."""
        observations = self.observations

        def model(ctx: Any) -> Any:
            # Get backend from context
            backend = ctx.backend()

            # Prior on rate parameter
            # Note: Gamma distribution parameterized by (shape, rate)
            lambda_dist = aleator.gamma(backend, self.alpha_prior, self.beta_prior)
            rate_param = ctx.sample("lambda", lambda_dist)

            # Likelihood: Exponential(rate)
            # Note: In Aleator, we might need to use Gamma(1, rate) as exponential
            for i, obs in enumerate(observations):
                # Exponential(λ) is Gamma(1, λ)
                obs_dist = aleator.gamma(backend, 1.0, rate_param)
                ctx.observe(f"y_{i}", obs_dist, obs)

            return rate_param

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "gamma_exponential.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        alpha_prior = self.alpha_prior
        beta_prior = self.beta_prior

        def model(observations: torch.Tensor) -> None:
            # Prior on rate
            rate = pyro.sample("lambda", dist.Gamma(alpha_prior, beta_prior))

            # Likelihood
            with pyro.plate("data", len(observations)):
                pyro.sample("y", dist.Exponential(rate), obs=observations)

        return model

    def analytical_solution(self) -> AnalyticalResult:
        """Return analytical posterior parameters.

        Posterior: Gamma(α + n, β + Σy_i)
        """
        # Posterior parameters
        posterior_alpha = self.alpha_prior + self.n_obs
        posterior_beta = self.beta_prior + self.sum_observations

        # Posterior mean and variance
        posterior_mean = posterior_alpha / posterior_beta
        posterior_var = posterior_alpha / posterior_beta**2
        posterior_std = np.sqrt(posterior_var)

        # Percentiles
        percentiles = {}
        for q in [0.025, 0.25, 0.5, 0.75, 0.975]:
            percentiles[q] = stats.gamma.ppf(q, posterior_alpha, scale=1 / posterior_beta)

        return AnalyticalResult(
            mean=posterior_mean,
            std=posterior_std,
            percentiles=percentiles,
        )

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["lambda"]


class DirichletMultinomialModel(ConjugateModel):
    """Dirichlet-Multinomial conjugate model.

    Model: θ ~ Dirichlet(α), y ~ Multinomial(n, θ)
    Posterior: θ | y ~ Dirichlet(α + y)

    Why this model:
    - Tests multivariate discrete distributions
    - Simplex constraint (Σθᵢ = 1, θᵢ ≥ 0)
    - Common in topic modeling and categorical data
    """

    def __init__(self, alpha_prior: list[float] | None = None) -> None:
        """Initialize Dirichlet-Multinomial model."""
        if alpha_prior is None:
            # Symmetric prior slightly favoring middle category
            alpha_prior = [2.0, 3.0, 2.0]
        self.alpha_prior = alpha_prior
        self.k_categories = len(alpha_prior)

        # Generate multinomial data
        # Why these counts: Clear preference for category 1, but not overwhelming
        self.observations = [15, 25, 10]  # 50 total trials
        self.n_trials = sum(self.observations)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "dirichlet_multinomial"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Dirichlet({self.alpha_prior}) prior with {self.n_trials} multinomial trials"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "K": self.k_categories,
            "N": self.n_trials,
            "y": self.observations,
            "alpha": self.alpha_prior,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation.

        Note: This is a placeholder as Aleator may not yet support
        Dirichlet/Multinomial. Will need to check API.
        """

        def model(ctx: Any) -> Any:
            # This implementation will depend on Aleator's API
            # for multivariate distributions
            raise NotImplementedError(
                "Dirichlet-Multinomial not yet implemented. "
                "Waiting for Aleator API support for multivariate distributions."
            )

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "dirichlet_multinomial.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        alpha_prior = torch.tensor(self.alpha_prior)
        n_trials = self.n_trials

        def model(observations: torch.Tensor) -> None:
            # Prior
            theta = pyro.sample("theta", dist.Dirichlet(alpha_prior))

            # Likelihood
            pyro.sample("y", dist.Multinomial(n_trials, theta), obs=observations)

        return model

    def analytical_solution(self) -> AnalyticalResult:
        """Return analytical posterior parameters.

        Posterior: Dirichlet(α + y)
        """
        # Posterior parameters
        posterior_alpha = [a + y for a, y in zip(self.alpha_prior, self.observations, strict=False)]

        # Posterior mean: E[θᵢ] = αᵢ / Σαⱼ
        alpha_sum = sum(posterior_alpha)
        posterior_mean = np.array([a / alpha_sum for a in posterior_alpha])

        # Posterior variance: Var[θᵢ] = αᵢ(α₀ - αᵢ) / (α₀²(α₀ + 1))
        # where α₀ = Σαⱼ
        posterior_var = np.array([a * (alpha_sum - a) / (alpha_sum**2 * (alpha_sum + 1)) for a in posterior_alpha])
        posterior_std = np.sqrt(posterior_var)

        return AnalyticalResult(
            mean=posterior_mean,
            std=posterior_std,
        )

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return [f"theta[{i}]" for i in range(self.k_categories)]
