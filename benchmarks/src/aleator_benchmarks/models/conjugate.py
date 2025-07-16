"""Conjugate prior models with analytical solutions."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pyro
import pyro.distributions as dist
import torch

from .base import AleatorModelFunction, AnalyticalResult, BenchmarkModel, PyroModelFunction, ValidationCriteria


class ConjugateModel(BenchmarkModel):
    """Base class for models with conjugate priors and analytical solutions."""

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
    """Beta-Bernoulli conjugate model for coin flipping."""

    def __init__(self, alpha_prior: float = 2.0, beta_prior: float = 2.0) -> None:
        """Initialize Beta-Bernoulli model with given priors."""
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior

        # Simulated coin flip data: 7 successes, 3 failures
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
        """Aleator model implementation."""

        def model(ctx: Any) -> float:
            # Sample theta from Beta prior
            # Note: This will be implemented with aleator_py bindings
            theta = ctx.sample("theta", f"Beta({self.alpha_prior}, {self.beta_prior})")

            # Observe coin flips
            for i, obs in enumerate(self.observations):
                ctx.observe(f"y_{i}", f"Bernoulli({theta})", obs)

            return cast("float", theta)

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
        """Exact Beta posterior."""
        mean = self.alpha_post / (self.alpha_post + self.beta_post)
        variance = (self.alpha_post * self.beta_post) / (
            (self.alpha_post + self.beta_post) ** 2 * (self.alpha_post + self.beta_post + 1)
        )
        std = np.sqrt(variance)

        # Compute percentiles using Beta distribution
        from scipy.stats import beta

        beta_dist = beta(self.alpha_post, self.beta_post)
        percentiles = {
            2.5: beta_dist.ppf(0.025),
            25.0: beta_dist.ppf(0.25),
            50.0: beta_dist.ppf(0.5),
            75.0: beta_dist.ppf(0.75),
            97.5: beta_dist.ppf(0.975),
        }

        return AnalyticalResult(
            mean=mean,
            std=std,
            percentiles=percentiles,
            log_marginal_likelihood=None,  # Could compute if needed
        )

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["theta"]


class NormalNormalModel(ConjugateModel):
    """Normal likelihood with Normal prior (known variance)."""

    def __init__(
        self,
        prior_mean: float = 0.0,
        prior_std: float = 10.0,
        likelihood_std: float = 1.0,
    ) -> None:
        """Initialize Normal-Normal model with given parameters."""
        self.prior_mean = prior_mean
        self.prior_std = prior_std
        self.likelihood_std = likelihood_std

        # Simulated data
        rng = np.random.default_rng(42)
        true_mean = 2.5
        self.observations = rng.normal(true_mean, likelihood_std, 20)

        # Analytical posterior
        prior_precision = 1 / (prior_std**2)
        likelihood_precision = len(self.observations) / (likelihood_std**2)

        self.post_precision = prior_precision + likelihood_precision
        self.post_variance = 1 / self.post_precision
        self.post_std = np.sqrt(self.post_variance)
        self.post_mean = (
            prior_precision * prior_mean + likelihood_precision * np.mean(self.observations)
        ) / self.post_precision

    @property
    def name(self) -> str:
        """Return the model name."""
        return "normal_normal"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Normal({self.prior_mean}, {self.prior_std}) prior with {len(self.observations)} observations"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": len(self.observations),
            "y": self.observations.tolist(),
            "prior_mean": self.prior_mean,
            "prior_std": self.prior_std,
            "sigma": self.likelihood_std,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation."""

        def model(ctx: Any) -> float:
            # Sample mu from Normal prior
            mu = ctx.sample("mu", f"Normal({self.prior_mean}, {self.prior_std})")

            # Observe data points
            for i, obs in enumerate(self.observations):
                ctx.observe(f"y_{i}", f"Normal({mu}, {self.likelihood_std})", obs)

            return cast("float", mu)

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
            # Normal prior
            mu = pyro.sample("mu", dist.Normal(prior_mean, prior_std))

            # Observed data
            with pyro.plate("observations", len(observations)):
                pyro.sample("y", dist.Normal(mu, likelihood_std), obs=observations)

        return model

    def analytical_solution(self) -> AnalyticalResult:
        """Exact Normal posterior."""
        from scipy.stats import norm

        norm_dist = norm(self.post_mean, self.post_std)
        percentiles = {
            2.5: norm_dist.ppf(0.025),
            25.0: norm_dist.ppf(0.25),
            50.0: norm_dist.ppf(0.5),
            75.0: norm_dist.ppf(0.75),
            97.5: norm_dist.ppf(0.975),
        }

        return AnalyticalResult(
            mean=float(self.post_mean),
            std=float(self.post_std),
            percentiles=percentiles,
        )

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["mu"]


class GammaExponentialModel(ConjugateModel):
    """Gamma prior with Exponential likelihood."""

    def __init__(self, alpha_prior: float = 2.0, beta_prior: float = 1.0) -> None:
        """Initialize Gamma-Exponential model with given priors."""
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior

        # Simulated exponential data (waiting times)
        rng = np.random.default_rng(42)
        true_rate = 1.5
        self.observations = rng.exponential(1 / true_rate, 15)

        # Analytical posterior: Gamma(alpha + n, beta + sum(x))
        self.alpha_post = alpha_prior + len(self.observations)
        self.beta_post = beta_prior + np.sum(self.observations)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "gamma_exponential"

    @property
    def description(self) -> str:
        """Return the model description."""
        return (
            f"Gamma({self.alpha_prior}, {self.beta_prior}) prior with {len(self.observations)} exponential observations"
        )

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": len(self.observations),
            "y": self.observations.tolist(),
            "alpha_prior": self.alpha_prior,
            "beta_prior": self.beta_prior,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation."""

        def model(ctx: Any) -> float:
            # Sample rate from Gamma prior
            rate = ctx.sample("rate", f"Gamma({self.alpha_prior}, {self.beta_prior})")

            # Observe exponential waiting times
            for i, obs in enumerate(self.observations):
                ctx.observe(f"y_{i}", f"Exponential({rate})", obs)

            return cast("float", rate)

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "gamma_exponential.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        alpha_prior = self.alpha_prior
        beta_prior = self.beta_prior

        def model(observations: torch.Tensor) -> None:
            # Gamma prior
            rate = pyro.sample("rate", dist.Gamma(alpha_prior, beta_prior))

            # Observed exponential data
            with pyro.plate("observations", len(observations)):
                pyro.sample("y", dist.Exponential(rate), obs=observations)

        return model

    def analytical_solution(self) -> AnalyticalResult:
        """Exact Gamma posterior."""
        mean = self.alpha_post / self.beta_post
        variance = self.alpha_post / (self.beta_post**2)
        std = np.sqrt(variance)

        from scipy.stats import gamma

        gamma_dist = gamma(self.alpha_post, scale=1 / self.beta_post)
        percentiles = {
            2.5: gamma_dist.ppf(0.025),
            25.0: gamma_dist.ppf(0.25),
            50.0: gamma_dist.ppf(0.5),
            75.0: gamma_dist.ppf(0.75),
            97.5: gamma_dist.ppf(0.975),
        }

        return AnalyticalResult(
            mean=mean,
            std=std,
            percentiles=percentiles,
        )

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["rate"]
