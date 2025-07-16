"""Standard benchmark models used across PPL evaluations."""

from pathlib import Path
from typing import Any

import numpy as np
import pyro
import pyro.distributions as dist
import torch

from .base import BenchmarkModel, ValidationCriteria


class StandardModel(BenchmarkModel):
    """Base class for standard (non-conjugate) benchmark models."""

    @property
    def validation_criteria(self) -> ValidationCriteria:
        """Standard criteria for non-conjugate models."""
        return ValidationCriteria()


class EightSchoolsModel(StandardModel):
    """The famous Eight Schools hierarchical model."""

    def __init__(self) -> None:
        # Classic Eight Schools data
        self.school_effects = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
        self.school_ses = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
        self.num_schools = len(self.school_effects)

    @property
    def name(self) -> str:
        return "eight_schools"

    @property
    def description(self) -> str:
        return "Eight Schools hierarchical model (Rubin, 1981)"

    def get_data(self) -> dict[str, Any]:
        return {
            "J": self.num_schools,
            "y": self.school_effects.tolist(),
            "sigma": self.school_ses.tolist(),
        }

    def aleator_implementation(self) -> Any:
        """Aleator model implementation."""

        def model(ctx: Any) -> dict[str, float]:
            # Hyperpriors
            mu = ctx.sample("mu", "Normal(0, 5)")
            tau = ctx.sample("tau", "HalfCauchy(0, 5)")

            # School effects
            theta = []
            for j in range(self.num_schools):
                theta_raw = ctx.sample(f"theta_raw_{j}", "Normal(0, 1)")
                theta_j = mu + tau * theta_raw
                theta.append(theta_j)

                # Observed school effects
                ctx.observe(f"y_{j}", f"Normal({theta_j}, {self.school_ses[j]})", self.school_effects[j])

            return {
                "mu": mu,
                "tau": tau,
                "theta": theta,
            }

        return model

    def stan_file(self) -> Path:
        return Path(__file__).parent.parent / "reference" / "stan" / "eight_schools.stan"

    def pyro_implementation(self) -> Any:
        """Pyro model implementation."""

        def model(y: torch.Tensor, sigma: torch.Tensor) -> None:
            # Hyperpriors
            mu = pyro.sample("mu", dist.Normal(0, 5))
            tau = pyro.sample("tau", dist.HalfCauchy(5))

            # Non-centered parameterization
            with pyro.plate("schools", self.num_schools):
                theta_raw = pyro.sample("theta_raw", dist.Normal(0, 1))
                theta = mu + tau * theta_raw
                pyro.sample("y", dist.Normal(theta, sigma), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        return ["mu", "tau"] + [f"theta_raw_{j}" for j in range(self.num_schools)]


class LogisticRegressionModel(StandardModel):
    """Bayesian logistic regression."""

    def __init__(self, n_features: int = 3, n_observations: int = 100) -> None:
        self.n_features = n_features
        self.n_observations = n_observations

        # Generate synthetic data
        np.random.seed(42)
        self.X = np.random.randn(n_observations, n_features)
        true_beta = np.array([0.5, -1.2, 0.8])[:n_features]
        logits = self.X @ true_beta
        probs = 1 / (1 + np.exp(-logits))
        self.y = np.random.binomial(1, probs)

    @property
    def name(self) -> str:
        return "logistic_regression"

    @property
    def description(self) -> str:
        return f"Bayesian logistic regression with {self.n_features} features, {self.n_observations} observations"

    def get_data(self) -> dict[str, Any]:
        return {
            "N": self.n_observations,
            "K": self.n_features,
            "X": self.X.tolist(),
            "y": self.y.tolist(),
        }

    def aleator_implementation(self) -> Any:
        """Aleator model implementation."""

        def model(ctx: Any) -> np.ndarray:
            # Priors for coefficients
            beta = []
            for k in range(self.n_features):
                beta_k = ctx.sample(f"beta_{k}", "Normal(0, 2.5)")
                beta.append(beta_k)

            # Likelihood
            for i in range(self.n_observations):
                logit = sum(self.X[i, k] * beta[k] for k in range(self.n_features))
                prob = 1 / (1 + np.exp(-logit))  # Sigmoid
                ctx.observe(f"y_{i}", f"Bernoulli({prob})", self.y[i])

            return np.array(beta)

        return model

    def stan_file(self) -> Path:
        return Path(__file__).parent.parent / "reference" / "stan" / "logistic_regression.stan"

    def pyro_implementation(self) -> Any:
        """Pyro model implementation."""

        def model(X: torch.Tensor, y: torch.Tensor) -> None:
            # Priors
            beta = pyro.sample("beta", dist.Normal(0, 2.5).expand([self.n_features]))

            # Likelihood
            logits = X @ beta
            with pyro.plate("observations", self.n_observations):
                pyro.sample("y", dist.Bernoulli(logits=logits), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        return [f"beta_{k}" for k in range(self.n_features)]


class LinearRegressionModel(StandardModel):
    """Bayesian linear regression with unknown variance."""

    def __init__(self, n_features: int = 2, n_observations: int = 50) -> None:
        self.n_features = n_features
        self.n_observations = n_observations

        # Generate synthetic data
        np.random.seed(42)
        self.X = np.random.randn(n_observations, n_features)
        true_beta = np.array([2.0, -1.5])[:n_features]
        true_sigma = 0.5
        self.y = self.X @ true_beta + np.random.normal(0, true_sigma, n_observations)

    @property
    def name(self) -> str:
        return "linear_regression"

    @property
    def description(self) -> str:
        return f"Bayesian linear regression with {self.n_features} features, {self.n_observations} observations"

    def get_data(self) -> dict[str, Any]:
        return {
            "N": self.n_observations,
            "K": self.n_features,
            "X": self.X.tolist(),
            "y": self.y.tolist(),
        }

    def aleator_implementation(self) -> Any:
        """Aleator model implementation."""

        def model(ctx: Any) -> dict[str, Any]:
            # Priors
            alpha = ctx.sample("alpha", "Normal(0, 10)")  # Intercept
            beta = []
            for k in range(self.n_features):
                beta_k = ctx.sample(f"beta_{k}", "Normal(0, 2.5)")
                beta.append(beta_k)
            sigma = ctx.sample("sigma", "HalfNormal(0, 1)")

            # Likelihood
            for i in range(self.n_observations):
                mu = alpha + sum(self.X[i, k] * beta[k] for k in range(self.n_features))
                ctx.observe(f"y_{i}", f"Normal({mu}, {sigma})", self.y[i])

            return {
                "alpha": alpha,
                "beta": np.array(beta),
                "sigma": sigma,
            }

        return model

    def stan_file(self) -> Path:
        return Path(__file__).parent.parent / "reference" / "stan" / "linear_regression.stan"

    def pyro_implementation(self) -> Any:
        """Pyro model implementation."""

        def model(X: torch.Tensor, y: torch.Tensor) -> None:
            # Priors
            alpha = pyro.sample("alpha", dist.Normal(0, 10))
            beta = pyro.sample("beta", dist.Normal(0, 2.5).expand([self.n_features]))
            sigma = pyro.sample("sigma", dist.HalfNormal(1))

            # Likelihood
            mu = alpha + X @ beta
            with pyro.plate("observations", self.n_observations):
                pyro.sample("y", dist.Normal(mu, sigma), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        return ["alpha"] + [f"beta_{k}" for k in range(self.n_features)] + ["sigma"]
