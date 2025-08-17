"""Standard benchmark models used across PPL evaluations.

These models are commonly used in the PPL literature for comparing samplers.

Why these models:
- Eight Schools: Classic hierarchical model with funnel geometry
- Logistic Regression: Binary classification with real-world relevance
- Linear Regression: Continuous outcomes with interpretable parameters
- Hierarchical Linear Model: Multi-level structure common in applied stats
"""

from pathlib import Path
from typing import Any

import numpy as np
import pyro
import pyro.distributions as dist
import torch

import aleator

from .base import AleatorModelFunction, BenchmarkModel, PyroModelFunction, ValidationCriteria


class StandardModel(BenchmarkModel):
    """Base class for standard (non-conjugate) benchmark models.

    Why less strict criteria than conjugate models:
    - No analytical solution for exact comparison
    - More complex posterior geometries
    - Focus on cross-platform consistency
    """

    @property
    def validation_criteria(self) -> ValidationCriteria:
        """Standard criteria for non-conjugate models."""
        return ValidationCriteria()


class EightSchoolsModel(StandardModel):
    """The famous Eight Schools hierarchical model.

    This model has become a standard benchmark due to its challenging
    posterior geometry (funnel shape) that tests sampler robustness.

    Why this model:
    - Hierarchical structure common in applied statistics
    - Funnel geometry challenges naive samplers
    - Well-studied with known behavior
    - Tests both centered and non-centered parameterizations
    """

    def __init__(self) -> None:
        """Initialize Eight Schools model with classic data."""
        # Classic Eight Schools data from Rubin (1981)
        # Why this data: Real study of coaching effects on SAT scores
        self.school_effects = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
        self.school_ses = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
        self.num_schools = len(self.school_effects)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "eight_schools"

    @property
    def description(self) -> str:
        """Return the model description."""
        return "Eight Schools hierarchical model (Rubin, 1981)"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "J": self.num_schools,
            "y": self.school_effects.tolist(),
            "sigma": self.school_ses.tolist(),
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation using non-centered parameterization.

        The non-centered parameterization helps avoid the funnel geometry that
        causes problems for many MCMC samplers.
        """
        # Capture data in closure
        school_effects = self.school_effects
        school_ses = self.school_ses
        num_schools = self.num_schools

        def model(ctx: Any) -> Any:
            # Import lazy distributions for NUTS
            from aleator.lazy_distributions import Normal
            
            # Population mean - weakly informative prior
            mu = ctx.sample("mu", Normal(0.0, 10.0))

            # Population scale - half-Cauchy(5) approximated by half-normal
            # Note: half-Cauchy would be ideal but using half-normal for simplicity
            tau_raw = ctx.sample("tau_raw", Normal(0.0, 5.0))
            tau = abs(tau_raw)  # Ensure positive

            # Non-centered parameterization for school effects
            # This avoids the funnel and improves sampling
            theta_raw = []
            for i in range(num_schools):
                theta_raw_i = ctx.sample(f"theta_raw_{i}", Normal(0.0, 1.0))
                theta_raw.append(theta_raw_i)

            # Transform to centered parameterization
            for i in range(num_schools):
                theta_i = mu + tau * theta_raw[i]
                # Observe school effects
                ctx.observe(f"obs_{i}", Normal(theta_i, school_ses[i]), school_effects[i])

            # Return population mean as the primary parameter of interest
            return mu

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "eight_schools.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        num_schools = self.num_schools

        def model(y: torch.Tensor, sigma: torch.Tensor) -> None:
            # Hyperpriors
            mu = pyro.sample("mu", dist.Normal(0, 5))
            tau = pyro.sample("tau", dist.HalfCauchy(5))

            # Non-centered parameterization
            with pyro.plate("schools", num_schools):
                theta_raw = pyro.sample("theta_raw", dist.Normal(0, 1))
                theta = mu + tau * theta_raw
                pyro.sample("y", dist.Normal(theta, sigma), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["mu", "tau"] + [f"theta_raw_{j}" for j in range(self.num_schools)]


class LogisticRegressionModel(StandardModel):
    """Bayesian logistic regression for binary classification.

    Why this model:
    - Ubiquitous in machine learning and statistics
    - Tests handling of discrete outcomes
    - Non-conjugate but well-understood
    - Scales to high dimensions
    """

    def __init__(self, n_features: int = 5, n_samples: int = 100) -> None:
        """Initialize logistic regression model with synthetic data.

        Why synthetic data:
        - Controllable difficulty via feature correlation
        - Known true parameters for validation
        - Easy to scale for performance testing
        """
        self.n_features = n_features
        self.n_samples = n_samples

        # Generate synthetic classification data
        rng = np.random.default_rng(42)

        # True coefficients
        # Why these values: Mix of important and unimportant features
        self.true_beta = np.array([1.5, -2.0, 0.5, 0.0, -1.0][:n_features])
        self.true_intercept = 0.5

        # Generate correlated features
        # Why correlation: More realistic and challenging
        mean = np.zeros(n_features)
        cov = 0.3 * np.ones((n_features, n_features)) + 0.7 * np.eye(n_features)
        self.X = rng.multivariate_normal(mean, cov, size=n_samples)

        # Generate outcomes
        logits = self.X @ self.true_beta + self.true_intercept
        probs = 1 / (1 + np.exp(-logits))
        self.y = rng.binomial(1, probs)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "logistic_regression"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Logistic regression with {self.n_features} features, {self.n_samples} samples"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": self.n_samples,
            "K": self.n_features,
            "X": self.X.tolist(),
            "y": self.y.tolist(),
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation for logistic regression."""
        X = self.X
        y = self.y
        n_features = self.n_features
        n_samples = self.n_samples

        def model(ctx: Any) -> Any:
            # Prior on intercept
            alpha = ctx.sample("alpha", aleator.normal(0.0, 2.0))

            # Priors on coefficients
            beta = []
            for k in range(n_features):
                beta_k = ctx.sample(f"beta_{k}", aleator.normal(0.0, 1.0))
                beta.append(beta_k)

            # Likelihood
            for i in range(n_samples):
                # Compute logit
                logit = alpha
                for k in range(n_features):
                    logit = logit + beta[k] * X[i, k]

                # Convert to probability
                p = 1.0 / (1.0 + np.exp(-logit))

                # Observe outcome
                ctx.observe(f"y_{i}", aleator.bernoulli(p), float(y[i]))

            # Return intercept as primary parameter
            return alpha

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "logistic_regression.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        n_features = self.n_features

        def model(X: torch.Tensor, y: torch.Tensor) -> None:
            # Priors
            alpha = pyro.sample("alpha", dist.Normal(0, 5))
            beta = pyro.sample("beta", dist.Normal(0, 2.5).expand([n_features]))

            # Likelihood
            logits = X @ beta + alpha
            with pyro.plate("data", len(y)):
                pyro.sample("y", dist.Bernoulli(logits=logits), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["alpha"] + [f"beta_{k}" for k in range(self.n_features)]


class LinearRegressionModel(StandardModel):
    """Bayesian linear regression with unknown variance.

    Why this model:
    - Foundation of many statistical analyses
    - Tests continuous outcomes with noise estimation
    - Allows validation of variance parameter sampling
    - Natural baseline for regression problems
    """

    def __init__(self, n_features: int = 4, n_samples: int = 50) -> None:
        """Initialize linear regression model with synthetic data."""
        self.n_features = n_features
        self.n_samples = n_samples

        # Generate synthetic regression data
        rng = np.random.default_rng(42)

        # True parameters
        self.true_beta = np.array([2.0, -1.5, 0.8, -0.3][:n_features])
        self.true_intercept = 1.0
        self.true_sigma = 0.5

        # Generate features
        self.X = rng.standard_normal((n_samples, n_features))

        # Generate outcomes with noise
        self.y = self.X @ self.true_beta + self.true_intercept + self.true_sigma * rng.standard_normal(n_samples)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "linear_regression"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Linear regression with {self.n_features} features, unknown variance"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": self.n_samples,
            "K": self.n_features,
            "X": self.X.tolist(),
            "y": self.y.tolist(),
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation using current API."""
        X = self.X
        y = self.y
        n_features = self.n_features
        n_samples = self.n_samples

        def model(ctx: Any) -> Any:
            # Prior on intercept
            alpha = ctx.sample("alpha", aleator.normal(0.0, 10.0))

            # Priors on coefficients
            beta = []
            for k in range(n_features):
                beta_k = ctx.sample(f"beta_{k}", aleator.normal(0.0, 5.0))
                beta.append(beta_k)

            # Prior on noise standard deviation
            # Why Gamma(2, 2): Weakly informative, keeps sigma reasonable
            sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))

            # Likelihood
            for i in range(n_samples):
                # Compute mean
                mu = alpha
                for k in range(n_features):
                    mu = mu + beta[k] * X[i, k]

                # Observe outcome
                ctx.observe(f"y_{i}", aleator.normal(mu, sigma), y[i])

            # Return primary parameter of interest (intercept)
            return alpha

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "linear_regression.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        n_features = self.n_features

        def model(X: torch.Tensor, y: torch.Tensor) -> None:
            # Priors
            alpha = pyro.sample("alpha", dist.Normal(0, 10))
            beta = pyro.sample("beta", dist.Normal(0, 5).expand([n_features]))
            sigma = pyro.sample("sigma", dist.Gamma(2, 2))

            # Likelihood
            mu = X @ beta + alpha
            with pyro.plate("data", len(y)):
                pyro.sample("y", dist.Normal(mu, sigma), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["alpha", "sigma"] + [f"beta_{k}" for k in range(self.n_features)]


class HierarchicalLinearModel(StandardModel):
    """Hierarchical linear model (mixed effects).

    Why this model:
    - Common in applied statistics (longitudinal, clustered data)
    - Tests sampling of multiple variance components
    - Natural extension of linear regression
    - Important for medical, educational, and social science applications
    """

    def __init__(self, n_groups: int = 10, n_per_group: int = 5) -> None:
        """Initialize hierarchical model with grouped data.

        Structure: y_ij = alpha + u_i + beta * x_ij + e_ij
        where u_i ~ N(0, tau^2) are group effects
        """
        self.n_groups = n_groups
        self.n_per_group = n_per_group
        self.n_total = n_groups * n_per_group

        # Generate hierarchical data
        rng = np.random.default_rng(42)

        # True parameters
        self.true_alpha = 2.0  # Global intercept
        self.true_beta = 1.5  # Slope
        self.true_tau = 0.8  # Group-level SD
        self.true_sigma = 0.5  # Residual SD

        # Generate group effects
        self.true_group_effects = rng.normal(0, self.true_tau, n_groups)

        # Generate data
        self.X = []
        self.y = []
        self.group = []

        for i in range(n_groups):
            for _ in range(n_per_group):
                x = rng.normal(0, 1)
                group_mean = self.true_alpha + self.true_group_effects[i]
                y = group_mean + self.true_beta * x + rng.normal(0, self.true_sigma)

                self.X.append(x)
                self.y.append(y)
                self.group.append(i)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "hierarchical_linear"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Hierarchical linear model with {self.n_groups} groups"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": self.n_total,
            "J": self.n_groups,
            "group": self.group,
            "X": self.X,
            "y": self.y,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation.

        Why this parameterization:
        - Partial pooling of group effects
        - Separate variance components
        - Non-centered for better geometry
        """
        X = self.X
        y = self.y
        group = self.group
        n_groups = self.n_groups
        n_total = self.n_total

        def model(ctx: Any) -> Any:
            # Global parameters
            alpha = ctx.sample("alpha", aleator.normal(0.0, 5.0))
            beta = ctx.sample("beta", aleator.normal(0.0, 2.0))

            # Variance components
            tau = ctx.sample("tau", aleator.gamma(2.0, 2.0))
            sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))

            # Group effects (non-centered)
            u_raw = []
            for j in range(n_groups):
                u_raw_j = ctx.sample(f"u_raw_{j}", aleator.normal(0.0, 1.0))
                u_raw.append(u_raw_j)

            # Likelihood
            for i in range(n_total):
                group_idx = group[i]
                # Transform to centered parameterization
                u_j = tau * u_raw[group_idx]
                mu = alpha + u_j + beta * X[i]

                ctx.observe(f"y_{i}", aleator.normal(mu, sigma), y[i])

            # Return global intercept as primary parameter
            return alpha

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        # This would need to be created
        return Path(__file__).parent.parent / "reference" / "stan" / "hierarchical_linear.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        n_groups = self.n_groups

        def model(X: torch.Tensor, y: torch.Tensor, group: torch.Tensor) -> None:
            # Global parameters
            alpha = pyro.sample("alpha", dist.Normal(0, 5))
            beta = pyro.sample("beta", dist.Normal(0, 2))

            # Variance components
            tau = pyro.sample("tau", dist.Gamma(2, 2))
            sigma = pyro.sample("sigma", dist.Gamma(2, 2))

            # Group effects
            with pyro.plate("groups", n_groups):
                u_raw = pyro.sample("u_raw", dist.Normal(0, 1))

            # Likelihood
            with pyro.plate("data", len(y)):
                group_effect = u_raw[group.long()] * tau
                mu = alpha + group_effect + beta * X
                pyro.sample("y", dist.Normal(mu, sigma), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["alpha", "beta", "tau", "sigma"] + [f"u_raw_{j}" for j in range(self.n_groups)]
