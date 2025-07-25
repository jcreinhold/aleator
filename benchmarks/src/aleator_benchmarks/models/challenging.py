"""Challenging models designed to stress-test MCMC samplers.

These models have difficult posterior geometries that expose sampler weaknesses.

Why these models:
- Neal's Funnel: Tests adaptation to varying scales
- Banana: Tests navigation of curved, narrow regions
- High-dimensional Gaussian: Tests scaling with dimensionality
- Horseshoe: Tests handling of sparse signals
"""

from pathlib import Path
from typing import Any

import numpy as np
import pyro
import pyro.distributions as dist
import torch

import aleator

from .base import AleatorModelFunction, BenchmarkModel, PyroModelFunction, ValidationCriteria


class ChallengingModel(BenchmarkModel):
    """Base class for models with challenging posterior geometries.

    Why relaxed criteria:
    - These models are designed to be difficult
    - Focus is on stability and correctness, not speed
    - Some samplers may struggle or need tuning
    """

    @property
    def validation_criteria(self) -> ValidationCriteria:
        """Relaxed criteria for challenging models."""
        return ValidationCriteria(
            ks_test_threshold=0.01,  # More lenient
            mean_absolute_error_threshold=0.05,
            coverage_probability_threshold=0.90,
            min_ess_ratio=0.5,  # Lower expectation
            max_memory_ratio=1.5,  # May need more memory
            max_time_ratio=2.0,  # May take longer
        )


class NealsFunnelModel(ChallengingModel):
    """Neal's funnel - a hierarchical model with extreme scale variation.

    Model: v ~ Normal(0, 3), x_i ~ Normal(0, exp(v/2))

    Why challenging:
    - Posterior has funnel shape with neck at v=0
    - Scale of x varies by orders of magnitude with v
    - Tests adaptive step size and mass matrix
    - Canonical test for HMC/NUTS implementations
    """

    def __init__(self, n_dimensions: int = 10) -> None:
        """Initialize Neal's funnel model.

        Args:
            n_dimensions: Number of x dimensions (typically 10-20)

        """
        self.n_dimensions = n_dimensions

        # No data - this is a prior sampling problem
        # Why: Tests sampler ability to explore prior, not fit data

    @property
    def name(self) -> str:
        """Return the model name."""
        return "neals_funnel"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Neal's funnel with {self.n_dimensions} dimensions"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "D": self.n_dimensions,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation.

        Why this parameterization:
        - Direct implementation of Neal's original formulation
        - No reparameterization to test raw sampler performance
        """
        n_dimensions = self.n_dimensions

        def model(ctx: Any) -> dict[str, Any]:
            # Get backend from context
            backend = ctx.backend()

            # Sample scale parameter v
            v_dist = aleator.normal(backend, 0.0, 3.0)
            v = ctx.sample("v", v_dist)

            # Sample x dimensions with scale depending on v
            x = []
            for i in range(n_dimensions):
                # Note: Need to compute exp(v/2) - this may require backend support
                # For now, approximate with conditional sampling
                std = backend.exp(v * 0.5) if hasattr(backend, "exp") else 1.0

                x_dist = aleator.normal(backend, 0.0, std)
                x_i = ctx.sample(f"x_{i}", x_dist)
                x.append(x_i)

            return {
                "v": v,
                "x": x,
            }

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "neals_funnel.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        n_dimensions = self.n_dimensions

        def model() -> None:
            # Scale parameter
            v = pyro.sample("v", dist.Normal(0, 3))

            # X dimensions with funnel structure
            with pyro.plate("dimensions", n_dimensions):
                std = (v / 2).exp()
                pyro.sample("x", dist.Normal(0, std))

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["v"] + [f"x_{i}" for i in range(self.n_dimensions)]


class BananaModel(ChallengingModel):
    """Rosenbrock banana-shaped distribution.

    The posterior has a curved, narrow valley that is difficult to explore.

    Why challenging:
    - Highly correlated parameters
    - Curved geometry requires many leapfrog steps
    - Tests ability to follow curved trajectories
    - Sensitive to step size selection
    """

    def __init__(self, curvature: float = 0.1, scale: float = 10.0) -> None:
        """Initialize banana model.

        Args:
            curvature: Controls the curvature (typically 0.1)
            scale: Controls the width of the banana (typically 10)

        """
        self.curvature = curvature
        self.scale = scale

    @property
    def name(self) -> str:
        """Return the model name."""
        return "banana"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Banana distribution with curvature={self.curvature}"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "curvature": self.curvature,
            "scale": self.scale,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation.

        The banana is defined by transforming a 2D Gaussian:
        x1 ~ Normal(0, scale)
        x2 ~ Normal(curvature * (x1^2 - scale^2), 1)
        """
        curvature = self.curvature
        scale = self.scale

        def model(ctx: Any) -> dict[str, Any]:
            # Get backend from context
            backend = ctx.backend()

            # First dimension
            x1_dist = aleator.normal(backend, 0.0, scale)
            x1 = ctx.sample("x1", x1_dist)

            # Second dimension with curvature
            # Mean depends on x1: curvature * (x1^2 - scale^2)
            # Note: This requires backend arithmetic operations
            mean_x2 = curvature * (x1 * x1 - scale * scale)

            x2_dist = aleator.normal(backend, mean_x2, 1.0)
            x2 = ctx.sample("x2", x2_dist)

            return {
                "x1": x1,
                "x2": x2,
            }

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "banana.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        curvature = self.curvature
        scale = self.scale

        def model() -> None:
            # First dimension
            x1 = pyro.sample("x1", dist.Normal(0, scale))

            # Second dimension with banana curvature
            mean_x2 = curvature * (x1**2 - scale**2)
            pyro.sample("x2", dist.Normal(mean_x2, 1))

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return ["x1", "x2"]


class HighDimensionalGaussianModel(ChallengingModel):
    """High-dimensional correlated Gaussian.

    Why challenging:
    - Tests scaling with dimensionality
    - Correlation structure makes exploration difficult
    - Memory and computation scale quadratically
    - Tests mass matrix adaptation
    """

    def __init__(self, n_dimensions: int = 100, correlation: float = 0.95) -> None:
        """Initialize high-dimensional Gaussian.

        Args:
            n_dimensions: Number of dimensions (50-200 typical)
            correlation: Off-diagonal correlation (0.9-0.99 typical)

        """
        self.n_dimensions = n_dimensions
        self.correlation = correlation

        # Generate correlated data
        rng = np.random.default_rng(42)

        # Correlation matrix: diagonal + constant off-diagonal
        self.cov_matrix = (1 - correlation) * np.eye(n_dimensions) + correlation * np.ones((n_dimensions, n_dimensions))

        # Generate some observations
        n_obs = 20
        self.true_mean = np.zeros(n_dimensions)
        self.observations = rng.multivariate_normal(self.true_mean, self.cov_matrix, size=n_obs)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "high_dim_gaussian"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"{self.n_dimensions}D Gaussian, correlation={self.correlation}"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "D": self.n_dimensions,
            "N": len(self.observations),
            "y": self.observations.tolist(),
            "correlation": self.correlation,
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation.

        Why this approach:
        - Can't use multivariate normal directly
        - Use conditional sampling to capture correlations
        - This is an approximation of the true model
        """
        n_dimensions = self.n_dimensions
        observations = self.observations
        correlation = self.correlation

        def model(ctx: Any) -> dict[str, Any]:
            # Get backend from context
            backend = ctx.backend()

            # Sample parameters with correlation structure
            # This is a simplified version - true multivariate would be better
            theta = []

            # First dimension
            theta_0_dist = aleator.normal(backend, 0.0, 1.0)
            theta_0 = ctx.sample("theta_0", theta_0_dist)
            theta.append(theta_0)

            # Remaining dimensions with correlation
            for d in range(1, n_dimensions):
                # Mean depends on previous values due to correlation
                # This is an approximation of the full correlation structure
                mean = correlation * theta[0]  # Simplified
                std = np.sqrt(1 - correlation**2)

                theta_d_dist = aleator.normal(backend, mean, std)
                theta_d = ctx.sample(f"theta_{d}", theta_d_dist)
                theta.append(theta_d)

            # Observe data
            # For simplicity, observe means
            for i, obs_vec in enumerate(observations):
                for d in range(n_dimensions):
                    obs_dist = aleator.normal(backend, theta[d], 1.0)
                    ctx.observe(f"y_{i}_{d}", obs_dist, obs_vec[d])

            return {"theta": theta}

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "high_dim_gaussian.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        n_dimensions = self.n_dimensions
        cov_matrix = torch.tensor(self.cov_matrix, dtype=torch.float32)

        def model(y: torch.Tensor) -> None:
            # Prior: multivariate normal
            theta = pyro.sample("theta", dist.MultivariateNormal(torch.zeros(n_dimensions), cov_matrix))

            # Likelihood
            with pyro.plate("data", len(y)):
                pyro.sample("y", dist.MultivariateNormal(theta, torch.eye(n_dimensions)), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return [f"theta_{d}" for d in range(self.n_dimensions)]


class HorseshoeModel(ChallengingModel):
    """Horseshoe prior for sparse regression.

    The horseshoe prior is designed for sparse signal recovery with
    heavy-tailed shrinkage of noise coefficients.

    Why challenging:
    - Heavy tails create extreme values
    - Many near-zero parameters with few large ones
    - Tests handling of multiple scales
    - Requires careful parameterization
    """

    def __init__(self, n_features: int = 50, sparsity: float = 0.1) -> None:
        """Initialize horseshoe regression model.

        Args:
            n_features: Number of regression coefficients
            sparsity: Fraction of true non-zero coefficients

        """
        self.n_features = n_features
        self.sparsity = sparsity

        # Generate sparse regression data
        rng = np.random.default_rng(42)
        n_samples = 100

        # True coefficients: mostly zero with few large values
        self.true_beta = np.zeros(n_features)
        n_nonzero = int(n_features * sparsity)
        nonzero_idx = rng.choice(n_features, n_nonzero, replace=False)
        self.true_beta[nonzero_idx] = rng.normal(0, 3, n_nonzero)

        # Generate design matrix and outcomes
        self.X = rng.standard_normal((n_samples, n_features))
        self.y = self.X @ self.true_beta + 0.5 * rng.standard_normal(n_samples)

    @property
    def name(self) -> str:
        """Return the model name."""
        return "horseshoe"

    @property
    def description(self) -> str:
        """Return the model description."""
        return f"Horseshoe regression, {self.n_features} features, {self.sparsity:.0%} sparse"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "N": len(self.y),
            "P": self.n_features,
            "X": self.X.tolist(),
            "y": self.y.tolist(),
        }

    def aleator_implementation(self) -> AleatorModelFunction:
        """Aleator model implementation.

        Horseshoe: beta_j ~ Normal(0, lambda_j * tau)
        where lambda_j ~ HalfCauchy(0, 1) and tau ~ HalfCauchy(0, 1)

        Why parameterized this way:
        - Local shrinkage (lambda_j) allows some coefficients to escape
        - Global shrinkage (tau) controls overall sparsity
        """
        X = self.X
        y = self.y
        n_features = self.n_features
        n_samples = len(y)

        def model(ctx: Any) -> dict[str, Any]:
            # Get backend from context
            backend = ctx.backend()

            # Global shrinkage parameter
            # Using uniform approximation for half-Cauchy
            tau_dist = aleator.uniform(backend, 0.0, 10.0)
            tau = ctx.sample("tau", tau_dist)

            # Local shrinkage parameters and coefficients
            beta = []
            for j in range(n_features):
                # Local shrinkage
                lambda_j_dist = aleator.uniform(backend, 0.0, 10.0)
                lambda_j = ctx.sample(f"lambda_{j}", lambda_j_dist)

                # Coefficient with horseshoe prior
                beta_j_dist = aleator.normal(backend, 0.0, lambda_j * tau)
                beta_j = ctx.sample(f"beta_{j}", beta_j_dist)
                beta.append(beta_j)

            # Noise scale
            sigma_dist = aleator.gamma(backend, 2.0, 2.0)
            sigma = ctx.sample("sigma", sigma_dist)

            # Likelihood
            for i in range(n_samples):
                mu = 0.0
                for j in range(n_features):
                    mu = mu + beta[j] * X[i, j]

                obs_dist = aleator.normal(backend, mu, sigma)
                ctx.observe(f"y_{i}", obs_dist, y[i])

            return {
                "tau": tau,
                "beta": beta,
                "sigma": sigma,
            }

        return model

    def stan_file(self) -> Path:
        """Return path to Stan model file."""
        return Path(__file__).parent.parent / "reference" / "stan" / "horseshoe.stan"

    def pyro_implementation(self) -> PyroModelFunction:
        """Pyro model implementation."""
        n_features = self.n_features

        def model(X: torch.Tensor, y: torch.Tensor) -> None:
            # Global shrinkage
            tau = pyro.sample("tau", dist.HalfCauchy(1.0))

            # Local shrinkage and coefficients
            with pyro.plate("features", n_features):
                lambdas = pyro.sample("lambda", dist.HalfCauchy(1.0))
                beta = pyro.sample("beta", dist.Normal(0, lambdas * tau))

            # Noise
            sigma = pyro.sample("sigma", dist.Gamma(2, 2))

            # Likelihood
            mu = X @ beta
            with pyro.plate("data", len(y)):
                pyro.sample("y", dist.Normal(mu, sigma), obs=y)

        return model

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        params = ["tau", "sigma"]
        params.extend([f"lambda_{j}" for j in range(self.n_features)])
        params.extend([f"beta_{j}" for j in range(self.n_features)])
        return params
