"""Sequential Monte Carlo (SMC) benchmark models.

These models are designed to compare Aleator's SMC implementation against
Pyro's particle filtering capabilities.

Why these models:
1. State-space models are SMC's primary use case
2. Clear performance metrics (ESS, marginal likelihood)
3. Fair comparison with same model structure
4. Focus on online/streaming inference scenarios
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pyro
import pyro.distributions as dist
import torch

import aleator

from .base import BenchmarkModel


class LinearGaussianSSM(BenchmarkModel):
    """Linear Gaussian State Space Model.

    This is the canonical benchmark for SMC algorithms:
    - State transition: x[t] = A * x[t-1] + N(0, Q)
    - Observation: y[t] = H * x[t] + N(0, R)

    Why this model:
    - Has analytical solution (Kalman filter) for validation
    - Tests basic SMC functionality
    - Common in tracking, time series analysis
    """

    def __init__(
        self,
        n_timesteps: int = 50,
        state_dim: int = 2,
        obs_dim: int = 1,
        transition_noise: float = 0.1,
        observation_noise: float = 0.5,
    ):
        """Initialize Linear Gaussian SSM."""
        self.n_timesteps = n_timesteps
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.transition_noise = transition_noise
        self.observation_noise = observation_noise

        # Simple transition matrix (e.g., position-velocity for tracking)
        self.A = np.array([[1.0, 0.1], [0.0, 0.95]]) if state_dim == 2 else np.eye(state_dim)
        self.H = np.array([[1.0, 0.0]]) if state_dim == 2 and obs_dim == 1 else np.eye(obs_dim, state_dim)

        # Generate synthetic observations
        self._generate_data()

    def _generate_data(self) -> None:
        """Generate synthetic observations from the model."""
        rng = np.random.default_rng(42)

        # True states
        self.true_states = []
        x = rng.normal(0, 1, self.state_dim)  # Initial state

        for _ in range(self.n_timesteps):
            x = self.A @ x + rng.normal(0, self.transition_noise, self.state_dim)
            self.true_states.append(x.copy())

        # Observations
        self.observations = []
        for x in self.true_states:
            y = self.H @ x + rng.normal(0, self.observation_noise, self.obs_dim)
            self.observations.append(float(y[0]) if self.obs_dim == 1 else y.tolist())

    @property
    def name(self) -> str:
        """Return model name."""
        return f"linear_gaussian_ssm_{self.state_dim}d"

    @property
    def description(self) -> str:
        """Return model description."""
        return f"Linear Gaussian SSM: {self.state_dim}D state, {self.n_timesteps} timesteps"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "observations": self.observations,
            "true_states": self.true_states,
            "A": self.A.tolist(),
            "H": self.H.tolist(),
            "transition_noise": self.transition_noise,
            "observation_noise": self.observation_noise,
        }

    def aleator_implementation(self) -> Callable[[Any, float, Any, int], float]:
        """Aleator SMC implementation.

        Why this implementation:
        - Uses Aleator's SMC context for proper weight tracking
        - Scalar-first design for efficiency
        - Direct state tracking without tensor overhead
        - Proper state-space model with state transitions
        """
        A = self.A[0, 0] if self.state_dim == 1 else self.A
        H = self.H[0, 0] if self.obs_dim == 1 else self.H
        transition_noise = self.transition_noise
        observation_noise = self.observation_noise

        def model(ctx: Any, obs: float, prev_state: Any, t: int) -> float:
            if prev_state is None:
                # Initial state prior
                state = ctx.sample("state", aleator.normal(0.0, 1.0))
            else:
                # State transition
                state_mean = A * prev_state if self.state_dim == 1 else A[0, 0] * prev_state
                state = ctx.sample("state", aleator.normal(state_mean, transition_noise))

            # Observation model
            obs_mean = H * state if self.state_dim == 1 else state
            ctx.observe(f"y_{t}", aleator.normal(obs_mean, observation_noise), obs)

            return state

        return model

    def pyro_implementation(self) -> tuple[type, type]:
        """Pyro SMC implementation using SMCFilter."""
        transition_noise = self.transition_noise
        observation_noise = self.observation_noise
        A_tensor = torch.tensor(self.A, dtype=torch.float32)
        H_tensor = torch.tensor(self.H, dtype=torch.float32)

        class LinearGaussianModel:
            """Pyro model for SMC filtering."""

            def init(self, initial: torch.Tensor | None = None) -> torch.Tensor:
                """Initialize the model."""
                self.t = 0
                if initial is None:
                    # Initial state prior
                    return pyro.sample(
                        "x_0", dist.MultivariateNormal(torch.zeros(self.state_dim), torch.eye(self.state_dim))
                    )
                return initial

            def step(self, y: torch.Tensor) -> torch.Tensor:
                """Take one step in the state space model."""
                self.t += 1

                # State transition
                x_prev = pyro.sample(f"x_{self.t - 1}", dist.Delta(torch.zeros(self.state_dim)))
                x_mean = torch.matmul(A_tensor, x_prev)
                x = pyro.sample(
                    f"x_{self.t}", dist.MultivariateNormal(x_mean, transition_noise**2 * torch.eye(self.state_dim))
                )

                # Observation
                y_mean = torch.matmul(H_tensor, x)
                pyro.sample(f"y_{self.t}", dist.Normal(y_mean, observation_noise), obs=y)

                return x

        class LinearGaussianGuide:
            """Pyro guide (proposal distribution) for SMC."""

            def init(self, initial: torch.Tensor | None = None) -> torch.Tensor:
                """Initialize the guide."""
                self.t = 0
                if initial is None:
                    return pyro.sample(
                        "x_0", dist.MultivariateNormal(torch.zeros(self.state_dim), torch.eye(self.state_dim))
                    )
                return initial

            def step(self, y: torch.Tensor) -> torch.Tensor:
                """Propose next state."""
                self.t += 1
                # Simple proposal: use transition model
                x_prev = pyro.sample(f"x_{self.t - 1}", dist.Delta(torch.zeros(self.state_dim)))
                x_mean = torch.matmul(A_tensor, x_prev)
                x = pyro.sample(
                    f"x_{self.t}", dist.MultivariateNormal(x_mean, transition_noise**2 * torch.eye(self.state_dim))
                )
                return x

        self.state_dim = self.state_dim  # Store for model/guide
        return LinearGaussianModel(), LinearGaussianGuide()

    def expected_parameters(self) -> list[str]:
        """Return expected parameter names."""
        return [f"x_{t}" for t in range(self.n_timesteps)]

    @property
    def stan_file(self) -> str:
        """Not implemented for SMC models."""
        return ""

    @property
    def validation_criteria(self) -> dict[str, Any]:
        """Validation criteria for Linear Gaussian SSM."""
        return {
            "type": "smc",
            "ess_threshold": 0.3,  # ESS should be at least 30% of particles
            "log_ml_tolerance": 1.0,  # Log marginal likelihood tolerance
        }


class NonlinearSSM(BenchmarkModel):
    """Nonlinear State Space Model.

    A more challenging model with nonlinear dynamics:
    - State transition: x[t] = f(x[t-1]) + N(0, Q)
    - Observation: y[t] = g(x[t]) + N(0, R)

    Why this model:
    - No analytical solution, requires SMC
    - Tests particle degeneracy handling
    - Common in robotics, finance
    """

    def __init__(
        self,
        n_timesteps: int = 30,
        transition_noise: float = 0.1,
        observation_noise: float = 0.5,
    ):
        """Initialize Nonlinear SSM."""
        self.n_timesteps = n_timesteps
        self.transition_noise = transition_noise
        self.observation_noise = observation_noise

        # Generate synthetic observations
        self._generate_data()

    def _generate_data(self) -> None:
        """Generate synthetic observations from nonlinear model."""
        rng = np.random.default_rng(42)

        # Nonlinear functions
        def f(x: float) -> float:
            """Nonlinear state transition."""
            return x / 2 + 25 * x / (1 + x**2) + 8 * np.cos(1.2 * self.t)

        def g(x: float) -> float:
            """Nonlinear observation function."""
            return x**2 / 20

        # True states
        self.true_states = []
        x = rng.normal(0, 1)  # Initial state

        for t in range(self.n_timesteps):
            self.t = t
            x = f(x) + rng.normal(0, self.transition_noise)
            self.true_states.append(x)

        # Observations
        self.observations = []
        for x in self.true_states:
            y = g(x) + rng.normal(0, self.observation_noise)
            self.observations.append(float(y))

    @property
    def name(self) -> str:
        """Return model name."""
        return "nonlinear_ssm"

    @property
    def description(self) -> str:
        """Return model description."""
        return f"Nonlinear SSM: {self.n_timesteps} timesteps"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "observations": self.observations,
            "true_states": self.true_states,
            "transition_noise": self.transition_noise,
            "observation_noise": self.observation_noise,
        }

    def aleator_implementation(self) -> Callable[[Any, float, Any, int], float]:
        """Aleator SMC implementation for nonlinear model."""
        transition_noise = self.transition_noise
        observation_noise = self.observation_noise

        def model(ctx: Any, obs: float, prev_state: Any, t: int) -> float:
            if prev_state is None:
                # Initial state prior
                state = ctx.sample("state", aleator.normal(0.0, 1.0))
            else:
                # Nonlinear state transition
                mean = prev_state / 2 + 25 * prev_state / (1 + prev_state**2) + 8 * np.cos(1.2 * t)
                state = ctx.sample("state", aleator.normal(mean, transition_noise))

            # Nonlinear observation model
            obs_mean = state**2 / 20
            ctx.observe(f"y_{t}", aleator.normal(obs_mean, observation_noise), obs)

            return state

        return model

    def pyro_implementation(self) -> Any:
        """Pyro implementation for nonlinear SSM."""
        # For brevity, returning NotImplemented
        # In practice, would implement similar to LinearGaussianSSM
        # but with nonlinear functions
        return NotImplemented

    def expected_parameters(self) -> list[str]:
        """Return expected parameter names."""
        return [f"x_{t}" for t in range(self.n_timesteps)]

    @property
    def stan_file(self) -> str:
        """Not implemented for SMC models."""
        return ""

    @property
    def validation_criteria(self) -> dict[str, Any]:
        """Validation criteria for Linear Gaussian SSM."""
        return {
            "type": "smc",
            "ess_threshold": 0.3,  # ESS should be at least 30% of particles
            "log_ml_tolerance": 1.0,  # Log marginal likelihood tolerance
        }


class StochasticVolatilityModel(BenchmarkModel):
    """Stochastic Volatility Model.

    Financial time series model where volatility follows its own process:
    - Log-volatility: h[t] = μ + φ(h[t-1] - μ) + σ_v * ε[t]
    - Returns: y[t] = exp(h[t]/2) * ε'[t]

    Why this model:
    - Practically important in finance
    - Tests SMC on heavy-tailed distributions
    - Challenging inference problem
    """

    def __init__(
        self,
        n_timesteps: int = 100,
        mu: float = -1.0,  # Long-term log-volatility
        phi: float = 0.95,  # Persistence
        sigma_v: float = 0.2,  # Volatility of volatility
    ):
        """Initialize Stochastic Volatility Model."""
        self.n_timesteps = n_timesteps
        self.mu = mu
        self.phi = phi
        self.sigma_v = sigma_v

        # Generate synthetic returns
        self._generate_data()

    def _generate_data(self) -> None:
        """Generate synthetic financial returns."""
        rng = np.random.default_rng(42)

        # True log-volatilities
        self.true_log_vols = []
        h = self.mu  # Start at long-term mean

        for _ in range(self.n_timesteps):
            h = self.mu + self.phi * (h - self.mu) + self.sigma_v * rng.normal()
            self.true_log_vols.append(h)

        # Returns
        self.returns = []
        for h in self.true_log_vols:
            vol = np.exp(h / 2)
            ret = vol * rng.normal()
            self.returns.append(float(ret))

    @property
    def name(self) -> str:
        """Return model name."""
        return "stochastic_volatility"

    @property
    def description(self) -> str:
        """Return model description."""
        return f"Stochastic Volatility: {self.n_timesteps} returns"

    def get_data(self) -> dict[str, Any]:
        """Return the data for this model."""
        return {
            "returns": self.returns,
            "true_log_vols": self.true_log_vols,
            "mu": self.mu,
            "phi": self.phi,
            "sigma_v": self.sigma_v,
        }

    def aleator_implementation(self) -> Callable[[Any, float, Any, int], float]:
        """Aleator SMC implementation for stochastic volatility."""
        mu = self.mu
        phi = self.phi
        sigma_v = self.sigma_v

        def model(ctx: Any, obs: float, prev_state: Any, t: int) -> float:
            if prev_state is None:
                # Initial log-volatility with stationary distribution
                h = ctx.sample("h", aleator.normal(mu, sigma_v / np.sqrt(1 - phi**2)))
            else:
                # Log-volatility transition
                h_mean = mu + phi * (prev_state - mu)
                h = ctx.sample("h", aleator.normal(h_mean, sigma_v))

            # Observation model (returns)
            vol = np.exp(h / 2)
            ctx.observe(f"y_{t}", aleator.normal(0.0, vol), obs)

            return h  # Return log-volatility

        return model

    def pyro_implementation(self) -> Any:
        """Pyro implementation for stochastic volatility."""
        # For brevity, returning NotImplemented
        return NotImplemented

    def expected_parameters(self) -> list[str]:
        """Return expected parameter names."""
        return [f"h_{t}" for t in range(self.n_timesteps)]

    @property
    def stan_file(self) -> str:
        """Not implemented for SMC models."""
        return ""

    @property
    def validation_criteria(self) -> dict[str, Any]:
        """Validation criteria for Stochastic Volatility Model."""
        return {
            "type": "smc",
            "ess_threshold": 0.3,
            "log_ml_tolerance": 1.0,
        }
