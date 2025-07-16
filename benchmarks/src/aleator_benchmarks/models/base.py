"""Base classes for benchmark models."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch


@dataclass
class AnalyticalResult:
    """Analytical solution for models with known posteriors."""

    mean: float | np.ndarray
    std: float | np.ndarray
    percentiles: Mapping[float, float | np.ndarray] | None = None
    log_marginal_likelihood: float | None = None


@dataclass
class ValidationCriteria:
    """Criteria for validating benchmark results."""

    # Statistical equivalence tolerances
    ks_test_threshold: float = 0.05
    mean_absolute_error_threshold: float = 0.01
    coverage_probability_threshold: float = 0.93

    # Performance requirements
    min_ess_ratio: float = 0.8  # Aleator ESS / Reference ESS
    max_memory_ratio: float = 1.2  # Aleator Memory / Reference Memory
    max_time_ratio: float = 1.1  # Aleator Time / Reference Time


class AleatorModelFunction(Protocol):
    """Type hint for Aleator model functions."""

    def __call__(self, ctx: Any) -> Any:
        """Execute the Aleator model function."""
        ...


class PyroModelFunction(Protocol):
    """Type hint for Pyro model functions."""

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Execute the Pyro model function."""
        ...


class BenchmarkModel(ABC):
    """Abstract base class for benchmark models."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name for identification."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of the model."""

    @abstractmethod
    def get_data(self) -> dict[str, Any]:
        """Get the data used for this model."""

    @abstractmethod
    def aleator_implementation(self) -> AleatorModelFunction:
        """Return the Aleator model function."""

    @abstractmethod
    def stan_file(self) -> Path:
        """Return path to Stan model file."""

    @abstractmethod
    def pyro_implementation(self) -> PyroModelFunction:
        """Return the Pyro model function."""

    @property
    @abstractmethod
    def validation_criteria(self) -> ValidationCriteria:
        """Return validation criteria for this model."""

    def analytical_solution(self) -> AnalyticalResult | None:
        """Return analytical solution if available."""
        return None

    def expected_parameters(self) -> list[str]:
        """Return list of parameter names to track."""
        return []

    def parameter_transforms(self) -> dict[str, Callable[[Any], float]]:
        """Return parameter transformation functions."""
        return {}

    def data_for_stan(self) -> dict[str, Any]:
        """Transform data for Stan format."""
        return self.get_data()

    def data_for_pyro(self) -> dict[str, torch.Tensor]:
        """Transform data for Pyro format."""
        data = self.get_data()
        return {
            key: torch.tensor(value, dtype=torch.float32)
            if isinstance(value, list | np.ndarray)
            else torch.tensor([value], dtype=torch.float32)
            for key, value in data.items()
        }
