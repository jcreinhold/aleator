"""Aleator benchmarking suite against Stan and Pyro."""

__version__ = "0.1.0"

from .models import BenchmarkModel, ConjugateModel, StandardModel
from .performance import BenchmarkResult, PerformanceProfiler
from .validation import ValidationResult, validate_posterior_equivalence

__all__ = [
    "BenchmarkModel",
    "BenchmarkResult",
    "ConjugateModel",
    "PerformanceProfiler",
    "StandardModel",
    "ValidationResult",
    "validate_posterior_equivalence",
]
