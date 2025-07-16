"""Aleator benchmarking suite against Stan and Pyro."""

from importlib import metadata

from .models import BenchmarkModel, ConjugateModel, StandardModel
from .performance import BenchmarkResult, PerformanceProfiler
from .validation import ValidationResult, validate_posterior_equivalence

__version__ = metadata.version("aleator")
__all__ = [
    "BenchmarkModel",
    "BenchmarkResult",
    "ConjugateModel",
    "PerformanceProfiler",
    "StandardModel",
    "ValidationResult",
    "validate_posterior_equivalence",
]
