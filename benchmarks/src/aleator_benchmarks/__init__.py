"""Aleator benchmarking suite against Stan and Pyro."""

from importlib import metadata

from .models import BenchmarkModel, ConjugateModel, StandardModel
from .performance import BenchmarkResult, PerformanceProfiler
from .validation import ValidationResult, validate_posterior_equivalence

try:
    __version__ = metadata.version("aleator-benchmarks")
except metadata.PackageNotFoundError:
    __version__ = "0.1.0-dev"

__all__ = [
    "BenchmarkModel",
    "BenchmarkResult",
    "ConjugateModel",
    "PerformanceProfiler",
    "StandardModel",
    "ValidationResult",
    "validate_posterior_equivalence",
]
