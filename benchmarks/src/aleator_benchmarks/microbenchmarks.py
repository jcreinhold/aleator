"""Microbenchmarks for Aleator's hot paths and performance-critical operations.

Why these benchmarks matter:
- Aleator's competitive advantage is low-latency, high-throughput sampling
- These microbenchmarks isolate critical operations to identify optimization opportunities
- Focus on scalar-first design advantages over tensor-based alternatives
"""

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

import aleator

console = Console()


class MicrobenchmarkResult:
    """Results from a microbenchmark run."""

    def __init__(self, name: str, iterations: int, total_time: float, per_iteration_ns: float, throughput: float):
        """Initialize benchmark result."""
        self.name = name
        self.iterations = iterations
        self.total_time = total_time
        self.per_iteration_ns = per_iteration_ns
        self.throughput = throughput


def benchmark_operation(
    name: str,
    operation: Callable[[], Any],
    iterations: int = 1_000_000,
    warmup: int = 1000,
) -> MicrobenchmarkResult:
    """Benchmark a single operation with nanosecond precision.

    Why this design:
    - Warmup iterations ensure JIT/cache effects are minimized
    - High iteration count reduces timing noise
    - Returns both latency and throughput metrics
    """
    # Warmup phase
    for _ in range(warmup):
        operation()

    # Timed phase
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    end = time.perf_counter()

    total_time = end - start
    per_iteration_ns = (total_time / iterations) * 1e9
    throughput = iterations / total_time

    return MicrobenchmarkResult(
        name=name,
        iterations=iterations,
        total_time=total_time,
        per_iteration_ns=per_iteration_ns,
        throughput=throughput,
    )


def run_microbenchmarks() -> list[MicrobenchmarkResult]:  # noqa: PLR0915
    """Run all microbenchmarks and return results.

    Benchmarks cover:
    1. Context operations (creation, sampling)
    2. Distribution instantiation
    3. Address interning performance
    4. Trace operations
    5. Random number generation
    """
    results = []

    console.print("🔬 Running Aleator Microbenchmarks\n", style="bold blue")

    # 1. Context Creation
    console.print("Testing context creation...", end="")

    def create_context() -> aleator.Context:
        return aleator.Context()

    result = benchmark_operation("Context Creation", create_context, iterations=100_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    # 2. Distribution Creation (scalar-first advantage)
    console.print("Testing distribution creation...", end="")

    def create_normal() -> aleator.Normal:
        return aleator.normal(0.0, 1.0)

    result = benchmark_operation("Normal Distribution Creation", create_normal, iterations=1_000_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    # 3. Simple Sampling (no context)
    console.print("Testing direct sampling...", end="")
    dist = aleator.normal(0.0, 1.0)

    def sample_normal() -> float:
        return dist.sample(seed=42)

    result = benchmark_operation("Normal Sample (Direct)", sample_normal, iterations=1_000_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    # 4. Context Sampling with Address Interning
    console.print("Testing context sampling...", end="")
    ctx = aleator.Context()
    normal_dist = aleator.normal(0.0, 1.0)

    def sample_with_context() -> float:
        return ctx.sample("param", normal_dist)

    result = benchmark_operation("Context Sample", sample_with_context, iterations=100_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    # 5. Indexed Address Performance (loop optimization)
    console.print("Testing indexed addresses...", end="")
    ctx_indexed = aleator.Context()

    def sample_indexed() -> None:
        for i in range(10):
            ctx_indexed.sample(f"param_{i}", normal_dist)

    result = benchmark_operation("Indexed Sampling (10x)", sample_indexed, iterations=10_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    # 6. Observation Performance
    console.print("Testing observations...", end="")
    ctx_obs = aleator.Context()
    bernoulli_dist = aleator.bernoulli(0.5)

    def observe_bernoulli() -> None:
        ctx_obs.observe("obs", bernoulli_dist, 1.0)

    result = benchmark_operation("Observe Bernoulli", observe_bernoulli, iterations=100_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    # 7. Full Model Evaluation (Beta-Bernoulli)
    console.print("Testing full model...", end="")

    def beta_bernoulli_model(ctx: aleator.Context) -> float:
        theta = ctx.sample("theta", aleator.beta(2.0, 2.0))
        for i in range(5):
            ctx.observe(f"y_{i}", aleator.bernoulli(theta), 1.0)
        return theta

    def evaluate_model() -> float:
        ctx_model = aleator.Context()
        return beta_bernoulli_model(ctx_model)

    result = benchmark_operation("Beta-Bernoulli Model", evaluate_model, iterations=10_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    # 8. MCMC Configuration Creation
    console.print("Testing MCMC config...", end="")

    def create_mcmc_config() -> aleator.MCMCConfig:
        return aleator.MCMCConfig(chains=4, warmup=1000, samples=1000)

    result = benchmark_operation("MCMC Config Creation", create_mcmc_config, iterations=10_000)
    results.append(result)
    console.print(f" ✓ {result.per_iteration_ns:.1f} ns/op")

    return results


def display_results(results: list[MicrobenchmarkResult]) -> None:
    """Display benchmark results in a formatted table."""
    table = Table(title="Aleator Microbenchmark Results")
    table.add_column("Operation", style="cyan")
    table.add_column("Time/Op", justify="right", style="green")
    table.add_column("Throughput", justify="right")
    table.add_column("Iterations", justify="right")

    for result in results:
        # Format time with appropriate units
        if result.per_iteration_ns < 1000:
            time_str = f"{result.per_iteration_ns:.1f} ns"
        elif result.per_iteration_ns < 1_000_000:
            time_str = f"{result.per_iteration_ns / 1000:.1f} μs"
        else:
            time_str = f"{result.per_iteration_ns / 1_000_000:.1f} ms"

        # Format throughput
        if result.throughput > 1_000_000:
            throughput_str = f"{result.throughput / 1_000_000:.1f} M ops/s"
        elif result.throughput > 1000:
            throughput_str = f"{result.throughput / 1000:.1f} K ops/s"
        else:
            throughput_str = f"{result.throughput:.1f} ops/s"

        table.add_row(
            result.name,
            time_str,
            throughput_str,
            f"{result.iterations:,}",
        )

    console.print("\n")
    console.print(table)


def compare_with_numpy_baseline() -> None:
    """Compare Aleator's performance with NumPy baseline.

    Why this comparison:
    - NumPy is the gold standard for numerical performance in Python
    - Shows overhead of probabilistic programming abstractions
    - Demonstrates Aleator's efficiency for scalar operations
    """
    console.print("\n📊 Comparison with NumPy Baseline\n", style="bold green")

    # NumPy normal sampling
    rng = np.random.default_rng(42)

    def numpy_normal() -> float:
        return rng.normal(0.0, 1.0)

    numpy_result = benchmark_operation("NumPy Normal Sample", numpy_normal, iterations=1_000_000)

    # Aleator direct sampling
    dist = aleator.normal(0.0, 1.0)

    def aleator_normal() -> float:
        return dist.sample(seed=42)

    aleator_result = benchmark_operation("Aleator Normal Sample", aleator_normal, iterations=1_000_000)

    # Display comparison
    overhead = (aleator_result.per_iteration_ns / numpy_result.per_iteration_ns - 1) * 100

    console.print(f"NumPy baseline: {numpy_result.per_iteration_ns:.1f} ns/sample")
    console.print(f"Aleator: {aleator_result.per_iteration_ns:.1f} ns/sample")
    console.print(f"Overhead: {overhead:.1f}%")

    if overhead < 50:
        console.print("✓ Excellent: Less than 50% overhead vs NumPy", style="green")
    elif overhead < 100:
        console.print("✓ Good: Less than 2x NumPy baseline", style="yellow")
    else:
        console.print("⚠ Consider optimization: >2x NumPy baseline", style="red")


def main() -> None:
    """Run all microbenchmarks."""
    results = run_microbenchmarks()
    display_results(results)
    compare_with_numpy_baseline()

    # Key insights
    console.print("\n🔑 Key Performance Insights:\n", style="bold blue")
    console.print("1. **Context Creation**: Should be <100ns for embedded use cases")
    console.print("2. **Distribution Creation**: Scalar-first design minimizes allocations")
    console.print("3. **Address Interning**: Static addresses provide near-zero overhead")
    console.print("4. **Model Evaluation**: Full models in microseconds, not milliseconds")
    console.print("\n✨ These microbenchmarks demonstrate Aleator's suitability for")
    console.print("   high-frequency, low-latency probabilistic inference.")


if __name__ == "__main__":
    main()
