#!/usr/bin/env python3
"""Organize and consolidate benchmark results.

This script implements the strategic reorganization plan from STRATEGIC_VISION.md:
- Consolidates redundant result directories
- Generates executive summaries
- Creates performance dashboards
- Archives old/development results

Why this organization:
- Reduces clutter for senior technical decision makers
- Highlights key performance metrics
- Enables quick comparative analysis
- Maintains historical data for trend analysis
"""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import typer
from rich.console import Console

app = typer.Typer(
    name="organize-benchmarks",
    help="Strategic benchmark result organization",
)

console = Console()


def is_development_artifact(path: Path) -> bool:
    """Identify development artifacts that should be archived.

    Development artifacts include:
    - test_* directories (quick development runs)
    - Individual trial results without summaries
    - Incomplete benchmark runs
    """
    name = path.name

    # Development prefixes
    if name.startswith("test_"):
        return True

    # Check for incomplete runs (no summary files)
    if path.is_dir():
        has_summary = any(
            f.name in ["benchmark_summary.json", "performance_summary.csv"] for f in path.iterdir() if f.is_file()
        )
        if not has_summary and any(path.iterdir()):
            return True

    return False


def extract_key_metrics(result_file: Path) -> dict[str, Any]:
    """Extract key performance metrics from a result file.

    Focuses on metrics that matter to senior engineers:
    - ESS per second (computational efficiency)
    - Memory usage (deployment requirements)
    - Convergence rate (reliability)
    """
    try:
        with Path(result_file).open() as f:
            data = json.load(f)

        # Extract based on result structure
        if "benchmark_result" in data:
            benchmark = data["benchmark_result"]
            return {
                "ess_per_second": benchmark.get("ess_per_second", 0),
                "peak_memory_mb": benchmark.get("peak_memory_mb", 0),
                "r_hat": benchmark.get("r_hat_final", 1.0),
                "elapsed_seconds": benchmark.get("elapsed_seconds", 0),
            }
        elif "results" in data:
            # Aggregate from multiple results
            results = data["results"]
            if results:
                avg_ess = sum(r.get("ess_per_second", 0) for r in results) / len(results)
                max_memory = max(r.get("peak_memory_mb", 0) for r in results)
                avg_rhat = sum(r.get("r_hat", 1.0) for r in results) / len(results)
                return {
                    "ess_per_second": avg_ess,
                    "peak_memory_mb": max_memory,
                    "r_hat": avg_rhat,
                }

        return {}
    except Exception as e:
        console.print(f"[yellow]Warning: Could not parse {result_file}: {e}[/yellow]")
        return {}


@app.command()
def consolidate(  # noqa: PLR0912, PLR0915
    results_dir: str = typer.Option("results", help="Results directory to organize"),
    archive: bool = typer.Option(True, help="Archive development artifacts"),
    generate_dashboard: bool = typer.Option(True, help="Generate performance dashboard"),
) -> None:
    """Consolidate and organize benchmark results for executive review.

    This command:
    1. Archives development artifacts (test_* directories)
    2. Consolidates production results by category
    3. Generates executive performance dashboard
    4. Creates trend analysis data
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        console.print(f"[red]Results directory not found: {results_dir}[/red]")
        return

    console.print("🗂️  ORGANIZING BENCHMARK RESULTS", style="bold blue")

    # Step 1: Archive development artifacts
    if archive:
        console.print("\n📦 Archiving development artifacts...")
        archive_dir = results_path / "archive" / datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_count = 0

        for item in results_path.iterdir():
            if item.is_dir() and is_development_artifact(item):
                console.print(f"  Archiving: {item.name}")
                archive_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(archive_dir / item.name))
                archive_count += 1

        if archive_count > 0:
            console.print(f"[green]✓ Archived {archive_count} development artifacts[/green]")
        else:
            console.print("[yellow]No development artifacts found[/yellow]")

    # Step 2: Organize production results by category
    console.print("\n📊 Organizing production results...")

    categories = {
        "conjugate": "Mathematical validation models",
        "standard": "Industry-standard benchmarks",
        "challenging": "Stress test models",
        "comprehensive": "Full benchmark suites",
        "cross_platform": "Cross-platform comparisons",
    }

    organized_results: dict[str, dict[str, Any]] = {}

    for category, description in categories.items():
        category_path = results_path / category
        if category_path.exists() and category_path.is_dir():
            console.print(f"\n  {category.upper()}: {description}")

            # Find all result files
            result_files = list(category_path.glob("*_results.json"))
            summary_files = list(category_path.glob("*_summary.*"))

            organized_results[category] = {
                "description": description,
                "result_count": len(result_files),
                "has_summary": len(summary_files) > 0,
                "models": [],
            }

            # Extract metrics from each model
            for result_file in result_files:
                model_name = result_file.stem.replace("_results", "")
                metrics = extract_key_metrics(result_file)
                if metrics:
                    models_list = organized_results[category]["models"]
                    assert isinstance(models_list, list)
                    models_list.append(
                        {
                            "name": model_name,
                            "metrics": metrics,
                        }
                    )

            console.print(f"    Found {len(result_files)} model results")

    # Step 3: Generate executive dashboard
    if generate_dashboard:
        console.print("\n📈 Generating executive performance dashboard...")

        dashboard_path = results_path / "dashboard"
        dashboard_path.mkdir(exist_ok=True)

        # Create summary DataFrame for analysis
        all_metrics = [
            {
                "category": category,
                "model": model["name"],
                "ess_per_second": model["metrics"].get("ess_per_second", 0),
                "memory_mb": model["metrics"].get("peak_memory_mb", 0),
                "r_hat": model["metrics"].get("r_hat", 1.0),
            }
            for category, data in organized_results.items()
            for model in data.get("models", [])
            if isinstance(model, dict)
        ]

        if all_metrics:
            metrics_df = pd.DataFrame(all_metrics)

            # Generate executive summary
            summary = {
                "generated_at": datetime.now().isoformat(),
                "total_models_benchmarked": len(metrics_df),
                "categories_covered": list(metrics_df["category"].unique()),
                "performance_summary": {
                    "avg_ess_per_second": float(metrics_df["ess_per_second"].mean()),
                    "max_ess_per_second": float(metrics_df["ess_per_second"].max()),
                    "avg_memory_mb": float(metrics_df["memory_mb"].mean()),
                    "max_memory_mb": float(metrics_df["memory_mb"].max()),
                    "convergence_rate": float((metrics_df["r_hat"] < 1.01).mean()),
                },
                "top_performers": metrics_df.nlargest(5, "ess_per_second")[
                    ["model", "ess_per_second", "category"]
                ].to_dict("records"),
                "memory_efficient": metrics_df.nsmallest(5, "memory_mb")[["model", "memory_mb", "category"]].to_dict(
                    "records"
                ),
            }

            # Save dashboard data
            with (dashboard_path / "executive_summary.json").open("w") as f:
                json.dump(summary, f, indent=2)

            # Save detailed metrics
            metrics_df.to_csv(dashboard_path / "detailed_metrics.csv", index=False)

            console.print(f"[green]✓ Dashboard generated at: {dashboard_path}[/green]")

            # Display key metrics
            console.print("\n🎯 KEY PERFORMANCE INDICATORS")
            perf_summary = summary.get("performance_summary", {})
            console.print(f"  Average ESS/second: {perf_summary.get('avg_ess_per_second', 0):,.0f}")
            console.print(f"  Maximum ESS/second: {perf_summary.get('max_ess_per_second', 0):,.0f}")
            console.print(f"  Average memory usage: {perf_summary.get('avg_memory_mb', 0):.1f} MB")
            console.print(f"  Convergence success rate: {perf_summary.get('convergence_rate', 0):.0%}")

    # Step 4: Create organized summary
    summary_path = results_path / "BENCHMARK_ORGANIZATION.md"
    with summary_path.open("w") as f:
        f.write("# Benchmark Organization Summary\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Directory Structure\n\n")
        f.write("```\n")
        f.write("results/\n")
        f.write("├── dashboard/          # Executive performance metrics\n")
        f.write("├── conjugate/          # Mathematical validation benchmarks\n")
        f.write("├── standard/           # Industry-standard model comparisons\n")
        f.write("├── challenging/        # Stress test results\n")
        f.write("├── cross_platform/     # Aleator vs Stan/Pyro comparisons\n")
        f.write("└── archive/            # Historical development artifacts\n")
        f.write("```\n\n")

        f.write("## Quick Navigation\n\n")
        f.write("- **Executive Summary**: `dashboard/executive_summary.json`\n")
        f.write("- **Performance Metrics**: `dashboard/detailed_metrics.csv`\n")
        f.write("- **Mathematical Validation**: `conjugate/benchmark_summary.json`\n")
        f.write("- **Production Benchmarks**: `standard/benchmark_summary.json`\n\n")

        f.write("## Key Findings\n\n")
        if all_metrics and "summary" in locals():
            perf = summary.get("performance_summary", {})
            f.write(f"- Benchmarked {len(all_metrics)} model configurations\n")
            f.write(f"- Average performance: {perf.get('avg_ess_per_second', 0):,.0f} ESS/second\n")
            f.write(f"- Memory efficiency: {perf.get('avg_memory_mb', 0):.1f} MB average\n")
            f.write(f"- Reliability: {perf.get('convergence_rate', 0):.0%} convergence rate\n")

    console.print(f"\n[green]✓ Organization complete. Summary at: {summary_path}[/green]")


@app.command()
def clean(
    results_dir: str = typer.Option("results", help="Results directory to clean"),
    dry_run: bool = typer.Option(True, help="Show what would be deleted without deleting"),
) -> None:
    """Clean up redundant and obsolete benchmark results.

    Removes:
    - Empty directories
    - Corrupted JSON files
    - Duplicate results
    - Old archives (>30 days)
    """
    results_path = Path(results_dir)

    console.print("🧹 CLEANING BENCHMARK RESULTS", style="bold yellow")
    if dry_run:
        console.print("[yellow]DRY RUN - No files will be deleted[/yellow]\n")

    items_to_clean: list[tuple[str, Path]] = []

    # Find empty directories
    items_to_clean.extend(
        ("Empty directory", item) for item in results_path.rglob("*") if item.is_dir() and not any(item.iterdir())
    )

    # Find corrupted JSON files
    for json_file in results_path.rglob("*.json"):
        try:
            with json_file.open() as f:
                json.load(f)
        except Exception:
            items_to_clean.append(("Corrupted JSON", json_file))

    # Find old archives (>30 days)
    archive_path = results_path / "archive"
    if archive_path.exists():
        cutoff_date = datetime.now().timestamp() - (30 * 24 * 60 * 60)  # 30 days
        items_to_clean.extend(
            ("Old archive", archive) for archive in archive_path.iterdir() if archive.stat().st_mtime < cutoff_date
        )

    # Display and optionally clean
    if items_to_clean:
        console.print(f"Found {len(items_to_clean)} items to clean:\n")

        for reason, item in items_to_clean:
            console.print(f"  [{reason}] {item.relative_to(results_path)}")

            if not dry_run:
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()

        if not dry_run:
            console.print(f"\n[green]✓ Cleaned {len(items_to_clean)} items[/green]")
    else:
        console.print("[green]✓ No items to clean[/green]")


if __name__ == "__main__":
    app()
