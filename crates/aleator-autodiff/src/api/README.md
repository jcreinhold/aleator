# API Module

User-facing API for automatic differentiation. This provides everything users need to write probabilistic models with autodiff support.

## Files

### Core Files

- **mod.rs** - Main module exports. Re-exports context, distributions, NUTS integration, and Value type.
- **context.rs** - Gradient context implementation. Handles execution vs recording mode, thread-local graph builders, and unified sample/observe interface.
- **nuts_integration.rs** - NUTS adapter using safe compilation service. Provides fast gradient computation for NUTS sampling.

### Distributions

- **distributions/mod.rs** - Value-based distribution trait and re-exports. Mirrors aleator-core but works with Value types.
- **distributions/continuous.rs** - Continuous distributions (Normal, Gamma, Beta, etc.) with Value parameters.
- **distributions/discrete.rs** - Discrete distributions (Bernoulli, Categorical, etc.) with Value parameters.

### Values

- **values/mod.rs** - Core Value type for autodiff. Handles immediate vs node values with zero overhead in execution mode.
- **values/elementary.rs** - Basic math operations (exp, log, sqrt, etc.).
- **values/pooled.rs** - Memory pooling for repeated operations.
- **values/selection.rs** - Conditional operations and selection.
- **values/trigonometric.rs** - Trigonometric functions (sin, cos, tan, etc.).

## Relationships

- Context manages execution vs recording modes
- Value type builds computation graphs during recording
- Distributions work with Value parameters for autodiff
- NUTS integration provides compiled gradient computation
- Thread-local storage manages graph builders safely

## Purpose

This module decouples autodiff from aleator-core while providing identical interfaces. Users write the same code but get automatic differentiation support.