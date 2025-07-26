# aleator-tensor

Tensor and automatic differentiation support for [Aleator](https://github.com/jcreinhold/aleator), a Rust probabilistic programming language.

## Status

This package contains the tensor-based backend extracted from Aleator v0.1 to enable performance optimization work on the main codebase. It provides:

- **Burn backend** for automatic differentiation
- **HMC (Hamiltonian Monte Carlo)** implementation requiring gradients
- **Tensor abstractions** for gradient-based inference

## Performance Note

This implementation has significant overhead (~320ns per scalar operation) due to tensor abstractions. The main Aleator codebase is being optimized to provide 10-100x speedup for scalar operations, which represent 99% of probabilistic programming use cases.

## Usage

This package is **not intended for direct use**. It performs terribly.

## Why This Exists

During performance analysis, we discovered that the tensor abstraction layer adds ~320ns overhead to every scalar operation. Since most probabilistic programs work with scalars, we're restructuring the codebase to:

1. Provide a fast scalar-first implementation (3ns operations)
2. Support tensor operations as an optional layer
3. Maintain gradient support for algorithms like HMC

This package preserves the original tensor implementation during the transition.

## License

MIT - See LICENSE in the main Aleator repository.
