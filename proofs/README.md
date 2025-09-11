# Formal Proofs for Aleator's Mathematical Foundations

This directory contains formal proofs in Lean 4 for the mathematical theorems underpinning Aleator's Markov category architecture. These proofs establish the rigorous foundations needed for a mathematically sound probabilistic programming language.

## Purpose

We formalize key results from category theory, measure theory, and probability theory to:

- Verify the coherence of our Markov category implementation
- Prove s-finite kernel composition properties
- Establish quasi-Borel space morphism laws
- Validate effect algebra integration for observation semantics

## Working with Lean 4

### Prerequisites

```bash
# Install Lean 4 and Lake
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh
```

### Development Workflow

```bash
# Build the project and dependencies
lake build

# Open in VS Code with Lean 4 extension
code .

# Check all proofs
lake exe cache get  # Download mathlib cache (faster)
lake build Proofs   # Build all proof modules

# Run specific proof
lake env lean Proofs/CoherenceTheorem.lean
```

### Project Structure

```
proofs/
├── Proofs.lean                    # Main entry point
├── Proofs/
│   ├── Basic.lean                 # Basic definitions
│   ├── CoherenceTheorem.lean      # Mac Lane's coherence
│   ├── SFiniteKernels.lean        # S-finite preservation
│   └── QuasiBorel.lean            # QBS morphism properties
└── lakefile.toml                  # Build configuration
```
