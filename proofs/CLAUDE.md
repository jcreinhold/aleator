# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This directory contains formal proofs in Lean 4 for the mathematical theorems underpinning Aleator's Markov category architecture. These proofs establish the rigorous foundations needed for a mathematically sound probabilistic programming language.

### Purpose

- Verify the coherence of our Markov category implementation
- Prove s-finite kernel composition properties
- Establish quasi-Borel space morphism laws
- Validate effect algebra integration for observation semantics

### Project Structure

```
proofs/
├── lakefile.toml              # Build configuration for mathlib
├── Proofs.lean                # Main entry point
├── Proofs/
│   ├── CoherenceTheory/       # Mac Lane's coherence theorem
└── .mcp.json                  # MCP server configuration for lean-lsp
```

Follow `docs/organization.md` for guidance on structuring and organizing code.

## Development Commands

```bash
# Build project with mathlib cache (fast)
lake exe cache get    # Download mathlib cache
lake build           # Build all proofs

# Check specific proof file
lake env lean Proofs/CoherenceTheory/MacLane/Main.lean

# Strict mode with warnings as errors
lake build --wfail

# Update mathlib dependencies
lake update && lake exe cache get
```

## MCP Server Integration

The project includes lean-lsp MCP server configuration for enhanced Lean 4 support:
- Configured via `.mcp.json`
- Provides LSP features for proof development
- Access to goal states, diagnostics, and completions

## Lean 4 Tactics Reference

For comprehensive tactic documentation, see `docs/techniques.md`. Key tactics for this project:

### Essential Tactics
- `intro` / `intros` - Introduce hypotheses
- `cases` / `induction` - Case analysis and induction
- `simp` / `simp_all` - Simplification with lemmas
- `rw` / `rewrite` - Rewrite using equations
- `exact` / `apply` - Apply terms and lemmas
- `omega` - Arithmetic solver for ℤ and ℕ
- `sorry` - Placeholder for incomplete proofs

### Category Theory Tactics
- `aesop_cat` - Automated category theory proving
- `rfl_cat` - Quick reflexivity for simple goals

### Termination Proofs
- `termination_by` - Specify decreasing measure
- `decreasing_by` - Custom termination proof
- Use lexicographic ordering with `Prod.lt_iff`

## Common Issues and Solutions

### Termination Proofs
- Use lexicographic ordering when single measure isn't sufficient
- Define explicit `measure` functions returning tuples
- Use `Prod.lt_iff` for lexicographic comparison

### Confluence Proofs
- Handle context rules carefully (contextLeft, contextRight)
- Use helper lemmas for disjoint cases
- Newman's lemma for global confluence from local confluence

### Mathlib Integration
- Run `lake exe cache get` before building to avoid recompiling mathlib
- Use `lake update` sparingly as it may introduce breaking changes
- Check mathlib documentation for existing theorems before proving from scratch
