# Autodiff Graph Module Directory Structure

## Overview

The `aleator/src/autodiff/graph/` directory has been reorganized for maximum clarity and maintainability. Each subdirectory has a specific purpose, making the codebase "screamingly obvious."

## Final Directory Structure

```
aleator/src/autodiff/graph/
├── backend/                    # Code generation backends
│   ├── cranelift_compiler.rs   # Cranelift JIT compiler
│   ├── distributions.rs        # Distribution-specific codegen
│   ├── batch_distributions.rs  # Batch observation codegen
│   ├── math.rs                 # Mathematical operations
│   └── mod.rs                  # Backend exports
├── config/                     # All configuration types
│   ├── compiler_config.rs      # Main compiler configuration
│   ├── safety.rs               # Mathematical safety settings
│   ├── optimizations.rs        # Optimization configurations
│   └── mod.rs                  # Configuration exports
├── integration/                # External system adapters
│   ├── nuts_adapter.rs         # NUTS sampler integration
│   ├── python_bridge.rs        # Python LazyProgram bridge
│   ├── context.rs              # Context system adapters
│   ├── program_recorder.rs     # Program recording utilities
│   ├── lazy_program_converter.rs # LazyProgram conversion
│   └── mod.rs                  # Integration exports
├── graph.rs                    # Core graph data structure
├── node.rs                     # Graph node types
├── builder.rs                  # Value type with operator overloading
├── compiler.rs                 # Graph → LinearizedOps compiler
├── linearized_ops.rs           # Linear operation sequence
├── errors.rs                   # Error types
├── sufficient_stats.rs         # Statistical utilities
└── mod.rs                      # Main module exports
```

## Purpose of Each Directory

### `backend/` - Code Generation
- **Purpose**: Contains all backend-specific code generation logic
- **Key Files**:
  - `cranelift_compiler.rs`: Compiles LinearizedOps to machine code via Cranelift
  - `distributions.rs`: Distribution-specific log PDF and gradient emission
  - `batch_distributions.rs`: Efficient batch processing using sufficient statistics
  - `math.rs`: Mathematical function implementations (exp, log, sqrt, etc.)

### `config/` - Configuration Management
- **Purpose**: All configuration types and settings in one place
- **Key Files**:
  - `compiler_config.rs`: Main compiler configuration combining all settings
  - `safety.rs`: Mathematical safety checks and bounds validation
  - `optimizations.rs`: Performance optimization settings

### `integration/` - External Interfaces
- **Purpose**: Adapters and bridges to external systems
- **Key Files**:
  - `nuts_adapter.rs`: Bridges graph autodiff with NUTS sampling
  - `python_bridge.rs`: Converts Python LazyProgram to computation graphs
  - `context.rs`: Adapters for existing context system
  - `program_recorder.rs`: Records Program execution to LinearizedOps

### Root Level - Core Infrastructure
- **graph.rs**: Core ComputationGraph data structure and GraphBuilder
- **node.rs**: Graph node types (Parameter, Constant, Operation)
- **compiler.rs**: Main graph compiler (Graph → LinearizedOps)
- **linearized_ops.rs**: Linear sequence of operations for backend compilation
- **builder.rs**: Value type supporting operator overloading for natural syntax

## Benefits of This Structure

### 1. Clear Separation of Concerns
Each directory has a single, well-defined purpose:
- Backend: How to generate code
- Config: What settings to use
- Integration: How to connect to external systems
- Root: Core graph functionality

### 2. Easy Navigation
- Need to add a new distribution? Look in `backend/distributions.rs`
- Need to add safety checks? Look in `config/safety.rs`
- Need to integrate with a new sampler? Look in `integration/`

### 3. Maintainable Imports
Import paths clearly indicate the concern:
```rust
use super::backend::CraneliftCompiler;           // Backend functionality
use super::config::SafetyConfig;                 // Configuration
use super::integration::NUTSAdapter;             // External integration
use super::LinearizedOps;                        // Core functionality
```

### 4. Scalable Architecture
Adding new backends, configuration options, or integrations is straightforward:
- New backend: Add to `backend/` directory
- New config: Add to `config/` directory  
- New integration: Add to `integration/` directory

## Module Exports

Each subdirectory's `mod.rs` carefully exports only the types needed by other modules, maintaining clean boundaries and preventing tight coupling.

### Backend Exports
```rust
pub use cranelift_compiler::{CraneliftCompiler, CompiledGradient as CraneliftCompiledGradient};
```

### Config Exports  
```rust
pub use compiler_config::{CompilerConfig, ConfigBuilder, MathematicalPrecision, MemoryStrategy};
pub use safety::SafetyConfig;
pub use optimizations::OptimizationConfig;
```

### Integration Exports
```rust
pub use nuts_adapter::{NUTSAdapter, create_nuts_adapter_from_lazy_program};
pub use python_bridge::{LazyProgramToGraph, PythonOperation};
// ... other integration types
```

## Future Extensions

This structure makes it easy to add:
- **New backends**: LLVM backend in `backend/llvm/`
- **New integrations**: Stan bridge in `integration/stan_adapter.rs`
- **New configurations**: Memory management in `config/memory.rs`

The directory structure is self-documenting and scales naturally with the complexity of the autodiff system.