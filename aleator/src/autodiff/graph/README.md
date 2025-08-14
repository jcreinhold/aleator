# Computation Graph System

Core graph-based automatic differentiation implementation.

## Core Files

### `node.rs`
**Purpose**: Defines the graph node types.

**Types**:
- `NodeId` - Wrapper around usize for node identification
- `Node` - Enum with three variants:
  - `Parameter { idx, constraint, prior }` - Model parameters
  - `Constant(f64)` - Constant values
  - `Operation { op, inputs }` - Computed values
- `Constraint` - Parameter constraints (Unconstrained, Positive, UnitInterval)
- `Distribution` - Prior distributions (Normal, Gamma, Beta, Uniform)
- `OpType` - Mathematical operations (Add, Mul, Div, Sqrt, Exp, Log, etc.)

**Status**: ✓ Correct design.

### `graph.rs`
**Purpose**: The computation graph data structure.

**Types**:
- `ComputationGraph` - Main graph struct with nodes and edges
- `GraphBuilder` - Builder for constructing graphs
- `GraphError` - Error types for graph operations

**Key Methods**:
- `add_node` - Add a node to graph
- `topological_order` - Get evaluation order
- `validate` - Check graph integrity
- `required_nodes` - Find all dependencies

**Status**: ✓ Correct implementation.

### `builder.rs`
**Purpose**: High-level API for building graphs with natural syntax.

**Types**:
- `RecordingContext` - Records operations into a graph
- `Value` - Wrapper that enables operator overloading (`sigma = 1 / tau.sqrt()`)

**Key Methods**:
- `sample` - Add parameter with prior
- `observe` - Add observation
- `constant` - Add constant value
- Operator overloading for natural math syntax

**Status**: ✓ Good API design.

### `compiler.rs`
**Purpose**: Compile graphs to machine code.

**Types**:
- `Compiler` - Main compiler
- `CompiledGradient` - Compiled function wrapper

**THE BUG**: The compiler converts graphs to LinearizedOps in `graph_to_trace()`, losing dependency information! This is why dependent models fail.

**Fix Needed**: Remove `graph_to_trace()` and make the compiler traverse the graph directly, emitting Cranelift IR for each node in topological order.

### `linearized_ops.rs`
**Purpose**: Linear sequence of operations for simple models.

**Types**:
- `LinearOp` - Enum of linear operations
- `LinearizedOps` - Container for operations

**Issue**: Cannot represent dependencies between computed values. Was designed for the direct (non-graph) compilation path but is being misused for graphs.

**Action**: Either remove entirely or keep only for legacy non-graph path.

### `sufficient_stats.rs`
**Purpose**: Sufficient statistics for batch observations.

**Type**:
- `SufficientStats` - Enum for different distribution types

**Status**: ✓ Good optimization for batch data.

### `errors.rs`
**Purpose**: Error types for the module.

**Types**: Various error enums (DirectAutodiffError, CompilationError, etc.)

**Status**: ✓ Comprehensive error handling.

## The Core Problem

The system has two compilation paths mixed together:

1. **Graph path** (for dependent models): Graph → Compiler → Cranelift
2. **Direct path** (legacy): Program → LinearizedOps → CraneliftCompiler

The bug is that the graph compiler converts to LinearizedOps, mixing the two paths and losing information.

## Solution

Make the `Compiler` in `compiler.rs` directly traverse the `ComputationGraph` and emit Cranelift IR without the LinearizedOps intermediate step. This will preserve dependencies and fix the failing tests.