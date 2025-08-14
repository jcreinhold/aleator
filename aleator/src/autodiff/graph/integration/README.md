# Integration Layer

This directory bridges between different representations (Python, NUTS, Programs) and the graph system.

## Files

### `nuts_adapter.rs`
**Purpose**: Adapter that implements `LogProbabilityModel` for NUTS sampling.

**Type**:
- `NUTSAdapter` - Wraps compiled gradient function for NUTS

**Functions**:
- `from_python_operations(Vec<PythonOperation>) -> Result<NUTSAdapter>` - Build from Python
- `create_nuts_adapter_from_lazy_program` - Alternative constructor

**Status**: ✓ This is the correct integration point for NUTS.

### `python_bridge.rs`
**Purpose**: Convert Python lazy programs to computation graphs.

**Types**:
- `PythonOperation` - Enum of operations from Python (Sample, Observe, Constant, Operation)
- `SymbolicValue` - Enum for lazy evaluation (Constant, Parameter, BinaryOp)
- `LazyProgramToGraph` - Converter from Python operations to graph

**Key Function**:
- `add_sample` - Adds parameter node
- `add_observe` - Adds observation node
- `add_operation` - Adds math operation node
- `build` - Builds final ComputationGraph

**Status**: ✓ Correct abstraction for Python integration.

### `program_recorder.rs`
**Purpose**: Records Rust Programs into LinearizedOps traces.

**Type**:
- `TracingContext` - Implements Context trait to record operations

**Functions**:
- `record_program_to_trace` - Records program execution
- `record_program_with_dimension` - Also returns parameter count

**Issue**: Creates LinearizedOps, not graphs. May be legacy code.

### `context.rs`
**Purpose**: Alternative context implementations for direct compilation.

**Types**:
- `DirectCompilerEngine` - Engine for direct compilation
- `DirectContextAdapter` - Context that uses the engine

**Issue**: Duplicate of other context types. Should be removed.

### `lazy_program_converter.rs`
**Purpose**: Convert lazy operations to... something.

**Types**:
- `LazyOperation` - Another operation enum
- `LazyProgramConverter` - Converter (mostly unimplemented)

**Issue**: Incomplete and redundant with python_bridge.

## Simplification Plan

Keep only:
- `nuts_adapter.rs` - Essential for NUTS
- `python_bridge.rs` - Essential for Python

Remove:
- `program_recorder.rs` - Use graph path instead
- `context.rs` - Redundant
- `lazy_program_converter.rs` - Incomplete and redundant