# Infrastructure Module

Supporting infrastructure and cross-cutting concerns for automatic differentiation including error handling and debugging utilities.

## Files

### Core Infrastructure
- **mod.rs** - Main module exports for infrastructure utilities
- **errors.rs** - Comprehensive error types for autodiff operations
- **debug.rs** - Debug-only utilities for tracking errors and debugging gradient computation

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Each utility has a focused purpose (errors, debugging)
- **Not Complected**: Infrastructure concerns separated from business logic
- **Deep Module**: Complex error formatting and debug tracking hidden behind simple interfaces

## Infrastructure Architecture

### Why This Design

The infrastructure module provides essential supporting functionality:
- **Error management**: Structured error types for all autodiff operations
- **Debug support**: Zero-overhead debugging utilities for development
- **Cross-cutting concerns**: Functionality needed across all autodiff components
- **User experience**: Clear error messages and debugging information

## Error Handling

### Comprehensive Error Types

**AutodiffError** provides structured error handling for all operations:
- **Trace errors**: Issues during execution tracing
- **Compilation errors**: JIT compilation failures
- **Optimization errors**: IR optimization problems
- **Graph errors**: Computation graph issues
- **Memory errors**: Allocation and memory management failures
- **Context errors**: Integration with aleator-core
- **Runtime errors**: Execution-time failures

### Specialized Error Categories

#### Compilation Errors
- **Dynamic models**: Models too dynamic for compilation (fallback to tape)
- **Type mismatches**: Incorrect types in compiled code
- **Parameter count**: Invalid parameter array sizes
- **Platform support**: JIT compilation unavailable

#### Domain-Specific Errors
- **Unsupported distributions**: Distribution types not implemented
- **Graph construction**: Issues building computation graphs
- **Runtime execution**: Errors during JIT function execution

### Error Design Features

- **Transparent conversion**: From aleator-core errors using `#[from]`
- **Structured information**: Expected vs actual values for mismatches
- **Clear messages**: User-friendly error descriptions
- **Result type**: `AutodiffResult<T>` for consistent error handling

## Debug Infrastructure

### Zero-Overhead Debugging

**Debug utilities** provide comprehensive debugging without release mode overhead:
- **Conditional compilation**: Debug code only active in debug builds
- **Thread-local storage**: Per-thread error tracking
- **Mathematical error detection**: Domain violations and invalid operations
- **Rich error context**: Operation tracking and parameter capture

### Mathematical Error Tracking

**MathErrorKind** captures mathematical domain violations:
- **LogOfNonPositive**: Log of zero or negative values
- **DivisionByZero**: Division by zero in gradient computation
- **SqrtOfNegative**: Square root of negative values
- **InvalidBetaParams**: Beta distribution with invalid alpha/beta
- **InvalidGammaParams**: Gamma distribution with invalid shape/rate

### Error Context Management

**ErrorContext** provides rich debugging information:
- **Error records**: Detailed tracking of mathematical errors
- **Operation context**: Current operation being executed
- **Parameter capture**: Input parameters that caused errors
- **Instruction tracking**: Location in IR where errors occur

### Debug Features

#### Error Recording
- **Automatic tracking**: Errors recorded during gradient computation
- **Input value capture**: Parameters that caused mathematical errors
- **Operation identification**: Which gradient operation failed
- **Instruction indexing**: Precise location in computation graph

#### User-Friendly Formatting
- **Formatted error messages**: Clear, visually appealing error output
- **Context information**: Operation location and input parameters
- **Helpful suggestions**: Guidance for fixing common mathematical errors
- **ASCII art formatting**: Clear visual separation of error information

## Performance Characteristics

### Release Mode Optimization

Debug infrastructure has zero overhead in release builds:
- **Conditional compilation**: Debug code eliminated in release builds
- **No-op functions**: Debug calls become empty in optimized builds
- **Thread-local optimization**: No TLS overhead in release mode
- **Zero allocation**: No debug data structures in production

### Debug Mode Features

Enhanced debugging without significant performance impact:
- **Thread-local storage**: Per-thread error context
- **Lazy formatting**: Error messages formatted only when needed
- **Efficient recording**: Minimal overhead for error tracking
- **Memory management**: Automatic cleanup of debug contexts

## Integration Points

### Compiler Integration

- **Error propagation**: Structured errors throughout compilation pipeline
- **Debug hooks**: Error recording integration in JIT functions
- **Context management**: Setup/cleanup of debug contexts

### Service Integration

- **Error handling**: Integration with SafeCompilationService
- **Debug support**: Optional debugging for development
- **User feedback**: Clear error messages for model developers

### Algorithm Integration

- **Common errors**: Shared error types across all differentiation algorithms
- **Debug infrastructure**: Mathematical error detection in gradient computation
- **Consistent handling**: Uniform error handling patterns

## Error Message Quality

### Mathematical Error Guidance

Debug messages provide specific guidance for common issues:
- **Log domain**: "Log requires positive values"
- **Division safety**: "Check distribution parameters"
- **Variance constraints**: "Ensure variance parameters are non-negative"
- **Distribution parameters**: "Ensure alpha > 0 and beta > 0"

### Context Information

Error messages include helpful context:
- **Parameter values**: Actual values that caused errors
- **Operation location**: Where in the computation graph errors occurred
- **Instruction index**: Precise IR instruction that failed
- **Input parameters**: Complete parameter array for debugging

## Development Workflow

### Debug Mode Usage

Development workflow with debug support:
1. **Setup context**: Initialize debug tracking for thread
2. **Execute computation**: Run gradient computation with error tracking
3. **Check errors**: Examine any mathematical errors that occurred
4. **Format output**: Generate user-friendly error messages
5. **Clear context**: Clean up debug state

### Error Analysis

Debug infrastructure helps identify:
- **Parameter issues**: Values causing mathematical domain violations
- **Model structure**: Operations that commonly fail
- **Edge cases**: Boundary conditions causing errors
- **Performance hotspots**: Operations requiring validation

## Purpose

This module provides essential infrastructure for robust automatic differentiation by handling errors gracefully and providing comprehensive debugging support. The design ensures that development is well-supported with detailed error information while maintaining zero overhead in production builds through conditional compilation and careful performance optimization.