# Validation Module

Parameter validation for safe JIT execution preventing memory corruption from problematic parameter values.

## Files

### Core Validation Infrastructure
- **mod.rs** - Main module exports for parameter validation
- **parameter_validator.rs** - Comprehensive parameter validation to prevent JIT memory corruption

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Each validator has one job - check parameter safety
- **Not Complected**: Validation separate from execution logic
- **Deep Module**: Complex validation logic hidden behind simple API

## Validation Architecture

### Why This Design

The validation module prevents JIT memory corruption by catching problematic parameter values:
- **Memory safety**: Extreme values (NaN, infinity) can cause buffer overflows corrupting JIT code
- **Performance balance**: Configurable safety levels balance protection vs overhead
- **Early detection**: Catch issues before they reach JIT execution
- **Structured errors**: Clear error types for different validation failures

### Core Algorithm

1. **Safety Level Selection**: Choose validation depth based on performance requirements
2. **Basic Validation**: NaN/infinity checks (essential for memory safety)
3. **Range Validation**: Optional bounds checking for parameter domains
4. **Paranoid Validation**: Comprehensive checks including overflow risk detection
5. **Result Validation**: Optional output validation for debugging

## Parameter Validator

### Safety Levels

**SafetyLevel** provides configurable validation depth:
- **Production**: Fast NaN/infinity checks (~0.1% overhead)
- **Debug**: Adds range checking (~1% overhead)
- **Paranoid**: Comprehensive validation (~5% overhead)

### Validation Features

- **NaN handling**: Configurable policies (Reject, Replace, Allow)
- **Range constraints**: Optional parameter bounds checking
- **Result validation**: Output validation for debugging
- **Performance tracking**: Instrumented validation with overhead monitoring

### Key Safety Checks

#### Production Level (Essential)
- **NaN detection**: Prevents NaN propagation causing memory corruption
- **Infinity detection**: Prevents overflow in JIT arithmetic
- **Finite validation**: Core safety requirement for JIT stability

#### Debug Level (Development)
- **Range constraints**: Parameter domain validation
- **Bounds checking**: Prevent out-of-domain computations
- **Extended validation**: Additional safety checks

#### Paranoid Level (Testing)
- **Overflow detection**: Extremely large values that might cause issues
- **Subnormal detection**: Performance warning for denormalized numbers
- **Comprehensive checks**: All possible validation rules

## Error Handling

### Structured Error Types

**ValidationError** provides comprehensive error classification:
- **NonFinite**: NaN or infinity detected with index and value
- **OutOfRange**: Parameter outside configured bounds
- **SizeMismatch**: Parameter count validation
- **InvalidResult**: Result validation failures
- **Custom**: Extensible validation rule failures

### Error Context

- **Index tracking**: Precise location of validation failures
- **Value reporting**: Actual problematic values for debugging
- **Range information**: Expected bounds for out-of-range errors
- **Custom messages**: Detailed explanations for complex validation failures

## NaN Policy Management

### Policy Options

**NaNPolicy** provides flexible NaN handling:
- **Reject**: Fail validation on any NaN (default, safest)
- **Replace**: Replace NaN with specified value (requires mutable parameters)
- **Allow**: Pass NaN through (unsafe, for specialized use cases)

### Safety Considerations

- **Reject policy**: Recommended for production use
- **Replace policy**: Useful for debugging with caution
- **Allow policy**: Only for special algorithms that handle NaN explicitly

## Range Constraints

### Constraint Management

**RangeConstraints** provides parameter domain validation:
- **Inclusive bounds**: Min/max values with endpoint inclusion
- **Finite validation**: Range bounds must be finite
- **Consistency checking**: Min must be ≤ max
- **Fast containment**: Efficient value-in-range testing

### Use Cases

- **Physical constraints**: Parameters with natural bounds (probabilities, rates)
- **Numerical stability**: Prevent extreme values causing instability
- **Domain validation**: Ensure parameters are in valid mathematical domains

## Performance Optimization

### Validation Overhead

Performance impact by safety level:
- **Production**: ~0.1% overhead (only essential checks)
- **Debug**: ~1% overhead (adds range validation)
- **Paranoid**: ~5% overhead (comprehensive validation)

### Optimization Strategies

- **Early termination**: Stop on first validation failure
- **Level-based checks**: Only perform checks needed for safety level
- **Efficient iteration**: Single pass through parameter arrays
- **Minimal allocation**: Zero-allocation validation paths

## Integration Points

### JIT Compilation

- **Pre-execution validation**: Check parameters before JIT function calls
- **Memory safety**: Prevent corruption of JIT code memory
- **Early failure**: Fail fast before expensive computation

### Service Integration

- **SafeCompilationService**: Integrated parameter validation
- **Adaptive safety**: Dynamic safety level adjustment
- **Error propagation**: Clear error reporting to higher layers

### NUTS Integration

- **NUTS sampling**: Validated parameters for gradient computation
- **Performance tuning**: Production level for maximum sampling speed
- **Debug support**: Enhanced validation for model development

## Memory Safety Features

### Corruption Prevention

The validator specifically prevents the memory corruption that caused illegal instruction errors:
- **NaN arithmetic**: NaN in arithmetic can cause undefined behavior
- **Buffer overflows**: Extreme values can cause array bounds violations
- **Code corruption**: Buffer overflows can overwrite JIT code memory
- **Instruction poisoning**: Corrupted JIT code leads to illegal instructions

### Safety Guarantees

- **Finite validation**: All parameters guaranteed finite after validation
- **Bounds checking**: Parameters within expected ranges when configured
- **Result validation**: Outputs validated to catch computation errors
- **Error isolation**: Validation failures don't affect JIT memory

## Testing Strategy

### Comprehensive Coverage

- **Error path testing**: All validation failure modes tested
- **Performance validation**: Overhead measurements for each safety level
- **Edge case handling**: Boundary values, special numbers
- **Policy behavior**: All NaN policy variants tested
- **Large scale testing**: Performance with large parameter arrays

### Validation Verification

- **Positive tests**: Valid parameters pass validation
- **Negative tests**: Invalid parameters properly rejected
- **Boundary testing**: Edge cases and corner conditions
- **Performance benchmarks**: Validation overhead measurement

## Purpose

This module provides essential memory safety for JIT execution by validating parameters before they can cause memory corruption. The design balances safety requirements with performance needs through configurable validation levels, ensuring that the system can prevent the illegal instruction errors that motivated this safety redesign while maintaining high performance for production NUTS sampling.