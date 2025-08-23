# Config Module

Performance-critical configuration for autodiff compilation and runtime behavior.

## Files

### Core Configuration
- **config.rs** - Main compiler configuration. Defines `CompilerConfig` with optimization levels, safety checks, and native transform settings.
- **adaptive_safety.rs** - Dynamic safety level adjustment based on performance metrics and validation failures.

## Compiler Configuration

### Performance Levels
- **Fast**: Maximum optimization, no safety checks, native transforms. Best for production NUTS.
- **Safe**: Maximum optimization with validation checks. Good for development and debugging.
- **Debug**: Minimal optimization, full safety checks. Best for understanding compilation issues.
- **Balanced**: Good speed/safety trade-off with moderate optimization.

### Key Settings
- **opt_level**: Cranelift JIT optimization (Debug/Balanced/Maximum)
- **check_domains**: Enable safety checks for NaN/infinity (~10-20% performance cost)
- **enable_cse**: Common subexpression elimination for duplicate computations
- **use_native_transforms**: Native functions vs IR generation (73-260x compilation speedup)

## Adaptive Safety Configuration

### Dynamic Adjustment
- Monitors validation overhead percentage
- Tracks failure counts in sliding time windows
- Automatically adjusts safety level based on performance/failure thresholds
- Includes cooldown periods to prevent oscillation

### Safety Levels
- **Production**: Minimal validation for maximum performance
- **Debug**: Moderate validation for development
- **Paranoid**: Maximum validation for critical debugging

### Performance Monitoring
- Tracks validation vs execution time ratio
- Records failure timestamps and patterns
- Provides statistics for tuning configuration
- Automatic maintenance and cleanup

## Configuration Presets

### Production
- Conservative overhead limits (1%)
- Higher failure threshold (5 failures)
- Longer windows and cooldowns for stability

### Development  
- Higher overhead tolerance (10%)
- Lower failure threshold (1 failure) for quick feedback
- Shorter windows for rapid iteration

## Purpose

This module balances performance and safety through:
- Intelligent configuration selection based on use case
- Dynamic adaptation to runtime conditions
- Performance monitoring and failure tracking
- Automatic safety level adjustment when needed

The adaptive safety system prevents both performance degradation from excessive validation and numerical issues from insufficient checking.