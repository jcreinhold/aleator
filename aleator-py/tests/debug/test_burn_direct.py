#!/usr/bin/env python3
"""Direct test of burn backend availability."""

import aleator

print("Testing direct burn backend creation...")

# Try to create BurnBackend
try:
    backend = aleator.BurnBackend()
    print(f"SUCCESS: Created BurnBackend: {backend}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

# Try to create AutodiffScalar
try:
    scalar = aleator.AutodiffScalar(3.14)
    print(f"SUCCESS: Created AutodiffScalar: {scalar}")
    print(f"Value: {scalar.value()}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

# Check if we can import from raw module
try:
    from aleator._aleator_py import FEATURES

    print(f"Raw module FEATURES: {FEATURES}")
except Exception as e:
    print(f"No FEATURES in raw module: {e}")

print(f"\naleator_py location: {aleator.__file__}")
print(f"aleator_py.__version__: {aleator.__version__}")
