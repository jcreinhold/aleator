#!/usr/bin/env python3
"""Simple test for burn backend availability."""

import aleator

# Try creating BurnBackend
print("Attempting to create BurnBackend...")
try:
    backend = aleator.BurnBackend()
    print(f"Success! Created: {backend}")
    print(f"Backend type: {backend.backend_type}")
    print(f"Supports autodiff: {backend.supports_autodiff}")
except Exception as e:
    print(f"Failed with error: {type(e).__name__}: {e}")

# Try creating AutodiffScalar
print("\nAttempting to create AutodiffScalar...")
try:
    scalar = aleator.AutodiffScalar(3.14)
    print(f"Success! Created: {scalar}")
    print(f"Value: {scalar.value()}")
except Exception as e:
    print(f"Failed with error: {type(e).__name__}: {e}")

# Try using burn distribution
print("\nAttempting to create Normal with burn backend...")
try:
    backend = aleator.BurnBackend()
    dist = aleator.Normal(0.0, 1.0, backend=backend)
    print("Success! Created distribution")
    sample = dist.sample()
    print(f"Sample type: {type(sample)}")
    print(f"Sample: {sample}")
except Exception as e:
    print(f"Failed with error: {type(e).__name__}: {e}")
