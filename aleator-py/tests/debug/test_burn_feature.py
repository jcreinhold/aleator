#!/usr/bin/env python3
"""Test burn backend feature detection."""

import aleator

print("Testing BurnBackend creation...")
try:
    backend = aleator.BurnBackend()
    print(f"SUCCESS! Created BurnBackend: {backend}")
    print(f"Backend type: {backend.backend_type}")
    print(f"Supports autodiff: {backend.supports_autodiff}")
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")

print("\nChecking for feature detection functions...")
feature_funcs = [x for x in dir(aleator) if "feature" in x.lower() or "has_" in x or x == "FEATURES"]
print(f"Found feature functions: {feature_funcs}")

print("\nAll module attributes:")
all_attrs = [x for x in dir(aleator) if not x.startswith("_")]
print(f"Total attributes: {len(all_attrs)}")
for attr in sorted(all_attrs):
    print(f"  - {attr}")
