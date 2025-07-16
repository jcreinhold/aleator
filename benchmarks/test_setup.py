#!/usr/bin/env python
"""Test that the benchmarking environment is set up correctly."""

import sys

def test_imports():
    """Test that all required packages can be imported."""
    imports = [
        ("CmdStanPy", "cmdstanpy"),
        ("Pyro", "pyro"),
        ("NumPy", "numpy"),
        ("Pandas", "pandas"),
        ("Matplotlib", "matplotlib"),
        ("Aleator", "aleator_py"),
    ]
    
    failed = []
    for name, module in imports:
        try:
            __import__(module)
            print(f"✓ {name} imported successfully")
        except ImportError as e:
            print(f"✗ {name} import failed: {e}")
            failed.append(name)
    
    if failed:
        print(f"\nFailed imports: {', '.join(failed)}")
        return False
    return True

def test_aleator():
    """Test basic Aleator functionality."""
    try:
        import aleator_py
        
        # Test Normal distribution
        normal = aleator_py.Normal(0, 1)
        sample = normal.sample()
        log_prob = normal.log_prob(0.5)
        
        print(f"\n✓ Aleator Normal distribution works")
        print(f"  Sample: {sample:.4f}")
        print(f"  Log prob at 0.5: {log_prob:.4f}")
        
        # Test Beta distribution
        beta = aleator_py.Beta(2, 2)
        sample = beta.sample()
        log_prob = beta.log_prob(0.5)
        
        print(f"\n✓ Aleator Beta distribution works")
        print(f"  Sample: {sample:.4f}")
        print(f"  Log prob at 0.5: {log_prob:.4f}")
        
        # Test forward sampling
        samples = aleator_py.forward_sample(normal, 1000, seed=42)
        print(f"\n✓ Forward sampling works")
        print(f"  Generated {len(samples)} samples")
        print(f"  Mean: {samples.mean():.4f}, Std: {samples.std():.4f}")
        
        return True
    except Exception as e:
        print(f"\n✗ Aleator test failed: {e}")
        return False

def test_pyro():
    """Test basic Pyro functionality."""
    try:
        import torch
        import pyro
        import pyro.distributions as dist
        
        # Test Normal distribution
        normal = dist.Normal(0, 1)
        sample = normal.sample()
        log_prob = normal.log_prob(torch.tensor(0.5))
        
        print(f"\n✓ Pyro Normal distribution works")
        print(f"  Sample: {sample.item():.4f}")
        print(f"  Log prob at 0.5: {log_prob.item():.4f}")
        
        return True
    except Exception as e:
        print(f"\n✗ Pyro test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing benchmarking environment setup...\n")
    
    all_passed = True
    all_passed &= test_imports()
    all_passed &= test_aleator()
    all_passed &= test_pyro()
    
    if all_passed:
        print("\n✅ All tests passed! Environment is ready for benchmarking.")
        sys.exit(0)
    else:
        print("\n❌ Some tests failed. Please check the setup.")
        sys.exit(1)

if __name__ == "__main__":
    main()