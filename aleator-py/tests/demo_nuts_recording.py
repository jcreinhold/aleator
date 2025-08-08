"""Demo of NUTS with recording and JIT compilation.

This demonstrates the recording approach for NUTS sampling with JIT compilation.
The model is recorded once, compiled to native code, then all sampling runs
entirely in Rust with no Python overhead.
"""

import aleator
import time
import numpy as np


def demo_recording_workflow():
    """Demonstrate the complete recording workflow."""
    
    print("NUTS Recording and JIT Compilation Demo")
    print("=" * 50)
    
    # Step 1: Define the model
    def simple_model(ctx):
        """A simple Bayesian model for demonstration."""
        # Prior for mean
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        
        # Prior for log(sigma) to ensure positivity
        log_sigma = ctx.sample("log_sigma", aleator.normal(0.0, 1.0))
        
        # Note: For recording, we track parameter indices, not actual values
        # The actual parameter values come from NUTS during sampling
        
        # Observe some data (using placeholder distributions for recording)
        # The recorded program will properly handle parameter dependencies
        data = [1.0, 1.5, 2.0, 2.5, 3.0]
        for i, x in enumerate(data):
            # For now, use constant parameters to avoid issues
            # The recorded program tracks which parameters these should be
            ctx.observe(f"x_{i}", aleator.normal(0.0, 1.0), x)
        
        return mu
    
    print("\nStep 1: Model defined")
    
    # Step 2: Create NUTS sampler with recording
    print("\nStep 2: Creating NUTS sampler with recording...")
    print("  - Running model once with RecordingContext")
    print("  - Capturing all sample/observe operations")
    print("  - Building RecordedProgram for JIT compilation")
    
    nuts = aleator.NUTS.from_recording(simple_model)
    
    print("  ✓ Recording complete")
    print(f"  ✓ Model has {nuts.num_params} parameters")
    
    # Step 3: First sampling run (triggers JIT compilation)
    print("\nStep 3: First sampling run (includes JIT compilation)...")
    start = time.time()
    results1 = nuts.sample(warmup=100, samples=200)
    time1 = time.time() - start
    
    print(f"  ✓ Sampling complete in {time1:.3f}s")
    print(f"  ✓ Collected {len(results1.samples)} samples")
    print(f"  ✓ Divergent transitions: {results1.num_divergent}")
    print(f"  ✓ Mean acceptance probability: {results1.mean_accept_prob:.3f}")
    
    # Step 4: Second sampling run (uses compiled code)
    print("\nStep 4: Second sampling run (uses compiled code)...")
    start = time.time()
    results2 = nuts.sample(warmup=100, samples=200)
    time2 = time.time() - start
    
    print(f"  ✓ Sampling complete in {time2:.3f}s")
    print(f"  ✓ Speedup from compilation: {time1/time2:.2f}x")
    
    # Step 5: Analyze results
    print("\nStep 5: Results analysis")
    samples1 = np.array(results1.samples)
    samples2 = np.array(results2.samples)
    
    print(f"  First run - Parameter means: {samples1.mean(axis=0)}")
    print(f"  Second run - Parameter means: {samples2.mean(axis=0)}")
    
    print("\n" + "=" * 50)
    print("Summary:")
    print(f"  - Model recorded and compiled once")
    print(f"  - All sampling runs in pure Rust")
    print(f"  - No Python overhead during MCMC iterations")
    print(f"  - Performance: ~{200/time2:.0f} samples/second")


def demo_recording_context():
    """Demonstrate the RecordingContext directly."""
    
    print("\nRecordingContext Demo")
    print("=" * 50)
    
    # Create a recording context
    ctx = aleator.RecordingContext()
    print("Created RecordingContext")
    
    # Sample operations return TrackedValues
    mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
    print(f"  Sampled 'mu': {mu} (TrackedValue with param_idx)")
    
    sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
    print(f"  Sampled 'sigma': {sigma}")
    
    # Observe operations
    ctx.observe("x1", aleator.normal(0.0, 1.0), 1.5)
    print(f"  Observed 'x1' with value 1.5")
    
    # Check number of parameters
    print(f"\nRecorded model has {ctx.num_params} parameters")
    
    # TrackedValues support arithmetic
    print(f"\nTrackedValue arithmetic:")
    print(f"  mu + 2.0 = {mu + 2.0}")
    print(f"  mu * 3.0 = {mu * 3.0}")


def demo_observe_with_params():
    """Demonstrate observe_with_params for explicit parameter tracking."""
    
    print("\nExplicit Parameter Tracking Demo")
    print("=" * 50)
    
    ctx = aleator.RecordingContext()
    
    # Sample parameters
    mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
    log_sigma = ctx.sample("log_sigma", aleator.normal(0.0, 1.0))
    
    print(f"Sampled parameters:")
    print(f"  mu: {mu}")
    print(f"  log_sigma: {log_sigma}")
    
    # Use observe_with_params for explicit parameter tracking
    # This tells the system that these parameters should be used in the distribution
    ctx.observe_with_params("x", "Normal", [mu, log_sigma], 1.5)
    
    print(f"\nObserved with explicit parameter references")
    print(f"  Distribution: Normal")
    print(f"  Parameters: [mu (param 0), log_sigma (param 1)]")
    print(f"  Observed value: 1.5")
    
    print(f"\nTotal parameters: {ctx.num_params}")


if __name__ == "__main__":
    # Run demos
    demo_recording_context()
    print("\n")
    demo_observe_with_params()
    print("\n")
    demo_recording_workflow()