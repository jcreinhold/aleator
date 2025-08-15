"""NUTS debugging with proper Rust tracing subscriber setup."""

import subprocess
import sys
import os

def setup_tracing_subscriber():
    """Set up tracing subscriber to see Rust debug output."""
    
    # First install tracing-subscriber if needed
    try:
        # Check if we can set up Rust tracing from Python
        # We'll use environment variables and subprocess
        pass
    except ImportError:
        print("Note: Limited tracing available from Python")

def debug_nuts_with_tracing():
    """Debug NUTS with comprehensive tracing enabled."""
    
    print("Setting up NUTS debugging with Rust tracing...")
    
    # Create a simple test script that we can run with proper env vars
    test_script = '''
import numpy as np
import aleator as al
from aleator.lazy_distributions import Beta, Bernoulli
from aleator.recording_context import RecordingContext

def model(ctx):
    theta = ctx.sample("theta", Beta(2.0, 2.0))
    ctx.observe("y", Bernoulli(theta), [1, 0, 1])

recording_ctx = RecordingContext()
model(recording_ctx)
json_spec = recording_ctx.to_json()
lazy_program = al.LazyProgram.from_json(json_spec)

config = al.NUTSConfig(
    target_accept_prob=0.8,
    max_tree_depth=6,  # Smaller for detailed logging
    adapt_steps=20,    # Fewer for clearer logs
)
nuts = al.NUTS.from_lazy_program(lazy_program, config)

print("Starting NUTS with tracing...")
results = nuts.sample(warmup=10, samples=5)
samples = np.array([s[0] for s in results.samples])

print(f"Results: {len(samples)} samples")
print(f"Range: [{samples.min():.6f}, {samples.max():.6f}]")
print(f"Mean: {samples.mean():.4f}")

boundary_count = np.sum((samples < 0.01) | (samples > 0.99))
print(f"Near-boundary samples: {boundary_count}/{len(samples)}")
'''
    
    # Write to temporary file
    with open('/tmp/nuts_debug.py', 'w') as f:
        f.write(test_script)
    
    # Set up environment for maximum Rust debugging
    env = os.environ.copy()
    env.update({
        'RUST_LOG': 'trace',  # Maximum detail
        'RUST_BACKTRACE': '1',
        'RUST_LOG_STYLE': 'always',  # Force colored output
    })
    
    print("Running NUTS with RUST_LOG=trace...")
    print("=" * 60)
    
    try:
        # Run with proper environment
        result = subprocess.run([
            sys.executable, '/tmp/nuts_debug.py'
        ], env=env, capture_output=True, text=True, timeout=30)
        
        print("STDOUT:")
        print(result.stdout)
        print("\nSTDERR:")
        print(result.stderr)
        print(f"\nReturn code: {result.returncode}")
        
    except subprocess.TimeoutExpired:
        print("Process timed out after 30 seconds")
    except Exception as e:
        print(f"Error running debug script: {e}")
    
    # Clean up
    try:
        os.remove('/tmp/nuts_debug.py')
    except:
        pass

def simple_trace_test():
    """Simple test to see if we can get any Rust output."""
    
    print("\n" + "=" * 60)
    print("SIMPLE TRACE TEST")
    print("=" * 60)
    
    import aleator as al
    from aleator.lazy_distributions import Beta, Bernoulli
    from aleator.recording_context import RecordingContext
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    print("Running minimal NUTS test...")
    print("(Any Rust tracing output should appear below)")
    
    results = nuts.sample(warmup=2, samples=2)
    samples = [s[0] for s in results.samples]
    
    print(f"Got {len(samples)} samples: {samples}")
    print("If you see detailed Rust logs above, tracing is working")
    print("If not, we need to set up a tracing subscriber")

if __name__ == "__main__":
    print("NUTS Tracing Debug Session")
    print("=" * 60)
    
    # Test 1: Try simple trace
    simple_trace_test()
    
    # Test 2: Try with subprocess and full environment
    debug_nuts_with_tracing()
    
    print("\n" + "=" * 60)
    print("DEBUG SESSION COMPLETE")
    print("=" * 60)
    print("If you didn't see detailed Rust tracing output,")
    print("we may need to set up a tracing subscriber in the Rust code")
    print("or use a different approach to enable debugging")