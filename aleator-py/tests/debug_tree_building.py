"""Debug NUTS tree building with detailed logging."""

import subprocess
import aleator as al
from aleator.lazy_distributions import Beta, Bernoulli
from aleator.recording_context import RecordingContext

def setup_rust_logging():
    """Set up Rust logging to see debug output."""
    import os
    os.environ["RUST_LOG"] = "aleator::nuts::tree=debug"

def simple_nuts_test():
    """Test NUTS with minimal configuration and debug logging."""
    setup_rust_logging()
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1])  # Single observation
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    config = al.NUTSConfig(
        target_accept_prob=0.7,
        max_tree_depth=2,  # Very small for debugging
        adapt_steps=5,     # Minimal adaptation
    )
    nuts = al.NUTS.from_lazy_program(lazy_program, config)
    
    print("Running NUTS with debug logging...")
    print("Check the output for tree building debug messages.")
    
    results = nuts.sample(warmup=2, samples=2)
    samples = [s[0] for s in results.samples]
    
    print(f"\nResults:")
    print(f"  Samples: {samples}")
    print(f"  Unique values: {len(set(samples))}")
    print(f"  Mean accept prob: {getattr(results, 'mean_accept_prob', 'N/A')}")
    print(f"  Divergent: {getattr(results, 'num_divergent', 'N/A')}")

if __name__ == "__main__":
    simple_nuts_test()