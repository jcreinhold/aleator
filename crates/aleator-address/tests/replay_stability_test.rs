//! Test to verify address stability across multiple model executions.
//!
//! This test demonstrates that the new context-owned addressing system
//! provides stable addresses across model runs, enabling MCMC replay.

use aleator_address::{Address, AddressCounter, SiteType};
use fxhash::FxHashMap;
use tracing::info;
use tracing_subscriber::EnvFilter;

/// Initialize tracing subscriber if `RUST_LOG` is set
fn setup_tracing() {
    tracing_subscriber::fmt()
        .compact()
        .without_time()
        .with_target(false)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init()
        .ok(); // Ignore errors if subscriber is already set
}

/// Simulate a simple probabilistic model
fn model_execution(counter: &mut AddressCounter) -> Vec<Address> {
    let mut addresses = Vec::new();

    // Simulate a model with a loop (common in probabilistic programming)
    for _ in 0..3 {
        // Simulate sampling from Normal distribution (type_id = 0)
        addresses.push(counter.next_address(SiteType::Sample, 0));
    }

    addresses
}

#[test]
fn test_address_stability_across_executions() {
    setup_tracing();

    // Create separate counters for each execution (simulating separate contexts)
    let mut counter1 = AddressCounter::new();
    let mut counter2 = AddressCounter::new();
    let mut counter3 = AddressCounter::new();

    // First execution - like initial MCMC sampling
    let first_run = model_execution(&mut counter1);
    info!("First run addresses: {:?}", first_run);

    // Second execution - like MCMC replay with fresh counter
    let second_run = model_execution(&mut counter2);
    info!("Second run addresses: {:?}", second_run);

    // Third execution - another MCMC replay with fresh counter
    let third_run = model_execution(&mut counter3);
    info!("Third run addresses: {:?}", third_run);

    // Addresses should be the same across runs for MCMC to work!
    assert_eq!(first_run, second_run, "Addresses should be stable across executions");
    assert_eq!(second_run, third_run, "Every replay should use same addresses");
}

#[test]
fn test_mcmc_replay_simulation() {
    setup_tracing();

    // Simulate MCMC storing values by address
    let mut stored_values: FxHashMap<Address, f64> = FxHashMap::default();

    // Initial model run - store sampled values
    info!("\n=== Initial MCMC Sample ===");
    let mut initial_counter = AddressCounter::new();
    for i in 0..3 {
        let addr = initial_counter.next_address(SiteType::Sample, 0); // Normal distribution
        let value = f64::from(i) * 0.5; // Simulated sample
        stored_values.insert(addr, value);
        info!("Stored value {} at address {:?}", value, addr);
    }

    // Replay attempt - try to look up stored values with fresh counter
    info!("\n=== MCMC Replay Attempt ===");
    let mut replay_counter = AddressCounter::new(); // Fresh counter for replay
    let mut replay_success = true;
    for _ in 0..3 {
        let addr = replay_counter.next_address(SiteType::Sample, 0);
        if let Some(&value) = stored_values.get(&addr) {
            info!("✓ Found stored value {} at address {:?}", value, addr);
        } else {
            info!("✗ FAILED to find value at address {:?}", addr);
            info!("  Available addresses: {:?}", stored_values.keys().collect::<Vec<_>>());
            replay_success = false;
        }
    }

    assert!(replay_success, "Replay should succeed with context-owned counters.");
}
