//! Demonstration of automatic slice selection for differentiation.
//!
//! This example shows how the `SliceSelector` automatically chooses
//! the best differentiation strategy based on model characteristics.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::api::GradientContext;
use aleator_autodiff::compiler::algorithms::selector::{SelectorConfig, SliceSelector, SliceSelectorBuilder};

fn main() {
    println!("Automatic Slice Selection Demo");
    println!("===============================\n");

    // Test 1: Configuration for different scenarios
    println!("Test 1: Different configurations");
    demonstrate_configurations();
    println!();

    // Test 2: Selection by name
    println!("Test 2: Manual slice selection");
    demonstrate_manual_selection();
    println!();

    // Test 3: Automatic selection based on model
    println!("Test 3: Automatic selection");
    demonstrate_automatic_selection();
    println!();

    // Test 4: Builder pattern
    println!("Test 4: Builder pattern");
    demonstrate_builder_pattern();
}

fn demonstrate_configurations() {
    // Different configurations for different use cases
    let nuts_config = SelectorConfig::for_nuts();
    println!("  NUTS configuration:");
    println!("    - JIT enabled: {}", nuts_config.enable_jit);
    println!("    - Complexity threshold: {}", nuts_config.complexity_threshold);
    println!("    - Max compile time: {}ms", nuts_config.max_compile_time_ms);

    let exp_config = SelectorConfig::for_experimentation();
    println!("  Experimentation configuration:");
    println!("    - JIT enabled: {}", exp_config.enable_jit);
    println!("    - Prefer compile speed: {}", exp_config.prefer_compile_speed);
    println!("    - Max compile time: {}ms", exp_config.max_compile_time_ms);

    let reverse_only = SelectorConfig::reverse_only();
    println!("  Reverse-only configuration:");
    println!("    - Always uses reverse-mode with JIT");
    println!("    - Complexity threshold: {}", reverse_only.complexity_threshold);

    let tape_only = SelectorConfig::tape_only();
    println!("  Tape-only configuration:");
    println!("    - Always uses tape-based (no JIT)");
    println!("    - Complexity threshold: {}", tape_only.complexity_threshold);
}

fn demonstrate_manual_selection() {
    let mut selector = SliceSelector::new();

    // Select slices by name
    let reverse = selector.select_by_name("reverse_mode");
    match reverse {
        Ok(slice) => println!("  Selected '{}' slice", slice.name()),
        Err(e) => println!("  Error selecting reverse_mode: {e}"),
    }

    let tape = selector.select_by_name("tape_based");
    match tape {
        Ok(slice) => println!("  Selected '{}' slice", slice.name()),
        Err(e) => println!("  Error selecting tape_based: {e}"),
    }

    let auto = selector.select_by_name("auto");
    match auto {
        Ok(slice) => println!("  Selected '{}' slice (auto defaults to this)", slice.name()),
        Err(e) => println!("  Error selecting auto: {e}"),
    }

    // Try an unknown slice
    let unknown = selector.select_by_name("unknown");
    match unknown {
        Ok(_) => println!("  Unexpectedly selected unknown slice"),
        Err(e) => println!("  Expected error for unknown slice: {e}"),
    }
}

fn demonstrate_automatic_selection() {
    // Create different model complexities
    let configs = vec![
        ("Simple model", 5, true),
        ("Moderate model", 50, true),
        ("Complex model", 200, true),
        ("Simple with compile speed preference", 5, false),
    ];

    for (name, num_params, enable_jit) in configs {
        println!("  {name}:");

        let config = SelectorConfig {
            enable_jit,
            complexity_threshold: 100,
            prefer_compile_speed: !enable_jit,
            max_compile_time_ms: 5000,
        };

        let mut selector = SliceSelector::with_config(config);

        // Create a dummy context with parameters
        let mut ctx = GradientContext::new_recording();
        for i in 0..num_params {
            let _ = ctx.parameter(i, 1.0);
        }

        match selector.select_for_model(&mut ctx) {
            Ok(slice) => {
                println!("    - {num_params} parameters");
                println!("    - Selected: {}", slice.name());
            }
            Err(e) => println!("    - Error: {e}"),
        }
    }
}

fn demonstrate_builder_pattern() {
    println!("  Building custom selector:");

    let mut selector = SliceSelectorBuilder::new()
        .enable_jit(true)
        .complexity_threshold(75)
        .prefer_compile_speed(false)
        .max_compile_time_ms(10000)
        .build();

    println!("    - Custom configuration built");
    println!("    - JIT enabled: true");
    println!("    - Complexity threshold: 75");
    println!("    - Prefer compile speed: false");
    println!("    - Max compile time: 10000ms");

    // Use the selector
    let mut ctx = GradientContext::new_recording();
    for i in 0..100 {
        let _ = ctx.parameter(i, 1.0);
    }

    match selector.select_for_model(&mut ctx) {
        Ok(slice) => println!("    - Selected slice: {}", slice.name()),
        Err(e) => println!("    - Error: {e}"),
    }
}
