//! Demonstrates the ergonomic indexed address creation with automatic type conversion.
//!
//! The `IntoIndex` trait eliminates manual casting when working with different integer types,
//! making code cleaner and less error-prone.

use aleator::Context;
use aleator::address::{Address, IntoAddress};
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::normal;

fn main() {
    println!("=== Indexed Address Usage Examples ===\n");

    // Create a base address for our parameter array
    let weights = Address::static_addr("weights");

    // 1. Direct usage with various integer types - all work without casting!
    println!("1. Direct indexing with different integer types:");
    let w_u8 = Address::indexed(weights.clone(), 5u8);
    let w_u16 = Address::indexed(weights.clone(), 5u16);
    let w_u32 = Address::indexed(weights.clone(), 5u32);
    let w_usize = Address::indexed(weights.clone(), 5usize);
    let w_i32 = Address::indexed(weights.clone(), 5i32);

    println!("   All produce the same address: {w_u8}");
    assert_eq!(format!("{w_u8}"), format!("{w_u16}"));
    assert_eq!(format!("{w_u16}"), format!("{w_u32}"));
    assert_eq!(format!("{w_u32}"), format!("{w_usize}"));
    assert_eq!(format!("{w_usize}"), format!("{w_i32}"));

    // 2. Natural array iteration - the primary use case
    println!("\n2. Natural array iteration (no casting needed!):");
    let data = [1.0, 2.0, 3.0, 4.0, 5.0];

    // Before: Required manual casting
    // for i in 0..data.len() {
    //     let addr = Address::indexed(weights.clone(), i as u32);  // Annoying!
    // }

    // After: Works naturally with usize from .len()
    for (i, datum) in data.iter().enumerate() {
        let addr = Address::indexed(weights.clone(), i);
        println!("   {addr} = {datum}");
    }

    // 3. Using with probabilistic context
    println!("\n3. Using indexed addresses in a probabilistic model:");
    let backend = NativeBackend::<f64>::new();
    let mut ctx = Context::new(backend.clone());

    // Sample array parameters naturally
    let prior = normal(&backend, 0.0, 1.0);
    let mut sampled_weights = Vec::new();

    for i in 0..5 {
        // No casting needed - usize works directly!
        let weight = ctx.sample(Address::indexed(weights.clone(), i), &prior).unwrap();
        sampled_weights.push(weight.as_scalar());
    }

    println!("   Sampled weights: {sampled_weights:?}");

    // 4. Tuple syntax for convenience
    println!("\n4. Tuple syntax with automatic conversion:");
    for i in 0..3 {
        let addr: Address = ("layer", i).into_address();
        println!("   {addr}");
    }

    // 5. Nested indexing for matrices
    println!("\n5. Nested indexing for multi-dimensional arrays:");
    let matrix = Address::static_addr("matrix");
    for i in 0..2 {
        for j in 0..3 {
            // Both indices use usize naturally
            let row = Address::indexed(matrix.clone(), i);
            let element = Address::indexed(row, j);
            println!("   {element}");
        }
    }

    // 6. Error handling for edge cases
    println!("\n6. Edge cases are handled gracefully:");

    // This works fine on all platforms
    let max_u32_index = u32::MAX;
    let addr_max = Address::indexed(weights, max_u32_index);
    println!("   Maximum valid index: {addr_max}");

    // On 64-bit systems, this would panic if you try to use an index > u32::MAX
    // let huge_index: usize = (u32::MAX as usize) + 1;
    // let addr_overflow = Address::indexed(weights.clone(), huge_index); // Panic!

    // Negative indices are caught at runtime
    // let negative_index = -1i32;
    // let addr_negative = Address::indexed(weights.clone(), negative_index); // Panic!

    println!("\n=== Summary ===");
    println!("The IntoIndex trait provides:");
    println!("- Zero-cost abstraction (compile-time type resolution)");
    println!("- Natural usage with array.len() and loop indices");
    println!("- Type safety with clear error messages");
    println!("- Backwards compatibility with existing u32 code");
}
