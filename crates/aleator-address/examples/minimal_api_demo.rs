//! Demonstration of the minimal address API with automatic loop handling.

use aleator_address::{Address, here};

fn main() {
    println!("=== Minimal Address API Demo ===\n");

    // Simple case - each call gets a unique address
    println!("Simple calls:");
    let a1 = here();
    let a2 = here();
    let a3 = here();
    println!("  a1: {a1}");
    println!("  a2: {a2}");
    println!("  a3: {a3}");
    println!("  Note: Each call from a different line gets a unique address\n");

    // Loop case - automatic unique addresses per iteration!
    println!("Loop with automatic execution counting:");
    for i in 0..5 {
        let addr = here();
        println!("  Iteration {i}: {addr}");
    }
    println!("  Note: Same call site, but each iteration gets unique count!\n");

    // Named parameters when needed
    println!("Named parameters:");
    let theta: Address = "theta".into();
    let beta: Address = "beta".into();
    println!("  theta: {theta}");
    println!("  beta: {beta}");
    println!();

    // Indexed parameters for explicit control
    println!("Indexed parameters:");
    for i in 0..3 {
        let addr: Address = ("param", i).into();
        println!("  param[{i}]: {addr}");
    }
    println!();

    // Nested loops work automatically
    println!("Nested loops with here():");
    for i in 0..2 {
        println!("  Outer loop {i}:");
        for j in 0..3 {
            let addr = here();
            println!("    Inner [{i},{j}]: {addr}");
        }
    }
    println!("  Note: Inner loop's here() tracks its own execution count!\n");

    println!("=== API Summary ===");
    println!("1. here() - Automatic address with execution counting");
    println!("2. \"name\".into() - Named address from &str");
    println!("3. (\"name\", index).into() - Indexed address");
    println!("That's the entire public API!");
}
