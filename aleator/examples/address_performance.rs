//! Pure address creation performance comparison

use aleator::address::Address;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    println!("=== Address Creation Performance Comparison ===\n");

    const ITERATIONS: usize = 1_000_000;

    // Static address creation
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let addr = black_box(Address::static_addr("parameter"));
        black_box(&addr);
    }
    let static_time = start.elapsed();
    println!(
        "Static address creation:  {:?} ({:.2} ns/op)",
        static_time,
        static_time.as_nanos() as f64 / ITERATIONS as f64
    );

    // Dynamic address creation (pre-allocated string)
    let param_name = String::from("parameter");
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let addr = black_box(Address::dynamic(param_name.clone()));
        black_box(&addr);
    }
    let dynamic_clone_time = start.elapsed();
    println!(
        "Dynamic (clone String):   {:?} ({:.2} ns/op)",
        dynamic_clone_time,
        dynamic_clone_time.as_nanos() as f64 / ITERATIONS as f64
    );

    // Dynamic address creation with format!
    let start = Instant::now();
    for i in 0..ITERATIONS {
        let addr = black_box(Address::dynamic(format!("param_{}", i % 100)));
        black_box(&addr);
    }
    let dynamic_format_time = start.elapsed();
    println!(
        "Dynamic (format!):        {:?} ({:.2} ns/op)",
        dynamic_format_time,
        dynamic_format_time.as_nanos() as f64 / ITERATIONS as f64
    );

    // Indexed address creation
    let base = Address::static_addr("params");
    let start = Instant::now();
    for i in 0..ITERATIONS {
        let addr = black_box(Address::indexed(base.clone(), i.try_into().unwrap()));
        black_box(&addr);
    }
    let indexed_time = start.elapsed();
    println!(
        "Indexed address:          {:?} ({:.2} ns/op)",
        indexed_time,
        indexed_time.as_nanos() as f64 / ITERATIONS as f64
    );

    // Hierarchical address creation
    let parent = Address::static_addr("model");
    let child = Address::static_addr("layer");
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let addr = black_box(Address::hierarchical(parent.clone(), child.clone()));
        black_box(&addr);
    }
    let hierarchical_time = start.elapsed();
    println!(
        "Hierarchical address:     {:?} ({:.2} ns/op)",
        hierarchical_time,
        hierarchical_time.as_nanos() as f64 / ITERATIONS as f64
    );

    // Summary
    println!("\n=== Performance Ratios (vs Static) ===");
    println!("Static:            1.0x (baseline)");
    println!(
        "Dynamic (clone):   {:.1}x slower",
        dynamic_clone_time.as_secs_f64() / static_time.as_secs_f64()
    );
    println!(
        "Dynamic (format!): {:.1}x slower",
        dynamic_format_time.as_secs_f64() / static_time.as_secs_f64()
    );
    println!(
        "Indexed:           {:.1}x slower",
        indexed_time.as_secs_f64() / static_time.as_secs_f64()
    );
    println!(
        "Hierarchical:      {:.1}x slower",
        hierarchical_time.as_secs_f64() / static_time.as_secs_f64()
    );

    // Memory usage
    println!("\n=== Memory Usage ===");
    println!(
        "Static address:       {} bytes",
        std::mem::size_of_val(&Address::static_addr("test"))
    );
    println!(
        "Dynamic address:      {} bytes",
        std::mem::size_of_val(&Address::dynamic("test"))
    );
    println!(
        "Indexed address:      {} bytes",
        std::mem::size_of_val(&Address::indexed(Address::static_addr("base"), 0))
    );
    println!(
        "Hierarchical address: {} bytes",
        std::mem::size_of_val(&Address::hierarchical(
            Address::static_addr("parent"),
            Address::static_addr("child")
        ))
    );
}
