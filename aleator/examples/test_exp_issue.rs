//! Quick test to debug the exp issue

#![allow(clippy::indexing_slicing)]

use aleator::autodiff::compiler::native::{BatchTransforms, NativeTransforms};

fn main() {
    println!("Testing exp functions:");

    let test_values = vec![1.0, 2.0];

    // Test single exp
    for &x in &test_values {
        let fast = NativeTransforms::exp_fast(x);
        let std = x.exp();
        println!("x={x}: fast={fast:.6}, std={std:.6}");
    }

    // Test batch exp
    let inputs = vec![1.0, 2.0];
    let mut outputs = vec![0.0; 2];

    BatchTransforms::exp_batch(&inputs, &mut outputs);

    println!("\nBatch results:");
    for i in 0..2 {
        println!(
            "  inputs[{}]={} -> outputs[{}]={:.6} (expected={:.6})",
            i,
            inputs[i],
            i,
            outputs[i],
            inputs[i].exp()
        );
    }
}
