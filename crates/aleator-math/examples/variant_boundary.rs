#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]

use aleator_math::linalg::{matrix::CovarianceMatrix, workspace::Workspace};
use std::time::Instant;

fn main() {
    println!("Testing Small vs Large variant performance boundary:\n");

    // Test dimensions around the boundary
    for dim in [5, 10, 15, 20, 30, 32, 33, 40, 50] {
        let mut matrix = CovarianceMatrix::identity(dim);
        let v = vec![1.0; dim];
        let mut workspace = Workspace::acquire(dim);

        // Warm up
        for _ in 0..100 {
            let _ = matrix.solve_with_workspace(&v, &mut workspace);
        }

        // Measure
        let start = Instant::now();
        let iterations = 100_000;
        for _ in 0..iterations {
            let _ = matrix.solve_with_workspace(&v, &mut workspace).unwrap();
        }
        let elapsed = start.elapsed();

        let per_solve = elapsed / iterations;
        let variant = if dim <= 32 { "Small" } else { "Large" };

        println!("Dim {:2} ({:5}): {:>7.1} ns/solve", dim, variant, per_solve.as_nanos());
    }
}
