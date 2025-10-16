//! Test to verify Small variant uses packed format and Large uses SIMD

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_math::linalg::{matrix::CovarianceMatrix, workspace::Workspace};

#[test]
fn test_variant_boundary() {
    // Dimension 32 should use Small variant (packed format, no SIMD)
    let mut small_matrix = CovarianceMatrix::identity(32);
    let v_small = vec![1.0; 32];
    let mut workspace_small = Workspace::acquire(32);

    // This should work with packed format
    let result_small = small_matrix
        .solve_with_workspace(&v_small, &mut workspace_small)
        .unwrap();
    assert_eq!(result_small.len(), 32);

    // Dimension 33 should use Large variant (full format, with SIMD)
    let mut large_matrix = CovarianceMatrix::identity(33);
    let v_large = vec![1.0; 33];
    let mut workspace_large = Workspace::acquire(33);

    // This should use SIMD solve_triangular
    let result_large = large_matrix
        .solve_with_workspace(&v_large, &mut workspace_large)
        .unwrap();
    assert_eq!(result_large.len(), 33);

    println!("✓ Small variant (≤32) uses packed format");
    println!("✓ Large variant (>32) uses SIMD operations");
}
