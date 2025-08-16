use aleator_core::math::trigamma;

#[test]
fn debug_trigamma_values() {
    println!("Testing trigamma values:");
    let test_points = vec![0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 10.0];

    for x in test_points {
        let result = trigamma(x);
        println!("trigamma({x:.1}) = {result:.12}");
    }

    // Expected values for comparison:
    println!("\nExpected values:");
    println!("trigamma(1.0) = 1.644934066848 (π²/6)");
    println!("trigamma(2.0) = 0.644934066848 (π²/6 - 1)");
    println!("trigamma(0.5) = 4.934802200545");
}
