// Standalone test for Value implementation
use aleator_core::backend::{ComputationBackend, SimpleBackend};
use aleator_core::value::{Shape, Value};

fn main() {
    println!("Testing Value implementation...");

    // Test scalar creation
    let a = Value::<SimpleBackend>::from_f64(2.0);
    let b = Value::<SimpleBackend>::from_f64(3.0);

    println!("a = {a:?}");
    println!("b = {b:?}");

    // Test arithmetic
    let sum = &a + &b;
    println!("a + b = {:?} = {}", sum, sum.to_f64().unwrap());

    let product = &a * &b;
    println!("a * b = {:?} = {}", product, product.to_f64().unwrap());

    // Test functions
    let exp_a = a.exp();
    println!("exp(a) = {:?} = {}", exp_a, exp_a.to_f64().unwrap());

    // Test tensor
    let data = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
    let tensor = Value::<SimpleBackend>::tensor(data, Shape::new(vec![2, 2]));
    println!("tensor = {tensor:?}");

    // Test scalar-tensor broadcast
    let scaled = &a * &tensor;
    println!("a * tensor = {scaled:?}");

    println!("All tests passed!");
}
