use aleator_core::backend::{ComputationBackend, NativeBackend, TensorBackend};
use aleator_core::value::{Shape, Value};

fn main() {
    println!("Testing unified value system...");

    // Test scalar arithmetic
    let a = Value::<NativeBackend>::from_f64(2.0);
    let b = Value::<NativeBackend>::from_f64(3.0);

    let sum = &a + &b;
    println!("2 + 3 = {:?}", sum.to_f64());

    let product = &a * &b;
    println!("2 * 3 = {:?}", product.to_f64());

    // Test tensor creation
    let data = NativeBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
    let tensor = Value::<NativeBackend>::tensor(data, Shape::new(vec![2, 2]));
    println!("Created tensor with shape: {}", tensor.shape());

    // Test scalar-tensor operations
    let scaled = &tensor * &a;
    println!("Tensor * 2 = {:?}", scaled.shape());

    // Test mathematical functions
    let exp_val = a.exp();
    println!("exp(2) = {:?}", exp_val.to_f64());

    // Test extended tensor operations
    let zeros = NativeBackend::zeros(&[3, 3]);
    let ones = NativeBackend::ones(&[3, 3]);

    let _sum_tensor = NativeBackend::tensor_add(&zeros, &ones);
    println!("zeros + ones created successfully");

    // Test matrix multiplication
    let mat_a = NativeBackend::tensor_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let mat_b = NativeBackend::tensor_from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);
    let mat_c = NativeBackend::tensor_matmul(&mat_a, &mat_b);
    let result_data = NativeBackend::tensor_to_scalars(&mat_c);
    println!("Matrix multiplication result: {result_data:?}");

    // Test broadcasting
    let small = NativeBackend::tensor_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let _broadcast = NativeBackend::tensor_broadcast(&small, &[2, 3]);
    println!("Broadcast [3] to [2, 3] successful");

    println!("\nAll tests passed!");
}
