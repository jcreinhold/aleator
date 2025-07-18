//! Tests for thread safety and async compatibility of Value type

use aleator_core::backend::SimpleBackend;
use aleator_core::value::{Shape, Value};
use approx::assert_relative_eq;
use std::sync::Arc;
use std::thread;

type TestValue = Value<SimpleBackend>;

#[test]
fn test_value_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<TestValue>();
}

#[test]
fn test_value_is_sync() {
    fn assert_sync<T: Sync>() {}
    assert_sync::<TestValue>();
}

#[test]
fn test_value_thread_sharing() {
    let value = Arc::new(TestValue::from_f64(42.0));
    let mut handles = vec![];

    for i in 0..4 {
        let value_clone = Arc::clone(&value);
        let handle = thread::spawn(move || {
            let result = value_clone.to_f64().unwrap();
            println!("Thread {i} sees value: {result}");
            assert_relative_eq!(result, 42.0);

            // Perform operations
            let doubled = &*value_clone + &*value_clone;
            assert_relative_eq!(doubled.to_f64().unwrap(), 84.0);
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_value_send_across_threads() {
    let (tx, rx) = std::sync::mpsc::channel();

    thread::spawn(move || {
        let value = TestValue::from_f64(3.0);
        tx.send(value).unwrap();
    });

    let received = rx.recv().unwrap();
    assert_relative_eq!(received.to_f64().unwrap(), 3.0);
}

#[test]
fn test_shape_thread_safety() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Shape>();

    let shape = Arc::new(Shape::new(vec![2, 3, 4]));
    let shape_clone = Arc::clone(&shape);

    let handle = thread::spawn(move || {
        assert_eq!(shape_clone.numel(), 24);
        assert_eq!(shape_clone.rank(), 3);
    });

    handle.join().unwrap();
    assert_eq!(shape.dims(), &[2, 3, 4]);
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn test_value_async_compatibility() {
    use tokio::task;

    let value = TestValue::from_f64(10.0);

    // Test sending across async boundaries
    let result = task::spawn(async move {
        let squared = &value * &value;
        squared.to_f64().unwrap()
    })
    .await
    .unwrap();

    assert_relative_eq!(result, 100.0);
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn test_value_concurrent_async_operations() {
    use tokio::task;

    let value = Arc::new(TestValue::from_f64(5.0));

    let mut handles = vec![];

    for i in 0..10 {
        let value_clone = Arc::clone(&value);
        let handle = task::spawn(async move {
            // Simulate some async work
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

            let result = value_clone.exp();
            println!("Task {} computed exp(5) = {}", i, result.to_f64().unwrap());
            result.to_f64().unwrap()
        });
        handles.push(handle);
    }

    let results: Vec<_> = futures::future::join_all(handles).await;
    for result in results {
        assert!((result.unwrap() - 5.0f64.exp()).abs() < 1e-10);
    }
}

// Note: Tensor thread safety tests would go here once SimpleBackend supports tensors
// #[test]
// fn test_tensor_thread_safety() {
//     // SimpleBackend doesn't support tensors yet
// }

#[test]
fn test_complex_operations_thread_safety() {
    use std::sync::Mutex;

    let results = Arc::new(Mutex::new(Vec::new()));
    let mut handles = vec![];

    for i in 0..5 {
        let results_clone = Arc::clone(&results);
        let handle = thread::spawn(move || {
            let a = TestValue::from_f64(f64::from(i));
            let b = TestValue::from_f64(2.0);
            let result = &a * &b + TestValue::from_f64(1.0);

            let mut results_guard = results_clone.lock().unwrap();
            results_guard.push(result.to_f64().unwrap());
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let final_results = results.lock().unwrap();
    assert_eq!(final_results.len(), 5);

    // Verify results (order may vary due to threading)
    let mut sorted_results = final_results.clone();
    sorted_results.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(sorted_results, vec![1.0, 3.0, 5.0, 7.0, 9.0]);
    drop(final_results);
}
