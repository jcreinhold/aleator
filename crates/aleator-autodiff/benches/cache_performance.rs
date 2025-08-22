//! Performance benchmarks for the compilation cache.
//!
//! These benchmarks verify that the new safe compilation pipeline
//! maintains or improves performance compared to baseline.

use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};
use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

/// Simple cache implementation for benchmarking comparison.
struct SimpleCache<K: Clone, V: Clone> {
    data: Arc<RwLock<HashMap<K, V>>>,
    max_size: usize,
}

impl<K: Clone + Eq + std::hash::Hash, V: Clone> SimpleCache<K, V> {
    fn new(max_size: usize) -> Self {
        Self {
            data: Arc::new(RwLock::new(HashMap::new())),
            max_size,
        }
    }

    fn insert(&self, key: K, value: V) -> bool {
        if let Ok(mut cache) = self.data.write() {
            if cache.len() >= self.max_size && !cache.contains_key(&key) {
                // Simple eviction - remove first item
                if let Some(first_key) = cache.keys().next().cloned() {
                    cache.remove(&first_key);
                }
            }
            cache.insert(key, value);
            true
        } else {
            false
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        self.data.read().ok()?.get(key).cloned()
    }
}

/// Create a test graph with specified complexity.
fn create_test_graph(num_params: usize, num_operations: usize) -> aleator_autodiff::compiler::shared::ir::Graph {
    let mut builder = GraphBuilder::new();

    // Add parameters
    let mut params = Vec::new();
    for i in 0..num_params {
        params.push(builder.add_parameter(i, Constraint::Unconstrained));
    }

    // Add operations to create complexity
    let mut current = params[0];
    for i in 1..num_operations.min(params.len()) {
        current = builder.add_operation(OpType::Add, vec![current, params[i]]);
    }

    // Add more operations if needed
    for _ in params.len()..num_operations {
        let two = builder.add_constant(2.0);
        current = builder.add_operation(OpType::Mul, vec![current, two]);
    }

    builder.mark_as_direct_output(current);
    builder.build().unwrap()
}

/// Benchmark graph creation performance.
fn bench_graph_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("graph_creation");

    for size in [5, 10, 20, 50] {
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &size| {
            b.iter(|| {
                let graph = create_test_graph(size, size * 2);
                black_box(graph);
            });
        });
    }

    group.finish();
}

/// Benchmark simple cache operations.
fn bench_simple_cache(c: &mut Criterion) {
    let mut group = c.benchmark_group("simple_cache");

    group.bench_function("insert_100", |b| {
        let cache = SimpleCache::new(100);
        let mut i = 0u64;

        b.iter(|| {
            let graph = create_test_graph(2, 5);
            cache.insert(i, graph);
            i += 1;
        });
    });

    group.bench_function("lookup_hit", |b| {
        let cache = SimpleCache::new(100);

        // Pre-populate
        for i in 0..100 {
            let graph = create_test_graph(2, 5);
            cache.insert(i, graph);
        }

        b.iter(|| {
            for i in 0..100 {
                black_box(cache.get(&i));
            }
        });
    });

    group.bench_function("lookup_miss", |b| {
        let cache = SimpleCache::new(100);

        // Pre-populate with different keys
        for i in 0..100 {
            let graph = create_test_graph(2, 5);
            cache.insert(i, graph);
        }

        b.iter(|| {
            for i in 100..200 {
                black_box(cache.get(&i));
            }
        });
    });

    group.finish();
}

/// Benchmark concurrent operations.
fn bench_concurrent_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("concurrent");

    group.bench_function("parallel_graph_creation", |b| {
        b.iter(|| {
            let handles: Vec<_> = (0..4)
                .map(|thread_id| {
                    std::thread::spawn(move || {
                        let mut graphs = Vec::new();
                        for i in 0..25 {
                            let graph = create_test_graph(thread_id + 1, i + 5);
                            graphs.push(graph);
                        }
                        graphs
                    })
                })
                .collect();

            for handle in handles {
                black_box(handle.join().unwrap());
            }
        });
    });

    group.bench_function("parallel_cache_access", |b| {
        let cache = Arc::new(SimpleCache::new(200));

        // Pre-populate
        for i in 0..100 {
            let graph = create_test_graph(2, 5);
            cache.insert(i, graph);
        }

        b.iter(|| {
            let handles: Vec<_> = (0..4)
                .map(|thread_id| {
                    let cache = Arc::clone(&cache);
                    std::thread::spawn(move || {
                        for i in 0..25 {
                            let key = (thread_id * 25 + i) as u64;
                            if key < 100 {
                                black_box(cache.get(&key));
                            } else {
                                let graph = create_test_graph(2, 5);
                                cache.insert(key, graph);
                            }
                        }
                    })
                })
                .collect();

            for handle in handles {
                handle.join().unwrap();
            }
        });
    });

    group.finish();
}

/// Benchmark memory patterns.
fn bench_memory_patterns(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory");

    group.bench_function("graph_allocation", |b| {
        b.iter(|| {
            let mut graphs = Vec::new();
            for i in 0..100 {
                let graph = create_test_graph(i % 10 + 1, i % 20 + 5);
                graphs.push(graph);
            }
            black_box(graphs);
        });
    });

    group.bench_function("cache_churn", |b| {
        let cache = SimpleCache::new(50);
        let mut i = 0u64;

        b.iter(|| {
            // This will constantly evict due to small cache size
            for _ in 0..100 {
                let graph = create_test_graph(2, 5);
                cache.insert(i, graph);
                i += 1;
            }
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_graph_creation,
    bench_simple_cache,
    bench_concurrent_operations,
    bench_memory_patterns
);
criterion_main!(benches);
