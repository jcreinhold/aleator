//! Simple benchmark to test autodiff implementations.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::{AutodiffResult, Variable};
use aleator::metropolis_hastings::linalg::ParameterVector;
use aleator::nuts::{AutodiffModelAdapter, LogProbabilityModel};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Simple quadratic for testing.
fn simple_quadratic(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    let x_sq = x.square()?;
    Variable::constant(-0.5) * x_sq
}

fn bench_simple_gradient(c: &mut Criterion) {
    let mut group = c.benchmark_group("simple_autodiff");

    let adapter = AutodiffModelAdapter::new(simple_quadratic, 1);
    let test_point = ParameterVector::from_slice(&[2.0]);

    group.bench_function("quadratic_gradient", |b| {
        b.iter(|| black_box(adapter.log_prob_and_gradient(&test_point).unwrap()));
    });

    group.finish();
}

criterion_group!(simple_benches, bench_simple_gradient);
criterion_main!(simple_benches);
