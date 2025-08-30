use aleator_distributions::sampling::new_rng;
use aleator_distributions::{
    Distribution, binomial, cauchy, chi_square, discrete_uniform, f_distribution, geometric, laplace, logistic,
    lognormal, negative_binomial, student_t, weibull,
};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_chi_square(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = chi_square(5);

    c.bench_function("chi_square_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_student_t(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = student_t(10.0);

    c.bench_function("student_t_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_lognormal(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = lognormal(0.0, 1.0);

    c.bench_function("lognormal_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_laplace(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = laplace(0.0, 1.0);

    c.bench_function("laplace_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_cauchy(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = cauchy(0.0, 1.0);

    c.bench_function("cauchy_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_logistic(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = logistic(0.0, 1.0);

    c.bench_function("logistic_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_weibull(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = weibull(2.0, 1.0);

    c.bench_function("weibull_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_f_distribution(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = f_distribution(5.0, 10.0);

    c.bench_function("f_distribution_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_binomial(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = binomial(10, 0.5);

    c.bench_function("binomial_sample_small_n", |b| {
        b.iter(|| black_box(dist.sample(&mut rng)));
    });

    let dist_large = binomial(1000, 0.5);
    c.bench_function("binomial_sample_large_n", |b| {
        b.iter(|| black_box(dist_large.sample(&mut rng)));
    });
}

fn bench_geometric(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = geometric(0.3);

    c.bench_function("geometric_sample", |b| b.iter(|| black_box(dist.sample(&mut rng))));
}

fn bench_discrete_uniform(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = discrete_uniform(1, 6);

    c.bench_function("discrete_uniform_sample", |b| {
        b.iter(|| black_box(dist.sample(&mut rng)));
    });
}

fn bench_negative_binomial(c: &mut Criterion) {
    let mut rng = new_rng();
    let dist = negative_binomial(5.0, 0.3);

    c.bench_function("negative_binomial_sample", |b| {
        b.iter(|| black_box(dist.sample(&mut rng)));
    });
}

criterion_group!(
    benches,
    bench_chi_square,
    bench_student_t,
    bench_lognormal,
    bench_laplace,
    bench_cauchy,
    bench_logistic,
    bench_weibull,
    bench_f_distribution,
    bench_binomial,
    bench_geometric,
    bench_discrete_uniform,
    bench_negative_binomial
);
criterion_main!(benches);
