//! Benchmarks of the CPU backend.
//!
//! Run with `cargo bench -p obor-cpu`. Results are recorded in
//! `docs/benchmarks.md`.
#![allow(missing_docs, clippy::unwrap_used)]

use std::{hint::black_box, time::Duration};

use criterion::{Criterion, criterion_group, criterion_main};
use obor_core::{Layout, RawTensor, Rng, UnaryOp};
use obor_cpu::{Cpu, CpuDevice, reference};

type Raw = RawTensor<Cpu>;

fn random(shape: &[usize]) -> Raw {
    Raw::uniform(shape, 0.1, 1.0, &mut Rng::new(0), &CpuDevice).unwrap()
}

/// The well-tuned `matrixmultiply` crate, to see how far there is to go.
#[allow(unsafe_code)]
fn matrixmultiply(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    assert!(a.len() == n * n && b.len() == n * n);
    let mut out = vec![0.0; n * n];
    let row = n as isize;
    // SAFETY: all three buffers hold n * n elements, which is exactly what an
    // n by n matrix with row stride n and column stride 1 covers. `out` is not
    // shared with the inputs.
    unsafe {
        matrixmultiply::sgemm(
            n,
            n,
            n,
            1.0,
            a.as_ptr(),
            row,
            1,
            b.as_ptr(),
            row,
            1,
            0.0,
            out.as_mut_ptr(),
            row,
            1,
        );
    }
    out
}

fn matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul");
    for n in [4, 32, 64, 128, 256, 512] {
        let (a, b) = (random(&[n, n]), random(&[n, n]));
        group.bench_function(format!("obor/{n}"), |bench| {
            bench.iter(|| black_box(&a).matmul(black_box(&b)).unwrap());
        });
        let (a, b) = (a.to_vec().unwrap(), b.to_vec().unwrap());
        let layout = Layout::contiguous(&[n, n]).unwrap();
        group.bench_function(format!("reference/{n}"), |bench| {
            bench.iter(|| reference::matmul(black_box((&a, &layout)), black_box((&b, &layout))));
        });
        group.bench_function(format!("matrixmultiply/{n}"), |bench| {
            bench.iter(|| matrixmultiply(black_box(&a), black_box(&b), n));
        });
    }
    group.finish();
}

fn elementwise(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise");
    for (name, rows, cols) in [("16", 4, 4), ("8k", 64, 128), ("1M", 1000, 1000)] {
        let (x, y) = (random(&[rows, cols]), random(&[rows, cols]));
        let row = random(&[cols]);
        let transposed = random(&[cols, rows]).transpose(0, 1).unwrap();
        group.bench_function(format!("add/{name}"), |bench| {
            bench.iter(|| black_box(&x).add(black_box(&y)).unwrap());
        });
        group.bench_function(format!("add_row/{name}"), |bench| {
            bench.iter(|| black_box(&x).add(black_box(&row)).unwrap());
        });
        group.bench_function(format!("add_transposed/{name}"), |bench| {
            bench.iter(|| black_box(&x).add(black_box(&transposed)).unwrap());
        });
        group.bench_function(format!("mul_scalar/{name}"), |bench| {
            bench.iter(|| black_box(&x).mul_scalar(black_box(2.0)).unwrap());
        });
        group.bench_function(format!("exp/{name}"), |bench| {
            bench.iter(|| black_box(&x).unary(UnaryOp::Exp).unwrap());
        });
    }
    group.finish();
}

fn reduce(c: &mut Criterion) {
    let mut group = c.benchmark_group("reduce");
    for (name, rows, cols) in [("16", 4, 4), ("8k", 64, 128), ("1M", 1000, 1000)] {
        let x = random(&[rows, cols]);
        for (label, dims) in [("rows", &[0][..]), ("cols", &[1]), ("all", &[0, 1])] {
            group.bench_function(format!("sum_{label}/{name}"), |bench| {
                bench.iter(|| black_box(&x).sum(black_box(dims), false).unwrap());
            });
        }
        group.bench_function(format!("max_cols/{name}"), |bench| {
            bench.iter(|| black_box(&x).max(black_box(&[1]), false).unwrap());
        });
    }
    group.finish();
}

fn config() -> Criterion {
    // Short but stable enough to see changes of a few percent.
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_millis(800))
}

criterion_group! {
    name = benches;
    config = config();
    targets = matmul, elementwise, reduce
}
criterion_main!(benches);
