//! Compares the GPU with the CPU.
//!
//! Run with `cargo bench -p obor-gpu --features wgpu`. Results are recorded in
//! `docs/benchmarks.md`.
#![allow(missing_docs, clippy::unwrap_used)]

use std::{hint::black_box, time::Duration, time::Instant};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use obor_core::{Backend, RawTensor, Rng, UnaryOp};
use obor_cpu::{Cpu, CpuDevice};
use obor_gpu::{Gpu, GpuDevice};

fn ops<B: Backend>(c: &mut Criterion, device: &B::Device) {
    let mut group = c.benchmark_group(B::NAME);
    let random = |shape: &[usize]| {
        RawTensor::<B>::uniform(shape, 0.1, 1.0, &mut Rng::new(0), device).unwrap()
    };
    let mut bench = |name: &str, n: usize, f: &dyn Fn(&RawTensor<B>) -> RawTensor<B>| {
        let x = random(&[n, n]);
        group.bench_function(BenchmarkId::new(name, n), |bench| {
            bench.iter_custom(|times| {
                let start = Instant::now();
                for _ in 0..times {
                    black_box(f(black_box(&x)));
                }
                // Without this, only the time to queue the work is measured.
                B::sync(device).unwrap();
                start.elapsed()
            });
        });
    };
    for n in [64, 512, 2048] {
        bench("matmul", n, &|x| x.matmul(x).unwrap());
        bench("add", n, &|x| x.add(x).unwrap());
        bench("exp", n, &|x| x.unary(UnaryOp::Exp).unwrap());
        bench("sum", n, &|x| x.sum(&[0, 1], false).unwrap());
    }
    group.finish();
}

fn cpu(c: &mut Criterion) {
    ops::<Cpu>(c, &CpuDevice);
}

fn gpu(c: &mut Criterion) {
    let device = GpuDevice::default();
    match Gpu::sync(&device) {
        Ok(()) => ops::<Gpu>(c, &device),
        Err(error) => println!("GPU not measured: {error}"),
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_millis(800));
    targets = cpu, gpu
}
criterion_main!(benches);
