//! Compares the GPU with the CPU on sizes that need several passes, tiles or
//! dimensions of thread groups.
#![cfg(any(feature = "wgpu", feature = "cuda"))]
#![allow(clippy::unwrap_used)]

use obor_core::{Backend, Error, RawTensor, ReduceOp, Rng, UnaryOp};
use obor_cpu::{Cpu, CpuDevice};
use obor_gpu::{Gpu, GpuDevice};
use obor_testkit::{Tolerance, assert_tensor};

/// The same random tensor on both devices.
fn random(shape: &[usize], seed: u64) -> (RawTensor<Gpu>, RawTensor<Cpu>) {
    let mut rng = Rng::new(seed);
    let cpu = RawTensor::uniform(shape, 0.1, 1.0, &mut rng, &CpuDevice).unwrap();
    let data = cpu.to_vec().unwrap();
    let gpu = RawTensor::from_slice(&data, shape, &GpuDevice::default()).unwrap();
    (gpu, cpu)
}

#[track_caller]
fn check(what: &str, gpu: &RawTensor<Gpu>, cpu: &RawTensor<Cpu>) {
    let expected = cpu.to_vec().unwrap();
    assert_tensor(what, gpu, cpu.shape(), &expected, Tolerance::GPU);
}

#[test]
fn matmul() {
    for (n, k, m) in [(1, 700, 1), (16, 32, 48), (65, 131, 33), (300, 257, 129)] {
        let ((a, a_cpu), (b, b_cpu)) = (random(&[n, k], 0), random(&[k, m], 1));
        let what = format!("[{n}, {k}] @ [{k}, {m}]");
        check(
            &what,
            &a.matmul(&b).unwrap(),
            &a_cpu.matmul(&b_cpu).unwrap(),
        );

        // The product of the transposes, in the opposite order.
        let gpu = b
            .transpose(0, 1)
            .unwrap()
            .matmul(&a.transpose(0, 1).unwrap());
        let cpu = b_cpu.transpose(0, 1).unwrap();
        let cpu = cpu.matmul(&a_cpu.transpose(0, 1).unwrap());
        check(&format!("transposed {what}"), &gpu.unwrap(), &cpu.unwrap());
    }
}

/// Reductions run in passes of 256 elements, so cover 1, 2 and 3 passes and
/// the sizes around the limits.
#[test]
fn reduce() {
    for shape in [[3, 255], [3, 256], [3, 257], [2, 65_536], [2, 70_001]] {
        let (x, x_cpu) = random(&shape, 2);
        for (view, x, x_cpu) in [
            ("plain", x.clone(), x_cpu.clone()),
            (
                "transposed",
                x.transpose(0, 1).unwrap(),
                x_cpu.transpose(0, 1).unwrap(),
            ),
        ] {
            for dims in [&[0][..], &[1], &[0, 1]] {
                for op in [ReduceOp::Sum, ReduceOp::Max] {
                    let what = format!("{op:?} {dims:?} of {view} {shape:?}");
                    let gpu = x.reduce(op, dims, false).unwrap();
                    check(&what, &gpu, &x_cpu.reduce(op, dims, false).unwrap());
                }
            }
        }
    }
}

/// With 64 threads per group, this needs more groups than fit in one
/// dimension of a WebGPU launch, which is 65 535.
#[test]
fn many_thread_groups() {
    let (x, x_cpu) = random(&[2100, 2100], 3);
    let gpu = x.transpose(0, 1).unwrap().unary(UnaryOp::Sqrt).unwrap();
    let cpu = x_cpu.transpose(0, 1).unwrap().unary(UnaryOp::Sqrt).unwrap();
    check("sqrt", &gpu, &cpu);
}

#[test]
fn too_large_tensors_are_errors() {
    let device = GpuDevice::default();
    // 4 TiB, more than any device allows in one buffer.
    let error = RawTensor::<Gpu>::full(&[1 << 20, 1 << 20], 0.0, &device).unwrap_err();
    assert!(error.to_string().contains("bytes per buffer"), "{error}");
    // The result of an operation can also be too large.
    let column = RawTensor::<Gpu>::full(&[1 << 20, 1], 1.0, &device).unwrap();
    let row = column.transpose(0, 1).unwrap();
    assert!(matches!(column.matmul(&row), Err(Error::Backend { .. })));
    assert!(matches!(column.add(&row), Err(Error::Backend { .. })));
}

#[test]
fn missing_devices_are_errors() {
    let error = Gpu::from_slice(&[1.0], &GpuDevice::Cuda(99)).unwrap_err();
    assert!(
        error.to_string().contains("Cuda(99) is not available"),
        "{error}"
    );
}
