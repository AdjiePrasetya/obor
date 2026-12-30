//! Starts kernels on the GPU.
//!
//! This is the only module with `unsafe` code. CubeCL needs it because it
//! cannot check that a buffer really has the claimed size.
#![allow(unsafe_code)]

use cubecl::{calculate_cube_count_elemwise, prelude::*};
use obor_core::{Layout, ReduceOp, Result, View};

use crate::{
    Gpu, GpuStorage,
    kernels::{self, MapOp, MatrixLaunch, ZipOp},
};

/// Most elements that one thread reduces in a pass.
const REDUCE_STEP: usize = 256;
/// Side of the output tiles of a matrix product. WebGPU promises groups of at
/// least 256 threads, which is 16 * 16.
const TILE: usize = 16;

type Gpus<'a> = View<'a, Gpu>;

/// Group size for kernels in which threads do not work together.
fn group(client: &Client) -> CubeDim {
    CubeDim::new_1d(client.properties().hardware.max_units_per_cube.min(64))
}

fn buffer(storage: &GpuStorage) -> BufferArg {
    // SAFETY: `len` is the number of elements the buffer was created with.
    unsafe { BufferArg::from_raw_parts(storage.handle.clone(), storage.len) }
}

fn tensor(view: Gpus<'_>) -> TensorArg {
    let layout = view.layout;
    // CubeCL 0.11 fails to launch a kernel if no tensor has any dimension, so
    // scalars are passed with shape [1].
    let (shape, strides) = if layout.rank() == 0 {
        (vec![1], vec![1])
    } else {
        (layout.shape().to_vec(), layout.strides().to_vec())
    };
    // SAFETY: `RawTensor` only creates layouts by taking views of a layout that
    // covers the buffer exactly. Every position the kernels compute from the
    // shape, strides and offset is therefore inside the buffer.
    unsafe { TensorArg::from_raw_parts(view.storage.handle.clone(), strides.into(), shape.into()) }
}

pub(crate) fn map(op: MapOp, x: Gpus<'_>, rhs: f32) -> Result<GpuStorage> {
    let client = &x.storage.client;
    let out = x.storage.output(x.layout.len())?;
    let group = group(client);
    kernels::map::launch(
        client,
        calculate_cube_count_elemwise(client, out.len, group),
        group,
        tensor(x),
        buffer(&out),
        x.layout.offset(),
        rhs,
        op,
        x.layout.rank(),
        x.layout.is_contiguous(),
    );
    Ok(out)
}

pub(crate) fn zip(op: ZipOp, lhs: Gpus<'_>, rhs: Gpus<'_>) -> Result<GpuStorage> {
    let client = &lhs.storage.client;
    let out = lhs.storage.output(lhs.layout.len())?;
    let group = group(client);
    kernels::zip::launch(
        client,
        calculate_cube_count_elemwise(client, out.len, group),
        group,
        tensor(lhs),
        tensor(rhs),
        buffer(&out),
        lhs.layout.offset(),
        rhs.layout.offset(),
        op,
        lhs.layout.rank(),
        lhs.layout.is_contiguous(),
        rhs.layout.is_contiguous(),
    );
    Ok(out)
}

/// One pass over `groups` groups of `group` neighbouring elements each. The
/// result has `group / REDUCE_STEP` elements per group, rounded up.
pub(crate) fn reduce(op: ReduceOp, x: Gpus<'_>, groups: usize, group: usize) -> Result<GpuStorage> {
    let client = &x.storage.client;
    let out = x.storage.output(groups * group.div_ceil(REDUCE_STEP))?;
    let cube = self::group(client);
    kernels::reduce::launch(
        client,
        calculate_cube_count_elemwise(client, out.len, cube),
        cube,
        tensor(x),
        buffer(&out),
        x.layout.offset(),
        group,
        op == ReduceOp::Max,
        REDUCE_STEP,
        x.layout.rank(),
        x.layout.is_contiguous(),
    );
    Ok(out)
}

pub(crate) fn matmul(lhs: Gpus<'_>, rhs: Gpus<'_>) -> Result<GpuStorage> {
    let hardware = &lhs.storage.client.properties().hardware;
    let (max_x, max_y, _) = hardware.max_cube_count;
    let fits = hardware.max_units_per_cube as usize >= TILE * TILE
        && rhs.layout.shape()[1].div_ceil(TILE) <= max_x as usize
        && lhs.layout.shape()[0].div_ceil(TILE) <= max_y as usize;
    if fits {
        matmul_tiled(lhs, rhs)
    } else {
        matmul_simple(lhs, rhs)
    }
}

fn matmul_tiled(lhs: Gpus<'_>, rhs: Gpus<'_>) -> Result<GpuStorage> {
    let client = &lhs.storage.client;
    let (n, k) = (lhs.layout.shape()[0], lhs.layout.shape()[1]);
    let m = rhs.layout.shape()[1];
    let out = lhs.storage.output(n * m)?;
    kernels::matmul_tiled::launch(
        client,
        CubeCount::Static(m.div_ceil(TILE) as u32, n.div_ceil(TILE) as u32, 1),
        CubeDim::new_2d(TILE as u32, TILE as u32),
        buffer(lhs.storage),
        buffer(rhs.storage),
        buffer(&out),
        matrix(lhs.layout),
        matrix(rhs.layout),
        n,
        k,
        m,
        TILE,
    );
    Ok(out)
}

/// For matrices or devices that [`matmul_tiled`] cannot handle.
fn matmul_simple(lhs: Gpus<'_>, rhs: Gpus<'_>) -> Result<GpuStorage> {
    let client = &lhs.storage.client;
    let (n, k) = (lhs.layout.shape()[0], lhs.layout.shape()[1]);
    let m = rhs.layout.shape()[1];
    let out = lhs.storage.output(n * m)?;
    let group = group(client);
    kernels::matmul_simple::launch(
        client,
        calculate_cube_count_elemwise(client, out.len, group),
        group,
        buffer(lhs.storage),
        buffer(rhs.storage),
        buffer(&out),
        matrix(lhs.layout),
        matrix(rhs.layout),
        k,
        m,
    );
    Ok(out)
}

fn matrix(layout: &Layout) -> MatrixLaunch {
    MatrixLaunch::new(layout.offset(), layout.strides()[0], layout.strides()[1])
}

#[cfg(test)]
#[cfg(any(feature = "wgpu", feature = "cuda"))]
mod tests {
    use std::time::Instant;

    use obor_core::Backend;

    use super::*;
    use crate::GpuDevice;

    /// Small whole numbers, which are multiplied and added without rounding.
    fn matrix_of(rows: usize, cols: usize, factor: usize) -> (GpuStorage, Layout) {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (i * factor % 17) as f32 - 8.0)
            .collect();
        let storage = Gpu::from_slice(&data, &GpuDevice::default()).unwrap();
        (storage, Layout::contiguous(&[rows, cols]).unwrap())
    }

    /// The simple version only runs on unusual devices, so test it directly.
    #[test]
    fn simple_and_tiled_matmul_are_identical() {
        for (n, k, m) in [(1, 1, 1), (16, 16, 16), (17, 33, 15), (70, 5, 129)] {
            let (a, b) = (matrix_of(n, k, 7), matrix_of(k, m, 5));
            let view = |(storage, layout)| View { storage, layout };
            let (a, b) = (view((&a.0, &a.1)), view((&b.0, &b.1)));
            let simple = Gpu::to_vec(&matmul_simple(a, b).unwrap()).unwrap();
            let tiled = Gpu::to_vec(&matmul_tiled(a, b).unwrap()).unwrap();
            assert_eq!(simple, tiled, "[{n}, {k}] @ [{k}, {m}]");
        }
    }

    /// Shows whether the tiled version is worth its complexity. Run with
    /// `cargo test --release -p obor-gpu --features wgpu -- --ignored --nocapture`.
    #[test]
    #[ignore = "measures time instead of checking results"]
    fn time_simple_and_tiled_matmul() {
        type Matmul = fn(Gpus<'_>, Gpus<'_>) -> Result<GpuStorage>;
        for n in [128, 512, 1024, 2048] {
            let (a, layout) = matrix_of(n, n, 7);
            let x = View {
                storage: &a,
                layout: &layout,
            };
            for (name, matmul) in [
                ("simple", matmul_simple as Matmul),
                ("tiled", matmul_tiled as Matmul),
            ] {
                let run = |times: u32| {
                    let start = Instant::now();
                    for _ in 0..times {
                        matmul(x, x).unwrap();
                    }
                    Gpu::sync(&GpuDevice::default()).unwrap();
                    start.elapsed() / times
                };
                run(5); // compiles the kernel
                println!("{n} {name}: {:?}", run(50));
            }
        }
    }
}
