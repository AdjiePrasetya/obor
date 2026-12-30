//! GPU backend for Obor, written with CubeCL.
//!
//! The crate always compiles, but it can only reach a GPU if a runtime is
//! enabled with a feature:
//!
//! - `wgpu` works on most GPUs, through Vulkan, DirectX 12 or Metal.
//! - `cuda` works on NVIDIA GPUs with the CUDA toolkit installed.
//!
//! There is no silent fallback to the CPU. Without a usable GPU, creating a
//! tensor returns [`Error::Backend`].
//!
//! ```no_run
//! use obor_core::RawTensor;
//! use obor_gpu::{Gpu, GpuDevice};
//!
//! let device = GpuDevice::default();
//! let a = RawTensor::<Gpu>::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &device)?;
//! assert_eq!(a.matmul(&a)?.to_vec()?, [7.0, 10.0, 15.0, 22.0]);
//! # Ok::<(), obor_core::Error>(())
//! ```
//!
//! # Differences from the CPU
//!
//! Work is queued and runs in the background. [`Backend::sync`] and reading
//! values back wait for it, and errors on the device are reported when values
//! are read. GPUs also round slightly differently, and `wgpu` gives no guarantees
//! about `NaN` and infinity.

use cubecl::{future::block_on, prelude::*, server::Handle};
use obor_core::{Backend, BinaryOp, Error, Layout, ReduceOp, Result, ScalarOp, UnaryOp, View};

mod device;
mod kernels;
mod launch;

pub use device::GpuDevice;
use kernels::{MapOp, ZipOp};

/// Runs tensor operations on a GPU.
#[derive(Clone, Copy, Debug)]
pub struct Gpu;

/// A buffer in GPU memory. Clones refer to the same buffer, which CubeCL
/// reuses for new tensors once the last one is dropped.
#[derive(Clone)]
pub struct GpuStorage {
    handle: Handle,
    /// Number of elements.
    len: usize,
    device: GpuDevice,
    client: Client,
}

impl std::fmt::Debug for GpuStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuStorage")
            .field("len", &self.len)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl GpuStorage {
    /// Reserves memory for the result of an operation on `self`.
    fn output(&self, len: usize) -> Result<Self> {
        check_size(&self.client, len)?;
        Ok(Self {
            handle: self.client.empty(len * size_of::<f32>()),
            len,
            device: self.device,
            client: self.client.clone(),
        })
    }
}

pub(crate) fn error(message: impl Into<String>) -> Error {
    Error::Backend {
        backend: Gpu::NAME,
        message: message.into(),
    }
}

/// Reports buffers that the device cannot hold before CubeCL tries to create
/// them.
fn check_size(client: &Client, len: usize) -> Result<()> {
    let limit = client.properties().memory.max_page_size;
    let bytes = len as u64 * size_of::<f32>() as u64;
    if bytes > limit {
        return Err(error(format!(
            "a tensor with {len} elements needs {bytes} bytes, but this device allows at most \
             {limit} bytes per buffer"
        )));
    }
    Ok(())
}

impl Backend for Gpu {
    type Device = GpuDevice;
    type Storage = GpuStorage;

    const NAME: &'static str = "gpu";

    fn from_slice(data: &[f32], device: &GpuDevice) -> Result<GpuStorage> {
        let client = device.client()?;
        check_size(&client, data.len())?;
        Ok(GpuStorage {
            handle: client.create_from_slice(f32::as_bytes(data)),
            len: data.len(),
            device: *device,
            client,
        })
    }

    fn full(len: usize, value: f32, device: &GpuDevice) -> Result<GpuStorage> {
        // Reject sizes that are too large before allocating them on the host.
        check_size(&device.client()?, len)?;
        Self::from_slice(&vec![value; len], device)
    }

    fn to_vec(storage: &GpuStorage) -> Result<Vec<f32>> {
        let bytes = storage.client.read_one(storage.handle.clone());
        let bytes = bytes.map_err(|e| error(e.to_string()))?;
        Ok(f32::from_bytes(&bytes).to_vec())
    }

    fn device(storage: &GpuStorage) -> GpuDevice {
        storage.device
    }

    fn sync(device: &GpuDevice) -> Result<()> {
        block_on(device.client()?.sync()).map_err(|e| error(e.to_string()))
    }

    fn contiguous(x: View<'_, Self>) -> Result<GpuStorage> {
        launch::map(MapOp::Copy, x, 0.0)
    }

    fn unary(op: UnaryOp, x: View<'_, Self>) -> Result<GpuStorage> {
        let op = match op {
            UnaryOp::Neg => MapOp::Neg,
            UnaryOp::Exp => MapOp::Exp,
            UnaryOp::Log => MapOp::Log,
            UnaryOp::Sqrt => MapOp::Sqrt,
            UnaryOp::Abs => MapOp::Abs,
            UnaryOp::Tanh => MapOp::Tanh,
            UnaryOp::Sigmoid => MapOp::Sigmoid,
            UnaryOp::Relu => MapOp::Relu,
        };
        launch::map(op, x, 0.0)
    }

    fn scalar(op: ScalarOp, x: View<'_, Self>, rhs: f32) -> Result<GpuStorage> {
        let op = match op {
            ScalarOp::Add => MapOp::Add,
            ScalarOp::Mul => MapOp::Mul,
            // GPUs compute powers as exp2(rhs * log2(x)), which fails for
            // 0^0. The common exponents have exact answers anyway.
            ScalarOp::Pow if rhs == 0.0 => {
                return Self::full(x.layout.len(), 1.0, &x.storage.device);
            }
            ScalarOp::Pow if rhs == 1.0 => MapOp::Copy,
            ScalarOp::Pow if rhs == 2.0 => MapOp::Square,
            ScalarOp::Pow => MapOp::Pow,
        };
        launch::map(op, x, rhs)
    }

    fn binary(op: BinaryOp, lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<GpuStorage> {
        let op = match op {
            BinaryOp::Add => ZipOp::Add,
            BinaryOp::Sub => ZipOp::Sub,
            BinaryOp::Mul => ZipOp::Mul,
            BinaryOp::Div => ZipOp::Div,
            BinaryOp::Max => ZipOp::Max,
            BinaryOp::Gt => ZipOp::Gt,
            BinaryOp::Eq => ZipOp::Eq,
        };
        launch::zip(op, lhs, rhs)
    }

    fn reduce(op: ReduceOp, x: View<'_, Self>, dims: &[usize]) -> Result<GpuStorage> {
        // Move the reduced dimensions to the end. All elements that belong
        // to one output element are then neighbours in row-major order.
        let (reduced, kept): (Vec<usize>, Vec<usize>) =
            (0..x.layout.rank()).partition(|dim| dims.contains(dim));
        let group: usize = reduced.iter().map(|&dim| x.layout.shape()[dim]).product();
        let groups = x.layout.len() / group;
        let layout = x.layout.permute(&[kept, reduced].concat())?;

        // Each pass replaces up to `REDUCE_STEP` neighbours by one number until
        // one is left per group. This keeps every GPU thread short, and the
        // rounding error of a long sum small.
        let first = View {
            storage: x.storage,
            layout: &layout,
        };
        let mut out = launch::reduce(op, first, groups, group)?;
        while out.len > groups {
            let group = out.len / groups;
            let layout = Layout::contiguous(&[groups, group])?;
            let next = View {
                storage: &out,
                layout: &layout,
            };
            out = launch::reduce(op, next, groups, group)?;
        }
        Ok(out)
    }

    fn matmul(lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<GpuStorage> {
        launch::matmul(lhs, rhs)
    }
}
