//! CPU backend for Obor.
//!
//! ```
//! use obor_core::RawTensor;
//! use obor_cpu::{Cpu, CpuDevice};
//!
//! let a = RawTensor::<Cpu>::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &CpuDevice)?;
//! assert_eq!(a.matmul(&a)?.to_vec()?, [7.0, 10.0, 15.0, 22.0]);
//! # Ok::<(), obor_core::Error>(())
//! ```

use std::sync::Arc;

use obor_core::{Backend, BinaryOp, ReduceOp, Result, ScalarOp, UnaryOp, View};

mod elementwise;
mod matmul;
mod reduce;
pub mod reference;
mod walk;

/// Runs tensor operations on the CPU.
#[derive(Clone, Copy, Debug)]
pub struct Cpu;

/// The CPU. There is only one, so this type carries no data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuDevice;

/// Shared, read-only buffer of numbers.
#[derive(Clone, Debug)]
pub struct CpuStorage(Arc<Vec<f32>>);

impl CpuStorage {
    fn new(data: Vec<f32>) -> Self {
        Self(Arc::new(data))
    }
}

impl Backend for Cpu {
    type Device = CpuDevice;
    type Storage = CpuStorage;

    const NAME: &'static str = "cpu";

    fn from_slice(data: &[f32], _: &CpuDevice) -> Result<CpuStorage> {
        Ok(CpuStorage::new(data.to_vec()))
    }

    fn full(len: usize, value: f32, _: &CpuDevice) -> Result<CpuStorage> {
        Ok(CpuStorage::new(vec![value; len]))
    }

    fn to_vec(storage: &CpuStorage) -> Result<Vec<f32>> {
        Ok(storage.0.to_vec())
    }

    fn device(_: &CpuStorage) -> CpuDevice {
        CpuDevice
    }

    fn sync(_: &CpuDevice) -> Result<()> {
        Ok(()) // Every operation finishes before it returns.
    }

    fn contiguous(x: View<'_, Self>) -> Result<CpuStorage> {
        Ok(CpuStorage::new(elementwise::contiguous(
            &x.storage.0,
            x.layout,
        )))
    }

    fn unary(op: UnaryOp, x: View<'_, Self>) -> Result<CpuStorage> {
        Ok(CpuStorage::new(elementwise::unary(
            op,
            &x.storage.0,
            x.layout,
        )))
    }

    fn scalar(op: ScalarOp, x: View<'_, Self>, rhs: f32) -> Result<CpuStorage> {
        Ok(CpuStorage::new(elementwise::scalar(
            op,
            &x.storage.0,
            x.layout,
            rhs,
        )))
    }

    fn binary(op: BinaryOp, lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<CpuStorage> {
        Ok(CpuStorage::new(elementwise::binary(
            op,
            (&lhs.storage.0, lhs.layout),
            (&rhs.storage.0, rhs.layout),
        )))
    }

    fn reduce(op: ReduceOp, x: View<'_, Self>, dims: &[usize]) -> Result<CpuStorage> {
        Ok(CpuStorage::new(reduce::reduce(
            op,
            &x.storage.0,
            x.layout,
            dims,
        )?))
    }

    fn matmul(lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<CpuStorage> {
        Ok(CpuStorage::new(matmul::matmul(
            (&lhs.storage.0, lhs.layout),
            (&rhs.storage.0, rhs.layout),
        )))
    }
}
