//! Tape based reverse-mode automatic differentiation for Obor.
//!
//! Operations on [`Tensor`] run immediately and are also written to a
//! [`Tape`]. [`Tensor::backward`] reads the tape from the end to the start and
//! returns the [`Gradients`].
//!
//! ```
//! use obor_autograd::Tape;
//! use obor_core::RawTensor;
//! use obor_cpu::{Cpu, CpuDevice};
//!
//! let tape = Tape::<Cpu>::new();
//! let x = tape.var(RawTensor::from_slice(&[1.0, 2.0, 3.0], &[3], &CpuDevice)?);
//! let loss = x.powf(2.0)?.sum()?;
//! let grads = loss.backward()?;
//! assert_eq!(grads.wrt(&x).unwrap().to_vec()?, [2.0, 4.0, 6.0]);
//! # Ok::<(), obor_core::Error>(())
//! ```

mod ops;
mod param;
mod tape;
mod tensor;

pub use param::{Param, ParamId};
pub use tape::{Gradients, Tape};
pub use tensor::Tensor;
