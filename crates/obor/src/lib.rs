//! Obor: a small, readable deep learning framework.
//!
//! ```
//! use obor::prelude::*;
//!
//! let tape = Tape::<Cpu>::new();
//! let w = tape.var(RawTensor::from_slice(&[1.0, 2.0], &[2, 1], &CpuDevice)?);
//! let x = Tensor::from_slice(&[3.0, 4.0], &[1, 2], &CpuDevice)?;
//!
//! let loss = x.matmul(&w)?.powf(2.0)?.mean()?;
//! let grads = loss.backward()?;
//! assert_eq!(loss.item()?, 121.0);
//! assert_eq!(grads.wrt(&w).unwrap().to_vec()?, [66.0, 88.0]);
//! # Ok::<(), Error>(())
//! ```
//!
//! The crates behind this facade can also be used on their own: [`core`] has
//! raw tensors and the backend trait, [`autograd`] has gradients, [`nn`] has
//! layers and optimizers, and [`cpu`] is the CPU backend.
//!
//! The features `wgpu` and `cuda` add the `gpu` module with a GPU backend.
//! Models written for any `B: Backend` run on it unchanged.

pub use obor_autograd as autograd;
pub use obor_core as core;
pub use obor_cpu as cpu;
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub use obor_gpu as gpu;
pub use obor_nn as nn;

/// Everything needed to define and train a model.
pub mod prelude {
    pub use obor_autograd::{Gradients, Param, Tape, Tensor};
    pub use obor_core::{Backend, Error, RawTensor, Result, Rng};
    pub use obor_cpu::{Cpu, CpuDevice};
    #[cfg(any(feature = "wgpu", feature = "cuda"))]
    pub use obor_gpu::{Gpu, GpuDevice};
    pub use obor_nn::{
        Activation, Adam, Linear, Module, Optimizer, Sequential, Sgd, cross_entropy,
        data::{DataLoader, Dataset},
        load_params, log_softmax, mse_loss, prefixed, save_params,
    };
}

/// Compiles and runs the example in the README as a test.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
pub struct Readme;
