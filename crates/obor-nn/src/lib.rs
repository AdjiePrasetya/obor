//! Layers, losses, optimizers and data loading for Obor.
//!
//! ```
//! use obor_autograd::{Tape, Tensor};
//! use obor_core::Rng;
//! use obor_cpu::{Cpu, CpuDevice};
//! use obor_nn::{Activation, Adam, Linear, Module, Optimizer, Sequential, mse_loss};
//!
//! let mut rng = Rng::new(0);
//! let mut model = Sequential::<Cpu>::new()
//!     .push(Linear::new(2, 8, &mut rng, &CpuDevice)?)
//!     .push(Activation::Tanh)
//!     .push(Linear::new(8, 1, &mut rng, &CpuDevice)?);
//! let mut optimizer = Adam::new(0.05);
//!
//! let x = Tensor::from_slice(&[0.0, 1.0, 1.0, 1.0], &[2, 2], &CpuDevice)?;
//! let y = Tensor::from_slice(&[1.0, 0.0], &[2, 1], &CpuDevice)?;
//!
//! let tape = Tape::new();
//! let loss = mse_loss(&model.forward(&tape, &x)?, &y)?;
//! let grads = loss.backward()?;
//! optimizer.step(model.params_mut(), &grads)?;
//! # Ok::<(), obor_core::Error>(())
//! ```

mod checkpoint;
pub mod data;
mod layers;
mod loss;
mod module;
mod optim;

pub use checkpoint::{load_params, save_params};
pub use layers::{Activation, Linear};
pub use loss::{cross_entropy, log_softmax, mse_loss};
pub use module::{Module, Sequential, prefixed};
pub use optim::{Adam, Optimizer, Sgd};
