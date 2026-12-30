//! Core types for Obor: errors, layouts, the backend trait and raw tensors.
//!
//! This crate knows nothing about gradients. [`RawTensor`] validates shapes
//! and devices, then hands the numeric work to a [`Backend`].

mod backend;
mod error;
mod layout;
mod raw;
mod rng;

pub use backend::{Backend, BinaryOp, ReduceOp, ScalarOp, UnaryOp, View};
pub use error::{Error, Result};
pub use layout::{Layout, MAX_RANK, Offsets, broadcast_shape};
pub use raw::RawTensor;
pub use rng::Rng;
