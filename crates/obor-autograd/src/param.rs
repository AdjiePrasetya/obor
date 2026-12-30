use std::sync::atomic::{AtomicU64, Ordering};

use obor_core::{Backend, Error, RawTensor, Result};

use crate::{Tape, Tensor};

/// Identifies a [`Param`]. Unique within the running program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParamId(u64);

/// A value that is adjusted by training.
///
/// ```
/// use obor_autograd::{Param, Tape};
/// use obor_core::RawTensor;
/// use obor_cpu::{Cpu, CpuDevice};
///
/// let weight = Param::<Cpu>::new(RawTensor::scalar(3.0, &CpuDevice)?);
/// let tape = Tape::new();
/// // Both uses refer to the same node, so their gradients are added up.
/// let y = weight.bind(&tape).mul(&weight.bind(&tape))?;
/// let grads = y.backward()?;
/// assert_eq!(grads.get(&weight).unwrap().item()?, 6.0);
/// # Ok::<(), obor_core::Error>(())
/// ```
#[derive(Debug)]
pub struct Param<B: Backend> {
    id: ParamId,
    value: RawTensor<B>,
}

impl<B: Backend> Param<B> {
    /// Creates a parameter with an initial value.
    pub fn new(value: RawTensor<B>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            id: ParamId(NEXT.fetch_add(1, Ordering::Relaxed)),
            value,
        }
    }

    /// Identity of the parameter. It stays the same when the value changes.
    pub fn id(&self) -> ParamId {
        self.id
    }

    /// Current value.
    pub fn value(&self) -> &RawTensor<B> {
        &self.value
    }

    /// Replaces the value. The shape must stay the same.
    pub fn set_value(&mut self, value: RawTensor<B>) -> Result<()> {
        if value.shape() != self.value.shape() {
            return Err(Error::ShapeMismatch {
                op: "set_value",
                lhs: self.value.shape().to_vec(),
                rhs: value.shape().to_vec(),
            });
        }
        self.value = value;
        Ok(())
    }

    /// Makes the parameter usable in a computation.
    ///
    /// Binding again on the same tape gives the same node with the value of
    /// the first time, even if the parameter was changed in between.
    pub fn bind(&self, tape: &Tape<B>) -> Tensor<B> {
        tape.bind(self)
    }
}
