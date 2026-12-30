use std::{fmt, rc::Rc};

use obor_core::{Backend, Error, RawTensor, Result};

use crate::{
    Gradients,
    tape::{BackwardFn, NodeId, TapeRef},
};

/// An array that remembers how it was computed.
///
/// A tensor is either recorded on a [`Tape`](crate::Tape) or a constant. The
/// result of an operation is recorded if any of its inputs is.
#[derive(Clone)]
pub struct Tensor<B: Backend> {
    raw: RawTensor<B>,
    node: Option<(TapeRef<B>, NodeId)>,
}

impl<B: Backend> fmt::Debug for Tensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape())
            .field("recorded", &self.is_recorded())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Tensor<B> {
    /// Creates a tensor that needs no gradient, such as input data.
    pub fn constant(raw: RawTensor<B>) -> Self {
        Self { raw, node: None }
    }

    /// Shorthand for a constant made from row-major `data`.
    pub fn from_slice(data: &[f32], shape: &[usize], device: &B::Device) -> Result<Self> {
        Ok(Self::constant(RawTensor::from_slice(data, shape, device)?))
    }

    pub(crate) fn recorded(raw: RawTensor<B>, tape: TapeRef<B>, node: NodeId) -> Self {
        Self {
            raw,
            node: Some((tape, node)),
        }
    }

    pub(crate) fn node(&self) -> Option<&(TapeRef<B>, NodeId)> {
        self.node.as_ref()
    }

    /// The value without gradient information.
    pub fn raw(&self) -> &RawTensor<B> {
        &self.raw
    }

    /// Size of each dimension.
    pub fn shape(&self) -> &[usize] {
        self.raw.shape()
    }

    /// Whether gradients flow through this tensor.
    pub fn is_recorded(&self) -> bool {
        self.node.is_some()
    }

    /// Copies the elements to the host in row-major order.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.raw.to_vec()
    }

    /// The value of a tensor with exactly one element.
    pub fn item(&self) -> Result<f32> {
        self.raw.item()
    }

    /// The same value as a constant. Gradients stop here.
    pub fn detach(&self) -> Self {
        Self::constant(self.raw.clone())
    }

    /// Computes the gradient of this scalar with respect to every variable
    /// and parameter that it depends on.
    ///
    /// Fails if the shape is not `[]` or the tensor is a constant.
    pub fn backward(&self) -> Result<Gradients<B>> {
        if !self.shape().is_empty() {
            return Err(Error::InvalidShape {
                op: "backward",
                shape: self.shape().to_vec(),
                reason: "gradients start from a scalar, which has shape []".into(),
            });
        }
        let Some((tape, node)) = &self.node else {
            return Err(Error::NotRecorded { op: "backward" });
        };
        let seed = RawTensor::scalar(1.0, &self.raw.device())?;
        tape.borrow().backward(*node, seed)
    }

    /// Runs `forward` and records it with its gradient rule if needed.
    ///
    /// All parents must be on the same tape. This is checked before `forward`
    /// runs.
    pub(crate) fn operation(
        op: &'static str,
        parents: &[&Self],
        forward: impl FnOnce() -> Result<RawTensor<B>>,
        backward: impl FnOnce(&RawTensor<B>) -> BackwardFn<B>,
    ) -> Result<Self> {
        let mut tapes = parents.iter().filter_map(|p| p.node.as_ref());
        let tape = tapes.next().map(|(tape, _)| tape);
        if tapes.any(|(other, _)| tape.is_some_and(|tape| !Rc::ptr_eq(tape, other))) {
            return Err(Error::TapeMismatch { op });
        }

        let raw = forward()?;
        let Some(tape) = tape else {
            return Ok(Self::constant(raw));
        };
        let backward = backward(&raw);
        let parents = parents
            .iter()
            .map(|p| p.node.as_ref().map(|(_, id)| *id))
            .collect();
        let node = tape.borrow_mut().push_operation(parents, backward);
        Ok(Self::recorded(raw, Rc::clone(tape), node))
    }
}
