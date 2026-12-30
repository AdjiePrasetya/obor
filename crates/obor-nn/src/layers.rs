use obor_autograd::{Param, Tape, Tensor};
use obor_core::{Backend, RawTensor, Result, Rng};

use crate::Module;

/// Computes `x @ weight + bias` for a batch `x` of shape `[batch, inputs]`.
///
/// The weight has shape `[inputs, outputs]`. PyTorch stores the transpose.
#[derive(Debug)]
pub struct Linear<B: Backend> {
    weight: Param<B>,
    bias: Param<B>,
}

impl<B: Backend> Linear<B> {
    /// Creates a layer whose weight and bias are drawn from `U(-r, r)` with
    /// `r = 1 / sqrt(inputs)`.
    pub fn new(inputs: usize, outputs: usize, rng: &mut Rng, device: &B::Device) -> Result<Self> {
        // `inputs == 0` gives an infinite range, but its shape is rejected
        // before any number is drawn.
        let range = 1.0 / (inputs as f32).sqrt();
        let mut init = |shape: &[usize]| RawTensor::uniform(shape, -range, range, rng, device);
        Ok(Self {
            weight: Param::new(init(&[inputs, outputs])?),
            bias: Param::new(init(&[outputs])?),
        })
    }
}

impl<B: Backend> Module<B> for Linear<B> {
    fn forward(&self, tape: &Tape<B>, x: &Tensor<B>) -> Result<Tensor<B>> {
        x.matmul(&self.weight.bind(tape))?
            .add(&self.bias.bind(tape))
    }

    fn named_params(&self) -> Vec<(String, &Param<B>)> {
        vec![("weight".into(), &self.weight), ("bias".into(), &self.bias)]
    }

    fn params_mut(&mut self) -> Vec<&mut Param<B>> {
        vec![&mut self.weight, &mut self.bias]
    }
}

/// Non-linear functions, for use inside a [`Sequential`](crate::Sequential).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// `max(x, 0)`
    Relu,
    /// Hyperbolic tangent.
    Tanh,
    /// `1 / (1 + e^-x)`
    Sigmoid,
}

impl<B: Backend> Module<B> for Activation {
    fn forward(&self, _: &Tape<B>, x: &Tensor<B>) -> Result<Tensor<B>> {
        match self {
            Self::Relu => x.relu(),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => x.sigmoid(),
        }
    }

    fn named_params(&self) -> Vec<(String, &Param<B>)> {
        Vec::new()
    }

    fn params_mut(&mut self) -> Vec<&mut Param<B>> {
        Vec::new()
    }
}
