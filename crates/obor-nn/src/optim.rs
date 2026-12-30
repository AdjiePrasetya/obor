use std::collections::HashMap;

use obor_autograd::{Gradients, Param, ParamId};
use obor_core::{Backend, RawTensor, Result};

/// Changes parameters to make the loss smaller.
pub trait Optimizer<B: Backend> {
    /// Updates every parameter that has a gradient.
    fn step(&mut self, params: Vec<&mut Param<B>>, grads: &Gradients<B>) -> Result<()>;
}

/// Stochastic gradient descent, optionally with momentum.
///
/// `v = momentum * v + g`, then `p = p - lr * v`.
#[derive(Debug)]
pub struct Sgd<B: Backend> {
    lr: f64,
    momentum: f64,
    velocity: HashMap<ParamId, RawTensor<B>>,
}

impl<B: Backend> Sgd<B> {
    /// Creates an optimizer without momentum.
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            momentum: 0.0,
            velocity: HashMap::new(),
        }
    }

    /// Sets the momentum. Common values are around 0.9.
    #[must_use]
    pub fn with_momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }
}

impl<B: Backend> Optimizer<B> for Sgd<B> {
    fn step(&mut self, params: Vec<&mut Param<B>>, grads: &Gradients<B>) -> Result<()> {
        for param in params {
            let Some(grad) = grads.get(param) else {
                continue;
            };
            let mut step = grad.clone();
            if self.momentum != 0.0 {
                if let Some(velocity) = self.velocity.get(&param.id()) {
                    step = velocity.mul_scalar(self.momentum as f32)?.add(&step)?;
                }
                self.velocity.insert(param.id(), step.clone());
            }
            param.set_value(param.value().sub(&step.mul_scalar(self.lr as f32)?)?)?;
        }
        Ok(())
    }
}

/// The Adam optimizer (Kingma and Ba, 2015).
///
/// `m` and `v` are running averages of the gradient and its square. They start
/// at zero, so both are divided by a correction that matters in early steps.
#[derive(Debug)]
pub struct Adam<B: Backend> {
    // Kept in f64: `1 - 0.999` computed in f32 is already wrong in the fifth
    // digit.
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    state: HashMap<ParamId, AdamState<B>>,
}

#[derive(Debug)]
struct AdamState<B: Backend> {
    steps: i32,
    m: RawTensor<B>,
    v: RawTensor<B>,
}

impl<B: Backend> Adam<B> {
    /// Creates an optimizer with `beta1 = 0.9`, `beta2 = 0.999` and
    /// `eps = 1e-8`.
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            state: HashMap::new(),
        }
    }

    /// Sets how slowly the running averages change.
    #[must_use]
    pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Sets the number that keeps the division away from 0.
    #[must_use]
    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
}

impl<B: Backend> Optimizer<B> for Adam<B> {
    fn step(&mut self, params: Vec<&mut Param<B>>, grads: &Gradients<B>) -> Result<()> {
        for param in params {
            let Some(g) = grads.get(param) else {
                continue;
            };
            // With m = v = 0 before the first step, only the new part remains.
            let mut m = g.mul_scalar((1.0 - self.beta1) as f32)?;
            let mut v = g.mul(g)?.mul_scalar((1.0 - self.beta2) as f32)?;
            let mut steps = 1;
            if let Some(old) = self.state.get(&param.id()) {
                m = old.m.mul_scalar(self.beta1 as f32)?.add(&m)?;
                v = old.v.mul_scalar(self.beta2 as f32)?.add(&v)?;
                steps = old.steps.saturating_add(1);
            }

            let correction1 = 1.0 - self.beta1.powi(steps);
            let correction2 = 1.0 - self.beta2.powi(steps);
            let denominator = v
                .mul_scalar((1.0 / correction2) as f32)?
                .unary(obor_core::UnaryOp::Sqrt)?
                .add_scalar(self.eps as f32)?;
            let step = m
                .mul_scalar((self.lr / correction1) as f32)?
                .div(&denominator)?;
            param.set_value(param.value().sub(&step)?)?;
            self.state.insert(param.id(), AdamState { steps, m, v });
        }
        Ok(())
    }
}
