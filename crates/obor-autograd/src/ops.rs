//! Differentiable operations.
//!
//! Every method runs the forward computation on the [`RawTensor`] and pairs it
//! with its gradient rule. In the rules, `g` is the gradient of the output,
//! `x`, `a` and `b` are inputs, and `y` is the output.

use obor_core::{Backend, BinaryOp, RawTensor, ReduceOp, Result, ScalarOp, UnaryOp};

use crate::Tensor;

/// Gradient rule for one input of a two-input operation, called with
/// `(g, a, b)`.
type PairGradient<B> = fn(&RawTensor<B>, &RawTensor<B>, &RawTensor<B>) -> Result<RawTensor<B>>;

impl<B: Backend> Tensor<B> {
    /// Records an operation with one input. `gradient` receives `(g, x, y)`.
    fn map(
        &self,
        op: &'static str,
        forward: impl FnOnce(&RawTensor<B>) -> Result<RawTensor<B>>,
        gradient: impl Fn(&RawTensor<B>, &RawTensor<B>, &RawTensor<B>) -> Result<RawTensor<B>> + 'static,
    ) -> Result<Self> {
        Self::operation(
            op,
            &[self],
            || forward(self.raw()),
            |y| {
                let (x, y) = (self.raw().clone(), y.clone());
                Box::new(move |g, _| Ok(vec![Some(gradient(g, &x, &y)?)]))
            },
        )
    }

    /// Records an element-wise operation with two inputs.
    ///
    /// The inputs may have been broadcast, so their gradients are always summed
    /// back to the original shapes here.
    fn zip(
        &self,
        op: BinaryOp,
        rhs: &Self,
        grad_lhs: PairGradient<B>,
        grad_rhs: PairGradient<B>,
    ) -> Result<Self> {
        Self::operation(
            op.name(),
            &[self, rhs],
            || self.raw().binary(op, rhs.raw()),
            |_| {
                let (a, b) = (self.raw().clone(), rhs.raw().clone());
                Box::new(move |g, needed| {
                    let lhs = needed[0].then(|| grad_lhs(g, &a, &b)?.sum_to(a.shape()));
                    let rhs = needed[1].then(|| grad_rhs(g, &a, &b)?.sum_to(b.shape()));
                    Ok(vec![lhs.transpose()?, rhs.transpose()?])
                })
            },
        )
    }
}

/// Operations on every element.
impl<B: Backend> Tensor<B> {
    /// `-self`
    pub fn neg(&self) -> Result<Self> {
        self.map("neg", |x| x.unary(UnaryOp::Neg), |g, _, _| g.neg())
    }

    /// `e^self`
    pub fn exp(&self) -> Result<Self> {
        self.map("exp", |x| x.unary(UnaryOp::Exp), |g, _, y| g.mul(y))
    }

    /// Natural logarithm.
    pub fn log(&self) -> Result<Self> {
        self.map("log", |x| x.unary(UnaryOp::Log), |g, x, _| g.div(x))
    }

    /// Square root.
    pub fn sqrt(&self) -> Result<Self> {
        self.map(
            "sqrt",
            |x| x.unary(UnaryOp::Sqrt),
            |g, _, y| g.div(&y.mul_scalar(2.0)?),
        )
    }

    /// Absolute value. The gradient at 0 is 0.
    pub fn abs(&self) -> Result<Self> {
        self.map(
            "abs",
            |x| x.unary(UnaryOp::Abs),
            |g, x, _| {
                let zero = RawTensor::scalar(0.0, &x.device())?;
                g.mul(&x.gt(&zero)?.sub(&zero.gt(x)?)?)
            },
        )
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> Result<Self> {
        self.map(
            "tanh",
            |x| x.unary(UnaryOp::Tanh),
            |g, _, y| g.mul(&y.mul(y)?.neg()?.add_scalar(1.0)?),
        )
    }

    /// `1 / (1 + e^-self)`
    pub fn sigmoid(&self) -> Result<Self> {
        self.map(
            "sigmoid",
            |x| x.unary(UnaryOp::Sigmoid),
            |g, _, y| g.mul(y)?.mul(&y.neg()?.add_scalar(1.0)?),
        )
    }

    /// `max(self, 0)`. The gradient at 0 is 0.
    pub fn relu(&self) -> Result<Self> {
        self.map(
            "relu",
            |x| x.unary(UnaryOp::Relu),
            |g, x, _| g.mul(&x.gt(&RawTensor::scalar(0.0, &x.device())?)?),
        )
    }

    /// `self + rhs`
    pub fn add_scalar(&self, rhs: f32) -> Result<Self> {
        self.map(
            "add_scalar",
            |x| x.scalar_op(ScalarOp::Add, rhs),
            |g, _, _| Ok(g.clone()),
        )
    }

    /// `self * rhs`
    pub fn mul_scalar(&self, rhs: f32) -> Result<Self> {
        self.map(
            "mul_scalar",
            |x| x.scalar_op(ScalarOp::Mul, rhs),
            move |g, _, _| g.mul_scalar(rhs),
        )
    }

    /// `self^exponent`
    pub fn powf(&self, exponent: f32) -> Result<Self> {
        self.map(
            "powf",
            |x| x.scalar_op(ScalarOp::Pow, exponent),
            move |g, x, _| {
                if exponent == 0.0 {
                    // The output is constant. The general rule would compute
                    // 0 * x^-1, which is NaN at 0.
                    return g.mul_scalar(0.0);
                }
                g.mul(&x.powf(exponent - 1.0)?.mul_scalar(exponent)?)
            },
        )
    }
}

/// Operations between two tensors. Shapes are broadcast like in NumPy.
///
/// ```
/// use obor_autograd::{Tape, Tensor};
/// use obor_core::RawTensor;
/// use obor_cpu::{Cpu, CpuDevice};
///
/// let tape = Tape::<Cpu>::new();
/// let bias = tape.var(RawTensor::from_slice(&[1.0, 2.0], &[2], &CpuDevice)?);
/// let batch = Tensor::from_slice(&[0.0; 6], &[3, 2], &CpuDevice)?;
/// let grads = batch.add(&bias)?.sum()?.backward()?;
/// // Each bias value was used for three rows.
/// assert_eq!(grads.wrt(&bias).unwrap().to_vec()?, [3.0, 3.0]);
/// # Ok::<(), obor_core::Error>(())
/// ```
impl<B: Backend> Tensor<B> {
    /// `self + rhs`
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.zip(
            BinaryOp::Add,
            rhs,
            |g, _, _| Ok(g.clone()),
            |g, _, _| Ok(g.clone()),
        )
    }

    /// `self - rhs`
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.zip(
            BinaryOp::Sub,
            rhs,
            |g, _, _| Ok(g.clone()),
            |g, _, _| g.neg(),
        )
    }

    /// Element-wise `self * rhs`. See [`Tensor::matmul`] for matrices.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.zip(BinaryOp::Mul, rhs, |g, _, b| g.mul(b), |g, a, _| g.mul(a))
    }

    /// `self / rhs`
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.zip(
            BinaryOp::Div,
            rhs,
            |g, _, b| g.div(b),
            |g, a, b| g.mul(a)?.div(&b.mul(b)?)?.neg(),
        )
    }

    /// The larger value of each pair. Equal values share the gradient.
    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        /// 1 where `a` wins, 0.5 where both are equal.
        fn share<B: Backend>(a: &RawTensor<B>, b: &RawTensor<B>) -> Result<RawTensor<B>> {
            a.gt(b)?.add(&a.eq(b)?.mul_scalar(0.5)?)
        }
        self.zip(
            BinaryOp::Max,
            rhs,
            |g, a, b| g.mul(&share(a, b)?),
            |g, a, b| g.mul(&share(b, a)?),
        )
    }

    /// `1.0` where `self > rhs`, otherwise `0.0`. The result is a constant.
    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::constant(self.raw().gt(rhs.raw())?))
    }

    /// `1.0` where `self == rhs`, otherwise `0.0`. The result is a constant.
    pub fn eq(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::constant(self.raw().eq(rhs.raw())?))
    }

    /// Matrix product of an `[n, k]` and a `[k, m]` tensor.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        Self::operation(
            "matmul",
            &[self, rhs],
            || self.raw().matmul(rhs.raw()),
            |_| {
                let (a, b) = (self.raw().clone(), rhs.raw().clone());
                Box::new(move |g, needed| {
                    let lhs = needed[0].then(|| g.matmul(&b.transpose(0, 1)?));
                    let rhs = needed[1].then(|| a.transpose(0, 1)?.matmul(g));
                    Ok(vec![lhs.transpose()?, rhs.transpose()?])
                })
            },
        )
    }
}

/// Reductions.
impl<B: Backend> Tensor<B> {
    /// Sum of all elements, as a scalar.
    pub fn sum(&self) -> Result<Self> {
        self.sum_dims(&self.all_dims(), false)
    }

    /// Average of all elements, as a scalar.
    pub fn mean(&self) -> Result<Self> {
        self.sum()?
            .mul_scalar(1.0 / self.raw().layout().len() as f32)
    }

    /// Sums over `dims`, which stay as size 1 if `keepdim` is set.
    pub fn sum_dims(&self, dims: &[usize], keepdim: bool) -> Result<Self> {
        let kept = self.kept_shape(dims);
        self.map(
            "sum",
            |x| x.reduce(ReduceOp::Sum, dims, keepdim),
            move |g, x, _| g.reshape(&kept)?.broadcast_to(x.shape()),
        )
    }

    /// Largest value over `dims`, which stay as size 1 if `keepdim` is set.
    /// Equal largest values share the gradient.
    pub fn max_dims(&self, dims: &[usize], keepdim: bool) -> Result<Self> {
        let kept = self.kept_shape(dims);
        let owned_dims = dims.to_vec();
        self.map(
            "max",
            |x| x.reduce(ReduceOp::Max, dims, keepdim),
            move |g, x, y| {
                let winners = x.eq(&y.reshape(&kept)?)?;
                let share = g.reshape(&kept)?.div(&winners.sum(&owned_dims, true)?)?;
                winners.mul(&share)
            },
        )
    }

    fn all_dims(&self) -> Vec<usize> {
        (0..self.shape().len()).collect()
    }

    /// Shape after reducing `dims` to size 1. Dimensions that do not exist are
    /// ignored because the reduction itself reports them.
    fn kept_shape(&self, dims: &[usize]) -> Vec<usize> {
        let size = |(dim, &size)| if dims.contains(&dim) { 1 } else { size };
        self.shape().iter().enumerate().map(size).collect()
    }
}

/// Changes of shape.
impl<B: Backend> Tensor<B> {
    /// Changes the shape while keeping the row-major order of the elements.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        self.map(
            "reshape",
            |x| x.reshape(shape),
            |g, x, _| g.reshape(x.shape()),
        )
    }

    /// Reorders dimensions: output dimension `i` is input dimension `dims[i]`.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let mut inverse = vec![0; dims.len()];
        for (i, &dim) in dims.iter().enumerate() {
            // Invalid dimensions are reported by the forward computation.
            if let Some(slot) = inverse.get_mut(dim) {
                *slot = i;
            }
        }
        self.map(
            "permute",
            |x| x.permute(dims),
            move |g, _, _| g.permute(&inverse),
        )
    }

    /// Swaps two dimensions.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        self.map(
            "transpose",
            |x| x.transpose(dim0, dim1),
            move |g, _, _| g.transpose(dim0, dim1),
        )
    }

    /// Repeats dimensions of size 1 to reach `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        self.map(
            "broadcast_to",
            |x| x.broadcast_to(shape),
            |g, x, _| g.sum_to(x.shape()),
        )
    }
}
