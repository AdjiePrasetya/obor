use std::fmt;

use crate::{
    Backend, BinaryOp, Error, Layout, ReduceOp, Result, Rng, ScalarOp, UnaryOp, View,
    broadcast_shape, layout::checked_len,
};

/// An n-dimensional array of `f32` without gradients.
///
/// A raw tensor is a backend storage plus a [`Layout`]. Cloning is cheap
/// because the storage is shared, and no operation modifies its inputs.
///
/// ```
/// use obor_core::RawTensor;
/// use obor_cpu::{Cpu, CpuDevice};
///
/// let x = RawTensor::<Cpu>::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &CpuDevice)?;
/// let row = RawTensor::from_slice(&[10.0, 20.0], &[2], &CpuDevice)?;
/// assert_eq!(x.add(&row)?.to_vec()?, [11.0, 22.0, 13.0, 24.0]);
/// assert_eq!(x.sum(&[0], false)?.to_vec()?, [4.0, 6.0]);
/// # Ok::<(), obor_core::Error>(())
/// ```
#[derive(Clone)]
pub struct RawTensor<B: Backend> {
    storage: B::Storage,
    layout: Layout,
}

impl<B: Backend> fmt::Debug for RawTensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Printing the values could move a lot of data off a GPU.
        f.debug_struct("RawTensor")
            .field("backend", &B::NAME)
            .field("shape", &self.shape())
            .finish_non_exhaustive()
    }
}

// Creation and access.
impl<B: Backend> RawTensor<B> {
    /// Copies `data`, given in row-major order, into a new tensor.
    pub fn from_slice(data: &[f32], shape: &[usize], device: &B::Device) -> Result<Self> {
        let layout = Layout::contiguous(shape)?;
        if layout.len() != data.len() {
            return Err(Error::InvalidShape {
                op: "from_slice",
                shape: shape.to_vec(),
                reason: format!(
                    "it needs {} values but {} were given",
                    layout.len(),
                    data.len()
                ),
            });
        }
        Ok(Self {
            storage: B::from_slice(data, device)?,
            layout,
        })
    }

    /// Tensor in which every element is `value`.
    pub fn full(shape: &[usize], value: f32, device: &B::Device) -> Result<Self> {
        let layout = Layout::contiguous(shape)?;
        Ok(Self {
            storage: B::full(layout.len(), value, device)?,
            layout,
        })
    }

    /// Tensor of rank 0 that holds one number.
    pub fn scalar(value: f32, device: &B::Device) -> Result<Self> {
        Self::full(&[], value, device)
    }

    /// Tensor of random numbers drawn uniformly from `low..high`.
    pub fn uniform(
        shape: &[usize],
        low: f32,
        high: f32,
        rng: &mut Rng,
        device: &B::Device,
    ) -> Result<Self> {
        let len = Layout::contiguous(shape)?.len();
        let data: Vec<f32> = (0..len).map(|_| rng.uniform(low, high)).collect();
        Self::from_slice(&data, shape, device)
    }

    /// Size of each dimension.
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Shape, strides and offset.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Device that holds the data.
    pub fn device(&self) -> B::Device {
        B::device(&self.storage)
    }

    /// Copies the elements to the host in row-major order.
    ///
    /// On a GPU this waits for all queued work, so avoid it in hot loops.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        if self.layout.is_contiguous() && self.layout.offset() == 0 {
            let mut data = B::to_vec(&self.storage)?;
            // `narrow` can leave unused elements at the end of the buffer.
            data.truncate(self.layout.len());
            Ok(data)
        } else {
            B::to_vec(&B::contiguous(self.view())?)
        }
    }

    /// The value of a tensor with exactly one element.
    pub fn item(&self) -> Result<f32> {
        match self.to_vec()?.as_slice() {
            [value] => Ok(*value),
            _ => Err(Error::InvalidShape {
                op: "item",
                shape: self.shape().to_vec(),
                reason: "expected exactly one element".into(),
            }),
        }
    }

    fn view(&self) -> View<'_, B> {
        View {
            storage: &self.storage,
            layout: &self.layout,
        }
    }

    /// Wraps a buffer that a backend just returned.
    fn from_output(storage: B::Storage, shape: &[usize]) -> Result<Self> {
        Ok(Self {
            storage,
            layout: Layout::contiguous(shape)?,
        })
    }

    fn with_layout(&self, layout: Layout) -> Self {
        Self {
            storage: self.storage.clone(),
            layout,
        }
    }
}

// Views. None of these copy data, except `reshape` when it has to.
impl<B: Backend> RawTensor<B> {
    /// Changes the shape while keeping the row-major order of the elements.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let source = self.contiguous()?;
        Ok(source.with_layout(source.layout.reshape(shape)?))
    }

    /// Reorders dimensions: output dimension `i` is input dimension `dims[i]`.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.permute(dims)?))
    }

    /// Swaps two dimensions.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.transpose(dim0, dim1)?))
    }

    /// Keeps `len` entries of dimension `dim`, starting at `start`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.narrow(dim, start, len)?))
    }

    /// Repeats dimensions of size 1 to reach `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.broadcast_to(shape)?))
    }

    /// Returns a tensor whose layout is contiguous, copying only if needed.
    pub fn contiguous(&self) -> Result<Self> {
        if self.layout.is_contiguous() {
            return Ok(self.clone());
        }
        Self::from_output(B::contiguous(self.view())?, self.shape())
    }
}

// Element-wise operations.
impl<B: Backend> RawTensor<B> {
    /// Applies a [`UnaryOp`] to every element.
    pub fn unary(&self, op: UnaryOp) -> Result<Self> {
        Self::from_output(B::unary(op, self.view())?, self.shape())
    }

    /// Combines every element with a number.
    pub fn scalar_op(&self, op: ScalarOp, rhs: f32) -> Result<Self> {
        Self::from_output(B::scalar(op, self.view(), rhs)?, self.shape())
    }

    /// Broadcasts both operands to a common shape, then applies a [`BinaryOp`].
    pub fn binary(&self, op: BinaryOp, rhs: &Self) -> Result<Self> {
        self.check_device(op.name(), rhs)?;
        if self.shape() == rhs.shape() {
            return Self::from_output(B::binary(op, self.view(), rhs.view())?, self.shape());
        }
        let shape = broadcast_shape(op.name(), self.shape(), rhs.shape())?;
        let lhs = self.broadcast_to(&shape)?;
        let rhs = rhs.broadcast_to(&shape)?;
        Self::from_output(B::binary(op, lhs.view(), rhs.view())?, &shape)
    }

    /// `-self`
    pub fn neg(&self) -> Result<Self> {
        self.unary(UnaryOp::Neg)
    }

    /// `self + rhs`
    pub fn add_scalar(&self, rhs: f32) -> Result<Self> {
        self.scalar_op(ScalarOp::Add, rhs)
    }

    /// `self * rhs`
    pub fn mul_scalar(&self, rhs: f32) -> Result<Self> {
        self.scalar_op(ScalarOp::Mul, rhs)
    }

    /// `self^exponent`
    pub fn powf(&self, exponent: f32) -> Result<Self> {
        self.scalar_op(ScalarOp::Pow, exponent)
    }

    /// `self + rhs`, with broadcasting.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary(BinaryOp::Add, rhs)
    }

    /// `self - rhs`, with broadcasting.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary(BinaryOp::Sub, rhs)
    }

    /// Element-wise `self * rhs`, with broadcasting.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary(BinaryOp::Mul, rhs)
    }

    /// `self / rhs`, with broadcasting.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.binary(BinaryOp::Div, rhs)
    }

    /// `1.0` where `self > rhs`, otherwise `0.0`.
    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        self.binary(BinaryOp::Gt, rhs)
    }

    /// `1.0` where `self == rhs`, otherwise `0.0`.
    pub fn eq(&self, rhs: &Self) -> Result<Self> {
        self.binary(BinaryOp::Eq, rhs)
    }

    fn check_device(&self, op: &'static str, rhs: &Self) -> Result<()> {
        let (lhs, rhs) = (self.device(), rhs.device());
        if lhs == rhs {
            return Ok(());
        }
        Err(Error::DeviceMismatch {
            op,
            lhs: format!("{lhs:?}"),
            rhs: format!("{rhs:?}"),
        })
    }
}

// Reductions and matrix multiplication.
impl<B: Backend> RawTensor<B> {
    /// Reduces `dims`. They stay as size 1 if `keepdim` is set, otherwise they
    /// are removed. An empty `dims` returns the tensor unchanged.
    pub fn reduce(&self, op: ReduceOp, dims: &[usize], keepdim: bool) -> Result<Self> {
        let mut sorted = dims.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != dims.len() || sorted.last().is_some_and(|&d| d >= self.shape().len()) {
            return Err(Error::InvalidDim {
                op: op.name(),
                dims: dims.to_vec(),
                shape: self.shape().to_vec(),
            });
        }
        if sorted.is_empty() {
            return Ok(self.clone());
        }
        let mut kept = self.shape().to_vec();
        for &dim in &sorted {
            kept[dim] = 1;
        }
        let out = Self::from_output(B::reduce(op, self.view(), &sorted)?, &kept)?;
        if keepdim {
            return Ok(out);
        }
        let removed: Vec<usize> = (0..kept.len())
            .filter(|dim| !sorted.contains(dim))
            .map(|dim| kept[dim])
            .collect();
        out.reshape(&removed)
    }

    /// Sums over `dims`.
    pub fn sum(&self, dims: &[usize], keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Sum, dims, keepdim)
    }

    /// Largest value over `dims`.
    pub fn max(&self, dims: &[usize], keepdim: bool) -> Result<Self> {
        self.reduce(ReduceOp::Max, dims, keepdim)
    }

    /// Undoes a broadcast: sums the repeated dimensions until the shape is
    /// `shape` again.
    pub fn sum_to(&self, shape: &[usize]) -> Result<Self> {
        if self.shape() == shape {
            return Ok(self.clone());
        }
        // Only a shape that broadcasts to ours can be the origin.
        let origin = Layout::contiguous(shape)?;
        if origin.broadcast_to(self.shape()).is_err() {
            return Err(Error::ShapeMismatch {
                op: "sum_to",
                lhs: self.shape().to_vec(),
                rhs: shape.to_vec(),
            });
        }
        let added = self.shape().len() - shape.len();
        let dims: Vec<usize> = (0..self.shape().len())
            .filter(|&dim| dim < added || shape[dim - added] != self.shape()[dim])
            .collect();
        self.sum(&dims, true)?.reshape(shape)
    }

    /// Matrix product of an `[n, k]` and a `[k, m]` tensor.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        self.check_device("matmul", rhs)?;
        match (self.shape(), rhs.shape()) {
            (&[n, k], &[k2, m]) if k == k2 => {
                // Broadcast operands can be small in memory while their product
                // is too large, so check it before the backend allocates.
                checked_len("matmul", &[n, m])?;
                Self::from_output(B::matmul(self.view(), rhs.view())?, &[n, m])
            }
            (lhs, rhs) => Err(Error::ShapeMismatch {
                op: "matmul",
                lhs: lhs.to_vec(),
                rhs: rhs.to_vec(),
            }),
        }
    }
}
