use std::fmt::Debug;

use crate::{Layout, Result};

/// A storage together with the layout that describes how to read it.
#[derive(Debug)]
pub struct View<'a, B: Backend> {
    /// Buffer that holds the elements.
    pub storage: &'a B::Storage,
    /// Where each element is found in the buffer.
    pub layout: &'a Layout,
}

impl<B: Backend> Clone for View<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for View<'_, B> {}

/// The numeric operations a device must provide.
///
/// [`RawTensor`](crate::RawTensor) checks shapes, dimensions and devices and
/// broadcasts operands before it calls a backend. In return, a backend:
///
/// - accepts inputs that are not contiguous and honours strides and offset,
/// - returns a new contiguous row-major buffer with offset 0,
/// - never changes the storage of an input.
///
/// The trait is small on purpose. Anything that can be composed from these
/// operations does not belong here.
pub trait Backend: Sized + Clone + Debug + 'static {
    /// Identifies where a storage lives.
    type Device: Clone + Debug + PartialEq + Default;
    /// A buffer of `f32` values. Cloning must be O(1), for example an `Arc`.
    type Storage: Clone + Debug;

    /// Name used in error messages.
    const NAME: &'static str;

    /// Copies `data` to the device.
    fn from_slice(data: &[f32], device: &Self::Device) -> Result<Self::Storage>;
    /// Buffer of `len` copies of `value`.
    fn full(len: usize, value: f32, device: &Self::Device) -> Result<Self::Storage>;
    /// Copies the whole buffer back to the host.
    fn to_vec(storage: &Self::Storage) -> Result<Vec<f32>>;
    /// Device that holds the storage.
    fn device(storage: &Self::Storage) -> Self::Device;
    /// Waits until all work queued on the device is finished.
    fn sync(device: &Self::Device) -> Result<()>;

    /// Copies a view into a contiguous buffer.
    fn contiguous(x: View<'_, Self>) -> Result<Self::Storage>;
    /// Applies `op` to every element.
    fn unary(op: UnaryOp, x: View<'_, Self>) -> Result<Self::Storage>;
    /// Combines every element with the number `rhs`.
    fn scalar(op: ScalarOp, x: View<'_, Self>, rhs: f32) -> Result<Self::Storage>;
    /// Combines two views of the same shape element by element.
    fn binary(op: BinaryOp, lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<Self::Storage>;
    /// Reduces `dims` to size 1. `dims` is sorted, unique and not empty.
    fn reduce(op: ReduceOp, x: View<'_, Self>, dims: &[usize]) -> Result<Self::Storage>;
    /// Multiplies an `[n, k]` matrix with a `[k, m]` matrix.
    fn matmul(lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<Self::Storage>;
}

/// Operations on a single element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// `-x`
    Neg,
    /// `e^x`
    Exp,
    /// Natural logarithm.
    Log,
    /// Square root.
    Sqrt,
    /// Absolute value.
    Abs,
    /// Hyperbolic tangent.
    Tanh,
    /// `1 / (1 + e^-x)`
    Sigmoid,
    /// `max(x, 0)`
    Relu,
}

impl UnaryOp {
    /// All unary operations, for tests that must cover each of them.
    pub const ALL: [Self; 8] = [
        Self::Neg,
        Self::Exp,
        Self::Log,
        Self::Sqrt,
        Self::Abs,
        Self::Tanh,
        Self::Sigmoid,
        Self::Relu,
    ];

    /// Lower-case name used in errors and fixtures.
    pub fn name(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Tanh => "tanh",
            Self::Sigmoid => "sigmoid",
            Self::Relu => "relu",
        }
    }
}

/// Operations between a tensor and a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarOp {
    /// `x + rhs`
    Add,
    /// `x * rhs`
    Mul,
    /// `x^rhs`
    Pow,
}

/// Operations between two elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    /// `lhs + rhs`
    Add,
    /// `lhs - rhs`
    Sub,
    /// `lhs * rhs`
    Mul,
    /// `lhs / rhs`
    Div,
    /// The larger of both values.
    Max,
    /// `1.0` where `lhs > rhs`, otherwise `0.0`.
    Gt,
    /// `1.0` where `lhs == rhs`, otherwise `0.0`.
    Eq,
}

impl BinaryOp {
    /// All binary operations, for tests that must cover each of them.
    pub const ALL: [Self; 7] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Max,
        Self::Gt,
        Self::Eq,
    ];

    /// Lower-case name used in errors and fixtures.
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Max => "maximum",
            Self::Gt => "gt",
            Self::Eq => "eq",
        }
    }
}

/// Operations that collapse dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// Sum of the elements.
    Sum,
    /// Largest element.
    Max,
}

impl ReduceOp {
    /// Lower-case name used in errors and fixtures.
    pub fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Max => "max",
        }
    }
}
