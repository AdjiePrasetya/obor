//! The simplest correct implementation of every operation.
//!
//! These functions use one thread and visit one element at a time. They are
//! easy to check by reading, which makes them the yardstick for faster code.
//! Each function takes a buffer with its layout and returns a new row-major
//! buffer, as described by [`obor_core::Backend`].

use obor_core::{BinaryOp, Layout, ReduceOp, Result, ScalarOp, UnaryOp};

/// Copies a view into row-major order.
pub fn contiguous(data: &[f32], layout: &Layout) -> Vec<f32> {
    layout.offsets().map(|i| data[i]).collect()
}

/// Applies `op` to every element.
pub fn unary(op: UnaryOp, data: &[f32], layout: &Layout) -> Vec<f32> {
    layout.offsets().map(|i| unary_value(op, data[i])).collect()
}

/// Combines every element with `rhs`.
pub fn scalar(op: ScalarOp, data: &[f32], layout: &Layout, rhs: f32) -> Vec<f32> {
    layout
        .offsets()
        .map(|i| scalar_value(op, data[i], rhs))
        .collect()
}

/// Combines two views of the same shape element by element.
pub fn binary(op: BinaryOp, lhs: (&[f32], &Layout), rhs: (&[f32], &Layout)) -> Vec<f32> {
    lhs.1
        .offsets()
        .zip(rhs.1.offsets())
        .map(|(l, r)| binary_value(op, lhs.0[l], rhs.0[r]))
        .collect()
}

/// Reduces `dims` to size 1.
///
/// Sums are accumulated in `f64`, so the result does not depend noticeably on
/// the order in which elements are added.
pub fn reduce(op: ReduceOp, data: &[f32], layout: &Layout, dims: &[usize]) -> Result<Vec<f32>> {
    let mut kept = layout.shape().to_vec();
    for &dim in dims {
        kept[dim] = 1;
    }
    let output = Layout::contiguous(&kept)?;
    // Broadcasting the output back to the input shape tells, for every input
    // element, which output element it contributes to.
    let targets = output.broadcast_to(layout.shape())?;
    let pairs = layout.offsets().zip(targets.offsets());
    Ok(match op {
        ReduceOp::Sum => {
            let mut out = vec![0.0f64; output.len()];
            for (from, to) in pairs {
                out[to] += f64::from(data[from]);
            }
            out.into_iter().map(|v| v as f32).collect()
        }
        ReduceOp::Max => {
            let mut out = vec![f32::NEG_INFINITY; output.len()];
            for (from, to) in pairs {
                out[to] = max(out[to], data[from]);
            }
            out
        }
    })
}

/// Multiplies an `[n, k]` matrix with a `[k, m]` matrix.
pub fn matmul(lhs: (&[f32], &Layout), rhs: (&[f32], &Layout)) -> Vec<f32> {
    let (n, k) = (lhs.1.shape()[0], lhs.1.shape()[1]);
    let m = rhs.1.shape()[1];
    let at = |(data, layout): (&[f32], &Layout), row: usize, col: usize| {
        data[layout.offset() + row * layout.strides()[0] + col * layout.strides()[1]]
    };
    let mut out = Vec::with_capacity(n * m);
    for row in 0..n {
        for col in 0..m {
            let mut sum = 0.0;
            for i in 0..k {
                sum += at(lhs, row, i) * at(rhs, i, col);
            }
            out.push(sum);
        }
    }
    out
}

/// Result of a [`UnaryOp`] for one element.
#[inline]
pub fn unary_value(op: UnaryOp, x: f32) -> f32 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Abs => x.abs(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        // Written so that NaN stays NaN instead of silently becoming 0.
        UnaryOp::Relu => {
            if x <= 0.0 {
                0.0
            } else {
                x
            }
        }
    }
}

/// Result of a [`ScalarOp`] for one element.
#[inline]
pub fn scalar_value(op: ScalarOp, x: f32, rhs: f32) -> f32 {
    match op {
        ScalarOp::Add => x + rhs,
        ScalarOp::Mul => x * rhs,
        ScalarOp::Pow => x.powf(rhs),
    }
}

/// Result of a [`BinaryOp`] for one pair of elements.
#[inline]
pub fn binary_value(op: BinaryOp, lhs: f32, rhs: f32) -> f32 {
    match op {
        BinaryOp::Add => lhs + rhs,
        BinaryOp::Sub => lhs - rhs,
        BinaryOp::Mul => lhs * rhs,
        BinaryOp::Div => lhs / rhs,
        BinaryOp::Max => max(lhs, rhs),
        BinaryOp::Gt => f32::from(lhs > rhs),
        BinaryOp::Eq => f32::from(lhs == rhs),
    }
}

/// Like `f32::max`, but NaN wins so that it is never hidden.
#[inline]
pub(crate) fn max(lhs: f32, rhs: f32) -> f32 {
    if lhs > rhs || lhs.is_nan() { lhs } else { rhs }
}
