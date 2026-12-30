//! Element-wise operations with fast loops for common layouts.
//!
//! The meaning of each operation is defined once, in [`reference`]. This
//! module only decides in which order and on which thread elements are visited,
//! so its results are bit for bit those of the reference.

use obor_core::{BinaryOp, Layout, ScalarOp, UnaryOp};
use rayon::prelude::*;

use crate::{
    reference::{binary_value, scalar_value, unary_value},
    walk::Walk,
};

/// Elements per task for operations of about one CPU instruction. They are
/// limited by memory speed, so threads only help on large tensors.
const CHEAP: usize = 1 << 16;
/// Elements per task for functions such as `exp`.
const EXPENSIVE: usize = 1 << 13;

/// Copies a view into row-major order.
pub(crate) fn contiguous(data: &[f32], layout: &Layout) -> Vec<f32> {
    map(data, layout, CHEAP, |x| x)
}

pub(crate) fn unary(op: UnaryOp, data: &[f32], layout: &Layout) -> Vec<f32> {
    // Naming the operation inside each closure gives every one its own loop,
    // which the compiler can then vectorize.
    match op {
        UnaryOp::Neg => map(data, layout, CHEAP, |x| unary_value(UnaryOp::Neg, x)),
        UnaryOp::Sqrt => map(data, layout, CHEAP, |x| unary_value(UnaryOp::Sqrt, x)),
        UnaryOp::Abs => map(data, layout, CHEAP, |x| unary_value(UnaryOp::Abs, x)),
        UnaryOp::Relu => map(data, layout, CHEAP, |x| unary_value(UnaryOp::Relu, x)),
        UnaryOp::Exp | UnaryOp::Log | UnaryOp::Tanh | UnaryOp::Sigmoid => {
            map(data, layout, EXPENSIVE, |x| unary_value(op, x))
        }
    }
}

pub(crate) fn scalar(op: ScalarOp, data: &[f32], layout: &Layout, rhs: f32) -> Vec<f32> {
    match op {
        ScalarOp::Add => map(data, layout, CHEAP, |x| scalar_value(ScalarOp::Add, x, rhs)),
        ScalarOp::Mul => map(data, layout, CHEAP, |x| scalar_value(ScalarOp::Mul, x, rhs)),
        ScalarOp::Pow => map(data, layout, EXPENSIVE, |x| {
            scalar_value(ScalarOp::Pow, x, rhs)
        }),
    }
}

pub(crate) fn binary(op: BinaryOp, lhs: (&[f32], &Layout), rhs: (&[f32], &Layout)) -> Vec<f32> {
    match op {
        BinaryOp::Add => zip(lhs, rhs, |l, r| binary_value(BinaryOp::Add, l, r)),
        BinaryOp::Sub => zip(lhs, rhs, |l, r| binary_value(BinaryOp::Sub, l, r)),
        BinaryOp::Mul => zip(lhs, rhs, |l, r| binary_value(BinaryOp::Mul, l, r)),
        BinaryOp::Div => zip(lhs, rhs, |l, r| binary_value(BinaryOp::Div, l, r)),
        BinaryOp::Max => zip(lhs, rhs, |l, r| binary_value(BinaryOp::Max, l, r)),
        BinaryOp::Gt => zip(lhs, rhs, |l, r| binary_value(BinaryOp::Gt, l, r)),
        BinaryOp::Eq => zip(lhs, rhs, |l, r| binary_value(BinaryOp::Eq, l, r)),
    }
}

/// Applies `f` to every element of a view.
fn map(data: &[f32], layout: &Layout, grain: usize, f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    let walk = Walk::new([layout]);
    let [stride] = walk.run_strides();
    fill(layout.len(), grain, |start, out| {
        walk.runs(start, out.len(), |position, len, [offset]| {
            let out = &mut out[position..position + len];
            match stride {
                0 => out.fill(f(data[offset])),
                1 => {
                    for (out, &x) in out.iter_mut().zip(&data[offset..offset + len]) {
                        *out = f(x);
                    }
                }
                _ => {
                    for (out, &x) in out.iter_mut().zip(data[offset..].iter().step_by(stride)) {
                        *out = f(x);
                    }
                }
            }
        });
    })
}

/// Applies `f` to every pair of elements of two views.
fn zip(
    (lhs, lhs_layout): (&[f32], &Layout),
    (rhs, rhs_layout): (&[f32], &Layout),
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Vec<f32> {
    let walk = Walk::new([lhs_layout, rhs_layout]);
    let strides = walk.run_strides();
    fill(lhs_layout.len(), CHEAP, |start, out| {
        walk.runs(start, out.len(), |position, len, [l, r]| {
            let out = &mut out[position..position + len];
            match strides {
                [1, 1] => {
                    let pairs = lhs[l..l + len].iter().zip(&rhs[r..r + len]);
                    for (out, (&l, &r)) in out.iter_mut().zip(pairs) {
                        *out = f(l, r);
                    }
                }
                [1, 0] => {
                    let r = rhs[r];
                    for (out, &l) in out.iter_mut().zip(&lhs[l..l + len]) {
                        *out = f(l, r);
                    }
                }
                [0, 1] => {
                    let l = lhs[l];
                    for (out, &r) in out.iter_mut().zip(&rhs[r..r + len]) {
                        *out = f(l, r);
                    }
                }
                [lhs_stride, rhs_stride] => {
                    for (i, out) in out.iter_mut().enumerate() {
                        *out = f(lhs[l + i * lhs_stride], rhs[r + i * rhs_stride]);
                    }
                }
            }
        });
    })
}

/// Creates a buffer of `len` elements. `write(start, piece)` must fill the
/// piece that begins at `start`.
///
/// Work is shared between threads only if there is enough for several tasks,
/// because waking threads up costs more than a small tensor takes.
fn fill(len: usize, grain: usize, write: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0.0; len];
    if len < 4 * grain {
        write(0, &mut out);
    } else {
        out.par_chunks_mut(grain)
            .enumerate()
            .for_each(|(i, piece)| write(i * grain, piece));
    }
    out
}
