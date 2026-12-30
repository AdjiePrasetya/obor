//! Reductions with fast loops for common layouts.

use obor_core::{Layout, ReduceOp, Result};

use crate::{reference::max, walk::Walk};

/// Number of partial results in a horizontal reduction. Floating point
/// additions may not be reordered by the compiler, so without this split a sum
/// could not use SIMD instructions.
const LANES: usize = 8;

/// Reduces `dims` to size 1. Sums are accumulated in `f64`, as in the
/// reference.
pub(crate) fn reduce(
    op: ReduceOp,
    data: &[f32],
    layout: &Layout,
    dims: &[usize],
) -> Result<Vec<f32>> {
    let mut kept = layout.shape().to_vec();
    for &dim in dims {
        kept[dim] = 1;
    }
    let output = Layout::contiguous(&kept)?;
    let targets = output.broadcast_to(layout.shape())?;
    let walk = Walk::new([layout, &targets]);
    let len = output.len();
    Ok(match op {
        ReduceOp::Sum => {
            let sums = accumulate(data, &walk, layout.len(), vec![0.0f64; len], |sum, x| {
                sum + x
            });
            sums.into_iter().map(|sum| sum as f32).collect()
        }
        ReduceOp::Max => {
            let start = vec![f32::NEG_INFINITY; len];
            accumulate(data, &walk, layout.len(), start, max)
        }
    })
}

/// Combines every input element with its place in `out`, which starts out
/// filled with the neutral element of `f`.
fn accumulate<T: Copy + From<f32>>(
    data: &[f32],
    walk: &Walk<2>,
    len: usize,
    mut out: Vec<T>,
    f: impl Fn(T, T) -> T,
) -> Vec<T> {
    let neutral = out[0];
    let strides = walk.run_strides();
    walk.runs(0, len, |_, len, [from, to]| match strides {
        // The whole run ends up in one output element.
        [1, 0] => {
            let (blocks, rest) = data[from..from + len].as_chunks::<LANES>();
            let mut total = out[to];
            if !blocks.is_empty() {
                let mut lanes = [neutral; LANES];
                for block in blocks {
                    for (lane, &x) in lanes.iter_mut().zip(block) {
                        *lane = f(*lane, x.into());
                    }
                }
                total = lanes.into_iter().fold(total, &f);
            }
            out[to] = rest.iter().fold(total, |total, &x| f(total, x.into()));
        }
        // Each element goes to the output element at the same position.
        [1, 1] => {
            for (out, &x) in out[to..to + len].iter_mut().zip(&data[from..from + len]) {
                *out = f(*out, x.into());
            }
        }
        [from_stride, to_stride] => {
            for i in 0..len {
                let to = to + i * to_stride;
                out[to] = f(out[to], data[from + i * from_stride].into());
            }
        }
    });
    out
}
