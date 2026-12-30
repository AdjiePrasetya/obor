//! Cache-friendly, multithreaded matrix multiplication.
//!
//! The textbook loop computes one output element at a time and walks down a
//! column of the right matrix, which touches a new cache line at every step.
//! Here each output row is built up as a sum of rows of the right matrix:
//!
//! ```text
//! out[row] = lhs[row][0] * rhs[0] + lhs[row][1] * rhs[1] + ..
//! ```
//!
//! All inner loops then run over neighbouring elements, which suits both the
//! cache and SIMD instructions. The right matrix is used in blocks that stay in
//! the cache while they are applied to many output rows.

use std::borrow::Cow;

use obor_core::Layout;
use rayon::prelude::*;

use crate::{elementwise, reference};

/// Rows of the right matrix per block. A multiple of 4, see [`add_rows`].
const BLOCK_ROWS: usize = 64;
/// Columns of the right matrix per block. A full block takes 256 KiB, which
/// fits in the second level cache of current CPUs.
const BLOCK_COLS: usize = 1024;
/// Multiplications per task. Smaller products run on one thread.
const TASK: usize = 1 << 19;
/// Up to this many multiplications, preparing blocks costs more than it saves.
const TINY: usize = 100;

/// Multiplies an `[n, k]` matrix with a `[k, m]` matrix.
pub(crate) fn matmul(lhs: (&[f32], &Layout), rhs: (&[f32], &Layout)) -> Vec<f32> {
    let (n, k) = (lhs.1.shape()[0], lhs.1.shape()[1]);
    let m = rhs.1.shape()[1];
    if n.saturating_mul(k).saturating_mul(m) <= TINY {
        return reference::matmul(lhs, rhs);
    }
    // Copying a view takes n * k steps, little compared to n * k * m.
    let (lhs, rhs) = (row_major(lhs), row_major(rhs));

    let mut out = vec![0.0; n * m];
    // Dimensions are at least 1, so none of the sizes below is 0. Each row is
    // computed in the same way no matter how rows are grouped, so the result
    // does not depend on the number of threads.
    let rows = (TASK / (k * m)).clamp(1, n);
    if rows == n {
        multiply(&lhs, &rhs, &mut out, k, m);
    } else {
        out.par_chunks_mut(rows * m)
            .zip(lhs.par_chunks(rows * k))
            .for_each(|(out, lhs)| multiply(lhs, &rhs, out, k, m));
    }
    out
}

/// Elements of a matrix in row-major order, copied only if needed.
fn row_major<'a>((data, layout): (&'a [f32], &Layout)) -> Cow<'a, [f32]> {
    if layout.is_contiguous() {
        Cow::Borrowed(&data[layout.offset()..layout.offset() + layout.len()])
    } else {
        Cow::Owned(elementwise::contiguous(data, layout))
    }
}

/// Adds `lhs @ rhs` to `out` on the current thread. All are row-major.
fn multiply(lhs: &[f32], rhs: &[f32], out: &mut [f32], k: usize, m: usize) {
    for first_row in (0..k).step_by(BLOCK_ROWS) {
        let rows = first_row..(first_row + BLOCK_ROWS).min(k);
        for first_col in (0..m).step_by(BLOCK_COLS) {
            let cols = first_col..(first_col + BLOCK_COLS).min(m);
            for (out, lhs) in out.chunks_exact_mut(m).zip(lhs.chunks_exact(k)) {
                let rhs_rows = rhs[rows.start * m..rows.end * m].chunks_exact(m);
                add_rows(
                    &mut out[cols.clone()],
                    &lhs[rows.clone()],
                    rhs_rows.map(|row| &row[cols.clone()]),
                );
            }
        }
    }
}

/// Adds `factors[0] * rows[0] + factors[1] * rows[1] + ..` to `out`.
///
/// Four rows are combined at a time, so `out` is read and written only once
/// for every four multiplications.
fn add_rows<'a>(out: &mut [f32], factors: &[f32], mut rows: impl Iterator<Item = &'a [f32]>) {
    let (groups, rest) = factors.as_chunks::<4>();
    for &[a, b, c, d] in groups {
        let (Some(ra), Some(rb), Some(rc), Some(rd)) =
            (rows.next(), rows.next(), rows.next(), rows.next())
        else {
            return;
        };
        let rows = ra.iter().zip(rb).zip(rc).zip(rd);
        for (out, (((&ra, &rb), &rc), &rd)) in out.iter_mut().zip(rows) {
            *out += a * ra + b * rb + c * rc + d * rd;
        }
    }
    for (&factor, row) in rest.iter().zip(rows) {
        for (out, &x) in out.iter_mut().zip(row) {
            *out += factor * x;
        }
    }
}
