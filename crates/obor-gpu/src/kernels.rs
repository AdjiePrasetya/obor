//! The programs that run on the GPU.
//!
//! A `#[cube]` function is translated to the language of the GPU when it is
//! first launched. `#[comptime]` arguments are known at that point, so every
//! value of them gives a separate, specialized program. The other arguments can
//! change with every launch.
//!
//! `ABSOLUTE_POS` numbers all threads of a launch. There can be more threads
//! than elements, because they are started in groups.

// The macro generates public launch code without documentation.
#![allow(missing_docs)]

use cubecl::prelude::*;

/// Element-wise operations with one tensor and, for the last three, a number.
#[derive(CubeType, Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MapOp {
    Copy,
    Neg,
    Exp,
    Log,
    Sqrt,
    Abs,
    Tanh,
    Sigmoid,
    Relu,
    Square,
    Add,
    Mul,
    Pow,
}

/// Element-wise operations with two tensors.
#[derive(CubeType, Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ZipOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Gt,
    Eq,
}

/// Position in the buffer of the element with row-major number `index`.
#[cube]
fn locate(
    x: &Tensor<f32>,
    offset: usize,
    index: usize,
    #[comptime] rank: usize,
    #[comptime] contiguous: bool,
) -> usize {
    if contiguous {
        offset + index
    } else {
        let mut position = offset;
        let mut rest = index;
        #[unroll]
        for i in 0..rank {
            let dim = comptime!(rank - 1 - i);
            let size = x.shape(dim);
            position += rest % size * x.stride(dim);
            rest /= size;
        }
        position
    }
}

#[cube(launch)]
pub fn map(
    x: &Tensor<f32>,
    out: &mut [f32],
    offset: usize,
    rhs: f32,
    #[comptime] op: MapOp,
    #[comptime] rank: usize,
    #[comptime] contiguous: bool,
) {
    if ABSOLUTE_POS < out.len() {
        let x = x[locate(x, offset, ABSOLUTE_POS, rank, contiguous)];
        out[ABSOLUTE_POS] = match op {
            MapOp::Copy => x,
            MapOp::Neg => -x,
            MapOp::Exp => x.exp(),
            MapOp::Log => x.ln(),
            MapOp::Sqrt => x.sqrt(),
            MapOp::Abs => x.abs(),
            MapOp::Tanh => x.tanh(),
            MapOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            MapOp::Relu => max(x, 0.0),
            MapOp::Square => x * x,
            MapOp::Add => x + rhs,
            MapOp::Mul => x * rhs,
            MapOp::Pow => x.powf(rhs),
        };
    }
}

#[cube(launch)]
pub fn zip(
    lhs: &Tensor<f32>,
    rhs: &Tensor<f32>,
    out: &mut [f32],
    lhs_offset: usize,
    rhs_offset: usize,
    #[comptime] op: ZipOp,
    #[comptime] rank: usize,
    #[comptime] lhs_contiguous: bool,
    #[comptime] rhs_contiguous: bool,
) {
    if ABSOLUTE_POS < out.len() {
        let l = lhs[locate(lhs, lhs_offset, ABSOLUTE_POS, rank, lhs_contiguous)];
        let r = rhs[locate(rhs, rhs_offset, ABSOLUTE_POS, rank, rhs_contiguous)];
        out[ABSOLUTE_POS] = match op {
            ZipOp::Add => l + r,
            ZipOp::Sub => l - r,
            ZipOp::Mul => l * r,
            ZipOp::Div => l / r,
            ZipOp::Max => max(l, r),
            ZipOp::Gt => select(l > r, 1.0, 0.0),
            ZipOp::Eq => select(l == r, 1.0, 0.0),
        };
    }
}

/// Reduces runs of up to `step` neighbours. The input consists of groups of
/// `group` elements, and a run never crosses from one group into the next.
#[cube(launch)]
pub fn reduce(
    x: &Tensor<f32>,
    out: &mut [f32],
    offset: usize,
    group: usize,
    #[comptime] is_max: bool,
    #[comptime] step: usize,
    #[comptime] rank: usize,
    #[comptime] contiguous: bool,
) {
    if ABSOLUTE_POS < out.len() {
        let runs = group.div_ceil(step);
        let group_start = ABSOLUTE_POS / runs * group;
        let start = ABSOLUTE_POS % runs * step;
        let end = min(start + step, group);

        let mut total = x[locate(x, offset, group_start + start, rank, contiguous)];
        for i in start + 1..end {
            let x = x[locate(x, offset, group_start + i, rank, contiguous)];
            if is_max {
                total = max(total, x);
            } else {
                total += x;
            }
        }
        out[ABSOLUTE_POS] = total;
    }
}

/// How to find the elements of a matrix in a buffer.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
pub struct Matrix {
    pub offset: usize,
    pub row_stride: usize,
    pub col_stride: usize,
}

#[cube]
fn element(matrix: &Matrix, row: usize, col: usize) -> usize {
    matrix.offset + row * matrix.row_stride + col * matrix.col_stride
}

/// Matrix product in which every thread computes one element on its own.
#[cube(launch)]
pub fn matmul_simple(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    lhs_matrix: Matrix,
    rhs_matrix: Matrix,
    k: usize,
    m: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let row = ABSOLUTE_POS / m;
        let col = ABSOLUTE_POS % m;
        let mut sum = 0.0f32;
        for i in 0..k {
            sum += lhs[element(&lhs_matrix, row, i)] * rhs[element(&rhs_matrix, i, col)];
        }
        out[ABSOLUTE_POS] = sum;
    }
}

/// Matrix product in which a group of `tile * tile` threads computes a square
/// tile of the output together.
///
/// For each block of `tile` columns of `lhs` and `tile` rows of `rhs`, every
/// thread copies one element of both into memory shared by the group. All
/// threads then compute from there. A thread reads `2 * k / tile` elements
/// from slow global memory this way, instead of `2 * k`.
#[cube(launch)]
pub fn matmul_tiled(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    lhs_matrix: Matrix,
    rhs_matrix: Matrix,
    n: usize,
    k: usize,
    m: usize,
    #[comptime] tile: usize,
) {
    let mut lhs_block = Shared::<[f32]>::new_slice(comptime!(tile * tile));
    let mut rhs_block = Shared::<[f32]>::new_slice(comptime!(tile * tile));

    let unit_row = UNIT_POS_Y as usize;
    let unit_col = UNIT_POS_X as usize;
    let unit = unit_row * tile + unit_col;
    let row = CUBE_POS_Y as usize * tile + unit_row;
    let col = CUBE_POS_X as usize * tile + unit_col;

    let mut sum = 0.0f32;
    for block in 0..k.div_ceil(tile) {
        let first = block * tile;
        // Blocks at the edges are filled up with zeros.
        let mut l = 0.0f32;
        if row < n && first + unit_col < k {
            l = lhs[element(&lhs_matrix, row, first + unit_col)];
        }
        let mut r = 0.0f32;
        if col < m && first + unit_row < k {
            r = rhs[element(&rhs_matrix, first + unit_row, col)];
        }
        lhs_block[unit] = l;
        rhs_block[unit] = r;
        sync_cube();

        for i in 0..tile {
            sum += lhs_block[unit_row * tile + i] * rhs_block[i * tile + unit_col];
        }
        sync_cube();
    }

    if row < n && col < m {
        out[row * m + col] = sum;
    }
}
