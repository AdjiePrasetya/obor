use crate::{Error, Result};

/// Largest number of dimensions a tensor may have.
pub const MAX_RANK: usize = 6;

/// Largest number of elements. `Vec` panics beyond `isize::MAX` bytes.
const MAX_LEN: usize = isize::MAX as usize / size_of::<f32>();

/// Describes how the elements of a tensor are found inside a flat buffer.
///
/// Element `[i, j, ..]` lives at `offset + i * strides[0] + j * strides[1] + ..`.
/// View operations such as [`Layout::permute`] only build a new layout and
/// never touch the data. A stride of `0` marks a broadcast dimension.
///
/// ```
/// use obor_core::Layout;
///
/// let layout = Layout::contiguous(&[2, 3])?;
/// assert_eq!(layout.strides(), &[3, 1]);
///
/// let transposed = layout.transpose(0, 1)?;
/// assert_eq!(transposed.shape(), &[3, 2]);
/// assert_eq!(transposed.offsets().collect::<Vec<_>>(), [0, 3, 1, 4, 2, 5]);
/// # Ok::<(), obor_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
    // Always the product of `shape`. Cached because it is needed everywhere.
    len: usize,
}

impl Layout {
    /// Row-major layout without gaps, starting at offset 0.
    ///
    /// Fails if the rank exceeds [`MAX_RANK`], a dimension is 0 or the elements
    /// take more than `isize::MAX` bytes, the most a Rust buffer can hold.
    pub fn contiguous(shape: &[usize]) -> Result<Self> {
        let len = checked_len("layout", shape)?;
        Ok(Self {
            shape: shape.to_vec(),
            strides: row_major_strides(shape),
            offset: 0,
            len,
        })
    }

    /// Size of each dimension. Empty for a scalar.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Distance between neighbours along each dimension, in elements.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Position of the first element inside the buffer.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Number of elements, which is at least 1.
    #[expect(clippy::len_without_is_empty, reason = "a layout is never empty")]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether elements are stored row-major without gaps. The offset may be
    /// different from 0.
    pub fn is_contiguous(&self) -> bool {
        // The stride of a dimension of size 1 is never used.
        self.shape
            .iter()
            .zip(&self.strides)
            .zip(row_major_strides(&self.shape))
            .all(|((&size, &stride), expected)| size == 1 || stride == expected)
    }

    /// Reorders dimensions: output dimension `i` is input dimension `dims[i]`.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let mut seen = vec![false; self.rank()];
        let valid = dims.len() == self.rank()
            && dims
                .iter()
                .all(|&d| d < seen.len() && !std::mem::replace(&mut seen[d], true));
        if !valid {
            return Err(self.invalid_dim("permute", dims));
        }
        Ok(Self {
            shape: dims.iter().map(|&d| self.shape[d]).collect(),
            strides: dims.iter().map(|&d| self.strides[d]).collect(),
            offset: self.offset,
            len: self.len,
        })
    }

    /// Swaps two dimensions.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        if dim0 >= self.rank() || dim1 >= self.rank() {
            return Err(self.invalid_dim("transpose", &[dim0, dim1]));
        }
        let mut out = self.clone();
        out.shape.swap(dim0, dim1);
        out.strides.swap(dim0, dim1);
        Ok(out)
    }

    /// Keeps `len` entries of dimension `dim`, starting at `start`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        let Some(&size) = self.shape.get(dim) else {
            return Err(self.invalid_dim("narrow", &[dim]));
        };
        let fits = start.checked_add(len).is_some_and(|end| end <= size);
        if len == 0 || !fits {
            return Err(Error::InvalidShape {
                op: "narrow",
                shape: self.shape.clone(),
                reason: format!(
                    "cannot take {len} entries from {start} in dimension {dim} of size {size}"
                ),
            });
        }
        let mut out = self.clone();
        out.shape[dim] = len;
        out.offset += start * self.strides[dim];
        out.len = self.len / size * len;
        Ok(out)
    }

    /// Repeats dimensions of size 1 (and adds leading dimensions) to reach
    /// `shape`, following the NumPy rules.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        let len = checked_len("broadcast_to", shape)?;
        let mismatch = || Error::ShapeMismatch {
            op: "broadcast_to",
            lhs: self.shape.clone(),
            rhs: shape.to_vec(),
        };
        let added = shape.len().checked_sub(self.rank()).ok_or_else(mismatch)?;
        let mut strides = vec![0; shape.len()];
        for (dim, &size) in self.shape.iter().enumerate() {
            let target = shape[added + dim];
            if size == target {
                strides[added + dim] = self.strides[dim];
            } else if size != 1 {
                return Err(mismatch());
            }
        }
        Ok(Self {
            shape: shape.to_vec(),
            strides,
            offset: self.offset,
            len,
        })
    }

    /// Gives a contiguous layout a new shape with the same number of elements.
    ///
    /// Fails for layouts that are not contiguous. `RawTensor::reshape` copies
    /// the data first in that case.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let invalid = |reason: String| Error::InvalidShape {
            op: "reshape",
            shape: shape.to_vec(),
            reason,
        };
        let len = checked_len("reshape", shape)?;
        if len != self.len {
            return Err(invalid(format!(
                "it has {len} elements but the input {:?} has {}",
                self.shape, self.len
            )));
        }
        if !self.is_contiguous() {
            return Err(invalid("the input layout is not contiguous".into()));
        }
        Ok(Self {
            shape: shape.to_vec(),
            strides: row_major_strides(shape),
            offset: self.offset,
            len,
        })
    }

    /// Buffer positions of all elements, in row-major order.
    pub fn offsets(&self) -> Offsets<'_> {
        Offsets {
            layout: self,
            index: [0; MAX_RANK],
            position: self.offset,
            remaining: self.len,
        }
    }

    fn invalid_dim(&self, op: &'static str, dims: &[usize]) -> Error {
        Error::InvalidDim {
            op,
            dims: dims.to_vec(),
            shape: self.shape.clone(),
        }
    }
}

/// Iterator over buffer positions, created by [`Layout::offsets`].
#[derive(Clone, Debug)]
pub struct Offsets<'a> {
    layout: &'a Layout,
    index: [usize; MAX_RANK],
    position: usize,
    remaining: usize,
}

impl Iterator for Offsets<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let current = self.position;

        // Count up like an odometer: the last dimension moves fastest.
        for dim in (0..self.layout.rank()).rev() {
            let stride = self.layout.strides[dim];
            self.index[dim] += 1;
            self.position += stride;
            if self.index[dim] < self.layout.shape[dim] {
                break;
            }
            self.position -= stride * self.layout.shape[dim];
            self.index[dim] = 0;
        }
        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for Offsets<'_> {}

/// Shape that both inputs broadcast to, following the NumPy rules.
///
/// ```
/// let shape = obor_core::broadcast_shape("add", &[4, 1, 3], &[2, 1])?;
/// assert_eq!(shape, [4, 2, 3]);
/// # Ok::<(), obor_core::Error>(())
/// ```
pub fn broadcast_shape(op: &'static str, lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>> {
    let rank = lhs.len().max(rhs.len());
    // Size of `shape` at `dim` once it is aligned to the right.
    let size = |shape: &[usize], dim: usize| {
        (dim + shape.len())
            .checked_sub(rank)
            .map_or(1, |own| shape[own])
    };
    let mut out = Vec::with_capacity(rank);
    for dim in 0..rank {
        out.push(match (size(lhs, dim), size(rhs, dim)) {
            (l, r) if l == r => l,
            (1, r) => r,
            (l, 1) => l,
            _ => {
                return Err(Error::ShapeMismatch {
                    op,
                    lhs: lhs.to_vec(),
                    rhs: rhs.to_vec(),
                });
            }
        });
    }
    checked_len(op, &out)?;
    Ok(out)
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for dim in (1..shape.len()).rev() {
        strides[dim - 1] = strides[dim] * shape[dim];
    }
    strides
}

/// Number of elements of `shape`, after checking that the shape is allowed.
pub(crate) fn checked_len(op: &'static str, shape: &[usize]) -> Result<usize> {
    let invalid = |reason: &str| Error::InvalidShape {
        op,
        shape: shape.to_vec(),
        reason: reason.into(),
    };
    if shape.len() > MAX_RANK {
        return Err(invalid("rank is larger than 6"));
    }
    if shape.contains(&0) {
        return Err(invalid("dimensions of size 0 are not supported"));
    }
    shape
        .iter()
        .try_fold(1usize, |len, &size| len.checked_mul(size))
        .filter(|&len| len <= MAX_LEN)
        .ok_or_else(|| invalid("it has more elements than a buffer can hold"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn offsets(layout: &Layout) -> Vec<usize> {
        layout.offsets().collect()
    }

    #[test]
    fn scalar_has_one_element() {
        let layout = Layout::contiguous(&[]).unwrap();
        assert_eq!((layout.rank(), layout.len()), (0, 1));
        assert!(layout.is_contiguous());
        assert_eq!(offsets(&layout), [0]);
    }

    #[test]
    fn rejects_bad_shapes() {
        for shape in [
            vec![2, 0],
            vec![1; 7],
            vec![usize::MAX, 2],
            vec![MAX_LEN + 1],
        ] {
            assert!(matches!(
                Layout::contiguous(&shape),
                Err(Error::InvalidShape { .. })
            ));
        }
        assert_eq!(Layout::contiguous(&[MAX_LEN]).unwrap().len(), MAX_LEN);
        let one = Layout::contiguous(&[1]).unwrap();
        assert!(matches!(
            one.broadcast_to(&[usize::MAX, 2]),
            Err(Error::InvalidShape { .. })
        ));
    }

    #[test]
    fn narrow_moves_the_offset() {
        let layout = Layout::contiguous(&[3, 4]).unwrap();
        let view = layout.narrow(1, 1, 2).unwrap();
        assert_eq!(offsets(&view), [1, 2, 5, 6, 9, 10]);
        assert!(!view.is_contiguous());
        // Taking whole rows keeps the layout contiguous, with an offset.
        let rows = layout.narrow(0, 1, 2).unwrap();
        assert!(rows.is_contiguous());
        assert_eq!(rows.offset(), 4);
        assert_eq!(rows.reshape(&[8]).unwrap().offset(), 4);
    }

    #[test]
    fn narrow_rejects_out_of_range() {
        let layout = Layout::contiguous(&[3, 4]).unwrap();
        for (start, len) in [(0, 0), (3, 2), (0, 5), (usize::MAX, 2)] {
            assert!(matches!(
                layout.narrow(1, start, len),
                Err(Error::InvalidShape { .. })
            ));
        }
        assert!(matches!(
            layout.narrow(2, 0, 1),
            Err(Error::InvalidDim { .. })
        ));
    }

    #[test]
    fn permute_rejects_bad_dims() {
        let layout = Layout::contiguous(&[2, 3]).unwrap();
        for dims in [vec![0], vec![0, 0], vec![0, 2], vec![0, 1, 2]] {
            assert!(matches!(
                layout.permute(&dims),
                Err(Error::InvalidDim { .. })
            ));
        }
        assert!(layout.transpose(0, 2).is_err());
    }

    #[test]
    fn broadcast_uses_zero_strides() {
        let layout = Layout::contiguous(&[2, 1]).unwrap();
        let wide = layout.broadcast_to(&[3, 2, 2]).unwrap();
        assert_eq!(wide.strides(), &[0, 1, 0]);
        assert_eq!(offsets(&wide), [0, 0, 1, 1].repeat(3));
        assert!(layout.broadcast_to(&[3, 2]).is_err());
        assert!(layout.broadcast_to(&[2]).is_err());
    }

    #[test]
    fn broadcast_shape_follows_numpy() {
        let shape = |l: &[usize], r: &[usize]| broadcast_shape("add", l, r).ok();
        assert_eq!(shape(&[], &[2, 3]), Some(vec![2, 3]));
        assert_eq!(shape(&[4, 1], &[3]), Some(vec![4, 3]));
        assert_eq!(shape(&[2, 3], &[2, 1]), Some(vec![2, 3]));
        assert_eq!(shape(&[2, 3], &[2]), None);
    }

    #[test]
    fn reshape_needs_matching_contiguous_input() {
        let layout = Layout::contiguous(&[2, 3]).unwrap();
        assert!(layout.reshape(&[4]).is_err());
        assert!(layout.transpose(0, 1).unwrap().reshape(&[6]).is_err());
        assert_eq!(layout.reshape(&[3, 2]).unwrap().strides(), &[2, 1]);
    }

    fn shapes() -> impl Strategy<Value = Vec<usize>> {
        prop::collection::vec(1usize..5, 0..5)
    }

    proptest! {
        #[test]
        fn contiguous_offsets_count_up(shape in shapes()) {
            let layout = Layout::contiguous(&shape).unwrap();
            prop_assert!(layout.is_contiguous());
            prop_assert_eq!(offsets(&layout), (0..layout.len()).collect::<Vec<_>>());
        }

        #[test]
        fn reshape_round_trips(shape in shapes()) {
            let layout = Layout::contiguous(&shape).unwrap();
            let flat = layout.reshape(&[layout.len()]).unwrap();
            prop_assert_eq!(flat.reshape(&shape).unwrap(), layout);
        }

        #[test]
        fn permute_round_trips(
            (shape, dims) in shapes().prop_flat_map(|shape| {
                let dims: Vec<usize> = (0..shape.len()).collect();
                (Just(shape), Just(dims).prop_shuffle())
            })
        ) {
            let layout = Layout::contiguous(&shape).unwrap();
            let mut inverse = vec![0; dims.len()];
            for (i, &d) in dims.iter().enumerate() {
                inverse[d] = i;
            }
            let back = layout.permute(&dims).unwrap().permute(&inverse).unwrap();
            prop_assert_eq!(back, layout);
        }

        #[test]
        fn broadcast_is_symmetric_and_reachable(a in shapes(), b in shapes()) {
            let forward = broadcast_shape("add", &a, &b).ok();
            prop_assert_eq!(&forward, &broadcast_shape("add", &b, &a).ok());
            if let Some(shape) = forward {
                for input in [&a, &b] {
                    let view = Layout::contiguous(input).unwrap().broadcast_to(&shape).unwrap();
                    prop_assert_eq!(view.shape(), &shape[..]);
                    prop_assert_eq!(view.offsets().count(), view.len());
                }
            }
        }

        /// Compares `offsets` with the textbook formula on random views.
        #[test]
        fn offsets_match_the_formula(
            shape in prop::collection::vec(2usize..5, 1..4),
            dim in 0usize..3,
            start in 0usize..2,
        ) {
            let dim = dim % shape.len();
            let last = shape.len() - 1;
            let view = Layout::contiguous(&shape).unwrap()
                .narrow(dim, start, shape[dim] - start).unwrap()
                .transpose(0, last).unwrap();
            for (flat, offset) in view.offsets().enumerate() {
                let mut rest = flat;
                let mut expected = view.offset();
                for d in (0..view.rank()).rev() {
                    expected += rest % view.shape()[d] * view.strides()[d];
                    rest /= view.shape()[d];
                }
                prop_assert_eq!(offset, expected);
            }
        }
    }
}
