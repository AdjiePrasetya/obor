use obor_core::{Layout, MAX_RANK};

/// Visits `N` views of the same shape together, one run at a time.
///
/// A run is a stretch of elements along the innermost dimension. Dimensions
/// that lie next to each other in memory in every view are merged first, so
/// contiguous tensors of any rank become a single long run. That is what lets
/// the inner loops work on plain slices.
pub(crate) struct Walk<const N: usize> {
    /// Sizes from the innermost dimension outwards.
    shape: [usize; MAX_RANK],
    /// For every view, strides in the same order as `shape`.
    strides: [[usize; MAX_RANK]; N],
    offsets: [usize; N],
    rank: usize,
}

impl<const N: usize> Walk<N> {
    /// All layouts must have the same shape.
    pub(crate) fn new(layouts: [&Layout; N]) -> Self {
        let mut walk = Self {
            shape: [1; MAX_RANK],
            strides: [[0; MAX_RANK]; N],
            offsets: layouts.map(Layout::offset),
            rank: 0,
        };
        let shape = layouts.first().map_or(&[][..], |layout| layout.shape());
        for (dim, &size) in shape.iter().enumerate().rev() {
            if size == 1 {
                continue;
            }
            let strides = layouts.map(|layout| layout.strides()[dim]);
            // The dimension continues the previous one if a step along it is
            // as long as the whole previous dimension.
            let continues = walk.rank > 0
                && (0..N).all(|view| {
                    let inner = walk.rank - 1;
                    strides[view] == walk.strides[view][inner] * walk.shape[inner]
                });
            if continues {
                walk.shape[walk.rank - 1] *= size;
            } else {
                walk.shape[walk.rank] = size;
                for (view, stride) in strides.into_iter().enumerate() {
                    walk.strides[view][walk.rank] = stride;
                }
                walk.rank += 1;
            }
        }
        walk
    }

    /// Distance between neighbours inside a run, for every view.
    pub(crate) fn run_strides(&self) -> [usize; N] {
        self.strides.map(|strides| strides[0])
    }

    /// Calls `f(position, len, offsets)` for each run among the elements
    /// `start..start + len`, counted in row-major order. `position` is relative
    /// to `start` and `offsets` tells where the run begins in every view.
    pub(crate) fn runs(
        &self,
        start: usize,
        len: usize,
        mut f: impl FnMut(usize, usize, [usize; N]),
    ) {
        let mut index = [0; MAX_RANK];
        let mut offsets = self.offsets;
        if start > 0 {
            // Find the index of the first element.
            let mut rest = start;
            for dim in 0..self.rank {
                index[dim] = rest % self.shape[dim];
                rest /= self.shape[dim];
                for (offset, strides) in offsets.iter_mut().zip(&self.strides) {
                    *offset += index[dim] * strides[dim];
                }
            }
        }

        let mut position = 0;
        loop {
            // Only the first run can start in the middle of the dimension.
            let run = (self.shape[0] - index[0]).min(len - position);
            f(position, run, offsets);
            position += run;
            if position == len {
                return;
            }
            // Return to the start of the innermost dimension, then advance the
            // outer dimensions like an odometer.
            for (offset, strides) in offsets.iter_mut().zip(&self.strides) {
                *offset -= index[0] * strides[0];
            }
            index[0] = 0;
            for dim in 1..self.rank {
                index[dim] += 1;
                let wraps = index[dim] == self.shape[dim];
                for (offset, strides) in offsets.iter_mut().zip(&self.strides) {
                    *offset += strides[dim];
                    if wraps {
                        *offset -= strides[dim] * self.shape[dim];
                    }
                }
                if !wraps {
                    break;
                }
                index[dim] = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Collects the offsets of all elements from the runs.
    fn visited(walk: &Walk<2>, start: usize, len: usize) -> Vec<[usize; 2]> {
        let mut out = Vec::new();
        let [a, b] = walk.run_strides();
        walk.runs(start, len, |position, run, [x, y]| {
            assert_eq!(position, out.len());
            out.extend((0..run).map(|i| [x + i * a, y + i * b]));
        });
        out
    }

    #[test]
    fn visits_every_element_in_order_from_any_start() {
        let base = Layout::contiguous(&[3, 1, 4, 2]).unwrap();
        let small = Layout::contiguous(&[4, 1]).unwrap();
        let shape = [3, 1, 4, 2];
        let pairs = [
            (base.clone(), base.clone()),
            (base.clone(), small.broadcast_to(&shape).unwrap()),
            (
                Layout::contiguous(&[2, 4, 1, 3])
                    .and_then(|l| l.permute(&[3, 2, 1, 0]))
                    .unwrap(),
                Layout::contiguous(&[4, 1, 6, 2])
                    .and_then(|l| l.narrow(0, 1, 3)?.narrow(2, 2, 4))
                    .unwrap(),
            ),
        ];
        for (a, b) in &pairs {
            let expected: Vec<_> = a.offsets().zip(b.offsets()).map(|(a, b)| [a, b]).collect();
            let walk = Walk::new([a, b]);
            for start in 0..expected.len() {
                for end in start + 1..=expected.len() {
                    let actual = visited(&walk, start, end - start);
                    assert_eq!(actual, expected[start..end]);
                }
            }
        }
    }

    #[test]
    fn contiguous_views_become_one_run() {
        let layout = Layout::contiguous(&[2, 3, 4]).unwrap();
        let mut runs = 0;
        Walk::new([&layout, &layout]).runs(0, 24, |_, len, _| {
            assert_eq!(len, 24);
            runs += 1;
        });
        assert_eq!(runs, 1);
        let scalar = Layout::contiguous(&[]).unwrap();
        assert_eq!(visited(&Walk::new([&scalar, &scalar]), 0, 1), [[0, 0]]);
    }
}
