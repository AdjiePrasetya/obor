//! Reading datasets and splitting them into batches.

use std::path::Path;

use obor_autograd::Tensor;
use obor_core::{Backend, Error, Result, Rng};

/// An array of bytes in the IDX format, which MNIST uses.
///
/// A file starts with two zero bytes, a type code (8 for bytes) and the number
/// of dimensions. The size of each dimension follows as a big-endian `u32`,
/// and then the elements in row-major order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Idx {
    /// Size of each dimension.
    pub shape: Vec<usize>,
    /// Elements in row-major order.
    pub data: Vec<u8>,
}

impl Idx {
    /// Reads an uncompressed IDX file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::parse(&bytes)
    }

    /// Parses the contents of an IDX file.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let invalid = |message: String| Error::InvalidData {
            format: "idx",
            message,
        };
        let Some((&[0, 0, kind, rank], rest)) = bytes.split_first_chunk::<4>() else {
            return Err(invalid("the file does not start with an IDX header".into()));
        };
        if kind != 8 {
            return Err(invalid(format!("element type {kind:#x} is not supported")));
        }
        let sizes = usize::from(rank) * 4;
        let Some((sizes, data)) = rest.split_at_checked(sizes) else {
            return Err(invalid("the header is cut off".into()));
        };
        let (sizes, _) = sizes.as_chunks::<4>();
        let shape: Vec<usize> = sizes
            .iter()
            .map(|&size| u32::from_be_bytes(size) as usize)
            .collect();
        let len = shape
            .iter()
            .try_fold(1usize, |len, &size| len.checked_mul(size));
        if len != Some(data.len()) {
            return Err(invalid(format!(
                "shape {shape:?} does not match {} bytes of data",
                data.len()
            )));
        }
        Ok(Self {
            shape,
            data: data.to_vec(),
        })
    }
}

/// Samples with one class label each.
#[derive(Clone, Debug)]
pub struct Dataset {
    features: Vec<f32>,
    labels: Vec<usize>,
    feature_count: usize,
}

impl Dataset {
    /// Creates a dataset from the features of all samples, one after the
    /// other, and their labels.
    pub fn new(features: Vec<f32>, labels: Vec<usize>) -> Result<Self> {
        if labels.is_empty() || features.is_empty() || !features.len().is_multiple_of(labels.len())
        {
            return Err(Error::InvalidArgument {
                op: "dataset",
                message: format!(
                    "cannot split {} features over {} labels",
                    features.len(),
                    labels.len()
                ),
            });
        }
        Ok(Self {
            feature_count: features.len() / labels.len(),
            features,
            labels,
        })
    }

    /// Reads images and labels in the IDX format. Pixels are scaled to `0..=1`.
    pub fn from_idx(images: impl AsRef<Path>, labels: impl AsRef<Path>) -> Result<Self> {
        let (images, labels) = (Idx::read(images)?, Idx::read(labels)?);
        if labels.shape.len() != 1 || images.shape.first() != labels.shape.first() {
            return Err(Error::ShapeMismatch {
                op: "dataset",
                lhs: images.shape,
                rhs: labels.shape,
            });
        }
        Self::new(
            images.data.iter().map(|&v| f32::from(v) / 255.0).collect(),
            labels.data.iter().map(|&v| usize::from(v)).collect(),
        )
    }

    /// Number of samples, which is at least 1.
    #[expect(clippy::len_without_is_empty, reason = "a dataset is never empty")]
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// Number of values per sample.
    pub fn feature_count(&self) -> usize {
        self.feature_count
    }

    /// Copies the chosen samples into one tensor of shape
    /// `[batch, feature_count]`, together with their labels.
    fn batch<B: Backend>(
        &self,
        indices: &[usize],
        device: &B::Device,
    ) -> Result<(Tensor<B>, Vec<usize>)> {
        let mut data = Vec::with_capacity(indices.len() * self.feature_count);
        for &i in indices {
            let start = i * self.feature_count;
            data.extend_from_slice(&self.features[start..start + self.feature_count]);
        }
        let x = Tensor::from_slice(&data, &[indices.len(), self.feature_count], device)?;
        Ok((x, indices.iter().map(|&i| self.labels[i]).collect()))
    }
}

/// Splits a [`Dataset`] into batches.
///
/// ```
/// use obor_cpu::{Cpu, CpuDevice};
/// use obor_nn::data::{DataLoader, Dataset};
///
/// let dataset = Dataset::new(vec![0.0, 0.1, 1.0, 1.1, 2.0, 2.1], vec![0, 1, 2])?;
/// let mut loader = DataLoader::new(&dataset, 2)?.shuffled(0);
/// for batch in loader.epoch::<Cpu>(&CpuDevice) {
///     let (x, labels) = batch?;
///     assert_eq!(x.shape(), &[labels.len(), 2]);
/// }
/// # Ok::<(), obor_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct DataLoader<'a> {
    dataset: &'a Dataset,
    batch_size: usize,
    order: Vec<usize>,
    rng: Option<Rng>,
}

impl<'a> DataLoader<'a> {
    /// Creates a loader that visits the samples in their original order.
    pub fn new(dataset: &'a Dataset, batch_size: usize) -> Result<Self> {
        if batch_size == 0 {
            return Err(Error::InvalidArgument {
                op: "data_loader",
                message: "the batch size must be at least 1".into(),
            });
        }
        Ok(Self {
            dataset,
            batch_size,
            order: (0..dataset.len()).collect(),
            rng: None,
        })
    }

    /// Visits the samples in a new random order in every epoch. The orders
    /// depend only on the seed.
    #[must_use]
    pub fn shuffled(mut self, seed: u64) -> Self {
        self.rng = Some(Rng::new(seed));
        self
    }

    /// Goes through the dataset once. The last batch may be smaller.
    pub fn epoch<'s, B: Backend>(
        &'s mut self,
        device: &'s B::Device,
    ) -> impl Iterator<Item = Result<(Tensor<B>, Vec<usize>)>> + 's {
        if let Some(rng) = &mut self.rng {
            rng.shuffle(&mut self.order);
        }
        let batches = self.order.chunks(self.batch_size);
        batches.map(|indices| self.dataset.batch(indices, device))
    }
}

#[cfg(test)]
mod tests {
    use obor_cpu::{Cpu, CpuDevice};

    use super::*;

    #[test]
    fn idx_round_trip() {
        let bytes = [0, 0, 8, 2, 0, 0, 0, 2, 0, 0, 0, 3, 1, 2, 3, 4, 5, 6];
        let idx = Idx::parse(&bytes).unwrap();
        assert_eq!(idx.shape, [2, 3]);
        assert_eq!(idx.data, [1, 2, 3, 4, 5, 6]);
        // Sizes are big-endian and may need more than one byte.
        let mut big = vec![0, 0, 8, 1, 0, 0, 1, 2];
        big.extend([7; 258]);
        assert_eq!(Idx::parse(&big).unwrap().shape, [258]);
    }

    #[test]
    fn idx_rejects_broken_files() {
        let broken: [&[u8]; 6] = [
            &[],
            &[0x1f, 0x8b, 8, 0],             // gzip
            &[0, 0, 13, 1, 0, 0, 0, 0],      // floats
            &[0, 0, 8, 2, 0, 0, 0, 1],       // header cut off
            &[0, 0, 8, 1, 0, 0, 0, 2, 9],    // data cut off
            &[0, 0, 8, 1, 0, 0, 0, 1, 9, 9], // data too long
        ];
        for bytes in broken {
            let error = Idx::parse(bytes).unwrap_err();
            assert!(matches!(error, Error::InvalidData { .. }), "{bytes:?}");
        }
        assert!(matches!(Idx::read("missing"), Err(Error::Io { .. })));
    }

    fn numbered(len: usize) -> Dataset {
        let features = (0..len).flat_map(|i| [i as f32, -(i as f32)]).collect();
        Dataset::new(features, (0..len).collect()).unwrap()
    }

    /// Labels in the order of one epoch. Also checks that the features still
    /// belong to their label.
    fn visit(loader: &mut DataLoader<'_>) -> Vec<Vec<usize>> {
        let batches = loader.epoch::<Cpu>(&CpuDevice).map(|batch| {
            let (x, labels) = batch.unwrap();
            let expected: Vec<f32> = labels
                .iter()
                .flat_map(|&l| [l as f32, -(l as f32)])
                .collect();
            assert_eq!(x.to_vec().unwrap(), expected);
            labels
        });
        batches.collect()
    }

    #[test]
    fn batches_cover_everything_in_order() {
        let dataset = numbered(5);
        let mut loader = DataLoader::new(&dataset, 2).unwrap();
        for _ in 0..2 {
            assert_eq!(visit(&mut loader), [vec![0, 1], vec![2, 3], vec![4]]);
        }
    }

    #[test]
    fn shuffling_depends_on_seed_and_epoch() {
        let dataset = numbered(50);
        let run = |seed| {
            let mut loader = DataLoader::new(&dataset, 8).unwrap().shuffled(seed);
            [visit(&mut loader).concat(), visit(&mut loader).concat()]
        };
        assert_eq!(run(0), run(0));
        assert_ne!(run(0), run(1));
        let [first, second] = run(0);
        assert_ne!(first, second);
        let mut sorted = second;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(Dataset::new(vec![1.0; 5], vec![0, 1]).is_err());
        assert!(Dataset::new(vec![], vec![]).is_err());
        assert!(DataLoader::new(&numbered(2), 0).is_err());
    }
}
