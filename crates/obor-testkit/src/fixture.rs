use std::collections::HashMap;

use obor_core::{Backend, RawTensor};

use crate::{Tolerance, assert_tensor};

/// One tensor from a fixture file.
#[derive(Clone, Debug)]
pub struct Expected {
    /// Size of each dimension.
    pub shape: Vec<usize>,
    /// Elements in row-major order.
    pub values: Vec<f32>,
}

/// Named tensors computed by NumPy or PyTorch.
#[derive(Debug)]
pub struct Fixture(HashMap<String, Expected>);

impl Fixture {
    /// Results of raw operations, from `tools/gen_numpy_fixtures.py`.
    pub fn numpy() -> Self {
        Self::parse(include_str!("../fixtures/numpy.txt"))
    }

    /// Losses, gradients and training steps, from
    /// `tools/gen_torch_fixtures.py`.
    pub fn torch() -> Self {
        Self::parse(include_str!("../fixtures/torch.txt"))
    }

    /// Parses lines of the form `name | shape | values`.
    fn parse(text: &str) -> Self {
        let lines = text.lines().filter(|line| !line.starts_with('#'));
        let parse_line = |line: &str| {
            let [name, shape, values] = line.split('|').collect::<Vec<_>>()[..] else {
                panic!("bad fixture line: {line}");
            };
            let shape = shape.split_whitespace().map(|v| v.parse().unwrap());
            let values = values.split_whitespace().map(|v| v.parse().unwrap());
            let expected = Expected {
                shape: shape.collect(),
                values: values.collect(),
            };
            (name.trim().to_owned(), expected)
        };
        Self(lines.map(parse_line).collect())
    }

    /// Looks up a tensor by name.
    #[track_caller]
    pub fn get(&self, name: &str) -> &Expected {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("no fixture named {name}"))
    }

    /// Loads a tensor onto a device.
    #[track_caller]
    pub fn tensor<B: Backend>(&self, name: &str, device: &B::Device) -> RawTensor<B> {
        let Expected { shape, values } = self.get(name);
        RawTensor::from_slice(values, shape, device).unwrap()
    }

    /// Fails unless `actual` matches the tensor called `name`.
    #[track_caller]
    pub fn check<B: Backend>(&self, name: &str, actual: &RawTensor<B>, tolerance: Tolerance) {
        let Expected { shape, values } = self.get(name);
        assert_tensor(name, actual, shape, values, tolerance);
    }
}
