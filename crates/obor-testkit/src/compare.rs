use obor_core::{Backend, RawTensor};

/// How far two results may be apart. Meeting either limit is enough.
#[derive(Clone, Copy, Debug)]
pub struct Tolerance {
    /// Allowed difference as a fraction of the larger magnitude.
    pub relative: f32,
    /// Allowed difference regardless of magnitude.
    pub absolute: f32,
}

impl Tolerance {
    /// For the CPU against fixtures, and fast CPU code against the reference.
    pub const CPU: Self = Self {
        relative: 1e-5,
        absolute: 1e-6,
    };
    /// For the GPU against the CPU.
    pub const GPU: Self = Self {
        relative: 1e-4,
        absolute: 1e-5,
    };

    fn accepts(self, actual: f32, expected: f32) -> bool {
        if !actual.is_finite() || !expected.is_finite() {
            return actual == expected;
        }
        let difference = (actual - expected).abs();
        difference <= self.absolute
            || difference <= self.relative * actual.abs().max(expected.abs())
    }
}

/// Fails unless all numbers agree within the tolerance.
#[track_caller]
pub fn assert_close(what: &str, actual: &[f32], expected: &[f32], tolerance: Tolerance) {
    assert_eq!(actual.len(), expected.len(), "{what}: number of elements");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            tolerance.accepts(a, e),
            "{what}: element {i} is {a}, expected {e}"
        );
    }
}

/// Fails unless the tensor has the expected shape and values.
#[track_caller]
pub fn assert_tensor<B: Backend>(
    what: &str,
    actual: &RawTensor<B>,
    shape: &[usize],
    values: &[f32],
    tolerance: Tolerance,
) {
    assert_eq!(actual.shape(), shape, "{what}: shape");
    assert_close(what, &actual.to_vec().unwrap(), values, tolerance);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_rejects_what_it_should() {
        let t = Tolerance::CPU;
        assert!(t.accepts(1.0, 1.000_005));
        assert!(!t.accepts(1.0, 1.000_05));
        assert!(t.accepts(0.0, 5e-7));
        assert!(!t.accepts(0.0, 5e-6));
        assert!(t.accepts(f32::INFINITY, f32::INFINITY));
        assert!(!t.accepts(f32::NAN, f32::NAN));
        assert!(!t.accepts(f32::INFINITY, 1.0));
    }
}
