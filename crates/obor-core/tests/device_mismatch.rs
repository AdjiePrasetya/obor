//! The real CPU backend has a single device, so this test brings its own backend.
#![allow(clippy::unwrap_used, reason = "tests may panic")]

use obor_core::{Backend, BinaryOp, Error, RawTensor, ReduceOp, Result, ScalarOp, UnaryOp, View};

/// A backend with numbered devices that cannot compute anything.
#[derive(Clone, Debug)]
struct Numbered;

/// Shows that a call got past the checks in `RawTensor`.
fn reached<T>() -> Result<T> {
    Err(Error::Backend {
        backend: Numbered::NAME,
        message: "reached".into(),
    })
}

impl Backend for Numbered {
    type Device = u8;
    /// Only remembers the device.
    type Storage = u8;

    const NAME: &'static str = "numbered";

    fn from_slice(_: &[f32], device: &u8) -> Result<u8> {
        Ok(*device)
    }
    fn full(_: usize, _: f32, device: &u8) -> Result<u8> {
        Ok(*device)
    }
    fn to_vec(_: &u8) -> Result<Vec<f32>> {
        reached()
    }
    fn device(storage: &u8) -> u8 {
        *storage
    }
    fn sync(_: &u8) -> Result<()> {
        Ok(())
    }
    fn contiguous(_: View<'_, Self>) -> Result<u8> {
        reached()
    }
    fn unary(_: UnaryOp, _: View<'_, Self>) -> Result<u8> {
        reached()
    }
    fn scalar(_: ScalarOp, _: View<'_, Self>, _: f32) -> Result<u8> {
        reached()
    }
    fn binary(_: BinaryOp, _: View<'_, Self>, _: View<'_, Self>) -> Result<u8> {
        reached()
    }
    fn reduce(_: ReduceOp, _: View<'_, Self>, _: &[usize]) -> Result<u8> {
        reached()
    }
    fn matmul(_: View<'_, Self>, _: View<'_, Self>) -> Result<u8> {
        reached()
    }
}

fn square(device: u8) -> RawTensor<Numbered> {
    RawTensor::full(&[2, 2], 0.0, &device).unwrap()
}

#[test]
fn operands_on_different_devices_are_rejected() {
    let (x, y) = (square(0), square(1));
    let row = RawTensor::full(&[2], 0.0, &1).unwrap();
    let check = |name: &str, result: Result<RawTensor<Numbered>>| {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::DeviceMismatch { .. }), "{error}");
        let expected = format!("{name}: tensors are on different devices, 0 and 1");
        assert_eq!(error.to_string(), expected);
    };
    for op in BinaryOp::ALL {
        check(op.name(), x.binary(op, &y));
        check(op.name(), x.binary(op, &row));
    }
    check("matmul", x.matmul(&y));
}

#[test]
fn operands_on_the_same_device_reach_the_backend() {
    let (x, y) = (square(1), square(1));
    for op in BinaryOp::ALL {
        assert!(matches!(x.binary(op, &y), Err(Error::Backend { .. })));
    }
    assert!(matches!(x.matmul(&y), Err(Error::Backend { .. })));
}
