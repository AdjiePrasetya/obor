//! Runs the shared backend tests on the CPU.

use obor_core::{RawTensor, UnaryOp};
use obor_cpu::{Cpu, CpuDevice};
use obor_testkit::{Tolerance, gradcheck};

obor_testkit::backend_suite!(Cpu, CpuDevice, Tolerance::CPU);

/// GPUs do not guarantee this, so it is not part of the shared suite.
#[test]
fn nan_is_never_hidden() {
    let x = RawTensor::<Cpu>::from_slice(&[1.0, f32::NAN, 2.0], &[3], &CpuDevice).unwrap();
    assert!(x.unary(UnaryOp::Relu).unwrap().to_vec().unwrap()[1].is_nan());
    assert!(x.max(&[0], false).unwrap().item().unwrap().is_nan());
    assert!(x.sum(&[0], false).unwrap().item().unwrap().is_nan());
}

/// `detach` hides part of the gradient, which gradcheck has to notice.
#[test]
#[should_panic(expected = "finite differences give")]
fn gradcheck_rejects_wrong_gradients() {
    let x = RawTensor::<Cpu>::from_slice(&[1.0, 2.0], &[2], &CpuDevice).unwrap();
    gradcheck("x * detach(x)", &[x], |v| v[0].mul(&v[0].detach()));
}
