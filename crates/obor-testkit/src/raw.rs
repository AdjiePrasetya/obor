//! Tests for [`RawTensor`] and the [`Backend`] below it.

use obor_core::{Backend, BinaryOp, Error, RawTensor, ReduceOp, Result, Rng, ScalarOp, UnaryOp};

use crate::{Fixture, Tolerance, assert_tensor};

const VIEWS: [&str; 4] = ["plain", "transposed", "narrowed", "broadcast"];

/// Builds the same views as `VIEWS` in `tools/gen_numpy_fixtures.py`.
fn view<B: Backend>(name: &str, x: &RawTensor<B>) -> RawTensor<B> {
    match name {
        "plain" => Ok(x.clone()),
        "transposed" => x.transpose(0, 1),
        "narrowed" => x.narrow(0, 1, 2).and_then(|x| x.narrow(1, 2, 3)),
        "broadcast" => x.narrow(1, 0, 1).and_then(|x| x.broadcast_to(&[3, 4, 5])),
        _ => panic!("unknown view {name}"),
    }
    .unwrap()
}

fn counting<B: Backend>(shape: &[usize], device: &B::Device) -> RawTensor<B> {
    let len: usize = shape.iter().product();
    let data: Vec<f32> = (0..len).map(|v| v as f32).collect();
    RawTensor::from_slice(&data, shape, device).unwrap()
}

/// Creating tensors and reading them back.
pub fn creation<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let x = counting::<B>(&[2, 3], device);
    assert_tensor(
        "counting",
        &x,
        &[2, 3],
        &[0., 1., 2., 3., 4., 5.],
        tolerance,
    );
    let full = RawTensor::<B>::full(&[3], 2.5, device).unwrap();
    assert_tensor("full", &full, &[3], &[2.5; 3], tolerance);
    let scalar = RawTensor::<B>::scalar(-4.0, device).unwrap();
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.item().unwrap(), -4.0);
    assert_eq!(scalar.device(), *device);
    B::sync(device).unwrap();

    let random = |seed| {
        let mut rng = Rng::new(seed);
        let x = RawTensor::<B>::uniform(&[10], -1.0, 1.0, &mut rng, device).unwrap();
        x.to_vec().unwrap()
    };
    assert_eq!(random(3), random(3));
    assert_ne!(random(3), random(4));
}

/// Shapes that cannot be created.
pub fn creation_errors<B: Backend>(device: &B::Device, _: Tolerance) {
    let is_invalid = |result: Result<RawTensor<B>>| {
        assert!(matches!(result, Err(Error::InvalidShape { .. })));
    };
    is_invalid(RawTensor::from_slice(&[1.0, 2.0], &[3], device));
    is_invalid(RawTensor::from_slice(&[], &[0], device));
    is_invalid(RawTensor::full(&[1; 7], 0.0, device));
    is_invalid(RawTensor::full(&[usize::MAX, 2], 0.0, device));
    // The number of elements fits in `usize`, but the number of bytes does not.
    for len in [usize::MAX, usize::MAX / 4, isize::MAX as usize / 4 + 1] {
        is_invalid(RawTensor::full(&[len], 0.0, device));
        is_invalid(RawTensor::uniform(
            &[len],
            0.0,
            1.0,
            &mut Rng::new(0),
            device,
        ));
        is_invalid(RawTensor::scalar(0.0, device).and_then(|x| x.broadcast_to(&[len])));
    }
    assert!(counting::<B>(&[2], device).item().is_err());
}

/// View operations with bad arguments.
pub fn view_errors<B: Backend>(device: &B::Device, _: Tolerance) {
    let x = counting::<B>(&[2, 3], device);
    assert!(matches!(x.reshape(&[4]), Err(Error::InvalidShape { .. })));
    assert!(matches!(x.permute(&[0, 0]), Err(Error::InvalidDim { .. })));
    assert!(matches!(x.transpose(0, 2), Err(Error::InvalidDim { .. })));
    assert!(matches!(x.narrow(1, 2, 2), Err(Error::InvalidShape { .. })));
    assert!(matches!(
        x.broadcast_to(&[3, 3]),
        Err(Error::ShapeMismatch { .. })
    ));
}

/// Computations whose shapes do not fit. The message names the operation.
pub fn operation_errors<B: Backend>(device: &B::Device, _: Tolerance) {
    let x = counting::<B>(&[2, 3], device);
    let y = counting::<B>(&[2, 2], device);
    for op in BinaryOp::ALL {
        let error = x.binary(op, &y).unwrap_err();
        assert!(matches!(error, Error::ShapeMismatch { .. }));
        let expected = format!("{}: incompatible shapes [2, 3] and [2, 2]", op.name());
        assert_eq!(error.to_string(), expected);
    }
    for rhs in [&y, &counting(&[3], device), &x] {
        assert!(matches!(x.matmul(rhs), Err(Error::ShapeMismatch { .. })));
    }
    // Both operands are small views, but the product would not fit in memory.
    let half = usize::BITS / 2;
    for size in [1 << (half - 1), 1 << half] {
        let column = RawTensor::<B>::scalar(1.0, device)
            .and_then(|x| x.broadcast_to(&[size, 1]))
            .unwrap();
        let row = column.transpose(0, 1).unwrap();
        assert!(matches!(
            column.matmul(&row),
            Err(Error::InvalidShape { op: "matmul", .. })
        ));
    }
    for op in [ReduceOp::Sum, ReduceOp::Max] {
        for dims in [vec![2], vec![0, 0]] {
            assert!(matches!(
                x.reduce(op, &dims, false),
                Err(Error::InvalidDim { .. })
            ));
        }
    }
    assert!(matches!(x.sum_to(&[2]), Err(Error::ShapeMismatch { .. })));
}

/// Reading views, and reshaping one that is not contiguous.
pub fn views<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::numpy();
    let x = fixture.tensor::<B>("signed", device);
    for name in VIEWS {
        let viewed = view(name, &x);
        fixture.check(&format!("contiguous.{name}"), &viewed, tolerance);
        fixture.check(
            &format!("contiguous.{name}"),
            &viewed.contiguous().unwrap(),
            tolerance,
        );
    }
    let x = counting::<B>(&[2, 3], device).transpose(0, 1).unwrap();
    let flat = x.reshape(&[6]).unwrap();
    assert_tensor("reshape", &flat, &[6], &[0., 3., 1., 4., 2., 5.], tolerance);
}

/// Every unary operation on every view.
pub fn unary<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::numpy();
    for op in UnaryOp::ALL {
        let input = match op {
            UnaryOp::Log | UnaryOp::Sqrt => "positive",
            _ => "signed",
        };
        let x = fixture.tensor::<B>(input, device);
        for name in VIEWS {
            let y = view(name, &x).unary(op).unwrap();
            fixture.check(&format!("{}.{name}", op.name()), &y, tolerance);
        }
    }
}

/// Every operation with a number on every view.
pub fn scalar<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::numpy();
    let cases = [
        ("add_scalar", "signed", ScalarOp::Add, 1.5),
        ("mul_scalar", "signed", ScalarOp::Mul, -2.5),
        ("pow2", "signed", ScalarOp::Pow, 2.0),
        ("pow3", "signed", ScalarOp::Pow, 3.0),
        ("pow-1", "other", ScalarOp::Pow, -1.0),
        ("pow1.7", "positive", ScalarOp::Pow, 1.7),
    ];
    for (case, input, op, rhs) in cases {
        let x = fixture.tensor::<B>(input, device);
        for name in VIEWS {
            let y = view(name, &x).scalar_op(op, rhs).unwrap();
            fixture.check(&format!("{case}.{name}"), &y, tolerance);
        }
    }
    // Zero to a power is where implementations tend to differ.
    let zero = RawTensor::<B>::scalar(0.0, device).unwrap();
    for (exponent, expected) in [(0.0, 1.0), (1.0, 0.0), (2.0, 0.0), (0.5, 0.0)] {
        assert_eq!(zero.powf(exponent).unwrap().item().unwrap(), expected);
    }
}

/// Inputs far away from 0, where a careless formula overflows.
pub fn large_inputs<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let x = RawTensor::<B>::from_slice(&[-200.0, -90.0, 90.0, 200.0], &[4], device).unwrap();
    for (op, expected) in [
        (UnaryOp::Tanh, [-1.0, -1.0, 1.0, 1.0]),
        (UnaryOp::Sigmoid, [0.0, 0.0, 1.0, 1.0]),
        (UnaryOp::Relu, [0.0, 0.0, 90.0, 200.0]),
    ] {
        let y = x.unary(op).unwrap();
        assert_tensor(op.name(), &y, &[4], &expected, tolerance);
    }
    let x = RawTensor::<B>::from_slice(&[1e-30, 1e30], &[2], device).unwrap();
    let y = x.unary(UnaryOp::Log).unwrap();
    assert_tensor("log", &y, &[2], &[-69.077_55, 69.077_55], tolerance);
    let y = x.unary(UnaryOp::Sqrt).unwrap();
    assert_tensor("sqrt", &y, &[2], &[1e-15, 1e15], tolerance);
}

/// Every binary operation on every view.
pub fn binary<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::numpy();
    let lhs = fixture.tensor::<B>("signed", device);
    let rhs = fixture.tensor::<B>("other", device);
    for op in BinaryOp::ALL {
        for name in VIEWS {
            let y = view(name, &lhs).binary(op, &view(name, &rhs)).unwrap();
            fixture.check(&format!("{}.{name}", op.name()), &y, tolerance);
        }
    }
}

/// Binary operations between `[4, 1, 3]` and `[2, 1]`.
pub fn broadcasting<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::numpy();
    let a = fixture.tensor::<B>("broadcast.a", device);
    let b = fixture.tensor::<B>("broadcast.b", device);
    for op in BinaryOp::ALL {
        let y = a.binary(op, &b).unwrap();
        fixture.check(&format!("broadcast.{}", op.name()), &y, tolerance);
    }
}

/// Reductions over every combination of dimensions of three views.
pub fn reduce<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::numpy();
    let x = fixture.tensor::<B>("reduce.x", device);
    let narrowed = x.narrow(1, 1, 2).unwrap().narrow(2, 1, 3).unwrap();
    let views = [
        ("plain", x.clone()),
        ("permuted", x.permute(&[2, 0, 1]).unwrap()),
        ("narrowed", narrowed),
    ];
    let all_dims: [&[usize]; 7] = [&[0], &[1], &[2], &[0, 1], &[0, 2], &[1, 2], &[0, 1, 2]];
    for (view, x) in &views {
        for dims in all_dims {
            let key: String = dims.iter().map(ToString::to_string).collect();
            for op in [ReduceOp::Sum, ReduceOp::Max] {
                let name = format!("{}.{view}.{key}", op.name());
                let reduced = x.reduce(op, dims, false).unwrap();
                fixture.check(&name, &reduced, tolerance);

                let kept = x.reduce(op, dims, true).unwrap();
                let mut shape = x.shape().to_vec();
                dims.iter().for_each(|&d| shape[d] = 1);
                assert_eq!(kept.shape(), shape);
                assert_eq!(kept.to_vec().unwrap(), reduced.to_vec().unwrap());
            }
        }
    }
    // The order of the dimensions does not matter, and no dimensions is a no-op.
    let swapped = x.sum(&[2, 0], false).unwrap();
    fixture.check("sum.plain.02", &swapped, tolerance);
    assert_eq!(x.sum(&[], false).unwrap().shape(), x.shape());
}

/// `sum_to` reverses `broadcast_to`.
pub fn sum_to<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let x = counting::<B>(&[2, 1, 3], device);
    let wide = x.broadcast_to(&[4, 2, 5, 3]).unwrap();
    let back = wide.sum_to(&[2, 1, 3]).unwrap();
    let expected = [0., 20., 40., 60., 80., 100.];
    assert_tensor("sum_to", &back, &[2, 1, 3], &expected, tolerance);
    let scalar = x.sum_to(&[]).unwrap();
    assert_tensor("sum_to scalar", &scalar, &[], &[15.0], tolerance);
}

/// Matrix products with operands that are not contiguous.
pub fn matmul<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::numpy();
    let a = fixture.tensor::<B>("matmul.a", device);
    let b = fixture.tensor::<B>("matmul.b", device);
    let check = |name: &str, lhs: Result<RawTensor<B>>, rhs: Result<RawTensor<B>>| {
        let product = lhs.unwrap().matmul(&rhs.unwrap()).unwrap();
        fixture.check(&format!("matmul.{name}"), &product, tolerance);
    };
    check("plain", Ok(a.clone()), Ok(b.clone()));
    check("transposed", b.transpose(0, 1), a.transpose(0, 1));
    check(
        "narrowed",
        a.narrow(0, 1, 3).and_then(|a| a.narrow(1, 2, 3)),
        b.narrow(0, 3, 3).and_then(|b| b.narrow(1, 1, 2)),
    );
    check(
        "broadcast",
        a.narrow(0, 0, 1).and_then(|a| a.broadcast_to(&[3, 7])),
        Ok(b.clone()),
    );
}

/// Applies random chains of view operations and checks that every kind of
/// operation gives the same answer as on a plain copy of the view.
pub fn random_views<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let mut rng = Rng::new(11);
    let mut below = |n: usize| (rng.uniform(0.0, n as f32) as usize).min(n - 1);
    for round in 0..40 {
        let shape: Vec<usize> = (0..=below(4)).map(|_| 1 + below(5)).collect();
        let len: usize = shape.iter().product();
        let data: Vec<f32> = (0..len).map(|v| (v as f32 * 0.7).sin() + 1.5).collect();
        let mut x = RawTensor::<B>::from_slice(&data, &shape, device).unwrap();
        for _ in 0..4 {
            let (d0, d1) = (below(x.shape().len()), below(x.shape().len()));
            x = match below(3) {
                0 => x.transpose(d0, d1).unwrap(),
                1 => {
                    let start = below(x.shape()[d0]);
                    let len = 1 + below(x.shape()[d0] - start);
                    x.narrow(d0, start, len).unwrap()
                }
                _ if x.shape()[d0] == 1 => {
                    let mut wide = x.shape().to_vec();
                    wide[d0] = 3;
                    x.broadcast_to(&wide).unwrap()
                }
                _ => x,
            };
        }

        // `Offsets` is tested on its own, so use it to build the plain copy.
        let values: Vec<f32> = x.layout().offsets().map(|i| data[i]).collect();
        let plain = RawTensor::<B>::from_slice(&values, x.shape(), device).unwrap();
        let what = format!("round {round}, {:?}", x.layout());
        assert_tensor(&what, &x, plain.shape(), &values, tolerance);

        let dims = [below(x.shape().len())];
        let same = |what: &str, f: &dyn Fn(&RawTensor<B>) -> Result<RawTensor<B>>| {
            let (actual, expected) = (f(&x).unwrap(), f(&plain).unwrap());
            let expected_values = expected.to_vec().unwrap();
            let what = format!("{what}, {:?}", x.layout());
            assert_tensor(
                &what,
                &actual,
                expected.shape(),
                &expected_values,
                tolerance,
            );
        };
        same("exp", &|x| x.unary(UnaryOp::Exp));
        same("add_scalar", &|x| x.add_scalar(1.0));
        same("mul", &|x| x.mul(&plain));
        same("sub", &|x| plain.sub(x));
        same("sum", &|x| x.sum(&dims, true));
        same("max", &|x| x.max(&dims, false));
    }
}

/// Operations never write to the buffers they read from.
pub fn inputs_are_unchanged<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let x = counting::<B>(&[2, 2], device);
    let _ = x.unary(UnaryOp::Exp).unwrap();
    let _ = x.add(&x).unwrap();
    let _ = x.add_scalar(1.0).unwrap();
    let _ = x.sum(&[0], false).unwrap();
    let _ = x.matmul(&x).unwrap();
    assert_tensor("input", &x, &[2, 2], &[0., 1., 2., 3.], tolerance);
}
