//! Tests for gradients and the tape.

use obor_autograd::{Param, Tape, Tensor};
use obor_core::{Backend, Error, RawTensor, Rng};

use crate::{Tolerance, assert_tensor, gradcheck};

/// Values with a magnitude between 0.3 and 1.5, away from the kinks at 0.
/// They are also at least 0.02 apart, so `max` has a clear winner.
fn values<B: Backend>(shape: &[usize], seed: u64, device: &B::Device) -> RawTensor<B> {
    let len: usize = shape.iter().product();
    let mut rng = Rng::new(seed);
    let mut data: Vec<f32> = (0..len)
        .map(|i| {
            let magnitude = 0.3 + 1.2 * (i as f32 + 0.5) / len as f32;
            if i % 3 == 1 { -magnitude } else { magnitude }
        })
        .collect();
    rng.shuffle(&mut data);
    RawTensor::from_slice(&data, shape, device).unwrap()
}

fn positive<B: Backend>(shape: &[usize], seed: u64, device: &B::Device) -> RawTensor<B> {
    values::<B>(shape, seed, device)
        .unary(obor_core::UnaryOp::Abs)
        .unwrap()
}

/// A plain input, a transposed one, a narrowed one and a broadcast one.
fn layouts<B: Backend>(device: &B::Device, positive_only: bool) -> Vec<(&str, RawTensor<B>)> {
    let make = |shape: &[usize]| {
        if positive_only {
            positive::<B>(shape, 1, device)
        } else {
            values::<B>(shape, 1, device)
        }
    };
    vec![
        ("plain", make(&[2, 3])),
        ("transposed", make(&[2, 3]).transpose(0, 1).unwrap()),
        ("narrowed", make(&[3, 4]).narrow(1, 1, 2).unwrap()),
        ("broadcast", make(&[2, 1]).broadcast_to(&[2, 3]).unwrap()),
        ("scalar", make(&[])),
    ]
}

/// Gradcheck for every operation with one input.
pub fn unary<B: Backend>(device: &B::Device, _: Tolerance) {
    type Op<B> = fn(&Tensor<B>) -> obor_core::Result<Tensor<B>>;
    let any: [(&str, Op<B>); 9] = [
        ("neg", |x| x.neg()),
        ("exp", |x| x.exp()),
        ("abs", |x| x.abs()),
        ("tanh", |x| x.tanh()),
        ("sigmoid", |x| x.sigmoid()),
        ("relu", |x| x.relu()),
        ("add_scalar", |x| x.add_scalar(2.0)),
        ("mul_scalar", |x| x.mul_scalar(-1.5)),
        ("pow2", |x| x.powf(2.0)),
    ];
    let positive_only: [(&str, Op<B>); 4] = [
        ("log", |x| x.log()),
        ("sqrt", |x| x.sqrt()),
        ("pow1.7", |x| x.powf(1.7)),
        ("pow-1", |x| x.powf(-1.0)),
    ];
    for (ops, only) in [(&any[..], false), (&positive_only[..], true)] {
        for (layout, x) in layouts::<B>(device, only) {
            for (name, op) in ops {
                gradcheck(&format!("{name} {layout}"), std::slice::from_ref(&x), |v| {
                    op(&v[0])
                });
            }
        }
    }
}

/// Gradcheck for every operation with two inputs, with and without
/// broadcasting.
pub fn binary<B: Backend>(device: &B::Device, _: Tolerance) {
    let a = values::<B>(&[2, 3], 2, device);
    let others = [
        ("same shape", positive::<B>(&[2, 3], 3, device)),
        ("row", positive::<B>(&[3], 4, device)),
        ("column", positive::<B>(&[2, 1], 5, device)),
        ("scalar", positive::<B>(&[], 6, device)),
        ("extra dimension", positive::<B>(&[2, 1, 3], 7, device)),
        (
            "transposed",
            positive::<B>(&[3, 2], 8, device).transpose(0, 1).unwrap(),
        ),
    ];
    for (name, b) in others {
        let pair = [a.clone(), b.clone()];
        gradcheck(&format!("add {name}"), &pair, |v| v[0].add(&v[1]));
        gradcheck(&format!("sub {name}"), &pair, |v| v[0].sub(&v[1]));
        gradcheck(&format!("mul {name}"), &pair, |v| v[0].mul(&v[1]));
        gradcheck(&format!("div {name}"), &pair, |v| v[0].div(&v[1]));
        let swapped = [b, a.clone()];
        gradcheck(&format!("sub swapped {name}"), &swapped, |v| {
            v[0].sub(&v[1])
        });

        // Shift the values so that no pair is closer than 10 steps.
        let c = a.mul_scalar(3.0).unwrap();
        let pair = [c, swapped[0].mul_scalar(0.2).unwrap()];
        gradcheck(&format!("maximum {name}"), &pair, |v| v[0].maximum(&v[1]));
    }
}

/// Gradcheck for matrix products, also when one operand is a view.
pub fn matmul<B: Backend>(device: &B::Device, _: Tolerance) {
    let a = values::<B>(&[2, 3], 9, device);
    let b = values::<B>(&[3, 4], 10, device);
    gradcheck("matmul", &[a.clone(), b.clone()], |v| v[0].matmul(&v[1]));
    let views = [b.transpose(0, 1).unwrap(), a.transpose(0, 1).unwrap()];
    gradcheck("matmul transposed", &views, |v| v[0].matmul(&v[1]));
    let views = [a.narrow(1, 1, 2).unwrap(), b.narrow(0, 0, 2).unwrap()];
    gradcheck("matmul narrowed", &views, |v| v[0].matmul(&v[1]));
}

/// Gradcheck for reductions.
pub fn reductions<B: Backend>(device: &B::Device, _: Tolerance) {
    let x = values::<B>(&[2, 3, 2], 11, device);
    // Spread the values so that the largest one stays the largest.
    let spread = x.mul_scalar(5.0).unwrap();
    let views = [
        ("plain", x.clone(), spread.clone()),
        (
            "permuted",
            x.permute(&[2, 0, 1]).unwrap(),
            spread.permute(&[2, 0, 1]).unwrap(),
        ),
    ];
    for (view, x, spread) in views {
        let x = [x];
        gradcheck(&format!("sum {view}"), &x, |v| v[0].sum());
        gradcheck(&format!("mean {view}"), &x, |v| v[0].mean());
        for dims in [&[0][..], &[1], &[0, 2]] {
            for keepdim in [false, true] {
                let what = format!("{view} {dims:?} keepdim={keepdim}");
                gradcheck(&format!("sum {what}"), &x, |v| v[0].sum_dims(dims, keepdim));
                gradcheck(&format!("max {what}"), std::slice::from_ref(&spread), |v| {
                    v[0].max_dims(dims, keepdim)
                });
            }
        }
    }
}

/// Gradcheck for operations that only change the shape.
pub fn shapes<B: Backend>(device: &B::Device, _: Tolerance) {
    let x = values::<B>(&[2, 1, 3], 12, device);
    for (layout, x) in [
        ("plain", x.clone()),
        ("view", x.permute(&[1, 0, 2]).unwrap()),
    ] {
        let x = [x];
        gradcheck(&format!("reshape {layout}"), &x, |v| v[0].reshape(&[3, 2]));
        gradcheck(&format!("permute {layout}"), &x, |v| {
            v[0].permute(&[2, 0, 1])
        });
        gradcheck(&format!("transpose {layout}"), &x, |v| v[0].transpose(0, 2));
        let mut wide = x[0].shape().to_vec();
        wide.iter_mut()
            .filter(|size| **size == 1)
            .for_each(|size| *size = 4);
        wide.insert(0, 2);
        gradcheck(&format!("broadcast {layout}"), &x, |v| {
            v[0].broadcast_to(&wide)
        });
    }
}

/// Gradients where the derivative does not exist follow the documented choice.
pub fn kinks<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let tape = Tape::<B>::new();
    let zeros = tape.var(RawTensor::full(&[2], 0.0, device).unwrap());
    for y in [zeros.relu(), zeros.abs(), zeros.powf(0.0)] {
        let grads = y.unwrap().sum().unwrap().backward().unwrap();
        assert_tensor(
            "kink",
            grads.wrt(&zeros).unwrap(),
            &[2],
            &[0.0; 2],
            tolerance,
        );
    }

    let x = tape.var(RawTensor::from_slice(&[3.0, 1.0, 3.0], &[3], device).unwrap());
    let y = tape.var(RawTensor::from_slice(&[3.0, 2.0, 0.0], &[3], device).unwrap());
    let grads = x.maximum(&y).unwrap().sum().unwrap().backward().unwrap();
    assert_tensor(
        "lhs",
        grads.wrt(&x).unwrap(),
        &[3],
        &[0.5, 0.0, 1.0],
        tolerance,
    );
    assert_tensor(
        "rhs",
        grads.wrt(&y).unwrap(),
        &[3],
        &[0.5, 1.0, 0.0],
        tolerance,
    );
    let grads = x.max_dims(&[0], false).unwrap().backward().unwrap();
    assert_tensor(
        "ties",
        grads.wrt(&x).unwrap(),
        &[3],
        &[0.5, 0.0, 0.5],
        tolerance,
    );
}

/// A tensor that is used several times receives the sum of its gradients.
pub fn reuse<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let x = values::<B>(&[2, 2], 13, device);
    gradcheck("x * x", std::slice::from_ref(&x), |v| v[0].mul(&v[0]));
    gradcheck("x @ x + tanh(x)", &[x], |v| {
        v[0].matmul(&v[0])?.add(&v[0].tanh()?)
    });

    let tape = Tape::<B>::new();
    let x = tape.var(RawTensor::scalar(3.0, device).unwrap());
    let y = x.mul(&x).unwrap();
    // y is an intermediate value that is used twice: d(y + 2y)/dx = 6x.
    let loss = y.add(&y.mul_scalar(2.0).unwrap()).unwrap();
    // Running backward twice gives the same answer, nothing accumulates.
    for _ in 0..2 {
        let grads = loss.backward().unwrap();
        assert_tensor("reuse", grads.wrt(&x).unwrap(), &[], &[18.0], tolerance);
    }
}

/// Binding a parameter twice shares one node.
pub fn shared_param<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let mut param = Param::<B>::new(RawTensor::from_slice(&[1.0, 2.0], &[2], device).unwrap());
    let unused = Param::<B>::new(RawTensor::scalar(0.0, device).unwrap());
    let tape = Tape::new();
    let (first, second) = (param.bind(&tape), param.bind(&tape));
    let _ = unused.bind(&tape);
    let grads = first
        .mul(&second)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_tensor(
        "param",
        grads.get(&param).unwrap(),
        &[2],
        &[2.0, 4.0],
        tolerance,
    );
    assert_tensor(
        "bind",
        grads.wrt(&second).unwrap(),
        &[2],
        &[2.0, 4.0],
        tolerance,
    );
    assert!(grads.get(&unused).is_none());

    let wrong = RawTensor::full(&[3], 0.0, device).unwrap();
    assert!(matches!(
        param.set_value(wrong),
        Err(Error::ShapeMismatch { .. })
    ));
    param
        .set_value(RawTensor::full(&[2], 7.0, device).unwrap())
        .unwrap();
    assert_tensor("set_value", param.value(), &[2], &[7.0; 2], tolerance);
    // The first binding decides the value on this tape.
    assert_eq!(param.bind(&tape).to_vec().unwrap(), [1.0, 2.0]);
}

/// Without a recording tape the values are the same but nothing is recorded.
pub fn no_grad<B: Backend>(device: &B::Device, _: Tolerance) {
    let param = Param::<B>::new(values(&[2, 2], 14, device));
    let run = |tape: &Tape<B>| {
        let x = param.bind(tape);
        x.matmul(&x).unwrap().tanh().unwrap().sum().unwrap()
    };
    let (with, without) = (run(&Tape::new()), run(&Tape::no_grad()));
    assert_eq!(with.item().unwrap(), without.item().unwrap());
    assert!(with.is_recorded());
    assert!(!without.is_recorded());
    assert!(matches!(without.backward(), Err(Error::NotRecorded { .. })));
}

/// Gradients stop at constants and detached tensors.
pub fn constants<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let tape = Tape::<B>::new();
    let x = tape.var(RawTensor::scalar(3.0, device).unwrap());
    let c = Tensor::constant(RawTensor::scalar(5.0, device).unwrap());
    for y in [x.mul(&c), c.mul(&x)] {
        let grads = y.unwrap().backward().unwrap();
        assert_tensor("d(cx)/dx", grads.wrt(&x).unwrap(), &[], &[5.0], tolerance);
        assert!(grads.wrt(&c).is_none());
    }
    let grads = x.mul(&x.detach()).unwrap().backward().unwrap();
    assert_tensor("detach", grads.wrt(&x).unwrap(), &[], &[3.0], tolerance);
    assert!(!x.gt(&c).unwrap().is_recorded());
}

/// Misuse of tapes and `backward`.
pub fn errors<B: Backend>(device: &B::Device, _: Tolerance) {
    let var = |tape: &Tape<B>| tape.var(values(&[2, 2], 15, device));
    let (tape1, tape2) = (Tape::new(), Tape::new());
    let (x, y) = (var(&tape1), var(&tape2));
    assert!(matches!(x.add(&y), Err(Error::TapeMismatch { op: "add" })));
    assert!(matches!(x.matmul(&y), Err(Error::TapeMismatch { .. })));
    assert!(matches!(x.backward(), Err(Error::InvalidShape { .. })));

    // Node numbers are only meaningful on their own tape.
    let grads = x.sum().unwrap().backward().unwrap();
    assert!(grads.wrt(&x).is_some());
    assert!(grads.wrt(&y).is_none());

    let z = tape1.var(values(&[3], 16, device));
    assert!(matches!(x.add(&z), Err(Error::ShapeMismatch { .. })));
    assert!(matches!(x.matmul(&z), Err(Error::ShapeMismatch { .. })));
    assert!(matches!(x.permute(&[0, 5]), Err(Error::InvalidDim { .. })));
    assert!(matches!(
        x.sum_dims(&[2], true),
        Err(Error::InvalidDim { .. })
    ));
    assert!(matches!(
        x.max_dims(&[0, 0], true),
        Err(Error::InvalidDim { .. })
    ));
    assert!(matches!(x.reshape(&[3]), Err(Error::InvalidShape { .. })));
}
