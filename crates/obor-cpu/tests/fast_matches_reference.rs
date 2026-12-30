//! Compares the optimized code with the simple one, with sizes on both sides
//! of the limits where threads and blocks come in.
#![allow(clippy::unwrap_used)]

use obor_core::{BinaryOp, Layout, RawTensor, ReduceOp, Rng, ScalarOp, UnaryOp};
use obor_cpu::{Cpu, CpuDevice, reference};
use obor_testkit::{Tolerance, assert_close};

type Raw = RawTensor<Cpu>;

fn data(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.uniform(0.1, 2.0)).collect()
}

/// Views of buffers with about 1 000 and 600 000 elements.
fn views() -> Vec<(Vec<f32>, Raw)> {
    let mut out = Vec::new();
    for shape in [[30, 4, 9], [1000, 6, 100]] {
        let values = data(shape.iter().product(), 0);
        let x = Raw::from_slice(&values, &shape, &CpuDevice).unwrap();
        let [_, b, c] = shape;
        for view in [
            Ok(x.clone()),
            x.permute(&[2, 0, 1]),
            x.transpose(1, 2),
            x.narrow(2, 1, c - 2),
            x.narrow(1, 1, b - 2),
            x.narrow(0, 1, 1).and_then(|x| x.broadcast_to(&[700, b, c])),
            x.narrow(2, 3, 1).and_then(|x| x.broadcast_to(&shape)),
        ] {
            out.push((values.clone(), view.unwrap()));
        }
    }
    out
}

#[test]
fn elementwise_results_are_identical() {
    for (data, x) in views() {
        let layout = x.layout();
        assert_eq!(x.to_vec().unwrap(), reference::contiguous(&data, layout));
        for op in UnaryOp::ALL {
            let actual = x.unary(op).unwrap().to_vec().unwrap();
            assert!(
                actual == reference::unary(op, &data, layout),
                "{op:?} {layout:?}"
            );
        }
        for op in [ScalarOp::Add, ScalarOp::Mul, ScalarOp::Pow] {
            let actual = x.scalar_op(op, 1.3).unwrap().to_vec().unwrap();
            let expected = reference::scalar(op, &data, layout, 1.3);
            assert!(actual == expected, "{op:?} {layout:?}");
        }
        // The other operand is dense, one row, one column or one number.
        let [a, b, c] = *x.shape() else { panic!() };
        for shape in [[a, b, c], [1, 1, c], [a, b, 1], [1, 1, 1]] {
            let other = self::data(shape.iter().product(), 1);
            let y = Raw::from_slice(&other, &shape, &CpuDevice).unwrap();
            let wide = Layout::contiguous(&shape).unwrap();
            let wide = wide.broadcast_to(x.shape()).unwrap();
            for op in BinaryOp::ALL {
                let expected = reference::binary(op, (&data, layout), (&other, &wide));
                let actual = x.binary(op, &y).unwrap().to_vec().unwrap();
                assert!(actual == expected, "{op:?} {layout:?} {shape:?}");
                let expected = reference::binary(op, (&other, &wide), (&data, layout));
                let actual = y.binary(op, &x).unwrap().to_vec().unwrap();
                assert!(actual == expected, "swapped {op:?} {layout:?} {shape:?}");
            }
        }
    }
}

#[test]
fn reductions_agree() {
    for (data, x) in views() {
        for dims in [&[0][..], &[1], &[2], &[0, 1], &[0, 2], &[1, 2], &[0, 1, 2]] {
            for op in [ReduceOp::Sum, ReduceOp::Max] {
                let actual = x.reduce(op, dims, false).unwrap().to_vec().unwrap();
                let expected = reference::reduce(op, &data, x.layout(), dims).unwrap();
                let what = format!("{op:?} {dims:?} {:?}", x.layout());
                assert_close(&what, &actual, &expected, Tolerance::CPU);
            }
        }
    }
}

/// Runs `check` with contiguous and with transposed inputs of many sizes.
fn matmul_cases(mut value: impl FnMut() -> f32, check: impl Fn(&str, &[f32], &[f32])) {
    let sizes = [
        (1, 1, 1),
        (3, 5, 7),
        (7, 66, 5),
        (70, 131, 33),
        (300, 1, 400),
        (1, 300, 1),
        (9, 65, 1100),
        (150, 129, 90),
    ];
    for (n, k, m) in sizes {
        let mut buffer = |len: usize| -> Vec<f32> { (0..len).map(|_| value()).collect() };
        let (a, b) = (buffer(n * k), buffer(k * m));
        for transposed in [false, true] {
            let view = |data: &[f32], rows, cols| {
                if transposed {
                    let x = Raw::from_slice(data, &[cols, rows], &CpuDevice);
                    x.and_then(|x| x.transpose(0, 1)).unwrap()
                } else {
                    Raw::from_slice(data, &[rows, cols], &CpuDevice).unwrap()
                }
            };
            let (x, y) = (view(&a, n, k), view(&b, k, m));
            let actual = x.matmul(&y).unwrap().to_vec().unwrap();
            let expected = reference::matmul((&a, x.layout()), (&b, y.layout()));
            let what = format!("[{n}, {k}] @ [{k}, {m}], transposed: {transposed}");
            check(&what, &actual, &expected);
        }
    }
}

/// Small whole numbers are added without rounding, so any difference is a bug.
#[test]
fn matmul_of_whole_numbers_is_identical() {
    let mut rng = Rng::new(3);
    matmul_cases(
        || rng.uniform(-9.0, 9.0).round(),
        |what, actual, expected| assert!(actual == expected, "{what}"),
    );
}

#[test]
fn matmul_agrees() {
    let mut rng = Rng::new(4);
    matmul_cases(
        || rng.uniform(0.0, 1.0),
        |what, actual, expected| assert_close(what, actual, expected, Tolerance::CPU),
    );
}
