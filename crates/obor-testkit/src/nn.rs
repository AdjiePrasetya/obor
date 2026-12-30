//! Tests for layers, losses and optimizers.

use obor_autograd::{Param, Tape, Tensor};
use obor_core::{Backend, Error, RawTensor, Rng};
use obor_nn::{
    Activation, Adam, Linear, Module, Optimizer, Sequential, Sgd, cross_entropy, log_softmax,
    mse_loss,
};

use crate::{Tolerance, assert_close, assert_tensor, gradcheck};

fn mlp<B: Backend>(sizes: [usize; 3], seed: u64, device: &B::Device) -> Sequential<B> {
    let mut rng = Rng::new(seed);
    Sequential::new()
        .push(Linear::new(sizes[0], sizes[1], &mut rng, device).unwrap())
        .push(Activation::Tanh)
        .push(Linear::new(sizes[1], sizes[2], &mut rng, device).unwrap())
}

/// Initial values, names and output shape of a model.
pub fn modules<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let layer = Linear::<B>::new(16, 500, &mut Rng::new(0), device).unwrap();
    for (_, param) in layer.named_params() {
        let values = param.value().to_vec().unwrap();
        assert!(values.iter().all(|v| v.abs() <= 0.25));
        assert!(values.iter().any(|v| v.abs() > 0.24));
    }
    assert!(Linear::<B>::new(0, 2, &mut Rng::new(0), device).is_err());

    let mut model = mlp::<B>([3, 4, 2], 0, device);
    let named: Vec<(String, Vec<usize>)> = model
        .named_params()
        .iter()
        .map(|(name, param)| (name.clone(), param.value().shape().to_vec()))
        .collect();
    let expected = [
        ("0.weight", vec![3, 4]),
        ("0.bias", vec![4]),
        ("2.weight", vec![4, 2]),
        ("2.bias", vec![2]),
    ];
    assert_eq!(
        named,
        expected.map(|(name, shape)| (name.to_owned(), shape))
    );
    let ids: Vec<_> = model.named_params().iter().map(|(_, p)| p.id()).collect();
    let ids_mut: Vec<_> = model.params_mut().iter().map(|p| p.id()).collect();
    assert_eq!(ids, ids_mut);

    // Compare with x @ W + b computed by hand.
    let mut layer = Linear::<B>::new(2, 1, &mut Rng::new(0), device).unwrap();
    for (param, values) in layer
        .params_mut()
        .into_iter()
        .zip([&[2.0, 3.0][..], &[0.5]])
    {
        let shape = param.value().shape().to_vec();
        param
            .set_value(RawTensor::from_slice(values, &shape, device).unwrap())
            .unwrap();
    }
    let x = Tensor::from_slice(&[1.0, 1.0, 0.0, 2.0], &[2, 2], device).unwrap();
    let y = layer.forward(&Tape::no_grad(), &x).unwrap();
    assert_tensor("linear", y.raw(), &[2, 1], &[5.5, 6.5], tolerance);
    let wrong = Tensor::from_slice(&[1.0; 3], &[1, 3], device).unwrap();
    assert!(layer.forward(&Tape::no_grad(), &wrong).is_err());
}

/// Gradcheck for the losses and activation modules.
pub fn loss_gradients<B: Backend>(device: &B::Device, _: Tolerance) {
    let mut rng = Rng::new(1);
    let mut make =
        |shape: &[usize]| RawTensor::<B>::uniform(shape, -1.5, 1.5, &mut rng, device).unwrap();
    let (x, y) = (make(&[3, 4]), make(&[3, 4]));
    gradcheck("mse_loss", &[x.clone(), y], |v| mse_loss(&v[0], &v[1]));
    let x = [x];
    gradcheck("log_softmax 0", &x, |v| log_softmax(&v[0], 0));
    gradcheck("log_softmax 1", &x, |v| log_softmax(&v[0], 1));
    gradcheck("cross_entropy", &x, |v| cross_entropy(&v[0], &[3, 0, 3]));

    let model = mlp::<B>([4, 5, 2], 2, device);
    gradcheck("mlp", &x, |v| {
        cross_entropy(&model.forward(&Tape::no_grad(), &v[0])?, &[0, 1, 1])
    });
}

/// Huge logits must not overflow, and bad labels are errors.
pub fn loss_edge_cases<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let tape = Tape::<B>::new();
    let logits = [1000.0, 0.0, -1000.0, -1000.0, -1000.0, -1000.0];
    let logits = tape.var(RawTensor::from_slice(&logits, &[2, 3], device).unwrap());
    let third = -(3.0f32.ln());
    let expected = [0.0, -1000.0, -2000.0, third, third, third];
    let y = log_softmax(&logits, 1).unwrap();
    assert_tensor("log_softmax", y.raw(), &[2, 3], &expected, tolerance);
    let loss = cross_entropy(&logits, &[1, 2]).unwrap();
    let expected = (1000.0 - third) / 2.0;
    assert_close("loss", &[loss.item().unwrap()], &[expected], tolerance);
    let grads = loss
        .backward()
        .unwrap()
        .wrt(&logits)
        .unwrap()
        .to_vec()
        .unwrap();
    assert!(grads.iter().all(|g| g.is_finite()));

    assert!(matches!(
        cross_entropy(&logits, &[0, 3]),
        Err(Error::InvalidArgument { .. })
    ));
    assert!(matches!(
        cross_entropy(&logits, &[0]),
        Err(Error::ShapeMismatch { .. })
    ));
    let flat = logits.reshape(&[6]).unwrap();
    assert!(matches!(
        cross_entropy(&flat, &[0]),
        Err(Error::InvalidShape { .. })
    ));
    assert!(matches!(
        mse_loss(&logits, &flat),
        Err(Error::ShapeMismatch { .. })
    ));
}

/// Two steps on `f(p) = 3p`, whose gradient is always 3, against values
/// worked out by hand.
pub fn optimizers<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let run = |optimizer: &mut dyn Optimizer<B>| -> Vec<f32> {
        let mut param = Param::new(RawTensor::scalar(1.0, device).unwrap());
        let mut untouched = Param::new(RawTensor::scalar(9.0, device).unwrap());
        let mut history = Vec::new();
        for _ in 0..2 {
            let tape = Tape::new();
            let loss = param.bind(&tape).mul_scalar(3.0).unwrap();
            let grads = loss.backward().unwrap();
            optimizer
                .step(vec![&mut param, &mut untouched], &grads)
                .unwrap();
            history.push(param.value().item().unwrap());
        }
        assert_eq!(untouched.value().item().unwrap(), 9.0);
        history
    };
    let sgd = run(&mut Sgd::new(0.1));
    assert_close("sgd", &sgd, &[0.7, 0.4], tolerance);
    // Velocities are 3 and 0.5 * 3 + 3 = 4.5.
    let momentum = run(&mut Sgd::new(0.1).with_momentum(0.5));
    assert_close("momentum", &momentum, &[0.7, 0.25], tolerance);
    // With a constant gradient and bias correction, every step has size lr.
    let adam = run(&mut Adam::new(0.1));
    assert_close("adam", &adam, &[0.9, 0.8], tolerance);
}

/// Trains a 2-8-1 network on XOR for several seeds.
pub fn xor<B: Backend>(device: &B::Device, _: Tolerance) {
    let x = Tensor::from_slice(&[0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2], device).unwrap();
    let y = Tensor::from_slice(&[0., 1., 1., 0.], &[4, 1], device).unwrap();
    for seed in 0..5 {
        let mut model = mlp::<B>([2, 8, 1], seed, device);
        let mut optimizer = Adam::new(0.05);
        for _ in 0..500 {
            let tape = Tape::new();
            let loss = mse_loss(&model.forward(&tape, &x).unwrap(), &y).unwrap();
            let grads = loss.backward().unwrap();
            optimizer.step(model.params_mut(), &grads).unwrap();
        }
        let output = model.forward(&Tape::no_grad(), &x).unwrap();
        let mse = mse_loss(&output, &y).unwrap().item().unwrap();
        assert!(mse < 1e-2, "seed {seed}: mse is {mse}");
    }
}
