//! Compares losses, gradients and optimizers with PyTorch.

use obor_autograd::{Tape, Tensor};
use obor_core::{Backend, Rng};
use obor_nn::{
    Activation, Adam, Linear, Module, Optimizer, Sequential, Sgd, cross_entropy, log_softmax,
    mse_loss,
};

use crate::{Fixture, Tolerance};

fn labels(fixture: &Fixture) -> Vec<usize> {
    let labels = &fixture.get("labels").values;
    labels.iter().map(|&label| label as usize).collect()
}

/// The network of `make_model` in `tools/gen_torch_fixtures.py`.
fn model<B: Backend>(
    fixture: &Fixture,
    activation: Activation,
    device: &B::Device,
) -> Sequential<B> {
    let mut rng = Rng::new(0);
    let mut model = Sequential::new()
        .push(Linear::new(4, 5, &mut rng, device).unwrap())
        .push(activation)
        .push(Linear::new(5, 3, &mut rng, device).unwrap());
    let names: Vec<String> = model.named_params().into_iter().map(|(n, _)| n).collect();
    for (param, name) in model.params_mut().into_iter().zip(names) {
        let value = fixture.tensor(&format!("initial.{name}"), device);
        param.set_value(value).unwrap();
    }
    model
}

/// Value and gradient of each loss.
pub fn losses<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::torch();
    let labels = labels(&fixture);
    let target = Tensor::constant(fixture.tensor::<B>("target", device));
    let tape = Tape::new();
    let logits = tape.var(fixture.tensor("logits", device));
    let weighted = |dim| log_softmax(&logits, dim)?.mul(&target)?.sum();
    for (name, loss) in [
        ("cross_entropy", cross_entropy(&logits, &labels)),
        ("mse_loss", mse_loss(&logits, &target)),
        ("log_softmax0", weighted(0)),
        ("log_softmax1", weighted(1)),
    ] {
        let loss = loss.unwrap();
        fixture.check(&format!("{name}.value"), loss.raw(), tolerance);
        let grads = loss.backward().unwrap();
        let grad = grads.wrt(&logits).unwrap();
        fixture.check(&format!("{name}.grad"), grad, tolerance);
    }
}

/// Gradients of every parameter of a network.
pub fn network_gradients<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::torch();
    let x = Tensor::constant(fixture.tensor::<B>("x", device));
    for (name, activation) in [
        ("relu", Activation::Relu),
        ("tanh", Activation::Tanh),
        ("sigmoid", Activation::Sigmoid),
    ] {
        let model = model(&fixture, activation, device);
        let logits = model.forward(&Tape::new(), &x).unwrap();
        let loss = cross_entropy(&logits, &labels(&fixture)).unwrap();
        fixture.check(&format!("{name}.loss"), loss.raw(), tolerance);
        let grads = loss.backward().unwrap();
        for (param_name, param) in model.named_params() {
            let grad = grads.get(param).unwrap();
            fixture.check(&format!("{name}.grad.{param_name}"), grad, tolerance);
        }
    }
}

/// Parameters after each of five training steps.
pub fn optimizer_steps<B: Backend>(device: &B::Device, tolerance: Tolerance) {
    let fixture = Fixture::torch();
    let labels = labels(&fixture);
    let x = Tensor::constant(fixture.tensor::<B>("x", device));
    let optimizers: [(&str, Box<dyn Optimizer<B>>); 4] = [
        ("sgd", Box::new(Sgd::new(0.1))),
        ("momentum", Box::new(Sgd::new(0.1).with_momentum(0.9))),
        ("adam", Box::new(Adam::new(0.01))),
        (
            "adam_custom",
            Box::new(Adam::new(0.02).with_betas(0.8, 0.99).with_eps(1e-3)),
        ),
    ];
    for (name, mut optimizer) in optimizers {
        let mut model = model(&fixture, Activation::Tanh, device);
        for step in 1..=5 {
            let logits = model.forward(&Tape::new(), &x).unwrap();
            let grads = cross_entropy(&logits, &labels).unwrap().backward().unwrap();
            optimizer.step(model.params_mut(), &grads).unwrap();
            for (param_name, param) in model.named_params() {
                let expected = format!("{name}.step{step}.{param_name}");
                fixture.check(&expected, param.value(), tolerance);
            }
        }
    }
}
