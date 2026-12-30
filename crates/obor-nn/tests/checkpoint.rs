//! Saving and loading parameters.
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use obor_autograd::{Tape, Tensor};
use obor_core::{Error, Rng};
use obor_cpu::{Cpu, CpuDevice};
use obor_nn::{Activation, Linear, Module, Sequential, load_params, save_params};

fn model(hidden: usize, seed: u64) -> Sequential<Cpu> {
    let mut rng = Rng::new(seed);
    Sequential::new()
        .push(Linear::new(3, hidden, &mut rng, &CpuDevice).unwrap())
        .push(Activation::Relu)
        .push(Linear::new(hidden, 2, &mut rng, &CpuDevice).unwrap())
}

fn output(model: &Sequential<Cpu>) -> Vec<f32> {
    let x = Tensor::from_slice(&[0.3, -1.0, 2.0], &[1, 3], &CpuDevice).unwrap();
    let y = model.forward(&Tape::no_grad(), &x).unwrap();
    y.to_vec().unwrap()
}

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

#[test]
fn a_loaded_model_gives_identical_output() {
    let path = path("round_trip.safetensors");
    let (original, mut other) = (model(4, 0), model(4, 1));
    assert_ne!(output(&original), output(&other));
    save_params(&original, &path).unwrap();
    load_params(&mut other, &path).unwrap();
    assert_eq!(output(&original), output(&other));
}

#[test]
fn a_file_that_does_not_fit_changes_nothing() {
    let path = path("mismatch.safetensors");
    save_params(&model(5, 0), &path).unwrap();
    let mut smaller = model(4, 1);
    let before = output(&smaller);
    let error = load_params(&mut smaller, &path).unwrap_err();
    assert!(error.to_string().contains("0.weight"), "{error}");
    assert_eq!(output(&smaller), before);

    // The file has more tensors than this model.
    let mut first_layer =
        Sequential::<Cpu>::new().push(Linear::new(3, 5, &mut Rng::new(0), &CpuDevice).unwrap());
    let error = load_params(&mut first_layer, &path).unwrap_err();
    assert!(matches!(error, Error::InvalidData { .. }));
}

#[test]
fn broken_or_missing_files_are_errors() {
    let path = path("broken.safetensors");
    std::fs::write(&path, b"not a safetensors file").unwrap();
    let mut model = model(4, 0);
    assert!(matches!(
        load_params(&mut model, &path),
        Err(Error::InvalidData { .. })
    ));
    assert!(matches!(
        load_params(&mut model, "missing.safetensors"),
        Err(Error::Io { .. })
    ));
}
