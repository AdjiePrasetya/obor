//! Teaches a small network the XOR function.
//!
//! Run with `cargo run --release -p obor --example xor`.

use obor::prelude::*;

fn train(seed: u64) -> Result<(f32, Vec<f32>)> {
    let device = CpuDevice;
    let x = Tensor::from_slice(&[0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2], &device)?;
    let y = Tensor::from_slice(&[0., 1., 1., 0.], &[4, 1], &device)?;

    let mut rng = Rng::new(seed);
    let mut model = Sequential::<Cpu>::new()
        .push(Linear::new(2, 8, &mut rng, &device)?)
        .push(Activation::Tanh)
        .push(Linear::new(8, 1, &mut rng, &device)?);
    let mut optimizer = Adam::new(0.05);

    for _ in 0..500 {
        let tape = Tape::new();
        let loss = mse_loss(&model.forward(&tape, &x)?, &y)?;
        let grads = loss.backward()?;
        optimizer.step(model.params_mut(), &grads)?;
    }

    let output = model.forward(&Tape::no_grad(), &x)?;
    Ok((mse_loss(&output, &y)?.item()?, output.to_vec()?))
}

fn main() -> Result<()> {
    for seed in 0..5 {
        let (mse, output) = train(seed)?;
        println!("seed {seed}: mse {mse:.2e}, output {output:.3?}");
    }
    Ok(())
}
