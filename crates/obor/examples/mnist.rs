//! Trains a small network to recognize handwritten digits.
//!
//! Download the data with `python tools/get_mnist.py`, then run
//!
//! ```text
//! OBOR_MNIST_DIR=data/MNIST/raw cargo run --release -p obor --example mnist
//! ```
//!
//! Options:
//!
//! - `--epochs <number>` (default 10)
//! - `--backend cpu|gpu` (default cpu; gpu needs `--features wgpu` or `cuda`)

use std::{path::PathBuf, process::ExitCode, time::Instant};

use obor::prelude::*;

/// A 784-128-10 network. It does not know which backend it runs on.
fn build_model<B: Backend>(rng: &mut Rng, device: &B::Device) -> Result<Sequential<B>> {
    Ok(Sequential::new()
        .push(Linear::new(784, 128, rng, device)?)
        .push(Activation::Relu)
        .push(Linear::new(128, 10, rng, device)?))
}

/// Output of the model for a whole dataset, one row of scores per sample.
fn predict<B: Backend>(
    model: &impl Module<B>,
    data: &Dataset,
    device: &B::Device,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let (mut scores, mut labels) = (Vec::new(), Vec::new());
    for batch in DataLoader::new(data, 1000)?.epoch(device) {
        let (x, batch_labels) = batch?;
        scores.extend(model.forward(&Tape::no_grad(), &x)?.to_vec()?);
        labels.extend(batch_labels);
    }
    Ok((scores, labels))
}

/// Fraction of rows whose highest score belongs to the correct class.
fn accuracy((scores, labels): &(Vec<f32>, Vec<usize>)) -> f64 {
    let rows = scores.chunks_exact(scores.len() / labels.len());
    let correct = rows.zip(labels).filter(|(row, label)| {
        let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
        best.is_some_and(|(class, _)| class == **label)
    });
    correct.count() as f64 / labels.len() as f64
}

fn train<B: Backend>(
    train: &Dataset,
    test: &Dataset,
    epochs: usize,
    device: &B::Device,
) -> Result<()> {
    let mut rng = Rng::new(0);
    let mut model = build_model::<B>(&mut rng, device)?;
    let mut optimizer = Adam::new(1e-3);
    let mut loader = DataLoader::new(train, 64)?.shuffled(0);

    println!("backend {}, device {device:?}", B::NAME);
    for epoch in 1..=epochs {
        let start = Instant::now();
        for batch in loader.epoch(device) {
            let (x, labels) = batch?;
            let tape = Tape::new();
            let loss = cross_entropy(&model.forward(&tape, &x)?, &labels)?;
            let grads = loss.backward()?;
            optimizer.step(model.params_mut(), &grads)?;
        }
        B::sync(device)?;
        let seconds = start.elapsed().as_secs_f64();
        let accuracy = 100.0 * accuracy(&predict(&model, test, device)?);
        println!("epoch {epoch}: test accuracy {accuracy:.2}%, training took {seconds:.1} s");
    }

    // Save the weights, load them into a new model and compare the outputs.
    let path = std::env::temp_dir().join("obor-mnist.safetensors");
    save_params(&model, &path)?;
    let mut loaded = build_model::<B>(&mut Rng::new(1), device)?;
    load_params(&mut loaded, &path)?;
    let identical = predict(&model, test, device)? == predict(&loaded, test, device)?;
    println!(
        "saved to {}, reloaded output identical: {identical}",
        path.display()
    );
    Ok(())
}

struct Options {
    epochs: usize,
    gpu: bool,
}

fn parse_options() -> std::result::Result<Options, String> {
    let mut options = Options {
        epochs: 10,
        gpu: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(name) = args.next() {
        let value = args.next().ok_or(format!("{name} needs a value"))?;
        match name.as_str() {
            "--epochs" => {
                options.epochs = value
                    .parse()
                    .map_err(|_| format!("--epochs needs a number, not {value}"))?;
            }
            "--backend" => {
                options.gpu = match value.as_str() {
                    "cpu" => false,
                    "gpu" => true,
                    _ => return Err(format!("--backend must be cpu or gpu, not {value}")),
                };
            }
            _ => return Err(format!("unknown option {name}")),
        }
    }
    Ok(options)
}

fn run() -> std::result::Result<(), String> {
    let options = parse_options()?;
    if options.gpu && !cfg!(any(feature = "wgpu", feature = "cuda")) {
        return Err("--backend gpu needs `--features wgpu` or `--features cuda`".into());
    }
    let dir = std::env::var_os("OBOR_MNIST_DIR")
        .map(PathBuf::from)
        .ok_or(
            "set OBOR_MNIST_DIR to the directory with the uncompressed MNIST files; \
         `python tools/get_mnist.py` downloads them and prints the directory",
        )?;
    let load = |name: &str| {
        Dataset::from_idx(
            dir.join(format!("{name}-images-idx3-ubyte")),
            dir.join(format!("{name}-labels-idx1-ubyte")),
        )
    };
    let result = load("train").and_then(|training| {
        let test = load("t10k")?;
        #[cfg(any(feature = "wgpu", feature = "cuda"))]
        if options.gpu {
            return train::<Gpu>(&training, &test, options.epochs, &GpuDevice::default());
        }
        train::<Cpu>(&training, &test, options.epochs, &CpuDevice)
    });
    result.map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
