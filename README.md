# Obor

Framework deep learning mirip PyTorch yang ditulis dari nol dalam Rust: tensor,
autograd, layer, optimizer, backend CPU, dan backend GPU. Prioritasnya hasil
yang benar, lalu kode yang mudah diikuti, baru kecepatan.

```rust
use obor::prelude::*;

fn main() -> Result<()> {
    let device = CpuDevice;
    let mut rng = Rng::new(0);
    let mut model = Sequential::<Cpu>::new()
        .push(Linear::new(2, 8, &mut rng, &device)?)
        .push(Activation::Tanh)
        .push(Linear::new(8, 1, &mut rng, &device)?);
    let mut optimizer = Adam::new(0.05);

    let x = Tensor::from_slice(&[0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2], &device)?;
    let y = Tensor::from_slice(&[0., 1., 1., 0.], &[4, 1], &device)?;

    for _ in 0..500 {
        let tape = Tape::new();
        let loss = mse_loss(&model.forward(&tape, &x)?, &y)?;
        let grads = loss.backward()?;
        optimizer.step(model.params_mut(), &grads)?;
    }

    println!("{:.3?}", model.forward(&Tape::no_grad(), &x)?.to_vec()?);
    Ok(())
}
```

Setiap langkah training memakai `Tape` baru. `backward` mengembalikan gradien
sebagai nilai tersendiri, jadi `zero_grad` tidak diperlukan.

## Menjalankan contoh

XOR:

```bash
cargo run --release -p obor --example xor
```

MNIST membutuhkan dataset. Skrip di bawah memakai `torchvision` dan mencetak
direktori yang harus diisikan ke `OBOR_MNIST_DIR`.

```bash
python tools/get_mnist.py
OBOR_MNIST_DIR=data/MNIST/raw cargo run --release -p obor --example mnist
```

Untuk GPU, aktifkan fitur `wgpu`:

```bash
OBOR_MNIST_DIR=data/MNIST/raw cargo run --release -p obor --features wgpu \
  --example mnist -- --backend gpu
```

Di PowerShell, isi variabelnya lebih dulu dengan
`$env:OBOR_MNIST_DIR = "data/MNIST/raw"`.

## Berpindah ke GPU

Tulis model secara generik terhadap `B: Backend`, lalu ganti `Cpu` dan
`CpuDevice` dengan `Gpu` dan `GpuDevice`. Kalau tidak ada GPU yang bisa dipakai,
Obor mengembalikan error dan tidak beralih ke CPU.

## Isi repositori

| Crate | Isi |
|---|---|
| `obor` | Pintu masuk untuk pengguna, `use obor::prelude::*;` |
| `obor-core` | Error, layout, trait `Backend`, `RawTensor`, `Rng` |
| `obor-autograd` | `Tape`, `Tensor`, `Param`, `Gradients` |
| `obor-nn` | Layer, loss, optimizer, pemuatan data, safetensors |
| `obor-cpu` | Backend CPU, termasuk versi sederhana sebagai acuan |
| `obor-gpu` | Backend GPU dengan CubeCL |
| `obor-testkit` | Tes yang dijalankan di semua backend |

Untuk mempelajari kodenya, mulai dari `crates/obor-core/src/layout.rs`, lanjut ke
`crates/obor-cpu/src/reference.rs`, lalu `crates/obor-autograd/src/tape.rs`.

## Batasan

Obor hanya mendukung `f32`, rank maksimum 6, turunan pertama, dan satu GPU.
Daftar masalah yang diketahui ada di [PROGRESS.md](PROGRESS.md).

## Dokumen lain

- [AGENTS.md](AGENTS.md): aturan kerja dan arsitektur
- [docs/benchmarks.md](docs/benchmarks.md): hasil pengukuran
- [docs/adr/](docs/adr/): keputusan arsitektur
