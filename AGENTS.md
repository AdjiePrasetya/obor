# AGENTS.md: Obor

Panduan untuk agen AI (dan manusia) yang mengerjakan repositori ini. Baca seluruhnya sebelum mengubah kode.

## 1. Tentang proyek

**Obor** adalah framework deep learning mirip PyTorch yang ditulis dari nol dalam Rust: tensor, autograd, layer, optimizer, backend CPU, dan backend GPU.

Prioritas, dari yang tertinggi:

1. **Benar.** Hasil numerik dan gradien harus tepat.
2. **Mudah dipahami.** Kode bisa diikuti orang yang sedang belajar cara kerja framework.
3. **Cepat.** Optimasi dilakukan setelah ada tes dan benchmark.

### Dalam cakupan

- Tensor `f32`, eager execution, rank maksimum 6
- Reverse-mode autograd berbasis tape, turunan pertama saja
- MLP, loss umum, SGD, Adam
- CPU multithread dan satu GPU

### Di luar cakupan sampai tahap 6 selesai

Jangan kerjakan ini tanpa permintaan eksplisit: CNN, RNN, transformer, tipe data selain `f32`, turunan kedua, multi-GPU, training terdistribusi, graph compiler, kuantisasi, binding Python, impor ONNX.

## 2. Cara bekerja

1. Baca `PROGRESS.md` untuk mengetahui tahap aktif. Kalau belum ada, mulai dari tahap 0 dan buat file itu.
2. Kerjakan **hanya tahap aktif**, dalam potongan kecil yang masing-masing lolos semua pemeriksaan.
3. Untuk setiap operasi baru: tulis tes, implementasikan forward, implementasikan backward, lalu jalankan gradcheck.
4. Jalankan pemeriksaan di bagian 3.
5. Perbarui `PROGRESS.md`: apa yang selesai, apa berikutnya, dan masalah yang diketahui.
6. Pindah tahap hanya setelah semua kriteria selesai tahap itu terbukti dengan menjalankan perintahnya.

Tanyakan dulu ke pemilik proyek sebelum:

- mengubah trait `Backend`, `Module`, atau `Optimizer` setelah tahap 3 selesai
- menambah dependensi di luar daftar bagian 5
- menambah fitur di luar cakupan
- `git push`, membuat rilis, atau `cargo publish`

Untuk detail kecil yang mudah diubah, pilih opsi paling sederhana dan catat di `PROGRESS.md`.

## 3. Perintah

Semua harus lolos sebelum pekerjaan disebut selesai:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

Perintah lain (tersedia setelah tahapnya dikerjakan):

```bash
cargo run --release -p obor --example xor                    # tahap 3
OBOR_MNIST_DIR=/path/ke/mnist \
  cargo run --release -p obor --example mnist                # tahap 4
cargo bench -p obor-cpu                                      # tahap 5
cargo test -p obor-gpu --features wgpu                       # tahap 6
cargo run --release -p obor --features wgpu \
  --example mnist -- --backend gpu                           # tahap 6
```

Tes dan benchmark GPU butuh perangkat GPU. Kalau tidak tersedia, laporkan "tidak diuji", jangan "lolos".

## 4. Struktur repositori

```text
obor/
├── AGENTS.md
├── PROGRESS.md
├── Cargo.toml              # workspace, lint, dan versi dependensi
├── crates/
│   ├── obor-core/          # Error, Layout, trait Backend, RawTensor, Rng
│   ├── obor-cpu/           # backend CPU, termasuk modul `reference`
│   ├── obor-gpu/           # backend GPU (tahap 6)
│   ├── obor-autograd/      # Tape, Tensor, Param, Gradients
│   ├── obor-nn/            # Module, layer, loss, init, optimizer
│   ├── obor-testkit/       # tes bersama lintas backend, publish = false
│   └── obor/               # facade: re-export, feature flag, examples/
├── docs/adr/               # catatan keputusan arsitektur
└── tools/                  # skrip Python untuk fixture dan dataset
```

Arah dependensi:

```text
obor-core      ← obor-cpu, obor-gpu, obor-autograd
obor-autograd  ← obor-nn
semua          ← obor (obor-gpu bersifat opsional)
```

Aturan:

- `obor-autograd` dan `obor-nn` **tidak boleh** bergantung pada backend konkret, kecuali `obor-cpu` di `[dev-dependencies]`.
- Backend tidak tahu apa pun tentang autograd.
- `obor-testkit` hanya dipakai sebagai `[dev-dependencies]`.
- Pengguna akhir cukup menulis `use obor::prelude::*;`.

## 5. Teknologi

- Rust stable, edition 2024. Tulis `rust-version` di workspace dan naikkan hanya bila perlu.
- Semua versi dependensi ada di `[workspace.dependencies]`. `Cargo.lock` di-commit.
- Tambahkan crate dengan `cargo add`, jangan menebak nomor versi dari ingatan.

| Crate | Dipakai untuk | Mulai tahap |
|---|---|---|
| `thiserror` | tipe error | 1 |
| `proptest` | property test (dev) | 1 |
| `rand`, `rand_chacha` | angka acak yang bisa diulang | 1 |
| `safetensors` | simpan dan muat bobot | 4 |
| `rayon` | multithreading | 5 |
| `criterion` | benchmark (dev) | 5 |
| `matrixmultiply` | pembanding benchmark saja (dev) | 5 |
| `cubecl` | kernel GPU | 6 |

Jangan memakai `ndarray`, `tch`, `burn`, atau `candle` sebagai dependensi. Tujuan proyek ini adalah membangun bagian itu sendiri.

API CubeCL sering berubah antarversi. Sebelum menulis kernel, baca dokumentasi di docs.rs untuk **versi yang tertulis di `Cargo.lock`**.

## 6. Arsitektur

Ada tiga lapisan:

```text
Tensor<B>      obor-autograd   dilihat pengguna, mencatat operasi ke Tape
RawTensor<B>   obor-core       storage + layout, tanpa gradien
B::Storage     backend         buffer mentah di CPU atau GPU
```

### 6.1 Layout

```rust
pub struct Layout {
    shape: Vec<usize>,
    strides: Vec<usize>, // dalam jumlah elemen, bukan byte
    offset: usize,
}
```

- Urutan default row-major. Stride `0` berarti dimensi hasil broadcast.
- `permute`, `transpose`, `narrow`, dan `broadcast_to` tidak menyalin data.
- `reshape` tidak menyalin kalau layout contiguous. Selain itu, salin dulu lewat `Backend::contiguous`.
- Skalar adalah rank 0 dengan shape `[]` dan satu elemen.
- Dimensi berukuran 0 ditolak dengan `Error::InvalidShape`.
- Broadcasting mengikuti aturan NumPy: sejajarkan dari dimensi paling kanan.
- Perkalian ukuran memakai `checked_mul` agar overflow menjadi error.

### 6.2 Trait Backend

Trait ini sengaja kecil. Operasi yang bisa disusun dari operasi lain tidak masuk ke sini.

```rust
pub struct View<'a, B: Backend> {
    pub storage: &'a B::Storage,
    pub layout: &'a Layout,
}

pub trait Backend: Sized + Clone + Debug + 'static {
    type Device: Clone + Debug + PartialEq + Default;
    /// `clone` wajib O(1), misalnya `Arc` atau handle GPU.
    type Storage: Clone + Debug;

    const NAME: &'static str;

    fn from_slice(data: &[f32], device: &Self::Device) -> Result<Self::Storage>;
    fn full(len: usize, value: f32, device: &Self::Device) -> Result<Self::Storage>;
    fn to_vec(storage: &Self::Storage) -> Result<Vec<f32>>;
    fn device(storage: &Self::Storage) -> Self::Device;
    /// Menunggu semua pekerjaan di perangkat selesai.
    fn sync(device: &Self::Device) -> Result<()>;

    fn contiguous(x: View<'_, Self>) -> Result<Self::Storage>;
    fn unary(op: UnaryOp, x: View<'_, Self>) -> Result<Self::Storage>;
    fn scalar(op: ScalarOp, x: View<'_, Self>, rhs: f32) -> Result<Self::Storage>;
    fn binary(op: BinaryOp, lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<Self::Storage>;
    fn reduce(op: ReduceOp, x: View<'_, Self>, dims: &[usize]) -> Result<Self::Storage>;
    fn matmul(lhs: View<'_, Self>, rhs: View<'_, Self>) -> Result<Self::Storage>;
}
```

Kontrak:

- `RawTensor` memvalidasi shape, dimensi, dan perangkat, serta melakukan broadcast **sebelum** memanggil backend. Karena itu `lhs` dan `rhs` pada `binary` selalu punya shape sama.
- Input boleh tidak contiguous. Backend wajib menghormati stride dan offset.
- Output selalu buffer baru yang contiguous, row-major, dengan offset 0.
- `reduce` mempertahankan dimensi sebagai ukuran 1. Penghapusan dimensi dilakukan `RawTensor`.
- `matmul` di backend menerima matriks 2D. Batched matmul ditambahkan belakangan kalau diperlukan.
- Backend tidak pernah mengubah storage input.

Operasi primitif:

| Enum | Anggota |
|---|---|
| `UnaryOp` | `Neg`, `Exp`, `Log`, `Sqrt`, `Abs`, `Tanh`, `Sigmoid`, `Relu` |
| `ScalarOp` | `Add`, `Mul`, `Pow` |
| `BinaryOp` | `Add`, `Sub`, `Mul`, `Div`, `Max`, `Gt`, `Eq` |
| `ReduceOp` | `Sum`, `Max` |

`Gt` dan `Eq` menghasilkan mask `f32` berisi `0.0` atau `1.0`, dan tidak punya gradien.

### 6.3 Autograd

```rust
pub struct Tape<B: Backend> { /* Option<Rc<RefCell<TapeInner<B>>>> */ }

impl<B: Backend> Tape<B> {
    pub fn new() -> Self;
    pub fn no_grad() -> Self; // tidak mencatat apa pun
}

pub struct Tensor<B: Backend> {
    raw: RawTensor<B>,
    node: Option<(Rc<RefCell<TapeInner<B>>>, NodeId)>,
}

type BackwardFn<B> =
    Box<dyn Fn(&RawTensor<B>, &[bool]) -> Result<Vec<Option<RawTensor<B>>>>>;
```

- Tape adalah `Vec<Node>`, dan `NodeId` adalah indeksnya. Urutan pencatatan sudah topologis, jadi `backward` cukup berjalan mundur.
- Buat tape baru untuk setiap langkah training.
- `BackwardFn` menerima gradien output dan daftar parent mana yang butuh gradien. Jangan hitung gradien yang tidak dibutuhkan.
- Node menyimpan `RawTensor`, **tidak pernah** `Tensor`. Menyimpan `Tensor` menciptakan siklus `Rc` dan kebocoran memori.
- Jangan menahan `borrow_mut()` saat memanggil backend atau `BackwardFn`.
- Tensor yang dipakai beberapa kali: gradiennya **dijumlahkan**, bukan ditimpa.
- `Param::bind(&tape)` untuk parameter yang sama di tape yang sama harus mengembalikan node yang sama, agar bobot bersama benar.
- Mencampur tensor dari dua tape menghasilkan `Error::TapeMismatch`.
- `backward()` hanya untuk tensor skalar. Hasilnya `Gradients<B>`, bukan state di dalam parameter, sehingga `zero_grad` tidak diperlukan.
- Tidak ada operasi in-place pada `Tensor`.

### 6.4 Module dan Optimizer

```rust
pub trait Module<B: Backend> {
    fn forward(&self, tape: &Tape<B>, x: &Tensor<B>) -> Result<Tensor<B>>;
    fn named_params(&self) -> Vec<(String, &Param<B>)>; // contoh nama: "l1.weight"
    fn params_mut(&mut self) -> Vec<&mut Param<B>>;
}

pub trait Optimizer<B: Backend> {
    fn step(&mut self, params: Vec<&mut Param<B>>, grads: &Gradients<B>) -> Result<()>;
}
```

- `named_params` dan `params_mut` wajib memakai urutan yang sama.
- State optimizer disimpan per `ParamId`.
- Kode model harus generik terhadap `B`, supaya bisa pindah dari CPU ke GPU tanpa diubah.

### 6.5 Bentuk API yang dituju

```rust
let tape = Tape::new();
let pred = model.forward(&tape, &x)?;
let loss = pred.sub(&y)?.powf(2.0)?.mean()?;
let grads = loss.backward()?;
opt.step(model.params_mut(), &grads)?;

// Inferensi
let out = model.forward(&Tape::no_grad(), &x)?;
```

## 7. Aturan numerik

### Gradien

`g` adalah gradien output, `y` adalah hasil forward.

| Operasi | Gradien |
|---|---|
| `a + b` | `g`, `g` |
| `a - b` | `g`, `-g` |
| `a * b` | `g*b`, `g*a` |
| `a / b` | `g/b`, `-g*a/b²` |
| `a @ b` | `g @ bᵀ`, `aᵀ @ g` |
| `exp(x)` | `g*y` |
| `log(x)` | `g/x` |
| `sqrt(x)` | `g/(2y)` |
| `tanh(x)` | `g*(1-y²)` |
| `sigmoid(x)` | `g*y*(1-y)` |
| `relu(x)` | `g*(x>0)` |
| `abs(x)` | `g*sign(x)` |
| `x^p` | `g*p*x^(p-1)` |
| `sum(x)` | broadcast `g` ke shape `x` |
| `reshape`, `permute` | operasi kebalikannya |
| `broadcast_to` | jumlahkan kembali ke shape asal |

- Setiap operasi biner harus mengembalikan gradien ke shape asal lewat `sum_to`. Ini sumber bug paling umum.
- Di titik yang tidak terdiferensialkan: `relu'(0) = 0`, `abs'(0) = 0`. Gradien `max` dibagi rata di antara nilai yang seri.

### Stabilitas

- `log_softmax(x)` dihitung sebagai `z - log(sum(exp(z)))` dengan `z = x - max(x)`. Nilai `max` diperlakukan sebagai konstanta.
- `cross_entropy` menerima **logits** dan label `&[usize]`, memakai `log_softmax`, lalu mengambil rata-rata batch. Label di luar rentang menghasilkan error.
- Jangan pernah menghitung `log(softmax(x))` secara langsung.
- Jangan menambahkan epsilon diam-diam untuk menutupi `NaN`. Cari penyebabnya.

### Inisialisasi dan optimizer

- `Linear`: bobot berukuran `[in, out]`, `y = x @ W + b`. Bobot dan bias diambil dari `U(-1/√in, 1/√in)`.
- PyTorch menyimpan bobot sebagai `[out, in]`, jadi transpose saat membandingkan.
- SGD momentum: `v = μv + g`, lalu `p = p - lr*v`, dengan `v` awal nol.
- Adam: `m = β₁m + (1-β₁)g`, `v = β₂v + (1-β₂)g²`, lalu `p = p - lr * m̂ / (√v̂ + ε)`. Bias correction wajib, dan `t` mulai dari 1. Default `β₁=0.9`, `β₂=0.999`, `ε=1e-8`.
- Semua keacakan melewati `Rng` dengan seed eksplisit. Tidak ada RNG global.

## 8. Tahapan

### Tahap 0: Fondasi

- [ ] Workspace, lint, `.gitignore`, `README.md`, `PROGRESS.md`
- [ ] CI menjalankan semua pemeriksaan bagian 3 di Linux

**Selesai kalau:** workspace kosong lolos semua pemeriksaan.

### Tahap 1: Tensor

- [ ] `Error`, `Layout`, broadcasting, `Backend`, `RawTensor`, `Rng`
- [ ] Backend CPU versi sederhana, tanpa thread dan tanpa SIMD
- [ ] Semua primitif di bagian 6.2
- [ ] Operasi view: `reshape`, `permute`, `transpose`, `narrow`, `broadcast_to`
- [ ] Fixture dari NumPy

**Selesai kalau:** hasil cocok dengan fixture, termasuk input yang ditranspose, di-`narrow`, dan di-broadcast.

### Tahap 2: Autograd

- [ ] `Tape`, `Tensor`, `Param`, `Gradients`
- [ ] Backward untuk semua primitif yang terdiferensialkan
- [ ] `gradcheck` di `obor-testkit`

**Selesai kalau:** setiap operasi lolos gradcheck, dan ada tes untuk tensor yang dipakai dua kali, parameter bersama, `no_grad`, serta `TapeMismatch`.

### Tahap 3: Layer dan optimizer

- [ ] `Module`, `Linear`, `Sequential`, aktivasi
- [ ] `mse_loss`, `log_softmax`, `cross_entropy`
- [ ] `Sgd` dengan momentum, `Adam`
- [ ] `examples/xor.rs`

**Selesai kalau:** MLP 2-8-1 dengan `tanh` dan Adam (`lr = 0.05`, 500 langkah) mencapai MSE di bawah `1e-2` untuk seed 0 sampai 4.

### Tahap 4: Validasi

- [ ] Pembaca format IDX, `DataLoader` dengan shuffle berbasis seed
- [ ] `examples/mnist.rs`: MLP 784-128-10, ReLU, Adam `lr = 1e-3`, batch 64
- [ ] Fixture dari PyTorch untuk loss, gradien, dan beberapa langkah optimizer
- [ ] Simpan dan muat bobot dengan safetensors

**Selesai kalau:** akurasi **data uji** MNIST di atas 97% dalam maksimal 10 epoch, dan model yang dimuat ulang memberi output identik.

Dataset tidak di-commit. Sediakan `tools/get_mnist.py` memakai `torchvision`. Kalau `OBOR_MNIST_DIR` tidak diisi, contoh berhenti dengan pesan yang jelas.

### Tahap 5: CPU cepat

- [ ] Pindahkan implementasi lama ke modul `obor-cpu::reference`. Jangan dihapus, karena menjadi acuan tes
- [ ] Benchmark dasar **sebelum** optimasi, catat di `docs/benchmarks.md`
- [ ] Jalur cepat untuk input contiguous
- [ ] `matmul` dengan urutan loop ramah cache, blocking, lalu `rayon`
- [ ] SIMD eksplisit hanya kalau autovectorization terbukti kurang

**Selesai kalau:** `matmul` 512×512 minimal 5× lebih cepat dari `reference` di mesin dengan 4 core atau lebih, hasilnya sama dalam toleransi, dan operasi kecil tidak melambat lebih dari 10%.

Beri ambang ukuran sebelum memakai thread. Tensor kecil lebih cepat di satu thread.

### Tahap 6: GPU

- [ ] ADR yang mencatat versi CubeCL dan runtime yang dipilih
- [ ] `obor-gpu` dengan runtime `wgpu`. `cuda` sebagai feature opsional
- [ ] Semua metode `Backend`, `matmul` sederhana dulu lalu versi blok
- [ ] Rangkaian tes `obor-testkit` yang sama dengan CPU
- [ ] `examples/mnist.rs` menerima `--backend cpu|gpu`

**Selesai kalau:** semua tes bersama lolos di GPU, dan MNIST mencapai akurasi di atas 97% **tanpa mengubah kode model**.

Perhatikan:

- `to_vec` dan `item` memaksa sinkronisasi. Jangan panggil di setiap langkah training.
- Panggil `sync` sebelum menghentikan timer benchmark. Tanpa itu, yang terukur hanya waktu pengiriman perintah.
- Pakai ulang buffer. Alokasi per operasi mahal.
- Periksa batas perangkat, seperti ukuran buffer dan workgroup, dan kembalikan error yang jelas.
- GPU bisa kalah dari CPU untuk model kecil. Itu wajar, laporkan apa adanya.

## 9. Pengujian

| Jenis | Isi |
|---|---|
| Unit test | layout, broadcasting, kasus error |
| Property test | broadcast, reshape bolak-balik, stride acak |
| Fixture | hasil NumPy dan PyTorch, dibuat skrip di `tools/` dan di-commit |
| Gradcheck | semua operasi yang terdiferensialkan |
| Lintas backend | `obor-testkit` dijalankan untuk setiap backend |
| End-to-end | XOR di `cargo test`, MNIST dijalankan manual |

### Gradcheck

Beda hingga terpusat: `(f(x+h) - f(x-h)) / 2h`.

- Gunakan `h = 1e-2`. Pada `f32`, `h` yang lebih kecil justru memperbesar galat pembulatan.
- Lolos kalau `|a-n| <= 1e-3` **atau** `|a-n| / max(|a|, |n|) <= 1e-2`.
- Pakai input kecil dengan seed tetap, dan skala nilai di sekitar 1.
- Jauhkan input dari titik patah `relu`, `abs`, dan `max`, minimal `10h`.
- Uji input dengan broadcast dan input yang tidak contiguous.
- Ubah output menjadi skalar dengan bobot acak, bukan `sum` biasa. `sum` bisa menyembunyikan gradien yang tertukar.

### Toleransi

| Perbandingan | Relatif | Absolut |
|---|---|---|
| CPU dengan fixture | `1e-5` | `1e-6` |
| CPU cepat dengan `reference` | `1e-5` | `1e-6` |
| GPU dengan CPU | `1e-4` | `1e-5` |

Jangan melonggarkan toleransi supaya tes lolos. Kalau memang perlu, jelaskan alasan numeriknya di komentar.

## 10. Gaya kode

- Nama dan komentar API dalam bahasa Inggris. Diskusi, `PROGRESS.md`, dan ADR dalam bahasa Indonesia.
- Fungsi publik yang bisa gagal mengembalikan `Result`. Pesan error menyebut nama operasi dan shape yang terlibat.
- Jangan memakai `unwrap`, `expect`, atau `panic!` di kode library. Di tes dan contoh boleh.
- Setiap item publik punya dokumentasi, dan operasi utama punya contoh.
- Jangan mengimplementasikan `std::ops` (`+`, `*`) sebelum diputuskan lewat ADR, karena operator tidak bisa mengembalikan error dengan nyaman.
- Hindari makro kalau fungsi atau generic sudah cukup.
- Hindari abstraksi untuk kebutuhan yang belum ada.

Lint di `Cargo.toml` workspace:

```toml
[workspace.lints.rust]
unsafe_code = "deny"
missing_docs = "warn"

[workspace.lints.clippy]
unwrap_used = "deny"
expect_used = "deny"
panic = "deny"
```

Setiap crate menulis `[lints] workspace = true`. Untuk tes, buat `clippy.toml`:

```toml
allow-unwrap-in-tests = true
allow-expect-in-tests = true
allow-panic-in-tests = true
```

File di `examples/` dan `tests/` boleh memakai `#![allow(...)]` seperlunya.

### Unsafe

`unsafe` hanya boleh di modul SIMD `obor-cpu` dan pemanggilan kernel `obor-gpu`, dengan syarat:

1. ada `#[allow(unsafe_code)]` pada modul itu saja,
2. setiap blok punya komentar `// SAFETY:` yang menjelaskan invariannya,
3. ada benchmark yang menunjukkan manfaatnya, kecuali API-nya memang mewajibkan `unsafe`,
4. ada versi aman untuk dibandingkan di tes.

## 11. Performa

- Ukur dulu, baru optimasi. Sertakan angka sebelum dan sesudah.
- Benchmark selalu memakai `--release`, dan catat CPU, GPU, jumlah thread, serta versi Rust.
- Jangan menulis angka performa yang tidak benar-benar dijalankan.
- Optimasi yang membuat kode jauh lebih rumit tanpa manfaat jelas harus dibatalkan.

## 12. Git dan dokumentasi

- Format commit: `feat(autograd): add backward for matmul`. Tipe yang dipakai: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`.
- Satu commit berisi satu perubahan logis dan lolos semua pemeriksaan.
- Jangan commit dataset, bobot model, atau folder `target/`.
- Keputusan arsitektur dicatat di `docs/adr/NNNN-judul.md`: konteks, keputusan, dan konsekuensi.

Format `PROGRESS.md`:

```markdown
# Progress

Tahap aktif: 1 (Tensor)

## Selesai
- [x] Layout dan broadcasting

## Berikutnya
- [ ] reduce di backend CPU

## Masalah yang diketahui
- (kosong)

## Keputusan kecil
- 2026-12-24: dimensi berukuran 0 ditolak
```

## 13. Larangan

- Menghapus, melewati, atau melemahkan tes agar lolos.
- Meninggalkan `todo!()` atau implementasi palsu tanpa mencatatnya di `PROGRESS.md`.
- Mengaku sudah menguji sesuatu yang tidak dijalankan.
- Menyalin kode dari PyTorch, Burn, Candle, atau proyek lain. Membaca dokumentasi dan paper boleh.
- Mengerjakan beberapa tahap sekaligus.
- Memindahkan perhitungan GPU ke CPU secara diam-diam. Kembalikan error.

## 14. Definisi selesai

Sebuah perubahan selesai kalau:

- [ ] semua perintah wajib di bagian 3 lolos
- [ ] operasi baru punya tes nilai, tes error shape, dan gradcheck
- [ ] operasi baru berjalan di semua backend yang sudah ada
- [ ] API publik terdokumentasi
- [ ] `PROGRESS.md` diperbarui
- [ ] laporan akhir menyebut apa yang diuji, apa yang tidak, dan batasan yang tersisa
