# Progress

Tahap aktif: tidak ada. Tahap 0 sampai 6 selesai.

## Selesai
- [x] Tahap 0: workspace, lint, `.gitignore`, `README.md`, CI
- [x] Tahap 0: CI pertama kali berjalan di GitHub (Linux) pada 2026-12-30, keempat pemeriksaan lolos
- [x] Tahap 1: `Error`, `Layout`, broadcasting, `Backend`, `RawTensor`, `Rng`
- [x] Tahap 1: backend CPU sederhana dengan semua primitif dan operasi view
- [x] Tahap 1: fixture NumPy (`tools/gen_numpy_fixtures.py`) dan tes bersama di `obor-testkit`
- [x] Tahap 1, perbaikan 2026-12-26: ukuran ekstrem menghasilkan `Error::InvalidShape`, tidak lagi panic; `DeviceMismatch` diuji lewat backend tiruan di `obor-core/tests`
- [x] Tahap 2: `Tape`, `Tensor`, `Param`, `Gradients`, backward semua primitif
- [x] Tahap 2: `gradcheck` di `obor-testkit`, dijalankan untuk setiap operasi
- [x] Tahap 3: `Module`, `Linear`, `Sequential`, aktivasi, loss, `Sgd`, `Adam`
- [x] Tahap 3: XOR mencapai MSE di bawah 1e-2 untuk seed 0 sampai 4 (diuji di `cargo test`)
- [x] Tahap 4: pembaca IDX, `Dataset`, `DataLoader`, simpan dan muat bobot dengan safetensors
- [x] Tahap 4: fixture PyTorch untuk loss, gradien jaringan, dan lima langkah tiap optimizer
- [x] Tahap 4: MNIST mencapai 97,43% di data uji setelah 5 epoch (seed 0, CPU), output model yang dimuat ulang identik
- [x] Tahap 5: benchmark dasar, jalur cepat per elemen dan reduksi, `matmul` dengan blocking dan `rayon`
- [x] Tahap 5: `matmul` 512x512 142 kali lebih cepat dari `reference`, operasi kecil tidak melambat (`docs/benchmarks.md`)
- [x] Tahap 6: ADR 0001, `obor-gpu` dengan runtime `wgpu`, semua metode `Backend`
- [x] Tahap 6: seluruh tes bersama lolos di RTX 5060 Laptop, ditambah tes perbandingan dengan CPU
- [x] Tahap 6: MNIST di GPU mencapai 97,98% dalam 10 epoch dengan kode model yang sama

## Berikutnya
- [ ] Menunggu arahan pemilik proyek. Cakupan baru perlu persetujuan (AGENTS.md bagian 2).

## Masalah yang diketahui
- Ukuran yang sah tetapi melebihi RAM yang tersedia masih menghentikan program di CPU, karena alokasi `Vec` tidak mengembalikan error.
- `Tensor::narrow` belum ada. `RawTensor::narrow` ada, tetapi gradiennya butuh operasi padding yang belum menjadi primitif.
- Reduksi di CPU hanya memakai satu thread.
- Fitur `cuda` belum bisa dikompilasi di mesin pengembangan dan tidak diuji (lihat ADR 0001).
- Tes GPU baru dijalankan di satu perangkat (NVIDIA, Windows). Intel, AMD, dan Metal tidak diuji.
- CI hanya memeriksa backend GPU sampai tahap kompilasi dan lint, karena runner tidak punya GPU.
- Di GPU, perilaku `NaN` dan tak hingga tidak dijamin oleh WebGPU. Tes `NaN` hanya ada di CPU.

## Keputusan kecil
- 2026-12-24: `rust-version` diisi 1.95, batas bawah yang diminta CubeCL.
- 2026-12-24: fixture memakai teks polos (`nama | shape | nilai`) agar tidak perlu dependensi JSON.
- 2026-12-24: `reduce` tipe `Sum` mengakumulasi dalam `f64` di CPU, jadi hasilnya tidak bergantung pada urutan penjumlahan.
- 2026-12-24: di CPU, `relu` dan `max` meneruskan `NaN` supaya kesalahan numerik tidak tersembunyi.
- 2026-12-24: tes bersama dijalankan lewat satu makro (`backend_suite!`) supaya tiap tes punya nama sendiri di setiap backend.
- 2026-12-24: `Tensor::sum()` dan `mean()` menghasilkan skalar. Versi per dimensi bernama `sum_dims` dan `max_dims`.
- 2026-12-24: gradien `x^0` adalah nol di semua titik, karena rumus umum menghasilkan `NaN` di `x = 0`.
- 2026-12-24: `Param::bind` kedua pada tape yang sama memakai nilai dari `bind` pertama.
- 2026-12-24: hyperparameter optimizer bertipe `f64`, karena `1 - 0.999` dalam `f32` sudah meleset di digit kelima.
- 2026-12-24: `mse_loss` menolak shape yang berbeda alih-alih melakukan broadcast.
- 2026-12-24: optimizer melewati parameter yang tidak punya gradien.
- 2026-12-24: pembacaan data ada di `obor_nn::data`, karena struktur repositori tidak menyediakan crate tersendiri.
- 2026-12-24: `load_params` memeriksa semua tensor sebelum mengubah model, jadi file yang salah tidak meninggalkan model setengah termuat.
- 2026-12-24: arti setiap operasi per elemen hanya ditulis di `obor_cpu::reference`. Jalur cepat memakai fungsi yang sama, jadi hasilnya identik bit demi bit.
- 2026-12-24: benchmark memakai `unsafe` untuk memanggil `matrixmultiply`, karena crate pembanding itu hanya punya API `unsafe`.
- 2026-12-24: `GpuDevice::Wgpu` menolak perender perangkat lunak dan mengembalikan error kalau tidak ada GPU.
- 2026-12-24: di GPU, pangkat 0, 1, dan 2 ditangani khusus karena `pow` di GPU dihitung lewat logaritma.
- 2026-12-26: jumlah elemen dibatasi `isize::MAX` byte, batas terbesar buffer Rust. Batas ini juga berlaku untuk view hasil broadcast.
