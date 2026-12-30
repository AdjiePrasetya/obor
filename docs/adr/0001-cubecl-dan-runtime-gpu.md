# 0001: CubeCL 0.11.4 dengan runtime wgpu

Status: diterima, 2026-12-24

## Konteks

Tahap 6 membutuhkan backend GPU yang kernelnya ditulis dalam Rust. API CubeCL
sering berubah antarversi. Saat keputusan ini dibuat, versi stabil terbarunya
0.11.4 dan sudah ada prarilis 0.12.0-pre.4.

Mulai 0.11, satu tipe `cubecl::Device` mewakili semua runtime dan `Client`
tidak lagi generik terhadap runtime. Kernel menerima slice (`&[f32]`) atau
`Tensor<f32>`, yang membawa shape dan stride.

## Keputusan

- Memakai CubeCL 0.11.4, versi stabil terbaru.
- Runtime utama `wgpu`. Fitur `cuda` tersedia sebagai pilihan.
- Hanya ada satu tipe backend, `Gpu`. Runtime dipilih lewat nilai `GpuDevice`.
- `cubecl` menjadi dependensi wajib `obor-gpu`, tetapi tanpa runtime. Dengan
  begitu, `cargo clippy --workspace` ikut memeriksa kernel di mesin tanpa GPU.
  Di crate `obor`, `obor-gpu` tetap opsional.
- `GpuDevice::Wgpu` mencari GPU diskret, lalu terintegrasi, lalu virtual.
  Perangkat bawaan wgpu tidak dipakai karena bisa jatuh ke perender perangkat
  lunak, padahal perhitungan tidak boleh pindah ke CPU secara diam-diam.
- Kernel diluncurkan dengan `launch`, versi yang memeriksa batas buffer.
  `launch_unchecked` baru dipakai kalau benchmark menunjukkan manfaatnya.
- `reduce` berjalan bertahap, 256 elemen per tahap, sehingga galat pembulatan
  penjumlahan panjang tetap kecil.
- `matmul` memakai tile 16×16 dengan memori bersama. Versi sederhana dipakai
  kalau batas perangkat tidak mengizinkan tile.

## Konsekuensi

- `cargo build --workspace` pertama kali lebih lama karena ikut mengompilasi
  CubeCL.
- Kegagalan peluncuran kernel baru terlihat saat hasilnya dibaca lewat `to_vec`
  atau `item`. Obor meneruskannya sebagai `Error::Backend`.
- CubeCL 0.11.4 gagal meluncurkan kernel yang semua tensornya rank 0, karena
  buffer metadatanya lebih pendek daripada deklarasi di shader. Obor mengirim
  skalar sebagai shape `[1]`.
- Fitur `cuda` tidak bisa dikompilasi di mesin pengembangan (Windows, tanpa
  CUDA Toolkit). `pliron-llvm` 0.19.0 mengimpor fungsi yang tidak tersedia dari
  `llvm-sys` 231.0.6 dalam konfigurasi yang dipilih CubeCL. Jalur ini belum
  pernah diuji.
- Kenaikan versi CubeCL perlu ADR baru dan menjalankan ulang seluruh tes GPU.
