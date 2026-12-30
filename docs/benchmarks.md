# Benchmark

Semua angka adalah median Criterion (profil `bench`, setara `--release`) dari
`cargo bench -p obor-cpu` dan `cargo bench -p obor-gpu --features wgpu`. Rentang ukur sengaja pendek, jadi selisih di bawah
10% belum tentu berarti.

- CPU: Intel Core i7-14650HX, 16 core, 24 thread
- GPU: NVIDIA GeForce RTX 5060 Laptop, driver 32.0.16.1047, lewat CubeCL 0.11.4
  dengan runtime `wgpu`
- OS: Windows 11
- Rust: 1.100.1, target `x86_64-pc-windows-msvc` tanpa `target-cpu` khusus (SSE2)
- Tanggal: 2026-12-24

Kolom "Sebelum" adalah implementasi sederhana yang sekarang ada di
`obor_cpu::reference`. Kolom "1 thread" memakai `RAYON_NUM_THREADS=1`.

## matmul (n × n)

| n | Sebelum | 1 thread | 24 thread | Percepatan |
|---|---|---|---|---|
| 4 | 182 ns | | 186 ns | 1,0× |
| 32 | 36,2 µs | | 2,50 µs | 14× |
| 64 | 225 µs | 15,1 µs | 15,0 µs | 15× |
| 128 | 1,74 ms | 110 µs | 63,8 µs | 27× |
| 256 | 13,4 ms | 759 µs | 152 µs | 88× |
| 512 | 123 ms | 5,94 ms | 0,86 ms | 142× |

Pembanding: `matrixmultiply::sgemm` satu thread butuh 37,9 µs (128), 427 µs
(256), dan 2,40 ms (512). Per thread, Obor masih sekitar 2,5× lebih lambat pada
ukuran 512, karena crate itu memilih instruksi AVX2 dan FMA saat berjalan.

## Operasi per elemen

| Operasi | Elemen | Sebelum | 1 thread | 24 thread | Percepatan |
|---|---|---|---|---|---|
| `add` | 16 | 370 ns | | 140 ns | 2,6× |
| `add` | 8 ribu | 31,9 µs | | 1,14 µs | 28× |
| `add` | 1 juta | 4,33 ms | 890 µs | 663 µs | 6,5× |
| `add` baris | 16 | 366 ns | | 299 ns | 1,2× |
| `add` baris | 1 juta | 4,32 ms | 859 µs | 653 µs | 6,6× |
| `add` transpose | 16 | 368 ns | | 145 ns | 2,5× |
| `add` transpose | 1 juta | 4,63 ms | 1,15 ms | 637 µs | 7,3× |
| `mul_scalar` | 16 | 164 ns | | 134 ns | 1,2× |
| `mul_scalar` | 1 juta | 2,66 ms | 918 µs | 594 µs | 4,5× |
| `exp` | 16 | 188 ns | | 163 ns | 1,2× |
| `exp` | 8 ribu | 28,8 µs | | 18,5 µs | 1,6× |
| `exp` | 1 juta | 3,89 ms | 2,49 ms | 902 µs | 4,3× |

## Reduksi

Reduksi selalu memakai satu thread.

| Operasi | Elemen | Sebelum | Sesudah | Percepatan |
|---|---|---|---|---|
| `sum` semua | 16 | 542 ns | 487 ns | 1,1× |
| `sum` semua | 1 juta | 3,52 ms | 73,9 µs | 48× |
| `sum` kolom | 1 juta | 3,52 ms | 83,3 µs | 42× |
| `sum` baris | 1 juta | 3,53 ms | 129 µs | 27× |
| `max` kolom | 16 | 587 ns | 541 ns | 1,1× |
| `max` kolom | 1 juta | 3,53 ms | 250 µs | 14× |

## GPU dan CPU

Tensor n × n, CPU memakai 24 thread. Timer GPU dihentikan setelah `sync`. Banyak
operasi diantrekan sekaligus, jadi angkanya menunjukkan laju pemrosesan. Satu
operasi yang langsung dibaca hasilnya akan lebih lambat.

| Operasi | n | CPU | GPU |
|---|---|---|---|
| `matmul` | 64 | 15,7 µs | 5,35 µs |
| `matmul` | 512 | 984 µs | 275 µs |
| `matmul` | 2048 | 65,6 ms | 18,3 ms |
| `add` | 64 | 461 ns | 5,45 µs |
| `add` | 512 | 190 µs | 5,29 µs |
| `add` | 2048 | 2,09 ms | 78,3 µs |
| `exp` | 64 | 8,13 µs | 4,75 µs |
| `exp` | 512 | 389 µs | 5,27 µs |
| `exp` | 2048 | 2,38 ms | 75,4 µs |
| `sum` | 64 | 824 ns | 20,2 µs |
| `sum` | 512 | 19,9 µs | 39,2 µs |
| `sum` | 2048 | 494 µs | 97,3 µs |

CPU lebih cepat untuk `add` dan `sum` kecil, karena setiap operasi GPU punya
biaya peluncuran beberapa mikrodetik.

### matmul GPU: sederhana dan tile

Rata-rata 50 kali jalan dari tes `time_simple_and_tiled_matmul`.

| n | Sederhana | Tile 16×16 | Percepatan |
|---|---|---|---|
| 128 | 234 µs | 111 µs | 2,1× |
| 512 | 2,49 ms | 365 µs | 6,8× |
| 1024 | 4,07 ms | 2,34 ms | 1,7× |
| 2048 | 30,2 ms | 16,7 ms | 1,8× |

## MNIST

MLP 784-128-10, batch 64, seed 0, Adam `lr = 1e-3`, 10 epoch.

| Backend | Waktu training per epoch | Akurasi data uji setelah epoch 10 |
|---|---|---|
| CPU sebelum tahap 5 | 13,3 s | hanya dijalankan 5 epoch (97,43%) |
| CPU | 1,3 s | 98,00% |
| GPU | 0,6 s | 97,98% |

## Catatan

- SIMD eksplisit tidak dipakai. Compiler sudah memvektorkan loop di jalur
  contiguous, dan target tahap 5 terlampaui tanpa `unsafe`.
- Versi cepat pertama membuat `add` baris 16 elemen 37% lebih lambat. Sebabnya
  biaya tetap: menghitung indeks awal dan mengalokasikan layout broadcast untuk
  shape yang sudah sama. Keduanya sekarang dilewati bila tidak perlu.
