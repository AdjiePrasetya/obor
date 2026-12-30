//! Runs the shared backend tests on the GPU. They fail if there is none.
#![cfg(any(feature = "wgpu", feature = "cuda"))]

use obor_gpu::{Gpu, GpuDevice};
use obor_testkit::Tolerance;

obor_testkit::backend_suite!(Gpu, GpuDevice::default(), Tolerance::GPU);
