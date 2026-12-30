//! Test suites shared by every Obor backend.
//!
//! A backend runs all of them by calling [`backend_suite!`] in one of its test
//! files. The functions panic when a check fails, like any test helper.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "this crate only contains tests"
)]

pub mod autograd;
mod compare;
mod fixture;
mod gradcheck;
pub mod nn;
pub mod raw;
pub mod torch;

pub use compare::{Tolerance, assert_close, assert_tensor};
pub use fixture::{Expected, Fixture};
pub use gradcheck::gradcheck;

/// Creates one `#[test]` per shared test for a backend.
///
/// This is a macro so that every test gets its own name in the output, and so
/// that a new shared test automatically runs on all backends.
#[macro_export]
macro_rules! backend_suite {
    ($backend:ty, $device:expr, $tolerance:expr) => {
        $crate::backend_suite! { @tests $backend, $device, $tolerance,
            raw: [
                creation, creation_errors, view_errors, operation_errors, views, unary, scalar,
                binary, broadcasting, reduce, sum_to, matmul, random_views, inputs_are_unchanged, large_inputs,
            ],
            autograd: [
                unary, binary, matmul, reductions, shapes, kinks, reuse, shared_param, no_grad,
                constants, errors,
            ],
            nn: [modules, loss_gradients, loss_edge_cases, optimizers, xor],
            torch: [losses, network_gradients, optimizer_steps],
        }
    };
    (@tests $backend:ty, $device:expr, $tolerance:expr,
        $($module:ident: [$($test:ident),* $(,)?],)*) => {
        $(mod $module {
            use super::*;
            $(#[test]
            fn $test() {
                $crate::$module::$test::<$backend>(&$device, $tolerance);
            })*
        })*
    };
}
