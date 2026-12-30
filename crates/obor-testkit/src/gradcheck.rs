use obor_autograd::{Tape, Tensor};
use obor_core::{Backend, RawTensor, Result, Rng};

/// Step of the finite difference. Smaller steps are worse in `f32`, because
/// rounding errors are divided by the step.
const STEP: f32 = 1e-2;
const ABSOLUTE: f64 = 1e-3;
const RELATIVE: f64 = 1e-2;

/// Compares the gradients of `f` with central finite differences.
///
/// The output of `f` is turned into a scalar with random weights. A plain sum
/// would not notice gradients that end up at the wrong element.
///
/// Inputs should be small, have values around 1, and stay at least
/// `10 * STEP` away from points where `f` has a kink.
#[track_caller]
pub fn gradcheck<B: Backend>(
    what: &str,
    inputs: &[RawTensor<B>],
    f: impl Fn(&[Tensor<B>]) -> Result<Tensor<B>>,
) {
    let device = inputs[0].device();
    let tape = Tape::new();
    let vars: Vec<Tensor<B>> = inputs.iter().map(|x| tape.var(x.clone())).collect();
    let output = f(&vars).unwrap();

    let mut rng = Rng::new(42);
    let weights: Vec<f32> = (0..output.raw().layout().len())
        .map(|_| {
            rng.uniform(0.5, 1.5)
                * if rng.uniform(0.0, 1.0) < 0.5 {
                    -1.0
                } else {
                    1.0
                }
        })
        .collect();
    let weight_tensor = Tensor::from_slice(&weights, output.shape(), &device).unwrap();
    let loss = output.mul(&weight_tensor).unwrap().sum().unwrap();
    let grads = loss.backward().unwrap();

    // The weighted sum in f64 keeps rounding errors out of the difference.
    let evaluate = |inputs: &[Tensor<B>]| -> f64 {
        let output = f(inputs).unwrap().to_vec().unwrap();
        let terms = output.iter().zip(&weights);
        terms.map(|(&o, &w)| f64::from(o) * f64::from(w)).sum()
    };

    for (index, input) in inputs.iter().enumerate() {
        let grad = grads
            .wrt(&vars[index])
            .unwrap_or_else(|| panic!("{what}: input {index} has no gradient"));
        assert_eq!(
            grad.shape(),
            input.shape(),
            "{what}: shape of gradient {index}"
        );
        let analytic = grad.to_vec().unwrap();
        let values = input.to_vec().unwrap();

        for element in 0..values.len() {
            let shifted = |by: f32| {
                let mut values = values.clone();
                values[element] += by;
                let step = f64::from(values[element]);
                let mut shifted: Vec<Tensor<B>> = vars.iter().map(Tensor::detach).collect();
                shifted[index] = Tensor::from_slice(&values, input.shape(), &device).unwrap();
                (evaluate(&shifted), step)
            };
            let ((high, x_high), (low, x_low)) = (shifted(STEP), shifted(-STEP));
            // Dividing by the step that was really taken removes the rounding
            // of `x + STEP`.
            let numeric = (high - low) / (x_high - x_low);
            let analytic = f64::from(analytic[element]);
            let difference = (analytic - numeric).abs();
            assert!(
                difference <= ABSOLUTE
                    || difference <= RELATIVE * analytic.abs().max(numeric.abs()),
                "{what}: gradient of input {index}, element {element} is {analytic}, \
                 but finite differences give {numeric}"
            );
        }
    }
}
