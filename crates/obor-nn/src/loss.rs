use obor_autograd::Tensor;
use obor_core::{Backend, Error, Result};

/// Mean of `(prediction - target)^2` over all elements.
///
/// Both shapes must be equal. Broadcasting is rejected here because it almost
/// always hides a mistake, such as comparing `[n, 1]` with `[n]`.
pub fn mse_loss<B: Backend>(prediction: &Tensor<B>, target: &Tensor<B>) -> Result<Tensor<B>> {
    if prediction.shape() != target.shape() {
        return Err(Error::ShapeMismatch {
            op: "mse_loss",
            lhs: prediction.shape().to_vec(),
            rhs: target.shape().to_vec(),
        });
    }
    prediction.sub(target)?.powf(2.0)?.mean()
}

/// Logarithm of the softmax over dimension `dim`.
///
/// The largest value is subtracted first. All exponents are then at most 0, so
/// `exp` cannot overflow, and the sum is at least 1, so `log` stays finite.
pub fn log_softmax<B: Backend>(x: &Tensor<B>, dim: usize) -> Result<Tensor<B>> {
    let z = x.sub(&x.detach().max_dims(&[dim], true)?)?;
    z.sub(&z.exp()?.sum_dims(&[dim], true)?.log()?)
}

/// Mean negative log-likelihood of the correct classes.
///
/// `logits` has shape `[batch, classes]` and holds raw scores, without a
/// softmax. `labels` holds the correct class of each row.
///
/// ```
/// use obor_autograd::Tensor;
/// use obor_cpu::{Cpu, CpuDevice};
///
/// let logits = Tensor::<Cpu>::from_slice(&[0.0; 6], &[2, 3], &CpuDevice)?;
/// let loss = obor_nn::cross_entropy(&logits, &[2, 0])?;
/// // All three classes are equally likely.
/// assert!((loss.item()? - 3.0f32.ln()).abs() < 1e-6);
/// # Ok::<(), obor_core::Error>(())
/// ```
pub fn cross_entropy<B: Backend>(logits: &Tensor<B>, labels: &[usize]) -> Result<Tensor<B>> {
    let &[batch, classes] = logits.shape() else {
        return Err(Error::InvalidShape {
            op: "cross_entropy",
            shape: logits.shape().to_vec(),
            reason: "logits must have shape [batch, classes]".into(),
        });
    };
    if labels.len() != batch {
        return Err(Error::ShapeMismatch {
            op: "cross_entropy",
            lhs: logits.shape().to_vec(),
            rhs: vec![labels.len()],
        });
    }

    // Picks the entry of the correct class in each row.
    let mut one_hot = vec![0.0; batch * classes];
    for (row, &label) in one_hot.chunks_exact_mut(classes).zip(labels) {
        let entry = row.get_mut(label).ok_or_else(|| Error::InvalidArgument {
            op: "cross_entropy",
            message: format!("label {label} is out of range for {classes} classes"),
        })?;
        *entry = 1.0;
    }
    let one_hot = Tensor::from_slice(&one_hot, &[batch, classes], &logits.raw().device())?;
    log_softmax(logits, 1)?
        .mul(&one_hot)?
        .sum()?
        .mul_scalar(-1.0 / batch as f32)
}
