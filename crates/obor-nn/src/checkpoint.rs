use std::path::Path;

use obor_core::{Backend, Error, RawTensor, Result};
use safetensors::{Dtype, SafeTensorError, SafeTensors, serialize, tensor::TensorView};

use crate::Module;

/// Writes all parameters of a model to a safetensors file.
///
/// The names come from [`Module::named_params`]. The weight of a
/// [`Linear`](crate::Linear) layer is stored as `[inputs, outputs]`, which is
/// the transpose of what PyTorch uses.
pub fn save_params<B: Backend>(
    module: &(impl Module<B> + ?Sized),
    path: impl AsRef<Path>,
) -> Result<()> {
    let mut tensors = Vec::new();
    for (name, param) in module.named_params() {
        let bytes: Vec<u8> = param
            .value()
            .to_vec()?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        tensors.push((name, param.value().shape().to_vec(), bytes));
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            let view = TensorView::new(Dtype::F32, shape.clone(), bytes).map_err(invalid)?;
            Ok((name.as_str(), view))
        })
        .collect::<Result<Vec<_>>>()?;
    let file = serialize(views, None).map_err(invalid)?;
    std::fs::write(path.as_ref(), file).map_err(|source| io(path.as_ref(), source))
}

/// Replaces all parameters of a model with those from a safetensors file.
///
/// Names and shapes must match exactly. If anything is wrong, the model is
/// left as it was.
pub fn load_params<B: Backend>(
    module: &mut (impl Module<B> + ?Sized),
    path: impl AsRef<Path>,
) -> Result<()> {
    let file = std::fs::read(path.as_ref()).map_err(|source| io(path.as_ref(), source))?;
    let tensors = SafeTensors::deserialize(&file).map_err(invalid)?;

    let mut values = Vec::new();
    for (name, param) in module.named_params() {
        let tensor = tensors.tensor(&name).map_err(invalid)?;
        let expected = param.value();
        if tensor.dtype() != Dtype::F32 || tensor.shape() != expected.shape() {
            return Err(message(format!(
                "tensor {name} is {:?} {:?}, but the model needs F32 {:?}",
                tensor.dtype(),
                tensor.shape(),
                expected.shape()
            )));
        }
        let (numbers, _) = tensor.data().as_chunks::<4>();
        let data: Vec<f32> = numbers.iter().map(|&b| f32::from_le_bytes(b)).collect();
        values.push(RawTensor::from_slice(
            &data,
            tensor.shape(),
            &expected.device(),
        )?);
    }
    if tensors.len() != values.len() {
        return Err(message(format!(
            "the file has {} tensors, but the model has {}",
            tensors.len(),
            values.len()
        )));
    }

    for (param, value) in module.params_mut().into_iter().zip(values) {
        param.set_value(value)?;
    }
    Ok(())
}

fn message(message: String) -> Error {
    Error::InvalidData {
        format: "safetensors",
        message,
    }
}

fn invalid(error: SafeTensorError) -> Error {
    message(error.to_string())
}

fn io(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.display().to_string(),
        source,
    }
}
