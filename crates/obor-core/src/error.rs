use thiserror::Error;

/// Result alias used by every Obor crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong inside Obor.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// A shape is not allowed, or does not fit the data or operation.
    #[error("{op}: invalid shape {shape:?}: {reason}")]
    InvalidShape {
        /// Operation that rejected the shape.
        op: &'static str,
        /// The offending shape.
        shape: Vec<usize>,
        /// Why it was rejected.
        reason: String,
    },

    /// Two shapes cannot be combined by an operation.
    #[error("{op}: incompatible shapes {lhs:?} and {rhs:?}")]
    ShapeMismatch {
        /// Operation that needed compatible shapes.
        op: &'static str,
        /// Shape of the left operand.
        lhs: Vec<usize>,
        /// Shape of the right operand.
        rhs: Vec<usize>,
    },

    /// A list of dimensions is out of range, repeated or incomplete.
    #[error("{op}: invalid dimensions {dims:?} for shape {shape:?}")]
    InvalidDim {
        /// Operation that received the dimensions.
        op: &'static str,
        /// The dimensions as given by the caller.
        dims: Vec<usize>,
        /// Shape of the tensor.
        shape: Vec<usize>,
    },

    /// Two tensors live on different devices.
    #[error("{op}: tensors are on different devices, {lhs} and {rhs}")]
    DeviceMismatch {
        /// Operation that received the tensors.
        op: &'static str,
        /// Device of the left operand.
        lhs: String,
        /// Device of the right operand.
        rhs: String,
    },

    /// Two tensors were recorded on different tapes.
    #[error("{op}: tensors belong to different tapes")]
    TapeMismatch {
        /// Operation that received the tensors.
        op: &'static str,
    },

    /// An operation needs a tensor that is recorded on a tape.
    #[error("{op}: tensor is not recorded on a tape, so it has no gradient")]
    NotRecorded {
        /// Operation that needed a recorded tensor.
        op: &'static str,
    },

    /// An argument other than a shape is out of range.
    #[error("{op}: {message}")]
    InvalidArgument {
        /// Operation that rejected the argument.
        op: &'static str,
        /// What is wrong with it.
        message: String,
    },

    /// A file or byte stream does not follow the expected format.
    #[error("{format}: {message}")]
    InvalidData {
        /// Name of the format, for example `"idx"`.
        format: &'static str,
        /// What is wrong with the data.
        message: String,
    },

    /// The backend or its device failed.
    #[error("{backend} backend: {message}")]
    Backend {
        /// Name of the backend.
        backend: &'static str,
        /// Description of the failure.
        message: String,
    },

    /// Reading or writing a file failed.
    #[error("{path}: {source}")]
    Io {
        /// Path that was being accessed.
        path: String,
        /// The underlying error.
        source: std::io::Error,
    },
}
