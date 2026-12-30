use std::fmt;

use obor_autograd::{Param, Tape, Tensor};
use obor_core::{Backend, Result};

/// A layer or a whole model.
///
/// Write models generically over `B` and they run on every backend:
///
/// ```
/// use obor_autograd::{Param, Tape, Tensor};
/// use obor_core::{Backend, Result};
/// use obor_nn::{Linear, Module, prefixed};
///
/// struct Mlp<B: Backend> {
///     l1: Linear<B>,
///     l2: Linear<B>,
/// }
///
/// impl<B: Backend> Module<B> for Mlp<B> {
///     fn forward(&self, tape: &Tape<B>, x: &Tensor<B>) -> Result<Tensor<B>> {
///         self.l2.forward(tape, &self.l1.forward(tape, x)?.relu()?)
///     }
///     fn named_params(&self) -> Vec<(String, &Param<B>)> {
///         [prefixed("l1", &self.l1), prefixed("l2", &self.l2)].concat()
///     }
///     fn params_mut(&mut self) -> Vec<&mut Param<B>> {
///         let mut params = self.l1.params_mut();
///         params.extend(self.l2.params_mut());
///         params
///     }
/// }
/// ```
pub trait Module<B: Backend> {
    /// Computes the output for the input `x`.
    fn forward(&self, tape: &Tape<B>, x: &Tensor<B>) -> Result<Tensor<B>>;

    /// All parameters with unique names such as `"l1.weight"`.
    fn named_params(&self) -> Vec<(String, &Param<B>)>;

    /// All parameters, in the same order as [`Module::named_params`].
    fn params_mut(&mut self) -> Vec<&mut Param<B>>;
}

/// Parameters of a module inside another one, with `"prefix."` before each
/// name.
pub fn prefixed<'a, B: Backend>(
    prefix: &str,
    module: &'a (impl Module<B> + ?Sized),
) -> Vec<(String, &'a Param<B>)> {
    let params = module.named_params().into_iter();
    params
        .map(|(name, param)| (format!("{prefix}.{name}"), param))
        .collect()
}

/// Runs modules one after the other.
///
/// Parameters are named after the position of their module, for example
/// `"0.weight"`.
pub struct Sequential<B: Backend> {
    modules: Vec<Box<dyn Module<B>>>,
}

impl<B: Backend> Sequential<B> {
    /// Creates an empty sequence, which returns its input unchanged.
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
        }
    }

    /// Adds a module at the end.
    #[must_use]
    pub fn push(mut self, module: impl Module<B> + 'static) -> Self {
        self.modules.push(Box::new(module));
        self
    }
}

impl<B: Backend> Default for Sequential<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Backend> fmt::Debug for Sequential<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let params = self.named_params();
        let shapes = params.iter().map(|(name, p)| (name, p.value().shape()));
        f.debug_map().entries(shapes).finish()
    }
}

impl<B: Backend> Module<B> for Sequential<B> {
    fn forward(&self, tape: &Tape<B>, x: &Tensor<B>) -> Result<Tensor<B>> {
        let mut modules = self.modules.iter();
        modules.try_fold(x.clone(), |x, module| module.forward(tape, &x))
    }

    fn named_params(&self) -> Vec<(String, &Param<B>)> {
        let modules = self.modules.iter().enumerate();
        modules
            .flat_map(|(i, module)| prefixed(&i.to_string(), module.as_ref()))
            .collect()
    }

    fn params_mut(&mut self) -> Vec<&mut Param<B>> {
        let modules = self.modules.iter_mut();
        modules.flat_map(|module| module.params_mut()).collect()
    }
}
