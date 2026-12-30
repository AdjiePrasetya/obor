use std::{
    cell::RefCell,
    collections::HashMap,
    fmt,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

use obor_core::{Backend, RawTensor, Result};

use crate::{Param, ParamId, Tensor};

/// Position of a node on its tape.
pub(crate) type NodeId = usize;

/// Turns the gradient of an output into the gradients of its parents.
///
/// The flags tell which parents need a gradient. Entries for the others may
/// be `None`, which saves the work of computing them.
pub(crate) type BackwardFn<B> =
    Box<dyn Fn(&RawTensor<B>, &[bool]) -> Result<Vec<Option<RawTensor<B>>>>>;

pub(crate) type TapeRef<B> = Rc<RefCell<TapeInner<B>>>;

/// One recorded value.
///
/// Nodes and their closures hold [`RawTensor`]s, never [`Tensor`]s. A tensor
/// points back to the tape, so storing one here would create a reference cycle
/// that is never freed.
struct Node<B: Backend> {
    /// `None` for parents that do not need a gradient.
    parents: Vec<Option<NodeId>>,
    /// `None` for leaves, which are variables and parameters.
    backward: Option<BackwardFn<B>>,
}

pub(crate) struct TapeInner<B: Backend> {
    id: u64,
    /// A node is always added after its parents, so the order is topological.
    nodes: Vec<Node<B>>,
    /// The value is kept so that binding twice gives the same tensor.
    params: HashMap<ParamId, (NodeId, RawTensor<B>)>,
}

impl<B: Backend> TapeInner<B> {
    fn push(&mut self, node: Node<B>) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    pub(crate) fn push_operation(
        &mut self,
        parents: Vec<Option<NodeId>>,
        backward: BackwardFn<B>,
    ) -> NodeId {
        self.push(Node {
            parents,
            backward: Some(backward),
        })
    }

    fn push_leaf(&mut self) -> NodeId {
        self.push(Node {
            parents: Vec::new(),
            backward: None,
        })
    }

    /// Walks from `root` to the start and collects the gradients of all leaves.
    pub(crate) fn backward(&self, root: NodeId, seed: RawTensor<B>) -> Result<Gradients<B>> {
        let mut pending: Vec<Option<RawTensor<B>>> = vec![None; root + 1];
        pending[root] = Some(seed);
        let mut leaves = HashMap::new();

        for id in (0..=root).rev() {
            // Nodes that do not influence the root never receive a gradient.
            let Some(grad) = pending[id].take() else {
                continue;
            };
            let node = &self.nodes[id];
            let Some(backward) = &node.backward else {
                leaves.insert(id, grad);
                continue;
            };
            let needed: Vec<bool> = node.parents.iter().map(Option::is_some).collect();
            for (parent, contribution) in node.parents.iter().zip(backward(&grad, &needed)?) {
                if let (Some(parent), Some(contribution)) = (*parent, contribution) {
                    // A value that is used several times gets the sum.
                    let total = match pending[parent].take() {
                        Some(sum) => sum.add(&contribution)?,
                        None => contribution,
                    };
                    pending[parent] = Some(total);
                }
            }
        }

        Ok(Gradients {
            tape: self.id,
            leaves,
            params: self
                .params
                .iter()
                .map(|(&id, (node, _))| (id, *node))
                .collect(),
        })
    }
}

/// Records operations so that gradients can be computed afterwards.
///
/// Create a new tape for every training step. Cloning a tape gives another
/// handle to the same recording.
pub struct Tape<B: Backend> {
    inner: Option<TapeRef<B>>,
}

impl<B: Backend> Tape<B> {
    /// Creates an empty tape.
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            inner: Some(Rc::new(RefCell::new(TapeInner {
                id: NEXT.fetch_add(1, Ordering::Relaxed),
                nodes: Vec::new(),
                params: HashMap::new(),
            }))),
        }
    }

    /// Creates a tape that records nothing, for running a model without
    /// training it.
    pub fn no_grad() -> Self {
        Self { inner: None }
    }

    /// Whether operations are recorded.
    pub fn is_recording(&self) -> bool {
        self.inner.is_some()
    }

    /// Creates a tensor whose gradient can be read with [`Gradients::wrt`].
    /// On a [`Tape::no_grad`] tape this is an ordinary constant.
    pub fn var(&self, value: RawTensor<B>) -> Tensor<B> {
        match &self.inner {
            Some(tape) => {
                let node = tape.borrow_mut().push_leaf();
                Tensor::recorded(value, Rc::clone(tape), node)
            }
            None => Tensor::constant(value),
        }
    }

    /// Implements [`Param::bind`].
    pub(crate) fn bind(&self, param: &Param<B>) -> Tensor<B> {
        let Some(tape) = &self.inner else {
            return Tensor::constant(param.value().clone());
        };
        let mut inner = tape.borrow_mut();
        let (node, value) = match inner.params.get(&param.id()) {
            Some(bound) => bound.clone(),
            None => {
                let bound = (inner.push_leaf(), param.value().clone());
                inner.params.insert(param.id(), bound.clone());
                bound
            }
        };
        drop(inner);
        Tensor::recorded(value, Rc::clone(tape), node)
    }
}

impl<B: Backend> Default for Tape<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Backend> Clone for Tape<B> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<B: Backend> fmt::Debug for Tape<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let nodes = self.inner.as_ref().map(|tape| tape.borrow().nodes.len());
        f.debug_struct("Tape").field("nodes", &nodes).finish()
    }
}

/// Gradients returned by [`Tensor::backward`].
///
/// They are separate from the parameters, so there is nothing to reset between
/// training steps.
#[derive(Debug)]
pub struct Gradients<B: Backend> {
    tape: u64,
    leaves: HashMap<NodeId, RawTensor<B>>,
    params: HashMap<ParamId, NodeId>,
}

impl<B: Backend> Gradients<B> {
    /// Gradient of a parameter, or `None` if it did not influence the result.
    pub fn get(&self, param: &Param<B>) -> Option<&RawTensor<B>> {
        self.leaves.get(self.params.get(&param.id())?)
    }

    /// Gradient with respect to a tensor from [`Tape::var`] or
    /// [`Param::bind`]. Gives `None` for any other tensor and for tensors that
    /// did not influence the result.
    pub fn wrt(&self, tensor: &Tensor<B>) -> Option<&RawTensor<B>> {
        let (tape, node) = tensor.node()?;
        if tape.borrow().id != self.tape {
            return None;
        }
        self.leaves.get(node)
    }
}

#[cfg(test)]
mod tests {
    use obor_cpu::{Cpu, CpuDevice};

    use super::*;

    /// A node that held a [`Tensor`] would keep its own tape alive forever.
    #[test]
    fn dropping_the_last_handle_frees_the_tape() {
        let tape = Tape::<Cpu>::new();
        let witness = Rc::downgrade(tape.inner.as_ref().unwrap());
        let x = tape.var(RawTensor::full(&[2, 2], 1.0, &CpuDevice).unwrap());
        let y = x.matmul(&x).unwrap().exp().unwrap().max_dims(&[0], true);
        drop((tape, x));
        assert!(witness.upgrade().is_some(), "y still uses the tape");
        drop(y);
        assert!(witness.upgrade().is_none());
    }

    #[test]
    fn gradients_that_are_not_needed_are_not_computed() {
        let tape = Tape::<Cpu>::new();
        let x = tape.var(RawTensor::full(&[2, 2], 1.0, &CpuDevice).unwrap());
        let c = x.detach();
        x.matmul(&c).unwrap();
        c.div(&x).unwrap();
        let inner = tape.inner.as_ref().unwrap().borrow();
        let g = RawTensor::full(&[2, 2], 1.0, &CpuDevice).unwrap();
        for node in &inner.nodes[1..] {
            let needed: Vec<bool> = node.parents.iter().map(Option::is_some).collect();
            let grads = node.backward.as_ref().unwrap()(&g, &needed).unwrap();
            let computed: Vec<bool> = grads.iter().map(Option::is_some).collect();
            assert_eq!(computed, needed);
        }
    }
}
