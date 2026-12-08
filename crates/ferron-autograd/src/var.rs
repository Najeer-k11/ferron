use std::cell::{Cell, Ref, RefCell, RefMut};
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use ferron_tensor::Tensor;

/// Computes the gradients of an operation's inputs.
///
/// Arguments: the gradient flowing into the op's output, the op's inputs
/// (parents) and the op's output value. Returns one entry per parent;
/// `None` means "no gradient" (e.g. the parent does not require one).
pub type BackwardFn = Box<dyn Fn(&Tensor, &[Var], &Tensor) -> Vec<Option<Tensor>>>;

struct Node {
    op: &'static str,
    value: RefCell<Tensor>,
    grad: RefCell<Option<Tensor>>,
    requires_grad: bool,
    parents: Vec<Var>,
    backward: Option<BackwardFn>,
}

/// A tensor tracked by the autograd engine.
///
/// `Var` is a cheap, reference-counted handle: cloning it shares the same
/// node, which is how parameters are shared between a model and its
/// optimizer.
#[derive(Clone)]
pub struct Var(Rc<Node>);

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Runs `f` without recording a graph. Use it for inference and evaluation,
/// where gradients are not needed, to save time and memory.
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|g| g.set(self.0));
        }
    }
    let _restore = Restore(GRAD_ENABLED.with(|g| g.replace(false)));
    f()
}

/// Whether operations are currently being recorded for backpropagation.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

impl Var {
    fn leaf(value: Tensor, requires_grad: bool, op: &'static str) -> Self {
        Var(Rc::new(Node {
            op,
            value: RefCell::new(value),
            grad: RefCell::new(None),
            requires_grad,
            parents: Vec::new(),
            backward: None,
        }))
    }

    /// A trainable leaf: gradients will be accumulated into it.
    pub fn parameter(value: Tensor) -> Self {
        Self::leaf(value, true, "parameter")
    }

    /// A constant leaf (inputs, targets): no gradient is tracked.
    pub fn constant(value: Tensor) -> Self {
        Self::leaf(value, false, "constant")
    }

    /// Records a new operation in the graph. This is the extension point for
    /// custom differentiable ops: compute `value` from the parents' values
    /// and supply a `backward` that maps the output gradient to the parents'
    /// gradients.
    ///
    /// If no parent requires a gradient (or inside [`no_grad`]) the result is
    /// a plain constant and `backward` is dropped.
    pub fn from_op(
        op: &'static str,
        value: Tensor,
        parents: Vec<Var>,
        backward: impl Fn(&Tensor, &[Var], &Tensor) -> Vec<Option<Tensor>> + 'static,
    ) -> Self {
        let requires_grad = is_grad_enabled() && parents.iter().any(Var::requires_grad);
        if !requires_grad {
            return Self::leaf(value, false, op);
        }
        Var(Rc::new(Node {
            op,
            value: RefCell::new(value),
            grad: RefCell::new(None),
            requires_grad: true,
            parents,
            backward: Some(Box::new(backward)),
        }))
    }

    /// Borrows the current value.
    pub fn value(&self) -> Ref<'_, Tensor> {
        self.0.value.borrow()
    }

    /// Mutably borrows the value (used by optimizers to update parameters).
    pub fn value_mut(&self) -> RefMut<'_, Tensor> {
        self.0.value.borrow_mut()
    }

    /// Replaces the value.
    pub fn set_value(&self, value: Tensor) {
        *self.0.value.borrow_mut() = value;
    }

    /// A copy of the accumulated gradient, if any.
    pub fn grad(&self) -> Option<Tensor> {
        self.0.grad.borrow().clone()
    }

    /// Borrows the accumulated gradient without copying.
    pub fn grad_ref(&self) -> Ref<'_, Option<Tensor>> {
        self.0.grad.borrow()
    }

    /// Mutably borrows the accumulated gradient (e.g. for clipping).
    pub fn grad_mut(&self) -> RefMut<'_, Option<Tensor>> {
        self.0.grad.borrow_mut()
    }

    /// Clears the accumulated gradient.
    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }

    /// Whether gradients flow into this value.
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    /// True for parameters, constants and values created under [`no_grad`].
    pub fn is_leaf(&self) -> bool {
        self.0.backward.is_none()
    }

    /// Name of the operation that produced this value.
    pub fn op(&self) -> &'static str {
        self.0.op
    }

    /// A copy of the shape.
    pub fn shape(&self) -> Vec<usize> {
        self.value().shape().to_vec()
    }

    /// The single value of a one-element `Var` (e.g. a loss).
    pub fn item(&self) -> f32 {
        self.value().item()
    }

    /// A constant with the same value, cut off from the graph.
    pub fn detach(&self) -> Var {
        Var::constant(self.value().clone())
    }

    /// Whether two handles point at the same node.
    pub fn ptr_eq(&self, other: &Var) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// Backpropagates from a scalar output (e.g. a loss), seeding with 1.
    ///
    /// Gradients *accumulate* into leaves across calls; call `zero_grad` on
    /// parameters (or the optimizer) between steps.
    ///
    /// # Panics
    /// If the value has more than one element or does not require a gradient.
    pub fn backward(&self) {
        let shape = self.shape();
        assert!(
            shape.iter().product::<usize>() == 1,
            "backward() needs a single-element output, got shape {shape:?}; use backward_with"
        );
        // Seed on the output's device, so the whole backward pass stays there.
        let seed = Tensor::ones_like(&self.value());
        self.backward_with(seed);
    }

    /// Backpropagates from this value using an explicit output gradient.
    pub fn backward_with(&self, grad: Tensor) {
        assert!(
            self.requires_grad(),
            "backward() called on a value that does not require grad \
             (no parameters involved, or computed under no_grad)"
        );
        assert_eq!(
            grad.shape(),
            self.value().shape(),
            "seed gradient shape must match the output shape"
        );

        let order = self.topological_order();
        // Intermediate gradients from a previous backward pass would be
        // double-counted, so clear them; leaves keep accumulating.
        for v in &order {
            if !v.is_leaf() {
                v.zero_grad();
            }
        }
        accumulate(self, grad);

        for node in order.iter().rev() {
            let Some(backward) = &node.0.backward else {
                continue;
            };
            let grad = node.0.grad.borrow().clone();
            let Some(grad) = grad else { continue };
            let parent_grads = backward(&grad, &node.0.parents, &node.0.value.borrow());
            debug_assert_eq!(parent_grads.len(), node.0.parents.len());
            for (parent, g) in node.0.parents.iter().zip(parent_grads) {
                if let Some(g) = g
                    && parent.requires_grad()
                {
                    debug_assert_eq!(
                        g.shape(),
                        parent.value().shape(),
                        "op '{}' produced a gradient of the wrong shape",
                        node.op()
                    );
                    accumulate(parent, g);
                }
            }
        }
    }

    /// Nodes reachable from `self` that require gradients, parents before
    /// children. Iterative, so very deep graphs cannot overflow the stack.
    fn topological_order(&self) -> Vec<Var> {
        let mut order = Vec::new();
        let mut visited = HashSet::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((v, children_done)) = stack.pop() {
            if children_done {
                order.push(v);
                continue;
            }
            if !visited.insert(Rc::as_ptr(&v.0)) {
                continue;
            }
            stack.push((v.clone(), true));
            for p in &v.0.parents {
                if p.requires_grad() && !visited.contains(&Rc::as_ptr(&p.0)) {
                    stack.push((p.clone(), false));
                }
            }
        }
        order
    }
}

/// Dropping a long chain of nodes recursively would overflow the stack
/// (think of an unrolled RNN), so parents are released iteratively.
impl Drop for Node {
    fn drop(&mut self) {
        let mut stack = std::mem::take(&mut self.parents);
        while let Some(Var(rc)) = stack.pop() {
            if let Ok(mut node) = Rc::try_unwrap(rc) {
                stack.append(&mut node.parents);
            }
        }
    }
}

fn accumulate(v: &Var, g: Tensor) {
    let mut slot = v.0.grad.borrow_mut();
    *slot = Some(match slot.take() {
        Some(existing) => existing.add(&g),
        None => g,
    });
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var")
            .field("op", &self.op())
            .field("requires_grad", &self.requires_grad())
            .field("value", &*self.value())
            .finish()
    }
}

impl fmt::Display for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&*self.value(), f)
    }
}
