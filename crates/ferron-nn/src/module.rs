use ferron_autograd::Var;
use ferron_tensor::Backend;

/// A differentiable building block: a layer, an activation, or a whole model.
///
/// Only [`forward`](Module::forward) is required. Layers with weights
/// override [`parameters`](Module::parameters); layers with non-trainable
/// state (e.g. batch-norm running statistics) override
/// [`buffers`](Module::buffers); layers that behave differently in training
/// and evaluation (dropout, batch norm) override
/// [`set_training`](Module::set_training). Containers forward all three.
pub trait Module {
    /// Computes the output for `input`, recording the graph for backprop.
    fn forward(&self, input: &Var) -> Var;

    /// Trainable parameters (shared handles — hand them to an optimizer).
    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    /// Non-trainable state that is still part of the model (saved and
    /// loaded with it), such as running statistics.
    fn buffers(&self) -> Vec<Var> {
        Vec::new()
    }

    /// Switches between training (`true`) and evaluation (`false`) behaviour.
    fn set_training(&self, _training: bool) {}

    /// Everything that defines the model: parameters followed by buffers.
    fn state(&self) -> Vec<Var> {
        let mut s = self.parameters();
        s.extend(self.buffers());
        s
    }

    /// Puts the module in training mode.
    fn train(&self) {
        self.set_training(true);
    }

    /// Puts the module in evaluation mode.
    fn eval(&self) {
        self.set_training(false);
    }

    /// Total number of trainable scalars.
    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.value().numel()).sum()
    }

    /// Clears the gradients of all parameters.
    fn zero_grad(&self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }

    /// Moves every parameter and buffer to `device` (e.g. a GPU); forward
    /// and backward passes then run there. Accumulated gradients are
    /// cleared, and optimizers should be created after the move.
    fn to_device(&self, device: &dyn Backend) {
        for v in self.state() {
            let moved = v.value().to_device(device);
            v.set_value(moved);
            v.zero_grad();
        }
    }

    /// Moves every parameter and buffer back to host memory.
    fn to_host(&self) {
        for v in self.state() {
            let moved = v.value().to_host();
            v.set_value(moved);
            v.zero_grad();
        }
    }
}

impl<M: Module + ?Sized> Module for Box<M> {
    fn forward(&self, input: &Var) -> Var {
        (**self).forward(input)
    }

    fn parameters(&self) -> Vec<Var> {
        (**self).parameters()
    }

    fn buffers(&self) -> Vec<Var> {
        (**self).buffers()
    }

    fn set_training(&self, training: bool) {
        (**self).set_training(training);
    }
}
