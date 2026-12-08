use ferron_autograd::Var;

use crate::Module;

/// Chains modules, feeding each one's output into the next.
///
/// ```
/// use ferron_nn::{Linear, Module, ReLU, Sequential};
/// use ferron_tensor::Rng;
///
/// let mut rng = Rng::new(0);
/// let model = Sequential::new()
///     .add(Linear::new(4, 16, &mut rng))
///     .add(ReLU)
///     .add(Linear::new(16, 3, &mut rng));
/// assert_eq!(model.num_parameters(), 4 * 16 + 16 + 16 * 3 + 3);
/// ```
#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
}

impl Sequential {
    /// An empty chain (acts as the identity).
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a module (builder style).
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, module: impl Module + 'static) -> Self {
        self.layers.push(Box::new(module));
        self
    }

    /// Appends an already boxed module.
    pub fn push(&mut self, module: Box<dyn Module>) {
        self.layers.push(module);
    }

    /// Number of modules in the chain.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// True if the chain is empty.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module for Sequential {
    fn forward(&self, input: &Var) -> Var {
        self.layers
            .iter()
            .fold(input.clone(), |x, layer| layer.forward(&x))
    }

    fn parameters(&self) -> Vec<Var> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn buffers(&self) -> Vec<Var> {
        self.layers.iter().flat_map(|l| l.buffers()).collect()
    }

    fn set_training(&self, training: bool) {
        for layer in &self.layers {
            layer.set_training(training);
        }
    }
}
