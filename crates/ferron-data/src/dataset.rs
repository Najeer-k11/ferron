use ferron_tensor::{Rng, Tensor};

/// A collection of `(input, target)` samples that can be gathered in batches.
pub trait Dataset {
    /// Number of samples.
    fn len(&self) -> usize;

    /// True if there are no samples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The inputs and targets of the given samples, stacked along a new
    /// leading batch dimension.
    fn batch(&self, indices: &[usize]) -> (Tensor, Tensor);
}

/// An in-memory dataset: sample `i` is row `i` of `inputs` and of `targets`.
#[derive(Clone, Debug)]
pub struct TensorDataset {
    inputs: Tensor,
    targets: Tensor,
}

impl TensorDataset {
    /// Pairs inputs `[N, …]` with targets `[N, …]`.
    ///
    /// # Panics
    /// If either tensor is a scalar or their first dimensions differ.
    pub fn new(inputs: Tensor, targets: Tensor) -> Self {
        assert!(
            inputs.ndim() >= 1 && targets.ndim() >= 1,
            "dataset tensors need a sample dimension"
        );
        assert_eq!(
            inputs.shape()[0],
            targets.shape()[0],
            "inputs and targets have different sample counts"
        );
        Self { inputs, targets }
    }

    /// All inputs.
    pub fn inputs(&self) -> &Tensor {
        &self.inputs
    }

    /// All targets.
    pub fn targets(&self) -> &Tensor {
        &self.targets
    }

    /// A new dataset holding only the given samples.
    pub fn subset(&self, indices: &[usize]) -> TensorDataset {
        let (inputs, targets) = self.batch(indices);
        TensorDataset { inputs, targets }
    }

    /// Applies `f` to the inputs (e.g. normalization) and keeps the targets.
    pub fn map_inputs(self, f: impl FnOnce(Tensor) -> Tensor) -> TensorDataset {
        TensorDataset::new(f(self.inputs), self.targets)
    }
}

impl Dataset for TensorDataset {
    fn len(&self) -> usize {
        self.inputs.shape()[0]
    }

    fn batch(&self, indices: &[usize]) -> (Tensor, Tensor) {
        (
            self.inputs.select_rows(indices),
            self.targets.select_rows(indices),
        )
    }
}

/// Iterates over a dataset in mini-batches, optionally reshuffling every epoch.
pub struct DataLoader<'a, D: Dataset + ?Sized> {
    dataset: &'a D,
    batch_size: usize,
    rng: Option<Rng>,
    drop_last: bool,
}

impl<'a, D: Dataset + ?Sized> DataLoader<'a, D> {
    /// Sequential batches of `batch_size` samples.
    ///
    /// # Panics
    /// If `batch_size` is 0.
    pub fn new(dataset: &'a D, batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch_size must be positive");
        Self {
            dataset,
            batch_size,
            rng: None,
            drop_last: false,
        }
    }

    /// Shuffles the sample order every epoch, reproducibly from `seed`.
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.rng = Some(Rng::new(seed));
        self
    }

    /// Skips a final batch smaller than `batch_size`.
    pub fn drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    /// Batches per epoch.
    pub fn num_batches(&self) -> usize {
        let n = self.dataset.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    /// One epoch of `(inputs, targets)` batches.
    pub fn iter(&mut self) -> Batches<'a, D> {
        let n = self.dataset.len();
        let order = match &mut self.rng {
            Some(rng) => rng.permutation(n),
            None => (0..n).collect(),
        };
        Batches {
            dataset: self.dataset,
            order,
            pos: 0,
            batch_size: self.batch_size,
            drop_last: self.drop_last,
        }
    }
}

/// The batches of one epoch, produced by [`DataLoader::iter`].
pub struct Batches<'a, D: ?Sized> {
    dataset: &'a D,
    order: Vec<usize>,
    pos: usize,
    batch_size: usize,
    drop_last: bool,
}

impl<D: Dataset + ?Sized> Iterator for Batches<'_, D> {
    type Item = (Tensor, Tensor);

    fn next(&mut self) -> Option<Self::Item> {
        let end = (self.pos + self.batch_size).min(self.order.len());
        if self.pos >= end || (self.drop_last && end - self.pos < self.batch_size) {
            return None;
        }
        let batch = self.dataset.batch(&self.order[self.pos..end]);
        self.pos = end;
        Some(batch)
    }
}

/// Interprets a tensor of class ids stored as floats (e.g. a target batch)
/// as `usize` labels.
///
/// # Panics
/// If a value is negative or not a whole number.
pub fn labels(t: &Tensor) -> Vec<usize> {
    t.data()
        .iter()
        .map(|&v| {
            assert!(v >= 0.0 && v.fract() == 0.0, "{v} is not a class label");
            v as usize
        })
        .collect()
}
