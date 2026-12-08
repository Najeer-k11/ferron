//! Embeddings and recurrent layers. Sequences are batch-first: `[N, T, …]`.

use ferron_autograd::Var;
use ferron_tensor::{Rng, Tensor};

use crate::{Module, init};

/// A lookup table mapping integer ids to learned vectors.
pub struct Embedding {
    /// The table, `[vocab, dim]`.
    pub weight: Var,
}

impl Embedding {
    /// `vocab` vectors of size `dim`, initialized from `N(0, 1)`.
    pub fn new(vocab: usize, dim: usize, rng: &mut Rng) -> Self {
        Self {
            weight: Var::parameter(Tensor::randn(&[vocab, dim], 0.0, 1.0, rng)),
        }
    }

    /// Vectors for `ids`, `[ids.len(), dim]`.
    pub fn lookup(&self, ids: &[usize]) -> Var {
        self.weight.select_rows(ids)
    }
}

impl Module for Embedding {
    /// `input` holds ids (as floats) of any shape `[…]`; output is `[…, dim]`.
    fn forward(&self, input: &Var) -> Var {
        let ids: Vec<usize> = input.value().data().iter().map(|&v| v as usize).collect();
        let mut shape = input.shape();
        shape.push(self.weight.value().shape()[1]);
        self.lookup(&ids).reshape(&shape)
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone()]
    }
}

/// Time step `t` of a batch-first sequence: `[N, T, F]` → `[N, F]`.
fn time_step(x: &Var, t: usize) -> Var {
    let s = x.shape();
    x.narrow(1, t, 1).reshape(&[s[0], s[2]])
}

fn check_sequence(x: &Var, features: usize, layer: &str) -> (usize, usize) {
    let s = x.shape();
    assert!(
        s.len() == 3 && s[2] == features,
        "{layer} expects [N, T, {features}] input, got {s:?}"
    );
    (s[0], s[1])
}

/// Uniform `±1/√hidden` initialization, as used for recurrent weights.
fn recurrent_init(shape: &[usize], hidden: usize, rng: &mut Rng) -> Var {
    Var::parameter(init::uniform(shape, 1.0 / (hidden as f32).sqrt(), rng))
}

/// Elman RNN: `hₜ = tanh(xₜ·W_ih + hₜ₋₁·W_hh + b)`.
pub struct Rnn {
    /// Input weights, `[input, hidden]`.
    pub w_ih: Var,
    /// Recurrent weights, `[hidden, hidden]`.
    pub w_hh: Var,
    /// Bias, `[hidden]`.
    pub bias: Var,
}

impl Rnn {
    /// A tanh RNN layer.
    pub fn new(input: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            w_ih: recurrent_init(&[input, hidden], hidden, rng),
            w_hh: recurrent_init(&[hidden, hidden], hidden, rng),
            bias: recurrent_init(&[hidden], hidden, rng),
        }
    }

    fn sizes(&self) -> (usize, usize) {
        let s = self.w_ih.value().shape().to_vec();
        (s[0], s[1])
    }

    /// One step: `[N, input]`, `[N, hidden]` → `[N, hidden]`.
    pub fn step(&self, x: &Var, h: &Var) -> Var {
        x.matmul(&self.w_ih)
            .add(&h.matmul(&self.w_hh))
            .add(&self.bias)
            .tanh()
    }

    /// Runs over a whole sequence `[N, T, input]` from `h0` (zeros if
    /// `None`), returning every hidden state `[N, T, hidden]` and the last one.
    pub fn forward_sequence(&self, x: &Var, h0: Option<&Var>) -> (Var, Var) {
        let (input, hidden) = self.sizes();
        let (n, t) = check_sequence(x, input, "Rnn");
        let mut h = h0
            .cloned()
            .unwrap_or_else(|| Var::constant(Tensor::full_on(&[n, hidden], 0.0, &x.value())));
        let mut outputs = Vec::with_capacity(t);
        for step in 0..t {
            h = self.step(&time_step(x, step), &h);
            outputs.push(h.clone());
        }
        (Var::stack(&outputs, 1), h)
    }
}

impl Module for Rnn {
    fn forward(&self, input: &Var) -> Var {
        self.forward_sequence(input, None).0
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.w_ih.clone(), self.w_hh.clone(), self.bias.clone()]
    }
}

/// Long short-term memory (Hochreiter & Schmidhuber, 1997).
///
/// Gates are computed jointly as `xₜ·W_ih + hₜ₋₁·W_hh + b` (`[N, 4·hidden]`,
/// ordered input, forget, cell, output). The forget-gate bias starts at 1 so
/// the cell remembers by default.
pub struct Lstm {
    /// Input weights, `[input, 4·hidden]`.
    pub w_ih: Var,
    /// Recurrent weights, `[hidden, 4·hidden]`.
    pub w_hh: Var,
    /// Bias, `[4·hidden]`.
    pub bias: Var,
    hidden: usize,
}

impl Lstm {
    /// An LSTM layer.
    pub fn new(input: usize, hidden: usize, rng: &mut Rng) -> Self {
        let bias = recurrent_init(&[4 * hidden], hidden, rng);
        bias.value_mut().data_mut()[hidden..2 * hidden].fill(1.0);
        Self {
            w_ih: recurrent_init(&[input, 4 * hidden], hidden, rng),
            w_hh: recurrent_init(&[hidden, 4 * hidden], hidden, rng),
            bias,
            hidden,
        }
    }

    /// Hidden state size.
    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// One step from state `(h, c)`, returning the new `(h, c)`.
    pub fn step(&self, x: &Var, (h, c): (&Var, &Var)) -> (Var, Var) {
        let hs = self.hidden;
        let gates = x
            .matmul(&self.w_ih)
            .add(&h.matmul(&self.w_hh))
            .add(&self.bias);
        let i = gates.narrow(1, 0, hs).sigmoid();
        let f = gates.narrow(1, hs, hs).sigmoid();
        let g = gates.narrow(1, 2 * hs, hs).tanh();
        let o = gates.narrow(1, 3 * hs, hs).sigmoid();
        let c = f.mul(c).add(&i.mul(&g));
        let h = o.mul(&c.tanh());
        (h, c)
    }

    /// Runs over `[N, T, input]` from `state` (zeros if `None`), returning
    /// all hidden states `[N, T, hidden]` and the final `(h, c)`.
    pub fn forward_sequence(&self, x: &Var, state: Option<(Var, Var)>) -> (Var, (Var, Var)) {
        let input = self.w_ih.value().shape()[0];
        let (n, t) = check_sequence(x, input, "Lstm");
        let (mut h, mut c) = state.unwrap_or_else(|| {
            let zeros = || Var::constant(Tensor::full_on(&[n, self.hidden], 0.0, &x.value()));
            (zeros(), zeros())
        });
        let mut outputs = Vec::with_capacity(t);
        for step in 0..t {
            (h, c) = self.step(&time_step(x, step), (&h, &c));
            outputs.push(h.clone());
        }
        (Var::stack(&outputs, 1), (h, c))
    }
}

impl Module for Lstm {
    fn forward(&self, input: &Var) -> Var {
        self.forward_sequence(input, None).0
    }

    fn parameters(&self) -> Vec<Var> {
        vec![self.w_ih.clone(), self.w_hh.clone(), self.bias.clone()]
    }
}
