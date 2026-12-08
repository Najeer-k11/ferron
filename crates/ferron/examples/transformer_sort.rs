//! A tiny Transformer encoder learns to sort sequences of digits.
//!
//! Input: 8 random digits. Output at position i: the i-th smallest digit.
//! Solving this needs every position to compare itself with all others —
//! exactly what self-attention provides.
//!
//! cargo run --release --example transformer_sort

use ferron::prelude::*;

const LEN: usize = 8;
const VOCAB: usize = 10;
const DIM: usize = 32;

struct Sorter {
    tokens: Embedding,
    positions: Embedding,
    blocks: Vec<TransformerBlock>,
    head: Linear,
}

impl Sorter {
    fn new(rng: &mut Rng) -> Self {
        Self {
            tokens: Embedding::new(VOCAB, DIM, rng),
            positions: Embedding::new(LEN, DIM, rng),
            blocks: (0..2)
                .map(|_| TransformerBlock::new(DIM, 4, 64, rng))
                .collect(),
            head: Linear::new(DIM, VOCAB, rng),
        }
    }

    /// `[N, LEN]` digit ids → `[N·LEN, VOCAB]` logits.
    fn forward(&self, digits: &Tensor) -> Var {
        let n = digits.shape()[0];
        let pos = self.positions.lookup(&(0..LEN).collect::<Vec<_>>());
        let mut x = self
            .tokens
            .forward(&Var::constant(digits.clone()))
            .add(&pos);
        for block in &self.blocks {
            x = block.forward(&x);
        }
        self.head.forward(&x).reshape(&[n * LEN, VOCAB])
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.tokens.parameters();
        p.extend(self.positions.parameters());
        p.extend(self.blocks.iter().flat_map(|b| b.parameters()));
        p.extend(self.head.parameters());
        p
    }
}

/// `n` random sequences and their sorted versions (flattened).
fn batch(n: usize, rng: &mut Rng) -> (Tensor, Vec<usize>) {
    let mut xs = Vec::with_capacity(n * LEN);
    let mut ys = Vec::with_capacity(n * LEN);
    for _ in 0..n {
        let mut seq: Vec<usize> = (0..LEN).map(|_| rng.below(VOCAB)).collect();
        xs.extend(seq.iter().map(|&d| d as f32));
        seq.sort_unstable();
        ys.extend(seq);
    }
    (Tensor::new(xs, &[n, LEN]), ys)
}

fn main() {
    let mut rng = Rng::new(0);
    let model = Sorter::new(&mut rng);
    println!(
        "transformer with {} parameters",
        model
            .parameters()
            .iter()
            .map(|p| p.value().numel())
            .sum::<usize>()
    );
    let mut opt = Adam::new(model.parameters(), 3e-3);

    for step in 1..=1500 {
        let (x, y) = batch(64, &mut rng);
        opt.zero_grad();
        let loss = loss::cross_entropy(&model.forward(&x), &y);
        loss.backward();
        opt.step();
        if step % 250 == 0 {
            println!("step {step:>4}  loss {:.4}", loss.item());
        }
    }

    let (x, y) = batch(1000, &mut rng);
    let logits = no_grad(|| model.forward(&x));
    let pred = logits.value().argmax_axis(-1);
    let token_acc = metrics::accuracy(&logits.value(), &y);
    let seq_acc = pred
        .chunks(LEN)
        .zip(y.chunks(LEN))
        .filter(|(p, t)| p == t)
        .count() as f32
        / 1000.0;
    println!(
        "\nheld-out: {:.1}% of digits and {:.1}% of whole sequences sorted correctly",
        token_acc * 100.0,
        seq_acc * 100.0
    );
    for (input, output) in x.data().chunks(LEN).zip(pred.chunks(LEN)).take(3) {
        let input: Vec<usize> = input.iter().map(|&d| d as usize).collect();
        println!("  {input:?} -> {output:?}");
    }
}
