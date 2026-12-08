//! Text to text: an encoder–decoder Transformer learns to write numbers
//! out in English, one character at a time.
//!
//!   "40712"  →  "forty thousand seven hundred twelve"
//!
//! The source is a string of digits, the target a string of letters, and
//! the two have different vocabularies and lengths. The model is trained
//! with teacher forcing and evaluated by greedy decoding on 1000 three- to
//! five-digit numbers it never saw during training, so a correct answer
//! means it learned the rules (place values, teens, hyphenated tens), not
//! the examples. (One- and two-digit numbers are all used for training:
//! "seven" or "forty-two" are vocabulary to be seen, not rules to infer.)
//!
//! cargo run --release --example seq2seq_numbers             # on the CPU
//! cargo run --release --example seq2seq_numbers -- --gpu    # on a CUDA GPU
//! cargo run --release --example seq2seq_numbers -- --gpu --steps 4000

use std::collections::HashSet;
use std::time::Instant;

use ferron::cuda::Device;
use ferron::nn::padding_mask;
use ferron::prelude::*;

/// Numbers below this are in scope (up to five digits).
const LIMIT: usize = 100_000;
const SRC_LEN: usize = 5;
const DIM: usize = 64;
const HEADS: usize = 4;
const HIDDEN: usize = 256;
const LAYERS: usize = 2;
const BATCH: usize = 128;

// Token ids shared by both vocabularies.
const PAD: usize = 0;
const BOS: usize = 1;
const EOS: usize = 2;
/// Target characters after PAD, BOS and EOS.
const LETTERS: &str = " -abcdefghijklmnopqrstuvwxyz";
const SRC_VOCAB: usize = 1 + 10; // PAD, digits
const TGT_VOCAB: usize = 3 + LETTERS.len();

// ---------------------------------------------------------------------------
// The task
// ---------------------------------------------------------------------------

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

/// English words for `n < 1000`, `n > 0`.
fn below_thousand(n: usize) -> String {
    let mut parts = Vec::new();
    if n >= 100 {
        parts.push(format!("{} hundred", ONES[n / 100]));
    }
    match n % 100 {
        0 => {}
        r @ 1..20 => parts.push(ONES[r].to_string()),
        r if r % 10 == 0 => parts.push(TENS[r / 10].to_string()),
        r => parts.push(format!("{}-{}", TENS[r / 10], ONES[r % 10])),
    }
    parts.join(" ")
}

/// English words for `n < 1 000 000`.
fn words(n: usize) -> String {
    match (n / 1000, n % 1000) {
        (0, 0) => "zero".into(),
        (0, low) => below_thousand(low),
        (high, 0) => format!("{} thousand", below_thousand(high)),
        (high, low) => format!("{} thousand {}", below_thousand(high), below_thousand(low)),
    }
}

fn src_ids(n: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = n
        .to_string()
        .bytes()
        .map(|b| 1 + (b - b'0') as usize)
        .collect();
    ids.resize(SRC_LEN, PAD);
    ids
}

fn tgt_ids(text: &str) -> Vec<usize> {
    text.chars()
        .map(|c| {
            3 + LETTERS
                .find(c)
                .expect("character outside the target vocabulary")
        })
        .collect()
}

fn decode_text(ids: &[usize]) -> String {
    ids.iter()
        .take_while(|&&id| id != EOS && id != PAD)
        .filter_map(|&id| id.checked_sub(3).and_then(|i| LETTERS.chars().nth(i)))
        .collect()
}

/// A number with a uniformly random digit count, so short numbers are as
/// common as long ones.
fn sample(rng: &mut Rng) -> usize {
    let digits = 1 + rng.below(SRC_LEN);
    let low = if digits == 1 {
        0
    } else {
        10usize.pow(digits as u32 - 1)
    };
    low + rng.below(10usize.pow(digits as u32) - low)
}

/// A batch: source ids `[n·SRC_LEN]`, decoder inputs `[n·T]` (BOS + text)
/// and targets `[n·T]` (text + EOS, then PAD, which the loss ignores).
struct Batch {
    n: usize,
    src: Vec<usize>,
    dec_in: Vec<usize>,
    target: Vec<usize>,
}

fn make_batch(numbers: &[usize], t: usize) -> Batch {
    let mut b = Batch {
        n: numbers.len(),
        src: Vec::with_capacity(numbers.len() * SRC_LEN),
        dec_in: Vec::with_capacity(numbers.len() * t),
        target: Vec::with_capacity(numbers.len() * t),
    };
    for &n in numbers {
        let text = tgt_ids(&words(n));
        b.src.extend(src_ids(n));
        let mut input = vec![BOS];
        input.extend(&text);
        input.resize(t, PAD);
        let mut target = text;
        target.push(EOS);
        target.resize(t, PAD);
        b.dec_in.extend(input);
        b.target.extend(target);
    }
    b
}

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

struct Translator {
    src_embed: Embedding,
    tgt_embed: Embedding,
    positions: Embedding,
    encoder: Vec<TransformerBlock>,
    decoder: Vec<TransformerDecoderBlock>,
    norm: LayerNorm,
    head: Linear,
}

impl Translator {
    fn new(max_len: usize, rng: &mut Rng) -> Self {
        Self {
            src_embed: Embedding::new(SRC_VOCAB, DIM, rng),
            tgt_embed: Embedding::new(TGT_VOCAB, DIM, rng),
            positions: Embedding::new(max_len, DIM, rng),
            encoder: (0..LAYERS)
                .map(|_| TransformerBlock::new(DIM, HEADS, HIDDEN, rng))
                .collect(),
            decoder: (0..LAYERS)
                .map(|_| TransformerDecoderBlock::new(DIM, HEADS, HIDDEN, rng))
                .collect(),
            norm: LayerNorm::new(DIM),
            head: Linear::new(DIM, TGT_VOCAB, rng),
        }
    }

    /// Token plus position embeddings: `[n·len]` ids → `[n, len, DIM]`.
    fn embed(&self, table: &Embedding, ids: &[usize], n: usize) -> Var {
        let len = ids.len() / n;
        let pos = self.positions.lookup(&(0..len).collect::<Vec<_>>());
        table.lookup(ids).reshape(&[n, len, DIM]).add(&pos)
    }

    /// Encodes `[n·SRC_LEN]` source ids; also returns the padding mask.
    fn encode(&self, src: &[usize], n: usize) -> (Var, Tensor) {
        let mask = padding_mask(src, n, PAD);
        let mut x = self.embed(&self.src_embed, src, n);
        for block in &self.encoder {
            x = block.forward_masked(&x, Some(&mask));
        }
        (x, mask)
    }

    /// Next-character logits `[n·t, TGT_VOCAB]` for decoder inputs
    /// `[n·t]`, attending to the encoded source.
    fn decode(&self, memory: &Var, mask: &Tensor, dec_in: &[usize], n: usize) -> Var {
        let mut y = self.embed(&self.tgt_embed, dec_in, n);
        for block in &self.decoder {
            y = block.forward_with_memory(&y, memory, Some(mask));
        }
        let t = dec_in.len() / n;
        self.head
            .forward(&self.norm.forward(&y))
            .reshape(&[n * t, TGT_VOCAB])
    }

    /// Greedy decoding: feeds back its own argmax one character at a time.
    fn translate(&self, numbers: &[usize], max_len: usize) -> Vec<String> {
        let n = numbers.len();
        let src: Vec<usize> = numbers.iter().flat_map(|&x| src_ids(x)).collect();
        no_grad(|| {
            let (memory, mask) = self.encode(&src, n);
            let mut seqs: Vec<Vec<usize>> = vec![vec![BOS]; n];
            for t in 1..=max_len {
                let dec_in: Vec<usize> = seqs.iter().flatten().copied().collect();
                let logits = self.decode(&memory, &mask, &dec_in, n);
                // Only the last position's prediction is new.
                let last = logits
                    .value()
                    .reshape(&[n, t, TGT_VOCAB])
                    .narrow(1, t - 1, 1);
                let next = last.argmax_axis(-1);
                for (seq, id) in seqs.iter_mut().zip(next) {
                    seq.push(id);
                }
                if seqs.iter().all(|s| s[1..].contains(&EOS)) {
                    break;
                }
            }
            seqs.iter().map(|s| decode_text(&s[1..])).collect()
        })
    }
}

impl Module for Translator {
    /// Not used directly (the model takes two sequences); see `encode` and
    /// `decode`. Implemented so `to_device`, `num_parameters` etc. work.
    fn forward(&self, _input: &Var) -> Var {
        unimplemented!("use encode + decode")
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.src_embed.parameters();
        p.extend(self.tgt_embed.parameters());
        p.extend(self.positions.parameters());
        p.extend(self.encoder.iter().flat_map(|b| b.parameters()));
        p.extend(self.decoder.iter().flat_map(|b| b.parameters()));
        p.extend(self.norm.parameters());
        p.extend(self.head.parameters());
        p
    }
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

fn main() {
    let mut gpu = false;
    let mut steps = 3000;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--gpu" => gpu = true,
            "--steps" => steps = it.next().and_then(|v| v.parse().ok()).expect("--steps N"),
            other => panic!("unknown argument {other}"),
        }
    }

    // Longest target (text + EOS) over the whole range, e.g. 77 777.
    let t = (0..LIMIT).map(|n| words(n).len()).max().unwrap() + 1;
    let mut rng = Rng::new(0);
    // Held-out numbers (three to five digits) never appear in training.
    let held_out: Vec<usize> = {
        let mut set = HashSet::new();
        while set.len() < 1000 {
            set.insert(100 + rng.below(LIMIT - 100));
        }
        let mut v: Vec<usize> = set.into_iter().collect();
        v.sort_unstable();
        v
    };
    let excluded: HashSet<usize> = held_out.iter().copied().collect();

    let model = Translator::new(SRC_LEN.max(t), &mut rng);
    let device = gpu.then(|| {
        Device::new(0).unwrap_or_else(|e| {
            eprintln!("--gpu: {e}");
            std::process::exit(1);
        })
    });
    if let Some(d) = &device {
        model.to_device(d);
    }
    println!(
        "encoder–decoder Transformer, {} parameters, targets up to {} characters, on {}",
        model.num_parameters(),
        t - 1,
        device
            .as_ref()
            .map_or("the CPU".to_string(), |d| d.name().to_string())
    );

    let mut opt = Adam::new(model.parameters(), 1e-3);
    let schedule = Warmup::new(200, CosineAnnealing::new(1e-3, 5e-5, steps));
    let start = Instant::now();
    let (mut running, mut count) = (Tensor::scalar(0.0), 0);
    for step in 1..=steps {
        let numbers: Vec<usize> = std::iter::repeat_with(|| sample(&mut rng))
            .filter(|n| !excluded.contains(n))
            .take(BATCH)
            .collect();
        let b = make_batch(&numbers, t);
        opt.set_lr(schedule.lr(step));
        opt.zero_grad();
        let (memory, mask) = model.encode(&b.src, b.n);
        let logits = model.decode(&memory, &mask, &b.dec_in, b.n);
        let loss = loss::cross_entropy_ignoring(&logits, &b.target, PAD);
        loss.backward();
        opt.step();
        // Kept as a tensor: reading it every step would stall the GPU.
        running = running.add(&loss.value());
        count += 1;
        if step % 250 == 0 {
            println!(
                "step {step:>5}  loss {:.4}  ({:.1}s)",
                running.item() / count as f32,
                start.elapsed().as_secs_f32()
            );
            (running, count) = (Tensor::scalar(0.0), 0);
        }
    }
    let train_time = start.elapsed().as_secs_f32();

    let start = Instant::now();
    let outputs: Vec<String> = held_out
        .chunks(250)
        .flat_map(|chunk| model.translate(chunk, t))
        .collect();
    let correct = held_out
        .iter()
        .zip(&outputs)
        .filter(|(n, out)| words(**n) == **out)
        .count();
    println!(
        "\ntrained in {train_time:.1}s; translated 1000 unseen numbers in {:.1}s",
        start.elapsed().as_secs_f32()
    );
    println!(
        "exact matches on unseen numbers: {correct}/1000 ({:.1}%)",
        correct as f32 / 10.0
    );
    for digits in 3..=SRC_LEN {
        let (right, total) = held_out
            .iter()
            .zip(&outputs)
            .filter(|(n, _)| n.to_string().len() == digits)
            .fold((0, 0), |(r, t), (n, out)| {
                (r + usize::from(words(*n) == *out), t + 1)
            });
        println!("  {digits} digits: {right}/{total}");
    }
    println!();
    for i in (0..held_out.len()).step_by(125) {
        let (n, out) = (held_out[i], &outputs[i]);
        let mark = if words(n) == *out { "✓" } else { "✗" };
        println!("  {mark} {n:>5} → {out}");
    }
    let wrong: Vec<_> = held_out
        .iter()
        .zip(&outputs)
        .filter(|(n, out)| words(**n) != **out)
        .take(3)
        .collect();
    for (n, out) in wrong {
        println!("  ✗ {n:>5} → {out}   (expected: {})", words(*n));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_numbers() {
        assert_eq!(words(0), "zero");
        assert_eq!(words(15), "fifteen");
        assert_eq!(words(40), "forty");
        assert_eq!(words(42), "forty-two");
        assert_eq!(words(100), "one hundred");
        assert_eq!(words(1000), "one thousand");
        assert_eq!(words(40712), "forty thousand seven hundred twelve");
        assert_eq!(
            words(99999),
            "ninety-nine thousand nine hundred ninety-nine"
        );
        assert_eq!(decode_text(&tgt_ids("forty-two")), "forty-two");
    }
}
