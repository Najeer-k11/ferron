# Ferron

**Machine intelligence, forged in Rust.**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](https://www.rust-lang.org)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](Cargo.toml)
[![unsafe: CUDA FFI only](https://img.shields.io/badge/unsafe-CUDA%20FFI%20only-success.svg)](#gpu)
[![CUDA](https://img.shields.io/badge/GPU-CUDA-76B900.svg)](#gpu)

Ferron is a machine learning stack built from scratch in Rust. There are no
external crates at all — no BLAS, no `rand`, no thread pool, no CUDA
wrapper: every tensor kernel, gradient rule, layer, optimizer, classical
algorithm and GPU kernel is written by hand on top of `std`. `unsafe` is
forbidden everywhere except one module, the hand-written CUDA FFI boundary.
The whole stack is meant to be read, understood and extended.

```rust
use ferron::prelude::*;

let mut rng = Rng::new(0);
let model = Sequential::new()
    .add(Conv2d::new(1, 8, 3, &mut rng).padding(1))
    .add(ReLU)
    .add(MaxPool2d::new(2))
    .add(Flatten)
    .add(Linear::new(8 * 14 * 14, 10, &mut rng));
let mut opt = Adam::new(model.parameters(), 1e-3);

for (x, y) in DataLoader::new(&train, 64).shuffle(0).iter() {
    opt.zero_grad();
    let loss = loss::cross_entropy(&model.forward(&Var::constant(x)), &labels(&y));
    loss.backward();
    opt.step();
}
```

## Architecture

```
coder               a Dart code-completion GPT trained from scratch, a local
│                   completion server and a VS Code extension (see below)
storyteller         a small GPT trained from scratch on TinyStories (see below)
ferron              facade: re-exports, prelude, examples
├── ferron-models   GPT-2 (loads Hugging Face safetensors checkpoints),
│                   fused attention, KV-cached generation, greedy / top-k
│                   sampling
├── ferron-text     byte-level BPE tokenizer (GPT-2 vocab.json/merges.txt),
│                   hand-written equivalent of GPT-2's pre-tokenizer regex,
│                   BPE vocabulary trainer
├── ferron-cuda     GPU backend: own CUDA driver/NVRTC bindings (dlopen),
│                   hand-written kernels (SGEMM, BF16 tensor-core GEMM and
│                   attention, fused LayerNorm), GpuTensor, matmul offload
├── ferron-plot     training history (CSV), line charts, heatmaps /
│                   confusion matrices → SVG or interactive HTML
├── ferron-ml       linear/ridge & logistic regression, k-means++, PCA,
│                   CART decision trees, k-NN, metrics
├── ferron-optim    SGD (momentum, weight decay), Adam/AdamW, RMSprop,
│                   LR schedules (step, exponential, cosine, warm-up), clipping,
│                   saving/restoring Adam state for exact resume
├── ferron-nn       Module trait (train/eval, buffers), Linear, Conv2d,
│                   Max/AvgPool2d, Dropout, BatchNorm, LayerNorm, Embedding,
│                   RNN, LSTM, GELU (fused with the bias add), multi-head and
│                   fused attention, Transformer encoder and decoder blocks,
│                   padding masks, losses, init, save/load
├── ferron-data     Dataset, DataLoader, IDX/MNIST & CSV readers,
│                   StandardScaler, train/test split
├── ferron-autograd reverse-mode autodiff, no_grad, custom ops, gradcheck
└── ferron-tensor   n-d f32 tensors: broadcasting, reductions, batched matmul,
                    im2col convolution, linalg (solve, Cholesky, eigh),
                    binary tensor files, safetensors read (F16, BF16, F8,
                    ints, ... → f32) and write (F32, BF16), simulated
                    integer quantization, JSON parser, PRNG, threading,
                    device placement
```

### Performance

Matrix multiplication follows the GotoBLAS/BLIS structure in safe Rust:
cache blocking, packed A and B panels, and a register-tiled micro-kernel
that the compiler vectorizes: 6×16 with explicit fused multiply-adds on
CPUs with AVX2 + FMA, 4×8 otherwise. Large products pack both operands
once and let threads pull tiles from a shared queue, so faster cores on
hybrid CPUs do more of the work; smaller ones split rows across threads.
On an i7-13620H (16 threads), 1024×1024:

| | single thread | all threads |
|---|---|---|
| naive i-j-p loop | 0.9 GFLOP/s | — |
| loops reordered (i-p-j) | 34 GFLOP/s | — |
| Ferron, baseline x86-64 target | 44 GFLOP/s | 263 GFLOP/s |
| Ferron, `target-cpu=native` (the default here) | 143 GFLOP/s | 521 GFLOP/s |

`.cargo/config.toml` builds for the host CPU. For binaries that must run
on other machines, build with `RUSTFLAGS="" cargo build --release`. The
`matmul_ladder` example times each optimization step side by side.

Convolution kernels are parallel over images and copy contiguous slices.
Broadcasting iterates over coalesced runs instead of single elements, and
large tensor buffers are recycled through a per-thread pool to avoid
page-fault churn. Thread count defaults to all cores; override with
`FERRON_NUM_THREADS` or `ferron::tensor::set_num_threads`.

### GPU

`ferron-cuda` binds the CUDA driver API and NVRTC by hand, loads them at
runtime (so Ferron builds anywhere and simply reports CUDA as unavailable
where there is none), and compiles its CUDA C kernels to machine code for
the exact GPU on first use.

Ordinary tensors can live on the GPU, so autograd, every layer and every
optimizer run there unchanged:

```rust
let gpu = ferron::cuda::Device::new(0)?;
model.to_device(&gpu);                      // parameters and buffers
let mut opt = Adam::new(model.parameters(), 1e-3);
for (x, y) in loader.iter() {
    opt.zero_grad();
    let logits = model.forward(&Var::constant(x.to_device(&gpu)));
    loss::cross_entropy(&logits, &labels(&y)).backward();
    opt.step();                             // one fused kernel per parameter
}
```

`ferron-tensor` defines a small `Backend` trait; operations whose operands
live on a device are offered to it (broadcasting element-wise ops,
reductions, batched matmul, strided copies, concat/pad, im2col/col2im, max
pooling, fused SGD/Adam/RMSprop steps). Anything a backend has no kernel
for runs on the CPU automatically, so every operation works everywhere and
the backend only decides what is fast. `ferron_tensor::device::transfers()`
counts host↔device copies, to confirm a workload stays on the GPU — a
training step above uploads the targets and downloads nothing.

On an RTX 4060 Laptop GPU:

| | CPU (16 threads) | GPU |
|---|---|---|
| 2048² SGEMM | 603 GFLOP/s | 3.3 TFLOP/s |
| MNIST CNN, one epoch (`mnist --cnn --gpu`) | 8.4 s | 0.4 s |
| MNIST CNN, one epoch, batch 512 | — | 0.3 s |
| MNIST MLP, one epoch (`mnist --gpu`) | 0.9 s | 0.2 s |

What makes small models fast on the GPU:

- **Shape-adaptive SGEMM.** Tile height and width are each picked from 16,
  32 or 64. When a product has too few output tiles to fill the GPU (thin
  backward-pass products, e.g. `[64×784]·[784×10]`), K is split across
  blocks and the partial results are summed in a fixed order, so results
  stay deterministic. The next K-slice is prefetched into registers while
  the current one is multiplied.
- **No transpose copies.** `matmul_tn` (Aᵀ·B) and `matmul_nt` (A·Bᵀ) pass
  strides to the kernel instead of materializing the transpose; autograd's
  matmul backward uses them.
- **Fused log-softmax.** Forward and backward are one kernel each (softmax
  on a device is `exp(log_softmax)`), instead of about six primitives each.
- **Cheap broadcasting.** Element-wise kernels index through a fully
  unrolled stride loop that stays in registers, with a direct path for
  same-shape operands.

What makes transformers fast on the GPU:

- **Wide-tile SGEMM.** Dimensions of 96 and up use 64×128, 128×64 or
  128×128 tiles with 8×8 outputs per thread and `float4` shared-memory
  reads: 3.0 → 5.9 TFLOP/s on GPT training shapes
  (`bench_gemm_shapes`).
- **Fused attention.** `Tensor::attention` runs an online-softmax forward
  that never stores the score matrix and skips tiles past the causal
  diagonal, and a deterministic two-kernel backward that recomputes the
  probabilities from the saved log-sum-exp. It reads Q, K and V straight
  from the fused QKV projection and writes the heads merged, so there are
  no split or merge copies; queries may be the last positions of a longer
  key/value cache. On the CPU the same op runs as ordinary tensor ops.
- **Fused LayerNorm and bias + GELU.** One kernel forward, one for the
  input gradient plus a deterministic chunked reduction for the parameter
  gradients.
- **An idle CPU.** The CUDA context blocks instead of spin-waiting while
  the GPU works (the driver default kept one core at full clock for the
  whole of training; `FERRON_CUDA_SPIN=1` restores it), cross-entropy
  gathers target log-probabilities instead of building a dense one-hot
  matrix on the host, and embedding gradients group only the rows they
  touch.

#### Mixed precision (BF16)

Like PyTorch's `set_float32_matmul_precision`, BF16 is opt-in and only
changes how matrix products are computed: tensors, master weights and Adam
state stay FP32; GEMM and attention inputs are rounded to BF16 inside the
kernels (`mma.sync` tensor-core instructions) and accumulate in FP32. BF16
has FP32's exponent range, so no loss scaling is needed.

```rust
use ferron::cuda::MatmulPrecision;
gpu.set_matmul_precision(MatmulPrecision::Bf16); // false before compute capability 8.0
```

One training micro-step of a 17.3M-parameter GPT (2 × 1024 tokens, 16k
vocabulary) on an RTX 4060 Laptop GPU:

| | ms | tokens/s |
|---|---|---|
| FP32, before the changes above | 154 | 13,300 |
| FP32 | 69 | 29,700 |
| BF16 tensor cores | 33 | 62,000 |

Two 150-step runs from the same seed track each other within 0.01 loss
(final validation 5.388 BF16 vs 5.381 FP32). Tensors themselves are still
FP32; a BF16 tensor type that would halve activation memory is not done
yet.

For hand-tuned pipelines, `GpuTensor` exposes the kernels directly
(`mnist_gpu` trains an MLP with a hand-written backward pass at 0.1 s per
epoch), and `enable_matmul_offload` sends every large host `matmul` to the
GPU.

## Examples

```sh
cargo run --release --example xor                # MLP solves XOR
cargo run --release --example linear_regression  # SGD recovers y = 3x − 2
cargo run --release --example spiral             # 3-class spirals, ~99.5%, plots
./scripts/download_mnist.sh                      # once
cargo run --release --example mnist              # MLP, ~97% after 1 epoch
cargo run --release --example mnist -- --cnn     # CNN, ~98% after 2 epochs
cargo run --release --example mnist -- --cnn --gpu  # the same CNN on a CUDA GPU
cargo run --release --example mnist -- --cnn --gpu --batch 256
cargo run --release --example sine_lstm          # LSTM time-series forecast
cargo run --release --example transformer_sort   # Transformer sorts digits (99.9%)
cargo run --release --example seq2seq_numbers -- --gpu  # text to text, see below
cargo run --release --example classical_ml       # regression, trees, k-NN, k-means, PCA
cargo run --release --example bench_matmul       # GEMM throughput
cargo run --release --example matmul_ladder      # naive loop → tuned kernel, step by step
cargo run --release --example bench_gpu          # GPU vs CPU GEMM
cargo run --release --example mnist_gpu          # MLP trained on the GPU, ~97.5%
./scripts/download_gpt2.sh                       # once, ~550 MB
cargo run --release --example gpt2 -- "The meaning of life is" --top-k 40 --gpu
```

### Pretrained GPT-2

Ferron loads OpenAI's GPT-2 small (124M parameters) straight from Hugging
Face's `model.safetensors`, tokenizes with its own byte-level BPE and
generates text — every piece written here:

```rust
use ferron::models::{Gpt2, Sampling};
use ferron::tensor::safetensors::SafeTensors;
use ferron::text::BpeTokenizer;

let tok = BpeTokenizer::gpt2("data/gpt2")?;
let model = Gpt2::from_safetensors(&SafeTensors::read("data/gpt2/model.safetensors")?)?;
let ids: Vec<usize> = tok.encode("I enjoy walking with my cute dog").iter().map(|&t| t as usize).collect();
let new = model.generate(&ids, 20, Sampling::Greedy, &mut Rng::new(0));
// ", but I'm not sure if I'll ever be able to walk with my dog. I'm"
```

How it is checked:

- **Tokenizer** — identical to OpenAI's `tiktoken` on 77,757 strings /
  1.98M tokens (the repo's text plus 30,000 adversarial random strings and a
  code-point sweep): `scripts/check_tokenizer_tiktoken.py`. Letters are
  matched by Unicode general category (`\p{L}`), from a table generated with
  `scripts/gen_unicode_letters.py`, since `char::is_alphabetic` is wider.
- **Model** — compared with an independent float64 numpy implementation
  (`scripts/gpt2_reference.py`): largest logit difference 1.8 × 10⁻⁴, and
  identical 20-token greedy continuations. The numpy model in turn
  reproduces GPT-2's well-known sample output above.

Generation speed (100 tokens, greedy):

| | tokens/s |
|---|---|
| CPU, no KV cache | 5.1 |
| CPU, KV cache | 16.4 |
| CPU, KV cache + copy-free tied output layer | 37 |
| RTX 4060 Laptop, KV cache | 219 |

On the CPU, decoding one token at a time is bound by memory bandwidth
(~500 MB of weights read per token). The tied output layer `x · wteᵀ` runs as
dot products over contiguous rows of the 154 MB embedding instead of
transposing it on every step.

### Plotting training runs

`ferron-plot` records metrics during training and draws them, with no
dependencies and no network access needed to view the result:

```rust
use ferron::plot::{Format, Heatmap, History, Report};

let mut history = History::new();
// in the training loop:
history.log("train", epoch, train_loss);
history.log("test", epoch, test_loss);
history.log("accuracy", epoch, accuracy);

Report::new("MNIST CNN")
    .chart(history.chart("Loss", &["train", "test"]).x_label("Epoch").log_y())
    .chart(history.chart("Accuracy", &["accuracy"]).x_label("Epoch").format(Format::Percent))
    .chart(Heatmap::confusion_matrix("Confusion matrix", &cm, &digits))
    .save("target/plots/run.html")?;
history.save_csv("target/plots/run.csv")?;   // History::load_csv to plot later
```

The HTML report is one self-contained file: hovering (or focusing a chart and
using the arrow keys) shows every series' value at that point, each chart has
a table view, and light/dark mode follows the system with a toggle. Each
chart also renders to a standalone SVG (`save_svg(path, Theme::Light)`).
Colors come from a palette validated for color-vision deficiencies; a chart
holds at most eight series, and loss and accuracy go in separate charts rather
than sharing two y axes. `spiral` writes an example to `target/plots/`.

### Text to text: `seq2seq_numbers`

An encoder–decoder Transformer (2 + 2 layers, 242k parameters) learns to
write numbers out in English, character by character:
`40712 → forty thousand seven hundred twelve`. It trains with teacher
forcing and a padding-aware loss, then translates 1000 three- to five-digit
numbers it never saw in training by greedy decoding.

| | CPU | RTX 4060 Laptop |
|---|---|---|
| one training step (batch 128) | 480 ms | 14 ms |
| 3000 steps | ~25 min (est.) | 43 s |
| exact matches on unseen numbers | | 99.7% |

Embedding lookups and their gradients run on the GPU (a deterministic
scatter-add: each table row sums its contributions in a fixed order), so
the whole step stays on the device.

### Training a language model from scratch: `storyteller`

`storyteller/` trains a small GPT on TinyStories-Instruct (Eldan & Li,
2023; CDLA-Sharing-1.0): instructions in (words to use, features, a
summary), a story out, or a story in and its summary out.

```sh
./scripts/download_tinystories.sh                     # once, ~2.7 GB
cargo run --release -p storyteller --bin prepare      # tokenizer + token files, ~8 s
cargo run --release -p storyteller --bin train -- --preset base --steps 20000
```

`prepare` learns a 4096-token BPE vocabulary with Ferron's own trainer and
encodes the 2.7 GB of text into 659M tokens. `train` checkpoints every 500
steps and resumes bit-exactly when restarted (`touch runs/base/STOP` stops
it cleanly; `--minutes N` limits a session). A temperature guard pauses
training while the GPU is above 70 °C or the CPU above 85 °C
(`--max-gpu-temp`, `--max-cpu-temp`). Each run directory gets
`history.csv`, a `loss.svg` chart and `samples.txt`, a story generated at
every evaluation.

Measured throughput on an RTX 4060 Laptop GPU (8 GB), FP32, 512-token
context, before any temperature pauses (measured before the GPU speed-ups
and BF16 described above):

| preset | parameters | tokens/s | 20,000 steps (328M tokens) |
|---|---|---|---|
| `small` | 12.4M | ~20,000 | ~4.5 h |
| `base` | 27.6M | ~11,100 | ~8.2 h |

No model has been trained to completion yet, and the `generate`
binary is still to come.

### Code completion in VS Code: `coder`

`coder/` trains a small GPT on Dart and serves it as inline completions in
VS Code, entirely on the local machine:

```sh
cargo run --release -p coder --bin collect     # gather Dart sources
cargo run --release -p coder --bin prepare     # 16k-token code BPE + token files
cargo run --release -p coder --bin train -- --stage pretrain --bf16
cargo run --release -p coder --bin train -- --stage finetune --bf16 --eval-every 25
cargo run --release -p coder --bin serve       # http://127.0.0.1:8737
coder/vscode/build_vsix.sh --install           # the Ferron Coder extension
```

- **`collect`** gathers public code (the Flutter SDK and the newest version
  of each pub-cache package) and your own projects into corpora, one file
  per example headed `// file: <package>/<path>`. Generated files, data
  files, files containing credentials and duplicates are skipped;
  `files.tsv` records every file's fate. 10% of your files are held out.
- **`train`** pretrains on public code, then fine-tunes on yours from the
  best pretrained weights. Both stages are scored by the loss on your
  held-out files and keep the best weights in `best.safetensors`; resume,
  `STOP`, `--minutes` and the temperature guard work as in `storyteller`.
  Presets: `tiny` (2.5M), `small` (17M), `base` (34M), all with a
  1024-token context.
- **Completion** is greedy, one line by default, with token healing (a
  prompt ending mid-word, `setSt|`, still gets the natural `setState`
  token) and a confidence (mean token log-probability).
- **`serve`** is a small HTTP/1.1 server on `std::net` (`GET /health`,
  `POST /complete`). It listens on 127.0.0.1 only and rejects requests a
  web page could make. It runs on the CPU by default so the GPU can sleep;
  `--gpu` is about 10× faster. `complete FILE --line N --col C` does the
  same from the command line.
- **The extension** (`coder/vscode/`, plain JavaScript without npm
  dependencies) shows grey inline suggestions after a typing pause, with a
  status-bar toggle; see [its README](coder/vscode/README.md).
- **`quantize`** makes smaller weights. `--save-bf16 OUT.safetensors`
  writes them in half the space (69 → 35 MB for `small`; `serve --weights`
  loads the file, expanded to FP32 in memory). `--compare` measures BF16
  and simulated INT8 weights (`--bits 8,4` for more) against the originals
  on your held-out files: loss, and exact rest-of-line predictions at the
  same cursor positions. There are no integer kernels yet, so INT8 is a
  quality measurement only.

The `small` model on an RTX 4060 Laptop GPU with `--bf16`: pretraining on
46M tokens of public Dart ran 2,800 steps in 30 minutes at
~62k tokens/s without a single cooling pause, and fine-tuning on 1.1M
tokens of the author's code took 4 minutes, bringing the held-out loss
from 2.23 to 1.63. On 200 held-out positions, the rest of the line is
predicted exactly 23.5% of the time, and 53% of the time among the
suggestions with confidence ≥ −0.5.

## Testing

```sh
FERRON_REQUIRE_GPU=1 cargo test --workspace   # drop the variable on CPU-only machines
```

Every differentiable op and layer is checked against central finite
differences (`ferron_autograd::gradcheck`). Conv kernels are checked against
a direct convolution and `col2im` is verified as the exact adjoint of
`im2col`. The tiled GEMM is checked against a reference on ragged shapes.
The safetensors reader, BPE tokenizer and GPT-2 are checked against
independent implementations (numpy, `tiktoken`); tests that need the
downloaded GPT-2 files skip without them.
End-to-end tests assert that real models learn. Every GPU kernel, and the loss
and gradients of whole models (MLP, CNN with BatchNorm, LSTM, Transformer,
encoder–decoder with embeddings and padding masks),
are checked against the CPU; those tests pass vacuously without a GPU,
so set `FERRON_REQUIRE_GPU=1` on machines that have one. Fused attention
is checked against an element-wise f64 reference and finite differences,
and the BF16 kernels against FP32. The VS Code extension's logic has its
own tests: `node --test coder/vscode/`.

## Roadmap

- [x] Convolutions (`Conv2d`, pooling) and an MNIST example
- [x] `Dropout`, `BatchNorm`/`LayerNorm`, train/eval mode
- [x] `Embedding`, RNN/LSTM, attention
- [x] Data loading: `Dataset` / `DataLoader`, CSV and IDX readers
- [x] Model serialization (save/load parameters)
- [x] LR schedulers, gradient clipping, RMSprop
- [x] Performance: blocked/tiled GEMM, SIMD, multithreading
- [x] Classical ML: linear/logistic regression, k-means, PCA, decision trees
- [x] GPU backend (CUDA)
- [x] Plotting: training history, loss/accuracy curves, confusion matrices
- [x] safetensors reader/writer (Hugging Face weight files)
- [x] Byte-level BPE tokenizer + pretrained GPT-2 small inference
- [x] Fused attention, LayerNorm and bias + GELU kernels
- [x] Mixed precision: BF16 tensor-core matmul and attention
- [x] Code completion: a Dart GPT, local server and VS Code extension
- [ ] BF16 tensor storage (half the activation memory)
- [ ] `storyteller` trained to completion, with a `generate` binary

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in Ferron
by you, as defined in the Apache-2.0 license, shall be dual licensed as
above, without any additional terms or conditions.
