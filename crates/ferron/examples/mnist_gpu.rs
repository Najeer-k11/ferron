//! An MNIST MLP trained entirely on the GPU.
//!
//! ./scripts/download_mnist.sh
//! cargo run --release --example mnist_gpu [-- --epochs N --data DIR]
//!
//! Weights, activations and gradients stay in GPU memory; only each
//! mini-batch goes up and (occasionally) a loss value comes back. The
//! backward pass is written out by hand with Ferron's GPU kernels — the
//! transposed products `hᵀ·g` and `g·Wᵀ` read the operands in place.

use std::time::Instant;

use ferron::cuda::{CudaError, Device, GpuTensor};
use ferron::data::mnist;
use ferron::prelude::*;

const HIDDEN: usize = 512;
const BATCH: usize = 128;
const LR: f32 = 0.1;

struct Mlp {
    w1: GpuTensor,
    b1: GpuTensor,
    w2: GpuTensor,
    b2: GpuTensor,
}

impl Mlp {
    fn new(gpu: &Device, rng: &mut Rng) -> Result<Mlp, CudaError> {
        // Kaiming-normal for the ReLU layer, Xavier-ish for the output.
        let w1 = Tensor::randn(&[784, HIDDEN], 0.0, (2.0 / 784.0f32).sqrt(), rng);
        let w2 = Tensor::randn(&[HIDDEN, 10], 0.0, (1.0 / HIDDEN as f32).sqrt(), rng);
        Ok(Mlp {
            w1: GpuTensor::from_tensor(gpu, &w1)?,
            b1: GpuTensor::zeros(gpu, &[HIDDEN])?,
            w2: GpuTensor::from_tensor(gpu, &w2)?,
            b2: GpuTensor::zeros(gpu, &[10])?,
        })
    }

    /// Returns `(hidden activations, logits)`.
    fn forward(&self, x: &GpuTensor) -> Result<(GpuTensor, GpuTensor), CudaError> {
        let h = x.matmul(&self.w1)?.add_row(&self.b1)?.relu()?;
        let logits = h.matmul(&self.w2)?.add_row(&self.b2)?;
        Ok((h, logits))
    }

    /// One SGD step on a batch; returns the per-sample losses (on device).
    fn train_step(&mut self, x: &GpuTensor, y: &GpuTensor) -> Result<GpuTensor, CudaError> {
        let (h, logits) = self.forward(x)?;
        let (losses, g_logits) = logits.cross_entropy(y)?;

        let g_w2 = h.matmul_tn(&g_logits)?; // hᵀ · g
        let g_b2 = g_logits.sum_cols()?;
        let g_h = g_logits.matmul_nt(&self.w2)?; // g · W2ᵀ
        let g_z = g_h.relu_backward(&h)?; // h > 0 exactly where z > 0
        let g_w1 = x.matmul_tn(&g_z)?;
        let g_b1 = g_z.sum_cols()?;

        self.w1.axpy(-LR, &g_w1)?;
        self.b1.axpy(-LR, &g_b1)?;
        self.w2.axpy(-LR, &g_w2)?;
        self.b2.axpy(-LR, &g_b2)?;
        Ok(losses)
    }
}

fn evaluate(model: &Mlp, gpu: &Device, data: &TensorDataset) -> Result<f32, CudaError> {
    let n = data.len();
    let x = GpuTensor::from_tensor(gpu, data.inputs())?.reshape(&[n, 784]);
    let (_, logits) = model.forward(&x)?;
    let predicted = logits.to_tensor()?.argmax_axis(-1);
    let correct = predicted
        .iter()
        .zip(labels(data.targets()))
        .filter(|(p, t)| **p == *t)
        .count();
    Ok(correct as f32 / n as f32)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let epochs: usize = flag("--epochs").map_or(Ok(5), |v| v.parse())?;
    let dir = flag("--data").unwrap_or_else(|| "data/mnist".into());

    let gpu = Device::new(0)?;
    println!("{gpu:?}");
    let normalize = |t: Tensor| t.add_scalar(-mnist::MEAN).mul_scalar(1.0 / mnist::STD);
    let data =
        mnist::load(&dir).map_err(|e| format!("{dir}: {e} (run scripts/download_mnist.sh)"))?;
    let train = data.train.map_inputs(normalize);
    let test = data.test.map_inputs(normalize);

    let mut rng = Rng::new(0);
    let mut model = Mlp::new(&gpu, &mut rng)?;
    let total = Instant::now();
    for epoch in 1..=epochs {
        let start = Instant::now();
        let (mut loss_sum, mut loss_count) = (0.0, 0);
        let mut loader = DataLoader::new(&train, BATCH).shuffle(epoch as u64);
        for (step, (x, y)) in loader.iter().enumerate() {
            let b = y.numel();
            let x = GpuTensor::from_slice(&gpu, x.data(), &[b, 784])?;
            let y = GpuTensor::from_tensor(&gpu, &y)?;
            let losses = model.train_step(&x, &y)?;
            // Reading a loss back forces a sync, so sample sparsely.
            if step % 50 == 0 {
                loss_sum += losses.to_tensor()?.mean_all();
                loss_count += 1;
            }
        }
        gpu.synchronize()?;
        let secs = start.elapsed().as_secs_f64();
        println!(
            "epoch {epoch}: loss {:.4}  test accuracy {:.2}%  ({secs:.2}s)",
            loss_sum / loss_count as f32,
            100.0 * evaluate(&model, &gpu, &test)?
        );
    }
    println!("total {:.2}s", total.elapsed().as_secs_f64());
    Ok(())
}
