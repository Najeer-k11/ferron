//! Handwritten digit recognition on MNIST, with an MLP or a small CNN.
//!
//! ./scripts/download_mnist.sh                       # once, into data/mnist
//! cargo run --release --example mnist               # MLP
//! cargo run --release --example mnist -- --cnn      # convolutional network
//! cargo run --release --example mnist -- --cnn --epochs 3 --data path/to/mnist
//! cargo run --release --example mnist -- --cnn --gpu  # train on a CUDA GPU
//! cargo run --release --example mnist -- --cnn --gpu --batch 256
//!
//! With `--gpu` the only changes to the training code are `model.to_device`
//! and moving each batch: autograd, the layers and Adam all run on the GPU.

use std::time::Instant;

use ferron::cuda::Device;
use ferron::data::mnist;
use ferron::prelude::*;

struct Args {
    cnn: bool,
    gpu: bool,
    batch: usize,
    epochs: usize,
    data: String,
}

fn parse_args() -> Args {
    let mut args = Args {
        cnn: false,
        gpu: false,
        batch: 64,
        epochs: 2,
        data: "data/mnist".into(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--cnn" => args.cnn = true,
            "--gpu" => args.gpu = true,
            "--batch" => args.batch = it.next().and_then(|v| v.parse().ok()).expect("--batch N"),
            "--epochs" => args.epochs = it.next().and_then(|v| v.parse().ok()).expect("--epochs N"),
            "--data" => args.data = it.next().expect("--data DIR"),
            other => panic!("unknown argument {other}"),
        }
    }
    args
}

fn mlp(rng: &mut Rng) -> Sequential {
    Sequential::new()
        .add(Flatten)
        .add(Linear::new(784, 256, rng))
        .add(ReLU)
        .add(Linear::new(256, 10, rng))
}

fn cnn(rng: &mut Rng) -> Sequential {
    Sequential::new()
        .add(Conv2d::new(1, 8, 3, rng).padding(1)) // 8×28×28
        .add(ReLU)
        .add(MaxPool2d::new(2)) // 8×14×14
        .add(Conv2d::new(8, 16, 3, rng).padding(1)) // 16×14×14
        .add(ReLU)
        .add(MaxPool2d::new(2)) // 16×7×7
        .add(Flatten)
        .add(Linear::new(16 * 7 * 7, 10, rng))
}

/// Moves a batch to the GPU when training there.
fn place(x: Tensor, gpu: Option<&Device>) -> Tensor {
    match gpu {
        Some(d) => x.to_device(d),
        None => x,
    }
}

fn evaluate(model: &Sequential, data: &TensorDataset, gpu: Option<&Device>) -> f32 {
    let mut correct = 0.0;
    for (x, y) in DataLoader::new(data, 1000).iter() {
        let logits = no_grad(|| model.forward(&Var::constant(place(x, gpu))));
        correct += metrics::accuracy(&logits.value(), &labels(&y)) * y.numel() as f32;
    }
    correct / data.len() as f32
}

fn main() {
    let args = parse_args();
    let data = match mnist::load(&args.data) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("could not load MNIST: {e}\nrun ./scripts/download_mnist.sh first");
            std::process::exit(1);
        }
    };
    let normalize = |x: Tensor| x.add_scalar(-mnist::MEAN).mul_scalar(1.0 / mnist::STD);
    let train = data.train.map_inputs(normalize);
    let test = data.test.map_inputs(normalize);

    let mut rng = Rng::new(0);
    let model = if args.cnn {
        cnn(&mut rng)
    } else {
        mlp(&mut rng)
    };
    let gpu = args.gpu.then(|| {
        Device::new(0).unwrap_or_else(|e| {
            eprintln!("--gpu: {e}");
            std::process::exit(1);
        })
    });
    if let Some(d) = &gpu {
        model.to_device(d);
    }
    let gpu = gpu.as_ref();
    println!(
        "{} with {} parameters, {} training images in batches of {}, on {}",
        if args.cnn { "CNN" } else { "MLP" },
        model.num_parameters(),
        train.len(),
        args.batch,
        gpu.map_or("the CPU".to_string(), |d| d.name().to_string())
    );

    let mut opt = Adam::new(model.parameters(), 1e-3);
    let mut loader = DataLoader::new(&train, args.batch).shuffle(1);

    for epoch in 1..=args.epochs {
        let start = Instant::now();
        // The running loss stays a tensor (on the GPU, if training there):
        // reading it every step would stall the device each time.
        let (mut sum, mut count) = (Tensor::scalar(0.0), 0);
        for (step, (x, y)) in loader.iter().enumerate() {
            opt.zero_grad();
            let x = Var::constant(place(x, gpu));
            let loss = loss::cross_entropy(&model.forward(&x), &labels(&y));
            loss.backward();
            opt.step();
            sum = sum.add(&loss.value());
            count += 1;
            if (step + 1) % (12800 / args.batch).max(1) == 0 {
                println!(
                    "  step {:>4}  loss {:.4}",
                    step + 1,
                    sum.item() / count as f32
                );
                (sum, count) = (Tensor::scalar(0.0), 0);
            }
        }
        println!(
            "epoch {epoch}: test accuracy {:.2}%  ({:.1}s)",
            evaluate(&model, &test, gpu) * 100.0,
            start.elapsed().as_secs_f32()
        );
    }
}
