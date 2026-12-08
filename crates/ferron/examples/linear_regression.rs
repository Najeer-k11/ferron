//! Recover `y = 3x − 2` from noisy samples with SGD + momentum — the
//! smallest possible end-to-end training loop.
//!
//! cargo run --release --example linear_regression

use ferron::prelude::*;

fn main() {
    let mut rng = Rng::new(1);
    let n = 256;
    let x = Tensor::rand(&[n, 1], -1.0, 1.0, &mut rng);
    let noise = Tensor::randn(&[n, 1], 0.0, 0.1, &mut rng);
    let y = &(&(&x * 3.0) - 2.0) + &noise;

    let model = Linear::new(1, 1, &mut rng);
    let mut opt = Sgd::new(model.parameters(), 0.05).momentum(0.9);

    for epoch in 1..=50 {
        for idx in rng.permutation(n).chunks(32) {
            let xb = Var::constant(x.select_rows(idx));
            let yb = Var::constant(y.select_rows(idx));
            opt.zero_grad();
            loss::mse_loss(&model.forward(&xb), &yb).backward();
            opt.step();
        }
        if epoch % 10 == 0 {
            println!(
                "epoch {epoch:>2}  w = {:.4}  b = {:.4}",
                model.weight.value().item(),
                model.bias.as_ref().unwrap().value().item()
            );
        }
    }
    println!("target: w = 3.0000  b = -2.0000");
}
