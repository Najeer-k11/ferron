//! Learn XOR — the classic problem a single linear layer cannot solve.
//!
//! cargo run --release --example xor

use ferron::prelude::*;

fn main() {
    let mut rng = Rng::new(42);

    let x = Var::constant(Tensor::from_slice(
        &[0., 0., 0., 1., 1., 0., 1., 1.],
        &[4, 2],
    ));
    let y = Var::constant(Tensor::from_slice(&[0., 1., 1., 0.], &[4, 1]));

    let model = Sequential::new()
        .add(Linear::new(2, 8, &mut rng))
        .add(Tanh)
        .add(Linear::new(8, 1, &mut rng))
        .add(Sigmoid);
    let mut opt = Adam::new(model.parameters(), 0.05);

    for epoch in 0..=500 {
        opt.zero_grad();
        let loss = loss::binary_cross_entropy(&model.forward(&x), &y);
        loss.backward();
        opt.step();
        if epoch % 100 == 0 {
            println!("epoch {epoch:>4}  loss {:.5}", loss.item());
        }
    }

    let pred = no_grad(|| model.forward(&x));
    println!(
        "\ninputs\n{:.0}\npredictions\n{:.3}",
        x.value(),
        pred.value()
    );
}
