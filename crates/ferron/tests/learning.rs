//! End-to-end: the full stack must actually learn.

use ferron::prelude::*;

#[test]
fn learns_xor() {
    let mut rng = Rng::new(42);
    let x = Var::constant(Tensor::from_slice(
        &[0., 0., 0., 1., 1., 0., 1., 1.],
        &[4, 2],
    ));
    let y = Tensor::from_slice(&[0., 1., 1., 0.], &[4, 1]);
    let target = Var::constant(y.clone());

    let model = Sequential::new()
        .add(Linear::new(2, 8, &mut rng))
        .add(Tanh)
        .add(Linear::new(8, 1, &mut rng))
        .add(Sigmoid);
    let mut opt = Adam::new(model.parameters(), 0.05);

    let mut last = f32::INFINITY;
    for _ in 0..500 {
        opt.zero_grad();
        let loss = loss::binary_cross_entropy(&model.forward(&x), &target);
        loss.backward();
        opt.step();
        last = loss.item();
    }
    assert!(last < 0.05, "final loss {last}");
    let pred = no_grad(|| model.forward(&x));
    assert_eq!(metrics::binary_accuracy(&pred.value(), &y), 1.0);
}

#[test]
fn multiclass_classifier_separates_gaussian_blobs() {
    let mut rng = Rng::new(3);
    let centers = [(-2.0, 0.0), (2.0, 0.0), (0.0, 2.5)];
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (c, &(cx, cy)) in centers.iter().enumerate() {
        for _ in 0..50 {
            xs.extend([cx + 0.5 * rng.normal(), cy + 0.5 * rng.normal()]);
            ys.push(c);
        }
    }
    let x = Var::constant(Tensor::new(xs, &[150, 2]));

    let model = Sequential::new()
        .add(Linear::new(2, 16, &mut rng))
        .add(ReLU)
        .add(Linear::new(16, 3, &mut rng));
    let mut opt = Sgd::new(model.parameters(), 0.1).momentum(0.9);
    for _ in 0..200 {
        opt.zero_grad();
        loss::cross_entropy(&model.forward(&x), &ys).backward();
        opt.step();
    }
    let logits = no_grad(|| model.forward(&x));
    let acc = metrics::accuracy(&logits.value(), &ys);
    assert!(acc > 0.97, "accuracy {acc}");
}
