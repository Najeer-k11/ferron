//! Classify three interleaved spirals with a 2-hidden-layer MLP, trained
//! with mini-batch Adam and cross-entropy.
//!
//! Loss and accuracy curves and a confusion matrix are written to
//! target/plots/spiral.html (open it in a browser) and as SVG files.
//!
//! cargo run --release --example spiral

use ferron::ml::metrics::confusion_matrix;
use ferron::plot::{Format, Heatmap, History, Report, Theme};
use ferron::prelude::*;

/// `per_class` points for each of `classes` spiral arms.
fn spiral(per_class: usize, classes: usize, rng: &mut Rng) -> (Tensor, Vec<usize>) {
    let mut xs = Vec::with_capacity(per_class * classes * 2);
    let mut ys = Vec::with_capacity(per_class * classes);
    for c in 0..classes {
        for i in 0..per_class {
            let r = i as f32 / per_class as f32;
            let theta = c as f32 * 4.0 + r * 4.0 + rng.normal() * 0.2;
            xs.extend([r * theta.sin(), r * theta.cos()]);
            ys.push(c);
        }
    }
    (Tensor::new(xs, &[per_class * classes, 2]), ys)
}

fn main() {
    let mut rng = Rng::new(7);
    let (x, y) = spiral(200, 3, &mut rng);
    let (x_test, y_test) = spiral(100, 3, &mut rng);
    let n = y.len();

    let model = Sequential::new()
        .add(Linear::new(2, 64, &mut rng))
        .add(ReLU)
        .add(Linear::new(64, 64, &mut rng))
        .add(ReLU)
        .add(Linear::new(64, 3, &mut rng));
    println!("model has {} parameters", model.num_parameters());

    let mut opt = Adam::new(model.parameters(), 1e-2);
    let batch = 64;
    let mut history = History::new();
    let predict = |x: &Tensor| no_grad(|| model.forward(&Var::constant(x.clone())).value().clone());

    for epoch in 1..=200 {
        let order = rng.permutation(n);
        let mut total = 0.0;
        for idx in order.chunks(batch) {
            let xb = Var::constant(x.select_rows(idx));
            let yb: Vec<usize> = idx.iter().map(|&i| y[i]).collect();

            opt.zero_grad();
            let loss = loss::cross_entropy(&model.forward(&xb), &yb);
            loss.backward();
            opt.step();
            total += loss.item() * idx.len() as f32;
        }
        let train_logits = predict(&x);
        let test_logits = predict(&x_test);
        let test_loss = loss::cross_entropy(&Var::constant(test_logits.clone()), &y_test).item();
        history.log("train", epoch, total / n as f32);
        history.log("test", epoch, test_loss);
        history.log("train accuracy", epoch, metrics::accuracy(&train_logits, &y));
        history.log("test accuracy", epoch, metrics::accuracy(&test_logits, &y_test));
        if epoch % 25 == 0 {
            println!(
                "epoch {epoch:>3}  loss {:.4}  test accuracy {:.1}%",
                total / n as f32,
                history.last("test accuracy").unwrap() * 100.0
            );
        }
    }

    // Plots: loss and accuracy get separate charts (different units).
    let predicted = predict(&x_test).argmax_axis(-1);
    let cm = confusion_matrix(&predicted, &y_test, 3);
    let loss_chart = history
        .chart("Cross-entropy loss", &["train", "test"])
        .subtitle("Log scale")
        .x_label("Epoch")
        .log_y();
    let acc_chart = history
        .chart("Accuracy", &["train accuracy", "test accuracy"])
        .x_label("Epoch")
        .format(Format::Percent);
    let cm_chart = Heatmap::confusion_matrix("Test confusion matrix", &cm, &["arm 0", "arm 1", "arm 2"])
        .subtitle("Shaded by share of each true class");

    let dir = std::path::Path::new("target/plots");
    std::fs::create_dir_all(dir).expect("create target/plots");
    history.save_csv(dir.join("spiral.csv")).expect("write csv");
    loss_chart.save_svg(dir.join("spiral_loss.svg"), Theme::Light).expect("write svg");
    acc_chart.save_svg(dir.join("spiral_accuracy.svg"), Theme::Light).expect("write svg");
    cm_chart.save_svg(dir.join("spiral_confusion.svg"), Theme::Dark).expect("write svg");
    Report::new("Spiral classifier")
        .chart(loss_chart)
        .chart(acc_chart)
        .chart(cm_chart)
        .save(dir.join("spiral.html"))
        .expect("write report");
    println!("plots written to {}", dir.join("spiral.html").display());
}
