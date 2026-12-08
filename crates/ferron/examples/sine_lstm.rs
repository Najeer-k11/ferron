//! Forecast a sine wave with an LSTM: read 24 samples, predict the next one,
//! then roll the model forward on its own predictions.
//!
//! cargo run --release --example sine_lstm

use ferron::prelude::*;

const WINDOW: usize = 24;
const FREQ: f32 = 0.15;

/// `n` random windows of the wave and the value that follows each.
fn batch(n: usize, rng: &mut Rng) -> (Tensor, Tensor) {
    let mut xs = Vec::with_capacity(n * WINDOW);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let phase = rng.uniform(0.0, std::f32::consts::TAU);
        xs.extend((0..WINDOW).map(|t| (FREQ * t as f32 + phase).sin()));
        ys.push((FREQ * WINDOW as f32 + phase).sin());
    }
    (Tensor::new(xs, &[n, WINDOW, 1]), Tensor::new(ys, &[n, 1]))
}

struct Forecaster {
    lstm: Lstm,
    head: Linear,
}

impl Forecaster {
    fn predict(&self, x: &Var) -> Var {
        let (_, (h, _)) = self.lstm.forward_sequence(x, None);
        self.head.forward(&h)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.lstm.parameters();
        p.extend(self.head.parameters());
        p
    }
}

fn main() {
    let mut rng = Rng::new(0);
    let model = Forecaster {
        lstm: Lstm::new(1, 32, &mut rng),
        head: Linear::new(32, 1, &mut rng),
    };
    let mut opt = Adam::new(model.parameters(), 1e-2);

    for step in 1..=400 {
        let (x, y) = batch(32, &mut rng);
        opt.zero_grad();
        let loss = loss::mse_loss(&model.predict(&Var::constant(x)), &Var::constant(y));
        loss.backward();
        opt.step();
        if step % 50 == 0 {
            println!("step {step:>3}  mse {:.6}", loss.item());
        }
    }

    // Closed-loop forecast: feed predictions back in.
    let phase = 1.0;
    let mut window: Vec<f32> = (0..WINDOW)
        .map(|t| (FREQ * t as f32 + phase).sin())
        .collect();
    println!("\n  t   truth    forecast");
    for k in 0..10 {
        let x = Var::constant(Tensor::from_slice(
            &window[window.len() - WINDOW..],
            &[1, WINDOW, 1],
        ));
        let pred = no_grad(|| model.predict(&x)).item();
        let truth = (FREQ * (WINDOW + k) as f32 + phase).sin();
        println!("{:>3}  {truth:>7.4}  {pred:>7.4}", WINDOW + k);
        window.push(pred);
    }
}
