//! GPU kernels checked against the CPU implementation.
//!
//! On machines without CUDA every test passes vacuously. Set
//! `FERRON_REQUIRE_GPU=1` to make an unavailable GPU a hard failure instead
//! (do this wherever a GPU is expected, so a broken backend cannot hide
//! behind the skip).

use std::sync::OnceLock;

use ferron_cuda::{Device, GpuTensor};
use ferron_tensor::{Rng, Tensor};

fn gpu() -> Option<&'static Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE
        .get_or_init(|| match Device::new(0) {
            Ok(d) => Some(d),
            Err(e) if std::env::var_os("FERRON_REQUIRE_GPU").is_some() => {
                panic!("FERRON_REQUIRE_GPU is set but the GPU is unusable: {e}")
            }
            Err(e) => {
                eprintln!("skipping GPU tests: {e}");
                None
            }
        })
        .as_ref()
}

fn up(dev: &Device, t: &Tensor) -> GpuTensor {
    GpuTensor::from_tensor(dev, t).unwrap()
}

fn assert_close(gpu: &GpuTensor, cpu: &Tensor, tol: f32) {
    let g = gpu.to_tensor().unwrap();
    assert_eq!(g.shape(), cpu.shape());
    for (i, (a, b)) in g.data().iter().zip(cpu.data()).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "element {i}: gpu {a} vs cpu {b}"
        );
    }
}

#[test]
fn device_reports_itself() {
    let Some(dev) = gpu() else { return };
    assert!(!dev.name().is_empty());
    assert!(dev.total_memory() > 0);
    assert!(dev.compute_capability().0 >= 3);
    let ((driver, _), (nvrtc, _)) = Device::versions().unwrap();
    assert!(driver >= 10 && nvrtc >= 10);
}

#[test]
fn round_trip_preserves_data() {
    let Some(dev) = gpu() else { return };
    let t = Tensor::randn(&[3, 5, 7], 0.0, 1.0, &mut Rng::new(1));
    let g = up(dev, &t);
    assert_eq!(g.to_tensor().unwrap(), t);
    assert_eq!(g.try_clone().unwrap().to_tensor().unwrap(), t);
    let empty = up(dev, &Tensor::zeros(&[0, 4]));
    assert_eq!(empty.to_tensor().unwrap().shape(), &[0, 4]);
}

#[test]
fn matmul_matches_cpu_on_ragged_shapes() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::new(2);
    for &(m, k, n) in &[
        (1, 1, 1),
        (3, 5, 7),
        (64, 64, 64),
        (65, 17, 129),
        (200, 300, 100),
        (1, 1000, 3),
    ] {
        let a = Tensor::randn(&[m, k], 0.0, 1.0, &mut rng);
        let b = Tensor::randn(&[k, n], 0.0, 1.0, &mut rng);
        let (ga, gb) = (up(dev, &a), up(dev, &b));
        assert_close(&ga.matmul(&gb).unwrap(), &a.matmul(&b), 1e-4);

        // Transposed-operand variants read the same storage with strides.
        let at = a.t(); // [k, m]
        assert_close(&up(dev, &at).matmul_tn(&gb).unwrap(), &a.matmul(&b), 1e-4);
        let bt = b.t(); // [n, k]
        assert_close(&ga.matmul_nt(&up(dev, &bt)).unwrap(), &a.matmul(&b), 1e-4);
    }
}

#[test]
fn matmul_with_empty_inner_dimension_is_zero() {
    let Some(dev) = gpu() else { return };
    let a = up(dev, &Tensor::zeros(&[3, 0]));
    let b = up(dev, &Tensor::zeros(&[0, 4]));
    assert_eq!(
        a.matmul(&b).unwrap().to_tensor().unwrap(),
        Tensor::zeros(&[3, 4])
    );
}

#[test]
fn elementwise_ops_match_cpu() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::new(3);
    let a = Tensor::randn(&[37, 41], 0.0, 1.0, &mut rng);
    let b = Tensor::rand(&[37, 41], 0.5, 1.5, &mut rng);
    let (ga, gb) = (up(dev, &a), up(dev, &b));
    assert_close(&ga.add(&gb).unwrap(), &a.add(&b), 1e-6);
    assert_close(&ga.sub(&gb).unwrap(), &a.sub(&b), 1e-6);
    assert_close(&ga.mul(&gb).unwrap(), &a.mul(&b), 1e-6);
    assert_close(&ga.div(&gb).unwrap(), &a.div(&b), 1e-5);
    assert_close(&ga.scale(-2.5).unwrap(), &a.mul_scalar(-2.5), 1e-6);
    assert_close(&ga.add_scalar(3.0).unwrap(), &a.add_scalar(3.0), 1e-6);
    assert_close(&ga.relu().unwrap(), &a.relu(), 0.0);
    assert_close(&ga.sigmoid().unwrap(), &a.sigmoid(), 1e-5);
    assert_close(&ga.tanh().unwrap(), &a.tanh(), 1e-5);
    assert_close(&ga.exp().unwrap(), &a.exp(), 1e-5);
    assert_close(&gb.ln().unwrap(), &b.ln(), 1e-5);

    let relu_grad = a.map(|x| if x > 0.0 { 1.0 } else { 0.0 }).mul(&b);
    assert_close(&gb.relu_backward(&ga).unwrap(), &relu_grad, 0.0);

    let mut y = ga.try_clone().unwrap();
    y.axpy(-0.1, &gb).unwrap();
    assert_close(&y, &a.add(&b.mul_scalar(-0.1)), 1e-6);
}

#[test]
fn row_broadcast_and_reductions_match_cpu() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::new(4);
    let a = Tensor::randn(&[300, 70], 0.0, 1.0, &mut rng);
    let row = Tensor::randn(&[70], 0.0, 1.0, &mut rng);
    assert_close(
        &up(dev, &a).add_row(&up(dev, &row)).unwrap(),
        &a.add(&row),
        1e-6,
    );
    assert_close(
        &up(dev, &a).sum_cols().unwrap(),
        &a.sum_axis(0, false),
        1e-4,
    );

    // Rows wider than one block, and large logits, exercise the reductions.
    let wide = Tensor::randn(&[5, 1000], 0.0, 1.0, &mut rng).mul_scalar(30.0);
    assert_close(
        &up(dev, &wide).softmax_rows().unwrap(),
        &wide.softmax(-1),
        1e-4,
    );
}

#[test]
fn fused_cross_entropy_matches_cpu() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::new(5);
    let (m, n) = (33, 10);
    let logits = Tensor::randn(&[m, n], 0.0, 1.0, &mut rng).mul_scalar(3.0);
    let ids: Vec<f32> = (0..m).map(|_| rng.below(n) as f32).collect();
    let labels = Tensor::new(ids.clone(), &[m]);

    let (losses, grad) = up(dev, &logits).cross_entropy(&up(dev, &labels)).unwrap();

    let logp = logits.log_softmax(-1);
    let want_losses: Vec<f32> = (0..m).map(|r| -logp.at(&[r, ids[r] as usize])).collect();
    assert_close(&losses, &Tensor::new(want_losses, &[m]), 1e-4);

    let mut onehot = Tensor::zeros(&[m, n]);
    for (r, &c) in ids.iter().enumerate() {
        onehot.set(&[r, c as usize], 1.0);
    }
    let want_grad = logits.softmax(-1).sub(&onehot).mul_scalar(1.0 / m as f32);
    assert_close(&grad, &want_grad, 1e-4);
}

#[test]
fn transparent_offload_routes_tensor_matmul() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::new(6);
    let a = Tensor::randn(&[2, 96, 80], 0.0, 1.0, &mut rng);
    let b = Tensor::randn(&[80, 112], 0.0, 1.0, &mut rng);
    let cpu = a.matmul(&b);
    ferron_cuda::enable_matmul_offload(dev, 0);
    let offloaded = a.matmul(&b);
    ferron_cuda::disable_matmul_offload();
    assert!(offloaded.allclose(&cpu, 1e-4));
}
