use ferron_tensor::quant::fake_quantize;
use ferron_tensor::{Rng, Tensor};

/// Largest magnitude in each channel, by plain indexing.
fn channel_max(t: &Tensor, axis: usize) -> Vec<f32> {
    let (rows, cols) = (t.shape()[0], t.shape()[1]);
    let mut max = vec![0.0f32; t.shape()[axis]];
    for r in 0..rows {
        for c in 0..cols {
            let m = &mut max[if axis == 0 { r } else { c }];
            *m = m.max(t.data()[r * cols + c].abs());
        }
    }
    max
}

#[test]
fn values_land_on_the_channels_integer_grid() {
    let (rows, cols) = (7, 11);
    let mut rng = Rng::new(3);
    let mut t = Tensor::randn(&[rows, cols], 0.0, 1.0, &mut rng).into_vec();
    // Very different magnitudes, so a scale from the wrong channel shows.
    for (i, v) in t.iter_mut().enumerate() {
        *v *= 10f32.powi((i / cols) as i32 % 3) * 4f32.powi((i % cols) as i32 % 4);
    }
    let t = Tensor::new(t, &[rows, cols]);
    for axis in [0, 1] {
        for (bits, levels) in [(8, 127.0f32), (4, 7.0)] {
            let q = fake_quantize(&t, axis, bits);
            assert_eq!(q.shape(), t.shape());
            let max = channel_max(&t, axis);
            for r in 0..rows {
                for c in 0..cols {
                    let i = r * cols + c;
                    let scale = max[if axis == 0 { r } else { c }] / levels;
                    let steps = q.data()[i] / scale;
                    assert!((steps - steps.round()).abs() < 1e-3, "off the grid");
                    assert!(steps.abs() <= levels + 1e-3);
                    let err = (q.data()[i] - t.data()[i]).abs();
                    assert!(err <= scale * 0.5001, "axis {axis}, {bits} bits: {err}");
                }
            }
        }
    }
}

#[test]
fn zero_channels_and_empty_tensors_are_unchanged() {
    let t = Tensor::new(vec![0.0, 0.0, 1.0, -2.0], &[2, 2]);
    assert_eq!(fake_quantize(&t, 0, 8).data()[..2], [0.0, 0.0]);
    let empty = Tensor::new(vec![], &[0, 4]);
    assert_eq!(fake_quantize(&empty, 0, 8).shape(), &[0, 4]);
    assert_eq!(fake_quantize(&empty, 1, 8).shape(), &[0, 4]);
}

#[test]
#[should_panic(expected = "cannot quantize")]
fn non_finite_values_are_rejected() {
    fake_quantize(&Tensor::vector(&[1.0, f32::NAN]), 0, 8);
}
