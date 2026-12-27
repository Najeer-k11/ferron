//! Simulated integer quantization.
//!
//! Tensors hold only `f32`, so nothing here saves memory: [`fake_quantize`]
//! rounds values to the grid an integer format could represent and returns
//! them as `f32`. Running a model on such weights shows the accuracy real
//! quantized storage would have, before any integer kernels exist.

use crate::tensor::Tensor;

/// Rounds `t` to signed `bits`-bit integers and back, with one scale for
/// each index along `axis` (symmetric, per-channel quantization):
///
/// ```text
/// scale = max|x| / (2^(bits-1) - 1)        over the channel
/// x'    = round(x / scale) · scale
/// ```
///
/// Every value moves by at most half its channel's scale; zeros, and
/// channels that are all zero, are unchanged.
///
/// ```
/// use ferron_tensor::{Tensor, quant::fake_quantize};
///
/// let t = Tensor::new(vec![127.0, 0.4, -3.6, 0.0, 0.5, -1.27], &[2, 3]);
/// let q = fake_quantize(&t, 0, 8); // scales 1 and 0.01
/// assert_eq!(q.data()[..3], [127.0, 0.0, -4.0]);
/// assert!((q.data()[4] - 0.5).abs() < 1e-6);
/// ```
///
/// # Panics
/// If `axis` is out of range, `bits` is not in `2..=16`, or a value is not
/// finite.
pub fn fake_quantize(t: &Tensor, axis: usize, bits: u32) -> Tensor {
    let shape = t.shape();
    assert!(
        axis < shape.len(),
        "fake_quantize: axis {axis} is out of range for shape {shape:?}"
    );
    assert!(
        (2..=16).contains(&bits),
        "fake_quantize: bits must be in 2..=16, got {bits}"
    );
    let levels = ((1u32 << (bits - 1)) - 1) as f32;
    let channels = shape[axis];
    // Elements between neighbours along `axis`.
    let inner: usize = shape[axis + 1..].iter().product();
    let mut data = t.data().to_vec();
    if data.is_empty() {
        return Tensor::new(data, shape);
    }

    let mut scales = vec![0.0f32; channels];
    for (i, run) in data.chunks_exact(inner).enumerate() {
        let max = &mut scales[i % channels];
        for v in run {
            assert!(v.is_finite(), "fake_quantize: cannot quantize {v}");
            *max = max.max(v.abs());
        }
    }
    for s in &mut scales {
        *s /= levels;
    }
    for (i, run) in data.chunks_exact_mut(inner).enumerate() {
        let scale = scales[i % channels];
        if scale > 0.0 {
            for v in run {
                *v = (*v / scale).round().clamp(-levels, levels) * scale;
            }
        }
    }
    Tensor::new(data, shape)
}
