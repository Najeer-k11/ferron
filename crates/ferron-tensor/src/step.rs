//! Fused optimizer updates: one pass over a parameter, its gradient and the
//! optimizer state — in place on the CPU, a single kernel on a device.

use crate::device::StepRule;
use crate::tensor::Tensor;

impl Tensor {
    /// Applies one optimizer update to `self` (a parameter) given its
    /// gradient and the rule's state tensors (see [`StepRule::state_len`];
    /// create them with [`Tensor::zeros_like`] before the first step).
    ///
    /// # Panics
    /// If the shapes or the number of state tensors do not match.
    pub fn apply_step(&mut self, rule: StepRule, grad: &Tensor, state: &mut [Tensor]) {
        assert_eq!(self.shape(), grad.shape(), "gradient shape mismatch");
        assert_eq!(
            state.len(),
            rule.state_len(),
            "wrong number of state tensors for {rule:?}"
        );
        for s in state.iter() {
            assert_eq!(s.shape(), self.shape(), "optimizer state shape mismatch");
        }
        if self.is_on_device() && Tensor::device_step(rule, self, grad, state).is_some() {
            return;
        }
        let g = grad.data();
        match (rule, state) {
            (
                StepRule::Sgd {
                    lr,
                    weight_decay: wd,
                    ..
                },
                [],
            ) => {
                for (wi, &gi) in self.data_mut().iter_mut().zip(g) {
                    *wi -= lr * (gi + wd * *wi);
                }
            }
            (
                StepRule::Sgd {
                    lr,
                    momentum: mu,
                    weight_decay: wd,
                },
                [vel],
            ) => {
                let w = self.data_mut();
                for ((wi, &gi), vi) in w.iter_mut().zip(g).zip(vel.data_mut()) {
                    *vi = mu * *vi + gi + wd * *wi;
                    *wi -= lr * *vi;
                }
            }
            (
                StepRule::Adam {
                    lr,
                    beta1: b1,
                    beta2: b2,
                    eps,
                    weight_decay: wd,
                    bias_correction1: bc1,
                    bias_correction2: bc2,
                },
                [m, v],
            ) => {
                let w = self.data_mut();
                for (((wi, &gi), mi), vi) in w.iter_mut().zip(g).zip(m.data_mut()).zip(v.data_mut())
                {
                    *mi = b1 * *mi + (1.0 - b1) * gi;
                    *vi = b2 * *vi + (1.0 - b2) * gi * gi;
                    let m_hat = *mi / bc1;
                    let v_hat = *vi / bc2;
                    *wi -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * *wi);
                }
            }
            (
                StepRule::RmsProp {
                    lr,
                    alpha,
                    eps,
                    momentum: mu,
                    weight_decay: wd,
                },
                [sq, buf],
            ) => {
                let w = self.data_mut();
                for (((wi, &gi), si), bi) in
                    w.iter_mut().zip(g).zip(sq.data_mut()).zip(buf.data_mut())
                {
                    let gi = gi + wd * *wi;
                    *si = alpha * *si + (1.0 - alpha) * gi * gi;
                    *bi = mu * *bi + gi / (si.sqrt() + eps);
                    *wi -= lr * *bi;
                }
            }
            (rule, _) => unreachable!("state length already checked for {rule:?}"),
        }
    }
}
