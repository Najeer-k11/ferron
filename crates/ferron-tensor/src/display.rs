use std::fmt;

use crate::tensor::Tensor;

/// Tensors larger than this print as a summary instead of every value.
const MAX_PRINT: usize = 1000;

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.numel() > MAX_PRINT {
            return write!(
                f,
                "<{} values, min {:.4}, mean {:.4}, max {:.4}>",
                self.numel(),
                self.min_all(),
                self.mean_all(),
                self.max_all()
            );
        }
        let precision = f.precision().unwrap_or(4);
        write_nested(f, self.data(), &self.shape, 0, precision)
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, {})", self.shape, self)
    }
}

fn write_nested(
    f: &mut fmt::Formatter<'_>,
    data: &[f32],
    shape: &[usize],
    depth: usize,
    precision: usize,
) -> fmt::Result {
    let Some((&len, rest)) = shape.split_first() else {
        return write!(f, "{:.*}", precision, data[0]);
    };
    if len == 0 {
        return write!(f, "[]");
    }
    let step = data.len() / len;
    write!(f, "[")?;
    for i in 0..len {
        if i > 0 {
            if rest.is_empty() {
                write!(f, ", ")?;
            } else {
                write!(f, ",\n{}", " ".repeat(depth + 1))?;
            }
        }
        write_nested(
            f,
            &data[i * step..(i + 1) * step],
            rest,
            depth + 1,
            precision,
        )?;
    }
    write!(f, "]")
}
