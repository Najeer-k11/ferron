//! Shape and stride arithmetic shared by every tensor operation.

/// Number of elements in a tensor of the given shape (1 for a scalar).
pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Row-major (C-order) strides for a contiguous tensor of `shape`.
pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// The shape two operands broadcast to, following NumPy rules: shapes are
/// aligned from the right and each dimension pair must be equal or contain 1.
/// Returns `None` if the shapes are incompatible.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let da = if i + a.len() >= n {
            a[i + a.len() - n]
        } else {
            1
        };
        let db = if i + b.len() >= n {
            b[i + b.len() - n]
        } else {
            1
        };
        *slot = match (da, db) {
            _ if da == db => da,
            (1, d) | (d, 1) => d,
            _ => return None,
        };
    }
    Some(out)
}

/// Resolves a possibly negative axis (`-1` = last) against `ndim`.
///
/// # Panics
/// If the axis is out of range.
pub fn normalize_axis(axis: isize, ndim: usize) -> usize {
    let n = ndim as isize;
    let a = if axis < 0 { axis + n } else { axis };
    assert!(
        (0..n).contains(&a),
        "axis {axis} is out of range for a {ndim}-d tensor"
    );
    a as usize
}

/// Strides that read a contiguous tensor of `shape` as if it had the larger
/// broadcast shape `target` (stride 0 along broadcast dimensions).
pub(crate) fn broadcast_strides(shape: &[usize], target: &[usize]) -> Vec<usize> {
    debug_assert!(shape.len() <= target.len());
    let st = strides(shape);
    let off = target.len() - shape.len();
    (0..target.len())
        .map(|i| {
            if i < off || shape[i - off] == 1 {
                0
            } else {
                st[i - off]
            }
        })
        .collect()
}

/// Visits every index of `shape` in row-major order, passing the matching
/// offsets under two independent stride sets.
pub(crate) fn for_each_offset2(
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
    mut f: impl FnMut(usize, usize),
) {
    let n = numel(shape);
    if n == 0 {
        return;
    }
    let nd = shape.len();
    let mut idx = vec![0usize; nd];
    let (mut oa, mut ob) = (0usize, 0usize);
    for _ in 0..n {
        f(oa, ob);
        let mut d = nd;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            oa += sa[d];
            ob += sb[d];
            if idx[d] < shape[d] {
                break;
            }
            oa -= sa[d] * shape[d];
            ob -= sb[d] * shape[d];
            idx[d] = 0;
        }
    }
}

/// Merges adjacent dimensions that are laid out contiguously under *both*
/// stride sets and drops size-1 dimensions, so iteration can work on long
/// inner runs instead of single elements. Preserves row-major order.
pub(crate) fn coalesce2(
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let (mut s, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..shape.len() {
        if shape[i] == 1 {
            continue;
        }
        if let Some(last) = s.len().checked_sub(1)
            && a[last] == sa[i] * shape[i]
            && b[last] == sb[i] * shape[i]
        {
            s[last] *= shape[i];
            a[last] = sa[i];
            b[last] = sb[i];
            continue;
        }
        s.push(shape[i]);
        a.push(sa[i]);
        b.push(sb[i]);
    }
    if s.is_empty() {
        (s, a, b) = (vec![1], vec![0], vec![0]);
    }
    (s, a, b)
}

/// A contiguous-in-index run produced by [`for_each_run2`]: `len` elements
/// starting at offsets `(a, b)` and advancing by `(step_a, step_b)`.
#[derive(Clone, Copy)]
pub(crate) struct Run {
    pub a: usize,
    pub b: usize,
    pub len: usize,
    pub step_a: usize,
    pub step_b: usize,
}

/// Visits `shape` in row-major order as runs along the innermost
/// (coalesced) dimension — far cheaper than one callback per element.
pub(crate) fn for_each_run2(shape: &[usize], sa: &[usize], sb: &[usize], mut f: impl FnMut(Run)) {
    if numel(shape) == 0 {
        return;
    }
    let (s, a, b) = coalesce2(shape, sa, sb);
    let last = s.len() - 1;
    let (len, step_a, step_b) = (s[last], a[last], b[last]);
    for_each_offset2(&s[..last], &a[..last], &b[..last], |oa, ob| {
        f(Run {
            a: oa,
            b: ob,
            len,
            step_a,
            step_b,
        })
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_are_row_major() {
        assert_eq!(strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(strides(&[]), Vec::<usize>::new());
    }

    #[test]
    fn broadcast_rules() {
        assert_eq!(broadcast_shape(&[2, 3], &[3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shape(&[2, 1], &[1, 4]), Some(vec![2, 4]));
        assert_eq!(broadcast_shape(&[], &[5]), Some(vec![5]));
        assert_eq!(broadcast_shape(&[2, 3], &[4]), None);
    }

    #[test]
    fn coalescing_merges_contiguous_dims() {
        // [64, 8, 28, 28] contiguous vs. a [8, 1, 1] bias broadcast over it
        let shape = [64, 8, 28, 28];
        let a = strides(&shape);
        let b = broadcast_strides(&[8, 1, 1], &shape);
        let (s, sa, sb) = coalesce2(&shape, &a, &b);
        assert_eq!(s, vec![64, 8, 784]);
        assert_eq!(sa, vec![6272, 784, 1]);
        assert_eq!(sb, vec![0, 1, 0]);
    }

    #[test]
    fn negative_axes() {
        assert_eq!(normalize_axis(-1, 3), 2);
        assert_eq!(normalize_axis(0, 3), 0);
    }
}
