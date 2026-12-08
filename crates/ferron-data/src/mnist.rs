//! Loader for the MNIST handwritten digits.
//!
//! Download the four files (e.g. with `scripts/download_mnist.sh`) and
//! decompress them into one directory. Both the classic names
//! (`train-images-idx3-ubyte`) and the dotted variant
//! (`train-images.idx3-ubyte`) are recognized.

use std::io;
use std::path::{Path, PathBuf};

use crate::{TensorDataset, read_idx};

/// The MNIST training (60 000) and test (10 000) sets.
///
/// Images are `[N, 1, 28, 28]` with pixels scaled to `[0, 1]`; targets are
/// `[N]` class ids `0..=9`.
pub struct Mnist {
    /// Training split.
    pub train: TensorDataset,
    /// Test split.
    pub test: TensorDataset,
}

/// Mean pixel value of the MNIST training set (after scaling to `[0, 1]`).
pub const MEAN: f32 = 0.1307;
/// Pixel standard deviation of the MNIST training set.
pub const STD: f32 = 0.3081;

/// Loads MNIST from `dir`.
pub fn load(dir: impl AsRef<Path>) -> io::Result<Mnist> {
    let dir = dir.as_ref();
    Ok(Mnist {
        train: split(dir, "train-images-idx3-ubyte", "train-labels-idx1-ubyte")?,
        test: split(dir, "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")?,
    })
}

fn split(dir: &Path, images: &str, labels: &str) -> io::Result<TensorDataset> {
    let x = read_idx(find(dir, images)?)?;
    let y = read_idx(find(dir, labels)?)?;
    if x.ndim() != 3 || y.ndim() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected MNIST shapes {:?} / {:?}", x.shape(), y.shape()),
        ));
    }
    let (n, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    Ok(TensorDataset::new(
        x.reshape(&[n, 1, h, w]).mul_scalar(1.0 / 255.0),
        y,
    ))
}

fn find(dir: &Path, name: &str) -> io::Result<PathBuf> {
    let dotted = name.replacen("-idx", ".idx", 1);
    [name.to_string(), dotted]
        .iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{name} not found in {}", dir.display()),
            )
        })
}
