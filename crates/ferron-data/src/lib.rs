//! # ferron-data
//!
//! Getting data into tensors: the [`Dataset`] trait, a shuffling, batching
//! [`DataLoader`], readers for IDX (MNIST) and numeric CSV files, and
//! preprocessing helpers.
//!
//! ```
//! use ferron_data::{DataLoader, TensorDataset};
//! use ferron_tensor::Tensor;
//!
//! let data = TensorDataset::new(Tensor::arange(10).reshape(&[10, 1]), Tensor::arange(10));
//! let mut loader = DataLoader::new(&data, 4).shuffle(0);
//! let sizes: Vec<usize> = loader.iter().map(|(x, _)| x.shape()[0]).collect();
//! assert_eq!(sizes, vec![4, 4, 2]);
//! ```

mod csv;
mod dataset;
mod idx;
pub mod mnist;
pub mod preprocessing;

pub use csv::{CsvTable, parse_csv, read_csv};
pub use dataset::{Batches, DataLoader, Dataset, TensorDataset, labels};
pub use idx::{parse_idx, read_idx};
pub use preprocessing::{StandardScaler, one_hot, train_test_split};
