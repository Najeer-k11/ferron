//! A minimal reader for numeric CSV files (comma separated, no quoting).

use std::io;
use std::path::Path;

use ferron_tensor::Tensor;

/// A numeric table: column names and a `[rows, columns]` tensor.
#[derive(Clone, Debug)]
pub struct CsvTable {
    /// Column names (`col0`, `col1`, … when the file has no header).
    pub headers: Vec<String>,
    /// The values, `[rows, columns]`.
    pub values: Tensor,
}

impl CsvTable {
    /// Index of the column called `name`.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// One column as a 1-d tensor.
    pub fn column(&self, index: usize) -> Tensor {
        let rows = self.values.shape()[0];
        let cols = self.values.shape()[1];
        let data = (0..rows)
            .map(|r| self.values.data()[r * cols + index])
            .collect();
        Tensor::new(data, &[rows])
    }

    /// Splits into features (every other column, `[rows, columns − 1]`) and
    /// the `target` column (`[rows]`).
    pub fn split_target(&self, target: usize) -> (Tensor, Tensor) {
        let (rows, cols) = (self.values.shape()[0], self.values.shape()[1]);
        assert!(target < cols, "target column {target} out of range");
        let mut features = Vec::with_capacity(rows * (cols - 1));
        for row in self.values.data().chunks(cols) {
            features.extend(
                row.iter()
                    .enumerate()
                    .filter(|&(c, _)| c != target)
                    .map(|(_, &v)| v),
            );
        }
        (
            Tensor::new(features, &[rows, cols - 1]),
            self.column(target),
        )
    }
}

/// Reads a numeric CSV file.
pub fn read_csv(path: impl AsRef<Path>, has_header: bool) -> io::Result<CsvTable> {
    parse_csv(&std::fs::read_to_string(path)?, has_header)
}

/// Parses numeric CSV text. Blank lines are skipped; every row must have
/// the same number of fields and every field must parse as a number.
pub fn parse_csv(text: &str, has_header: bool) -> io::Result<CsvTable> {
    let err = |line: usize, msg: String| {
        io::Error::new(io::ErrorKind::InvalidData, format!("line {line}: {msg}"))
    };
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim()))
        .filter(|(_, l)| !l.is_empty());

    let mut headers = if has_header {
        let (_, line) = lines.next().ok_or_else(|| err(1, "empty file".into()))?;
        line.split(',').map(|h| h.trim().to_string()).collect()
    } else {
        Vec::new()
    };

    let mut values = Vec::new();
    let mut rows = 0;
    for (number, line) in lines {
        let start = values.len();
        for field in line.split(',') {
            let v: f32 = field
                .trim()
                .parse()
                .map_err(|_| err(number, format!("'{}' is not a number", field.trim())))?;
            values.push(v);
        }
        let width = values.len() - start;
        if headers.is_empty() {
            headers = (0..width).map(|i| format!("col{i}")).collect();
        }
        if width != headers.len() {
            return Err(err(
                number,
                format!("expected {} fields, found {width}", headers.len()),
            ));
        }
        rows += 1;
    }
    let cols = headers.len();
    Ok(CsvTable {
        headers,
        values: Tensor::new(values, &[rows, cols]),
    })
}
