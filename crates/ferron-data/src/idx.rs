//! The IDX binary format used by MNIST and friends.
//!
//! Layout: two zero bytes, a type code, the number of dimensions, then each
//! dimension as a big-endian `u32`, then the values in big-endian order.

use std::io;
use std::path::Path;

use ferron_tensor::Tensor;

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Reads an (uncompressed) IDX file into an `f32` tensor.
pub fn read_idx(path: impl AsRef<Path>) -> io::Result<Tensor> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    parse_idx(&bytes).map_err(|e| invalid(format!("{}: {e}", path.display())))
}

/// Parses IDX bytes into an `f32` tensor.
pub fn parse_idx(bytes: &[u8]) -> io::Result<Tensor> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return Err(invalid(
            "file is gzip-compressed; decompress it first (gunzip)",
        ));
    }
    if bytes.len() < 4 || bytes[0] != 0 || bytes[1] != 0 {
        return Err(invalid("not an IDX file (bad magic number)"));
    }
    let (dtype, ndim) = (bytes[2], bytes[3] as usize);
    let header = 4 + 4 * ndim;
    if bytes.len() < header {
        return Err(invalid("truncated IDX header"));
    }
    let shape: Vec<usize> = bytes[4..header]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_be_bytes(c) as usize)
        .collect();
    let count: usize = shape.iter().product();

    let size = match dtype {
        0x08 | 0x09 => 1,
        0x0B => 2,
        0x0C | 0x0D => 4,
        0x0E => 8,
        other => return Err(invalid(format!("unknown IDX type code {other:#04x}"))),
    };
    let body = &bytes[header..];
    if body.len() < count * size {
        return Err(invalid(format!(
            "IDX body has {} bytes, shape {shape:?} needs {}",
            body.len(),
            count * size
        )));
    }
    let body = &body[..count * size];
    let data: Vec<f32> = match dtype {
        0x08 => body.iter().map(|&b| b as f32).collect(),
        0x09 => body.iter().map(|&b| b as i8 as f32).collect(),
        0x0B => body
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_be_bytes(c) as f32)
            .collect(),
        0x0C => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_be_bytes(c) as f32)
            .collect(),
        0x0D => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_be_bytes(c))
            .collect(),
        _ => body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_be_bytes(c) as f32)
            .collect(),
    };
    Ok(Tensor::new(data, &shape))
}
