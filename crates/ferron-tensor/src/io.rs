//! A simple, versioned binary format for lists of tensors.
//!
//! ```text
//! magic   8 bytes   "FERRON\0\x01"
//! count   u32 LE    number of tensors
//! per tensor:
//!   ndim  u32 LE
//!   dims  ndim × u64 LE
//!   data  numel × f32 LE
//! ```

use std::io;
use std::path::Path;

use crate::tensor::Tensor;

const MAGIC: &[u8; 8] = b"FERRON\0\x01";
const MAX_NDIM: usize = 32;

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Serializes tensors to bytes.
pub fn encode_tensors<'a>(tensors: impl IntoIterator<Item = &'a Tensor>) -> Vec<u8> {
    let tensors: Vec<&Tensor> = tensors.into_iter().collect();
    let mut out = Vec::from(&MAGIC[..]);
    out.extend((tensors.len() as u32).to_le_bytes());
    for t in tensors {
        out.extend((t.ndim() as u32).to_le_bytes());
        for &d in t.shape() {
            out.extend((d as u64).to_le_bytes());
        }
        for &v in t.data() {
            out.extend(v.to_le_bytes());
        }
    }
    out
}

/// Parses bytes produced by [`encode_tensors`], validating every size
/// against the input length (corrupt files cannot trigger huge allocations).
pub fn decode_tensors(bytes: &[u8]) -> io::Result<Vec<Tensor>> {
    let mut cursor = bytes;
    let mut take = |n: usize| -> io::Result<&[u8]> {
        if cursor.len() < n {
            return Err(invalid("unexpected end of tensor file"));
        }
        let (head, tail) = cursor.split_at(n);
        cursor = tail;
        Ok(head)
    };
    let u32_at = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize;

    if take(8)? != MAGIC {
        return Err(invalid("not a Ferron tensor file (bad magic)"));
    }
    let count = u32_at(take(4)?);
    let mut tensors = Vec::new();
    for _ in 0..count {
        let ndim = u32_at(take(4)?);
        if ndim > MAX_NDIM {
            return Err(invalid(format!("tensor rank {ndim} is implausible")));
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let d = u64::from_le_bytes(take(8)?.try_into().expect("8 bytes"));
            shape.push(usize::try_from(d).map_err(|_| invalid("dimension too large"))?);
        }
        let bytes_needed = shape
            .iter()
            .try_fold(4usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| invalid("tensor size overflows"))?;
        let data = take(bytes_needed)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        tensors.push(Tensor::new(data, &shape));
    }
    if !cursor.is_empty() {
        return Err(invalid("trailing bytes after the last tensor"));
    }
    Ok(tensors)
}

/// Writes tensors to a file.
pub fn save_tensors<'a>(
    path: impl AsRef<Path>,
    tensors: impl IntoIterator<Item = &'a Tensor>,
) -> io::Result<()> {
    std::fs::write(path, encode_tensors(tensors))
}

/// Reads tensors from a file written by [`save_tensors`].
pub fn load_tensors(path: impl AsRef<Path>) -> io::Result<Vec<Tensor>> {
    decode_tensors(&std::fs::read(path)?)
}
