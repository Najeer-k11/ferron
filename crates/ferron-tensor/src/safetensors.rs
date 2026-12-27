//! Reading and writing the [safetensors] format used by Hugging Face.
//!
//! ```text
//! header_len  u64 LE
//! header      header_len bytes of UTF-8 JSON (may end with space padding):
//!             { "__metadata__": { "key": "value", ... },        (optional)
//!               "name": { "dtype": "F32", "shape": [2, 3],
//!                         "data_offsets": [begin, end] }, ... }
//! data        raw little-endian, row-major tensor bytes; offsets are
//!             relative to the start of this region
//! ```
//!
//! Every element type in the format can be read; values are converted to
//! `f32`, Ferron's only tensor type. Conversion is exact for `F16`, `BF16`,
//! the `F8` types, `BOOL` and integers up to 2^24 in magnitude; `F64` and
//! larger integers are rounded to the nearest `f32`. Writing uses `F32`, or
//! `BF16` ([`encode_as`], [`save_as`]) for files half the size.
//!
//! The reader validates the whole file up front, following the reference
//! implementation: offsets must be in bounds, match each tensor's shape and
//! dtype, and tile the data region exactly (no gaps, no overlaps).
//!
//! ```
//! use ferron_tensor::Tensor;
//! use ferron_tensor::safetensors::{SafeTensors, encode};
//!
//! let w = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
//! let bytes = encode(&[("weight", &w)], &[("format", "pt")])?;
//!
//! let file = SafeTensors::from_bytes(bytes)?;
//! assert_eq!(file.tensor("weight")?, w);
//! assert_eq!(file.metadata_value("format"), Some("pt"));
//! # Ok::<(), std::io::Error>(())
//! ```
//!
//! [safetensors]: https://github.com/huggingface/safetensors

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::path::Path;

use crate::json::{self, Json};
use crate::tensor::Tensor;

/// Headers larger than this are rejected (same limit as the reference
/// implementation), so a corrupt length cannot trigger a huge allocation.
const MAX_HEADER_LEN: usize = 100_000_000;
const METADATA_KEY: &str = "__metadata__";

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// An element type that can appear in a safetensors file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    /// IEEE 754 half precision.
    F16,
    /// bfloat16: the top 16 bits of an `f32`.
    BF16,
    F32,
    F64,
    /// 8-bit float, 4 exponent / 3 mantissa bits, no infinities (OCP "E4M3FN").
    F8E4M3,
    /// 8-bit float, 5 exponent / 2 mantissa bits (the top byte of an `F16`).
    F8E5M2,
}

impl Dtype {
    const ALL: [Dtype; 15] = [
        Dtype::Bool,
        Dtype::U8,
        Dtype::I8,
        Dtype::U16,
        Dtype::I16,
        Dtype::U32,
        Dtype::I32,
        Dtype::U64,
        Dtype::I64,
        Dtype::F16,
        Dtype::BF16,
        Dtype::F32,
        Dtype::F64,
        Dtype::F8E4M3,
        Dtype::F8E5M2,
    ];

    /// The name used in safetensors headers, e.g. `"BF16"`.
    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bool => "BOOL",
            Dtype::U8 => "U8",
            Dtype::I8 => "I8",
            Dtype::U16 => "U16",
            Dtype::I16 => "I16",
            Dtype::U32 => "U32",
            Dtype::I32 => "I32",
            Dtype::U64 => "U64",
            Dtype::I64 => "I64",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::F32 => "F32",
            Dtype::F64 => "F64",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F8E5M2 => "F8_E5M2",
        }
    }

    /// Parses a header dtype name.
    pub fn from_name(name: &str) -> Option<Dtype> {
        Self::ALL.into_iter().find(|d| d.name() == name)
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 | Dtype::F8E4M3 | Dtype::F8E5M2 => 1,
            Dtype::U16 | Dtype::I16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
            Dtype::U64 | Dtype::I64 | Dtype::F64 => 8,
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Converts IEEE 754 half-precision bits to `f32` (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match exp {
        // Zero or subnormal: man × 2^-24, which is a normal f32.
        0 => {
            let v = man as f32 * 2f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        // Infinity or NaN (payload preserved).
        0x1f => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Converts bfloat16 bits to `f32` (exact).
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Rounds an `f32` to the nearest bfloat16, ties to even. Values beyond the
/// largest finite bfloat16 (3.39 × 10³⁸) become infinite; NaN stays NaN.
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        // Keep the top payload bits, and one set so it cannot turn into ∞.
        return (bits >> 16) as u16 | 0x0040;
    }
    // Adding just under half a unit, plus one if the kept part is odd,
    // carries exactly when rounding to nearest-even goes up.
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Converts an `F8_E4M3` (E4M3FN) byte to `f32` (exact). `S.1111.111` is NaN;
/// there are no infinities.
pub fn f8e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((b >> 3) & 0xf);
    let man = f32::from(b & 0x7);
    if exp == 0xf && b & 0x7 == 0x7 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * man / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

/// Converts an `F8_E5M2` byte to `f32` (exact).
pub fn f8e5m2_to_f32(b: u8) -> f32 {
    f16_to_f32(u16::from(b) << 8)
}

/// Decodes little-endian elements of `dtype` into `f32`s.
fn decode(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    fn each<const N: usize>(bytes: &[u8], f: impl Fn([u8; N]) -> f32) -> Vec<f32> {
        let (chunks, rest) = bytes.as_chunks::<N>();
        debug_assert!(rest.is_empty());
        chunks.iter().map(|&c| f(c)).collect()
    }
    match dtype {
        Dtype::Bool => bytes
            .iter()
            .map(|&b| if b != 0 { 1.0 } else { 0.0 })
            .collect(),
        Dtype::U8 => bytes.iter().map(|&b| f32::from(b)).collect(),
        Dtype::I8 => bytes.iter().map(|&b| f32::from(b as i8)).collect(),
        Dtype::U16 => each(bytes, |c| f32::from(u16::from_le_bytes(c))),
        Dtype::I16 => each(bytes, |c| f32::from(i16::from_le_bytes(c))),
        Dtype::U32 => each(bytes, |c| u32::from_le_bytes(c) as f32),
        Dtype::I32 => each(bytes, |c| i32::from_le_bytes(c) as f32),
        Dtype::U64 => each(bytes, |c| u64::from_le_bytes(c) as f32),
        Dtype::I64 => each(bytes, |c| i64::from_le_bytes(c) as f32),
        Dtype::F16 => each(bytes, |c| f16_to_f32(u16::from_le_bytes(c))),
        Dtype::BF16 => each(bytes, |c| bf16_to_f32(u16::from_le_bytes(c))),
        Dtype::F32 => each(bytes, f32::from_le_bytes),
        Dtype::F64 => each(bytes, |c| f64::from_le_bytes(c) as f32),
        Dtype::F8E4M3 => bytes.iter().map(|&b| f8e4m3_to_f32(b)).collect(),
        Dtype::F8E5M2 => bytes.iter().map(|&b| f8e5m2_to_f32(b)).collect(),
    }
}

/// One tensor's header entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Byte range within the data region.
    pub data_offsets: (usize, usize),
}

/// A parsed, validated safetensors file held in memory.
#[derive(Debug, Clone)]
pub struct SafeTensors {
    bytes: Vec<u8>,
    data_start: usize,
    /// Entries in data-offset order.
    infos: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    metadata: Vec<(String, String)>,
}

impl SafeTensors {
    /// Reads and validates a file.
    pub fn read(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(std::fs::read(path)?)
    }

    /// Parses and validates an in-memory file.
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        let len_bytes: [u8; 8] = bytes
            .get(..8)
            .ok_or_else(|| invalid("safetensors file is shorter than its 8-byte length prefix"))?
            .try_into()
            .expect("8 bytes");
        let header_len = usize::try_from(u64::from_le_bytes(len_bytes))
            .ok()
            .filter(|&n| n <= MAX_HEADER_LEN)
            .ok_or_else(|| invalid("safetensors header length is implausibly large"))?;
        let data_start = 8 + header_len;
        let header = bytes
            .get(8..data_start)
            .ok_or_else(|| invalid("safetensors header extends past the end of the file"))?;
        if header.first() != Some(&b'{') {
            return Err(invalid("safetensors header must be a JSON object"));
        }
        let root = Json::parse(header).map_err(|e| invalid(format!("safetensors header: {e}")))?;
        let members = root.as_object().expect("starts with '{'");

        let mut metadata = Vec::new();
        let mut infos = Vec::with_capacity(members.len());
        for (name, value) in members {
            if name == METADATA_KEY {
                metadata = parse_metadata(value)?;
            } else {
                infos.push(parse_info(name, value)?);
            }
        }

        // The data region must be tiled exactly by the tensors, in order.
        infos.sort_by_key(|i| i.data_offsets);
        let data_len = bytes.len() - data_start;
        let mut cursor = 0;
        for info in &infos {
            let (begin, end) = info.data_offsets;
            if begin != cursor {
                return Err(invalid(format!(
                    "tensor {:?} starts at byte {begin} but the previous tensor ends at {cursor} \
                     (data must be contiguous, without gaps or overlaps)",
                    info.name
                )));
            }
            if end > data_len {
                return Err(invalid(format!(
                    "tensor {:?} ends at byte {end}, past the {data_len}-byte data region",
                    info.name
                )));
            }
            cursor = end;
        }
        if cursor != data_len {
            return Err(invalid(format!(
                "{} trailing bytes after the last tensor",
                data_len - cursor
            )));
        }

        let index = infos
            .iter()
            .enumerate()
            .map(|(i, info)| (info.name.clone(), i))
            .collect();
        Ok(Self {
            bytes,
            data_start,
            infos,
            index,
            metadata,
        })
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.infos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }

    /// Tensor names, in the order their data appears in the file.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.infos.iter().map(|i| i.name.as_str())
    }

    /// Header entries, in data order.
    pub fn infos(&self) -> &[TensorInfo] {
        &self.infos
    }

    /// The header entry for `name`.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.infos[i])
    }

    /// The raw little-endian bytes of `name`.
    pub fn raw(&self, name: &str) -> Option<&[u8]> {
        let (begin, end) = self.info(name)?.data_offsets;
        Some(&self.bytes[self.data_start + begin..self.data_start + end])
    }

    /// Loads `name` as an `f32` tensor.
    pub fn tensor(&self, name: &str) -> io::Result<Tensor> {
        let info = self.info(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("no tensor named {name:?} in safetensors file"),
            )
        })?;
        let data = decode(info.dtype, self.raw(name).expect("indexed"));
        Ok(Tensor::new(data, &info.shape))
    }

    /// Loads every tensor, in data order.
    pub fn tensors(&self) -> Vec<(String, Tensor)> {
        self.infos
            .iter()
            .map(|info| {
                let t = self.tensor(&info.name).expect("indexed");
                (info.name.clone(), t)
            })
            .collect()
    }

    /// The `__metadata__` string map, in header order (empty if absent).
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// Looks up one metadata value.
    pub fn metadata_value(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

fn parse_metadata(value: &Json) -> io::Result<Vec<(String, String)>> {
    let members = value
        .as_object()
        .ok_or_else(|| invalid("__metadata__ must be an object"))?;
    members
        .iter()
        .map(|(k, v)| {
            let v = v
                .as_str()
                .ok_or_else(|| invalid(format!("__metadata__ value for {k:?} must be a string")))?;
            Ok((k.clone(), v.to_owned()))
        })
        .collect()
}

fn parse_info(name: &str, value: &Json) -> io::Result<TensorInfo> {
    let field = |key: &str| {
        value
            .get(key)
            .ok_or_else(|| invalid(format!("tensor {name:?}: missing \"{key}\"")))
    };
    let bad = |what: &str| invalid(format!("tensor {name:?}: {what}"));
    let to_usize = |v: &Json| v.as_u64().and_then(|n| usize::try_from(n).ok());

    let dtype_name = field("dtype")?
        .as_str()
        .ok_or_else(|| bad("\"dtype\" must be a string"))?;
    let dtype = Dtype::from_name(dtype_name)
        .ok_or_else(|| bad(&format!("unsupported dtype {dtype_name:?}")))?;
    let shape = field("shape")?
        .as_array()
        .ok_or_else(|| bad("\"shape\" must be an array"))?
        .iter()
        .map(|d| to_usize(d).ok_or_else(|| bad("dimensions must be non-negative integers")))
        .collect::<io::Result<Vec<usize>>>()?;
    let offsets = field("data_offsets")?
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| bad("\"data_offsets\" must be [begin, end]"))?;
    let begin = to_usize(&offsets[0]).ok_or_else(|| bad("invalid data offset"))?;
    let end = to_usize(&offsets[1]).ok_or_else(|| bad("invalid data offset"))?;
    if begin > end {
        return Err(bad("data_offsets begin after they end"));
    }
    let expected = shape
        .iter()
        .try_fold(dtype.size(), |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| bad("size overflows"))?;
    if end - begin != expected {
        return Err(bad(&format!(
            "shape {shape:?} of {dtype} needs {expected} bytes but data_offsets span {}",
            end - begin
        )));
    }
    Ok(TensorInfo {
        name: name.to_owned(),
        dtype,
        shape,
        data_offsets: (begin, end),
    })
}

/// Serializes named tensors (stored as `F32`, in the given order) plus
/// optional string metadata. Fails on duplicate or reserved names.
pub fn encode(tensors: &[(&str, &Tensor)], metadata: &[(&str, &str)]) -> io::Result<Vec<u8>> {
    encode_as(tensors, Dtype::F32, metadata)
}

/// Like [`encode`], storing every tensor as `dtype`: `F32` (exact) or
/// `BF16` (half the size, rounded to 8 significant bits). Other types are
/// an error.
pub fn encode_as(
    tensors: &[(&str, &Tensor)],
    dtype: Dtype,
    metadata: &[(&str, &str)],
) -> io::Result<Vec<u8>> {
    if !matches!(dtype, Dtype::F32 | Dtype::BF16) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("writing {dtype} tensors is not supported (use F32 or BF16)"),
        ));
    }
    let mut header = String::from("{");
    let mut first = true;
    let mut sep = |out: &mut String| {
        if !std::mem::take(&mut first) {
            out.push(',');
        }
    };
    if !metadata.is_empty() {
        sep(&mut header);
        json::write_string(&mut header, METADATA_KEY);
        header.push_str(":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if metadata[..i].iter().any(|(prev, _)| prev == k) {
                return Err(invalid(format!("duplicate metadata key {k:?}")));
            }
            if i > 0 {
                header.push(',');
            }
            json::write_string(&mut header, k);
            header.push(':');
            json::write_string(&mut header, v);
        }
        header.push('}');
    }
    let mut offset = 0usize;
    for (i, (name, t)) in tensors.iter().enumerate() {
        if *name == METADATA_KEY {
            return Err(invalid("\"__metadata__\" cannot be used as a tensor name"));
        }
        if tensors[..i].iter().any(|(prev, _)| prev == name) {
            return Err(invalid(format!("duplicate tensor name {name:?}")));
        }
        let size = t.numel() * dtype.size();
        sep(&mut header);
        json::write_string(&mut header, name);
        let shape: Vec<String> = t.shape().iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            ":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
            shape.join(","),
            offset + size
        ));
        offset += size;
    }
    header.push('}');
    // Pad with spaces so the data region starts 8-byte aligned.
    while (8 + header.len()) % 8 != 0 {
        header.push(' ');
    }

    let mut out = Vec::with_capacity(8 + header.len() + offset);
    out.extend((header.len() as u64).to_le_bytes());
    out.extend(header.as_bytes());
    for (_, t) in tensors {
        if dtype == Dtype::BF16 {
            out.extend(t.data().iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()));
        } else {
            out.extend(t.data().iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    Ok(out)
}

/// Writes named tensors to a safetensors file (see [`encode`]).
pub fn save(
    path: impl AsRef<Path>,
    tensors: &[(&str, &Tensor)],
    metadata: &[(&str, &str)],
) -> io::Result<()> {
    save_as(path, tensors, Dtype::F32, metadata)
}

/// Writes named tensors to a safetensors file as `dtype` (see [`encode_as`]).
pub fn save_as(
    path: impl AsRef<Path>,
    tensors: &[(&str, &Tensor)],
    dtype: Dtype,
    metadata: &[(&str, &str)],
) -> io::Result<()> {
    std::fs::write(path, encode_as(tensors, dtype, metadata)?)
}

/// Reads every tensor from a safetensors file, in data order.
pub fn load(path: impl AsRef<Path>) -> io::Result<Vec<(String, Tensor)>> {
    Ok(SafeTensors::read(path)?.tensors())
}
