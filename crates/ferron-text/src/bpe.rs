//! Byte-level byte-pair encoding, as used by GPT-2.
//!
//! Text is UTF-8 encoded, split into pre-tokens ([`pretokenize`]), and each
//! pre-token's bytes are merged pairwise following the ranked merge list,
//! lowest rank first. Every byte has its own token, so any input — including
//! invalid-looking Unicode or binary-ish text — encodes without an "unknown"
//! token, and decoding recovers the exact bytes.
//!
//! GPT-2's `vocab.json` spells tokens with a reversible byte→character map
//! ([`byte_to_char`]) so that every byte is a printable character; e.g. the
//! space byte is `Ġ`.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use ferron_tensor::json::Json;

use crate::pretokenize::pretokenize;

/// GPT-2's end-of-text marker.
pub const ENDOFTEXT: &str = "<|endoftext|>";

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// GPT-2's byte→character map: printable Latin-1 bytes stand for
/// themselves; the other 68 bytes are mapped, in order, to U+0100 onwards.
pub fn byte_to_char(b: u8) -> char {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    if printable(b) {
        char::from(b)
    } else {
        let rank = (0..b).filter(|&x| !printable(x)).count() as u32;
        char::from_u32(256 + rank).expect("valid code point")
    }
}

/// A byte-level BPE tokenizer (GPT-2 compatible).
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    encoder: HashMap<String, u32>,
    /// Token strings indexed by id (`None` for ids absent from the vocab).
    decoder: Vec<Option<String>>,
    /// The id of each single-byte token.
    byte_ids: [u32; 256],
    /// (left, right) → (rank, merged id).
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Inverse of [`byte_to_char`].
    char_to_byte: HashMap<char, u8>,
    /// Special tokens recognized by [`encode_with_special`](Self::encode_with_special),
    /// longest first.
    special: Vec<(String, u32)>,
}

impl BpeTokenizer {
    /// Loads GPT-2 from a directory holding `vocab.json` and `merges.txt`,
    /// with `<|endoftext|>` registered as a special token.
    pub fn gpt2(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref();
        let mut tok = Self::from_files(dir.join("vocab.json"), dir.join("merges.txt"))?;
        tok.add_special_token(ENDOFTEXT)?;
        Ok(tok)
    }

    /// Loads a tokenizer from `vocab.json` and `merges.txt` files.
    pub fn from_files(vocab: impl AsRef<Path>, merges: impl AsRef<Path>) -> io::Result<Self> {
        let vocab = std::fs::read(vocab)?;
        let merges = std::fs::read_to_string(merges)?;
        Self::from_vocab_and_merges(&vocab, &merges)
    }

    /// Builds a tokenizer from the contents of `vocab.json` (token → id)
    /// and `merges.txt` (one `left right` pair per line, highest priority
    /// first; a leading `#version` line is skipped).
    pub fn from_vocab_and_merges(vocab_json: &[u8], merges_txt: &str) -> io::Result<Self> {
        let root = Json::parse(vocab_json).map_err(|e| invalid(format!("vocab.json: {e}")))?;
        let members = root
            .as_object()
            .ok_or_else(|| invalid("vocab.json must be an object"))?;
        let mut encoder = HashMap::with_capacity(members.len());
        let mut decoder: Vec<Option<String>> = Vec::new();
        for (token, id) in members {
            let id = id
                .as_u64()
                .and_then(|i| u32::try_from(i).ok())
                .ok_or_else(|| invalid(format!("vocab.json: bad id for {token:?}")))?;
            let slot = id as usize;
            if slot >= decoder.len() {
                decoder.resize(slot + 1, None);
            }
            if decoder[slot].is_some() {
                return Err(invalid(format!("vocab.json: id {id} is used twice")));
            }
            decoder[slot] = Some(token.clone());
            encoder.insert(token.clone(), id);
        }

        let mut byte_ids = [0u32; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for b in 0..=255u8 {
            let c = byte_to_char(b);
            char_to_byte.insert(c, b);
            byte_ids[b as usize] = *encoder
                .get(c.encode_utf8(&mut [0; 4]) as &str)
                .ok_or_else(|| invalid(format!("vocab has no token for byte {b:#04x}")))?;
        }

        let mut merges = HashMap::new();
        let lines = merges_txt.lines().filter(|l| !l.is_empty());
        for (rank, line) in lines.skip_while(|l| l.starts_with("#version")).enumerate() {
            let (left, right) = line
                .split_once(' ')
                .filter(|(_, r)| !r.contains(' '))
                .ok_or_else(|| invalid(format!("merges.txt: malformed line {line:?}")))?;
            let id = |t: &str| {
                encoder
                    .get(t)
                    .copied()
                    .ok_or_else(|| invalid(format!("merges.txt: {t:?} is not in the vocab")))
            };
            let pair = (id(left)?, id(right)?);
            let merged = id(&format!("{left}{right}"))?;
            // Keep the first (highest-priority) rank if a pair repeats.
            merges.entry(pair).or_insert((rank as u32, merged));
        }

        Ok(Self {
            encoder,
            decoder,
            byte_ids,
            merges,
            char_to_byte,
            special: Vec::new(),
        })
    }

    /// Registers a vocab token (e.g. `<|endoftext|>`) to be matched
    /// literally by [`encode_with_special`](Self::encode_with_special).
    pub fn add_special_token(&mut self, token: &str) -> io::Result<()> {
        let id = self
            .token_to_id(token)
            .ok_or_else(|| invalid(format!("special token {token:?} is not in the vocab")))?;
        if !self.special.iter().any(|(t, _)| t == token) {
            self.special.push((token.to_owned(), id));
            self.special
                .sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        }
        Ok(())
    }

    /// One more than the largest token id.
    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    /// The id of a token, spelled in the byte→character alphabet.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.encoder.get(token).copied()
    }

    /// The vocab spelling of a token id.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.decoder.get(id as usize)?.as_deref()
    }

    /// Number of merge rules.
    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// Encodes text, treating special-token spellings as ordinary text
    /// (tiktoken's `encode_ordinary`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for piece in pretokenize(text) {
            self.encode_piece(piece.as_bytes(), &mut ids);
        }
        ids
    }

    /// Encodes text, mapping registered special tokens (e.g.
    /// `<|endoftext|>`) to their ids.
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // The earliest special token; ties go to the longest.
            let next = self
                .special
                .iter()
                .filter_map(|(t, id)| rest.find(t.as_str()).map(|at| (at, t.len(), *id)))
                .min_by_key(|&(at, len, _)| (at, std::cmp::Reverse(len)));
            match next {
                Some((at, len, id)) => {
                    ids.extend(self.encode(&rest[..at]));
                    ids.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    ids.extend(self.encode(rest));
                    break;
                }
            }
        }
        ids
    }

    /// Applies the merges to one pre-token's bytes.
    fn encode_piece(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut symbols: Vec<u32> = bytes.iter().map(|&b| self.byte_ids[b as usize]).collect();
        while symbols.len() > 1 {
            // The lowest-ranked adjacent pair present.
            let best = symbols
                .windows(2)
                .filter_map(|w| {
                    self.merges
                        .get(&(w[0], w[1]))
                        .map(|&(r, m)| (r, w[0], w[1], m))
                })
                .min_by_key(|&(r, ..)| r);
            let Some((_, left, right, merged)) = best else {
                break;
            };
            // Merge every non-overlapping occurrence, left to right.
            let mut next = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(symbols[i]);
                    i += 1;
                }
            }
            symbols = next;
        }
        out.extend(symbols);
    }

    /// Writes the tokenizer as `vocab.json` and `merges.txt` in `dir` (the
    /// GPT-2 file format, so [`from_files`](Self::from_files) and other
    /// GPT-2 tooling can load it). Special tokens are part of the vocab
    /// but must be registered again after loading.
    pub fn save(&self, dir: impl AsRef<Path>) -> io::Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let mut vocab = String::from("{");
        let tokens = self
            .decoder
            .iter()
            .enumerate()
            .filter_map(|(id, t)| Some((id, t.as_ref()?)));
        for (i, (id, token)) in tokens.enumerate() {
            if i > 0 {
                vocab.push(',');
            }
            ferron_tensor::json::write_string(&mut vocab, token);
            vocab.push_str(&format!(":{id}"));
        }
        vocab.push('}');
        let mut ranked: Vec<(u32, (u32, u32))> = self
            .merges
            .iter()
            .map(|(&pair, &(rank, _))| (rank, pair))
            .collect();
        ranked.sort_unstable();
        let mut merges = String::from("#version: 0.2\n");
        for (_, (l, r)) in ranked {
            let spell = |id: u32| self.id_to_token(id).expect("merge parts are in the vocab");
            merges.push_str(&format!("{} {}\n", spell(l), spell(r)));
        }
        std::fs::write(dir.join("vocab.json"), vocab)?;
        std::fs::write(dir.join("merges.txt"), merges)
    }

    /// Decodes token ids to raw bytes.
    ///
    /// # Panics
    /// If an id is not in the vocab.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            let token = self
                .id_to_token(id)
                .unwrap_or_else(|| panic!("decode: token id {id} is not in the vocab"));
            for c in token.chars() {
                match self.char_to_byte.get(&c) {
                    Some(&b) => out.push(b),
                    // Tokens outside the byte alphabet (unusual) decode as
                    // their own UTF-8 text.
                    None => out.extend(c.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
        }
        out
    }

    /// Decodes token ids to text, replacing invalid UTF-8 (e.g. a character
    /// split across a token boundary at the end) with U+FFFD.
    ///
    /// # Panics
    /// If an id is not in the vocab.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_map_is_a_bijection_matching_gpt2() {
        let chars: std::collections::HashSet<char> = (0..=255).map(byte_to_char).collect();
        assert_eq!(chars.len(), 256);
        assert_eq!(byte_to_char(b' '), 'Ġ');
        assert_eq!(byte_to_char(b'\n'), 'Ċ');
        assert_eq!(byte_to_char(0), '\u{100}');
        assert_eq!(byte_to_char(b'A'), 'A');
        assert_eq!(byte_to_char(0xAD), '\u{143}');
    }

    /// A toy vocab: all 256 bytes plus a few merges.
    fn toy() -> BpeTokenizer {
        let mut vocab: Vec<String> = (0..=255).map(|b| byte_to_char(b).to_string()).collect();
        vocab.extend(["lo", "low", "Ġlow", "er", "<|endoftext|>"].map(String::from));
        let mut json = String::from("{");
        for (i, t) in vocab.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            ferron_tensor::json::write_string(&mut json, t);
            json.push_str(&format!(":{i}"));
        }
        json.push('}');
        let merges = "#version: 0.2\nl o\nlo w\ne r\nĠ low\n";
        let mut tok = BpeTokenizer::from_vocab_and_merges(json.as_bytes(), merges).unwrap();
        tok.add_special_token(ENDOFTEXT).unwrap();
        tok
    }

    #[test]
    fn merges_apply_by_rank() {
        let tok = toy();
        let id = |t: &str| tok.token_to_id(t).unwrap();
        assert_eq!(tok.num_merges(), 4);
        assert_eq!(tok.encode("lower low"), [id("low"), id("er"), id("Ġlow")]);
        assert_eq!(tok.decode(&tok.encode("lower low")), "lower low");
    }

    #[test]
    fn special_tokens_only_when_asked() {
        let tok = toy();
        let eot = tok.token_to_id(ENDOFTEXT).unwrap();
        let plain = tok.encode("a<|endoftext|>b");
        assert!(!plain.contains(&eot));
        assert_eq!(tok.decode(&plain), "a<|endoftext|>b");
        let special = tok.encode_with_special("a<|endoftext|>b");
        assert_eq!(
            special,
            [tok.encode("a"), vec![eot], tok.encode("b")].concat()
        );
        assert_eq!(tok.decode(&special), "a<|endoftext|>b");
    }

    #[test]
    fn arbitrary_bytes_round_trip() {
        let tok = toy();
        let text = "héllo\u{0}\t🦀 wörld\r\n  ";
        assert_eq!(tok.decode(&tok.encode(text)), text);
        // Splitting a multi-byte character yields replacement characters.
        let ids = tok.encode("é");
        assert_eq!(ids.len(), 2);
        assert_eq!(tok.decode(&ids[..1]), "\u{fffd}");
    }

    #[test]
    fn save_and_reload_round_trip() {
        let tok = toy();
        let dir = std::env::temp_dir().join(format!("ferron-bpe-save-{}", std::process::id()));
        tok.save(&dir).unwrap();
        let back =
            BpeTokenizer::from_files(dir.join("vocab.json"), dir.join("merges.txt")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(back.vocab_size(), tok.vocab_size());
        assert_eq!(back.num_merges(), tok.num_merges());
        let text = "lower low lowest";
        assert_eq!(back.encode(text), tok.encode(text));
    }

    #[test]
    fn rejects_inconsistent_files() {
        let vocab = br#"{"a": 0}"#;
        assert!(
            BpeTokenizer::from_vocab_and_merges(vocab, "").is_err(),
            "missing bytes"
        );
        assert!(BpeTokenizer::from_vocab_and_merges(b"[]", "").is_err());
    }
}
