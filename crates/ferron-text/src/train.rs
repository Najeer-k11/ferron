//! Learning a byte-level BPE vocabulary from text.
//!
//! The classic algorithm (Sennrich et al., 2016, as used for GPT-2):
//! pre-tokenize the corpus and count each distinct pre-token ("word"); start
//! from one token per byte; then repeatedly merge the most frequent adjacent
//! pair of tokens into a new token, until the vocabulary is full. Merges
//! never cross pre-token boundaries, exactly as at encoding time, so the
//! learned merge list plugs straight into [`BpeTokenizer`].
//!
//! Each merge only touches the words that contain the merged pair: pair
//! counts are updated incrementally and the most frequent pair comes from a
//! max-heap with lazily discarded stale entries, so training costs roughly
//! the size of the word list plus the work of the merges themselves rather
//! than a full rescan per merge.
//!
//! ```
//! use ferron_text::train::{WordCounts, train};
//!
//! let mut counts = WordCounts::new();
//! counts.add_text("low lower lowest low low");
//! let tok = train(&counts, 256 + 4, &["<|endoftext|>"]);
//! assert_eq!(tok.decode(&tok.encode("lowest")), "lowest");
//! assert!(tok.encode(" low").len() < " low".len()); // merged
//! ```

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::bpe::{BpeTokenizer, byte_to_char};
use crate::pretokenize::pretokenize;

/// How often each pre-token occurs in a corpus — the input to [`train`].
/// Count shards in parallel and [`merge`](Self::merge) them.
#[derive(Debug, Clone, Default)]
pub struct WordCounts {
    counts: HashMap<String, u64>,
}

impl WordCounts {
    pub fn new() -> Self {
        Self::default()
    }

    /// Counts the pre-tokens of `text`.
    pub fn add_text(&mut self, text: &str) {
        for piece in pretokenize(text) {
            match self.counts.get_mut(piece) {
                Some(c) => *c += 1,
                None => {
                    self.counts.insert(piece.to_owned(), 1);
                }
            }
        }
    }

    /// Adds the counts of `other`.
    pub fn merge(&mut self, other: WordCounts) {
        for (word, c) in other.counts {
            *self.counts.entry(word).or_insert(0) += c;
        }
    }

    /// Number of distinct pre-tokens.
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }
}

type Pair = (u32, u32);

/// Learns a byte-level BPE tokenizer with `vocab_size` tokens: the 256
/// byte tokens (ids 0–255, in byte order), then one token per merge in the
/// order learned, then `special_tokens` (registered, so
/// [`BpeTokenizer::encode_with_special`] recognizes them). Stops early if
/// no pair occurs at least twice.
///
/// Ties between equally frequent pairs go to the pair with the smaller ids,
/// so training is deterministic.
///
/// # Panics
/// If `vocab_size` leaves no room for the byte and special tokens.
pub fn train(counts: &WordCounts, vocab_size: usize, special_tokens: &[&str]) -> BpeTokenizer {
    assert!(
        vocab_size >= 256 + special_tokens.len(),
        "vocab_size {vocab_size} is smaller than 256 bytes + {} special tokens",
        special_tokens.len()
    );
    let num_merges = vocab_size - 256 - special_tokens.len();

    // Words in a fixed order (sorted), each as a sequence of token ids.
    let mut sorted: Vec<(&String, &u64)> = counts.counts.iter().collect();
    sorted.sort();
    let mut words: Vec<Vec<u32>> = sorted
        .iter()
        .map(|(w, _)| w.bytes().map(u32::from).collect())
        .collect();
    let freqs: Vec<i64> = sorted.iter().map(|(_, c)| **c as i64).collect();

    let mut pair_counts: HashMap<Pair, i64> = HashMap::new();
    // Words that contain (or once contained) each pair; stale entries are
    // harmless because a merge re-checks the word.
    let mut pair_words: HashMap<Pair, HashSet<usize>> = HashMap::new();
    for (i, w) in words.iter().enumerate() {
        for p in w.windows(2) {
            let pair = (p[0], p[1]);
            *pair_counts.entry(pair).or_insert(0) += freqs[i];
            pair_words.entry(pair).or_default().insert(i);
        }
    }
    let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = pair_counts
        .iter()
        .map(|(&pair, &c)| (c, Reverse(pair)))
        .collect();

    let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut merges: Vec<Pair> = Vec::with_capacity(num_merges);
    while merges.len() < num_merges {
        let Some((count, Reverse(pair))) = heap.pop() else {
            break;
        };
        if pair_counts.get(&pair) != Some(&count) {
            continue; // stale entry; the current count was pushed separately
        }
        if count < 2 {
            break;
        }
        let new_id = tokens.len() as u32;
        tokens.push([tokens[pair.0 as usize].as_slice(), &tokens[pair.1 as usize]].concat());
        merges.push(pair);

        let mut touched: HashSet<Pair> = HashSet::new();
        let mut users: Vec<usize> = pair_words
            .remove(&pair)
            .unwrap_or_default()
            .into_iter()
            .collect();
        users.sort_unstable();
        for i in users {
            let w = &mut words[i];
            if !w.windows(2).any(|p| (p[0], p[1]) == pair) {
                continue;
            }
            let f = freqs[i];
            for p in w.windows(2) {
                let old = (p[0], p[1]);
                *pair_counts.get_mut(&old).expect("counted pair") -= f;
                touched.insert(old);
            }
            let mut merged = Vec::with_capacity(w.len());
            let mut j = 0;
            while j < w.len() {
                if j + 1 < w.len() && (w[j], w[j + 1]) == pair {
                    merged.push(new_id);
                    j += 2;
                } else {
                    merged.push(w[j]);
                    j += 1;
                }
            }
            *w = merged;
            for p in w.windows(2) {
                let new = (p[0], p[1]);
                *pair_counts.entry(new).or_insert(0) += f;
                pair_words.entry(new).or_default().insert(i);
                touched.insert(new);
            }
        }
        pair_counts.remove(&pair);
        for p in touched {
            match pair_counts.get(&p) {
                Some(&c) if c > 0 => heap.push((c, Reverse(p))),
                Some(_) => {
                    pair_counts.remove(&p);
                }
                None => {}
            }
        }
    }

    // Spell the vocabulary and merges in GPT-2's file format and load them
    // through the regular, validated constructor.
    let spell = |bytes: &[u8]| bytes.iter().map(|&b| byte_to_char(b)).collect::<String>();
    let mut vocab_json = String::from("{");
    let all = tokens
        .iter()
        .map(|t| spell(t))
        .chain(special_tokens.iter().map(|s| s.to_string()));
    for (id, token) in all.enumerate() {
        if id > 0 {
            vocab_json.push(',');
        }
        ferron_tensor::json::write_string(&mut vocab_json, &token);
        vocab_json.push_str(&format!(":{id}"));
    }
    vocab_json.push('}');
    let mut merges_txt = String::from("#version: 0.2\n");
    for (l, r) in &merges {
        merges_txt.push_str(&spell(&tokens[*l as usize]));
        merges_txt.push(' ');
        merges_txt.push_str(&spell(&tokens[*r as usize]));
        merges_txt.push('\n');
    }
    let mut tok = BpeTokenizer::from_vocab_and_merges(vocab_json.as_bytes(), &merges_txt)
        .expect("a freshly trained vocabulary is consistent");
    for s in special_tokens {
        tok.add_special_token(s)
            .expect("special token is in the vocab");
    }
    tok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_the_most_frequent_pairs_first() {
        let mut counts = WordCounts::new();
        counts.add_text("aaab aaab aaab ab");
        // Pre-tokens: "aaab" ×1, " aaab" ×2, " ab" ×1. Pair counts:
        // (a,a) = 2·3 = 6, (a,b) = 4, (' ',a) = 3 → "aa" is merged first.
        let tok = train(&counts, 257, &[]);
        assert_eq!(tok.num_merges(), 1);
        assert_eq!(tok.id_to_token(256), Some("aa"));
    }

    #[test]
    fn round_trips_and_compresses() {
        let text = "The cat sat on the mat. The cat was happy. \
                    Once upon a time, the cat and the dog played.\n";
        let mut counts = WordCounts::new();
        counts.add_text(&text.repeat(20));
        let tok = train(&counts, 256 + 40 + 1, &["<|endoftext|>"]);
        assert_eq!(tok.vocab_size(), 297);
        assert_eq!(tok.decode(&tok.encode(text)), text);
        assert!(tok.encode(text).len() * 2 < text.len());
        // Unseen text still encodes (byte fallback) and round-trips.
        let other = "Zebras zig-zag! 🦀 ünïcödé";
        assert_eq!(tok.decode(&tok.encode(other)), other);
        // The special token is one id, appended after the merges.
        let ids = tok.encode_with_special("cat<|endoftext|>dog");
        assert!(ids.contains(&296));
    }

    #[test]
    fn stops_when_nothing_repeats_and_merges_shards() {
        let (mut a, mut b) = (WordCounts::new(), WordCounts::new());
        a.add_text("xy");
        b.add_text("xy");
        a.merge(b);
        assert_eq!(a.len(), 1);
        // "xy" twice: one merge, then no pair occurs twice.
        let tok = train(&a, 1000, &[]);
        assert_eq!(tok.num_merges(), 1);
        assert_eq!(tok.encode("xy").len(), 1);
    }
}
