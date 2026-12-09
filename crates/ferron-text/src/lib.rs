//! # ferron-text
//!
//! Text processing for Ferron, written from scratch: a byte-level BPE
//! tokenizer compatible with GPT-2 (`vocab.json` + `merges.txt`), including
//! a hand-written equivalent of GPT-2's pre-tokenization regex, and a
//! trainer that learns new BPE vocabularies from text ([`train`]).
//!
//! ```no_run
//! use ferron_text::BpeTokenizer;
//!
//! let tok = BpeTokenizer::gpt2("data/gpt2")?;
//! let ids = tok.encode("Hello world");
//! assert_eq!(ids, [15496, 995]);
//! assert_eq!(tok.decode(&ids), "Hello world");
//! # Ok::<(), std::io::Error>(())
//! ```

pub mod bpe;
pub mod pretokenize;
pub mod train;
mod unicode_letters;

pub use bpe::{BpeTokenizer, ENDOFTEXT, byte_to_char};
pub use pretokenize::pretokenize;
