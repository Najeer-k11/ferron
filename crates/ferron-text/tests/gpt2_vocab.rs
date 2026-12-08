//! Checks against the real GPT-2 vocabulary (expected ids from OpenAI's
//! tiktoken). Skipped unless data/gpt2 exists (scripts/download_gpt2.sh);
//! scripts/check_tokenizer_tiktoken.py runs the exhaustive comparison.

use ferron_text::{BpeTokenizer, ENDOFTEXT};

fn tokenizer() -> Option<BpeTokenizer> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/gpt2");
    if !std::path::Path::new(dir).join("vocab.json").exists() {
        eprintln!("skipping: GPT-2 tokenizer files not found in data/gpt2");
        return None;
    }
    Some(BpeTokenizer::gpt2(dir).unwrap())
}

#[test]
fn matches_tiktoken() {
    let Some(tok) = tokenizer() else { return };
    assert_eq!(tok.vocab_size(), 50257);
    assert_eq!(tok.num_merges(), 50000);
    let cases: [(&str, &[u32]); 4] = [
        ("Hello world", &[15496, 995]),
        (
            "I'll say it's  42!! naïve 中文 🦀\n\n",
            &[
                40, 1183, 910, 340, 338, 220, 5433, 3228, 41492, 220, 40792, 23877, 229, 12520, 99,
                222, 628,
            ],
        ),
        (
            "Machine intelligence, forged in Rust.",
            &[37573, 4430, 11, 24918, 287, 17103, 13],
        ),
        (ENDOFTEXT, &[27, 91, 437, 1659, 5239, 91, 29]),
    ];
    for (text, ids) in cases {
        assert_eq!(tok.encode(text), ids, "{text:?}");
        assert_eq!(tok.decode(ids), text);
    }
    assert_eq!(tok.encode_with_special("a<|endoftext|>b"), [64, 50256, 65]);
}
