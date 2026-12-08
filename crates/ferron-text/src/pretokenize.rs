//! GPT-2's pre-tokenizer: splits text into the chunks that BPE runs on.
//!
//! It behaves exactly like matching this regex left to right (the pattern
//! from OpenAI's GPT-2 release and tiktoken's `gpt2` encoding), written out
//! by hand because Ferron has no regex engine:
//!
//! ```text
//! '(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! `\p{L}` uses the generated Unicode letter table, `\p{N}` is
//! [`char::is_numeric`] (general category N) and `\s` is
//! [`char::is_whitespace`] (the White_Space property), matching the
//! Unicode classes of the regex engine tiktoken uses.

use crate::unicode_letters::LETTERS;

/// Whether `c` is in Unicode general category L (`\p{L}`).
pub fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    let cp = c as u32;
    LETTERS
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if is_letter(c) {
        Class::Letter
    } else if c.is_numeric() {
        Class::Number
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// Splits `text` into GPT-2 pre-tokens. The pieces concatenate back to
/// `text` exactly.
pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < n {
        let end = match_at(&chars, i);
        debug_assert!(end > i);
        pieces.push(&text[byte_at(i)..byte_at(end)]);
        i = end;
    }
    pieces
}

/// The end (exclusive char index) of the regex match starting at `i`.
fn match_at(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    let c = |j: usize| chars[j].1;

    // '(?:[sdmt]|ll|ve|re)
    if c(i) == '\'' && i + 1 < n {
        match c(i + 1) {
            's' | 'd' | 'm' | 't' => return i + 2,
            'l' | 'v' | 'r' if i + 2 < n => {
                let pair = (c(i + 1), c(i + 2));
                if matches!(pair, ('l', 'l') | ('v', 'e') | ('r', 'e')) {
                    return i + 3;
                }
            }
            _ => {}
        }
    }

    //  ?\p{L}+ |  ?\p{N}+ |  ?[^\s\p{L}\p{N}]+
    // An optional leading space (U+0020 only) then a run of one class.
    let k = if c(i) == ' ' && i + 1 < n { i + 1 } else { i };
    let run_class = class(c(k));
    if run_class != Class::Space {
        let mut j = k + 1;
        while j < n && class(c(j)) == run_class {
            j += 1;
        }
        return j;
    }

    // \s+(?!\S) | \s+
    // A whitespace run that reaches the end is taken whole; one followed by
    // a non-space gives up its last character (which then prefixes the next
    // word), unless that would leave nothing.
    let mut e = i;
    while e < n && c(e).is_whitespace() {
        e += 1;
    }
    if e == n || e - i == 1 { e } else { e - 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_like_the_gpt2_regex() {
        assert_eq!(pretokenize("Hello world"), ["Hello", " world"]);
        assert_eq!(
            pretokenize("I'll  say it's 42!!  "),
            ["I", "'ll", " ", " say", " it", "'s", " 42", "!!", "  "]
        );
        assert_eq!(pretokenize("a\n\nb"), ["a", "\n", "\n", "b"]);
        assert_eq!(pretokenize("a \n b"), ["a", " \n", " b"]);
        assert_eq!(
            pretokenize("'sup 'LL ' x"),
            ["'s", "up", " '", "LL", " '", " x"]
        );
        assert_eq!(
            pretokenize("naïve café 中文 ٣٤"),
            ["naïve", " café", " 中文", " ٣٤"]
        );
        assert_eq!(pretokenize(" "), [" "]);
        assert_eq!(pretokenize(""), Vec::<&str>::new());
        assert_eq!(pretokenize("x  "), ["x", "  "]);
    }

    #[test]
    fn letters_follow_general_category() {
        assert!(is_letter('a') && is_letter('ß') && is_letter('中') && is_letter('ʰ'));
        // Alphabetic but not category L: a combining mark, a circled letter,
        // a Roman numeral (Nl).
        assert!('\u{0947}'.is_alphabetic() && !is_letter('\u{0947}'));
        assert!('Ⓐ'.is_alphabetic() && !is_letter('Ⓐ'));
        assert!(!is_letter('Ⅻ') && 'Ⅻ'.is_numeric());
        assert!(!is_letter('1') && !is_letter(' ') && !is_letter('_'));
    }
}
