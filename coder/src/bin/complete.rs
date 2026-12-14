//! Completes code from the command line.
//!
//! cargo run --release -p coder --bin complete -- FILE [--line N --col C]
//!     [--lines 1] [--gpu] [--weights PATH] [--data data/dart]
//!
//! Completes at line N, column C (both 1-based; default: the end of the
//! file). With `-` as FILE, reads the code before the cursor from stdin.
//! Prints the completion to stdout and its confidence to stderr.

use std::io::Read;

use coder::{CompleteOptions, DEFAULT_DATA_DIR, Engine};
use storyteller::{Args, exit_with};

fn main() {
    let args = Args::from_env();
    let file = std::env::args()
        .nth(1)
        .filter(|a| !a.starts_with("--"))
        .unwrap_or_else(|| exit_with("usage: complete FILE|- [--line N --col C] [--lines K]"));
    let source = if file == "-" {
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .unwrap_or_else(|e| exit_with(&e.to_string()));
        s
    } else {
        std::fs::read_to_string(&file).unwrap_or_else(|e| exit_with(&format!("{file}: {e}")))
    };
    let before = match args.value("--line") {
        Some(_) => {
            let line: usize = args.parse("--line", 1);
            let col: usize = args.parse("--col", usize::MAX);
            cursor_prefix(&source, line, col)
                .unwrap_or_else(|| exit_with(&format!("{file} has no line {line}")))
        }
        None => &source,
    };
    let data = args
        .value("--data")
        .unwrap_or_else(|| DEFAULT_DATA_DIR.into());
    let engine = Engine::load(
        args.value("--weights").as_deref(),
        &data,
        args.flag("--gpu"),
    )
    .unwrap_or_else(|e| exit_with(&e));
    let opts = CompleteOptions {
        max_lines: args.parse("--lines", 1),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let path = if file == "-" {
        "stdin.dart"
    } else {
        file.as_str()
    };
    let c = engine.complete(path, before, opts);
    println!("{}", c.text);
    eprintln!(
        "{} tokens in {:.0} ms, confidence {:.2} ({})",
        c.tokens,
        t0.elapsed().as_secs_f64() * 1e3,
        c.mean_logprob,
        engine.description
    );
}

/// The text before 1-based `line`, `col` (columns past the end of the
/// line stop at its end).
fn cursor_prefix(source: &str, line: usize, col: usize) -> Option<&str> {
    let mut start = 0;
    for _ in 1..line.max(1) {
        start += source[start..].find('\n')? + 1;
    }
    let end_of_line = source[start..]
        .find('\n')
        .map_or(source.len(), |i| start + i);
    let mut end = start;
    for (n, (i, c)) in source[start..end_of_line].char_indices().enumerate() {
        if n + 1 >= col {
            break;
        }
        end = start + i + c.len_utf8();
    }
    Some(&source[..end])
}

#[cfg(test)]
mod tests {
    use super::cursor_prefix;

    #[test]
    fn cursor_positions() {
        let s = "ab\ncdé\nf";
        assert_eq!(cursor_prefix(s, 1, 1), Some(""));
        assert_eq!(cursor_prefix(s, 1, 2), Some("a"));
        assert_eq!(cursor_prefix(s, 2, 3), Some("ab\ncd"));
        assert_eq!(cursor_prefix(s, 2, 99), Some("ab\ncdé"));
        assert_eq!(cursor_prefix(s, 3, 99), Some("ab\ncdé\nf"));
        assert_eq!(cursor_prefix(s, 4, 1), None);
    }
}
