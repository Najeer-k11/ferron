//! Gathers Dart sources into training corpora.
//!
//! cargo run --release -p coder --bin collect [-- --mine ~/Documents,~/code --public ...]
//!
//! - `--mine`: your projects (default `~/Documents,~/development/projects`)
//!   → `mine-train.txt` / `mine-valid.txt` (10% of files held out).
//! - `--public`: the Flutter SDK and the pub cache (default
//!   `~/development/flutter,~/.pub-cache`) → `public-train.txt` /
//!   `public-valid.txt` (1% held out). Of each pub-cache package only the
//!   newest version is used.
//!
//! Generated files, data files, files holding credentials and duplicates
//! (also across both sets: a file of yours is never in the public set) are
//! skipped. `files.tsv` lists every file with its fate.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use coder::corpus::{
    PackageNamer, content_hash, find_files, is_validation, latest_versions, reject_reason,
};
use coder::{DEFAULT_DATA_DIR, DataPaths, SEPARATOR, format_file};
use storyteller::{Args, exit_with};

fn main() {
    let args = Args::from_env();
    let home = std::env::var("HOME").unwrap_or_else(|_| exit_with("HOME is not set"));
    let dirs = |key: &str, default: &str| -> Vec<PathBuf> {
        args.value(key)
            .unwrap_or_else(|| default.replace('~', &home))
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| PathBuf::from(s.replace('~', &home)))
            .collect()
    };
    let mine = dirs("--mine", "~/Documents,~/development/projects");
    let public = dirs("--public", "~/development/flutter,~/.pub-cache");
    let paths = DataPaths::new(
        args.value("--data")
            .unwrap_or_else(|| DEFAULT_DATA_DIR.into()),
    );
    std::fs::create_dir_all(&paths.dir).expect("create data directory");

    let mut seen = HashSet::new();
    let mut namer = PackageNamer::new();
    let mut log = std::io::BufWriter::new(
        std::fs::File::create(paths.dir.join("files.tsv")).expect("create files.tsv"),
    );
    writeln!(log, "set\tfate\tname\tpath").unwrap();

    for (set, roots, txt, valid_pct) in [
        ("mine", &mine, &paths.mine_txt, 10),
        ("public", &public, &paths.public_txt, 1),
    ] {
        let mut out = [
            std::io::BufWriter::new(std::fs::File::create(&txt[0]).expect("create corpus")),
            std::io::BufWriter::new(std::fs::File::create(&txt[1]).expect("create corpus")),
        ];
        let mut kept = [(0usize, 0usize); 2]; // (files, bytes) per split
        let mut skipped: BTreeMap<&str, usize> = BTreeMap::new();
        for root in roots {
            for file in source_files(root) {
                let fate = match std::fs::read(&file).map(String::from_utf8) {
                    Err(_) => Err("unreadable"),
                    Ok(Err(_)) => Err("not UTF-8"),
                    Ok(Ok(text)) => match reject_reason(&file, &text) {
                        Some(why) => Err(why),
                        None if !seen.insert(content_hash(&text)) => Err("duplicate"),
                        None => Ok(text),
                    },
                };
                let name = namer.name(root, &file);
                match fate {
                    Ok(text) => {
                        let split = usize::from(is_validation(&name, valid_pct));
                        let example = format_file(&name, &text);
                        writeln!(out[split], "{example}{SEPARATOR}").expect("write corpus");
                        kept[split].0 += 1;
                        kept[split].1 += example.len();
                        let label = ["train", "valid"][split];
                        writeln!(log, "{set}\t{label}\t{name}\t{}", file.display()).unwrap();
                    }
                    Err(why) => {
                        *skipped.entry(why).or_default() += 1;
                        writeln!(log, "{set}\tskip: {why}\t{name}\t{}", file.display()).unwrap();
                    }
                }
            }
        }
        for o in &mut out {
            o.flush().expect("write corpus");
        }
        println!(
            "{set}: train {} files ({:.1} MB), valid {} files ({:.1} MB)",
            kept[0].0,
            kept[0].1 as f64 / 1e6,
            kept[1].0,
            kept[1].1 as f64 / 1e6
        );
        let skips: Vec<String> = skipped.iter().map(|(k, v)| format!("{k} {v}")).collect();
        println!("  skipped: {}", skips.join(", "));
    }
    log.flush().unwrap();
    println!(
        "wrote {} (see files.tsv for every file)",
        paths.dir.display()
    );
}

/// The Dart files under `root`. A pub cache (a folder with `hosted/`)
/// contributes only the newest version of each hosted package, plus its
/// git packages.
fn source_files(root: &Path) -> Vec<PathBuf> {
    let hosted = root.join("hosted");
    if !hosted.is_dir() {
        return find_files(root, "dart");
    }
    let mut files = Vec::new();
    let mut hosts: Vec<PathBuf> = read_dirs(&hosted);
    hosts.sort();
    for host in hosts {
        for pkg in latest_versions(&read_dirs(&host)) {
            files.extend(find_files(&pkg, "dart"));
        }
    }
    files.extend(find_files(&root.join("git"), "dart"));
    files
}

fn read_dirs(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect()
        })
        .unwrap_or_default()
}
