#!/usr/bin/env python3
"""Compares Ferron's GPT-2 tokenizer with OpenAI's tiktoken on a large,
adversarial corpus: every text file in the repo plus random strings built
from tricky characters (contractions, all kinds of whitespace, combining
marks, CJK, emoji, digits in many scripts, lone control bytes...).

Needs tiktoken (e.g. in a throwaway venv) and data/gpt2:
    uv venv /tmp/ferron-tiktoken && VIRTUAL_ENV=/tmp/ferron-tiktoken uv pip install tiktoken
    /tmp/ferron-tiktoken/bin/python scripts/check_tokenizer_tiktoken.py
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import tiktoken

root = Path(__file__).resolve().parent.parent
enc = tiktoken.get_encoding("gpt2")

corpus = []
for p in sorted(root.glob("**/*")):
    if any(part in {"target", "data", ".git"} for part in p.parts) or not p.is_file():
        continue
    try:
        text = p.read_text()
    except (UnicodeDecodeError, OSError):
        continue
    corpus.append(text)
    corpus.extend(text.splitlines(keepends=True))

pool = list(
    "aZ09 '\"\t\n\r\x0b\x0c\x1c\x85\xa0   　​﻿"
    "sdmtlvrLLVE's't're've'm'll'd"
    "éßñǾेिัⒶⅫ½²٣४〇中文字日本語한국어ʰ"
    "🦀😀👍🏽\U0001F468‍\U0001F469!?.,;:-_()[]{}<>|\\/@#$%^&*+=~`"
    "\u0000\u007f­퟿\U0010ffff𝔘𝔫"
)
rng = random.Random(0)
for _ in range(30000):
    corpus.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 40))))
for c in range(0, 0x30000, 7):  # sweep of code points, a few per string
    if not 0xD800 <= c <= 0xDFFF:
        corpus.append(f"x{chr(c)}{chr(c)} {chr(c)}1 '{chr(c)}")

expected = [enc.encode_ordinary(s) for s in corpus]
result = subprocess.run(
    ["cargo", "run", "-q", "--release", "-p", "ferron-text", "--example", "bpe_encode",
     str(root / "data/gpt2")],
    input=json.dumps(corpus).encode(), capture_output=True, cwd=root, check=True,
)
sys.stderr.write(result.stderr.decode())
got = [[int(t) for t in line.split()] for line in result.stdout.decode().split("\n")[: len(corpus)]]

bad = [(s, e, g) for s, e, g in zip(corpus, expected, got) if e != g]
tokens = sum(map(len, expected))
print(f"{len(corpus)} strings, {tokens} tokens: {len(bad)} mismatches")
for s, e, g in bad[:10]:
    print(repr(s), "\n  tiktoken:", e, "\n  ferron:  ", g)
sys.exit(1 if bad else 0)
