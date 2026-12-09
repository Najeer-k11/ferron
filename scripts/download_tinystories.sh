#!/usr/bin/env bash
# Downloads the TinyStories-Instruct dataset (Eldan & Li, 2023,
# arXiv:2305.07759; license CDLA-Sharing-1.0) from Hugging Face into
# data/tinystories (or the directory given). About 2.7 GB.
set -euo pipefail
dir="${1:-data/tinystories}"
base="https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main"
mkdir -p "$dir"
for f in TinyStories-Instruct-valid.txt TinyStories-Instruct-train.txt; do
  if [[ -f "$dir/$f" ]]; then echo "have $f"; continue; fi
  echo "fetching $f"
  curl -fL --retry 3 -C - -o "$dir/$f.part" "$base/$f"
  mv "$dir/$f.part" "$dir/$f"
done
echo "TinyStories-Instruct ready in $dir"
