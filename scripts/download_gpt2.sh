#!/usr/bin/env bash
# Downloads GPT-2 small (124M) weights and tokenizer files from Hugging Face
# into data/gpt2 (or the directory given). About 550 MB.
set -euo pipefail
dir="${1:-data/gpt2}"
base="https://huggingface.co/openai-community/gpt2/resolve/main"
mkdir -p "$dir"
for f in vocab.json merges.txt model.safetensors; do
  if [[ -f "$dir/$f" ]]; then echo "have $f"; continue; fi
  echo "fetching $f"
  curl -fL --retry 3 -o "$dir/$f.part" "$base/$f"
  mv "$dir/$f.part" "$dir/$f"
done
echo "GPT-2 ready in $dir"
