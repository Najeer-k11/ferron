#!/usr/bin/env bash
# Downloads and decompresses MNIST into data/mnist (or the directory given).
set -euo pipefail
dir="${1:-data/mnist}"
mirror="https://ossci-datasets.s3.amazonaws.com/mnist"
mkdir -p "$dir"
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  if [[ -f "$dir/$f" ]]; then echo "have $f"; continue; fi
  echo "fetching $f"
  curl -fsSL "$mirror/$f.gz" -o "$dir/$f.gz"
  gunzip -f "$dir/$f.gz"
done
echo "MNIST ready in $dir"
