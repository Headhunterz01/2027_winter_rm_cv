#!/bin/bash
set -eu
engine=$1
dest=$2
shift 2
mkdir -p "$dest"
for i in "$@"; do
 base="$dest/$engine$i"
 input="data/raw/$i.mp4"
 if [[ -e "$base" || -e "$base.csv" ]]; then echo "run exists: $base" >&2; exit 1; fi
 status=0
 build/"$engine" "$engine.yaml" "$input" "$base" >"$base.csv" 2>"$base.log" || status=$?
 if [[ $status != 0 && $status != 2 ]]; then cat "$base.log" >&2; exit "$status"; fi
 python3 tools/verify.py "$input" "$base" "$base.csv"
 cat "$base.csv"
done
