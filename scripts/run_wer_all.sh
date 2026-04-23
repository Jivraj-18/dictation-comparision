#!/usr/bin/env bash
# Compute WER/CER for every transcript found under results/
# Skips any directory that has no transcript.txt yet.

set -euo pipefail
cd "$(dirname "$0")/.."

REF="transcript.md"

for dir in results/*/; do
    hyp="$dir/transcript.txt"
    out="$dir/wer.json"
    if [ -f "$hyp" ]; then
        label=$(basename "$dir")
        echo "  WER for $label ..."
        uv run scripts/compute_wer.py --hyp "$hyp" --ref "$REF" --out "$out"
    fi
done

# For sub-model dirs (e.g. results/01-faster-whisper/small/)
for dir in results/*/*/; do
    hyp="$dir/transcript.txt"
    out="$dir/wer.json"
    if [ -f "$hyp" ]; then
        label=$(basename "$(dirname "$dir")")/$(basename "$dir")
        echo "  WER for $label ..."
        uv run scripts/compute_wer.py --hyp "$hyp" --ref "$REF" --out "$out"
    fi
done
