"""
DEPRECATED: Use scripts/compute_metrics.py instead.
This script computes WER against a single reference (transcript.md).
Since transcript.md is AI Studio output (not human ground truth), using it as
a reference is misleading. compute_metrics.py does pairwise comparison instead.

Kept for ad-hoc use only.

Compute WER, CER, MER for a hypothesis transcript against the AI Studio reference.

Usage:
    uv run scripts/compute_wer.py --hyp results/01-faster-whisper/transcript.txt \
                                  --ref transcript.md \
                                  --out results/01-faster-whisper/wer.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

from jiwer import compute_measures, cer


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)       # strip punctuation
    text = re.sub(r"\s+", " ", text).strip()   # collapse whitespace
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyp", required=True, help="Path to hypothesis transcript file")
    parser.add_argument("--ref", required=True, help="Path to reference transcript file (transcript.md)")
    parser.add_argument("--out", required=True, help="Output JSON path for metrics")
    args = parser.parse_args()

    ref_text = normalize(Path(args.ref).read_text())
    hyp_text = normalize(Path(args.hyp).read_text())

    if not hyp_text.strip():
        print("ERROR: hypothesis file is empty", file=sys.stderr)
        sys.exit(1)

    measures = compute_measures(ref_text, hyp_text)
    char_er = cer(ref_text, hyp_text)

    result = {
        "wer": round(measures["wer"], 4),
        "mer": round(measures["mer"], 4),        # Match Error Rate
        "wil": round(measures["wil"], 4),        # Word Information Lost
        "wip": round(measures["wip"], 4),        # Word Information Preserved
        "cer": round(char_er, 4),
        "hits": measures["hits"],
        "substitutions": measures["substitutions"],
        "deletions": measures["deletions"],
        "insertions": measures["insertions"],
        "ref_word_count": len(ref_text.split()),
        "hyp_word_count": len(hyp_text.split()),
    }

    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
