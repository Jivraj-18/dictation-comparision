"""
Compute all intrinsic and pairwise metrics for every transcript.

Intrinsic (per-tool, no reference needed):
  - word_count, unique_words, type_token_ratio
  - sentence_count (approx: split on . ? !)
  - avg_word_length
  - repeated_ngram_rate  (n=3; proxy for hallucination / looping)
  - top_20_words

Pairwise (every tool vs every other tool):
  - WER, CER, MER between all pairs

AI Studio transcript (transcript.md) is treated as just another tool
named "aistudio" in the pairwise matrix — not as ground truth.

Outputs:
  metrics/intrinsic.json         — per-tool stats
  metrics/pairwise_wer.json      — NxN WER matrix
  metrics/pairwise_cer.json      — NxN CER matrix

Usage:
    uv run scripts/compute_metrics.py
"""

import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

from jiwer import compute_measures, cer as compute_cer

RESULTS_ROOT = Path("results")
METRICS_DIR = Path("metrics")
REF_TRANSCRIPT = Path("transcript.md")


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def repeated_ngram_rate(words: list[str], n: int = 3) -> float:
    """Fraction of n-grams that appear more than once — hallucination proxy."""
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(1 for c in counts.values() if c > 1)
    return round(repeated / len(ngrams), 4) if ngrams else 0.0


def intrinsic_metrics(text: str, label: str) -> dict:
    norm = normalize(text)
    words = norm.split()
    unique = set(words)

    # sentence approximation
    sentences = [s.strip() for s in re.split(r"[.?!]", text) if s.strip()]

    word_freq = Counter(words)
    top_20 = word_freq.most_common(20)

    return {
        "label": label,
        "word_count": len(words),
        "unique_words": len(unique),
        "type_token_ratio": round(len(unique) / len(words), 4) if words else 0,
        "sentence_count_approx": len(sentences),
        "avg_words_per_sentence": round(len(words) / len(sentences), 1) if sentences else 0,
        "avg_word_length": round(sum(len(w) for w in words) / len(words), 2) if words else 0,
        "repeated_3gram_rate": repeated_ngram_rate(words, 3),
        "top_20_words": top_20,
        "char_count": len(text),
    }


def collect_transcripts() -> dict[str, str]:
    """Collect all transcripts. Includes sub-model dirs and aistudio."""
    transcripts = {}

    # AI Studio reference as a participant
    if REF_TRANSCRIPT.exists():
        transcripts["aistudio"] = REF_TRANSCRIPT.read_text()

    for tool_dir in sorted(RESULTS_ROOT.iterdir()):
        if not tool_dir.is_dir():
            continue
        # Check sub-model dirs
        sub_dirs = [d for d in tool_dir.iterdir() if d.is_dir() and (d / "transcript.txt").exists()]
        if sub_dirs:
            for sub in sorted(sub_dirs):
                key = f"{tool_dir.name}/{sub.name}"
                transcripts[key] = (sub / "transcript.txt").read_text()
        elif (tool_dir / "transcript.txt").exists():
            transcripts[tool_dir.name] = (tool_dir / "transcript.txt").read_text()

    return transcripts


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    transcripts = collect_transcripts()
    if not transcripts:
        print("No transcripts found yet. Run tool scripts first.")
        return

    print(f"Found {len(transcripts)} transcripts: {', '.join(transcripts)}")

    # Intrinsic metrics
    intrinsic = {}
    for label, text in transcripts.items():
        intrinsic[label] = intrinsic_metrics(text, label)
        m = intrinsic[label]
        print(f"  {label}: {m['word_count']} words, {m['unique_words']} unique, "
              f"TTR={m['type_token_ratio']}, ngram_repeat={m['repeated_3gram_rate']}")

    (METRICS_DIR / "intrinsic.json").write_text(json.dumps(intrinsic, indent=2, ensure_ascii=False))
    print(f"\nIntrinsic metrics saved -> {METRICS_DIR}/intrinsic.json")

    # Pairwise WER / CER
    labels = list(transcripts.keys())
    pairwise_wer = {a: {} for a in labels}
    pairwise_cer = {a: {} for a in labels}

    for ref_label, hyp_label in combinations(labels, 2):
        ref_text = normalize(transcripts[ref_label])
        hyp_text = normalize(transcripts[hyp_label])

        try:
            m = compute_measures(ref_text, hyp_text)
            wer_val = round(m["wer"], 4)
            cer_val = round(compute_cer(ref_text, hyp_text), 4)
        except Exception as e:
            print(f"  WARNING: WER({ref_label} vs {hyp_label}) failed: {e}")
            wer_val = None
            cer_val = None

        pairwise_wer[ref_label][hyp_label] = wer_val
        pairwise_wer[hyp_label][ref_label] = wer_val   # symmetric
        pairwise_cer[ref_label][hyp_label] = cer_val
        pairwise_cer[hyp_label][ref_label] = cer_val

        print(f"  WER({ref_label} ↔ {hyp_label}): {wer_val}  CER: {cer_val}")

    (METRICS_DIR / "pairwise_wer.json").write_text(json.dumps(pairwise_wer, indent=2))
    (METRICS_DIR / "pairwise_cer.json").write_text(json.dumps(pairwise_cer, indent=2))
    print(f"\nPairwise matrices saved -> {METRICS_DIR}/")


if __name__ == "__main__":
    main()
