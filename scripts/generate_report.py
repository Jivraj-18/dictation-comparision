"""
Generate comparison.md — the final evaluation report.

Sources:
  - results/*/timing.json          — per-tool timing
  - metrics/intrinsic.json         — word count, TTR, hallucination rate, etc.
  - metrics/pairwise_wer.json      — NxN WER agreement matrix (no single reference)
  - metrics/pairwise_cer.json      — NxN CER agreement matrix

AI Studio transcript is treated as one participant in the pairwise matrix,
NOT as ground truth.

Usage:
    uv run scripts/generate_report.py
"""

import json
from pathlib import Path

RESULTS_ROOT = Path("results")
METRICS_DIR  = Path("metrics")
OUTPUT       = Path("comparison.md")

SYSTEM_INFO = {
    "cpu":              "12-core",
    "ram":              "16 GB",
    "gpu":              "NVIDIA RTX 2050 — 4 GB VRAM  (compute 8.6)",
    "os":               "Ubuntu Linux",
    "audio_file":       "output.wav",
    "audio_duration_s": 2222.089,
    "audio_duration_min": round(2222.089 / 60, 1),
    "reference_note":   "transcript.md (AI Studio) is ONE participant in pairwise comparison — not treated as ground truth",
}

SETUP_EASE = {
    "01-faster-whisper": {
        "score": 1,
        "notes": "`pip install faster-whisper`. Model auto-downloads. Zero manual config. GPU auto-detected.",
        "setup_min": 2,
        "cli": True,
    },
    "02-vosk": {
        "score": 2,
        "notes": "`pip install vosk`. Download model zip from alphacephei.com (40 MB–1.8 GB). Pure CPU, no GPU needed.",
        "setup_min": 5,
        "cli": True,
    },
    "03-whisper-writer": {
        "score": 2,
        "notes": "git clone + `pip install -r requirements.txt`. Real-time mic app; file transcription replicated via its underlying faster-whisper config.",
        "setup_min": 5,
        "cli": True,
    },
    "04-nerd-dictation": {
        "score": 3,
        "notes": "git clone. Requires Vosk model pre-downloaded. Mic-first; file mode via Vosk directly (thin wrapper).",
        "setup_min": 10,
        "cli": True,
    },
    "06-parakeet-v3": {
        "score": 4,
        "notes": "`pip install nemo_toolkit[asr]` pulls ~5 GB (torch + CUDA). Model ~2.4 GB. CUDA 11.8+ required.",
        "setup_min": 30,
        "cli": True,
    },
    "07-openwhispr": {
        "score": 2,
        "notes": "`sudo dpkg -i OpenWhispr-1.6.10-linux-amd64.deb`. Electron GUI app. No CLI file mode.",
        "setup_min": 3,
        "cli": False,
    },
    "08-voxtype": {
        "score": 3,
        "notes": "Flatpak or AppImage install. System-tray dictation GUI.",
        "setup_min": 5,
        "cli": False,
    },
    "09-vocalinux": {
        "score": 3,
        "notes": "`pip install vocalinux` or .deb. System-tray GUI. Wraps Whisper/Vosk.",
        "setup_min": 5,
        "cli": False,
    },
}


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def fmt(val, digits=3, suffix=""):
    if val is None or val == "":
        return "—"
    try:
        return f"{float(val):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def collect_timings() -> dict[str, dict]:
    timings = {}
    for tool_dir in sorted(RESULTS_ROOT.iterdir()):
        if not tool_dir.is_dir():
            continue
        sub_dirs = [d for d in tool_dir.iterdir() if d.is_dir() and (d / "timing.json").exists()]
        if sub_dirs:
            for sub in sorted(sub_dirs):
                key = f"{tool_dir.name}/{sub.name}"
                timings[key] = load_json(sub / "timing.json")
        elif (tool_dir / "timing.json").exists():
            timings[tool_dir.name] = load_json(tool_dir / "timing.json")
    return timings


def pairwise_table(matrix: dict, labels: list[str], title: str) -> list[str]:
    """Render an NxN markdown table."""
    lines = [f"### {title}", ""]
    header = "| |" + "".join(f" {l} |" for l in labels)
    sep    = "|---|" + "".join("---|" for _ in labels)
    lines += [header, sep]
    for row_label in labels:
        row = f"| **{row_label}** |"
        for col_label in labels:
            if row_label == col_label:
                row += " — |"
            else:
                val = matrix.get(row_label, {}).get(col_label)
                row += f" {fmt(val, 3)} |"
        lines.append(row)
    lines.append("")
    return lines


def main() -> None:
    timings   = collect_timings()
    intrinsic = load_json(METRICS_DIR / "intrinsic.json")
    pw_wer    = load_json(METRICS_DIR / "pairwise_wer.json")
    pw_cer    = load_json(METRICS_DIR / "pairwise_cer.json")

    all_labels = sorted(set(list(intrinsic.keys()) + list(timings.keys())))
    cli_keys   = [k for k in all_labels if not SETUP_EASE.get(k.split("/")[0], {}).get("cli") is False]
    gui_keys   = [k for k in SETUP_EASE if not SETUP_EASE[k]["cli"]]

    lines = []

    # ── Header ──────────────────────────────────────────────────────────────
    lines += [
        "# Dictation Tool Evaluation",
        "",
        "## System",
        "",
    ]
    for k, v in SYSTEM_INFO.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "---", ""]

    # ── Setup ease summary ──────────────────────────────────────────────────
    lines += [
        "## Setup Ease (CLI tools, 1 = trivial → 5 = heavy)",
        "",
        "| Tool | Score | Est. setup time | Notes |",
        "|------|-------|-----------------|-------|",
    ]
    for key, e in SETUP_EASE.items():
        if e["cli"]:
            lines.append(f"| {key} | {e['score']}/5 | {e['setup_min']} min | {e['notes']} |")
    lines += ["", "---", ""]

    # ── Timing table ────────────────────────────────────────────────────────
    lines += [
        "## Timing",
        "",
        "RTF (Real-Time Factor) = wall_time / audio_duration. RTF < 1.0 means faster than real-time.",
        "",
        "| Tool | Model | Device | Load (s) | Transcribe (s) | RTF | Words | Segments |",
        "|------|-------|--------|----------|----------------|-----|-------|----------|",
    ]
    for key, t in timings.items():
        device  = t.get("device") or t.get("underlying_engine", "—")
        model   = t.get("model_size") or t.get("model_name") or t.get("model") or t.get("model_id", "—")
        segs    = t.get("segment_count") or t.get("final_segment_count", "—")
        lines.append(
            f"| {key} | {model} | {device} "
            f"| {fmt(t.get('model_load_s'), 1)} "
            f"| {fmt(t.get('transcribe_wall_s'), 1)} "
            f"| {fmt(t.get('rtf'), 3)} "
            f"| {t.get('word_count', '—')} "
            f"| {segs} |"
        )
    lines += ["", "---", ""]

    # ── Intrinsic quality metrics ────────────────────────────────────────────
    lines += [
        "## Intrinsic Output Metrics",
        "",
        "Computed on each tool's transcript alone — no reference needed.",
        "",
        "| Tool | Words | Unique | TTR | Sentences | Avg words/sent | Repeated 3-gram rate |",
        "|------|-------|--------|-----|-----------|----------------|----------------------|",
    ]
    for label in all_labels:
        m = intrinsic.get(label, {})
        if m:
            lines.append(
                f"| {label} "
                f"| {m.get('word_count', '—')} "
                f"| {m.get('unique_words', '—')} "
                f"| {fmt(m.get('type_token_ratio'), 3)} "
                f"| {m.get('sentence_count_approx', '—')} "
                f"| {fmt(m.get('avg_words_per_sentence'), 1)} "
                f"| {fmt(m.get('repeated_3gram_rate'), 4)} |"
            )
    lines += [
        "",
        "> **TTR** (Type-Token Ratio): higher = more vocabulary diversity.",
        "> **Repeated 3-gram rate**: fraction of trigrams that appear more than once — higher values may indicate hallucination/looping.",
        "",
        "---",
        "",
    ]

    # ── Top words per tool ───────────────────────────────────────────────────
    lines += ["## Top 20 Words per Tool", ""]
    for label in all_labels:
        m = intrinsic.get(label, {})
        if m.get("top_20_words"):
            top_str = ", ".join(f"{w}({c})" for w, c in m["top_20_words"][:10])
            lines.append(f"- **{label}**: {top_str}")
    lines += ["", "---", ""]

    # ── Pairwise agreement matrix ────────────────────────────────────────────
    if pw_wer:
        pw_labels = sorted(pw_wer.keys())
        lines += [
            "## Pairwise Agreement Matrix",
            "",
            "Lower values = tools agree more. `aistudio` = AI Studio transcript (one participant, not ground truth).",
            "",
        ]
        lines += pairwise_table(pw_wer, pw_labels, "Pairwise WER")
        lines += pairwise_table(pw_cer, pw_labels, "Pairwise CER")
        lines += ["---", ""]

    # ── GUI tools ────────────────────────────────────────────────────────────
    lines += [
        "## GUI-Only Tools",
        "",
        "These require a graphical session and mic input. Objective metrics not collected.",
        "To test with a file, route audio through a virtual PipeWire/PulseAudio sink:",
        "",
        "```bash",
        "# Create virtual mic",
        "pactl load-module module-null-sink sink_name=virt_mic sink_properties=device.description=VirtualMic",
        "pactl load-module module-loopback source=virt_mic.monitor",
        "# Play file into it",
        "ffplay -nodisp -autoexit output.wav -ao pulse -audio-device virt_mic",
        "# In the GUI tool: select 'VirtualMic' as input",
        "```",
        "",
        "| Tool | Setup ease | Est. setup time | Notes |",
        "|------|------------|-----------------|-------|",
    ]
    for key in gui_keys:
        e = SETUP_EASE[key]
        lines.append(f"| {key} | {e['score']}/5 | {e['setup_min']} min | {e['notes']} |")
    lines += ["", "---", ""]

    lines.append("*Generated by `scripts/generate_report.py`*")

    OUTPUT.write_text("\n".join(lines))
    print(f"Report written to {OUTPUT}")


if __name__ == "__main__":
    main()
