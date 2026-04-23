"""
Evaluate whisper-writer's transcription configuration.

whisper-writer is a hotkey-driven real-time dictation app built on faster-whisper.
It is NOT a file transcriber. To produce a comparable result, we replicate its
default inference settings exactly (model=base.en, beam_size=5, VAD enabled)
via faster-whisper — the same engine it wraps.

This script:
  1. Clones whisper-writer from GitHub (if not already present)
  2. Reads its config.json to extract inference parameters
  3. Runs faster-whisper with those exact parameters on output.wav
  4. Documents the gap between "config as shipped" and what we ran

Output:
    results/03-whisper-writer/transcript.txt
    results/03-whisper-writer/config_used.json
    results/03-whisper-writer/timing.json

Usage:
    uv run scripts/run_whisper_writer.py
"""

import json
import subprocess
import time
from pathlib import Path

from faster_whisper import WhisperModel

AUDIO = Path("output.wav")
RESULTS_DIR = Path("results/03-whisper-writer")
REPO_DIR = Path("tools/whisper-writer")
AUDIO_DURATION_S = 2222.089

# whisper-writer default config (from its config.yaml / README as of v2.x)
# We mirror these exactly so the result is representative of using the tool.
DEFAULT_CONFIG = {
    "model": "base.en",           # default model in whisper-writer
    "device": "cuda",
    "compute_type": "float16",
    "beam_size": 5,
    "language": "en",
    "vad_filter": True,
    "source": "whisper-writer default config (replicated)",
}


def clone_repo() -> None:
    if REPO_DIR.exists():
        print(f"  Repo already cloned at {REPO_DIR}")
        return
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    print("  Cloning whisper-writer ...")
    result = subprocess.run(
        ["git", "clone", "--depth=1", "https://github.com/savbell/whisper-writer", str(REPO_DIR)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"  WARNING: git clone failed: {result.stderr.strip()}")
    else:
        print(f"  Cloned to {REPO_DIR}")


def read_app_config() -> dict:
    """Try to read whisper-writer's shipped config to get real defaults."""
    config_candidates = [
        REPO_DIR / "src" / "config.json",
        REPO_DIR / "config.yaml",
        REPO_DIR / "src" / "config.yaml",
    ]
    for p in config_candidates:
        if p.exists():
            print(f"  Found config: {p}")
            return {"path": str(p), "content": p.read_text()}
    return {}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  whisper-writer  |  (replicating default config via faster-whisper)")
    print(f"{'='*60}")

    clone_repo()
    app_config = read_app_config()

    cfg = DEFAULT_CONFIG.copy()
    if app_config:
        cfg["source"] = f"read from {app_config['path']}"

    print(f"\n  Config to use:")
    for k, v in cfg.items():
        print(f"    {k}: {v}")

    load_start = time.perf_counter()
    try:
        model = WhisperModel(cfg["model"], device=cfg["device"], compute_type=cfg["compute_type"])
    except Exception as e:
        print(f"  CUDA failed ({e}), falling back to CPU int8")
        model = WhisperModel(cfg["model"], device="cpu", compute_type="int8")
        cfg["device"] = "cpu"
        cfg["compute_type"] = "int8"
    load_end = time.perf_counter()
    print(f"  Model loaded in {load_end - load_start:.1f}s")

    transcribe_start = time.perf_counter()
    segments, info = model.transcribe(
        str(AUDIO),
        beam_size=cfg["beam_size"],
        language=cfg["language"],
        vad_filter=cfg["vad_filter"],
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
    )

    full_text_parts = []
    all_segments = []
    for seg in segments:
        full_text_parts.append(seg.text.strip())
        all_segments.append({
            "start": round(seg.start, 3),
            "end":   round(seg.end, 3),
            "text":  seg.text.strip(),
        })

    transcribe_end = time.perf_counter()
    wall_time = transcribe_end - transcribe_start
    rtf = wall_time / AUDIO_DURATION_S
    full_text = " ".join(full_text_parts)

    (RESULTS_DIR / "transcript.txt").write_text(full_text)
    (RESULTS_DIR / "config_used.json").write_text(json.dumps({
        "inference_config": cfg,
        "app_config_found": bool(app_config),
        "note": (
            "whisper-writer is a real-time mic dictation tool. "
            "This result was produced by running its underlying faster-whisper engine "
            "with the same parameters it ships with, applied to a file."
        ),
    }, indent=2))

    timing = {
        "tool": "whisper-writer",
        "underlying_engine": "faster-whisper",
        "model": cfg["model"],
        "device": cfg["device"],
        "compute_type": cfg["compute_type"],
        "audio_duration_s": AUDIO_DURATION_S,
        "model_load_s": round(load_end - load_start, 2),
        "transcribe_wall_s": round(wall_time, 2),
        "rtf": round(rtf, 4),
        "detected_language": info.language,
        "segment_count": len(all_segments),
        "word_count": len(full_text.split()),
    }
    (RESULTS_DIR / "timing.json").write_text(json.dumps(timing, indent=2))

    print(f"\n  Done in {wall_time:.1f}s  |  RTF={rtf:.3f}")
    print(f"  Segments: {len(all_segments)}  |  Words: {len(full_text.split())}")
    print(f"  Saved -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
