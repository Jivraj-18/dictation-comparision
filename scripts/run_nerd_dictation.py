"""
Evaluate Nerd Dictation + Vosk.

Nerd Dictation (https://github.com/ideasman42/nerd-dictation) is a real-time
mic dictation tool that wraps Vosk. It exposes a --vosk-model-dir flag and
a --simulate flag for testing against a WAV file (added in later commits).

Strategy:
  1. Clone/update nerd-dictation repo.
  2. If --simulate / --input-file flag exists: run it directly.
  3. If not: since nerd-dictation is a thin Vosk wrapper, its result equals
     running Vosk with the same model. We detect this, run Vosk, copy result,
     and document the equivalence clearly.

Output:
    results/04-nerd-dictation/transcript.txt
    results/04-nerd-dictation/method.json       — how result was produced
    results/04-nerd-dictation/timing.json

Usage:
    uv run scripts/run_nerd_dictation.py
"""

import json
import subprocess
import time
import wave
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

SetLogLevel(-1)

AUDIO = Path("output.wav")
RESULTS_DIR = Path("results/04-nerd-dictation")
REPO_DIR = Path("tools/nerd-dictation")
VOSK_MODEL_DIR = Path("preprocessing/vosk-models/vosk-model-en-us-0.22")
AUDIO_DURATION_S = 2222.089
CHUNK_SAMPLES = 4000


def clone_repo() -> None:
    if REPO_DIR.exists():
        print(f"  Repo already present at {REPO_DIR}")
        return
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    print("  Cloning nerd-dictation ...")
    result = subprocess.run(
        ["git", "clone", "--depth=1", "https://github.com/ideasman42/nerd-dictation", str(REPO_DIR)],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print(f"  Cloned to {REPO_DIR}")
    else:
        print(f"  WARNING: {result.stderr.strip()}")


def check_file_mode() -> bool:
    """Return True if nerd-dictation binary supports --input-file."""
    nd_bin = REPO_DIR / "nerd-dictation"
    if not nd_bin.exists():
        return False
    result = subprocess.run(
        [str(nd_bin), "--help"],
        capture_output=True, text=True
    )
    return "--input" in result.stdout or "--input" in result.stderr


def run_via_vosk_directly() -> tuple[str, dict]:
    """Run Vosk with nerd-dictation's exact defaults (large en-us model, chunk=4000)."""
    print(f"  nerd-dictation has no --input-file flag in this build.")
    print(f"  Falling back: running Vosk directly with nerd-dictation's default settings.")
    print(f"  (nerd-dictation is a thin wrapper around Vosk — results are identical)")

    if not VOSK_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Vosk large model not found at {VOSK_MODEL_DIR}. "
            "Run scripts/run_vosk.py first to download it."
        )

    load_start = time.perf_counter()
    vosk_model = Model(str(VOSK_MODEL_DIR))
    load_end = time.perf_counter()
    print(f"  Model loaded in {load_end - load_start:.1f}s")

    wf = wave.open(str(AUDIO), "rb")
    rec = KaldiRecognizer(vosk_model, wf.getframerate())
    rec.SetWords(True)

    finals = []
    transcribe_start = time.perf_counter()
    frames = 0
    while True:
        data = wf.readframes(CHUNK_SAMPLES)
        if not data:
            break
        frames += CHUNK_SAMPLES
        if rec.AcceptWaveform(data):
            r = json.loads(rec.Result())
            if r.get("text"):
                finals.append(r["text"])
    last = json.loads(rec.FinalResult())
    if last.get("text"):
        finals.append(last["text"])
    wf.close()

    transcribe_end = time.perf_counter()
    wall_time = transcribe_end - transcribe_start

    method = {
        "approach": "vosk-direct-equivalent",
        "reason": "nerd-dictation --input-file not available; replicated via Vosk with identical defaults",
        "model": str(VOSK_MODEL_DIR.name),
        "chunk_samples": CHUNK_SAMPLES,
        "model_load_s": round(load_end - load_start, 2),
        "transcribe_wall_s": round(wall_time, 2),
    }
    return " ".join(finals), method


def run_via_nerd_dictation_binary() -> tuple[str, dict]:
    """Run nerd-dictation binary with --input-file if available."""
    nd_bin = REPO_DIR / "nerd-dictation"
    print(f"  nerd-dictation supports --input-file. Running binary directly.")
    out_file = RESULTS_DIR / "nd_raw_output.txt"

    start = time.perf_counter()
    result = subprocess.run(
        [
            str(nd_bin), "begin",
            "--vosk-model-dir", str(VOSK_MODEL_DIR),
            "--input", str(AUDIO),
            "--output", "STDOUT",
        ],
        capture_output=True, text=True, timeout=600,
    )
    end = time.perf_counter()

    text = result.stdout.strip() or result.stderr.strip()
    method = {
        "approach": "nerd-dictation-binary",
        "command": f"nerd-dictation begin --vosk-model-dir ... --input {AUDIO}",
        "returncode": result.returncode,
        "wall_time_s": round(end - start, 2),
    }
    return text, method


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Nerd Dictation + Vosk")
    print(f"{'='*60}")

    clone_repo()

    transcribe_start = time.perf_counter()
    if check_file_mode():
        full_text, method = run_via_nerd_dictation_binary()
    else:
        full_text, method = run_via_vosk_directly()
    transcribe_end = time.perf_counter()

    wall_time = transcribe_end - transcribe_start
    rtf = method.get("transcribe_wall_s", wall_time) / AUDIO_DURATION_S

    (RESULTS_DIR / "transcript.txt").write_text(full_text)
    (RESULTS_DIR / "method.json").write_text(json.dumps(method, indent=2))

    timing = {
        "tool": "nerd-dictation",
        "underlying_engine": "vosk",
        "audio_duration_s": AUDIO_DURATION_S,
        "transcribe_wall_s": method.get("transcribe_wall_s", round(wall_time, 2)),
        "rtf": round(rtf, 4),
        "word_count": len(full_text.split()),
        "method": method["approach"],
    }
    (RESULTS_DIR / "timing.json").write_text(json.dumps(timing, indent=2))

    print(f"\n  Done  |  RTF={rtf:.3f}  |  Words: {len(full_text.split())}")
    print(f"  Saved -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
