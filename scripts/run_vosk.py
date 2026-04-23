"""
Evaluate Vosk on output.wav.

Downloads two models if not present:
  - vosk-model-small-en-us-0.15  (~40 MB, fast CPU)
  - vosk-model-en-us-0.22        (~1.8 GB, accurate CPU)

Streams the WAV in 4000-sample chunks to simulate real-time dictation.
Captures both partial and final results.

Output per model:
    results/02-vosk/<model>/transcript.txt
    results/02-vosk/<model>/partials.json   — streaming partial results
    results/02-vosk/<model>/timing.json

Usage:
    uv run scripts/run_vosk.py
"""

import json
import os
import time
import urllib.request
import wave
import zipfile
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

SetLogLevel(-1)  # suppress Kaldi verbose logs

AUDIO = Path("output.wav")
RESULTS_ROOT = Path("results/02-vosk")
MODELS_DIR = Path("preprocessing/vosk-models")
AUDIO_DURATION_S = 2222.089
CHUNK_SAMPLES = 4000   # ~0.25s at 16kHz — realistic real-time chunk size

MODELS = [
    {
        "name": "vosk-model-small-en-us-0.15",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "description": "Small (~40 MB) — fast, suitable for edge/embedded",
    },
    {
        "name": "vosk-model-en-us-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip",
        "description": "Large (~1.8 GB) — highest accuracy for US English",
    },
]


def download_model(model_info: dict) -> Path:
    model_path = MODELS_DIR / model_info["name"]
    if model_path.exists():
        print(f"  Model already present: {model_path}")
        return model_path

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = MODELS_DIR / f"{model_info['name']}.zip"
    print(f"  Downloading {model_info['name']} ...")
    dl_start = time.perf_counter()

    def reporthook(block, block_size, total):
        downloaded = block * block_size
        if total > 0 and block % 500 == 0:
            pct = downloaded / total * 100
            mb = downloaded / 1e6
            print(f"    {pct:.0f}%  {mb:.0f} MB", end="\r")

    urllib.request.urlretrieve(model_info["url"], zip_path, reporthook)
    dl_end = time.perf_counter()
    print(f"\n  Downloaded in {dl_end - dl_start:.1f}s. Extracting...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(MODELS_DIR)
    os.remove(zip_path)
    print(f"  Extracted to {model_path}")
    return model_path


def transcribe(model_info: dict) -> None:
    model_name = model_info["name"]
    out_dir = RESULTS_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Vosk  |  model={model_name}")
    print(f"  {model_info['description']}")
    print(f"{'='*60}")

    model_path = download_model(model_info)

    load_start = time.perf_counter()
    vosk_model = Model(str(model_path))
    load_end = time.perf_counter()
    print(f"  Model loaded in {load_end - load_start:.1f}s")

    wf = wave.open(str(AUDIO), "rb")
    sample_rate = wf.getframerate()
    recognizer = KaldiRecognizer(vosk_model, sample_rate)
    recognizer.SetWords(True)   # enable word-level timestamps

    partials = []
    finals = []
    transcribe_start = time.perf_counter()
    frames_read = 0

    while True:
        data = wf.readframes(CHUNK_SAMPLES)
        if not data:
            break
        frames_read += CHUNK_SAMPLES
        elapsed_audio = frames_read / sample_rate

        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            if result.get("text"):
                finals.append(result)
                if len(finals) % 50 == 0:
                    print(f"  ...{len(finals)} final segments ({elapsed_audio:.0f}s audio processed)")
        else:
            partial = json.loads(recognizer.PartialResult())
            if partial.get("partial"):
                partials.append({"t": round(elapsed_audio, 2), "partial": partial["partial"]})

    # flush last segment
    last = json.loads(recognizer.FinalResult())
    if last.get("text"):
        finals.append(last)

    wf.close()
    transcribe_end = time.perf_counter()
    wall_time = transcribe_end - transcribe_start
    rtf = wall_time / AUDIO_DURATION_S

    full_text = " ".join(f["text"] for f in finals)

    (out_dir / "transcript.txt").write_text(full_text)
    (out_dir / "partials.json").write_text(json.dumps(partials, indent=2, ensure_ascii=False))
    (out_dir / "finals.json").write_text(json.dumps(finals, indent=2, ensure_ascii=False))

    timing = {
        "tool": "vosk",
        "model_name": model_name,
        "model_description": model_info["description"],
        "audio_duration_s": AUDIO_DURATION_S,
        "chunk_samples": CHUNK_SAMPLES,
        "chunk_duration_ms": round(CHUNK_SAMPLES / 16000 * 1000, 1),
        "model_load_s": round(load_end - load_start, 2),
        "transcribe_wall_s": round(wall_time, 2),
        "rtf": round(rtf, 4),
        "final_segment_count": len(finals),
        "partial_count": len(partials),
        "word_count": len(full_text.split()),
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2))

    print(f"\n  Done in {wall_time:.1f}s  |  RTF={rtf:.3f}  ({rtf:.1%} of real-time)")
    print(f"  Final segments: {len(finals)}  |  Partials captured: {len(partials)}")
    print(f"  Word count: {len(full_text.split())}  |  Saved -> {out_dir}")


if __name__ == "__main__":
    for m in MODELS:
        transcribe(m)
    print("\nAll Vosk runs complete.")
