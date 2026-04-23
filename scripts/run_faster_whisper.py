"""
Evaluate faster-whisper on output.wav.

Runs two passes: model_size=small and model_size=medium.
Both use float16 on CUDA (RTX 2050 / 4 GB VRAM).
Falls back to int8 on CPU if CUDA OOM.

Output per model:
    results/01-faster-whisper/<model>/transcript.txt  — plain text
    results/01-faster-whisper/<model>/segments.json   — word-level segments
    results/01-faster-whisper/<model>/timing.json     — wall-time, RTF, model info

Usage:
    uv run scripts/run_faster_whisper.py
"""

import json
import time
from pathlib import Path

from faster_whisper import WhisperModel

AUDIO = Path("output.wav")
RESULTS_ROOT = Path("results/01-faster-whisper")
AUDIO_DURATION_S = 2222.089  # from ffprobe

MODELS = [
    {"size": "small",  "device": "cuda", "compute_type": "float16"},
    {"size": "medium", "device": "cuda", "compute_type": "float16"},
]


def transcribe(cfg: dict) -> None:
    model_size = cfg["size"]
    out_dir = RESULTS_ROOT / model_size
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  faster-whisper  |  model={model_size}  |  device={cfg['device']}  |  compute={cfg['compute_type']}")
    print(f"{'='*60}")

    load_start = time.perf_counter()
    try:
        model = WhisperModel(model_size, device=cfg["device"], compute_type=cfg["compute_type"])
    except Exception as e:
        print(f"  CUDA load failed ({e}), retrying on CPU int8")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        cfg["device"] = "cpu"
        cfg["compute_type"] = "int8"
    load_end = time.perf_counter()
    print(f"  Model loaded in {load_end - load_start:.1f}s")

    transcribe_start = time.perf_counter()
    segments, info = model.transcribe(
        str(AUDIO),
        beam_size=5,
        language="en",
        vad_filter=True,              # skip silent regions
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
    )

    full_text_parts = []
    all_segments = []
    for seg in segments:
        full_text_parts.append(seg.text.strip())
        seg_dict = {
            "start": round(seg.start, 3),
            "end":   round(seg.end, 3),
            "text":  seg.text.strip(),
            "avg_logprob": round(seg.avg_logprob, 4),
            "no_speech_prob": round(seg.no_speech_prob, 4),
            "words": [
                {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3), "prob": round(w.probability, 4)}
                for w in (seg.words or [])
            ],
        }
        all_segments.append(seg_dict)
        # Live progress every 50 segments
        if len(all_segments) % 50 == 0:
            print(f"  ...{len(all_segments)} segments processed ({seg.end:.0f}s / {AUDIO_DURATION_S:.0f}s)")

    transcribe_end = time.perf_counter()
    wall_time = transcribe_end - transcribe_start
    rtf = wall_time / AUDIO_DURATION_S

    full_text = " ".join(full_text_parts)

    (out_dir / "transcript.txt").write_text(full_text)
    (out_dir / "segments.json").write_text(json.dumps(all_segments, indent=2, ensure_ascii=False))

    timing = {
        "tool": "faster-whisper",
        "model_size": model_size,
        "device": cfg["device"],
        "compute_type": cfg["compute_type"],
        "audio_duration_s": AUDIO_DURATION_S,
        "model_load_s": round(load_end - load_start, 2),
        "transcribe_wall_s": round(wall_time, 2),
        "rtf": round(rtf, 4),
        "detected_language": info.language,
        "language_probability": round(info.language_probability, 4),
        "segment_count": len(all_segments),
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2))

    print(f"\n  Transcription done in {wall_time:.1f}s  |  RTF={rtf:.3f}  ({rtf:.1%} of real-time)")
    print(f"  Language detected: {info.language} ({info.language_probability:.1%} confidence)")
    print(f"  Segments: {len(all_segments)}  |  Words: {len(full_text.split())}")
    print(f"  Saved -> {out_dir}")


if __name__ == "__main__":
    for cfg in MODELS:
        transcribe(cfg)
    print("\nAll faster-whisper runs complete.")
