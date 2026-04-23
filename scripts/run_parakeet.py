"""
Evaluate NVIDIA Parakeet-tdt-0.6b-v3 via NeMo toolkit.

Model: nvidia/parakeet-tdt-0.6b-v3
  - 600M parameter TDT (Token and Duration Transducer)
  - State-of-the-art accuracy on LibriSpeech
  - Runs on CPU (GPU in ERR state post-crash; remove CUDA_VISIBLE_DEVICES override to use GPU)

Strategy: split audio into 30-second chunks, transcribe each, concatenate.
NeMo's transcribe() hangs on a single 37-minute file on CPU — chunking fixes this.

Output:
    results/06-parakeet-v3/transcript.txt
    results/06-parakeet-v3/chunks.json      — per-chunk timing + text
    results/06-parakeet-v3/timing.json

Usage:
    uv run scripts/run_parakeet.py
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

# GPU restored — running on CUDA. (Was temporarily disabled post-crash.)

AUDIO = Path("output.wav")
RESULTS_DIR = Path("results/06-parakeet-v3")
AUDIO_DURATION_S = 2222.089
MODEL_ID = "nvidia/parakeet-tdt-0.6b-v3"
CHUNK_S = 30        # seconds per chunk — safe for CPU RAM
SAMPLE_RATE = 16000


def split_audio_chunks(audio_path: Path, chunk_s: int) -> list[tuple[float, float, Path]]:
    """Split wav into fixed-length chunks via ffmpeg. Returns list of (start, end, path)."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="parakeet_chunks_"))
    chunks = []
    start = 0.0
    idx = 0
    while start < AUDIO_DURATION_S:
        end = min(start + chunk_s, AUDIO_DURATION_S)
        out = tmp_dir / f"chunk_{idx:04d}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-ss", str(start), "-t", str(end - start),
             "-i", str(audio_path), str(out)],
            check=True,
        )
        chunks.append((start, end, out))
        start = end
        idx += 1
    print(f"  Split into {len(chunks)} chunks of {chunk_s}s each")
    return chunks


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Parakeet  |  model={MODEL_ID}  |  chunked CPU inference")
    print(f"{'='*60}")

    import torch
    print(f"  PyTorch {torch.__version__}  |  CUDA: {torch.cuda.is_available()}")

    import nemo.collections.asr as nemo_asr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    load_start = time.perf_counter()
    print(f"  Loading model to CPU first, then fp16 -> GPU ...")
    # Load to CPU to avoid OOM during checkpoint deserialization on 4 GB GPU.
    # Convert to fp16 before moving to GPU: fp32 checkpoint is ~2.4 GB which
    # exceeds available VRAM after driver/display overhead (~3.68 GB usable).
    # fp16 halves this to ~1.2 GB, well within budget.
    model = nemo_asr.models.ASRModel.from_pretrained(model_name=MODEL_ID, map_location="cpu")
    model.eval()
    if device == "cuda":
        model = model.half().cuda()
        print(f"  Moved to GPU as fp16. VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    load_end = time.perf_counter()
    print(f"  Model loaded in {load_end - load_start:.1f}s")

    print(f"\n  Splitting {AUDIO} into {CHUNK_S}s chunks ...")
    chunks = split_audio_chunks(AUDIO, CHUNK_S)
    total_chunks = len(chunks)

    transcribe_start = time.perf_counter()
    chunk_results = []
    all_text_parts = []

    for i, (start, end, chunk_path) in enumerate(chunks):
        t0 = time.perf_counter()
        try:
            hyps = model.transcribe([str(chunk_path)], timestamps=False)
            text = hyps[0] if isinstance(hyps[0], str) else hyps[0].text
        except Exception as e:
            print(f"  WARNING chunk {i}: {e}")
            text = ""
        t1 = time.perf_counter()

        chunk_dur = end - start
        chunk_rtf = (t1 - t0) / chunk_dur if chunk_dur > 0 else 0

        chunk_results.append({
            "chunk_idx": i,
            "start_s": round(start, 2),
            "end_s": round(end, 2),
            "duration_s": round(chunk_dur, 2),
            "text": text,
            "wall_s": round(t1 - t0, 2),
            "rtf": round(chunk_rtf, 3),
        })
        all_text_parts.append(text)

        if (i + 1) % 10 == 0 or (i + 1) == total_chunks:
            elapsed = time.perf_counter() - transcribe_start
            pct = (i + 1) / total_chunks * 100
            eta = elapsed / (i + 1) * (total_chunks - i - 1)
            print(f"  [{i+1}/{total_chunks}] {pct:.0f}%  elapsed={elapsed:.0f}s  ETA={eta:.0f}s  last_rtf={chunk_rtf:.2f}")

        # Clean up chunk file to save disk
        chunk_path.unlink(missing_ok=True)

    transcribe_end = time.perf_counter()
    wall_time = transcribe_end - transcribe_start
    rtf = wall_time / AUDIO_DURATION_S

    full_text = " ".join(t for t in all_text_parts if t)

    (RESULTS_DIR / "transcript.txt").write_text(full_text)
    (RESULTS_DIR / "chunks.json").write_text(json.dumps(chunk_results, indent=2, ensure_ascii=False))

    timing = {
        "tool": "parakeet-tdt",
        "model_id": MODEL_ID,
        "device": device,
        "precision": "fp16" if device == "cuda" else "fp32",
        "chunk_duration_s": CHUNK_S,
        "total_chunks": total_chunks,
        "audio_duration_s": AUDIO_DURATION_S,
        "model_load_s": round(load_end - load_start, 2),
        "transcribe_wall_s": round(wall_time, 2),
        "rtf": round(rtf, 4),
        "word_count": len(full_text.split()),
    }
    (RESULTS_DIR / "timing.json").write_text(json.dumps(timing, indent=2))

    print(f"\n  Done in {wall_time:.1f}s  |  RTF={rtf:.3f}")
    print(f"  Word count: {len(full_text.split())}  |  Saved -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
