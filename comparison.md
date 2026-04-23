# Dictation Tool Evaluation

## System

- **cpu**: 12-core
- **ram**: 16 GB
- **gpu**: NVIDIA RTX 2050 — 4 GB VRAM  (compute 8.6)
- **os**: Ubuntu Linux
- **audio_file**: output.wav
- **audio_duration_s**: 2222.089
- **audio_duration_min**: 37.0
- **reference_note**: transcript.md (AI Studio) is ONE participant in pairwise comparison — not treated as ground truth

---

## Setup Ease (CLI tools, 1 = trivial → 5 = heavy)

| Tool | Score | Est. setup time | Notes |
|------|-------|-----------------|-------|
| 01-faster-whisper | 1/5 | 2 min | `pip install faster-whisper`. Model auto-downloads. Zero manual config. GPU auto-detected. |
| 02-vosk | 2/5 | 5 min | `pip install vosk`. Download model zip from alphacephei.com (40 MB–1.8 GB). Pure CPU, no GPU needed. |
| 03-whisper-writer | 2/5 | 5 min | git clone + `pip install -r requirements.txt`. Real-time mic app; file transcription replicated via its underlying faster-whisper config. |
| 04-nerd-dictation | 3/5 | 10 min | git clone. Requires Vosk model pre-downloaded. Mic-first; file mode via Vosk directly (thin wrapper). |
| 06-parakeet-v3 | 4/5 | 30 min | `pip install nemo_toolkit[asr]` pulls ~5 GB (torch + CUDA). Model ~2.4 GB. CUDA 11.8+ required. |

---

## Timing

RTF (Real-Time Factor) = wall_time / audio_duration. RTF < 1.0 means faster than real-time.

| Tool | Model | Device | Load (s) | Transcribe (s) | RTF | Words | Segments |
|------|-------|--------|----------|----------------|-----|-------|----------|
| 01-faster-whisper/medium | medium | cuda | 177.2 | 142.5 | 0.064 | 3374 | 518 |
| 01-faster-whisper/small | small | cuda | 50.2 | 60.6 | 0.027 | 3229 | 379 |
| 02-vosk/vosk-model-en-us-0.22 | vosk-model-en-us-0.22 | — | 10.1 | 1468.0 | 0.661 | 3401 | 290 |
| 02-vosk/vosk-model-small-en-us-0.15 | vosk-model-small-en-us-0.15 | — | 0.2 | 121.8 | 0.055 | 3604 | 356 |
| 03-whisper-writer | base.en | cuda | 26.7 | 75.6 | 0.034 | 3283 | 321 |
| 04-nerd-dictation | — | vosk | — | 988.5 | 0.445 | 3401 | — |
| 06-parakeet-v3 | nvidia/parakeet-tdt-0.6b-v3 | cuda | 12.5 | 12.0 | 0.005 | 3597 | — |

---

## Intrinsic Output Metrics

Computed on each tool's transcript alone — no reference needed.

| Tool | Words | Unique | TTR | Sentences | Avg words/sent | Repeated 3-gram rate |
|------|-------|--------|-----|-----------|----------------|----------------------|
| 01-faster-whisper/medium | 3374 | 753 | 0.223 | 366 | 9.2 | 0.0362 |
| 01-faster-whisper/small | 3229 | 730 | 0.226 | 399 | 8.1 | 0.0338 |
| 02-vosk/vosk-model-en-us-0.22 | 3401 | 995 | 0.293 | 1 | 3401.0 | 0.0191 |
| 02-vosk/vosk-model-small-en-us-0.15 | 3604 | 955 | 0.265 | 1 | 3604.0 | 0.0161 |
| 03-whisper-writer | 3283 | 743 | 0.226 | 258 | 12.7 | 0.0347 |
| 04-nerd-dictation | 3401 | 995 | 0.293 | 1 | 3401.0 | 0.0191 |
| 06-parakeet-v3 | 3597 | 780 | 0.217 | 367 | 9.8 | 0.0339 |
| aistudio | 2905 | 692 | 0.238 | 343 | 8.5 | 0.0303 |

> **TTR** (Type-Token Ratio): higher = more vocabulary diversity.
> **Repeated 3-gram rate**: fraction of trigrams that appear more than once — higher values may indicate hallucination/looping.

---

## Top 20 Words per Tool

- **01-faster-whisper/medium**: the(142), it(98), a(91), to(88), that(87), and(80), i(73), is(65), you(62), on(50)
- **01-faster-whisper/small**: the(134), to(95), a(87), it(84), that(83), i(78), and(76), is(66), you(62), on(48)
- **02-vosk/vosk-model-en-us-0.22**: the(189), and(100), to(98), that(90), a(86), it(69), i(67), of(66), you(62), is(57)
- **02-vosk/vosk-model-small-en-us-0.15**: the(173), a(117), to(98), and(95), that(90), it(72), you(69), on(68), is(56), i(52)
- **03-whisper-writer**: the(137), a(92), to(91), that(82), it(80), and(77), i(71), is(65), you(63), on(52)
- **04-nerd-dictation**: the(189), and(100), to(98), that(90), a(86), it(69), i(67), of(66), you(62), is(57)
- **06-parakeet-v3**: the(138), uh(136), it(93), a(90), to(90), that(84), i(83), and(79), is(67), you(64)
- **aistudio**: the(114), a(76), to(74), and(74), that(71), it(64), uh(63), i(62), is(57), you(54)

---

## Pairwise Agreement Matrix

Lower values = tools agree more. `aistudio` = AI Studio transcript (one participant, not ground truth).

### Pairwise WER

| | 01-faster-whisper/medium | 01-faster-whisper/small | 02-vosk/vosk-model-en-us-0.22 | 02-vosk/vosk-model-small-en-us-0.15 | 03-whisper-writer | 04-nerd-dictation | 06-parakeet-v3 | aistudio |
|---|---|---|---|---|---|---|---|---|
| **01-faster-whisper/medium** | — | 0.134 | 0.436 | 0.509 | 0.192 | 0.436 | 0.176 | 0.368 |
| **01-faster-whisper/small** | 0.134 | — | 0.438 | 0.522 | 0.174 | 0.438 | 0.214 | 0.390 |
| **02-vosk/vosk-model-en-us-0.22** | 0.436 | 0.438 | — | 0.457 | 0.409 | 0.000 | 0.455 | 0.648 |
| **02-vosk/vosk-model-small-en-us-0.15** | 0.509 | 0.522 | 0.457 | — | 0.457 | 0.431 | 0.490 | 0.715 |
| **03-whisper-writer** | 0.192 | 0.174 | 0.409 | 0.457 | — | 0.423 | 0.235 | 0.412 |
| **04-nerd-dictation** | 0.436 | 0.438 | 0.000 | 0.431 | 0.423 | — | 0.455 | 0.648 |
| **06-parakeet-v3** | 0.176 | 0.214 | 0.455 | 0.490 | 0.235 | 0.455 | — | 0.365 |
| **aistudio** | 0.368 | 0.390 | 0.648 | 0.715 | 0.412 | 0.648 | 0.365 | — |

### Pairwise CER

| | 01-faster-whisper/medium | 01-faster-whisper/small | 02-vosk/vosk-model-en-us-0.22 | 02-vosk/vosk-model-small-en-us-0.15 | 03-whisper-writer | 04-nerd-dictation | 06-parakeet-v3 | aistudio |
|---|---|---|---|---|---|---|---|---|
| **01-faster-whisper/medium** | — | 0.094 | 0.286 | 0.320 | 0.130 | 0.286 | 0.111 | 0.302 |
| **01-faster-whisper/small** | 0.094 | — | 0.295 | 0.339 | 0.116 | 0.295 | 0.145 | 0.326 |
| **02-vosk/vosk-model-en-us-0.22** | 0.286 | 0.295 | — | 0.284 | 0.272 | 0.000 | 0.287 | 0.489 |
| **02-vosk/vosk-model-small-en-us-0.15** | 0.320 | 0.339 | 0.284 | — | 0.300 | 0.276 | 0.305 | 0.515 |
| **03-whisper-writer** | 0.130 | 0.116 | 0.272 | 0.300 | — | 0.286 | 0.162 | 0.336 |
| **04-nerd-dictation** | 0.286 | 0.295 | 0.000 | 0.276 | 0.286 | — | 0.287 | 0.489 |
| **06-parakeet-v3** | 0.111 | 0.145 | 0.287 | 0.305 | 0.162 | 0.287 | — | 0.301 |
| **aistudio** | 0.302 | 0.326 | 0.489 | 0.515 | 0.336 | 0.489 | 0.301 | — |

---

## GUI-Only Tools

These require a graphical session and mic input. Objective metrics not collected.
To test with a file, route audio through a virtual PipeWire/PulseAudio sink:

```bash
# Create virtual mic
pactl load-module module-null-sink sink_name=virt_mic sink_properties=device.description=VirtualMic
pactl load-module module-loopback source=virt_mic.monitor
# Play file into it
ffplay -nodisp -autoexit output.wav -ao pulse -audio-device virt_mic
# In the GUI tool: select 'VirtualMic' as input
```

| Tool | Setup ease | Est. setup time | Notes |
|------|------------|-----------------|-------|
| 07-openwhispr | 2/5 | 3 min | `sudo dpkg -i OpenWhispr-1.6.10-linux-amd64.deb`. Electron GUI app. No CLI file mode. |
| 08-voxtype | 3/5 | 5 min | Flatpak or AppImage install. System-tray dictation GUI. |
| 09-vocalinux | 3/5 | 5 min | `pip install vocalinux` or .deb. System-tray GUI. Wraps Whisper/Vosk. |

---

*Generated by `scripts/generate_report.py`*