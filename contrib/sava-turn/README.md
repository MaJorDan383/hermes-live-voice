# SAVA end-of-turn detection (MaJorDan383 fork addition)

Replaces pipecat **Smart Turn v3.2** as the realtime pipeline's end-of-turn classifier with
**Inworld SAVA v1.0.0** (`inworld-sava`, 25.5M params, 51 MB bf16 weights, CPU-friendly).

## What changes

- **Turn-end detection**: Inworld's public eot-bench numbers vs Smart Turn v3.2 —
  - median end-of-turn latency on AMI: **71 ms vs 210 ms**
  - P90: **192 ms vs 930 ms**
  - false mid-utterance cut-off rate: **11.5% vs 39.7%**
  - speech-detection AUC on TEN-VAD: **0.9769 vs 0.9541**; noise false triggers on ESC-50: **3.2% vs 13%**
- **Streaming segmentation is unchanged**: Silero VAD still does the per-frame speech/silence
  detection that the barge-in and speculative-turn machinery is built on. SAVA is only consulted
  once a Realtime turn has been finalized (the exact call site
  `VADHandler._smart_turn_timing_ms` already uses for Smart Turn). This keeps Silero's real-time
  speech-start trigger intact while replacing the slower/less-accurate completion classifier.

## Files

- `sava_turn.py` — `SavaTurnAnalyzer`, a drop-in for `speech_to_speech.VAD.smart_turn.SmartTurnAnalyzer`
  (same `predict(audio, sample_rate=...)` → `.complete/.probability/.inference_ms` interface).
- `run_serve.py` — adds `install_sava_turn_hook()`, which monkey-patches
  `speech_to_speech.VAD.smart_turn.SmartTurnAnalyzer = SavaTurnAnalyzer` before `cli.main()` so
  `VADHandler.setup()` constructs the SAVA analyzer.

## Enable / disable

Default is **on** (SAVA). Set `VOICE_TURN_DETECTION=smart-turn` to keep the previous Smart Turn v3.2
behaviour (no code change; the hook checks the env var at startup).

## Install

```bash
uv pip install --python <local-voice-venv>/Scripts/python.exe inworld-sava
```

Weights (51 MB bf16) are fetched once from HuggingFace Hub (`inworld/sava`) and cached under
`~/.cache/huggingface/hub`; subsequent loads hit the cache.

## Device

`SavaTurnAnalyzer` loads SAVA on `cuda:0` when torch exposes a GPU (it re-runs the whole 8 s
window on every predict: 0.4-0.8 s on CPU float32, ~40 ms on CUDA, same fp32 numerics). Set
`HERMES_SAVA_DEVICE=cpu` to pin CPU; if the CUDA load fails it falls back to CPU and logs a warning.

## Verification on this host (2026-12-26)

- `inworld-sava 1.0.0` installed into the bridge venv; `SavaTurnAnalyzer` loads the HF weights and
  predicts on 8 s windows.
- CPU per-predict latency: ~230 ms (median, after warm-up) for an 8 s window; SAVA's own streaming
  push is ~26 ms per 40 ms frame (measured at 35 ms mean / 26 ms p50).
- Turn-curve check on the 25 s Yeti enrollment recording: 3 speech segments detected, turn-end
  probability spike reported at the first segment boundary.
- Monkey-patch verified: `speech_to_speech.VAD.smart_turn.SmartTurnAnalyzer is SavaTurnAnalyzer` after
  `install_sava_turn_hook()`.
