"""SAVA (Inworld) end-of-turn analyzer.

SAVA v1.0.0 is a semantic-acoustic combined VAD + turn-detection model
(25.5M params, 51 MB bf16 weights, streamed 40 ms frames).  It exposes
``speech`` and ``turn`` probability curves at a per-frame rate, and
Inworld's public eot-bench evaluation shows it beats Smart Turn v3.2 by
a wide margin on turn-end latency (71 ms median vs 210 ms) and false
mid-utterance cut-off rate (11.5% vs 39.7%).

We use SAVA as a *drop-in replacement for the end-of-turn classifier*
only: the Silero VAD iterator still does the streaming speech segmentation
(the barge-in / speculative-turn machinery is built on top of it), and
SAVA's turn head is consulted once a Realtime turn has been finalized to
decide how long the speculative window stays open.  This is the same
call site ``VADHandler._smart_turn_timing_ms`` already uses, so the
adapter below mirrors ``SmartTurnAnalyzer.predict``.

Why keep Silero for segmentation
--------------------------------
SAVA's speech curve has a 120 ms emission delay (lookahead=3 frames).
Silero emits in real time.  For a voice-to-voice pipeline with barge-in,
Silero's real-time "speech start" is the right trigger for the streaming
STT/LLM path.  SAVA's turn curve is the right trigger for "the user is
done", so we keep the two separated.

Model source
------------
Weights are fetched once from the HuggingFace Hub (``inworld/sava``) and
cached under ``~/.cache/huggingface/hub``.  The 51 MB bf16 variant is the
default; a 32 MB int8 streaming export is available as
``inworld/sava-onnx`` for tighter CPU budgets (needs onnxruntime, which
is already installed for Smart Turn).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

MODEL_REPO_ID = "inworld/sava"
MODEL_SAMPLE_RATE = 16_000
# SAVA streams in 40 ms frames.  We feed it the most recent 8 s of audio
# (matching Smart Turn's MAX_AUDIO_SECONDS) on each predict() call, then
# take the *latest* turn probability as the answer.
MAX_AUDIO_SECONDS = 8


@dataclass(frozen=True)
class SavaTurnResult:
    """Result of one SAVA end-of-turn prediction."""

    complete: bool
    probability: float
    inference_ms: float
    latency_ms: Optional[float] = None  # SAVA-reported turn-end latency
    speech_probability: Optional[float] = None


class SavaTurnAnalyzer:
    """Run the SAVA turn head on up to eight seconds of recent audio.

    Mirrors the :class:`SmartTurnAnalyzer` interface consumed by
    ``VADHandler._smart_turn_timing_ms``:

    - ``predict(audio, sample_rate=...)`` returns :class:`SavaTurnResult`.
    - ``complete`` is True when SAVA's turn head reports end-of-turn.
    - ``probability`` is the raw turn probability (0-1).
    """

    def __init__(
        self,
        *,
        model_path: Optional[str] = None,  # accepted for symmetry; SAVA uses the HF repo
        threshold: float = 0.5,
        cpu_count: int = 1,
        warmup: bool = True,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"SAVA threshold must be between 0 and 1, got {threshold}")
        if cpu_count < 1:
            raise ValueError(f"SAVA cpu_count must be at least 1, got {cpu_count}")

        try:
            import inworld.sava as sava  # noqa: F401  (package is installed, weights fetched on demand)
        except ImportError as exc:
            raise ImportError(
                "SAVA end-of-turn requires the `inworld-sava` package. "
                "Install it into the bridge venv with `uv pip install inworld-sava`."
            ) from exc

        self.threshold = threshold
        self._sava = sava

        started = time.perf_counter()
        # Run on the GPU when torch exposes one: the 25.5M-param model re-runs
        # the whole 8 s window per predict, 0.4-0.8 s on CPU float32 but ~40 ms
        # on CUDA with the same fp32 numerics.  HERMES_SAVA_DEVICE ("cuda:0",
        # "cpu") pins it; CPU remains the fallback if CUDA fails.
        device = os.environ.get("HERMES_SAVA_DEVICE", "").strip().lower()
        if not device:
            try:
                import torch

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:  # no torch, stay on CPU
                device = "cpu"
        source = model_path or MODEL_REPO_ID
        try:
            # inworld.sava.load fetches the 51 MB bf16 weights from HF hub on
            # first use; subsequent loads hit the HF cache (~300 ms).
            self.model = sava.load(source, device=device)
        except Exception as exc:  # GPU OOM / driver problem: CPU works
            if device == "cpu":
                raise
            logger.warning("SAVA on %s failed (%s); falling back to CPU", device, exc)
            source = model_path or MODEL_REPO_ID
            self.model = sava.load(source, device="cpu")
            device = "cpu"
        load_s = time.perf_counter() - started
        self._lookahead = int(getattr(self.model, "lookahead_frames", 3))
        logger.info(
            "Loaded SAVA turn model from %s on %s (lookahead=%d frames, load=%.1fs, threshold=%.2f)",
            source,
            device,
            self._lookahead,
            load_s,
            threshold,
        )

        # Warm the ONNX/streaming path once so the first live predict is fast.
        if warmup:
            zeros = np.zeros(40 * 100, dtype=np.float32)  # 40 ms at 16 kHz
            self.predict(zeros)

    @staticmethod
    def _resample(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Resample to 16 kHz and trim/pad to MAX_AUDIO_SECONDS.

        SAVA expects a 1-D float32 mono signal at 16 kHz.  The Realtime
        pipeline already delivers 16 kHz audio, so the resample path is
        usually a no-op.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(f"SAVA expects mono 1-D audio, got shape {audio.shape}")
        if sample_rate <= 0:
            raise ValueError(f"SAVA sample rate must be positive, got {sample_rate}")
        if sample_rate != MODEL_SAMPLE_RATE:
            from math import gcd
            from scipy.signal import resample_poly

            divisor = gcd(sample_rate, MODEL_SAMPLE_RATE)
            audio = resample_poly(
                audio,
                MODEL_SAMPLE_RATE // divisor,
                sample_rate // divisor,
            ).astype(np.float32, copy=False)

        max_samples = MAX_AUDIO_SECONDS * MODEL_SAMPLE_RATE
        if audio.size > max_samples:
            audio = audio[-max_samples:]
        elif audio.size < max_samples:
            audio = np.pad(audio, (max_samples - audio.size, 0), mode="constant")
        return audio

    def predict(self, audio_array: np.ndarray, *, sample_rate: int = MODEL_SAMPLE_RATE) -> SavaTurnResult:
        """Return whether the recent audio sounds like a completed user turn."""
        started_at = time.perf_counter()
        audio = self._resample(audio_array, sample_rate)

        curves = self._sava.run(self.model, audio)
        turn_curve = np.asarray(curves.turn)
        speech_curve = np.asarray(curves.speech)
        if turn_curve.size == 0:
            raise RuntimeError(f"SAVA returned an empty turn curve (audio={audio.size} samples)")

        # SAVA's per-frame turn probability is a "end-of-turn happening now"
        # score.  We take the *max* over the final 200 ms window (last 5
        # frames) rather than the very last frame, to smooth out single-frame
        # jitter at the trailing edge of the audio.
        tail = turn_curve[-5:]
        probability = float(tail.max()) if tail.size else 0.0
        if not np.isfinite(probability):
            raise RuntimeError(f"SAVA returned a non-finite turn probability: {probability}")

        speech_probability = float(speech_curve[-5:].max()) if speech_curve.size else None

        inference_ms = (time.perf_counter() - started_at) * 1000.0
        return SavaTurnResult(
            complete=probability >= self.threshold,
            probability=probability,
            inference_ms=inference_ms,
            speech_probability=speech_probability,
            latency_ms=None,  # SAVA reports turn-end latency in segments, not predict()
        )

    def segment_turns(
        self,
        audio_array: np.ndarray,
        *,
        sample_rate: int = MODEL_SAMPLE_RATE,
    ) -> list[dict]:
        """Optional offline helper: return kept speech segments with turn-end info.

        Not used by the live pipeline (the VAD iterator does that), but
        handy for benchmarking SAVA against Smart Turn on a recording.
        """
        audio = self._resample(audio_array, sample_rate)
        curves = self._sava.run(self.model, audio)
        turns = self._sava.segment(curves, self._sava.Policy(), self._lookahead)
        kept = [
            {
                "start_s": t.start_seconds,
                "end_s": t.end_seconds,
                "kept": t.kept,
                "reason": getattr(t, "reason", "?"),
            }
            for t in turns
        ]
        return kept
