"""Speaker-verification gate for the Live Voice pipeline (barge-in / echo protection).

The ZONOS3 TTS comes back through the laptop speakers and is picked up by the
microphone. Echo cancellation helps but doesn't fully stop the VAD from hearing
the model's own voice and cancelling its own reply. This gate compares each
candidate speech segment against an enrolled voiceprint (ECAPA-TDNN cosine) and
only lets the user's own voice interrupt / start a turn.

Enroll once with ``enroll_voiceprint.py`` (saved to
``bridge/voiceprint/voiceprint.json``). When no voiceprint exists, the gate is
inactive and the pipeline behaves exactly as before.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path

log = logging.getLogger("voiceprint_gate")

BRIDGE = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_PATH = BRIDGE / "voiceprint" / "voiceprint.json"
DEFAULT_MODEL_DIR = BRIDGE / "models" / "voiceprint" / "ecapa-voxceleb"
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_THRESHOLD = 0.45
MIN_AUDIO_SECONDS = 0.30
_GATE: "SpeakerGate | None" = None
_GATE_LOCK = threading.Lock()


def embed_audio(audio, sample_rate: int = 16000, model_dir: str | None = None):
    """Return an L2-normalised ECAPA-TDNN embedding for mono float32 audio."""
    import numpy as np

    model = _load_model(model_dir)
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sample_rate != 16000:
        try:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000).astype("float32")
        except Exception:
            import torchaudio

            audio = torchaudio.functional.resample(
                __import__("torch").from_numpy(audio), orig_freq=sample_rate, new_freq=16000
            ).numpy()
    import torch

    with torch.no_grad():
        emb = model.encode_batch(torch.from_numpy(audio).unsqueeze(0)).squeeze().cpu().numpy()
    norm = float(np.linalg.norm(emb))
    return (emb / norm) if norm > 0 else emb


_MODEL_CACHE: dict = {}
_MODEL_LOCK = threading.Lock()


def _load_model(model_dir: str | None = None):
    path = str(model_dir or DEFAULT_MODEL_DIR)
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(path)
        if model is None:
            from speechbrain.inference.speaker import EncoderClassifier

            log.info("loading speaker model %s from %s", MODEL_SOURCE, path)
            model = EncoderClassifier.from_hparams(
                source=MODEL_SOURCE, savedir=path, run_opts={"device": "cpu"}
            )
            _MODEL_CACHE[path] = model
        return model


class SpeakerGate:
    """Compare a candidate speech segment with the enrolled voiceprint."""

    def __init__(self, embedding_path: str | os.PathLike | None = None, threshold: float | None = None):
        self.path = Path(embedding_path or os.environ.get("HERMES_VOICEPRINT_PATH") or DEFAULT_EMBEDDING_PATH)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.embedding = data["embedding"]
        self.threshold = float(
            threshold if threshold is not None else os.environ.get("HERMES_SPEAKER_THRESHOLD") or data.get("threshold") or DEFAULT_THRESHOLD
        )
        self.model_dir = data.get("model_dir") or str(DEFAULT_MODEL_DIR)
        self.model_source = data.get("model") or MODEL_SOURCE

    def score(self, audio, sample_rate: int = 16000) -> float:
        import numpy as np

        emb = embed_audio(audio, sample_rate=sample_rate, model_dir=self.model_dir)
        enrolled = np.asarray(self.embedding, dtype="float32")
        denom = float(np.linalg.norm(emb) * np.linalg.norm(enrolled))
        return float(emb @ enrolled / denom) if denom > 0 else -1.0

    def verify(
        self,
        audio,
        sample_rate: int = 16000,
        threshold: float | None = None,
    ) -> tuple[bool, float]:
        audio_len = len(audio)
        if audio_len < int(MIN_AUDIO_SECONDS * sample_rate):
            return False, -1.0
        limit = self.threshold if threshold is None else float(threshold)
        try:
            score = self.score(audio, sample_rate=sample_rate)
        except Exception as exc:  # noqa: BLE001 - never break the voice pipeline
            log.warning("speaker gate scoring failed: %s", exc)
            return True, 1.0  # fail open when the model hiccups
        return bool(score >= limit), score


def is_enrolled() -> bool:
    """True when the speaker gate is enabled and an enrollment file exists."""
    flag = (os.environ.get("HERMES_SPEAKER_GATE") or "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    return Path(os.environ.get("HERMES_VOICEPRINT_PATH") or DEFAULT_EMBEDDING_PATH).is_file()


def get_gate() -> SpeakerGate | None:
    """Return the active gate when enabled + enrolled, else None (disabled)."""
    global _GATE
    flag = (os.environ.get("HERMES_SPEAKER_GATE") or "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return None
    path = Path(os.environ.get("HERMES_VOICEPRINT_PATH") or DEFAULT_EMBEDDING_PATH)
    if not path.is_file():
        return None
    with _GATE_LOCK:
        if _GATE is None:
            try:
                _GATE = SpeakerGate(path)
                log.info("speaker gate enabled (threshold=%.2f, print=%s)", _GATE.threshold, path)
            except Exception as exc:  # noqa: BLE001
                log.warning("speaker gate unavailable: %s", exc)
                return None
        return _GATE


if __name__ == "__main__":
    gate = get_gate()
    print("speaker gate:", "active threshold=%.2f" % gate.threshold if gate else "inactive (no voiceprint)")
