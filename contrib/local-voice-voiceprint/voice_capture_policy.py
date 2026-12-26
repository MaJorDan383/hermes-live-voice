"""Shared voice-capture policy for the local voice stack.

Two goals, one module:

1. Capture the beginning of user turns: extend the VAD's pre-onset prefix
   buffer, lower the minimum speech length, and stitch short fragments so the
   first syllable survives segmentation.
2. Stop the assistant from interrupting itself: scores in the provisional
   band (below the enrollment threshold, above the hard echo floor) must NOT
   cancel the active response. Only a verified user (live score >= threshold,
   or full-utterance score >= HERMES_SPEAKER_GATE_FINAL_THRESHOLD) may barge in.
"""
from __future__ import annotations

import inspect
import os


def voice_vad_settings() -> dict[str, int]:
    """Reduce short-onset loss while keeping noise fragments below threshold."""
    return {
        "min_speech_ms": int(os.environ.get("VOICE_MIN_SPEECH_MS", "256")),
        "short_segment_merge_ms": int(os.environ.get("VOICE_SHORT_SEGMENT_MERGE_MS", "300")),
    }


def speaker_gate_policy(live_score: float, threshold: float, final_score: float | None = None) -> str:
    """Use a strict echo floor and require a stronger full-utterance match."""
    hard_floor = float(os.environ.get("HERMES_SPEAKER_GATE_REJECT_BELOW", "0.02"))
    final_floor = float(os.environ.get("HERMES_SPEAKER_GATE_FINAL_THRESHOLD", "0.32"))
    if live_score < hard_floor:
        return "reject"
    if final_score is not None:
        return "accept" if final_score >= final_floor else "reject"
    if live_score < threshold:
        return "provisional"
    return "accept"


def barge_in_interrupts(verdict: str) -> bool:
    """May this speaker-gate verdict cancel the assistant's active response?

    Only a verified user may interrupt. Provisional and rejected candidates
    must never cancel playback: provisional segments are still being verified
    and the live log shows TTS echo scoring in that band.
    """
    return verdict == "accept"


def install_voice_capture_policy(vad_handler) -> None:
    """Wire the policy into the installed speech_to_speech VAD handler.

    Extends pre-onset prefix padding (first-syllable capture) and raises the
    full-utterance commit threshold; the provisional-no-interrupt behaviour is
    enforced by vad_handler reading barge_in_interrupts() at speech start.
    """
    from voice_capture_policy import barge_in_interrupts as _bii  # same module

    original_setup = vad_handler.VADHandler.setup

    def setup(self, *args, **kwargs):
        bound = inspect.signature(original_setup).bind_partial(self, *args, **kwargs)
        bound.arguments["speech_pad_ms"] = int(os.environ.get("VOICE_SPEECH_PAD_MS", "700"))
        result = original_setup(*bound.args, **bound.kwargs)
        self._speaker_final_threshold = float(os.environ.get("HERMES_SPEAKER_GATE_FINAL_THRESHOLD", "0.32"))
        self._barge_in_interrupts = _bii
        return result

    vad_handler.VADHandler.setup = setup
