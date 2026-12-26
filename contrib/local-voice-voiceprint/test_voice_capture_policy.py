"""Tests for the voice capture policy (VAD timing + speaker-gate barge-in).

Run with the local voice venv:
  python -m unittest discover -s contrib/local-voice-voiceprint -p "test_*.py" -v
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from voice_capture_policy import (  # noqa: E402
    barge_in_interrupts,
    install_voice_capture_policy,
    speaker_gate_policy,
    voice_vad_settings,
)


class VadCliSettings(unittest.TestCase):
    def test_supported_low_latency_settings(self):
        self.assertEqual(
            voice_vad_settings(),
            {"min_speech_ms": 256, "short_segment_merge_ms": 300},
        )


class SpeakerGatePolicy(unittest.TestCase):
    def test_subthreshold_onset_requires_stronger_final_score(self):
        self.assertEqual(speaker_gate_policy(0.15, 0.40), "provisional")
        self.assertEqual(speaker_gate_policy(0.15, 0.40, 0.31), "reject")
        self.assertEqual(speaker_gate_policy(0.15, 0.40, 0.33), "accept")

    def test_strong_live_match_accepts_and_echo_floor_rejects(self):
        self.assertEqual(speaker_gate_policy(0.44, 0.40), "accept")
        self.assertEqual(speaker_gate_policy(0.005, 0.40), "reject")

    def test_final_commit_threshold_defaults_to_032(self):
        # echo-like scores from live logs (0.03..0.11) must fail the final check
        self.assertEqual(speaker_gate_policy(0.05, 0.40, 0.11), "reject")
        # observed user live scores 0.43..0.55 stay accepted without re-check
        self.assertEqual(speaker_gate_policy(0.43, 0.40), "accept")


class BargeInInterrupts(unittest.TestCase):
    def test_provisional_score_never_interrupts_assistant_response(self):
        # TTS echo lands in the provisional band (0.02..threshold). The
        # barge-in decision must stay with the final full-utterance check: a
        # provisional SpeechStartedEvent must carry interrupt_response=False
        # so the active response is NOT cancelled before verification.
        self.assertIs(barge_in_interrupts("reject"), False)
        self.assertIs(barge_in_interrupts("provisional"), False)
        self.assertIs(barge_in_interrupts("accept"), True)


class CapturePolicyInstall(unittest.TestCase):
    def test_setup_extends_prefix_padding_without_changing_other_defaults(self):
        class FakeVADHandler:
            def setup(self, *, should_listen, speculative_turns, speech_pad_ms=30,
                      min_speech_ms=384):
                self.speech_pad_ms = speech_pad_ms
                self.min_speech_ms = min_speech_ms
                return "setup-ok"

        class FakeModule:
            VADHandler = FakeVADHandler

        old = os.environ.get("VOICE_SPEECH_PAD_MS")
        os.environ["VOICE_SPEECH_PAD_MS"] = "700"
        try:
            install_voice_capture_policy(FakeModule)
            h = FakeVADHandler()
            self.assertEqual(h.setup(should_listen=True, speculative_turns=object()), "setup-ok")
            self.assertEqual(h.speech_pad_ms, 700)
            self.assertEqual(h.min_speech_ms, 384)
        finally:
            if old is None:
                os.environ.pop("VOICE_SPEECH_PAD_MS", None)
            else:
                os.environ["VOICE_SPEECH_PAD_MS"] = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
