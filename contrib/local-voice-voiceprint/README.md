# Live Voice speaker-verification gate (MaJorDan383 fork addition)

Stops the realtime model from interrupting itself through its own speaker echo while still letting the enrolled user barge in.

- `voiceprint_gate.py` — ECAPA-TDNN (speechbrain `spkrec-ecapa-voxceleb`) cosine verification against an enrolled voiceprint; inactive when no print exists.
- `enroll_voiceprint.py` — CLI: `--record 15` (default mic, needs `sounddevice`) or WAV paths; `--status`.
  Writes `bridge/voiceprint/voiceprint.json` (threshold default 0.45).
- `vad_handler_voiceprint.patch` — patch applied to the local speech-to-speech pipeline's `VAD/vad_handler.py`:
  delays speech_started until ~700 ms of active speech, verifies the segment against the voiceprint, suppresses
  `SpeechStartedEvent`/progressive snapshots/segment audio for non-enrolled voices, discards rejected segments
  without emitting stopped/transcript, and lazily picks up an enrollment created while running.
- deps installed into the local-voice venv: `speechbrain`, `sounddevice` (model cached in `bridge/models/voiceprint/ecapa-voxceleb`).

Verified: enrolled SAPI David voice accepted (live score 0.54-0.71, end score 0.91) → normal user turn; ZONOS assistant voice rejected (scores -0.03..0.15) even while the assistant was speaking (echo_cancel=0, no transcripts/audio); same-enrolled voice in a new sentence accepted.
