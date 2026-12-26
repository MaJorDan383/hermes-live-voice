"""Run the local realtime voice pipeline on Hermes' own voice stack.

Instead of the pipeline's default models (Parakeet STT, Qwen3.5-4B,
Qwen3-TTS), this runner wires Hugging Face speech-to-speech's server to:

  STT  zonos3-tts plugin's SenseVoice int8 ONNX (transcript + emotion)
  LLM  local Unsloth Studio model (chat-completions, tool calls included):
       mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF
       (Q4_K_M; VOICE_LLM_STUDIO_MODEL overrides) loaded/unloaded on demand
       through Studio's API so the unsloth-lifecycle chip shows it;
       VOICE_LLM_BACKEND selects llama (direct llama-server) or strata instead
  TTS  ZONOS3-Mini ggml server via the emotion-aware proxy (controls from
       the plugin's reply_prosody())

Turn detection (Silero VAD + Smart Turn endpointing) and barge-in
(response cancel on user speech) stay the pipeline's own server-side ones:
they arrive over the OpenAI Realtime protocol that Hermes Live Voice speaks.

Usage:  python run_serve.py [extra speech-to-speech serve flags...]
"""

from __future__ import annotations

import os
import pathlib
import re
import sys
import tempfile

# The pipeline prints transcripts with rich; on Windows a detached process can
# get a legacy console encoding (cp1252) and then die on an em-dash. Pin UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import emotion_state  # noqa: E402
import plugin_glue  # noqa: E402
import emotion_tts_proxy  # noqa: E402
import llm_lease  # noqa: E402

HERMES_HOME = pathlib.Path(os.environ.get("HERMES_HOME") or (
    pathlib.Path.home() / "AppData" / "Local" / "hermes" if os.name == "nt"
    else pathlib.Path.home() / ".hermes"))
SCRATCH = pathlib.Path(os.environ.get(
    "HERMES_LIVE_VOICE_TMP",
    str(HERMES_HOME / "cache" / "scratch" / "voice_bridge")))
SCRATCH.mkdir(parents=True, exist_ok=True)

ZONOS_URL = os.environ.get("ZONOS_URL", "http://127.0.0.1:1919")
ZONOS_VOICE = os.environ.get("ZONOS_VOICE", "default_97420eb3a21c190d")
STRATA_URL = os.environ.get("STRATA_URL", "http://127.0.0.1:8080/v1")
STRATA_MODEL = os.environ.get("STRATA_MODEL", "qwen4-35b-a3b-compact")
QWEN_MODEL = os.environ.get("VOICE_LLM_MODEL", "Qwen/Qwen3.5-4B")
# "unsloth" = Unsloth Studio hosts the voice LLM (its /api/inference/load +
#             /v1/chat/completions): loaded on demand; Studio's own idle
#             auto-unload frees it, visible/unloadable in the unsloth-lifecycle chip (default)
# "llama" = llama.cpp llama-server (GGUF, Unsloth's build) spawned directly
# "transformers" = the pipeline's own in-process engine (slow here without the
#                  causal-conv1d / flash-linear-attention kernels)
# "strata" = the local Strata model (earlier setup)
LLM_BACKEND = os.environ.get("VOICE_LLM_BACKEND", "unsloth").strip().lower()
# The llama/unsloth backends go through the lease proxy (:18436): first request
# loads the voice model. Studio-hosted models follow Studio's own idle
# auto-unload; only the direct llama-server fallback stops after VOICE_LLM_IDLE_SECONDS.
LLM_URL = os.environ.get("VOICE_LLM_URL", "http://127.0.0.1:18436/v1")
LLM_MODEL = os.environ.get("VOICE_LLM_MODEL", "qwen3.5-4b")
# Language pin for the recogniser + the English-turn CJK-artifact filter.
STT_LANG = os.environ.get("VOICE_STT_LANG", "en")
STT_ENGLISH = STT_LANG.lower().startswith("en")
_CJK = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
PROXY_PORT = int(os.environ.get("EMOTION_PROXY_PORT", "1918"))
PORT = int(os.environ.get("S2S_PORT", "8765"))


def _strata_key() -> str:
    key = os.environ.get("STRATA_API_KEY", "").strip()
    if key:
        return key
    env = HERMES_HOME / ".env"
    if not env.is_file():
        raise SystemExit("STRATA_API_KEY not found (environment or hermes .env)")
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("STRATA_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("STRATA_API_KEY not found (environment or hermes .env)")


def install_stt_patch() -> None:
    """Make --stt sense-voice use the plugin's ONNX model and emotion head."""
    import numpy as np
    import soundfile as sf
    from speech_to_speech.STT import sense_voice_handler as svh

    def setup(self, model_name=None, device="cpu", language="auto", gen_kwargs=None):  # noqa: ARG001
        self.device = "cpu"
        self.language = language or "auto"
        self.gen_kwargs = dict(gen_kwargs or {})
        self._detector = plugin_glue.detector()
        # Pin the recogniser's language: auto-detect turned short English
        # utterances into Chinese characters and the reply followed suit.
        self._lang_id = plugin_glue.language_id(os.environ.get("VOICE_STT_LANG", "en"))

    def _generate(self, audio) -> str:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size < 1600:  # < 100 ms: nothing a recogniser can use
            return ""
        path = SCRATCH / f"sv_{os.getpid()}_{abs(hash((x.size, float(x[:8].sum())))) % 10**8}.wav"
        try:
            sf.write(str(path), x, 16000, subtype="PCM_16")
            result = self._detector.recognise(path, language=getattr(self, "_lang_id", 0))
        finally:
            try:
                path.unlink()
            except OSError:
                pass
        text = (getattr(result, "text", "") or "").strip()
        if not text:
            return ""
        # SenseVoice has no "no speech" token: a noise/silence segment that
        # slips through the VAD gates can decode as a few random CJK glyphs
        # (its documented "我."-from-a-muted-mic failure). In an English turn
        # any CJK output is that artifact — drop it instead of passing junk on.
        if STT_ENGLISH and _CJK.search(text):
            return ""
        emo = getattr(result, "emotion", "neutral") or "neutral"
        intensity = getattr(result, "intensity", None) or 0.0
        events = list(getattr(result, "events", None) or [])
        emotion_state.set_user_emotion(emo, intensity, events, text)
        return plugin_glue.annotate(text, emo, intensity, events)

    svh.SenseVoiceSTTHandler.setup = setup
    svh.SenseVoiceSTTHandler._generate = _generate


def install_sava_turn_hook() -> None:
    """Swap Inworld SAVA for Smart Turn v3.2 as the end-of-turn classifier.

    When VOICE_TURN_DETECTION=sava (default), patch speech_to_speech's
    SmartTurnAnalyzer so VADHandler.setup() constructs SavaTurnAnalyzer
    instead. Silero still does the streaming segmentation; SAVA's turn head
    answers "is this turn complete?" — lower latency (71 ms median vs 210 ms
    on AMI) and fewer false mid-utterance cut-offs (11.5% vs 39.7%).

    Set VOICE_TURN_DETECTION=smart-turn to keep the previous behavior.
    """
    if os.environ.get("VOICE_TURN_DETECTION", "sava") != "sava":
        print("turn detection: keeping Smart Turn v3.2 (VOICE_TURN_DETECTION != sava)", flush=True)
        return
    try:
        import numpy as np
        import speech_to_speech.VAD.smart_turn as _st
        from sava_turn import SavaTurnAnalyzer
        # Probe one prediction to surface a broken SAVA load before we patch
        # anything. A missing inworld-sava or an unreachable checkpoint must
        # leave Smart Turn in place, not a half-swapped probe.
        probe = SavaTurnAnalyzer(warmup=True)
        probe_result = probe.predict(np.zeros(16000, dtype=np.float32))
        _st.SmartTurnAnalyzer = SavaTurnAnalyzer
        print(
            f"turn detection: Inworld SAVA replaces Smart Turn v3.2 "
            f"(probe complete={probe_result.complete} p={probe_result.probability:.3f} "
            f"{probe_result.inference_ms:.0f}ms)",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"turn detection: SAVA unavailable ({exc}); keeping Smart Turn", flush=True)


def install_preload_hook() -> None:
    """Warm the voice LLM as soon as a realtime session configures itself.

    The Live Voice gateway dials 8765 and sends ``session.update`` the moment a
    call opens; the pipeline's ``RealtimeService.handle_session_update`` is that
    touch point, so kick the lease there instead of waiting for the first
    utterance — the ~10 s Studio load then overlaps the caller's speech.
    """
    try:
        import threading

        from speech_to_speech.api.openai_realtime.service import RealtimeService
        orig = RealtimeService.handle_session_update

        def handle_session_update(self, conn_id, event):
            # A live session is a ZONOS use: make sure TTS (and the web-tools
            # helper) are up before the user speaks, and start the idle clock.
            # ZONOS warms in the background — a cold start after an idle unload
            # takes ~10 s and must not block this session's audio path; the TTS
            # proxy revives on demand too if the first reply arrives sooner.
            try:
                import spawn_voice_stack as _stack
                threading.Thread(target=_stack.ensure_zonos, name="zonos-warm",
                                 daemon=True).start()
                _stack.ensure_web_tools()
            except Exception as exc:  # noqa: BLE001 - ensure is best effort
                print(f"voice stack ensure failed: {exc}", flush=True)
            try:
                import voiceprint_gate as _vpgate
                if _vpgate._GATE is None and _vpgate.is_enrolled():
                    # load the ECAPA speaker model in the background now so the
                    # first utterance does not block VAD while the CPU warms.
                    import threading as _threading
                    _threading.Thread(target=_vpgate.get_gate, daemon=True,
                                      name="voiceprint-preload").start()
            except Exception:
                pass
            try:
                import main_slot as _main_slot
                _slot = _main_slot.resolve_target()
            except Exception:
                _slot = None
            if _slot:
                # A local main engine already supplies the voice LLM through its
                # parallel slot. Never preload or load the separately selected
                # Unsloth voice model in this case.
                print(f"voice LLM: routing to {_slot['kind']} parallel slot of {_slot['model']} at {_slot['origin']}", flush=True)
            else:
                llm_lease.preload()
            return orig(self, conn_id, event)

        RealtimeService.handle_session_update = handle_session_update
    except Exception as exc:  # noqa: BLE001 - preload is only an optimisation
        print(f"preload hook unavailable: {exc}", flush=True)


def _llm_argv() -> list[str]:
    if LLM_BACKEND == "transformers":
        # The pipeline's built-in engine: Qwen3.5-4B runs in this process.
        return ["--llm_backend", "transformers",
                "--model_name", QWEN_MODEL,
                "--llm_device", "cuda", "--llm_torch_dtype", "bfloat16"]
    if LLM_BACKEND == "strata":
        return ["--llm_backend", "chat-completions",
                "--responses_api_base_url", STRATA_URL,
                "--responses_api_api_key", _strata_key(),
                "--model_name", STRATA_MODEL]
    if LLM_BACKEND in ("unsloth", "studio"):
        # Unsloth Studio-hosted Qwen3.5-4B behind the lease proxy; the pipeline
        # sends Studio's catalog id as the model name.
        return ["--llm_backend", "chat-completions",
                "--responses_api_base_url", LLM_URL,
                "--responses_api_api_key", "local",
                "--model_name", llm_lease.STUDIO_MODEL]
    # llama.cpp llama-server (Qwen3.5-4B GGUF): any bearer value is accepted.
    return ["--llm_backend", "chat-completions",
            "--responses_api_base_url", LLM_URL,
            "--responses_api_api_key", "local",
            "--model_name", LLM_MODEL]


def voice_vad_settings() -> dict[str, int]:
    """Reduce short-onset loss while retaining a short-fragment noise floor."""
    return {
        "min_speech_ms": int(os.environ.get("VOICE_MIN_SPEECH_MS", "256")),
        "short_segment_merge_ms": int(os.environ.get("VOICE_SHORT_SEGMENT_MERGE_MS", "300")),
    }


def install_voice_capture_policy() -> None:
    """Keep more pre-onset mic audio and require stronger barge-in verification."""
    from speech_to_speech.VAD import vad_handler
    from voice_capture_policy import install_voice_capture_policy
    install_voice_capture_policy(vad_handler)
    print("voice capture policy: prefix=700ms min_speech=256ms merge=300ms; final gate=0.32", flush=True)


def speaker_gate_policy(live_score: float, threshold: float, final_score: float | None = None) -> str:
    """Pure policy helper for testing provisional and final barge-in decisions."""
    from voice_capture_policy import speaker_gate_policy as decide
    return decide(live_score, threshold, final_score)



def build_argv(extra: list[str]) -> list[str]:
    argv = [
        "speech-to-speech", "serve",
        "--stt", "sense-voice",
        "--tts", "openai",
        "--openai_tts_base_url", f"http://127.0.0.1:{PROXY_PORT}/v1",
        "--openai_tts_model", "zonos3",
        "--openai_tts_voice", ZONOS_VOICE,
        "--openai_tts_response_format", "wav",
        "--openai_tts_sample_rate", "44100",
        *_llm_argv(),
        "--host", "127.0.0.1", "--port", str(PORT),
        "--enable_live_transcription",
    ]
    for key, value in voice_vad_settings().items():
        argv.extend((f"--{key}", str(value)))

    return argv + list(extra)


def start_stack_watchdog() -> None:
    """Keep the web-tools helper (1917) alive and idle-unload ZONOS per policy.

    ZONOS is not kept hot any more: the engine warms on real use (a realtime
    session's session.update, or a TTS request's ConnectError self-heal) and is
    stopped once it has gone unused for the zonos3-tts plugin's
    ``unload_after_seconds`` — read live from Hermes config (default 300 s).
    """
    import threading
    import time

    def loop() -> None:
        while True:
            try:
                import spawn_voice_stack as stack
                if not stack._port_open(1917):
                    stack.ensure_web_tools()
                stack.zonos_idle_tick()
            except Exception as exc:  # noqa: BLE001 - watchdog never dies
                print(f"voice stack watchdog error: {exc}", flush=True)
            time.sleep(5)

    threading.Thread(target=loop, name="voice-stack-watchdog", daemon=True).start()


def main() -> None:
    install_stt_patch()
    install_sava_turn_hook()
    install_voice_capture_policy()
    install_preload_hook()
    start_stack_watchdog()
    emotion_tts_proxy.start_proxy(port=PROXY_PORT, zonos_url=ZONOS_URL,
                                  zonos_voice=ZONOS_VOICE)
    if LLM_BACKEND in ("llama", "unsloth", "studio"):
        llm_lease.start_lease_proxy(port=int(os.environ.get("VOICE_LLM_PROXY_PORT", "18436")))
    argv = build_argv(sys.argv[1:])
    sys.argv = argv
    from speech_to_speech import cli
    cli.main()


if __name__ == "__main__":
    main()
