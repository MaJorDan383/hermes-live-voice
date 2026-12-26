# This repo variant delegates endpoint policy to voice_capture_policy.
import voice_capture_policy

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
LLM_BACKEND = os.environ.get("VOICE_LLM_BACKEND", "unsloth").strip().lower()
LLM_URL = os.environ.get("VOICE_LLM_URL", "http://127.0.0.1:18436/v1")
LLM_MODEL = os.environ.get("VOICE_LLM_MODEL", "qwen3.5-4b")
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
    from speech_to_speech.STT import sense_voice_handler as svh

    def setup(self, model_name=None, device="cpu", language="auto", gen_kwargs=None):  # noqa: ARG001
        self.device = "cpu"
        self.language = language or "auto"
        self.gen_kwargs = dict(gen_kwargs or {})
        self._detector = plugin_glue.detector()
        self._lang_id = plugin_glue.language_id(os.environ.get("VOICE_STT_LANG", "en"))

    def _generate(self, audio) -> str:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size < 1600:
            return ""
        result = self._detector.detect(x, sample_rate=16000, language=self._lang_id)
        text = (getattr(result, "text", "") or "").strip()
        emo = getattr(result, "emotion", "neutral") or "neutral"
        intensity = getattr(result, "intensity", None) or 0.0
        events = list(getattr(result, "events", None) or [])
        emotion_state.set_user_emotion(emo, intensity, events, text)
        return plugin_glue.annotate(text, emo, intensity, events)

    svh.SenseVoiceSTTHandler.setup = setup
    svh.SenseVoiceSTTHandler._generate = _generate


def install_sava_turn_hook() -> None:
    """Use SAVA for endpointing while preserving Silero segmentation."""
    if os.environ.get("VOICE_TURN_DETECTION", "sava") != "sava":
        print("turn detection: keeping Smart Turn v3.2 (VOICE_TURN_DETECTION != sava)", flush=True)
        return
    try:
        import numpy as np
        import speech_to_speech.VAD.smart_turn as _st
        from sava_turn import SavaTurnAnalyzer
        probe = SavaTurnAnalyzer(warmup=True)
        probe_result = probe.predict(np.zeros(16000, dtype=np.float32))
        _st.SmartTurnAnalyzer = SavaTurnAnalyzer
        print(f"turn detection: Inworld SAVA replaces Smart Turn v3.2 (probe complete={probe_result.complete} p={probe_result.probability:.3f} {probe_result.inference_ms:.0f}ms)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"turn detection: SAVA unavailable ({exc}); keeping Smart Turn", flush=True)


def voice_vad_settings() -> dict[str, int]:
    """Return VAD parameters accepted by the installed pipeline version."""
    return {
        "min_speech_ms": int(os.environ.get("VOICE_MIN_SPEECH_MS", "256")),
        "short_segment_merge_ms": int(os.environ.get("VOICE_SHORT_SEGMENT_MERGE_MS", "300")),
    }


def speaker_gate_policy(live_score: float, threshold: float, final_score: float | None = None) -> str:
    """Use shared policy logic for the provisional and full utterance checks."""
    return voice_capture_policy.speaker_gate_policy(live_score, threshold, final_score)


def install_voice_capture_policy() -> None:
    """Install the shared VAD padding and final speaker-gate policy."""
    from speech_to_speech.VAD import vad_handler
    voice_capture_policy.install_voice_capture_policy(vad_handler)
    print("voice capture policy: prefix=700ms; final speaker threshold=0.32", flush=True)


def install_preload_hook() -> None:
    """Warm voice LLM, ZONOS, web tools, and speaker model on session setup."""
    try:
        import threading
        from speech_to_speech.api.openai_realtime.service import RealtimeService
        orig = RealtimeService.handle_session_update
        def handle_session_update(self, conn_id, event):
            try:
                import spawn_voice_stack as _stack
                threading.Thread(target=_stack.ensure_zonos, name="zonos-warm", daemon=True).start()
                _stack.ensure_web_tools()
            except Exception as exc:  # noqa: BLE001
                print(f"voice stack ensure failed: {exc}", flush=True)
            try:
                import voiceprint_gate as _vpgate
                if _vpgate._GATE is None and _vpgate.is_enrolled():
                    threading.Thread(target=_vpgate.get_gate, daemon=True, name="voiceprint-preload").start()
            except Exception:
                pass
            try:
                import main_slot as _main_slot
                _slot = _main_slot.resolve_target()
            except Exception:
                _slot = None
            if _slot:
                print(f"voice LLM: routing to {_slot['kind']} parallel slot of {_slot['model']} at {_slot['origin']}", flush=True)
            else:
                llm_lease.preload()
            return orig(self, conn_id, event)
        RealtimeService.handle_session_update = handle_session_update
    except Exception as exc:  # noqa: BLE001
        print(f"preload hook unavailable: {exc}", flush=True)


def _llm_argv() -> list[str]:
    if LLM_BACKEND == "transformers":
        return ["--llm_backend", "transformers", "--model_name", QWEN_MODEL, "--llm_device", "cuda", "--llm_torch_dtype", "bfloat16"]
    if LLM_BACKEND == "strata":
        return ["--llm_backend", "chat-completions", "--responses_api_base_url", STRATA_URL, "--responses_api_api_key", _strata_key(), "--model_name", STRATA_MODEL]
    if LLM_BACKEND in ("unsloth", "studio"):
        return ["--llm_backend", "chat-completions", "--responses_api_base_url", LLM_URL, "--responses_api_api_key", "local", "--model_name", llm_lease.STUDIO_MODEL]
    return ["--llm_backend", "chat-completions", "--responses_api_base_url", LLM_URL, "--responses_api_api_key", "local", "--model_name", LLM_MODEL]


def build_argv(extra: list[str]) -> list[str]:
    argv = ["speech-to-speech", "serve", "--stt", "sense-voice", "--tts", "openai",
        "--openai_tts_base_url", f"http://127.0.0.1:{PROXY_PORT}/v1", "--openai_tts_model", "zonos3",
        "--openai_tts_voice", ZONOS_VOICE, "--openai_tts_response_format", "wav", "--openai_tts_sample_rate", "44100",
        *_llm_argv(), "--host", "127.0.0.1", "--port", str(PORT), "--enable_live_transcription"]
    for key, value in voice_vad_settings().items():
        argv.extend((f"--{key}", str(value)))
    return argv + list(extra)


def start_stack_watchdog() -> None:
    """Keep helper alive and idle-unload ZONOS following plugin policy."""
    import threading
    import time
    def loop() -> None:
        while True:
            try:
                import spawn_voice_stack as stack
                if not stack._port_open(1917):
                    stack.ensure_web_tools()
                stack.zonos_idle_tick()
            except Exception as exc:  # noqa: BLE001
                print(f"voice stack watchdog error: {exc}", flush=True)
            time.sleep(5)
    threading.Thread(target=loop, name="voice-stack-watchdog", daemon=True).start()


def main() -> None:
    install_stt_patch()
    install_sava_turn_hook()
    install_voice_capture_policy()
    install_preload_hook()
    start_stack_watchdog()
    emotion_tts_proxy.start_proxy(port=PROXY_PORT, zonos_url=ZONOS_URL, zonos_voice=ZONOS_VOICE)
    if LLM_BACKEND in ("llama", "unsloth", "studio"):
        llm_lease.start_lease_proxy(port=int(os.environ.get("VOICE_LLM_PROXY_PORT", "18436")))
    argv = build_argv(sys.argv[1:])
    sys.argv = argv
    from speech_to_speech import cli
    cli.main()


if __name__ == "__main__":
    main()
