"""Emotion-aware proxy in front of the ZONOS3-Mini server's TTS route.

The speech-to-speech pipeline calls ``POST /v1/audio/speech`` here (as an
OpenAI-compatible TTS backend); the proxy reads the affect the last user turn
was spoken with (SenseVoice, via emotion_state) and adds the ZONOS3
``controls`` that the zonos3-tts plugin's ``reply_prosody()`` computes for
that affect, then forwards the request to the real ZONOS3 server unchanged.
Neutral turns get no controls, exactly as the plugin does in Hermes.
"""

from __future__ import annotations

import io
import json
import logging
import math
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import numpy as np
from scipy.signal import resample_poly

import emotion_state
import plugin_glue
import spawn_voice_stack as zonos_stack

log = logging.getLogger("emotion_tts_proxy")

# The HF pipeline's TTS handler resamples any non-16 kHz WAV down to its 16 kHz
# pipeline rate with a stateful FIR (8821 taps over a 160x-upsampled signal):
# measured ~39 s for 2 s of 44.1 kHz audio. ZONOS emits 44.1 kHz only, so every
# reply trickled out ~10-20x slower than realtime. We pre-resample here with
# scipy's polyphase filter (7 ms for 6 s) and hand the pipeline a 16 kHz WAV —
# its resampler then takes the no-op fast path (source rate == target rate).
_PIPELINE_RATE = 16000


def _wav_16k(data: bytes) -> bytes:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if rate == _PIPELINE_RATE or channels != 1 or width != 2 or not frames:
            return data
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32)
        g = math.gcd(rate, _PIPELINE_RATE)
        y = resample_poly(x, _PIPELINE_RATE // g, rate // g)
        y = np.clip(y, -32768.0, 32767.0).astype("<i2").tobytes()
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(_PIPELINE_RATE)
            w.writeframes(y)
        return out.getvalue()
    except Exception:  # noqa: BLE001 - never break speech; let the pipeline resample
        log.exception("16 kHz pre-resample failed; returning ZONOS WAV unchanged")
        return data


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):  # keep stderr quiet; log via logging
        log.debug("proxy: " + fmt, *args)

    def do_POST(self):
        if self.path.split("?", 1)[0].rstrip("/") != "/v1/audio/speech":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self.send_error(400, "bad json")
            return

        # Mark the request in flight/used so the idle-unload tick (which follows
        # the zonos3-tts plugin's unload_after_seconds) cannot stop the engine
        # mid-reply, and restarts the idle window when the reply completes.
        zonos_stack.zonos_request_begin()
        try:
            self._speak(body)
        finally:
            zonos_stack.zonos_request_end()

    def _speak(self, body: dict) -> None:
        state = emotion_state.get_user_emotion(max_age=45.0)
        controls = {}
        if state["emotion"] not in ("neutral", "unknown", ""):
            try:
                controls = plugin_glue.reply_prosody(state["emotion"], state["intensity"])
            except Exception:  # never break speech because steering failed
                log.exception("reply_prosody failed; speaking unsteered")
                controls = {}
        if controls:
            body["controls"] = controls
            log.info("emotion=%s intensity=%.2f controls=%s",
                     state["emotion"], state["intensity"], controls)
        body.pop("stream_format", None)
        # The voice is ZONOS3's own choice, not whatever default the realtime
        # client's session.update carried (unknown names are 400s there).
        body["voice"] = self.server.zonos_voice  # type: ignore[attr-defined]

        try:
            r = httpx.post(self.server.zones_url, json=body, timeout=300.0)  # type: ignore[attr-defined]
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # The engine idle-unloads after the plugin's unload_after_seconds
            # window; revive it on demand so the voice reply still gets speech
            # instead of failing the session.
            log.warning("ZONOS3 unreachable (%s) — reviving engine on 1919", exc)
            revived = False
            try:
                revived = zonos_stack.ensure_zonos()
            except Exception:
                log.exception("ZONOS3 engine respawn failed")
            r = None
            if revived:
                for _ in range(8):
                    try:
                        r = httpx.post(self.server.zones_url, json=body, timeout=300.0)  # type: ignore[attr-defined]
                        break
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        time.sleep(1.5)
            if r is None:
                log.exception("ZONOS3 unreachable")
                self.send_error(502, f"zonos unreachable: {exc}")
                return
        except Exception as exc:
            log.exception("ZONOS3 unreachable")
            self.send_error(502, f"zonos unreachable: {exc}")
            return
        if r.status_code >= 400:
            log.warning("ZONOS3 %s for keys %s: %s", r.status_code,
                        sorted(body.keys()), r.text[:300])

        data = r.content
        ctype = r.headers.get("content-type") or "audio/wav"
        if r.status_code < 400 and "wav" in ctype:
            data = _wav_16k(data)
        self.send_response(r.status_code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, zones_url: str, zonos_voice: str):
        super().__init__(addr, handler)
        self.zones_url = zones_url
        self.zonos_voice = zonos_voice


def start_proxy(port: int = 1918, zonos_url: str = "http://127.0.0.1:1919",
                zonos_voice: str = ""):
    """Start the proxy in a daemon thread. ``serve`` lives for the process."""
    import threading

    srv = _Server(("127.0.0.1", port), _Handler, zonos_url + "/v1/audio/speech",
                  zonos_voice)
    threading.Thread(target=srv.serve_forever, name="emotion-tts-proxy", daemon=True).start()
    log.info("emotion TTS proxy on http://127.0.0.1:%d/v1 -> %s (voice %s)",
             port, zonos_url, zonos_voice or "(caller's)")
    return srv
