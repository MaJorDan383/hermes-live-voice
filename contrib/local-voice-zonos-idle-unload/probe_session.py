"""Voice-level probe for the local realtime endpoint (continuous mic style).

Streams 24 kHz PCM the way a real client does - speech followed by silence -
so the server-side VAD can close the turn. Checks:
  1. turn detection  - speech_started/stopped + final transcript + response
  2. reply path      - response audio (ZONOS3 through the emotion proxy)
  3. barge-in        - speech while a reply streams cancels the reply
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time

import httpx
import numpy as np
import soundfile as sf
import websockets
from scipy.signal import resample_poly

# Through the emotion proxy (1918): it revives an idle-unloaded ZONOS engine
# on demand (the stack no longer keeps the engine hot).
ZONOS_TTS = "http://127.0.0.1:1918/v1/audio/speech"
VOICE = "default_97420eb3a21c190d"
WS = "ws://127.0.0.1:8765/v1/realtime"
RATE = 24000
STEP = RATE // 25 * 2          # 40 ms of 16-bit mono = 1920 bytes
SILENCE = b"\x00" * STEP


def synth_pcm24(text: str) -> bytes:
    r = httpx.post(ZONOS_TTS, json={"model": "zonos3", "voice": VOICE,
                                    "input": text, "response_format": "wav"},
                   timeout=120)
    r.raise_for_status()
    data, sr = sf.read(io.BytesIO(r.content), dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    y = resample_poly(data, RATE, sr).astype(np.float32)
    return (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


async def feeder(ws, queue: asyncio.Queue):
    """Stream 40 ms frames continuously: queued speech first, silence otherwise."""
    while True:
        try:
            chunk = queue.get_nowait()
        except asyncio.QueueEmpty:
            chunk = SILENCE
        await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                  "audio": base64.b64encode(chunk).decode()}))
        await asyncio.sleep(0.04)


async def push(queue: asyncio.Queue, pcm: bytes):
    for i in range(0, len(pcm), STEP):
        await queue.put(pcm[i:i + STEP])


async def main():
    t0 = time.time()
    q: asyncio.Queue = asyncio.Queue()

    def log(line):
        print(f"{time.time() - t0:7.2f}s {line}")

    clip_ask = synth_pcm24("Hey there, how is your day going so far?")
    clip_barge = synth_pcm24("Actually, wait. Tell me one fun fact about the moon.")

    async with websockets.connect(WS, max_size=None) as ws:
        hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        log(f"<- {hello.get('type')}")

        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": ("You are a warm, casual voice companion. "
                                 "Keep every reply to one short sentence."),
                "audio": {"input": {"turn_detection": {
                    "type": "server_vad", "interrupt_response": True}}},
            },
        }))
        feed = asyncio.create_task(feeder(ws, q))

        print("== phase 1: turn detection + reply")
        await push(q, clip_ask)
        got_response = False
        audio_bytes = 0
        end = time.time() + 30
        while time.time() < end and not got_response:
            try:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
            except asyncio.TimeoutError:
                continue
            t = ev.get("type", "?")
            if t in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
                     "conversation.item.input_audio_transcription.completed",
                     "response.created", "response.output_audio_transcript.delta",
                     "response.done"):
                extra = ""
                if t.endswith("transcription.completed"):
                    extra = f" transcript={ev.get('transcript', '')!r}"
                elif t.endswith("transcript.delta"):
                    extra = f" delta={ev.get('delta', '')!r}"
                elif t == "response.done":
                    extra = f" status={(ev.get('response') or {}).get('status')}"
                    got_response = True
                log(f"  {t}{extra}")

        print("== phase 1b: let the reply audio finish (5s)")
        end = time.time() + 5
        while time.time() < end:
            try:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
            except asyncio.TimeoutError:
                continue
            if ev.get("type") == "response.output_audio.delta":
                audio_bytes += len(ev.get("delta", ""))
        log(f"  response audio base64 chars: {audio_bytes}")

        print("== phase 2: barge-in while the reply streams")
        await push(q, clip_barge)
        saw_created = False
        barge_sent = False
        cancelled = False
        end = time.time() + 40
        while time.time() < end:
            try:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
            except asyncio.TimeoutError:
                continue
            t = ev.get("type", "?")
            if t == "response.created":
                saw_created = True
                log("  response.created (reply 2)")
            if t == "response.output_audio.delta" and saw_created and not barge_sent:
                barge_sent = True
                log("  >>> sending barge-in speech now")
                await push(q, clip_ask)
            if t == "response.done":
                st = (ev.get("response") or {}).get("status")
                log(f"  response.done status={st}")
                if saw_created and st in ("cancelled", "interrupted", "incomplete"):
                    cancelled = True
                    break
                if saw_created and st == "completed":
                    break
        log(f"  barge-in cancelled reply: {cancelled}")
        feed.cancel()


if __name__ == "__main__":
    asyncio.run(main())
