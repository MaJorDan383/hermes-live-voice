# Local voice ZONOS idle-unload (MaJorDan383 fork addition)

The local live-voice bridge (`$HERMES_HOME/hermes-live/local-voice/bridge/`) no longer
keeps ZONOS3 hot. `spawn_voice_stack.py` dropped the always-on engine watchdog (the
launcher no longer calls `ensure_zonos()`): the engine warms on real use — the pipeline's
startup TTS warmup, a background thread in `RealtimeService.handle_session_update`, or
`emotion_tts_proxy` reviving after a TTS `ConnectError` — and `run_serve.py`'s 5 s
watchdog calls `spawn_voice_stack.zonos_idle_tick()`, which stops it once no TTS request
has touched it for the zonos3-tts plugin's live setting:

- `plugins.entries.zonos3-tts.settings.unload_after_seconds` in `$HERMES_HOME/config.yaml`
  (mtime-cached; plugin default 300 s). Read on every tick, so a chip/settings change
  applies on the next tick (`hermes config set ...`).
- `zonos_request_begin/end` (`emotion_tts_proxy.py`) mark replies in flight, so an idle
  stop never kills a reply mid-synthesis; `ensure_zonos()` and request end reset the clock.
- `stop_zonos()` terminates the bridge-owned `zonos3-server.exe` child and waits for 1919
  to close. An adopted (non-child) engine is handed to the zonos3-tts plugin via
  `cache/zonos3-tts/_unload_request.json` instead.
- The watchdog still keeps only the 1917 web-tools helper alive. `probe_session.py` now
  synthesizes its clip through 1918 so a cold engine revives on demand.

Files here are copies of the changed bridge files (`spawn_voice_stack.py`, `run_serve.py`,
`emotion_tts_proxy.py`, `probe_session.py`).

## Verified live (2026-12-23)

- `unload_after_seconds` set to 20 s → `watchdog: ZONOS3 idle 22s >= unload_after_seconds
  (20s) — unloading` → engine stopped, 1919 closed, plugin `/status` `unloaded`.
- TTS POST to 1918 with 1919 down revived the engine in ~10 s and returned 200 `audio/pcm`.
- Idle unload repeated after that reply; no watchdog respawn; setting restored to 600.
- A WS `session.update` on 8765 with 1919 cold acked `session.updated` at once and the
  hook's background thread started `zonos3-server.exe`; it idle-unloaded 20 s later.
