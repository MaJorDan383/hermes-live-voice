# Local voice web tools helper (MaJorDan383 fork addition)

`web_search` / `web_fetch` in the voice gateway call a loopback HTTP helper on
`127.0.0.1:${HERMES_LIVE_WEB_TOOLS_PORT:-1917}`. `hermes_web_tools_server.py` implements it
by importing Hermes Agent's own web tools, so it uses Hermes' configured (keyless) web
search/extract backends:

- `GET /health` -> `{ok, service, ready}`
- `POST /search {query, limit}` -> `{ok, results:[{title,url,description}]}` (ads/tracking URLs filtered, max 6)
- `POST /fetch {url, charLimit}` -> `{ok, url, title, content}` (public http(s) only, text capped at 4000 chars)

## Running it

Use a Hermes runtime Python that can import `tools.web_tools` (the Hermes install venv),
with the Hermes agent payload on `PYTHONPATH`:

```
set HERMES_HOME=C:\Users\<you>\AppData\Local\hermes
set PYTHONPATH=C:\Program Files\WindowsApps\NousResearchInc.HermesAgent_<ver>\app\resources\agent-payload\hermes-agent
python -u hermes_web_tools_server.py
```

## Related local-runtime patch (not in this repo)

The local speech-to-speech pipeline (`speech_to_speech/LLM/voice_prompt.py` in the
`hermes-live/local-voice/.venv`) has generic "Voice Rules" appended after the Hermes session
prompt that make a small voice model narrate instead of calling tools. The local install
patches those rules to tool-first wording and a FINAL RULE that tool calls are mandatory when
the Session Prompt requires them (and to use `web_search`/`web_fetch` for quick facts).
Re-apply after any reinstall of `speech-to-speech`.


## TTS and web-tools watchdog (local bridge)

The local `run_serve.py` bridge also runs a 15 s watchdog that calls
`spawn_voice_stack.ensure_zonos()` / `ensure_web_tools()` whenever ports 1919 / 1917
are missing, and its `RealtimeService.handle_session_update` hook ensures both before
the first turn so a plugin rewire that stops the ZONOS engine never leaves a voice
session without TTS. `emotion_tts_proxy.py` still revives ZONOS on a TTS connection
error and retries the request up to 8 times while the engine loads.
