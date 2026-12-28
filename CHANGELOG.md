# Changelog

## 2.0.0 - 2026-12-24

Local voice is much faster, and the plugin has a new name.

**After you update, turn on Live Voice again** in Hermes Market → Plugins. Setup removes the old plugin for you.

- Local voice starts to answer while Hermes is still writing, one sentence at a time. It no longer runs a language model of its own between you and Hermes, which was the slowest part and used the most memory. It now uses speech-to-speech 1.1.0, with Smart Turn to notice when you've finished talking, Parakeet to understand you, and Kokoro to speak.
- Local voice speaks Spanish, French, Italian, Portuguese and Hindi as well as English, and changes voice with the language of the answer. `HERMES_LIVE_LOCAL_VOICE` sets the voice.
- The plugin is now called `live-voice`, because another plugin in the Hermes catalog is called `hermes-live`. The `hermes-live` command, your settings and your tasks stay where they are.
- The `hermes_live_status` tool and its slash command are gone. The ⚡ button and `hermes-live doctor` show the same, and Hermes no longer sends the tool's description with every message.
- Setup asks which voice you want when you haven't chosen one.
- The background service starts on Linux. systemd refused it because of quotes around a path. Thanks to @wahabtobibello, who found it and wrote the fix in #95.
- A task that Hermes lost in a restart is closed as failed. Before, it stayed `running` for ever and blocked the tasks behind it. Thanks to @jeremiepas for the report in #130.
- You can see and stop running tasks in Hermes Desktop while voice is off.
- Local voice understands "in the background" anywhere in a request: "In the background, check the logs" and "Can you run the tests in the background?" both start a task. After "Yes, do it in the background", the task knows what "it" is. Talk about a noise in the background starts nothing.
- When you interrupt an answer from local voice, Hermes stops working on it. Before, your next question could wait until the old answer was finished.
- Saying "stop" while local voice is talking only makes it quiet. Before, it could also stop a background task.
- Voice opens in chats that already have an answer from Hermes 1.1.0. Before, it stopped with "Hermes Agent is not ready for background tasks". The error messages now say what to do.
- Press ⚡ in an empty chat to start talking. You no longer have to type a message first.
- When voice can't start, press the ⚡ button to see what is missing.
- Security: a gateway without a token now answers only when it's called by its own address. Before, a website could point its own domain at your computer, list your Hermes chats and create new ones.
- `hermes-live doctor` tells you if Hermes and the gateway don't agree on the gateway's address.
- Needs Hermes Agent 1.1.0 or newer. On an older one, setup tells you to run `hermes update` and changes nothing.

### MaJorDan383 fork additions

- **Inworld SAVA end-of-turn detection (2026-12-26).** The realtime pipeline's end-of-turn
  classifier is now Inworld SAVA v1.0.0 (`inworld-sava`) instead of pipecat Smart Turn v3.2.
  `contrib/sava-turn/sava_turn.py` provides `SavaTurnAnalyzer`, a drop-in for
  `speech_to_speech.VAD.smart_turn.SmartTurnAnalyzer` (same `predict(audio, sample_rate=...)` →
  `.complete/.probability/.inference_ms`); `run_serve.py`'s `install_sava_turn_hook()` swaps it in
  before `cli.main()` so `VADHandler.setup()` constructs SAVA. Silero VAD still does per-frame
  streaming speech segmentation (barge-in/speculative turns unchanged); SAVA only replaces the
  completion classifier. Inworld's published eot-bench vs Smart Turn v3.2: median end-of-turn
  latency 71 ms vs 210 ms, P90 192 ms vs 930 ms, false mid-utterance cut-off 11.5% vs 39.7%.
  Set `VOICE_TURN_DETECTION=smart-turn` to keep the old Smart Turn v3.2 path. Install with
  `uv pip install --python <bridge-venv>/Scripts/python.exe inworld-sava`; 51 MB bf16 weights
  are fetched once from HF Hub (`inworld/sava`) and cached under `~/.cache/huggingface/hub`.

- **ReDimNet2+ as an alternative voiceprint encoder (2026-12-25).** The speaker gate
  (`bridge/voiceprint_gate.py`) now supports two encoders: speechBrain ECAPA-TDNN (default,
  unchanged) and ReDimNet2+ (192-d speaker embeddings via Unsloth Studio's audio.cpp runtime,
  `spk` task). The encoder is recorded in `voiceprint.json` (`encoder` field); enroll with
  `python enroll_voiceprint.py --encoder redimnet --record 15`. The audio.cpp server
  (`audiocpp_server --family redimnet --task spk`, port 18210, override with
  `HERMES_REDIMNET_URL`) auto-starts on demand from the repack downloaded to
  `bridge/models/voiceprint/redimnet2-plus/` and exits with the pipeline. NOTE: the
  Soothsayer-CK/redimnet2-plus GGUF from Studio's plain HF download is the RAW lab260 export
  and fails to load (`missing tensor: pre.weight`) — audio.cpp needs its own repack from
  `audio-cpp/audio.cpp-gguf`. Embeddings are not comparable across encoders: the gate refuses
  a dim mismatch and prints require re-enrollment after switching.
- **Bug-fix pass: sources, discovery cache, lease hand-off, Windows tests (2026-12-25).**
  *Desktop plugin sources now match the shipped bundle.* The picker, the direct-bridge
  fall-through and the `session.start` without `features` existed only in the built
  `plugins/hermes-live/desktop/plugin.js`; `scripts/build-desktop-plugin.mjs --check` failed.
  Ported into `clients/desktop/hermes-live-desktop.jsx` (Voice model select, `Local (main)` row
  while main-slot routing is active, `hearing you…` + heard text, hover `title`), 
  `clients/desktop/voice-controller.js` (`voiceModelGet`/`refreshVoiceModel`/`setVoiceModel`/
  `unloadVoiceModel`, live-transition refresh, close clearing) and
  `clients/browser/hermes-live-client.js` (drop the rejected `features` field). The rebuilt
  bundle is equivalent to the hand-patched one.
  *Picker tooltips show the full label* (`title={item.title || item.label || item.id}`) instead
  of the raw model id.
  *Selecting a detected server pins its origin end to end*: renderer sends `origin` with the
  POST when the chosen option carries one; `plugin_api.py` validates and forwards it (http(s)
  URL, ≤300 chars). If the proxy answers without the pinned origin (an older mounted proxy
  drops the field), the renderer re-POSTs straight to the bridge.
- **The local model serving the main chat is excluded from the voice picker.** When
  main-slot routing is active (`effective.mode == "main-slot"`), `options_info()` now drops
  any option that IS the main model (matched with `main_slot._same_model`, so org prefix /
  quant / path decorations are tolerated) in both the Unsloth-catalogue and the computed
  branch. The voice LLM already rides that model's parallel slot, so it is not a choice;
  the picker shows a single `Local (main)` row instead. No filter when the main model is
  cloud-hosted.
  *Discovery cache fix* (`voice_settings.py`): the active-origin cache refreshed its timestamp on
  every call, so with no server active nothing was re-probed while requests kept arriving. A full
  probe of all known ports now runs at most every 15 s; in between only previously-answered
  origins and the pinned one are checked. `openai_server_for()` uses the cached discovery (no
  per-turn full probe), `set_choice()` invalidates both caches, and `set_choice()` rejects a
  non-http(s) `origin`.
  *Lease hand-off when a compat server is selected* (`llm_lease.py`): `ensure()` now unloads the
  Studio model it had loaded (and stops a llama-server fallback lease) instead of leaving it
  resident.
  *Studio variantless fallback is remembered*: the success path could never add to
  `_VARIANTLESS_OK` (it tested the suffixed name that had just been rejected), so every load
  retried the 404 first.
  *Tests*: `test/desktop-plugin.test.js` now runs on Windows (imports the SDK fixture via a
  `file://` URL instead of a bare `C:\` path) and gained a picker regression test (renders only
  while live, option labels/tooltips, POST body with and without `origin`). 10/10 pass;
  `npm run check:desktop-plugin` passes.
- **Picker actually shows up now (2026-12-25).** Root cause: the plugin API proxy for
  `/voice_model` gave up at 3 s while the bridge discovery probe takes ~6–8 s cold, so the
  renderer always saw `options: []` and the picker (gated on a non-empty list) never rendered.
  Three-part fix: (1) discovery probes all known OpenAI-compat ports in parallel with a 0.7 s
  budget and a 15 s negative cache — cold discovery is now ~1 s instead of 6 s; (2) the pinned
  origin/model is kept in the picker even when its server is briefly busy; (3) the plugin API
  timeouts raised to 15 s and the renderer falls through to the direct bridge fetch when the
  proxy returns an empty list.

- **Fix picker hidden after switching / when 8765 flapped (2026-12-25).** Two bugs: (1) the picker
  refresh used a 2.5 s `fetch` timeout while `/voice_model` can take ~8 s (probe/catalog on a cold
  machine), so the response landed after the abort and `voiceModels` stayed empty forever; timeout
  raised to 8 s. (2) refresh only ran on the periodic poll, which was skipped while a connection was
  already live — so after a start/stop cycle or a reconnecting gateway the list was never filled.
  Added an immediate refresh on the subscribe transition into a live connection, and the close
  handler now clears `voiceModel/voiceModels/voiceEffective` so the picker disappears when the
  session truly stops instead of lingering stale. `node --check` passes.

- **Any OpenAI-compatible server as the voice LLM (2026-12-25).** `voice_settings` gained
  auto-detection of running OpenAI-compatible servers (`GET /v1/models`): explicit entries in
  `VOICE_LLM_OPENAI_ENDPOINTS` (`url|key@model`), plus well-known local ports (llama.cpp 8080,
  vLLM 8000, SGLang 30000, Ollama 11434, LM Studio 1234, hand-started llama-server 18435).
  Detected models appear in the composer picker labelled with the engine/port and carry their
  server origin; selecting one pins `origin` in `voice_model.json`. The lease then skips Studio
  entirely for that model (`ensure()` detects the compat server; the proxy forwards there with an
  optional bearer), and the bolt-stop unload is a no-op for foreign servers. Studio/Unsloth path
  unchanged. Verified end-to-end with a fake OpenAI server: picker listed `tiny-fake-7b (…:18123)`,
  selecting it pinned the origin, `POST :18436/v1/chat/completions` returned the fake server's
  reply (`model: tiny-fake-7b, content: fake-ok`) with zero Studio load attempts. Reset restores
  the Studio default.

- **Never preload a second Unsloth voice model when the main model is local (2026-12-24).**
  `run_serve` already resolved local main engines for routing, but the fallback preload path could
  race with session binding/cache resolution and load the selected Unsloth voice model anyway.
  `llm_lease.preload()` now has a defensive fresh `main_slot.resolve_target(force=True)` guard, and
  the proxy force-refreshes main-slot resolution before every chat request. When the focused main
  session is served by Unsloth, Strata, Hermes llama.cpp, or a future resolver backend, the voice
  request uses that engine's parallel slot and does not call `LEASE.ensure()`; the separate voice
  model is loaded only when no reachable local main engine exists (e.g. cloud main). Py-compile
  passed; changes mirrored in `contrib/local-voice-lease-proxy/llm_lease.py`.

- **Unload the voice model when Live Voice stops (2026-12-24).** Tapping the lightning bolt to end a
  session now fires a best-effort `POST http://127.0.0.1:1917/voice_model_unload` (desktop
  `voice.stop()` → `unloadVoiceModel()`, skipped when main-slot routing is active since that slot
  belongs to the main model). The new bridge route calls `llm_lease.LEASE.stop()`, which releases the
  lease-owned Studio model (`/api/inference/unload`) and stops the direct llama-server fallback.
  Verified: route 200 + web-tools log line; end-to-end with a lease-owned stand-in model, Studio
  `loaded` went `['AtomicChat/LFM3-1.7B-Uncensored-GGUF']` → `[]`. Non-lease-owned models are
  intentionally left alone (Studio idle auto-unload stays the backstop).

- **Fix "invalid client message" on session start (2026-12-24).** Desktop `plugin.js` sent
  `session.start` with a `features: ["main_chat_relay"]` field, but gateway protocol v6
  `SessionStartMessageSchema` is `.strict()` and rejects unknown keys, so every activation failed
  with `client_message_failed: Invalid client message. Check its type and fields.` The extra field
  was removed (installed + fork); `node --check` passes. Main-chat relay still works because the
  gateway handles it server-side per session protocol, not via this client hint.

- **Python half on the new Hermes plugin SDK (`hermes_sdk`).** `plugins/hermes-live/__init__.py` now
  exports a `Plugin()` with `@plugin.tool` (`hermes_live_status`, typed `ToolParams` fields
  preserving probe/include_readiness/timeout_ms descriptions + bounds) and `@plugin.command`
  (`hermes-live`), replacing the deprecated `register(ctx)` / `ctx.register_tool` /
  `ctx.register_command`. Passes `hermes plugins validate --require-sdk`, `hermes plugins manifest
  --check`, `hermes plugins doctor`, the TestHost tool/command + validation checks, and the
  manifest contract test. Other local plugins stay native where the SDK does not cover their
  writes (unsloth/strata write global provider config; zonos3-tts is a large native speech/hooks
  provider). Loads on the next gateway reload.

- **Voice picker shows "Local (main)" when the voice LLM rides the main local model slot.** `/voice_model`
  now returns `effective: {mode:"main-slot"|"voice-model", kind, model, label:"Local (main)"}`;
  the composer picker selects a synthetic `Local (main)` option (tooltip shows the main model) while
  the saved voice model remains as fallback and can still be changed; notice text clarifies
  "Fallback voice model … current session uses Local (main)".

- **Audit fixes: refusal wins, unicode-safe thinking filter, stale inventory, voiceprint preload.**
  Gateway prompt gate: a refusal ("no", "don't send this", "stop") now blocks both auto-forwarding
  explicit-looking commands inside the same sentence and any `confirmed=true` retry after the
  read-back; multi-phrase affirmations ("yes, go ahead please") are accepted. Thinking filter
  marker search uses case-insensitive regex on the original string (no `.lower()` index shift on
  Unicode like `İ`). Studio local-inventory cache accepts a successful empty answer (no stale
  model resurrection). Run-serve preloads the voiceprint speaker model in a background thread at
  `session.update` (only when enrolled, no blocking `get_gate`). Watchdog respawn throttle 60 s
  (prevents duplicate runner during slow cold starts). `voice_model.py` resolves `.env` without
  `HERMES_HOME` via the bridge-path fallback.

- **Local voice stack self-heal (gateway watchdog).** The gateway now runs a 10 s loop checking
  the local speech-to-speech (8765) and web-tools (1917) ports and launching
  `spawn_voice_stack.py` via `pythonw` (hidden, detached) when either is down; before connecting a
  local realtime session the HF adapter also ensures 8765 is up (start + wait up to 20 s) so
  activation recovers from a dead pipeline instead of failing `session_start_failed`. ZONOS stays
  per its idle-unload policy (starts on session.update/use). Verified: killed serve → watchdog
  logged and revived 8765 in 18 s; killed serve then immediately started a live session → gateway
  started the stack and returned `session.ready` in 14.8 s. New module `src/local-stack-watchdog.ts`.

- **Proxy/voice-model optimizations + bug fixes.** `StudioLlmLease.ensure` fast path (≤1.5 s
  after a lease-owned request skips Studio health/status HTTP); `main_slot` caches parsed
  `config.yaml` by mtime and Studio status snapshot for 4 s (cloud-main resolves stop paying ~100 ms
  Studio round-trips); Strata target uses the provider's exact model id (no `.gguf` stripping);
  bare voice-model override files no longer inherit the default 4B's `Q4_K_M` variant;
  `enable_thinking` string forms ("false", "0", "no", "off") are stripped too; `llm_lease.py`
  added under `contrib/local-voice-lease-proxy/`.

- **Do not speak model reasoning (keep reasoning enabled).** Bridge `think_filter.py` + llm_lease
  proxy: removes the pipeline's `chat_template_kwargs.enable_thinking=false` request override so
  models follow their Unsloth/Studio custom settings and reason normally; filters SSE/tool/JSON
  responses to drop `reasoning_content`/`reasoning` deltas and inline `<think>`/harmony analysis
  channels, forwarding only final reply content (tool calls/usage/finish preserved).

- **Mirror Unsloth plugin catalogue + fix leased model routing.** Voice-model options read the
  Unsloth plugin's own `cache/unsloth-lifecycle/catalog.json` (live-updated by that plugin; fallback
  to config + Studio inventory + shared chat filter). The lease proxy rewrites the chat request
  `model` to the selected voice model on the leased path (it previously forwarded the original
  default id), so Studio loads/serves the selected model. Verified catalog equality and request
  body/response model = selected LiquidAI model.

- **Voice model picker / runtime selection for cloud main models.** The leased Unsloth voice model
  is now selectable at runtime (`bridge/state/voice_model.json`): CLI `voice_model.py`
  list/get/set/reset, bridge endpoint `:1917/voice_model`, plugin API `/voice_model`, and a
  "Voice model" picker in the Live Voice composer strip (with direct bridge fallback). Switching
  unloads the previously lease-owned model and loads the new one live; variant omitted means
  Studio's default quant. Verified via fake-Studio switch test + live proxy load.

- **Main-model parallel slot for the voice LLM.** Gateway publishes the focused Hermes session
  id to the bridge web-tools helper (`/focused_session` → `state/focused_session.json`, cleared
  on close); `bridge/main_slot.py` resolves the session's local main model across Unsloth Studio,
  Strata and Hermes' managed llama.cpp runtime, and `llm_lease.py` routes chat to that model's
  server (rewriting `model` + bearer) using its parallel slots instead of leasing a voice model.
  Preload hook skips the voice lease when a main slot is available; cloud/unreachable mains fall
  back to the leased voice model. Verified live on Studio (routed, no lease load) + cloud fallback.

- **Delegation intent (direct vs refine vs small talk).** The prompt-audit gate now reads the
  user's latest transcript (voice final transcript or `text.input`): explicit commands like
  "send this to the main model" / "ask Hermes ..." / "start a background task" are forwarded
  immediately (no read-back; `confirmed=true`), while an idea shared for refinement gets a
  clarifying question + improved wording first, and small talk/facts answered directly without
  asking whether to send. A clear spoken "yes" to the read-back also executes even if the small
  model forgets `confirmed=true`. Verified live via gateway text.input: explicit send executed
  immediately; refinement request was answered with a clarifying question (no forward); small
  talk answered directly.

- Speaker-verification gate for barge-in/echo (`contrib/local-voice-voiceprint/`): ECAPA-TDNN
  voiceprint enrollment (`enroll_voiceprint.py`), VAD suppressor patch that only lets enrolled
  user speech produce `SpeechStartedEvent`/turns (rejects the TTS echo and other voices), lazy
  pickup of a new enrollment.

- **Mandatory prompt audit before prompts leave the voice model.** `continue_hermes_conversation`,
  `start_background_task` and `follow_up_background_task` accept an optional `confirmed: boolean`.
  A call without `confirmed=true` does NOT execute: the gateway returns
  `{ok:false, needs_confirmation:true, prompt_to_confirm, confirmation_question, instruction}`, and the
  voice instructions (gateway system prompt + pipeline FINAL RULE) make the model say
  `confirmation_question` exactly once ("I'm about to send this to the main model: \"...\". Should I
  send it?") and wait. Only after the user clearly agrees does the model call the same tool again with
  the identical arguments plus `confirmed=true` (the gateway verifies tool+prompt match within 10 min).
  If the user declines/changes it, nothing is sent. The prompt also asks the user what they want to do
  at the start of a session.
- Bound desktop chats (Hermes 1.0.8+): `continue_hermes_conversation` still tries Hermes API
  `/api/sessions/{id}/chat` first (works for `api_server`/`bot_room` sessions). When Hermes
  answers `409 permission_denied` for desktop-owned chats (`source: local|gui`), the gateway
  now asks the connected client to relay the prompt through its own operator connection:
  new server event `main_chat.submit` (`id`, `sessionId`, `text`) and client reply
  `main_chat.result` (`id`, `ok`, `content|error`); `session.start` accepts optional
  `features: ["main_chat_relay"]`. The Hermes Desktop plugin handles `main_chat.submit` by
  calling `host.request("prompt.submit", {session_id, text, surface: "voice-live",
  voice_turn: true})` (with a `session.resume` retry) and reading the final
  `message.complete` event's `payload.text`. Clients without the feature get a clear
  "reopen Hermes Desktop" error instead.
- New voice gateway tools `web_search` and `web_fetch` so the realtime model can answer
  quick information lookups itself. They call a local loopback helper on
  `HERMES_LIVE_WEB_TOOLS_PORT` (default 1917) that runs Hermes' own web tools
  (`tools.web_tools.web_search_tool` / `web_extract_tool`); see
  `contrib/local-voice-web-tools/`.
- Delegation prompt (`system-instruction.ts`, compact + verbose): bound chats default to
  `continue_hermes_conversation` (main chat window) for questions/research/coding/files/
  actions; `start_background_task` only on explicit background requests or small, easy,
  short self-contained jobs; pure information lookups use `web_search`/`web_fetch` directly
  instead of creating tasks.
- Task completion announcements speak a short result excerpt for a single finished task
  instead of only pointing at the task inbox.
- Hermes client (`hermes-runs.client.ts`): retries `409 session_busy` /
  `session_active_turn` briefly (abort-aware) and skips non-conversation history rows such as
  `role: "session_meta"` when resuming a chat (fixes resume after a `/chat` turn).

## 1.4.1 - 2026-12-21

- `hermes-live setup`, `upgrade`, and `plugin install --force` no longer delete a different plugin that is also named `hermes-live`. They stop before writing anything and say how to resolve it, and `hermes-live doctor` reports the conflict.
- The README explains when to use Hermes's built-in live voice and when to use this project.
- Update the Gemini SDK to 3.9.0.

## 1.4.0 - 2026-12-15

Live Voice now runs in Hermes Desktop and the Webapp.

- A **Live Voice** button sits in Hermes's own composer. Turn the plugin on in **Hermes Market → Plugins**, open a chat, and press it. A strip above the composer shows the voice state, interrupt, mute, and your tasks. Switching chats ends voice for the old chat; background tasks keep running.
- Voice tasks no longer fill the Hermes chat list.
- The microphone notice says what to do when access is blocked, missing, or in use.
- The Dashboard controls still work on Hermes releases that ship `hermes dashboard`.

## 1.3.1 - 2026-12-11

Recommended for everyone, especially gateways reachable beyond localhost.

- Update `ws` to 8.23.2, fixing a memory-exhaustion vulnerability (GHSA-37g9-w4hg-h9qr).
- Move the OpenAI defaults to `gpt-realtime-2.1` and `gpt-transcribe`. OpenAI shuts down `gpt-4o-mini-transcribe` on 26 February 2027 and `gpt-realtime-2` on 1 June 2027. If you set `OPENAI_REALTIME_MODEL` or `OPENAI_REALTIME_INPUT_TRANSCRIPTION_MODEL` yourself, your choice is kept: change it before those dates.
- Update the Gemini SDK to 3.7.0.

## 1.3.0 - 2026-11-25

Live Voice now lives inside Hermes Dashboard's own Chat.

- Voice is a bar in Hermes Chat. The separate chat page, transcript, and composer are gone. Select a conversation in Hermes's list and press **Start voice**.
- OpenAI listens continuously by default. Setup keeps your provider settings and installs local models only when you choose `--provider local`.
- Completion notices arrive while the microphone is open, and full results load after a reconnect.
- The microphone is always released after a failed last turn.
- Zod 4 users need 4.6.6 or newer (GHSA-mrhx-c7xc-m3w5).

## 1.2.0 - 2026-10-07

- Update local voice to speech-to-speech 1.0.0.
- Local voice no longer transcribes while you're still talking, which delayed the final text.
- Short answers with bold text, bullets, or line breaks are read as they are.
- Add `hermes-live provider-smoke --functional`, which tries a real voice session with a task.

## 1.1.4 - 2026-10-07

- Update the Gemini SDK to 2.27.0 and `ws` to 8.22.0.

## 1.1.3 - 2026-09-07

- Work with both Zod 3 and Zod 4.

## 1.1.2 - 2026-09-07

- Correct the update steps: install the npm package first, then run `hermes-live upgrade`.

## 1.1.1 - 2026-09-07

- Fix local voice staying silent after Hermes answered, when the answer was long, formatted, empty, or an error.
- Wait at least two minutes for Hermes to answer in a saved chat. `HERMES_LIVE_HERMES_CHAT_TIMEOUT_MS` changes it.
- Support the sign-in of newer Hermes Dashboards.

## 1.1.0 - 2026-08-31

- Remove the standalone browser demo.

## 1.0.2 - 2026-08-29

- Use `gpt-realtime-2` for OpenAI by default.
- Update the Gemini SDK to 2.19.0.

## 1.0.0 - 2026-08-25

- Add `hermes-live launch-check`, which tries the plugin, the gateway, the voice provider, and a real Hermes task.
- Update local voice to speech-to-speech 0.2.12.

## 0.9 - August 2026

- `hermes-live setup` does the whole installation, including Hermes's API server and the background services.
- Local voice runs as its own background service, so it no longer needs a second terminal.
- Add `hermes-live upgrade` and `hermes-live diagnostics`.
- Pause the microphone by voice.
- Run on Windows.
- Keep up to two minutes of audio to play, instead of five seconds.

## 0.8 - August 2026

- Add local voice on Apple Silicon.

## 0.7 - July 2026

- Voice continues a saved Hermes chat, or starts a new one.
- Ask what a task is doing, and ask for more work based on its result.

## 0.6 - July 2026

- Add `hermes-live setup`, `hermes-live doctor`, and background services on macOS and Linux.

## 0.5 - July 2026

- Tasks run in the background, outlive the voice session, and are saved on disk.

## 0.4 and earlier - July 2026

- First versions, with OpenAI Realtime and Gemini Live, a Hermes Dashboard plugin, a browser client, and a terminal client.
