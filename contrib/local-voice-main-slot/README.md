# Main-model parallel slot for the voice-to-voice LLM

When the bound Hermes chat is running a local main model — Unsloth Studio, Strata,
or Hermes' managed `llamacpp` runtime — the live-voice middle model rides an extra
parallel decode slot of that already-resident model instead of leasing a separate voice model.

Flow:
1. Gateway (`publishFocusedSession`) posts the focused Hermes session id to
   `http://127.0.0.1:1917/focused_session`; the web-tools helper stores it in
   `bridge/state/focused_session.json` (cleared on session close).
2. `main_slot.py` resolves that session via `GET /api/sessions/{id}` on the Hermes API,
   then checks engines:
   - `unsloth`: Studio `/api/inference/status` loaded/active model matches (Studio runs
     `--parallel 4` by default → parallel requests use another slot);
   - `strata`: provider config model matches and `base_url/v1/models` responds;
   - `hermes`: `$HERMES_HOME/runtimes/llamacpp/server.json` router `/v1/models` contains it.
3. `llm_lease.py` proxy (`:18436`) resolves this per chat request (2 s cache), rewrites
   `model` to the main id, swaps in that engine's bearer, and forwards to its `/v1` root;
   the preload hook skips loading the leased voice model when a main slot is available.
   Cloud main models or unreachable engines fall back to the leased voice model.

Verified live: Studio main test session routed `target=unsloth:<model>` with no lease load,
and a cloud-main session fell back to `target=leased-voice-model`; Strata/Hermes resolver
positive/negative unit checks pass.
