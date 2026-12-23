# Voice model selection (cloud-hosted main model)

When the bound Hermes main model is cloud-hosted (or no local main-model slot is reachable),
the live-voice middle model is leased in Unsloth Studio. Its model id/variant/ctx is chosen at
runtime from `bridge/state/voice_model.json` (no env edit / restart needed):

- CLI: `python voice_model.py list | get | set <model-id> [--variant V] [--ctx N] | reset`
  (options come from `providers.unsloth.models` in Hermes config + current).
- Bridge web-tools endpoint: `GET/POST http://127.0.0.1:1917/voice_model`
  (`{"model": "..."}` or `{"action": "reset"}`); CORS enabled for the desktop renderer.
- Plugin API: `GET/POST /api/plugins/hermes-live/voice_model` (forwards to the helper).
- Live Voice desktop composer strip: "Voice model" picker (calls the plugin API and falls back to
  the bridge helper if the plugin API route is not loaded yet).

`llm_lease.py` reads `voice_settings.current()` on every ensure/preload/switch: changing the
selection unloads the previously lease-owned Studio model, then loads the new model (omitting
`gguf_variant` when no variant is given so Studio picks the model's default quant; `ctx` maps to
`max_seq_length`). Verified with a fake-Studio lease test (A load → selection B unload A + load B
with auto variant → idle unload B) and live request loading the selected default.
