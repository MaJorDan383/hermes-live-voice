# llm_lease.py — voice LLM lease proxy (`:18436`)

Routes the HF speech-to-speech pipeline's Chat Completions calls:
- **Unsloth Studio lease** (default backend): loads the selected voice model (from
  `state/voice_model.json`, CLI/UI picker), unloads idle models, switches selection live
  (unload old owned model → load new), and has a 1.5 s fast path that skips per-request
  Studio health/status round-trips when the lease-owned model was just used.
- **Main-model parallel slot** (`main_slot.py`): when the focused Hermes session uses a local
  main model (Studio / Strata / Hermes llama.cpp), rewrites the request `model` and bearer to
  that engine instead of leasing a voice model.
- **Selected voice model alignment**: on the leased Studio path the request body `model` is
  rewritten to the selected voice model (never the pipeline's original default id).
- **Reasoning allowed, thinking hidden**: removes the pipeline's
  `chat_template_kwargs.enable_thinking=false` override so Studio custom settings/templates
  reason normally; strips `reasoning_content`/inline `<think>`/harmony channels from streamed
  and non-streamed responses via `think_filter.py`, preserving tool calls/usage/finish.
- Handles system-only notification requests (adds a user turn for Studio), debug snapshots
  (`last_chat_request.json`), and upstream error logging.
