# Voice reasoning filter (don't speak the thinking process)

The voice-to-voice LLM may reason (its Unsloth/Studio custom settings and template are left
intact), but the proxy should only forward the final reply to the pipeline/TTS.

`think_filter.py` implements a streaming-safe stripper for `content` text:
- drops blocks inside `<think>…</think>`, `<thinking>`, `<reasoning>`, `<|begin_of_thought|>`,
  GPT-OSS harmony `<|channel|>analysis/com...<|channel|>final<|message|>` channels;
- drops stray closing tags; keeps plain text and tool-call deltas untouched.

Applied in `bridge/llm_lease.py` proxy `_forward`:
- request body: removes the pipeline's `chat_template_kwargs.enable_thinking = false` override
  (and top-level `enable_thinking=false`), so the model reasons with Studio's saved/custom settings;
- streamed SSE (`text/event-stream`): parses each `data:` chunk, strips `reasoning_content` /
  `reasoning` / `reasoning_details` fields, feeds `delta.content` through `ThinkStripper`
  (split tags across chunks handled), drops reasoning-only events, flushes normal-mode tail
  before `finish_reason`, preserves tool calls/usage/finish/[DONE];
- non-stream JSON responses: strips reasoning fields and inline thinking blocks from
  `choices[].message.content`;
- non-chat GET/POST and upstream error responses pass through raw.

Verified: think-filter unit cases (split `<think>`, harmony channel, stray close, `<` math text);
SSE filter test (reasoning-only dropped, split thinking stripped, tool calls + finish kept,
non-stream AB strip); live proxy with selected LFM2.5: non-stream content='42' and no reasoning
fields/kwargs; stream assembled '12 times 3 is 36.' with no reasoning_content/<think>, kwargs
removed, model field = selected model.
