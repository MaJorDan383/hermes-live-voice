# Engagement while the main model works (hermes-live-voice v2.0.0)

## What this does

While Hermes is still working (the `continue_hermes_conversation` tool is pending), the voice adapter now
speaks short engagement lines instead of leaving the user with silence:

- On the call, the adapter says: **"Let me check on that for you."**
- If the result has not arrived 8 seconds later, it re-arms and says: **"Still working on it — just a moment."**
  (repeats every 8 seconds until the answer arrives)
- When the main model result arrives, the engagement timer is cleared and the result is scheduled normally.
  Because the adapter's response queue is FIFO and serial, the result is **never** spoken while engagement is
  playing — it queues behind it and plays after, with a clean handoff.

No transcript pollution, no routed tool semantics changes: engagement is an ordinary exact-speech
(`kind: "conversation"`) response.

## Files changed

- `dist/adapters/outbound/realtime/huggingface-realtime.adapter.js` (installed v2.0.0 dist)
  - new field: `engagementTimer`
  - `armEngagementTimer()` / `clearEngagementTimer()`
  - `flush()` priority: queued engagement replies are drained before a pending reply's sentences
  - `emitSyntheticToolCall` → `continue_hermes_conversation` arms the timer after the ack
  - `readAnswer` clears the timer when the answer arrives
  - `sendToolResponse` clears the timer when the main model result is delivered
  - `reset()` / `abandonReply()` clear the timer

## Reapplying after an upgrade

The published package is dist-only. Save the diff against the pristine 2.0.0 tarball and reapply after
`npm update` / reinstall:

```sh
npm pack hermes-live-voice@2.0.0
tar xzf hermes-live-voice-2.0.0.tgz
# copy the patched adapter from the installed location, then:
patch -p3 -i patches/engagement-while-waiting.patch \
  package/dist/adapters/outbound/realtime/huggingface-realtime.adapter.js
```

`patches/engagement-while-waiting.patch` is a `git diff --no-index` against the pristine tarball file; it
reproduces the installed patched file exactly (verified with `patch --dry-run` and a clean apply + byte compare).

The patch now includes the corrected flush ordering plus four safety fixes: no nag stacking, timer cleared on any routed tool call and on answer start/finish, and timer armed only after the ack reply object exists.

## Notes

- The fork repo is source-based (v1.4.1 lineage); this change targets the published v2.0.0 dist. The patch is
  committed here so it survives reinstalls and is visible to maintainers.
- Behavior verified in a harness with a fake WebSocket: ack → engagement → result ordering, 8s re-arm, timer
  clear on result, timer clear on reset.