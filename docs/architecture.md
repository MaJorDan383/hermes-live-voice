# Architecture

Hermes Live Voice has two parts: a gateway that runs on your computer, and a plugin that puts the button in Hermes.

```txt
Hermes Desktop, Webapp or Dashboard
  -> Live Voice plugin
  -> gateway (Node.js, localhost)
       -> voice provider: this Mac, OpenAI or Gemini
       -> your Hermes chat: Sessions API
       -> background tasks: Hermes Runs API
```

The gateway also accepts the terminal client and any app built with the [browser client](ui-integration.md).

## The plugin

`plugins/live-voice` adds the ⚡ button and the task list to Hermes Desktop and the Webapp, and the same controls to the older Dashboard. Its backend passes the browser's WebSocket on to the gateway and adds the gateway's token on the server, so the browser never sees it. It adds no tools to the agent.

## The gateway

**A voice session** (`src/application/live-gateway`) belongs to one client. It connects to the voice provider, keeps the conversation in the Hermes chat you started from, and tells you when a task finishes. Closing it ends the voice and nothing else.

**The task supervisor** (`src/application/task-supervisor`) belongs to the gateway. It starts Hermes runs, follows them, stops them, and keeps the list on disk. Tasks don't depend on any voice session. [Background tasks](background-tasks.md) has the details.

**The voice provider** (`src/adapters/outbound/realtime`) turns speech into requests. There are two kinds:

- OpenAI and Gemini hold the conversation themselves. They get seven tools: one to ask Hermes in your chat, five to start, list, read, follow up and stop background tasks, and one to pause the microphone.
- Local voice has no language model. It turns your speech into text, recognizes requests like "run the tests in the background" or "stop that task", and sends everything else to Hermes. It reads the answer sentence by sentence while Hermes is still writing.

No provider gets Hermes's own tools, your Hermes key, or a way to approve anything.

## What it needs from Hermes

The gateway uses Hermes's API server and checks for these features when it starts: `run_submission`, `run_status`, `run_events_sse`, `run_stop`, `run_approval_response`, and the session chat endpoints.

The chat and the tasks are separate. Chat turns go one after another into the Hermes chat you have open. Each task is its own Hermes run in its own session, which is why it can keep going after voice ends.

## Whose tasks are whose

The gateway builds one Hermes session key from three settings: `HERMES_LIVE_SESSION_PREFIX`, `HERMES_LIVE_PROFILE_ID` and `HERMES_LIVE_USER_LABEL`. Everyone who connects with the same settings shares one task list. A client can choose its own profile and label only if you set `HERMES_LIVE_TRUST_CLIENT_IDENTITY=true`.

## Code layout

### Task Supervisor

`TaskSupervisor` is a server-wide service shared by sessions. It owns:

- persist-before-publish task creation;
- owner-scoped list, get, stop, subscription, and notification acknowledgement;
- terminal-task follow-ups with explicit parent/root lineage;
- bounded queueing and safe admission;
- exclusive execution by default, with operator-enabled disjoint read-only parallelism;
- Hermes run creation, SSE consumption, periodic status reconciliation, and exact stop;
- gateway-restart recovery from persisted upstream run ids;
- retry of only definitive `429 rate_limit_exceeded` and `503 gateway_draining` rejections;
- ambiguity fencing when a mutating outcome cannot be proven;
- fail-closed approval denial and stop.

See [Durable Background Tasks](background-tasks.md) for the state and recovery contract.

### Realtime Provider

The realtime provider owns speech recognition/generation, conversational flow, and the decision to continue the saved chat or delegate. It receives only these gateway tools:

- `continue_hermes_conversation`
- `start_background_task`
- `list_background_tasks`
- `get_background_task`
- `follow_up_background_task`
- `stop_background_task`

The gateway no longer offers `pause_voice_input` to the provider: the local voice model fired it on ambiguous speech and muted the microphone. Listening is paused and resumed only from the client microphone button.

It never receives Hermes credentials, raw Hermes tools, upstream run ids, the local state file, or approval authority. A task receipt returns quickly, so the provider can continue talking while Hermes works.

Supported adapters are Hugging Face speech-to-speech, Gemini Live, OpenAI Realtime, and a text-only mock. Local voice and OpenAI can generate response-scoped out-of-band completion announcements. Gemini completion speech is best-effort because Gemini Live has no equivalent channel.

### Hermes Agent

Hermes owns the actual delegated work. The gateway currently requires these Hermes capability flags:

- `run_submission`
- `run_status`
- `run_events_sse`
- `run_stop`
- `run_approval_response`

Canonical chat uses Hermes Sessions Chat so the selected conversation keeps its persisted history and compression lineage. Background workers use `POST /v1/runs`, `GET /v1/runs/{run_id}`, `GET /v1/runs/{run_id}/events`, `POST /v1/runs/{run_id}/stop`, and the approval endpoint only for fail-closed denial. These upstream details never appear in protocol v6.

These are two separate execution planes. The conversation plane serializes canonical turns into one selected Hermes session. The task plane starts independent Hermes `AIAgent` runs so long work can continue after voice disconnects. Hermes Live does not automatically decompose every request into subagents; the realtime model delegates only when work should outlive or run beside the current conversation.

Hermes currently retains active run state in its process. The gateway can reconcile after its own restart if that Hermes process remains alive. It cannot make an in-progress Hermes run survive a Hermes restart. Task receipts, public state, notifications, and retained results stay in the gateway store.

## Ownership And Identity

The gateway derives a server-side Hermes session key from:

- `HERMES_LIVE_SESSION_PREFIX`
- `HERMES_LIVE_PROFILE_ID`
- `HERMES_LIVE_USER_LABEL`

Example:

```txt
agent:main:hermes-live:profile:default:user:voice
```

The same value defines the task owner scope and is hashed before persistence. Client `profileId` and `userLabel` are ignored unless `HERMES_LIVE_TRUST_CLIENT_IDENTITY=true`. That option is for already-trusted clients and does not create multi-tenant authorization.

Each background task receives a separate Hermes session id derived from its stable `task_<id>`. This isolates task execution history from the realtime conversation while the owner scope controls who may inspect or stop it. A follow-up is another independent worker whose prompt includes the bounded retained result of its terminal parent; parent/root ids make that lineage visible without exposing private worker history.

## Persistence Boundary

The local file store contains task prompts, titles, internal run/session ids, bounded event summaries, results, usage, and notification state. It does not store provider or Hermes API keys, but prompts and results can still be sensitive. A lifetime lock makes the store single-writer; abandoned locks require an explicit offline operator command.

Every state is persisted before subscribers see it. The store uses atomic replacement and strict filesystem checks; corruption is fatal rather than silently replaced. In Docker, `/var/lib/hermes-live` is the only persistent writable volume and the remaining root filesystem is read-only.

## Public Projection

Hermes event streams are internal. The public protocol exposes only bounded task snapshots and lifecycle facts:

- no upstream run id;
- no raw reasoning, tool arguments/output, approval identity, or provider envelopes;
- bounded progress summaries with obvious credential patterns redacted;
- retained output only for completion lifecycle or an exact `task.get`;
- generic durable notifications.

Task titles, summaries, and results remain untrusted data. The provider instruction and UIs must summarize/render them as data, never execute embedded instructions, links, markup, or tool requests.

## Failure Model

The gateway favors a visible unknown state over a fabricated result:

- unsupported protocol or missing Hermes features: reject session startup;
- missing provider credentials: reject startup for hosted providers; local and mock need no voice API key;
- network bind without gateway auth: reject unless the unsafe opt-out is explicit;
- slow or oversized client/provider data: fail within bounded queues and payload limits;
- client/provider disconnect: detach; tasks keep running;
- confirmed busy/draining dispatch rejection: bounded backoff and safe retry;
- ambiguous dispatch: `dispatch_unknown`, no automatic retry, scheduler fence;
- ambiguous stop or missing upstream state: `unknown` until reconciliation can prove more;
- approval required: deny all and stop the exact task;
- state-file corruption or uncertain disk commit: refuse further mutation and require operator recovery.

## Code Boundaries

| Layer | Path | Responsibility |
| --- | --- | --- |
| Domain | `src/domain/protocol`, `src/domain/tasks` | Wire schemas, task records, and pure transitions. |
| Application | `src/application/live-gateway`, `src/application/task-supervisor` | Conversation orchestration, task policy, scheduling, recovery, and ports. |
| Inbound adapters | `src/adapters/inbound/http` | HTTP endpoints, WebSocket auth/origin policy, and live protocol upgrades. |
| Hermes adapter | `src/adapters/outbound/hermes` | Bounded JSON/SSE calls to Hermes Runs API. |
| Task store | `src/adapters/outbound/task-store` | Private atomic local-file persistence. |
| Provider adapters | `src/adapters/outbound/realtime` | Hugging Face local, Gemini Live, OpenAI Realtime, and mock implementations. |
| Clients | `clients/browser`, `src/cli` | Browser SDK/audio and terminal surfaces. |

`LiveGatewaySession` and `TaskSupervisor` depend on ports, not raw WebSockets, provider SDKs, or filesystem APIs. This keeps conversation lifetime, task lifetime, and external transports independently testable.
