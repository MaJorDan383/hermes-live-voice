# Hermes Live Voice

**Talk to [Hermes Agent](https://github.com/NousResearch/hermes-agent) while it works.** Ask for something big, keep talking, and hear when it's done.

[![CI](https://github.com/bielcarpi/hermes-live-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/bielcarpi/hermes-live-voice/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/hermes-live-voice)](https://www.npmjs.com/package/hermes-live-voice)
[![Stars](https://img.shields.io/github/stars/bielcarpi/hermes-live-voice?style=flat)](https://github.com/bielcarpi/hermes-live-voice/stargazers)

![Live Voice in Hermes Desktop, listening while a background task runs](assets/live-voice-desktop.jpg)

Hermes Live Voice can run speech entirely on your own hardware, or use OpenAI or Gemini. Long work goes to Hermes in the background, so the conversation keeps going. When a task finishes, you hear about it and the result is waiting in the task list.

- **Built into Hermes.** One button in Hermes Desktop's own composer, not a separate app.
- **A real conversation.** It listens continuously. Talk over it to interrupt, or pause the microphone.
- **Background tasks.** Delegate by voice, follow progress, and hear when work is done. Tasks and results survive voice disconnects and gateway restarts.
- **Local voice.** Speech recognition and synthesis on Apple Silicon, or on your own speech-to-speech server. OpenAI Realtime and Gemini Live work too.
- **Self-hosted.** One npm package and a private gateway on your machine, with your Hermes and your keys.

## Hermes already has voice. Why this?

Hermes 1.0 ships its own live voice with GPT-Live, Grok, Gemini, and ElevenLabs. If a hosted voice is all you need, start there: there is nothing to install.

Use Hermes Live Voice when you want:

- **Voice that stays on your hardware.** Hermes's built-in live engines are all hosted.
- **A task list, not one chat turn.** Each spoken task gets its own Hermes run, with its own progress, result, and Stop button. The list is saved on disk.
- **Voice in your own app.** The [browser SDK and WebSocket protocol](docs/ui-integration.md) are the same ones the Hermes button uses.

## Quick start

You need Hermes Agent 1.0.4+ (Desktop or the Webapp), Node.js 20+, and an OpenAI API key with Realtime access. For Gemini or local voice, see [Pick a voice](#pick-a-voice).

```sh
npm install --global hermes-live-voice
hermes-live setup
```

Setup asks for your key, installs the Hermes plugin, and starts the gateway.

Open Hermes Desktop (or run `hermes webapp`), go to **Hermes Market → Plugins**, and turn on **Live Voice**. Open a chat, press the **Live Voice** button (⚡, next to Hermes's own voice button) in the composer, and talk. Try:

> Run the tests in the background. While that runs, help me plan the release.

Open **Tasks** above the composer to see progress and results. Ending voice doesn't stop the work; **Stop** does.

## Pick a voice

| Voice | Setup | Needs |
| --- | --- | --- |
| OpenAI Realtime (default) | `hermes-live setup` | `OPENAI_API_KEY` |
| Gemini Live | `hermes-live setup --provider gemini` | `GEMINI_API_KEY` |
| Local | `hermes-live setup --provider local` | Apple Silicon, 12 GB+ memory, [uv](https://docs.astral.sh/uv/) |

Local voice runs [Hugging Face speech-to-speech](https://github.com/huggingface/speech-to-speech) on your Mac, so speech recognition and synthesis need no provider key. The first setup downloads the models; latency depends on free memory. Other platforms can point the gateway at their own speech-to-speech server. See [setup](docs/setup.md#local-voice).

## Local voice stack (fork additions)

This fork adds a fully local voice path — no cloud provider anywhere in the
loop. The gateway (`:8788`) talks to a local speech-to-speech pipeline
(`:8765`), whose TTS goes through an emotion proxy (`:1918`) to ZONOS3-Mini
(`:1919`). Each piece lives in `contrib/`:

The stack runs on Windows, Linux, and macOS. Paths resolve from `$HERMES_HOME`
(default `~/AppData/Local/hermes` on Windows, `~/.hermes` elsewhere), venv
interpreters are probed under both `Scripts/` and `bin/`, and the server
binaries come from `$ZONOS_SERVER` / `$VOICE_LLAMA_EXE` / `$HERMES_LIVE_CLI`
when set. Start it with `start_voice_stack.ps1` (Windows) or
`start_voice_stack.sh` (Linux/macOS) in `contrib/local-voice-zonos-idle-unload/`.

- **LLM lease proxy** (`local-voice-lease-proxy/`, `:18436`) — routes the pipeline's
  Chat Completions calls to Unsloth Studio (auto-switch loads the selected voice
  model as an API model; Studio's own idle auto-unload owns residency) or, when the
  focused Hermes session runs a local main model, to a **main-model parallel slot**
  (`local-voice-main-slot/`) riding an extra decode slot of the already-resident
  model instead of leasing a separate one.
- **Think filter** (`local-voice-think-filter/`) — the voice LLM may reason freely
  under its own Unsloth/Studio settings, but only the final reply is forwarded to
  TTS; `<think>`/harmony-channel reasoning blocks are stripped stream-safely.
- **Voice model picker** (`local-voice-voice-model/`) — when the main model is
  cloud-hosted, the middle model is leased in Unsloth Studio and chosen live from
  the composer strip / CLI / bridge endpoint, no env edit or restart.
- **Voiceprint gate** (`local-voice-voiceprint/`) — ECAPA-TDNN speaker
  verification against an enrolled voiceprint, so the model cannot interrupt
  itself through its own speaker echo while the enrolled user still can barge in.
- **Web tools helper** (`local-voice-web-tools/`, `:1917`) — `web_search` /
  `web_fetch` for the voice gateway, backed by Hermes Agent's own keyless web
  backends instead of the pipeline's external tools.
- **ZONOS idle unload** (`local-voice-zonos-idle-unload/`) — the engine warms on
  real use and stops when no TTS request has touched it for the `zonos3-tts`
  plugin's idle setting, instead of staying hot behind an always-on watchdog.

## How it works

The voice provider handles speech and turn-taking. Hermes owns the conversation, memory, tools, and task execution. A small gateway between them keeps task progress and results on disk.

Good to know:

- Voice runs in Hermes Desktop and the Webapp. On older Hermes releases that still ship `hermes dashboard`, the same controls appear in Dashboard Chat.
- Another plugin in the Hermes catalog is also named `hermes-live`. Only one can be installed at a time; setup stops instead of replacing it.
- Voice attaches to a chat that already has a message. Voice turns are saved to that chat.
- Tasks run one at a time by default.
- If Hermes Agent itself restarts, work in progress is lost. Those tasks show as `unknown` instead of a guessed result.
- Tasks that need approval are stopped, never auto-approved.
- The gateway listens on localhost. Exposing it on a network needs authentication, TLS, and an allowed origin.

More: [Architecture](docs/architecture.md) · [Background tasks](docs/background-tasks.md) · [Security](docs/security.md) · [Browser SDK](docs/ui-integration.md) · [Client protocol](docs/client-protocol.md)

## Troubleshooting

```sh
hermes-live doctor        # diagnose and print the fix
hermes-live launch-check  # check plugin, gateway, provider, and Hermes worker
```

To update, reinstall the package, run `hermes-live upgrade`, and restart Hermes. Your provider settings are kept. [Setup and operations](docs/setup.md) covers services, Docker, remote endpoints, and support bundles.

## Contributing

Bug reports, provider test results, and pull requests are welcome. Start with [contributing](CONTRIBUTING.md) and open an issue before a large change. If Hermes Live Voice is useful to you, a star helps other Hermes users find it.

[MIT](LICENSE). A community project, not affiliated with Nous Research.
