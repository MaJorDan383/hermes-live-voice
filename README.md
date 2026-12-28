# Hermes Live Voice

Talk to [Hermes Agent](https://github.com/NousResearch/hermes-agent) while it works. Ask for something big, keep talking, and hear when it's done. The voice can run entirely on your Mac, or use OpenAI or Gemini.

[![CI](https://github.com/bielcarpi/hermes-live-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/bielcarpi/hermes-live-voice/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/hermes-live-voice)](https://www.npmjs.com/package/hermes-live-voice)

![A Hermes chat with Live Voice listening and a background task running](assets/live-voice-desktop.jpg)

## Quick start

You need Hermes Agent 1.1.0 or newer (Desktop or the Webapp) and Node.js 20.3 or newer.

```sh
npm install --global hermes-live-voice
hermes-live setup
```

Setup asks which voice you want, installs the plugin, and starts a small gateway in the background. Then, in Hermes:

1. Open **Hermes Market → Plugins** and turn on **Live Voice**.
2. Open a chat, press the ⚡ button next to the message box, and talk.

Say *"Run the tests in the background"*, and then go on with *"While that runs, help me plan the release"*.

Talk over an answer to interrupt it. **Tasks**, above the message box, shows what is running and what came back. Ending voice doesn't stop the work. **Stop** does.

## Pick a voice

| Voice | Setup | You need |
| --- | --- | --- |
| Your Mac | `hermes-live setup --provider local` | Apple Silicon, 12 GB of memory, [uv](https://docs.astral.sh/uv/) |
| OpenAI Realtime | `hermes-live setup --provider openai` | An OpenAI API key |
| Gemini Live | `hermes-live setup --provider gemini` | A Gemini API key |

### On your Mac

Your speech is recognized and the answers are read aloud on your Mac, by models that take about 3 GB to download. Hermes writes the answers with the model you already use, and you hear each sentence as soon as Hermes finishes it.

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

It understands 25 European languages and speaks English, Spanish, French, Italian, Portuguese and Hindi. On Linux and Windows you can [run the speech server yourself](docs/setup.md#linux-windows-or-another-machine).

## Hermes already has live voice

It does, with GPT-Live, Grok, Gemini and ElevenLabs. If a hosted voice is all you need, use that one: there is nothing to install. This project is for when you want:

- **Voice on your own computer.** Hermes's live voices are all hosted.
- **Several tasks at once in view.** Each thing you ask for gets its own progress, result and Stop button, and the list survives a restart of the gateway.
- **Voice in your own app.** The [browser client](docs/ui-integration.md) that the button uses is in the package.

## Good to know

- Voice turns are saved in the Hermes chat you started from.
- Tasks run one at a time unless you [change that](docs/background-tasks.md#one-at-a-time).
- A task that needs your approval is stopped. Voice never approves anything.
- If Hermes restarts, running tasks are lost, and the list says so.
- The gateway listens only on your computer. To use it over a network, read [Security](docs/security.md) first.

## If something doesn't work

```sh
hermes-live doctor
```

It checks each part and prints how to fix what it finds. If that doesn't help, [open an issue](https://github.com/bielcarpi/hermes-live-voice/issues/new/choose).

To update, install the package again, run `hermes-live upgrade`, and restart Hermes.

## More

[Setup and settings](docs/setup.md) · [Background tasks](docs/background-tasks.md) · [Security](docs/security.md) · [Architecture](docs/architecture.md) · [Voice in your own app](docs/ui-integration.md) · [Client protocol](docs/client-protocol.md) · [Contributing](CONTRIBUTING.md)

[MIT license](LICENSE). A community project, not made by Nous Research.
