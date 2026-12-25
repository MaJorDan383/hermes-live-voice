#!/bin/sh
# Unix equivalent of start_voice_stack.ps1: run the local live-voice stack
# detached, so it survives the calling terminal.
#
# Usage: ./start_voice_stack.sh
# Env:   HERMES_HOME (default ~/.hermes)
set -eu

HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
BRIDGE="$HERMES_HOME/hermes-live/local-voice/bridge"
VENV="$HERMES_HOME/hermes-live/local-voice/.venv/bin/python"
[ -x "$VENV" ] || VENV="$HERMES_HOME/hermes-live/local-voice/.venv/Scripts/python"

if command -v setsid >/dev/null 2>&1; then
    exec setsid "$VENV" -u "$BRIDGE/spawn_voice_stack.py" </dev/null &
else
    nohup "$VENV" -u "$BRIDGE/spawn_voice_stack.py" </dev/null >/dev/null 2>&1 &
fi
