"""Switch / set the local Unsloth Studio voice model used for live voice.

Used when the bound Hermes main model is cloud-hosted (or no local main-model
parallel slot is reachable); the live-voice middle model is leased in Unsloth
Studio from this selection.

Usage:
    python voice_model.py list
    python voice_model.py get
    python voice_model.py set <model-id-or-path> [--variant Q4_K_M] [--ctx 16384]
    python voice_model.py reset

Examples:
    python voice_model.py set LoyalAI/loyal-6gb
    python voice_model.py set mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF --ctx 32768
    python voice_model.py reset      # back to the built-in 4B voice model

The next voice turn / voice-session preload picks up the new model live; no
voice-pipeline restart is needed. The running Unsloth Studio model is shown in
``list`` output, and the main-slot check tells whether the voice LLM is
currently riding the main local model instead of a leased one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import voice_settings as vs  # noqa: E402


def _studio_loaded() -> tuple[bool, list[str]]:
    """Read Studio status if reachable (best-effort; never raises)."""
    try:
        import httpx

        base = os.environ.get("VOICE_LLM_STUDIO_URL", "http://127.0.0.1:8888").rstrip("/")
        key = os.environ.get("HERMES_CUSTOM_UNSLOTH_API_KEY", "").strip()
        if not key:
            try:
                home = Path(os.environ.get("HERMES_HOME") or HERE.parents[2])
                for line in (home / ".env").read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    if line.strip().startswith("HERMES_CUSTOM_UNSLOTH_API_KEY="):
                        key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
            except OSError:
                pass
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with httpx.Client(timeout=httpx.Timeout(2.0, connect=0.8)) as client:
            if client.get(base + "/api/health", headers=headers).status_code != 200:
                return False, []
            st = client.get(base + "/api/inference/status", headers=headers).json() or {}
        loaded = [m for m in (st.get("loaded") or []) if isinstance(m, str)]
        return True, loaded
    except Exception:
        return False, []


def _main_slot_active() -> dict | None:
    try:
        import main_slot

        return main_slot.resolve_target()
    except Exception:
        return None


def cmd_get() -> int:
    cur = vs.current()
    print(f"model:   {cur['model']}")
    print(f"variant: {cur['variant'] or '(auto)'}")
    print(f"ctx:     {cur['ctx']}")
    print(f"source:  {cur['source']}  ({vs.STATE_FILE})")
    return 0


def cmd_list() -> int:
    info = vs.options_info()
    cur = info["current"]
    print(f"Current voice model: {cur['model']}  [{cur['source']}]  variant={cur['variant'] or 'auto'}  ctx={cur['ctx']}")
    for opt in info["options"]:
        mark = "*" if opt["id"] == cur["model"] else " "
        print(f" {mark} {opt['id']}")
    ok, loaded = _studio_loaded()
    if ok:
        print("Studio loaded: " + (", ".join(loaded) if loaded else "(none)"))
    else:
        print("Studio: not reachable")
    target = _main_slot_active()
    if target:
        print(f"Main local model slot active: {target['kind']} {target['model']} — voice LLM uses it; "
              "the selected voice model above is the fallback for cloud main models.")
    else:
        print("Main local model slot: none (cloud main or no local engine) — the selected voice model is used.")
    print("Switch with: python voice_model.py set <id>   (or the model picker in Live Voice)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", help="show selectable models + current selection and Studio status")
    sub.add_parser("get", help="show current selection")
    p_set = sub.add_parser("set", help="switch the voice model")
    p_set.add_argument("model", help="Unsloth Studio model id or local path")
    p_set.add_argument("--variant", default=None, help="GGUF variant (default: let Studio choose)")
    p_set.add_argument("--ctx", type=int, default=None, help="max_seq_length for the load (default keeps current)")
    sub.add_parser("reset", help="remove override; back to env / built-in default")
    args = ap.parse_args()

    if args.cmd in (None, "list"):
        return cmd_list()
    if args.cmd == "get":
        return cmd_get()
    if args.cmd == "set":
        try:
            cur = vs.set_choice(args.model, variant=args.variant, ctx=args.ctx)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"voice model set: {cur['model']}  variant={cur['variant'] or 'auto'}  ctx={cur['ctx']}")
        print("applies on the next voice turn / session preload; cloud-main voice sessions will switch to it.")
        return 0
    if args.cmd == "reset":
        cur = vs.reset()
        print(f"voice model reset to: {cur['model']}  [{cur['source']}]")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
