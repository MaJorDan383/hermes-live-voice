"""Persisted choice of the local Unsloth Studio voice model.

Used when the bound Hermes main model is cloud-hosted (or no local main slot
is reachable) and the live-voice middle model must be leased in Unsloth Studio.

The selection lives in ``bridge/state/voice_model.json`` so it can be changed
at runtime (CLI ``voice_model.py``, bridge/web-tools ``/voice_model`` endpoint,
or the Live Voice desktop model picker) without editing env files or
restarting the voice pipeline.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

BRIDGE = Path(__file__).resolve().parent
STATE_FILE = BRIDGE / "state" / "voice_model.json"
_LOCK = threading.Lock()

DEFAULT_MODEL = os.environ.get(
    "VOICE_LLM_STUDIO_MODEL",
    "mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF",
)
DEFAULT_VARIANT = os.environ.get("VOICE_LLM_STUDIO_VARIANT", "Q4_K_M")
DEFAULT_CTX = int(os.environ.get("VOICE_LLM_STUDIO_CTX", "16384"))
MODEL_MAX_CHARS = 512
CTX_MIN, CTX_MAX = 1024, 1_048_576


def _read_state() -> dict:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _clean_model(value) -> str:
    if not isinstance(value, str):
        return ""
    model = value.strip().replace("\r", "").replace("\n", "")
    return model[:MODEL_MAX_CHARS]


def _clean_variant(value) -> str:
    if not isinstance(value, str):
        return ""
    variant = value.strip().replace("\r", "").replace("\n", "")
    return variant[:40]


def _clean_ctx(value) -> int:
    try:
        ctx = int(value)
    except (TypeError, ValueError):
        return DEFAULT_CTX
    return max(CTX_MIN, min(CTX_MAX, ctx))


def current() -> dict:
    """Current voice model selection (override file > env > built-in default)."""
    data = _read_state()
    model = _clean_model(data.get("model"))
    source = "override"
    if not model:
        model = _clean_model(os.environ.get("VOICE_LLM_STUDIO_MODEL")) or _clean_model(DEFAULT_MODEL)
        source = "env" if os.environ.get("VOICE_LLM_STUDIO_MODEL") else "default"
    if "variant" in data:
        variant = _clean_variant(data.get("variant"))  # explicit "" means Studio auto-pick
    else:
        variant = _clean_variant(os.environ.get("VOICE_LLM_STUDIO_VARIANT", DEFAULT_VARIANT))
    ctx = _clean_ctx(data.get("ctx") if data.get("ctx") is not None else DEFAULT_CTX)
    return {"model": model, "variant": variant, "ctx": ctx, "source": source}


def set_choice(model: str, variant: str | None = None, ctx: int | None = None) -> dict:
    """Persist a new voice model choice. Returns the resulting current dict.

    ``variant=None`` stores an empty variant so Studio picks the model's own
    default quantization instead of reusing another model's Q4_K_M label.
    """
    cleaned = _clean_model(model)
    if not cleaned:
        raise ValueError("model must be a non-empty model id or path")
    with _LOCK:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": cleaned,
            "variant": _clean_variant(variant) if variant is not None else "",
            "ctx": _clean_ctx(ctx if ctx is not None else current()["ctx"]),
            "updatedAt": time.time(),
        }
        tmp = STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(STATE_FILE)
    return current()


def reset() -> dict:
    """Remove the override (back to env / built-in default)."""
    with _LOCK:
        try:
            STATE_FILE.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
    return current()


def _provider_models() -> list[str]:
    """Models from Hermes config.yaml providers.unsloth (model, models[])."""
    out: list[str] = []
    try:
        import yaml

        home = Path(os.environ.get("HERMES_HOME") or (BRIDGE.parents[2]))
        cfg = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}
        prov = ((cfg.get("providers") or {}).get("unsloth") or {})
        models = prov.get("models")
        if isinstance(models, dict):
            out.extend(str(k) for k in models.keys())
        elif isinstance(models, list):
            for m in models:
                if isinstance(m, str):
                    out.append(m)
                elif isinstance(m, dict):
                    for key in ("id", "model", "name"):
                        if isinstance(m.get(key), str):
                            out.append(m[key])
                            break
        if isinstance(prov.get("model"), str):
            out.append(prov["model"])
    except Exception:
        pass
    return out


def options_info() -> dict:
    """Current selection + selectable model ids/formatted options for a picker."""
    cur = current()
    ids: list[str] = []
    for m in [cur["model"], *_provider_models(), _clean_model(os.environ.get("VOICE_LLM_STUDIO_MODEL")), _clean_model(DEFAULT_MODEL)]:
        if m and m not in ids:
            ids.append(m)
    options = []
    for model_id in ids:
        short = model_id.split("/")[-1] if "/" in model_id else model_id
        options.append({"id": model_id, "label": short, "raw": model_id})
    return {"current": cur, "options": options, "state_file": str(STATE_FILE)}


if __name__ == "__main__":
    print(json.dumps(current(), indent=2))
