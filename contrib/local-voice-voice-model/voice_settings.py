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
import re
import threading
import time
import urllib.request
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
    elif source == "override":
        # A bare override file (model only) must not inherit the default 4B's Q4_K_M label.
        variant = ""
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


_CACHE_FILE = BRIDGE / "state" / "studio_catalog.json"
_INVENTORY_TTL_S = 45.0
_INV_LOCK = threading.Lock()
_INV_CACHE: dict = {"at": 0.0, "models": []}


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or (BRIDGE.parents[2]))


def _studio_key() -> str:
    key = os.environ.get("HERMES_CUSTOM_UNSLOTH_API_KEY", "").strip()
    if key:
        return key
    try:
        for line in (_hermes_home() / ".env").read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*(?:export\s+)?HERMES_CUSTOM_UNSLOTH_API_KEY\s*=\s*(.+)$", line)
            if m:
                return m.group(1).strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def _studio_base() -> str:
    return os.environ.get("VOICE_LLM_STUDIO_URL", "http://127.0.0.1:8888").rstrip("/")


def _studio_local_inventory() -> list:
    """Studio's local model inventory, cached briefly (mirrors the Unsloth plugin).

    A successful (even empty) answer replaces the cache; a failed poll falls back
    to the last good snapshot on disk so an uninstalled-everything inventory does
    not keep resurrecting stale models from memory.
    """
    now = time.monotonic()
    with _INV_LOCK:
        if _INV_CACHE["at"] and (now - _INV_CACHE["at"]) < _INVENTORY_TTL_S:
            return list(_INV_CACHE["models"])
    fetched = False
    models: list = []
    try:
        req = urllib.request.Request(_studio_base() + "/api/models/local",
                                     headers={"Authorization": f"Bearer {_studio_key()}"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        if isinstance(data, dict) and isinstance(data.get("models"), list):
            models = data["models"]
            fetched = True
    except Exception:
        fetched = False
    if fetched:
        with _INV_LOCK:
            _INV_CACHE["at"] = now
            _INV_CACHE["models"] = models
        try:
            _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            _CACHE_FILE.write_text(json.dumps(models, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        return list(models)
    with _INV_LOCK:
        cached = list(_INV_CACHE["models"])
    if cached:
        return cached
    try:
        cached = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
        if isinstance(cached, list):
            return cached
    except Exception:
        pass
    return []


def _chat_filter():
    """Shared chat-model classifier from the unsloth-lifecycle plugin."""
    try:
        import importlib.util
        import sys

        name = "unsloth_live_catalog_filter"
        mod = sys.modules.get(name)
        if mod is None or not hasattr(mod, "is_chat_model"):
            path = _hermes_home() / "plugins" / "unsloth-lifecycle" / "unsloth_catalog.py"
            if not path.is_file():
                return None
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        return getattr(mod, "is_chat_model", None)
    except Exception:
        return None


def _studio_loaded_ids() -> list[str]:
    try:
        req = urllib.request.Request(_studio_base() + "/api/inference/status",
                                     headers={"Authorization": f"Bearer {_studio_key()}"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            st = json.loads(resp.read().decode("utf-8", "replace"))
        ids = [m for m in (st.get("loaded") or []) if isinstance(m, str)]
        active = st.get("active_model")
        if isinstance(active, str) and active and active not in ids:
            ids.append(active)
        return ids
    except Exception:
        return []


def _unsloth_plugin_catalog() -> list[dict]:
    """The Unsloth plugin's own menu catalogue snapshot (updated by the plugin often)."""
    path = _hermes_home() / "cache" / "unsloth-lifecycle" / "catalog.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    out: list[dict] = []
    if isinstance(data, list):
        for entry in data:
            if not isinstance(entry, dict):
                continue
            mid = entry.get("id")
            if not isinstance(mid, str) or not mid.strip():
                continue
            out.append({
                "id": mid,
                "label": str(entry.get("label") or mid),
                "raw": mid,
                "resident": bool(entry.get("resident")),
            })
    return out


def _effective_info(cur: dict) -> dict:
    """What the voice LLM will actually use right now (main-model slot vs leased model)."""
    try:
        import main_slot

        target = main_slot.resolve_target()
        if target:
            return {
                "mode": "main-slot",
                "kind": target.get("kind"),
                "model": target.get("model"),
                "label": "Local (main)",
            }
    except Exception:
        pass
    return {"mode": "voice-model", "model": cur["model"]}


def options_info() -> dict:
    """Current selection + selectable models mirroring the Unsloth plugin's catalogue.

    Primary source is the Unsloth plugin's own snapshot
    (``cache/unsloth-lifecycle/catalog.json``), refreshed whenever that plugin polls.
    If it is absent, fall back to the same two inputs the plugin builds it from:
      1. declared models in Hermes config ``providers.unsloth.models`` (pruned/synced often)
      2. Studio's live local inventory ``/api/models/local`` (new models appear here first)
    both filtered through the shared ``unsloth_catalog.is_chat_model`` classifier.
    """
    cur = current()
    catalog = _unsloth_plugin_catalog()
    if catalog:
        ids = [o["id"] for o in catalog]
        if cur["model"] not in ids:
            catalog.insert(0, {"id": cur["model"], "label": cur["model"].split("/")[-1], "raw": cur["model"], "resident": False})
        return {"current": cur, "options": catalog, "state_file": str(STATE_FILE),
                "source": "unsloth-plugin-catalog", "effective": _effective_info(cur)}
    is_chat = _chat_filter()
    inventory = _studio_local_inventory()
    inv = {e["id"]: e for e in inventory if isinstance(e, dict) and isinstance(e.get("id"), str)}
    live_ids: list[str] = []
    for entry in inventory:
        mid = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(mid, str) or not mid.strip() or mid.lower().startswith("ref:"):
            continue
        if mid in live_ids:
            continue
        if is_chat is None or is_chat(entry, mid):
            live_ids.append(mid)

    def chat_ok(mid: str) -> bool:
        if is_chat is None:
            return True
        return bool(is_chat(inv.get(mid), mid))

    declared = [m for m in _provider_models() if m and chat_ok(m)]
    loaded = _studio_loaded_ids()
    ids: list[str] = []
    for mid in [*declared, *live_ids, *loaded]:
        if mid and mid not in ids and chat_ok(mid):
            ids.append(mid)
    # current selection stays pickable even if the classifier or list changed under it
    if cur["model"] and cur["model"] not in ids:
        ids.insert(0, cur["model"])

    options = []
    for model_id in ids:
        entry = inv.get(model_id) or {}
        label = str(entry.get("display_name") or model_id)
        options.append({"id": model_id, "label": label, "raw": model_id, "resident": model_id in loaded})
    return {"current": cur, "options": options, "state_file": str(STATE_FILE),
            "source": "computed", "effective": _effective_info(cur)}


if __name__ == "__main__":
    print(json.dumps(current(), indent=2))
