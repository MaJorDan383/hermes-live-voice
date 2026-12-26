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
    origin = str(data.get("origin") or "").strip().rstrip("/")
    return {"model": model, "variant": variant, "ctx": ctx, "origin": origin, "source": source}


def set_choice(model: str, variant: str | None = None, ctx: int | None = None,
               origin: str | None = None) -> dict:
    """Persist a new voice model choice. Returns the resulting current dict.

    ``variant=None`` stores an empty variant so Studio picks the model's own
    default quantization instead of reusing another model's Q4_K_M label.
    ``origin`` pins the OpenAI-compatible server serving ``model`` (picker
    selection from a detected server); without it the model is assumed to live
    in Unsloth Studio.
    """
    cleaned = _clean_model(model)
    if not cleaned:
        raise ValueError("model must be a non-empty model id or path")
    origin_clean = (origin or "").strip().rstrip("/")
    if origin_clean and not re.match(r"^https?://[^\s/]+", origin_clean):
        raise ValueError("origin must be an http(s) URL")
    with _LOCK:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": cleaned,
            "variant": _clean_variant(variant) if variant is not None else "",
            "ctx": _clean_ctx(ctx if ctx is not None else current()["ctx"]),
            "origin": origin_clean or None,
            "updatedAt": time.time(),
        }
        tmp = STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(STATE_FILE)
        # a new selection may point at a server the last probe did not see
        _DISC_CACHE.update(at=0.0)
        _DISC_ACTIVE_CACHE.update(at=0.0)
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


def _is_main_model(model_id: str, main_model: str | None) -> bool:
    """True when a picker option IS the local model currently serving the main chat.

    Such an entry is not a voice-model choice (the voice LLM already rides that
    model's parallel slot), so it must not appear in the picker list.
    """
    if not main_model:
        return False
    try:
        import main_slot

        return bool(main_slot._same_model(model_id, main_model))
    except Exception:
        return str(model_id or "").strip().lower() == str(main_model).strip().lower()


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
        # Generic OpenAI-compatible servers still get a section: a model served
        # by LM Studio/Ollama/vLLM/llama-server is usable even when it is not in
        # the Unsloth catalogue.
        try:
            for server in discover_openai_compatible_servers():
                for mid in server.get("models", []):
                    if any(o["id"] == mid for o in catalog):
                        continue
                    catalog.append({
                        "id": mid,
                        "label": f"{mid} ({_server_label(server)})",
                        "raw": mid,
                        "resident": True,
                        "engine": "openai-compat",
                        "origin": server["origin"],
                    })
                if cur["model"] in server.get("models", []):
                    cur = {**cur, "engine": "openai-compat", "origin": server["origin"]}
        except Exception:
            pass
        # The model serving the main chat locally is not a voice-model choice:
        # the voice LLM already rides its parallel slot, so drop it from the list.
        main_model = _effective_info(cur).get("model") if _effective_info(cur).get("mode") == "main-slot" else None
        catalog = [o for o in catalog if not _is_main_model(o["id"], main_model)]
        if cur["model"] not in [o["id"] for o in catalog]:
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
    # Generic OpenAI-compatible servers (LM Studio, Ollama, vLLM, llama-server
    # started by hand, ...) detected on this machine: their advertised models
    # become picker options grouped with an engine label.
    try:
        for server in discover_openai_compatible_servers():
            for mid in server.get("models", []):
                if mid in ids:
                    continue
                ids.append(mid)
                options.append({
                    "id": mid,
                    "label": f"{mid} ({_server_label(server)})",
                    "raw": mid,
                    "resident": True,
                    "engine": "openai-compat",
                    "origin": server["origin"],
                })
            if cur["model"] in server.get("models", []) and not any(
                o["id"] == cur["model"] and o.get("engine") == "openai-compat" for o in options
            ):
                cur = {**cur, "engine": "openai-compat", "origin": server["origin"]}
    except Exception:
        pass
    # Same rule as the catalogue branch: the local model serving the main chat
    # is not a voice-model choice (voice rides its parallel slot).
    effective = _effective_info(cur)
    main_model = effective.get("model") if effective.get("mode") == "main-slot" else None
    options = [o for o in options if not _is_main_model(o["id"], main_model)]
    return {"current": cur, "options": options, "state_file": str(STATE_FILE),
            "source": "computed", "effective": _effective_info(cur)}


def _server_label(server: dict) -> str:
    origin = server.get("origin", "")
    port = origin.rsplit(":", 1)[-1]
    for label, known_port in _KNOWN_LOCAL_PORTS:
        if str(known_port) == port:
            return label
    return origin.replace("http://", "")



# --------------------------------------------------------------------------
# generic OpenAI-compatible endpoints (auto-detected running servers)
# --------------------------------------------------------------------------
_OPENAI_COMPAT_ENV = "VOICE_LLM_OPENAI_ENDPOINTS"  # "http://host:port[/v1]|model@url|..."
_DISC_CACHE: dict = {"at": 0.0, "servers": []}
_DISC_LOCK = threading.Lock()
_DISC_ACTIVE_CACHE: dict = {"at": 0.0, "origins": []}   # origins that answered; others are re-probed after _DISC_ACTIVE_TTL_S
_DISC_ACTIVE_TTL_S = 15.0
_DISC_TTL_S = 10.0

_KNOWN_LOCAL_PORTS = (
    ("llama.cpp", 8080), ("strata", 8080), ("vllm", 8000), ("sglang", 30000),
    ("ollama", 11434), ("lmstudio", 1234), ("llama-server", 18435),
)


def _env_endpoints() -> list[dict]:
    """Explicit endpoints from VOICE_LLM_OPENAI_ENDPOINTS.

    Format: comma-separated entries. Each entry is
      - "http://127.0.0.1:8000/v1"                (discover models via /models)
      - "http://127.0.0.1:8000/v1@MyModel"        (fixed model id)
      - "http://127.0.0.1:8000/v1|sk-secret"      (bearer key)
    """
    raw = (os.environ.get(_OPENAI_COMPAT_ENV) or "").strip()
    if not raw:
        return []
    out: list[dict] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        key = ""
        if "|" in part:
            part, key = part.split("|", 1)
            part, key = part.strip(), key.strip()
        model = ""
        if "@" in part:
            part, model = part.split("@", 1)
            part, model = part.strip(), model.strip()
        if not part.startswith("http"):
            continue
        base = part.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        out.append({"kind": "openai-compat", "origin": base[:-3], "base": base,
                    "key": key, "fixed_model": model})
    return out


def _probe_openai_models(base: str, key: str, timeout: float = 0.7) -> list[str]:
    req = urllib.request.Request(base + "/models")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        return [m.get("id") for m in (data.get("data") or [])
                if isinstance(m, dict) and isinstance(m.get("id"), str) and m.get("id")]
    except Exception:
        return []


def _probe_batch(jobs: list[tuple[str, str, str, str]]) -> list[dict]:
    """jobs: (origin, base, key, fixed_model) — probed in parallel, negatives cached."""
    if threading.active_count() > 4:
        # already racing; sequential is fine and keeps the stack depth small
        out = []
        for origin, base, key, fixed in jobs:
            ids = ([fixed] if fixed else _probe_openai_models(base, key))
            if ids:
                out.append({"kind": "openai-compat", "origin": origin, "base": base,
                            "key": key, "fixed_model": fixed, "models": ids})
        return out
    import concurrent.futures
    results: dict[str, list[str]] = {}

    def one(job):
        origin, base, key, fixed = job
        return origin, ([fixed] if fixed else _probe_openai_models(base, key))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for origin, ids in pool.map(one, jobs):
            results[origin] = ids
    out = []
    for origin, base, key, fixed in jobs:
        ids = results.get(origin, [])
        if ids:
            out.append({"kind": "openai-compat", "origin": origin, "base": base,
                        "key": key, "fixed_model": fixed, "models": ids})
    return out


def discover_openai_compatible_servers(force: bool = False) -> list[dict]:
    """Running OpenAI-compatible servers we can use as the voice LLM.

    Detection order: explicit VOICE_LLM_OPENAI_ENDPOINTS entries, then the
    well-known local ports. Each server must answer GET /v1/models; the model
    ids it advertises become picker options. Cached briefly.
    """
    now = time.monotonic()
    with _DISC_LOCK:
        if not force and _DISC_CACHE["at"] and (now - _DISC_CACHE["at"]) < _DISC_TTL_S:
            return list(_DISC_CACHE["servers"])
        active_at, active = _DISC_ACTIVE_CACHE["at"], set(_DISC_ACTIVE_CACHE["origins"])
    cur = current()
    pinned_origin = str(cur.get("origin") or "").strip().rstrip("/")
    pinned_model = str(cur.get("model") or "").strip()
    jobs: list[tuple[str, str, str, str]] = []
    for ep in _env_endpoints():
        jobs.append((ep["origin"], ep["base"], ep["key"], ep["fixed_model"]))
    if pinned_origin and pinned_origin not in {j[0] for j in jobs}:
        # A pinned server can be on any port the known list does not cover.
        jobs.append((pinned_origin, pinned_origin + "/v1",
                     _key_for_origin(pinned_origin), ""))
    for _label, port in _KNOWN_LOCAL_PORTS:
        origin = f"http://127.0.0.1:{port}"
        if origin in {j[0] for j in jobs}:
            continue
        jobs.append((origin, origin + "/v1", "", ""))
    # Only re-probe servers that answered before, plus the pinned origin, until
    # the full-probe window expires; then every known port is checked again.
    last_full = _DISC_ACTIVE_CACHE["at"]
    probed_all = True
    if not force and last_full and (now - last_full) < _DISC_ACTIVE_TTL_S:
        jobs = [j for j in jobs if j[0] in active or j[0] == pinned_origin]
        probed_all = False
    found = _probe_batch(jobs)
    with _DISC_LOCK:
        # pinned origin missing from a fresh probe: keep serving the pinned
        # model so a briefly-busy server does not vanish from the picker.
        if pinned_origin and pinned_model and all(srv["origin"] != pinned_origin for srv in found):
            found.append({"kind": "openai-compat", "origin": pinned_origin,
                          "base": pinned_origin + "/v1",
                          "key": _key_for_origin(pinned_origin),
                          "fixed_model": "", "models": [pinned_model]})
        _DISC_CACHE.update(at=now, servers=found)
        _DISC_ACTIVE_CACHE.update(origins=[srv["origin"] for srv in found])
        if probed_all:
            _DISC_ACTIVE_CACHE.update(at=now)
    return list(found)


def _key_for_origin(origin: str) -> str:
    """Bearer key an explicit VOICE_LLM_OPENAI_ENDPOINTS entry carries for ``origin``."""
    want = origin.strip().rstrip("/")
    for ep in _env_endpoints():
        if ep.get("origin", "").rstrip("/") == want:
            return ep.get("key") or ""
    return ""


def openai_server_for(model_id: str) -> dict | None:
    """The server serving this model id: the pinned origin from the picker
    selection first, then a fresh discovery probe."""
    pinned = str(current().get("origin") or "").strip().rstrip("/")
    if pinned and model_id:
        return {"kind": "openai-compat", "origin": pinned, "base": pinned + "/v1",
                "key": _key_for_origin(pinned), "fixed_model": "", "models": [model_id]}
    # Cached discovery (10 s TTL, 15 s full re-probe): this runs on the voice
    # turn hot path, so it must not probe every known port per request.
    for server in discover_openai_compatible_servers():
        if model_id in server.get("models", []):
            return server
    return None


if __name__ == "__main__":
    print(json.dumps(current(), indent=2))
