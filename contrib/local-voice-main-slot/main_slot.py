"""Route the voice-to-voice LLM to a parallel slot of the main local model.

When the Hermes chat bound to the live-voice session is using a local model —
Unsloth Studio, Strata, or Hermes' own managed llama.cpp runtime — the voice
middle model should ride an extra parallel decode slot of that already-resident
model instead of leasing/unloading a separate voice model.

The gateway publishes the focused Hermes session id to the bridge web-tools
server (``state/focused_session.json``). This module resolves that session's
main model through the Hermes API and checks which local engine currently
serves it. ``resolve_target()`` returns:

    {"kind": "unsloth"|"strata"|"hermes", "origin": "http://...",
     "model": "<model id>", "key": "<bearer>"}

or ``None`` when the main model is not a reachable local model (cloud main,
or the local engine isn't serving that model right now) — in that case the
voice lease proxy keeps using the leased small voice model.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import threading
import time
from pathlib import Path

import httpx

log = logging.getLogger("main_slot")
log.setLevel(logging.INFO)

BRIDGE = Path(__file__).resolve().parent
FOCUS_FILE = BRIDGE / "state" / "focused_session.json"
_HERMES_HOME = Path(os.environ.get("HERMES_HOME") or (
    Path.home() / "AppData" / "Local" / "hermes" if os.name == "nt"
    else Path.home() / ".hermes"))
_HERMES_BASE = "http://127.0.0.1:8642"  # overridden from config.env below
STUDIO_BASE = os.environ.get("VOICE_LLM_STUDIO_URL", "http://127.0.0.1:8888").rstrip("/")
OWN_STUDIO_MODEL = os.environ.get(
    "VOICE_LLM_STUDIO_MODEL",
    "mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF",
)
CACHE_TTL_S = 2.0
_LOCK = threading.Lock()
_CACHE: dict = {"at": 0.0, "value": None, "why": "startup"}
_LAST_STATE: list = [None]
_CONFIG_CACHE: dict = {"mtime": None, "value": {}}
_CONFIG_LOCK = threading.Lock()
_STUDIO_CACHE: dict = {"at": 0.0, "value": None}
_STUDIO_LOCK = threading.Lock()
_STUDIO_SNAPSHOT_TTL_S = 4.0

PROVIDER_PREFIXES = ("unsloth/", "strata/", "llamacpp/", "llama.cpp/", "llama-cpp/", "hermes/")


# --------------------------------------------------------------------------
# config / env helpers
# --------------------------------------------------------------------------
def _read_kv_file(path: Path) -> dict:
    out: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k.startswith("export "):
                k = k[7:].strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                try:
                    v = json.loads(v) if v[0] == '"' else v[1:-1]
                except Exception:
                    v = v[1:-1]
            out[k] = v
    except OSError:
        pass
    return out


_CONFIG_ENV = _read_kv_file(_HERMES_HOME / "hermes-live" / "config.env")
_HERMES_BASE = (_CONFIG_ENV.get("HERMES_BASE_URL") or _HERMES_BASE).rstrip("/")


def _env_value(name: str) -> str:
    val = (os.environ.get(name) or "").strip()
    if val:
        return val
    if name in _CONFIG_ENV and _CONFIG_ENV[name]:
        return _CONFIG_ENV[name]
    dotenv = _read_kv_file(_HERMES_HOME / ".env")
    return (dotenv.get(name) or "").strip()


def _hermes_key() -> str:
    key = _env_value("HERMES_AGENT_API_SERVER_KEY")
    if key:
        return key
    # fall back to config.yaml api_server.extra.key
    try:
        import yaml

        cfg = yaml.safe_load((_HERMES_HOME / "config.yaml").read_text(encoding="utf-8")) or {}
        extra = ((cfg.get("api_server") or {}).get("extra") or {})
        return str(extra.get("key") or "")
    except Exception:
        return ""


def _hermes_config() -> dict:
    """Parsed config.yaml, cached until its mtime/size changes (avoids re-parsing
    YAML on every 2 s voice request while keeping config switches visible)."""
    path = _HERMES_HOME / "config.yaml"
    try:
        st = path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    with _CONFIG_LOCK:
        if _CONFIG_CACHE["mtime"] == stamp:
            return _CONFIG_CACHE["value"] or {}
        try:
            import yaml

            value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001
            log.debug("main slot: could not read config.yaml: %s", exc)
            value = {}
        _CONFIG_CACHE["mtime"] = stamp
        _CONFIG_CACHE["value"] = value if isinstance(value, dict) else {}
        return _CONFIG_CACHE["value"]


# --------------------------------------------------------------------------
# model / server helpers
# --------------------------------------------------------------------------
def _norm_model(model: str) -> str:
    m = str(model or "").strip().lower()
    for prefix in PROVIDER_PREFIXES:
        if m.startswith(prefix):
            return m[len(prefix):]
    if m.endswith(".gguf"):
        m = m[:-5]
    return m


def _same_model(a: str, b: str) -> bool:
    na, nb = _norm_model(a), _norm_model(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    # tolerate trailing quant/path decorations on either side
    return na.endswith("/" + nb) or nb.endswith("/" + na)


def _origin_from_base(base: str) -> str:
    b = (base or "").strip().rstrip("/")
    if b.endswith("/v1"):
        b = b[:-3]
    return b


def _provider_models(prov: dict) -> list[str]:
    models = prov.get("models")
    out: list[str] = []
    if isinstance(models, list):
        for m in models:
            if isinstance(m, str):
                out.append(m)
            elif isinstance(m, dict):
                for k in ("id", "model", "name"):
                    if isinstance(m.get(k), str):
                        out.append(m[k])
                        break
    for k in ("model", "default_model"):
        if isinstance(prov.get(k), str):
            out.append(prov[k])
    return out


def focused_session_id() -> str | None:
    try:
        data = json.loads(FOCUS_FILE.read_text(encoding="utf-8"))
        sid = data.get("sessionId") if isinstance(data, dict) else None
        return sid if isinstance(sid, str) and sid.strip() else None
    except Exception:
        return None


def _session_model(session_id: str) -> tuple[str | None, str]:
    """(model string, source description) for the focused Hermes session."""
    key = _hermes_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with httpx.Client(timeout=httpx.Timeout(2.5, connect=1.0)) as client:
            r = client.get(f"{_HERMES_BASE}/api/sessions/{session_id}", headers=headers)
            if r.status_code != 200:
                # some builds expose the model on the list row; last resort only
                return None, f"session HTTP {r.status_code}"
            data = r.json()
        session = data.get("session") if isinstance(data, dict) else None
        if isinstance(session, dict) and isinstance(session.get("model"), str):
            return session["model"], "hermes session"
    except Exception as exc:  # noqa: BLE001
        return None, f"session fetch failed: {exc}"
    return None, "no model on session"


def _healthy(origin: str, headers: dict | None = None) -> bool:
    try:
        with httpx.Client(timeout=httpx.Timeout(1.8, connect=0.8)) as client:
            r = client.get(origin + "/health", headers=headers or {})
            return r.status_code == 200
    except Exception:
        return False


def _studio_snapshot() -> tuple[str, list[str]]:
    """Studio API key + currently loaded/active model ids, cached briefly.

    Cloud-main sessions resolve every couple of seconds; without this cache each
    resolve paid Studio /api/health + /api/inference/status (~100 ms) just to
    discover the cloud model has no local slot.
    """
    now = time.monotonic()
    with _STUDIO_LOCK:
        cached = _STUDIO_CACHE["value"]
        if cached is not None and (now - _STUDIO_CACHE["at"]) < _STUDIO_SNAPSHOT_TTL_S:
            return cached
    key = _env_value("HERMES_CUSTOM_UNSLOTH_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    candidates: list[str] = []
    try:
        with httpx.Client(timeout=httpx.Timeout(2.5, connect=1.0)) as client:
            h = client.get(STUDIO_BASE + "/api/health", headers=headers)
            if h.status_code == 200 and (h.json() or {}).get("status") == "healthy":
                st = client.get(STUDIO_BASE + "/api/inference/status", headers=headers).json() or {}
                for m in st.get("loaded") or []:
                    if isinstance(m, str) and m not in candidates:
                        candidates.append(m)
                active = st.get("active_model")
                if isinstance(active, str) and active and active not in candidates:
                    candidates.append(active)
    except Exception:
        candidates = []
    value = (key, candidates)
    with _STUDIO_LOCK:
        _STUDIO_CACHE.update(at=now, value=value)
    return value


def _resolve_unsloth(session_model: str) -> dict | None:
    """Main model resident in Unsloth Studio (Studio already runs --parallel)."""
    key, candidates = _studio_snapshot()
    for cand in candidates:
        if _same_model(session_model, cand):
            return {
                "kind": "unsloth",
                "origin": STUDIO_BASE,
                "model": cand,
                "key": key,
            }
    return None


def _resolve_strata(session_model: str) -> dict | None:
    providers = (_hermes_config().get("providers") or {})
    prov = providers.get("strata")
    if not isinstance(prov, dict):
        return None
    models = _provider_models(prov)
    if not any(_same_model(session_model, m) for m in models):
        return None
    base = str(prov.get("base_url") or "http://127.0.0.1:8080/v1")
    origin = _origin_from_base(base)
    key = _env_value(str(prov.get("key_env") or "STRATA_API_KEY"))
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with httpx.Client(timeout=httpx.Timeout(1.8, connect=0.8)) as client:
            r = client.get(origin + "/v1/models", headers=headers)
            if r.status_code != 200:
                return None
    except Exception:
        return None
    matched = next((m for m in models if _same_model(session_model, m)), session_model)
    # Use the provider's exact model id (Strata rejects renamed/stripped ids).
    return {"kind": "strata", "origin": origin, "model": matched, "key": key}


def _resolve_hermes_local(session_model: str) -> dict | None:
    """Hermes' managed llama.cpp router (provider alias llamacpp/llama.cpp)."""
    state_path = _HERMES_HOME / "runtimes" / "llamacpp" / "server.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    base = str(state.get("base_url") or "")
    if not base:
        return None
    origin = _origin_from_base(base)
    key = str(state.get("api_key") or "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with httpx.Client(timeout=httpx.Timeout(1.8, connect=0.8)) as client:
            r = client.get(origin + "/v1/models", headers=headers)
            if r.status_code != 200:
                return None
            data = r.json() or {}
    except Exception:
        return None
    ids = [str(m.get("id")) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
    matched = next((i for i in ids if _same_model(session_model, i)), None)
    if not matched:
        return None
    return {"kind": "hermes", "origin": origin, "model": matched, "key": key}


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def _resolve_now() -> tuple[dict | None, str]:
    sid = focused_session_id()
    if not sid:
        return None, "no focused Hermes session"
    model, why = _session_model(sid)
    if not model:
        return None, why
    for fn in (_resolve_unsloth, _resolve_strata, _resolve_hermes_local):
        try:
            target = fn(model)
        except Exception as exc:  # noqa: BLE001
            log.debug("main slot: %s check failed: %s", fn.__name__, exc)
            target = None
        if target:
            return target, f"main local model {model} served by {target['kind']}"
    return None, f"main model {model!r} not a reachable local engine"


def resolve_target(force: bool = False) -> dict | None:
    """Cached (2 s) target for routing the voice LLM to a main-model slot."""
    now = time.time()
    with _LOCK:
        if not force and (now - _CACHE["at"]) < CACHE_TTL_S:
            return _CACHE["value"]
        try:
            target, why = _resolve_now()
        except Exception as exc:  # noqa: BLE001 - never break the voice proxy
            target, why = None, f"resolver error: {exc}"
        _CACHE.update(at=now, value=target, why=why)
        state = (target.get("kind"), target.get("model")) if target else None
        if state != _LAST_STATE[0]:
            _LAST_STATE[0] = state
            if target:
                log.info("main slot: voice LLM -> %s parallel slot of %s at %s",
                         target["kind"], target["model"], target["origin"])
            else:
                log.info("main slot: %s — using the leased voice model", why)
        return target


def describe() -> dict:
    target = resolve_target()
    return {
        "active": bool(target),
        "target": ({k: ("<redacted>" if k == "key" else v) for k, v in target.items()} if target else None),
        "why": _CACHE["why"],
        "focused_session": focused_session_id(),
    }


if __name__ == "__main__":
    print(json.dumps(describe(), indent=2))
