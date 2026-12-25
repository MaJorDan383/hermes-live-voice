"""Lease-style life-cycle for the voice LLM: Qwen3.5-4B, hosted by Unsloth.

The small voice model is only needed while a live-voice conversation is active.
This module warms it on first use. When Unsloth Studio hosts the model, its idle
unload is left entirely to Studio's own idle auto-unload setting — the lease
never calls Studio's unload on an idle timer. The direct llama-server fallback
keeps its own idle stop.

Two hosts are supported, picked by ``VOICE_LLM_BACKEND``:

  ``unsloth`` (default) — Unsloth Studio (http://127.0.0.1:8888) owns the model:
      * first request loads the voice model (default
        ``mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF``
        Q4_K_M; ``VOICE_LLM_STUDIO_MODEL``/``VOICE_LLM_STUDIO_VARIANT``
        override) by sending a minimal ``/v1/chat/completions`` request naming
        it, so Studio's Model auto-switch loads it with API provenance
        (``user_initiated=False``; not the UI-pinned ``/api/inference/load``
        route). The unsloth-lifecycle plugin chip (which reads Studio's status)
        shows it as loaded and can unload it;
      * chat calls are proxied to Studio's OpenAI-compatible server;
      * a realtime session opening (``session.update``) preloads the model in the
        background so the cold load overlaps the caller's first utterance;
      * **idle unload stays Studio's job.** The lease never calls
        ``POST /api/inference/unload`` on its own idle timer, so Studio's own
        idle auto-unload setting (``openai_api_auto_unload_idle_seconds`` /
        Model auto-switch) is not overridden. A lease load is an API load, so
        Studio frees it after its configured idle TTL (``auto_unload_api_only``
        spares only models a user loaded from the Studio UI); the lease simply
        loads the model again on demand if Studio has already freed it.
      Studio is started headless (``unsloth studio --api-only``, via the
      unsloth-lifecycle plugin's launcher, honouring ``STUDIO_HOME``) when it is
      not running.
      If Studio cannot serve the model, the lease falls back to the direct
      llama-server below so the voice still answers.

  ``llama`` — the direct path: llama.cpp llama-server (Unsloth's build) as a
      child of this process on 127.0.0.1:18435, started on first request and
      stopped after the idle window. Not visible to the Unsloth Studio chip.

  * Pipeline LLM calls go to the proxy on 127.0.0.1:18436 in both cases.
  * Every request (and every streamed chunk) refreshes `last_used`;
    ``VOICE_LLM_IDLE_SECONDS`` (default 180) stops only the direct llama-server
    fallback. Studio-hosted models follow Studio's own idle auto-unload.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import pathlib
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

import main_slot
import think_filter
import voice_settings

log = logging.getLogger("llm_lease")

HERMES_HOME = pathlib.Path(os.environ.get(
    "HERMES_HOME",
    str(pathlib.Path.home() / "AppData" / "Local" / "hermes" if os.name == "nt"
        else pathlib.Path.home() / ".hermes")))
BACKEND = os.environ.get("VOICE_LLM_BACKEND", "unsloth").strip().lower()
_VARIANTLESS_OK: set[str] = set()

USE_STUDIO = BACKEND in ("unsloth", "studio")

# -- direct llama-server -----------------------------------------------------
def _llama_exe() -> pathlib.Path:
    """Unsloth's llama.cpp build. ``$VOICE_LLAMA_EXE`` wins; otherwise any
    ``llama-server*`` under ``~/.unsloth/llama.cpp/build`` -- discovered by
    glob, preferring the exact ``llama-server[.exe]`` names."""
    env = os.environ.get("VOICE_LLAMA_EXE")
    if env:
        return pathlib.Path(env)
    root = pathlib.Path.home() / ".unsloth" / "llama.cpp"
    found = sorted((root / "build").glob("**/llama-server*"))
    for preferred in ("llama-server.exe", "llama-server"):
        for cand in found:
            if cand.name == preferred:
                return cand
    if found:
        return found[0]
    return root / "build" / "bin" / "Release" / "llama-server.exe"


LLAMA_EXE = _llama_exe()
LLAMA_GGUF = pathlib.Path(os.environ.get(
    "VOICE_LLAMA_GGUF",
    str(HERMES_HOME / "hermes-live/local-voice/models/Qwen3.5-4B-Q4_K_M.gguf")))
LLAMA_PORT = int(os.environ.get("VOICE_LLM_LLAMA_PORT", "18435"))
ALIAS = os.environ.get("VOICE_LLM_MODEL", "qwen3.5-4b")
UPSTREAM = f"http://127.0.0.1:{LLAMA_PORT}"

# -- Unsloth Studio ----------------------------------------------------------
STUDIO_BASE = os.environ.get("VOICE_LLM_STUDIO_URL", "http://127.0.0.1:8888").rstrip("/")
STUDIO_MODEL = os.environ.get(
    "VOICE_LLM_STUDIO_MODEL",
    "mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF")
STUDIO_VARIANT = os.environ.get("VOICE_LLM_STUDIO_VARIANT", "Q4_K_M")
STUDIO_CTX = int(os.environ.get("VOICE_LLM_STUDIO_CTX", "16384"))
STUDIO_KEY_ENV = os.environ.get("VOICE_LLM_STUDIO_KEY_ENV", "HERMES_CUSTOM_UNSLOTH_API_KEY")
LAUNCH_MODULE = HERMES_HOME / "plugins/unsloth-lifecycle/unsloth_launch.py"
STUDIO_READY_S = float(os.environ.get("VOICE_LLM_STUDIO_READY_S", "90"))

PROXY_PORT = int(os.environ.get("VOICE_LLM_PROXY_PORT", "18436"))
IDLE_SECONDS = float(os.environ.get("VOICE_LLM_IDLE_SECONDS", "180"))
# Applies ONLY to the direct llama-server fallback. A Studio-hosted voice model
# follows Unsloth Studio's own idle auto-unload setting; this module never
# overrides that with a second timer.
# Put Studio's previous model back after an explicit voice-lease unload? Off by
# default: with the voice model unloaded by Studio, restoring the other model
# only means the next call has to swap it out again (~10 s cold load).
# VOICE_LLM_RESTORE_PREVIOUS=1 re-enables the restore path.
RESTORE_PREVIOUS = os.environ.get("VOICE_LLM_RESTORE_PREVIOUS", "0").strip().lower() in ("1", "true", "yes", "on")
LOG_DIR = pathlib.Path(os.environ.get(
    "HERMES_LIVE_VOICE_TMP",
    str(HERMES_HOME / "cache/scratch/voice_bridge")))


_KEY_CACHE: dict = {"path": "", "mtime": 0.0, "key": ""}


def _studio_key() -> str:
    """Studio API key: the env var wins, else $HERMES_HOME/.env (re-read when it
    changes — no serve restart needed after rotating the key)."""
    val = os.environ.get(STUDIO_KEY_ENV, "").strip()
    if val:
        return val
    try:
        p = HERMES_HOME / ".env"
        mtime = p.stat().st_mtime
        if _KEY_CACHE["path"] == str(p) and _KEY_CACHE["mtime"] == mtime:
            return _KEY_CACHE["key"]
        key = ""
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith(f"{STUDIO_KEY_ENV}="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
        _KEY_CACHE.update(path=str(p), mtime=mtime, key=key)
        return key
    except OSError:
        return ""


class LlmLease:
    """Direct llama-server lease (the ``llama`` backend / Studio fallback)."""

    def __init__(self, alias: str | None = None) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.last_used = 0.0
        # Requests carry whatever --model_name run_serve passed (the Studio model id
        # when the backend is unsloth), so the fallback server advertises the same name.
        self._alias = alias or ALIAS
        self._preload_guard = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    def _health(self) -> bool:
        try:
            r = httpx.get(f"{UPSTREAM}/health", timeout=1.0)
            return r.status_code == 200
        except Exception:
            return False

    def ensure(self, wait_s: float = 60.0) -> bool:
        """Start llama-server if it is not up; wait until it answers /health."""
        with self._lock:
            if self._health():
                self.last_used = time.time()
                return True
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            logf = open(LOG_DIR / "llama-server.log", "ab")
            cmd = [str(LLAMA_EXE), "-m", str(LLAMA_GGUF), "-a", self._alias,
                   "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
                   "-c", "16384", "-fa", "on", "-ngl", "99", "--jinja",
                   "--reasoning-budget", "0", "-np", "1"]
            log.info("llm lease: starting llama-server for %s", self._alias)
            self._proc = subprocess.Popen(cmd, cwd=str(LLAMA_EXE.parent),
                                          stdin=subprocess.DEVNULL,
                                          stdout=logf, stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            deadline = time.time() + wait_s
            while time.time() < deadline:
                if self._health():
                    self.last_used = time.time()
                    log.info("llm lease: llama-server is up (pid %s)", self._proc.pid)
                    return True
                if self._proc.poll() is not None:
                    log.error("llm lease: llama-server exited during startup")
                    self._proc = None
                    return False
                time.sleep(0.3)
            log.error("llm lease: llama-server did not become healthy in %.0fs", wait_s)
            return False

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                log.info("llm lease: stopping llama-server (idle %.0fs)", IDLE_SECONDS)
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
            self._proc = None

    def active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def record(self) -> None:
        self.last_used = time.time()

    def _idle_unload(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and \
                    self.last_used and (time.time() - self.last_used) > IDLE_SECONDS:
                log.info("llm lease: idle for %.0fs — unloading",
                         time.time() - self.last_used)
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=10)
                except Exception:
                    self._proc.kill()
                self._proc = None
                self.last_used = 0.0

    def watchdog(self) -> None:
        while True:
            time.sleep(5)
            try:
                self._idle_unload()
            except Exception:
                log.exception("llm lease watchdog error")

    # -- preload -----------------------------------------------------------
    def preload(self) -> None:
        """Warm llama-server in the background when a voice session opens."""
        if self._preload_guard.acquire(blocking=False):
            threading.Thread(target=self._preload_run, daemon=True,
                             name="llm-lease-preload").start()

    def _preload_run(self) -> None:
        try:
            self.ensure()
        except Exception:
            log.exception("llm lease preload failed")
        finally:
            self._preload_guard.release()


class StudioLlmLease:
    """Unsloth Studio hosts the voice model, so Studio's status (and the
    unsloth-lifecycle plugin chip) sees it loaded and can unload it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.last_used = 0.0
        self._active = False
        self._direct = LlmLease(alias=voice_settings.current()["model"])
        self._direct_active = False
        self._owned_model: str | None = None
        # Studio's model before a voice load — restored after the idle unload.
        self._previous: tuple[str, str] | None = None
        # Bumped whenever a real call arrives; a background restore checks this
        # and aborts when a new call needs the GPU back.
        self._call_seq = 0
        self._preload_guard = threading.Lock()
        self._compat_origin: str = ""
        self._compat_key: str = ""

    @property
    def _key(self) -> str:
        """Studio API key, re-read from the environment/.env on each use."""
        return _studio_key()

    # -- Studio API helpers ------------------------------------------------
    def _headers(self, json_body: bool = False) -> dict:
        h = {"Accept": "application/json"}
        if json_body:
            h["Content-Type"] = "application/json"
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        return h

    def _get(self, path: str, timeout: float = 3.0) -> dict | None:
        try:
            r = httpx.get(STUDIO_BASE + path, headers=self._headers(), timeout=timeout)
            return r.json() if r.status_code == 200 else None
        except Exception:
            return None

    def _post(self, path: str, body: dict, timeout: float = 30.0):
        try:
            return httpx.post(STUDIO_BASE + path, headers=self._headers(True),
                              content=json.dumps(body), timeout=timeout)
        except Exception as exc:
            log.debug("studio POST %s failed: %s", path, exc)
            return None

    def _health(self) -> bool:
        d = self._get("/api/health", timeout=1.5)
        return isinstance(d, dict) and d.get("status") == "healthy"

    def _status(self) -> dict:
        return self._get("/api/inference/status", timeout=4.0) or {}

    def _loaded(self) -> tuple[list, list]:
        st = self._status()
        loaded = [m for m in (st.get("loaded") or []) if isinstance(m, str)]
        loading = [m for m in (st.get("loading") or []) if isinstance(m, str)]
        return loaded, loading

    # -- Studio start ------------------------------------------------------
    def _ensure_studio(self) -> bool:
        """Studio must be running: start it headless via the unsloth-lifecycle launcher."""
        if self._health():
            return True
        port = 8888
        try:
            from urllib.parse import urlparse
            u = urlparse(STUDIO_BASE)
            port = u.port or 8888
        except Exception:
            pass
        try:
            spec = importlib.util.spec_from_file_location("unsloth_launch_shared", LAUNCH_MODULE)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            candidates = [os.environ.get("STUDIO_HOME", "").strip(),
                          str(pathlib.Path.home() / ".unsloth" / "studio")]
            home = next((pathlib.Path(c) for c in candidates
                         if c and (pathlib.Path(c) / "unsloth_studio").is_dir()), None)
            if home is None:
                log.error("llm lease: Unsloth Studio not found (looked in %s)",
                          "; ".join(c for c in candidates if c))
                return False
            ok, err = mod.spawn_server(home, port)
            if ok:
                log.info("llm lease: starting Unsloth Studio (--api-only) on :%d", port)
            else:
                log.error("llm lease: could not start Unsloth Studio: %s", err)
                return False
        except Exception as exc:
            log.error("llm lease: Unsloth Studio launcher unavailable: %s", exc)
            return False
        deadline = time.time() + 90
        while time.time() < deadline:
            time.sleep(1.0)
            if self._health():
                log.info("llm lease: Unsloth Studio is up on %s", STUDIO_BASE)
                return True
        log.error("llm lease: Unsloth Studio did not become healthy in 90s")
        return False

    # -- lifecycle ---------------------------------------------------------
    def _api_load(self, model: str, variant: str) -> tuple[int | None, str]:
        """Load through Studio's OpenAI auto-switch: an API load, not a UI pin.

        Studio's ``/api/inference/load`` (the dashboard/direct load route) records
        every load as user-initiated (UI provenance). With ``auto_unload_api_only``
        on (this box's setting: "only unload models loaded by the API"), Studio's
        idle auto-unload spares UI-loaded models — so that route would pin the
        voice model out of Studio's idle unload and the live-voice stack would
        have to unload it itself. A minimal ``/v1/chat/completions`` request naming
        the model instead goes through Studio's Model auto-switch path, which
        loads with ``user_initiated=False`` — the API provenance Studio frees
        after its own ``auto_unload_idle_seconds`` TTL.

        Newer Studio builds reject the ``":variant"`` suffix with 404 "not
        downloaded" even when the base model is cached: when the suffixed target
        is refused, the bare model id is tried once and remembered.

        Returns ``(status_code | None, detail)``; ``None`` means no response.
        """
        if variant and model not in _VARIANTLESS_OK:
            targets = [f"{model}:{variant}", model]
        else:
            targets = [model]
        last: tuple[int | None, str] = (None, "no response")
        for target in targets:
            payload = {
                "model": target,
                "messages": [{"role": "user", "content": "warm up"}],
                "max_tokens": 1,
                "stream": False,
            }
            r = self._post("/v1/chat/completions", payload, timeout=120.0)
            if r is None:
                return None, "no response"
            detail = (f"HTTP {r.status_code}: {r.text[:200]}"
                      if r.status_code >= 300 else f"HTTP {r.status_code}")
            if 200 <= r.status_code < 300:
                if variant and target == model and len(targets) > 1:
                    _VARIANTLESS_OK.add(model)
                return r.status_code, detail
            last = (r.status_code, detail)
            # Only the suffix rejection (400/404/422) is worth a bare-id retry.
            if target == model or r.status_code not in (400, 404, 422):
                break
        return last

    def _release_owned_model(self, why: str) -> None:
        """Unload the Studio model this lease loaded (when the selection changes)."""
        target = self._owned_model
        if not target:
            return
        log.info("llm lease: unloading %s from Unsloth Studio (%s)", target, why)
        r = self._post("/api/inference/unload", {"model_path": target}, timeout=60.0)
        if r is None or not (200 <= r.status_code < 300):
            log.warning("llm lease: Studio unload returned %s",
                        f"HTTP {r.status_code}" if r is not None else "no response")
        self._owned_model = None
        self._active = False
        self.last_used = 0.0

    def ensure(self, wait_s: float = STUDIO_READY_S) -> bool:
        self._call_seq += 1  # a real request is here: abort any background restore
        with self._lock:
            sel = voice_settings.current()
            model, variant = sel["model"], sel["variant"]
            # A generic OpenAI-compatible server (LM Studio, Ollama, vLLM, a
            # hand-started llama-server, ...) already serves this model: nothing
            # to load or own, the proxy forwards to it directly.
            try:
                server = voice_settings.openai_server_for(model)
            except Exception:
                server = None
            if server is not None:
                if self._active:
                    # The voice model is served elsewhere now: give back the
                    # Studio slot this lease held.
                    self._unload_locked("voice model is now served by an OpenAI-compatible server")
                if self._direct_active:
                    # ... and release a llama-server fallback lease, if any.
                    self._direct.stop()
                    self._direct_active = False
                self._active = False
                self._owned_model = None
                self.last_used = time.time()
                self._compat_origin = server["origin"]
                self._compat_key = server.get("key") or ""
                return True
            self._compat_origin = ""
            self._compat_key = ""
            if self._direct._alias != model:
                if self._direct_active:
                    self._direct.stop()
                    self._direct_active = False
                self._direct = LlmLease(alias=model)
            # Fast path: a request moments after the one that just used our
            # lease-owned model skips the per-request Studio health/status
            # round-trips (the model is still resident and owned by us).
            if (
                self._active
                and self._owned_model == model
                and self.last_used
                and (time.time() - self.last_used) < 1.5
            ):
                self.last_used = time.time()
                return True
            if not self._health() and not self._ensure_studio():
                return self._fallback(wait_s)
            loaded, loading = self._loaded()
            if self._owned_model and self._owned_model != model and self._owned_model in loaded:
                log.info("llm lease: voice model selection changed (%s -> %s); releasing the old slot",
                         self._owned_model, model)
                self._release_owned_model("voice model selection changed")
                loaded, loading = self._loaded()
            if model in loaded:
                # Already resident — our own lease-owned load, or the user loaded it in
                # Studio themselves. Don't take ownership: a lease load is an API load,
                # and Studio's own idle auto-unload frees it after its configured TTL.
                self.last_used = time.time()
                if self._active:
                    self._owned_model = model
                return True
            if model not in loading:
                # Remember what Studio held for an explicit unload's restore path
                # (the voice model takes the single resident slot).
                st = self._status()
                prev = next((m for m in (st.get("loaded") or [])
                             if isinstance(m, str) and m != model), "")
                if prev and RESTORE_PREVIOUS:
                    prev_variant = ""
                    if st.get("model_identifier") == prev or st.get("active_model") == prev:
                        prev_variant = str(st.get("gguf_variant") or "")
                    self._previous = (prev, prev_variant)
                    log.info("llm lease: %s is resident; it will be restored after the call", prev)
                else:
                    self._previous = None
                log.info("llm lease: loading %s (%s) in Unsloth Studio via API auto-switch",
                         model, variant or "auto")
                code, detail = self._api_load(model, variant)
                if code is None or not (200 <= code < 300):
                    if code in (409, 423, 429, 503):
                        # Studio is busy (another load/chat in flight): wait it out
                        # instead of starting a competing llama-server on the same GPU.
                        log.info("llm lease: Studio is busy (%s) — waiting for it", detail)
                    else:
                        log.error("llm lease: Studio refused the API load (%s) — falling back to llama-server", detail)
                        return self._fallback(wait_s)
                else:
                    # Studio's own idle auto-unload frees this API-loaded model
                    self._active = True
                    self._owned_model = model
            deadline = time.time() + wait_s
            idle = 0
            replace = 0
            while time.time() < deadline:
                loaded, loading = self._loaded()
                if model in loaded:
                    self._active = True
                    self._owned_model = model
                    self.last_used = time.time()
                    log.info("llm lease: %s is loaded in Unsloth Studio", model)
                    return True
                # Studio finished holding some other model (a raced restore, or the
                # user loaded one while we waited): ask again now that the GPU is free.
                if loaded and model not in loading:
                    replace += 1
                    if replace >= 3:
                        log.info("llm lease: Studio holds %s — requesting the voice model again", loaded[0])
                        code2, detail2 = self._api_load(model, variant)
                        if code2 is not None and 200 <= code2 < 300:
                            self._active = True
                            self._owned_model = model
                        else:
                            log.warning("llm lease: Studio API load retry failed (%s)", detail2)
                        replace = 0
                else:
                    replace = 0
                idle = idle + 1 if (not loading and not loaded) else 0
                if idle >= 6:
                    log.error("llm lease: Studio accepted the load but %s never became resident", model)
                    return self._fallback(wait_s)
                time.sleep(1.5)
            log.error("llm lease: %s did not become resident in %.0fs", model, wait_s)
            # Studio is healthy but busy/unsure: a fallback llama-server would fight it
            # for VRAM, so fail this request (proxy answers 503) rather than spawn one.
            return False

    def _fallback(self, wait_s: float) -> bool:
        log.warning("llm lease: falling back to the direct llama-server lease")
        self._direct_active = self._direct.ensure(wait_s=min(wait_s, 60.0))
        return self._direct_active

    def stop(self) -> None:
        with self._lock:
            self._unload_locked("stop requested")

    def _unload_locked(self, why: str, restore: bool = False) -> None:
        if self._active:
            target = self._owned_model or voice_settings.current()["model"]
            log.info("llm lease: unloading %s from Unsloth Studio (%s)", target, why)
            r = self._post("/api/inference/unload", {"model_path": target}, timeout=60.0)
            if r is None or not (200 <= r.status_code < 300):
                log.warning("llm lease: Studio unload returned %s",
                            f"HTTP {r.status_code}" if r is not None else "no response")
            self._owned_model = None
            self._active = False
            self.last_used = 0.0
            prev, self._previous = self._previous, None
            if restore and prev and RESTORE_PREVIOUS:
                self._start_restore(prev)
        if self._direct_active:
            self._direct.stop()
            self._direct_active = False

    # -- restore Studio's previous model after the call --------------------
    def _start_restore(self, prev: tuple[str, str]) -> None:
        log.info("llm lease: restoring Studio's previous model %s", prev[0])
        threading.Thread(target=self._restore_run, args=(prev,), daemon=True,
                         name="llm-lease-restore").start()

    def _restore_run(self, prev: tuple[str, str]) -> None:
        model, variant = prev
        try:
            # The lock keeps a new ensure() from loading the voice model mid-restore;
            # ensure() bumps _call_seq before taking the lock, so a call arriving
            # meanwhile aborts this restore at the next poll (≤1.5 s).
            with self._lock:
                seq = self._call_seq
                held = [m for m in (self._status().get("loaded") or [])
                        if isinstance(m, str)]
                if held:
                    log.info("llm lease: Studio already holds %s — not restoring %s", held[0], model)
                    return
                body: dict = {"model_path": model, "use_saved_settings": True}
                if variant:
                    body["gguf_variant"] = variant
                r = self._post("/api/inference/load", body, timeout=120.0)
                if r is None or not (200 <= r.status_code < 300):
                    log.warning("llm lease: restore of %s refused (%s)", model,
                                f"HTTP {r.status_code}" if r is not None else "no response")
                    return
                deadline = time.time() + 180
                while time.time() < deadline:
                    if self._call_seq != seq:
                        log.info("llm lease: restore of %s cancelled — a new voice request arrived", model)
                        return
                    st = self._status()
                    if model in [m for m in (st.get("loaded") or []) if isinstance(m, str)]:
                        log.info("llm lease: restored %s in Unsloth Studio", model)
                        return
                    time.sleep(1.5)
                log.warning("llm lease: restore of %s did not finish within 180s", model)
        except Exception:
            log.exception("llm lease: restore failed")

    def record(self) -> None:
        self.last_used = time.time()

    # -- preload -----------------------------------------------------------
    def preload(self) -> None:
        """Warm a separate voice model only when no local main slot exists.

        The session-update hook already avoids this call for a resolved local
        main engine; this second guard covers races and any future caller.
        """
        try:
            import main_slot
            if main_slot.resolve_target(force=True):
                log.info("llm lease preload skipped: local main engine has a parallel slot")
                return
        except Exception:
            pass
        if self._preload_guard.acquire(blocking=False):
            threading.Thread(target=self._preload_run, daemon=True,
                             name="llm-lease-preload").start()

    def _preload_run(self) -> None:
        try:
            self.ensure()
        except Exception:
            log.exception("llm lease preload failed")
        finally:
            self._preload_guard.release()

    # -- watchdog ----------------------------------------------------------
    def watchdog(self) -> None:
        """Stop only our direct llama-server fallback when idle.

        The Studio-hosted voice model is deliberately left alone: Unsloth
        Studio's own idle auto-unload setting decides when it frees an
        API-loaded model, and this lease never overrides it by calling
        ``/api/inference/unload`` on its own timer. When a later request finds
        Studio has already freed the model, ensure() loads it again.
        """
        while True:
            time.sleep(5)
            try:
                with self._lock:
                    if not self.last_used or (time.time() - self.last_used) <= IDLE_SECONDS:
                        continue
                    if self._direct_active:
                        self._direct.stop()
                        self._direct_active = False
                        self.last_used = 0.0
            except Exception:
                log.exception("llm lease watchdog error")


if USE_STUDIO:
    LEASE = StudioLlmLease()
    UPSTREAM_FOR_PROXY = STUDIO_BASE
else:
    LEASE = LlmLease()
    UPSTREAM_FOR_PROXY = UPSTREAM


def preload() -> None:
    """Warm the voice LLM as a realtime session opens (``session.update`` hook)."""
    try:
        LEASE.preload()
    except Exception:
        log.exception("llm lease preload failed")


def _retarget_body(body: bytes | None, model: str) -> bytes | None:
    """Point a chat request at the main local model's id (proxy owns routing)."""
    if not body or not model:
        return body
    try:
        data = json.loads(body)
        if isinstance(data, dict):
            data["model"] = model
            return json.dumps(data).encode("utf-8")
    except Exception:
        pass
    return body


def _ensure_non_system_turn(body: bytes | None) -> bytes | None:
    """Studio rejects a chat request whose messages are system-only.

    The HF pipeline asks the voice model to read a task-status sentence with a
    single system message (``response.create`` with ``conversation: none`` and
    no input items); llama-server tolerated it, Studio answers 400 "At least one
    non-system message is required". Add a minimal user turn so the spoken task
    notification is generated instead of the failure fallback.
    """
    if not body:
        return body
    try:
        data = json.loads(body)
    except Exception:
        return body
    msgs = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(msgs, list) or not msgs:
        return body
    if any(isinstance(m, dict) and m.get("role") != "system" for m in msgs):
        return body
    msgs.append({"role": "user", "content": "Go ahead and say it now."})
    log.info("llm lease proxy: system-only chat request — added a user turn")
    return json.dumps(data).encode("utf-8")


def _allow_model_reasoning(body: bytes | None) -> bytes | None:
    """Drop the pipeline's enable_thinking=false override so models reason with
    their own Unsloth/Studio custom settings. The reasoning output is filtered
    out of the response instead of being disabled at the request."""
    if not body:
        return body
    try:
        data = json.loads(body)
    except Exception:
        return body
    if not isinstance(data, dict):
        return body
    changed = False
    def _is_false(value) -> bool:
        return value is False or (isinstance(value, str) and value.strip().lower() in ("false", "0", "no", "off"))

    ctk = data.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if "enable_thinking" in ctk and _is_false(ctk.get("enable_thinking")):
            ctk.pop("enable_thinking", None)
            changed = True
        if not ctk:
            data.pop("chat_template_kwargs", None)
            changed = True
    if "enable_thinking" in data and _is_false(data.get("enable_thinking")):
        data.pop("enable_thinking", None)
        changed = True
    return json.dumps(data).encode("utf-8") if changed else body


def _sanitize_completion_response(raw: bytes) -> bytes:
    """Remove reasoning fields / inline <think> blocks from a non-streamed reply."""
    try:
        data = json.loads(raw)
    except Exception:
        return raw
    if not isinstance(data, dict):
        return raw
    changed = False
    for choice in data.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if isinstance(msg, dict):
            if think_filter.strip_reasoning_fields(msg):
                changed = True
            content = msg.get("content")
            if isinstance(content, str):
                filtered = think_filter.strip_thinking(content)
                if filtered != content:
                    msg["content"] = filtered
                    changed = True
    return json.dumps(data, ensure_ascii=False).encode("utf-8") if changed else raw


class _ChatStreamFilter:
    """Filter SSE chat-completion lines: keep final reply, drop reasoning."""

    def __init__(self) -> None:
        self._stripper = think_filter.ThinkStripper()
        self._meta: dict = {}
        self._done = False

    def _synthetic(self, text: str) -> bytes:
        obj = {
            "id": self._meta.get("id") or "chatcmpl-voice-proxy",
            "object": "chat.completion.chunk",
            "created": self._meta.get("created") or int(time.time()),
            "model": self._meta.get("model") or "",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        }
        return ("data: " + json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

    def _flush_lines(self) -> list[bytes]:
        tail = self._stripper.flush()
        return [self._synthetic(tail), b"\n"] if tail else []

    def process_line(self, line: bytes) -> list[bytes]:
        if self._done:
            return [line]
        stripped = line.strip()
        if not stripped.startswith(b"data:"):
            return [line]
        payload = stripped[5:].strip()
        if payload == b"[DONE]":
            out = self._flush_lines()
            self._done = True
            out.append(line)
            return out
        try:
            obj = json.loads(payload.decode("utf-8"))
        except Exception:
            return [line]
        if not isinstance(obj, dict):
            return [line]
        for key in ("id", "created", "model"):
            if key in obj and key not in self._meta:
                self._meta[key] = obj[key]
            elif key in obj and obj[key]:
                self._meta[key] = obj[key]
        changed = False
        keep = False
        out: list[bytes] = []
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                finish = choice.get("finish_reason")
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    if think_filter.strip_reasoning_fields(delta):
                        changed = True
                    content = delta.get("content")
                    if isinstance(content, str):
                        filtered = self._stripper.feed(content)
                        if filtered != content:
                            changed = True
                            if filtered:
                                delta["content"] = filtered
                            else:
                                delta.pop("content", None)
                    if delta:
                        keep = True
                if finish is not None:
                    # flush any normal-mode tail before the finish marker
                    out.extend(self._flush_lines())
                    keep = True
                if choice.get("logprobs"):
                    keep = True
        if not choices or obj.get("usage"):
            keep = True  # usage-only/usage-bearing chunk
        if not keep:
            return out  # reasoning-only delta: drop this SSE event
        if changed:
            out.append(("data: " + json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        else:
            out.append(line)
        return out

    def flush(self) -> list[bytes]:
        if self._done:
            return []
        out = self._flush_lines()
        self._done = True
        return out


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        log.debug("proxy: " + fmt, *args)

    def _write_chunk(self, chunk: bytes) -> None:
        self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
        self.wfile.flush()

    def _forward(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        is_chat = method == "POST" and self.path.startswith("/v1/chat")
        req_json: dict = {}
        if body:
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    req_json = parsed
            except Exception:
                req_json = {}
        # Prefer a parallel slot of the main local model when the bound Hermes
        # chat is running a local model in Studio / Strata / Hermes llama.cpp.
        target = None
        if is_chat:
            try:
                # Force a fresh resolution at the start of each turn. A stale
                # 2-second cache must never cause a local main model to load a
                # second Unsloth voice model during activation.
                target = main_slot.resolve_target(force=True)
            except Exception as exc:  # noqa: BLE001 - fall back to the leased voice model
                log.debug("main slot resolve failed: %s", exc)
                target = None
        if is_chat and target is None and not LEASE.ensure():
            self.send_error(503, "voice LLM unavailable")
            return
        if is_chat and body:
            body = _ensure_non_system_turn(body)
            if target is not None:
                body = _retarget_body(body, target["model"])
            else:
                # Keep the request model id aligned with the selected model so the
                # upstream (Studio or a generic OpenAI-compatible server) can never
                # fall back to the pipeline's original default model.
                try:
                    body = _retarget_body(body, voice_settings.current()["model"])
                except Exception:
                    pass
            # Let local models use their own reasoning/custom Studio template settings;
            # reasoning is stripped from the response instead of disabled in the request.
            body = _allow_model_reasoning(body)
            try:
                _req = json.loads(body or b"{}")
                req_json = _req if isinstance(_req, dict) else {}
                _tools = req_json.get("tools")
                leased_model = ""
                if target is None and USE_STUDIO:
                    try:
                        leased_model = voice_settings.current()["model"]
                    except Exception:
                        leased_model = ""
                log.info("llm lease proxy: chat request: target=%s messages=%d tools=%s",
                         (target["kind"] + ":" + target["model"]) if target else ("leased-voice-model:" + leased_model if leased_model else "leased-voice-model"),
                         len(req_json.get("messages") or []),
                         [t.get("function", {}).get("name") if isinstance(t, dict) else t for t in (_tools or [])] if isinstance(_tools, list) else _tools)
                _dbg = os.path.join(os.environ.get("HERMES_HOME", ""), "cache", "scratch", "voice_bridge")
                if os.path.isdir(_dbg) and body:
                    with open(os.path.join(_dbg, "last_chat_request.json"), "wb") as _f:
                        _f.write(body)
                    with open(os.path.join(_dbg, "last_chat_meta.json"), "w", encoding="utf-8") as _f:
                        json.dump({"path": self.path, "headers": {k: v for k, v in self.headers.items() if k.lower() in ("content-type",)}}, _f)
            except Exception:
                pass
        if target is None:
            LEASE.record()
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        if target is not None:
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            if target.get("key"):
                headers["Authorization"] = f"Bearer {target['key']}"
            url = target["origin"].rstrip("/") + self.path
        elif getattr(LEASE, "_compat_origin", ""):
            # A detected OpenAI-compatible server owns this voice model.
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            if getattr(LEASE, "_compat_key", ""):
                headers["Authorization"] = f"Bearer {LEASE._compat_key}"
            url = LEASE._compat_origin.rstrip("/") + self.path
        elif USE_STUDIO:
            # The pipeline sends a placeholder bearer; Studio needs its own API key.
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            if getattr(LEASE, "_key", ""):
                headers["Authorization"] = f"Bearer {LEASE._key}"
            url = UPSTREAM_FOR_PROXY + self.path
        else:
            url = UPSTREAM_FOR_PROXY + self.path
        try:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
                with client.stream(method, url, content=body, headers=headers) as r:
                    ctype = (r.headers.get("content-type") or "").lower()
                    filter_sse = is_chat and r.status_code < 400 and "text/event-stream" in ctype
                    filter_json = is_chat and r.status_code < 400 and not filter_sse and "json" in ctype
                    self.send_response(r.status_code)
                    for k, v in r.headers.items():
                        if k.lower() in ("transfer-encoding", "content-length", "connection", "keep-alive"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    err_body = bytearray()
                    if filter_json:
                        raw = bytearray()
                        for chunk in r.iter_bytes():
                            if chunk:
                                if target is None:
                                    LEASE.record()
                                raw.extend(chunk)
                        out = _sanitize_completion_response(bytes(raw))
                        if out:
                            self._write_chunk(out)
                    else:
                        sse_filter = _ChatStreamFilter() if filter_sse else None
                        pending = b""
                        for chunk in r.iter_bytes():
                            if not chunk:
                                continue
                            if target is None:
                                LEASE.record()
                            if r.status_code >= 400 and len(err_body) < 3000:
                                err_body.extend(chunk[:3000 - len(err_body)])
                            if sse_filter is None:
                                self._write_chunk(chunk)
                                continue
                            pending += chunk
                            while b"\n" in pending:
                                raw_line, pending = pending.split(b"\n", 1)
                                line = raw_line.rstrip(b"\r") + b"\n"
                                for out_line in sse_filter.process_line(line):
                                    self._write_chunk(out_line)
                        if sse_filter is not None:
                            if pending:
                                raw_line = pending.rstrip(b"\r")
                                for out_line in sse_filter.process_line(raw_line + b"\n"):
                                    self._write_chunk(out_line)
                            for out_line in sse_filter.flush():
                                self._write_chunk(out_line)
                    if r.status_code >= 400:
                        log.warning("llm lease proxy: upstream %s %s -> HTTP %s: %s | request: %s",
                                    method, self.path, r.status_code,
                                    bytes(err_body).decode("utf-8", "replace")[:1000],
                                    (body or b"")[:3000].decode("utf-8", "replace"))
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
        except httpx.HTTPError as exc:
            log.warning("llm lease proxy: upstream error %s", exc)
            try:
                self.send_error(502, "voice LLM upstream error")
            except Exception:
                pass

    def do_POST(self):
        self._forward("POST")

    def do_GET(self):
        self._forward("GET")


def start_lease_proxy(port: int = PROXY_PORT) -> LlmLease:
    """Start the LLM lease proxy (127.0.0.1:18436) and its watchdog thread."""
    threading.Thread(target=LEASE.watchdog, name="llm-lease-watchdog",
                     daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), _ProxyHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, name="llm-lease-proxy",
                     daemon=True).start()
    if USE_STUDIO:
        log.info("llm lease proxy on http://127.0.0.1:%d/v1 -> %s (backend unsloth; idle "
                 "unload follows Studio's setting; direct-fallback idle %.0fs)",
                 port, UPSTREAM_FOR_PROXY, IDLE_SECONDS)
    else:
        log.info("llm lease proxy on http://127.0.0.1:%d/v1 -> %s (backend llama, idle %.0fs)",
                 port, UPSTREAM_FOR_PROXY, IDLE_SECONDS)
    return LEASE
