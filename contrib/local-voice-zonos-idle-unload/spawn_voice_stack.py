"""Console-free launcher for the local live-voice stack.

Started by ``start_voice_stack.ps1`` through WMI as ``pythonw.exe`` (a
GUI-subsystem interpreter with no console of its own). Each service is then
created with ``CREATE_NO_WINDOW`` + its own process group and only file
handles for stdio.

Why: the old launcher had WMI create ``cmd.exe /c ...`` children. Those still
shared a hidden console owned by the caller's terminal session; when that
console was torn down Windows sent CTRL_CLOSE to the whole group — every log
ended in ``^C`` / ``forrtl: window-CLOSE`` and the whole voice stack vanished
alongside the terminal tool's console. With no console anywhere in the tree
nothing can send that event.

Re-used pieces are skipped when their port already answers.
"""

from __future__ import annotations

import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time

HERMES_HOME = pathlib.Path(r"C:\Users\MaJor\AppData\Local\hermes")
BRIDGE = HERMES_HOME / "hermes-live" / "local-voice" / "bridge"
LOGS = HERMES_HOME / "cache" / "scratch" / "voice_bridge"
VENV_PY = HERMES_HOME / "hermes-live" / "local-voice" / ".venv" / "Scripts" / "python.exe"
ZONOS = pathlib.Path(r"C:\Users\MaJor\Github\ZONOS3-Mini\servers\ggml\build-cuda\zonos3-server.exe")
MODEL_DIR = HERMES_HOME / "models" / "zonos3-mini"
NODE = pathlib.Path(r"C:\Program Files\nodejs\node.exe")
LIVE_CLI = pathlib.Path(r"C:\Users\MaJor\AppData\Roaming\npm\node_modules\hermes-live-voice\dist\cli.js")
STATE_LOCK = pathlib.Path.home() / ".hermes" / "hermes-live" / "tasks-v1.json.lock"
LAUNCHER_LOG = LOGS / "stack_launcher.log"
WEB_TOOLS_PORT = 1917
WEB_TOOLS_SCRIPT = BRIDGE / "hermes_web_tools_server.py"
_APPS_DIR = pathlib.Path(r"C:\Program Files\WindowsApps")

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

_ZONOS_LOCK = threading.Lock()
_ZONOS_LAST_SPAWN = 0.0
_ZONOS_PROC: subprocess.Popen | None = None
_ZONOS_ACTIVITY_LOCK = threading.Lock()
_ZONOS_LAST_USE = 0.0
_ZONOS_INFLIGHT = 0
_ZONOS_STOPPING = False
_ZONOS_SETTING: dict = {"key": None, "value": 300.0}
_WEBTOOLS_LOCK = threading.Lock()
_WEBTOOLS_LAST_SPAWN = 0.0
_WEBTOOLS_RUNTIME: tuple[str, str] | None = None

_CONSOLE_VARS = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV",
                 "CONDA_PREFIX", "CONDA_DEFAULT_ENV")


def _note(msg: str) -> None:
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(LAUNCHER_LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except OSError:
        pass


def _port_open(port: int, timeout: float = 0.35) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def _clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() not in _CONSOLE_VARS}
    env["HERMES_HOME"] = str(HERMES_HOME)
    env.update(extra or {})
    return env


def _spawn(name: str, argv: list[str], cwd: pathlib.Path, log_name: str,
           extra_env: dict | None = None) -> subprocess.Popen:
    logf = open(LOGS / log_name, "ab")
    try:
        proc = subprocess.Popen(
            argv, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=logf,
            stderr=subprocess.STDOUT, env=_clean_env(extra_env),
            creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
            close_fds=True)
    finally:
        logf.close()
    _note(f"started {name} pid={proc.pid}")
    return proc


def _zonos_unload_after_seconds() -> float:
    """Idle window from the zonos3-tts plugin's live setting (seconds).

    Reads the same key the plugin reads on every lease release:
    ``plugins.entries.zonos3-tts.settings.unload_after_seconds`` in
    ``$HERMES_HOME/config.yaml`` (plugin default 300 s). Cached by the file's
    mtime/size, so a chip change lands on the next tick without a YAML parse
    every tick.
    """
    path = HERMES_HOME / "config.yaml"
    try:
        st = path.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return 300.0
    if _ZONOS_SETTING["key"] == key:
        return _ZONOS_SETTING["value"]
    value = 300.0
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        raw = (data.get("plugins", {}).get("entries", {}).get("zonos3-tts", {})
               .get("settings", {}) or {}).get("unload_after_seconds")
        if raw is not None:
            value = max(0.0, float(raw))
    except Exception:  # noqa: BLE001 - a broken config keeps the plugin default
        pass
    _ZONOS_SETTING.update(key=key, value=value)
    return value


def note_zonos_use() -> None:
    """Record ZONOS activity; the idle-unload window counts from the last use."""
    global _ZONOS_LAST_USE
    with _ZONOS_ACTIVITY_LOCK:
        _ZONOS_LAST_USE = time.time()


def zonos_request_begin() -> None:
    """A TTS request is in flight: no idle unload may stop the engine now."""
    global _ZONOS_INFLIGHT, _ZONOS_LAST_USE
    with _ZONOS_ACTIVITY_LOCK:
        _ZONOS_INFLIGHT += 1
        _ZONOS_LAST_USE = time.time()


def zonos_request_end() -> None:
    global _ZONOS_INFLIGHT, _ZONOS_LAST_USE
    with _ZONOS_ACTIVITY_LOCK:
        _ZONOS_INFLIGHT = max(0, _ZONOS_INFLIGHT - 1)
        _ZONOS_LAST_USE = time.time()


def ensure_zonos(wait_s: float = 25.0) -> bool:
    """Make sure the ZONOS3 engine listens on 1919, starting it when missing.

    Called on real use: ``RealtimeService.handle_session_update`` when a live
    session opens and ``emotion_tts_proxy`` when a TTS request finds 1919 dead.
    The engine is no longer kept hot by the stack — see ``zonos_idle_tick``.
    """
    global _ZONOS_LAST_SPAWN, _ZONOS_PROC
    if _port_open(1919):
        note_zonos_use()
        return True
    with _ZONOS_LOCK:
        if not _port_open(1919):
            now = time.time()
            if now - _ZONOS_LAST_SPAWN > 20.0:
                _ZONOS_LAST_SPAWN = now
                _note("ZONOS3 engine missing — starting on 1919")
                _ZONOS_PROC = _spawn("zonos", [
                    str(ZONOS), str(MODEL_DIR / "backbone-ptq.gguf"),
                    "--port", "1919", "--host", "127.0.0.1",
                    "--spk-encoder", str(MODEL_DIR / "spk-encoder.gguf"),
                    "--tts-default-voices-dir", str(MODEL_DIR / "voices"),
                    "--gpu",
                    "--steer", str(MODEL_DIR / "steer.gguf"),
                    "--zac-encoder", str(MODEL_DIR / "zac-encoder.gguf"),
                    "--ssl-teacher", str(MODEL_DIR / "ssl-teacher.gguf"),
                    "--reference-idle-unload", "60",
                ], ZONOS.parent, "zonos-server.log")
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if _port_open(1919):
                note_zonos_use()
                return True
            time.sleep(0.3)
        return False


def _request_plugin_unload() -> None:
    """Hand an adopted (not our child) engine to the zonos3-tts plugin's unload.

    Writes the same cross-process handover its dashboard unload button uses
    (the plugin's 1 s heartbeat consumes it and refuses while a lease is held).
    """
    try:
        folder = HERMES_HOME / "cache" / "zonos3-tts"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "_unload_request.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"reason": "idle", "requested_at": time.time()}),
                       encoding="utf-8")
        os.replace(tmp, target)
    except OSError as exc:
        _note(f"ZONOS3 could not queue plugin unload: {exc}")


def stop_zonos(wait_s: float = 12.0) -> bool:
    """Stop the ZONOS engine on 1919. True when the port is verifiably down."""
    global _ZONOS_PROC
    with _ZONOS_LOCK:
        proc, _ZONOS_PROC = _ZONOS_PROC, None
    if proc is not None and proc.poll() is None:
        _note(f"ZONOS3 idle unload — stopping engine pid={proc.pid}")
        try:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:  # noqa: BLE001 - escalate
                proc.kill()
                proc.wait(timeout=5)
        except Exception as exc:  # noqa: BLE001 - report, keep the loop alive
            _note(f"ZONOS3 engine stop failed: {exc}")
    elif _port_open(1919):
        # An engine this process did not spawn (e.g. one the plugin started for
        # desktop read-aloud, or a leftover): let its owner apply its own unload.
        _note("ZONOS3 idle unload — handing an adopted engine to the zonos3-tts plugin")
        _request_plugin_unload()
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if not _port_open(1919):
            _note("ZONOS3 engine stopped — 1919 closed")
            return True
        time.sleep(0.3)
    _note("ZONOS3 engine still listening on 1919 after idle unload")
    return False


def zonos_idle_tick() -> bool:
    """Stop ZONOS after the zonos3-tts plugin's ``unload_after_seconds`` idle.

    Reads the setting live (a chip change applies on the next tick, mirroring
    the plugin's own lease timer). Never acts while a TTS request is in flight,
    and never on an engine that has not been used yet by this stack. Returns
    True when this tick stopped the engine.
    """
    global _ZONOS_LAST_USE, _ZONOS_STOPPING
    window = _zonos_unload_after_seconds()
    with _ZONOS_ACTIVITY_LOCK:
        if _ZONOS_STOPPING or _ZONOS_INFLIGHT > 0 or _ZONOS_LAST_USE <= 0.0:
            return False
        idle = time.time() - _ZONOS_LAST_USE
        if idle < window:
            return False
        _ZONOS_STOPPING = True
        _ZONOS_LAST_USE = 0.0
    try:
        if not _port_open(1919):
            return False
        _note(f"watchdog: ZONOS3 idle {idle:.0f}s >= unload_after_seconds ({window:g}s) — unloading")
        stopped = stop_zonos()
        if not stopped:
            # Do not retry every tick (it could be a plugin-leased engine).
            with _ZONOS_ACTIVITY_LOCK:
                if _ZONOS_LAST_USE <= 0.0 and _ZONOS_INFLIGHT == 0:
                    _ZONOS_LAST_USE = time.time()
        return stopped
    finally:
        with _ZONOS_ACTIVITY_LOCK:
            _ZONOS_STOPPING = False


def _hermes_agent_payload() -> pathlib.Path | None:
    """Newest Hermes agent payload directory inside the installed app package."""
    try:
        found = sorted(_APPS_DIR.glob("NousResearchInc.HermesAgent_*/app/resources/agent-payload/hermes-agent"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    return found[0] if found else None


def _hermes_web_tools_runtime() -> tuple[str, str] | None:
    """(python.exe, agent payload dir) able to import Hermes' web tools."""
    global _WEBTOOLS_RUNTIME
    if _WEBTOOLS_RUNTIME is not None:
        return _WEBTOOLS_RUNTIME
    payload = _hermes_agent_payload()
    if payload is None:
        return None
    candidates = sorted(HERMES_HOME.glob("installs/*/environments/*/venv/Scripts/python.exe"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    for python in candidates[:6]:
        try:
            env = _clean_env({"PYTHONPATH": str(payload), "PYTHONUTF8": "1",
                              "PYTHONIOENCODING": "utf-8"})
            probe = subprocess.run([str(python), "-c",
                                    "from tools.web_tools import web_search_tool, web_extract_tool"],
                                   env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=90, creationflags=CREATE_NO_WINDOW)
            if probe.returncode == 0:
                _WEBTOOLS_RUNTIME = (str(python), str(payload))
                return _WEBTOOLS_RUNTIME
        except Exception:  # noqa: BLE001 - try the next interpreter
            continue
    return None


def ensure_web_tools(wait_s: float = 25.0) -> bool:
    """Make sure the Hermes web-tool helper listens on 1917 (voice web lookups)."""
    global _WEBTOOLS_LAST_SPAWN
    if _port_open(WEB_TOOLS_PORT):
        return True
    with _WEBTOOLS_LOCK:
        if not _port_open(WEB_TOOLS_PORT):
            now = time.time()
            if now - _WEBTOOLS_LAST_SPAWN > 20.0:
                runtime = _hermes_web_tools_runtime()
                if runtime is None:
                    _note("web tools helper: no Hermes runtime with web tools found")
                    return False
                python, payload = runtime
                _WEBTOOLS_LAST_SPAWN = now
                _note(f"starting Hermes web-tools helper on {WEB_TOOLS_PORT}")
                _spawn("web-tools", [python, "-u", str(WEB_TOOLS_SCRIPT)], BRIDGE,
                       "hermes-web-tools.log",
                       {"PYTHONPATH": payload, "PYTHONUTF8": "1",
                        "PYTHONIOENCODING": "utf-8",
                        "HERMES_LIVE_WEB_TOOLS_PORT": str(WEB_TOOLS_PORT)})
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if _port_open(WEB_TOOLS_PORT):
                return True
            time.sleep(0.3)
        return False


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    ensure_web_tools()

    if not _port_open(8765):
        _note("starting speech-to-speech realtime server on 8765")
        _spawn("serve", [str(VENV_PY), "-u", str(BRIDGE / "run_serve.py")],
               BRIDGE, "serve.log",
               {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})

    if not _port_open(8788):
        if STATE_LOCK.exists():
            # A previous gateway was killed uncleanly (or the console went away).
            # No gateway is listening, so the stale task-store lock can be cleared.
            try:
                subprocess.run([str(NODE), str(LIVE_CLI), "tasks", "unlock",
                                "--confirm-no-gateway"],
                               cwd=str(HERMES_HOME / "hermes-live"),
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=30,
                               env=_clean_env(), creationflags=CREATE_NO_WINDOW)
                _note("cleared stale hermes-live task store lock")
            except Exception as exc:  # noqa: BLE001 - gateway still starts, may refuse
                _note(f"task lock unlock failed: {exc}")
        _note("starting Hermes Live Voice gateway on 8788")
        _spawn("gateway", [str(NODE), str(LIVE_CLI), "serve"],
               HERMES_HOME / "hermes-live", "live-gateway.log")

    return 0


if __name__ == "__main__":
    sys.exit(main())
