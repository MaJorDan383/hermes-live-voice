"""Local Hermes web-tool helper for the Hermes Live voice model.

Exposes the Hermes Agent ``web_search`` / ``web_extract`` tools over a tiny
loopback HTTP API so the realtime voice model can answer quick information
lookups itself (prices, news, weather, definitions) instead of delegating them
to a background task or the main chat.

Run with the Hermes runtime Python (which has Hermes' dependencies) and
``PYTHONPATH`` pointing at the Hermes agent payload:

    python.exe hermes_web_tools_server.py

Endpoints (127.0.0.1 only, default port 1917 = HERMES_LIVE_WEB_TOOLS_PORT):

    GET  /health              -> {"ok": true, "ready": bool}
    POST /search {"query", "limit"}       -> {"ok": true, "results": [...]}
    POST /fetch  {"url", "charLimit"}     -> {"ok": true, "url", "title", "content"}

Responses are compact and size-bounded so they fit the voice model's context.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import socket
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
PORT = int(os.environ.get("HERMES_LIVE_WEB_TOOLS_PORT", "1917"))
MAX_BODY = 16_384
MAX_QUERY = 500
MAX_URL = 2_000
SEARCH_LIMIT_MAX = 6
FETCH_CHAR_MAX = 4_000
CALL_TIMEOUT_S = 25

_CONCURRENCY = threading.Semaphore(2)
_FOCUS_FILE = Path(__file__).resolve().parent / "state" / "focused_session.json"
_STARTED = time.time()
_state = {"ready": False, "error": None}
_search_tool = None
_extract_tool = None


def _load_tools() -> None:
    global _search_tool, _extract_tool
    try:
        from tools.web_tools import web_extract_tool, web_search_tool

        _search_tool = web_search_tool
        _extract_tool = web_extract_tool
        _state["ready"] = True
        _log("hermes web tools ready")
    except Exception as exc:  # noqa: BLE001 - report to /health + stderr
        _state["error"] = f"{type(exc).__name__}: {exc}"[:300]
        _log(f"hermes web tools failed to load: {_state['error']}")


def _log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} hermes_web_tools: {message}", flush=True)


def _collapse(text: str) -> str:
    return " ".join(str(text or "").split())


def _is_public_address(value: str) -> bool:
    """Return True only for globally routable IP addresses."""
    try:
        return ipaddress.ip_address(value).is_global
    except ValueError:
        return False


def _safe_url(url: str) -> str | None:
    """Reject non-public destinations, including hostnames resolving privately.

    This is a DNS preflight. The downstream Hermes extractor must also enforce
    public-address checks after DNS resolution and on every redirect to fully
    prevent DNS-rebinding/redirect-based SSRF.
    """
    url = (url or "").strip()
    if not url or len(url) > MAX_URL:
        return None
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        port = parsed.port
    except ValueError:
        return None
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return None
    if port is not None and not 1 <= port <= 65535:
        return None

    try:
        ipaddress.ip_address(host)
        addresses = [host]
    except ValueError:
        try:
            records = socket.getaddrinfo(
                host, port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
        except (OSError, UnicodeError):
            return None
        addresses = list({record[4][0] for record in records})
        if not addresses:
            return None

    if not all(_is_public_address(address) for address in addresses):
        return None
    return url


_AD_URL_HINTS = ("bing.com/aclick", "googleadservices.", "doubleclick.net", "/aclk?", "bing.com/ck/a?"
                 , "googlesyndication.", "facebook.com/tr", "adservice.google.", "/pagead/")


def _looks_like_ad(url: str) -> bool:
    low = url.lower()
    return any(hint in low for hint in _AD_URL_HINTS)


def _do_search(query: str, limit: int) -> dict:
    if not _search_tool:
        return {"ok": False, "error": "web search is unavailable"}
    if not _CONCURRENCY.acquire(timeout=CALL_TIMEOUT_S):
        return {"ok": False, "error": "web lookup is busy, try again"}
    try:
        raw = _search_tool(query, max(1, min(SEARCH_LIMIT_MAX, limit)))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"web search failed: {type(exc).__name__}"}
    finally:
        _CONCURRENCY.release()
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": "web search returned unreadable output"}
    if not isinstance(data, dict) or not data.get("success", False):
        err = data.get("error") if isinstance(data, dict) else None
        return {"ok": False, "error": _collapse(str(err or "web search failed"))[:200]}
    web = ((data.get("data") or {}).get("web")) or []
    results = []
    for item in web:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "")[:400]
        if not url or _looks_like_ad(url):
            continue
        results.append({
            "title": _collapse(item.get("title"))[:180],
            "url": url,
            "description": _collapse(item.get("description"))[:260],
        })
        if len(results) >= max(1, min(SEARCH_LIMIT_MAX, limit)):
            break
    return {"ok": True, "results": results}


def _do_fetch(url: str, char_limit: int) -> dict:
    safe = _safe_url(url)
    if not safe:
        return {"ok": False, "error": "url must be a public http(s) address"}
    if not _extract_tool:
        return {"ok": False, "error": "web fetch is unavailable"}
    if not _CONCURRENCY.acquire(timeout=CALL_TIMEOUT_S):
        return {"ok": False, "error": "web lookup is busy, try again"}
    try:
        raw = asyncio.run(_extract_tool([safe], char_limit=max(400, min(FETCH_CHAR_MAX, char_limit))))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"web fetch failed: {type(exc).__name__}"}
    finally:
        _CONCURRENCY.release()
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": "web fetch returned unreadable output"}
    if isinstance(data, dict) and data.get("success") is False:
        return {"ok": False, "error": _collapse(str(data.get("error") or "web fetch failed"))[:200]}
    entries = []
    if isinstance(data, dict):
        entries = data.get("results") or data.get("data") or []
        if isinstance(entries, dict):
            entries = entries.get("results") or entries.get("pages") or []
    if isinstance(entries, list) and entries and isinstance(entries[0], dict):
        first = entries[0]
        content = _collapse(first.get("content") or first.get("text") or "")
        title = _collapse(first.get("title") or "")[:180]
    elif isinstance(data, dict):
        content = _collapse(data.get("content") or data.get("text") or "")
        title = _collapse(data.get("title") or "")[:180]
    else:
        content = _collapse(raw if isinstance(raw, str) else "")
        title = ""
    if not content:
        return {"ok": False, "error": "web page had no readable text"}
    return {"ok": True, "url": safe, "title": title, "content": content[: max(400, min(FETCH_CHAR_MAX, char_limit))]}


def _save_focused_session(session_id):
    try:
        _FOCUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _FOCUS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"sessionId": session_id, "receivedAt": time.time()}), encoding="utf-8")
        tmp.replace(_FOCUS_FILE)
        _log(f"focused Hermes session -> {session_id!r}")
        return True
    except Exception as exc:  # noqa: BLE001
        _log(f"could not save focused session: {exc}")
        return False


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # quiet access log
        return

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            # The Live Voice desktop plugin may call /voice_model directly from the renderer.
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"ok": True, "service": "hermes-web-tools", "ready": bool(_state["ready"]),
                             "error": _state["error"], "uptime": round(time.time() - _STARTED, 1)})
        elif self.path == "/focused_session":
            try:
                data = json.loads(_FOCUS_FILE.read_text(encoding="utf-8"))
            except Exception:
                data = {"sessionId": None}
            self._send(200, data)
        elif self.path == "/voice_model":
            try:
                import voice_settings as vs

                self._send(200, {"ok": True, **vs.options_info()})
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]})
        else:
            self._send(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send(400, {"ok": False, "error": "bad_content_length"})
            return
        if length <= 0 or length > MAX_BODY:
            self._send(400, {"ok": False, "error": "bad_body"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:  # noqa: BLE001
            self._send(400, {"ok": False, "error": "invalid_json"})
            return
        if not isinstance(body, dict):
            self._send(400, {"ok": False, "error": "invalid_json"})
            return
        if self.path == "/voice_model_unload":
            try:
                import llm_lease

                llm_lease.LEASE.stop()
                _log("voice model unloaded (studio slot released) via /voice_model_unload")
                self._send(200, {"ok": True, "unloaded": True})
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]})
            return
        if self.path == "/voice_model":
            try:
                import voice_settings as vs

                if body.get("action") == "reset" or body.get("reset") is True:
                    cur = vs.reset()
                    payload = {"ok": True, "reset": True, **vs.options_info()}
                else:
                    model = body.get("model")
                    if not isinstance(model, str) or not model.strip():
                        self._send(400, {"ok": False, "error": "model is required"})
                        return
                    variant = body.get("variant") if isinstance(body.get("variant"), str) else None
                    ctx = body.get("ctx") if isinstance(body.get("ctx"), (int, float)) else None
                    origin = body.get("origin") if isinstance(body.get("origin"), str) else None
                    cur = vs.set_choice(model, variant=variant, ctx=ctx, origin=origin)
                    payload = {"ok": True, **vs.options_info()}
                _log(f"voice model set -> {payload['current']['model']} (source={payload['current']['source']})")
                self._send(200, payload)
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]})
            return
        if self.path == "/focused_session":
            sid = body.get("sessionId")
            if sid is not None and not isinstance(sid, str):
                self._send(400, {"ok": False, "error": "sessionId must be a string or null"})
                return
            if isinstance(sid, str):
                sid = sid.strip()[:240] or None
            ok = _save_focused_session(sid)
            self._send(200 if ok else 500, {"ok": ok, "sessionId": sid})
            return
        if self.path == "/search":
            query = _collapse(str(body.get("query") or ""))[:MAX_QUERY]
            if not query:
                self._send(400, {"ok": False, "error": "query required"})
                return
            try:
                limit = int(body.get("limit") or 4)
            except (TypeError, ValueError):
                limit = 4
            self._send(200, _do_search(query, limit))
        elif self.path == "/fetch":
            try:
                char_limit = int(body.get("charLimit") or 2500)
            except (TypeError, ValueError):
                char_limit = 2500
            self._send(200, _do_fetch(str(body.get("url") or ""), char_limit))
        else:
            self._send(404, {"ok": False, "error": "not_found"})


def main() -> int:
    _log(f"starting on {HOST}:{PORT}")
    threading.Thread(target=_load_tools, name="web-tools-loader", daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), _Handler)
    server.daemon_threads = True
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
