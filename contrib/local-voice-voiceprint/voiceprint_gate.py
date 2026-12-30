"""Speaker-verification gate for the Live Voice pipeline (barge-in / echo protection).

The ZONOS3 TTS comes back through the laptop speakers and is picked up by the
microphone. Echo cancellation helps but doesn't fully stop the VAD from hearing
the model's own voice and cancelling its own reply. This gate compares each
candidate speech segment against an enrolled voiceprint (ECAPA-TDNN cosine) and
only lets the user's own voice interrupt / start a turn.

Enroll once with ``enroll_voiceprint.py`` (saved to
``bridge/voiceprint/voiceprint.json``). When no voiceprint exists, the gate is
inactive and the pipeline behaves exactly as before.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path

log = logging.getLogger("voiceprint_gate")

BRIDGE = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_PATH = BRIDGE / "voiceprint" / "voiceprint.json"
DEFAULT_MODEL_DIR = BRIDGE / "models" / "voiceprint" / "ecapa-voxceleb"
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_THRESHOLD = 0.45
MIN_AUDIO_SECONDS = 0.30
_GATE: "SpeakerGate | None" = None
_GATE_LOCK = threading.Lock()


def embed_audio(audio, sample_rate: int = 16000, model_dir: str | None = None, encoder: str | None = None):
    """Return an L2-normalised speaker embedding for mono float32 audio.

    ``encoder`` picks the embedding model: "ecapa" (speechBrain, default) or
    "redimnet" (ReDimNet2+ via the local audio.cpp spk server).
    """
    import numpy as np

    if (encoder or "ecapa").strip().lower() == "redimnet":
        return redimnet_embed(audio, sample_rate=sample_rate)

    model = _load_model(model_dir)
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sample_rate != 16000:
        try:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000).astype("float32")
        except Exception:
            import torchaudio

            audio = torchaudio.functional.resample(
                __import__("torch").from_numpy(audio), orig_freq=sample_rate, new_freq=16000
            ).numpy()
    import torch

    with torch.no_grad():
        emb = model.encode_batch(torch.from_numpy(audio).unsqueeze(0)).squeeze().cpu().numpy()
    norm = float(np.linalg.norm(emb))
    return (emb / norm) if norm > 0 else emb


_MODEL_CACHE: dict = {}
_MODEL_LOCK = threading.Lock()


def _load_model(model_dir: str | None = None):
    path = str(model_dir or DEFAULT_MODEL_DIR)
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(path)
        if model is None:
            from speechbrain.inference.speaker import EncoderClassifier

            log.info("loading speaker model %s from %s", MODEL_SOURCE, path)
            model = EncoderClassifier.from_hparams(
                source=MODEL_SOURCE, savedir=path, run_opts={"device": "cpu"}
            )
            _MODEL_CACHE[path] = model
        return model


class SpeakerGate:
    """Compare a candidate speech segment with the enrolled voiceprint."""

    def __init__(self, embedding_path: str | os.PathLike | None = None, threshold: float | None = None):
        self.path = Path(embedding_path or os.environ.get("HERMES_VOICEPRINT_PATH") or DEFAULT_EMBEDDING_PATH)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.embedding = data["embedding"]
        self.threshold = float(
            threshold if threshold is not None else os.environ.get("HERMES_SPEAKER_THRESHOLD") or data.get("threshold") or DEFAULT_THRESHOLD
        )
        self.model_dir = data.get("model_dir") or str(DEFAULT_MODEL_DIR)
        self.model_source = data.get("model") or MODEL_SOURCE
        # Which embedding model produced the stored print. A print enrolled
        # before encoders existed is ECAPA; embeddings never cross encoders.
        self.encoder = encoder_for(data)

    def score(self, audio, sample_rate: int = 16000) -> float:
        import numpy as np

        emb = embed_audio(audio, sample_rate=sample_rate, model_dir=self.model_dir, encoder=self.encoder)
        enrolled = np.asarray(self.embedding, dtype="float32")
        if emb.shape != enrolled.shape:
            raise RuntimeError(
                f"voiceprint encoder mismatch: print has {enrolled.shape[0]} dims "
                f"but the '{self.encoder}' encoder returns {emb.shape[0]}; re-enroll "
                f"(python enroll_voiceprint.py ...) or restore the matching encoder"
            )
        denom = float(np.linalg.norm(emb) * np.linalg.norm(enrolled))
        return float(emb @ enrolled / denom) if denom > 0 else -1.0

    def verify(
        self,
        audio,
        sample_rate: int = 16000,
        threshold: float | None = None,
    ) -> tuple[bool, float]:
        audio_len = len(audio)
        if audio_len < int(MIN_AUDIO_SECONDS * sample_rate):
            return False, -1.0
        limit = self.threshold if threshold is None else float(threshold)
        try:
            score = self.score(audio, sample_rate=sample_rate)
        except Exception as exc:  # noqa: BLE001 - never break the voice pipeline
            log.warning("speaker gate scoring failed: %s", exc)
            return True, 1.0  # fail open when the model hiccups
        return bool(score >= limit), score


def is_enrolled() -> bool:
    """True when the speaker gate is enabled and an enrollment file exists."""
    flag = (os.environ.get("HERMES_SPEAKER_GATE") or "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    return Path(os.environ.get("HERMES_VOICEPRINT_PATH") or DEFAULT_EMBEDDING_PATH).is_file()


def get_gate() -> SpeakerGate | None:
    """Return the active gate when enabled + enrolled, else None (disabled)."""
    global _GATE
    flag = (os.environ.get("HERMES_SPEAKER_GATE") or "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return None
    path = Path(os.environ.get("HERMES_VOICEPRINT_PATH") or DEFAULT_EMBEDDING_PATH)
    if not path.is_file():
        return None
    with _GATE_LOCK:
        if _GATE is None:
            try:
                _GATE = SpeakerGate(path)
                log.info("speaker gate enabled (threshold=%.2f, print=%s)", _GATE.threshold, path)
            except Exception as exc:  # noqa: BLE001
                log.warning("speaker gate unavailable: %s", exc)
                return None
        return _GATE


"""
ReDimNet2+ speaker-embedding backend (audio.cpp server, task=spk).

Added 2026-12-25: the user's Soothsayer-CK/redimnet2-plus voiceprint request.
ReDimNet2+ is a 192-d speaker-embedding model served by audio.cpp (the runtime
shipping with Unsloth Studio). This module keeps speechBrain ECAPA-TDNN as the
default encoder and adds an opt-in ``redimnet`` backend that talks to a local
``audiocpp_server`` (family redimnet, task spk) over HTTP.

Embeddings from different encoders are NOT comparable: switching encoder
requires re-enrollment (``python enroll_voiceprint.py --encoder redimnet ...``).
The enrollment file records which encoder produced it, and the gate refuses to
score with a mismatched encoder.

Selection precedence for the encoder:
  1. voiceprint.json "encoder" field (what the print was enrolled with)
  2. HERMES_VOICEPRINT_ENCODER env var
  3. "ecapa" (speechBrain) default

audio.cpp server lifecycle (redimnet only):
  - env HERMES_REDIMNET_URL overrides the endpoint (default
    http://127.0.0.1:18210)
  - otherwise the server is auto-started on demand from
    UNSLOTH audio.cpp + bridge/models/voiceprint/redimnet2-plus gguf,
    hidden window, killed when this process exits (atexit).
"""

import base64
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REDIMNET_PORT = 18210
REDIMNET_MODEL_REL = Path("models") / "voiceprint" / "redimnet2-plus" / "redimnet2-plus-lmft-f32.gguf"
_SPEC_OVERRIDE = None  # resolved lazily

_SERVER_LOCK = threading.Lock()
_SERVER = {"proc": None, "url": "", "port": 0}


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / "AppData" / "Local" / "hermes")


def _user_root() -> Path:
    """The real Windows profile (sandboxed runtimes may remap HOME/USERPROFILE
    to a sandbox dir that has no ~/.unsloth). Walk up to the drive-root profile
    that actually contains .unsloth."""
    for cand in (os.environ.get("USERPROFILE"), os.environ.get("HOME")):
        if cand and (Path(cand) / ".unsloth" / "audio.cpp" / "audiocpp_server.exe").is_file():
            return Path(cand)
    env = os.environ.get("HERMES_AUDIOCPP_EXE")
    if env:
        return Path(env).parent.parent.parent  # <root>/.unsloth/audio.cpp/audiocpp_server.exe
    # last resort: strip the sandbox suffix (…/sandbox/<id> -> …) and check
    # the two ancestor levels for a profile with .unsloth
    home = Path.home()
    for anc in home.parents:
        if (anc / ".unsloth" / "audio.cpp" / "audiocpp_server.exe").is_file():
            return anc
    return Path(os.environ.get("USERPROFILE") or home)


def _audio_cpp_paths():
    """(server_exe, model_spec_override_dir) for the auto-start.

    Server = Unsloth Studio's own audiocpp_server.exe (~/.unsloth/audio.cpp).
    """
    exe = Path(os.environ.get("HERMES_AUDIOCPP_EXE")
               or _user_root() / ".unsloth" / "audio.cpp" / "audiocpp_server.exe")
    override = _hermes_home() / "cache" / "scratch" / "redimnet-spec"
    return exe, override


def _find_redimnet_gguf() -> Path | None:
    """The ReDimNet2+ repack audio.cpp can load, preferring a file that Unsloth
    Studio manages (its WebUI install locations) over the bridge's own copy."""
    candidates = []
    env = os.environ.get("HERMES_REDIMNET_MODEL")
    if env:
        candidates.append(Path(env))
    root = _user_root()
    candidates += [
        # Studio WebUI install roots (models_root / hf snapshot farm)
        root / ".unsloth" / "audio.cpp" / "models" / "ReDimNet2-Plus-LMFT-GGUF" / "redimnet2-plus-lmft-f32.gguf",
        root / ".cache" / "huggingface" / "hub" / "models--audio-cpp--audio.cpp-gguf" / "snapshots",
        root / ".unsloth" / "studio" / "cache" / "audiocpp-home" / "audio.cpp" / "models" / "ReDimNet2-Plus-LMFT-GGUF" / "redimnet2-plus-lmft-f32.gguf",
    ]
    # snapshot-farm wildcard: newest snapshot containing the package folder
    for cand in list(candidates):
        if cand.name == "snapshots" and cand.is_dir():
            snaps = sorted(cand.glob("*/ReDimNet2-Plus-LMFT-GGUF/redimnet2-plus-lmft-f32.gguf"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
            if snaps:
                return snaps[0]
            candidates.remove(cand)
    # bridge-managed fallback copy (the repack fetched from audio-cpp/audio.cpp-gguf)
    candidates.append(_hermes_home() / "hermes-live" / "local-voice" / "bridge" / REDIMNET_MODEL_REL)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _ensure_spec_override(override_dir: Path) -> bool:
    """audio.cpp 0.9.9 needs a model-spec whose sources carry no sidecar config
    for the embedded-config repack; write the override spec once."""
    override_dir.mkdir(parents=True, exist_ok=True)
    spec_path = override_dir / "redimnet.json"
    if spec_path.is_file():
        return True
    builtin = _user_root() / ".unsloth" / "audio.cpp" / "model_specs" / "redimnet.json"
    try:
        spec = json.loads(builtin.read_text(encoding="utf-8"))
    except Exception:
        return False
    for src in spec.get("sources", []):
        if src.get("format") == "gguf":
            src["files"] = {}
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    return True


def _stop_server():
    with _SERVER_LOCK:
        proc = _SERVER["proc"]
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        _SERVER.update(proc=None, url="", port=0)


def _get_server() -> str | None:
    """Running audio.cpp base URL for the redimnet spk task, or None."""
    url = (os.environ.get("HERMES_REDIMNET_URL") or "").strip().rstrip("/")
    if url:
        return url
    with _SERVER_LOCK:
        if _SERVER["proc"] is not None and _SERVER["proc"].poll() is None:
            return _SERVER["url"]
        exe, override = _audio_cpp_paths()
        model = _find_redimnet_gguf()
        if not exe.is_file() or not model:
            return None
        if not _ensure_spec_override(override):
            return None
        port = DEFAULT_REDIMNET_PORT
        # free-port retry loop
        for attempt in range(3):
            port = DEFAULT_REDIMNET_PORT + attempt
            cmd = [
                str(exe),
                "--model-spec-override", str(override),
                "--model", str(model),
                "--family", "redimnet", "--task", "spk",
                "--host", "127.0.0.1", "--port", str(port),
                "--backend", "cuda", "--idle-unload-ms", "120000",
                "--max-loaded-models", "1",
            ]
            creationflags = 0
            startupinfo = None
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=creationflags, startupinfo=startupinfo,
                )
            except Exception:
                return None
            url = f"http://127.0.0.1:{port}"
            deadline = time.time() + 45
            while time.time() < deadline:
                if proc.poll() is not None:
                    break  # died at startup (e.g. port busy) -> next port
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as resp:
                        if resp.status == 200:
                            _SERVER.update(proc=proc, url=url, port=port)
                            import atexit
                            atexit.register(_stop_server)
                            return url
                except Exception:
                    time.sleep(0.5)
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
        return None


def redimnet_embed(audio, sample_rate: int = 16000):
    """192-d L2-normalised ReDimNet2+ embedding for mono float32 audio."""
    import io
    import wave

    import numpy as np

    base = _get_server()
    if not base:
        raise RuntimeError("redimnet encoder: audio.cpp server unavailable")
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sample_rate != 16000:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000).astype("float32")
        except Exception:
            import torch, torchaudio
            audio = torchaudio.functional.resample(
                torch.from_numpy(audio), orig_freq=sample_rate, new_freq=16000
            ).numpy().astype("float32")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    body = json.dumps({
        "model": "redimnet", "task": "spk",
        "audio_base64": f"data:audio/wav;base64,{b64}", "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        base + "/v1/tasks/run", data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    arts = [a for a in (data.get("artifacts") or []) if a.get("kind") == "speaker_embedding"]
    if not arts:
        raise RuntimeError("redimnet encoder: no speaker_embedding artifact")
    raw = base64.b64decode(arts[0]["payload"])
    n = len(raw) // 4
    vec = np.frombuffer(raw[: n * 4], dtype="<f4").astype("float32")
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 0 else vec


def encoder_for(data: dict | None) -> str:
    """Encoder recorded in the enrollment (with env fallback for new prints)."""
    enc = ""
    if isinstance(data, dict):
        enc = str(data.get("encoder") or "").strip().lower()
    if not enc:
        enc = (os.environ.get("HERMES_VOICEPRINT_ENCODER") or "").strip().lower()
    return enc or "ecapa"


if __name__ == "__main__":
    gate = get_gate()
    print("speaker gate:", "active threshold=%.2f" % gate.threshold if gate else "inactive (no voiceprint)")
