"""Enroll (or inspect) the Live Voice speaker voiceprint.

Usage:
    python enroll_voiceprint.py --record 12            # record 12 s from default mic
    python enroll_voiceprint.py myvoice1.wav myvoice2.wav
    python enroll_voiceprint.py --status
    python enroll_voiceprint.py --threshold 0.5 --record 15

The voiceprint is a 192-d ECAPA-TDNN embedding (speechbrain), stored locally in
``bridge/voiceprint/voiceprint.json``. The pipeline's VAD gate uses it to ignore
speech that isn't the enrolled user (e.g. the model's own TTS echo) so only the
user can barge in / start turns.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from voiceprint_gate import (  # noqa: E402
    DEFAULT_EMBEDDING_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_THRESHOLD,
    MODEL_SOURCE,
    embed_audio,
    get_gate,
)

TARGET_SR = 16000
#: dim = 192 for both supported encoders today; recorded for future ones.
ENCODER_DIMS = {"ecapa": 192, "redimnet": 192}


def _load_mono(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    if sr != TARGET_SR:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=TARGET_SR).astype("float32")
    return data


def _windowed_embeddings(audio: np.ndarray, window_s: float = 2.0, hop_s: float = 1.0, encoder: str = "ecapa"):
    """Return normalised embeddings for voiced 1.5-2.5 s windows."""
    win = int(window_s * TARGET_SR)
    hop = int(hop_s * TARGET_SR)
    if len(audio) < int(0.8 * TARGET_SR):
        raise SystemExit("Audio is too short to enroll; provide at least ~5 seconds, ideally 15-30 s.")
    embs = []
    starts = list(range(0, max(1, len(audio) - win + 1), hop)) or [0]
    for start in starts:
        chunk = audio[start:start + win]
        if len(chunk) < int(0.8 * TARGET_SR):
            continue
        # Skip silent/low-energy windows (they carry no speaker identity).
        rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
        if rms < 0.004:
            continue
        embs.append(embed_audio(chunk, TARGET_SR, encoder=encoder))
    if not embs:
        raise SystemExit("No voiced audio found in the sample; record closer to the microphone.")
    return embs


def enroll(wav_paths: list[Path], threshold: float, out: Path, model_dir: str | None, encoder: str = "ecapa"):
    all_embs = []
    total_s = 0.0
    for wav in wav_paths:
        audio = _load_mono(wav)
        total_s += len(audio) / TARGET_SR
        all_embs.extend(_windowed_embeddings(audio, encoder=encoder))
        print(f"  {wav.name}: {len(audio) / TARGET_SR:.1f}s")
    mat = np.stack(all_embs).astype("float32")
    centroid = mat.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-9)
    sims = mat @ centroid
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "model": MODEL_SOURCE if encoder == "ecapa" else f"redimnet2-plus (audio.cpp spk)",
        "encoder": encoder,
        "model_dir": model_dir or str(DEFAULT_MODEL_DIR),
        "embedding": [round(float(v), 6) for v in centroid],
        "threshold": float(threshold),
        "windows": int(len(all_embs)),
        "seconds": round(total_s, 1),
        "silhouette": round(float(sims.mean()), 3),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Enrolled voiceprint [{encoder}]: {out}")
    print(f"  windows={len(all_embs)}  audio={total_s:.1f}s  mean-self-similarity={sims.mean():.3f}  threshold={threshold}")


def record_mic(seconds: float) -> Path:
    try:
        import sounddevice as sd
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"Microphone recording needs the 'sounddevice' package ({exc}). "
            "Record a WAV with Windows Sound Recorder and pass the file path instead."
        ) from exc
    sr = TARGET_SR
    print(f"Recording {seconds:.0f}s from the default microphone — speak naturally (read any text aloud)...")
    print("Start speaking now.")
    rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    out = HERE / "voiceprint" / f"enroll_{time.strftime('%Y%m%d_%H%M%S')}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), rec[:, 0], sr, subtype="PCM_16")
    print(f"Saved recording to {out}")
    return out


def status() -> int:
    gate = get_gate()
    if gate is None:
        print(f"Speaker gate: INACTIVE (no voiceprint at {DEFAULT_EMBEDDING_PATH})")
        return 0
    data = json.loads(gate.path.read_text(encoding="utf-8"))
    print(f"Speaker gate: ACTIVE  print={gate.path}")
    print(f"  threshold={gate.threshold}  windows={data.get('windows')}  seconds={data.get('seconds')}  "
          f"self-similarity={data.get('silhouette')}  created={data.get('created_at')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wavs", nargs="*", type=Path, help="WAV files with the user's voice")
    ap.add_argument("--record", type=float, default=0, metavar="SECONDS", help="record from the default microphone")
    ap.add_argument("--threshold", type=float, default=None, help=f"cosine threshold (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--out", type=Path, default=DEFAULT_EMBEDDING_PATH)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--encoder", choices=sorted(ENCODER_DIMS), default="ecapa",
                    help="embedding model for the print (default: ecapa; redimnet = ReDimNet2+ via audio.cpp)")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    if args.status:
        return status()

    wavs = list(args.wavs)
    if args.record > 0:
        if args.record < 4:
            raise SystemExit("--record needs at least 4 seconds (15-30 s recommended).")
        wavs.append(record_mic(args.record))
    if not wavs:
        ap.print_help()
        print("\nNo voiceprint enrolled yet — use --record 15 or pass WAV files.")
        return 2

    existing = None
    if args.out.is_file():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8")).get("threshold")
        except Exception:
            existing = None
    threshold = args.threshold if args.threshold is not None else (existing or DEFAULT_THRESHOLD)
    enroll(wavs, threshold, args.out, args.model_dir, encoder=args.encoder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
