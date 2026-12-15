"""Signal-level audio analysis: turns a song into measurable features.

Everything here is deterministic DSP (numpy/scipy, see dsp.py). It measures tempo, key, harmony,
structure, loudness and timbre. It cannot name instruments or genres reliably;
that is what the optional `listen` step (an audio-capable model) adds.
"""
from __future__ import annotations

import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

MAX_DOWNLOAD_MB = 60
ANALYSIS_SR = 16000
MAX_ANALYSIS_SECONDS = 300  # cap work on very long files

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_MAJOR_NUMERALS = {0: "I", 2: "ii", 4: "iii", 5: "IV", 7: "V", 9: "vi", 11: "vii°"}


def resolve_source(source: str) -> tuple[str, bool]:
    """Return (local_path, is_temp). Accepts a local path or a direct http(s) audio URL."""
    if source.startswith("upload:"):
        from .uploads import path_for

        return path_for(source.split(":", 1)[1].strip()), False
    if source.startswith(("http://", "https://")):
        import httpx

        suffix = Path(source.split("?")[0]).suffix or ".audio"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        total = 0
        try:
            with httpx.stream("GET", source, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes():
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_MB * 1024 * 1024:
                        raise ValueError(f"Download exceeds {MAX_DOWNLOAD_MB} MB limit")
                    tmp.write(chunk)
        except Exception:
            tmp.close()
            os.unlink(tmp.name)
            raise
        tmp.close()
        return tmp.name, True
    p = Path(source).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {source}")
    return str(p), False


def _estimate_key(chroma_mean: np.ndarray) -> dict:
    best = (-2.0, 0, "major")
    scores = []
    for tonic in range(12):
        for mode, prof in (("major", _MAJOR), ("minor", _MINOR)):
            c = np.corrcoef(chroma_mean, np.roll(prof, tonic))[0, 1]
            scores.append((c, tonic, mode))
            if c > best[0]:
                best = (c, tonic, mode)
    scores.sort(reverse=True)
    margin = scores[0][0] - scores[1][0]
    rel_tonic = (best[1] + 9) % 12 if best[2] == "major" else (best[1] + 3) % 12
    rel_mode = "minor" if best[2] == "major" else "major"
    relative = f"{NOTE_NAMES[rel_tonic]} {rel_mode}"
    return {
        "tonic": NOTE_NAMES[best[1]],
        "tonic_index": best[1],
        "mode": best[2],
        "label": f"{NOTE_NAMES[best[1]]} {best[2]}",
        "confidence": round(float(np.clip(best[0], 0, 1)), 2),
        "runner_up": f"{NOTE_NAMES[scores[1][1]]} {scores[1][2]}",
        "relative_key": relative,
        "relative_key_ambiguous": bool(f"{NOTE_NAMES[scores[1][1]]} {scores[1][2]}" == relative and margin < 0.15),
        "margin_over_runner_up": round(float(margin), 3),
    }


def _chord_templates() -> tuple[np.ndarray, list[tuple[int, str]]]:
    temps, labels = [], []
    for root in range(12):
        for quality, intervals in (("maj", (0, 4, 7)), ("min", (0, 3, 7))):
            t = np.zeros(12)
            for i in intervals:
                t[(root + i) % 12] = 1.0
            temps.append(t / np.linalg.norm(t))
            labels.append((root, quality))
    return np.array(temps), labels


def _roman(root: int, quality: str, tonic: int, mode: str) -> str:
    deg = (root - tonic) % 12
    if mode == "minor":
        # relative-major numerals, then re-spell around the minor tonic
        names = {0: "i", 2: "ii°", 3: "III", 5: "iv", 7: "v", 8: "VI", 10: "VII"}
        base = names.get(deg)
        if base:
            if quality == "maj" and base in ("i", "iv", "v"):
                return base.upper()
            return base
    else:
        base = _MAJOR_NUMERALS.get(deg)
        if base:
            if quality == "min" and base[0].isupper():
                return base.lower()
            if quality == "maj" and base[0].islower():
                return base.upper()
            return base
    return f"{NOTE_NAMES[root]}{'m' if quality == 'min' else ''}"


def _chords(chroma_sync: np.ndarray, key: dict) -> dict:
    templates, labels = _chord_templates()
    norm = chroma_sync / (np.linalg.norm(chroma_sync, axis=0, keepdims=True) + 1e-9)
    sim = templates @ norm  # (24, frames)
    idx = sim.argmax(axis=0)
    # median-smooth to suppress flicker
    k = 3
    padded = np.pad(idx, k // 2, mode="edge")
    smooth = np.array([Counter(padded[i : i + k]).most_common(1)[0][0] for i in range(len(idx))])
    collapsed = [smooth[0]]
    for v in smooth[1:]:
        if v != collapsed[-1]:
            collapsed.append(v)
    romans = [_roman(*labels[i], key["tonic_index"], key["mode"]) for i in collapsed]
    names = [f"{NOTE_NAMES[labels[i][0]]}{'m' if labels[i][1] == 'min' else ''}" for i in collapsed]
    best_prog, best_count = None, 0
    for n in (4, 3):
        grams = Counter(tuple(romans[i : i + n]) for i in range(len(romans) - n + 1))
        if grams:
            g, c = grams.most_common(1)[0]
            if c >= 2 and c > best_count:
                best_prog, best_count = g, c
                break
    uniq = Counter(romans).most_common(6)
    return {
        "most_common_progression": list(best_prog) if best_prog else None,
        "progression_repeats": best_count,
        "chord_vocabulary": [{"chord": c, "share": round(n / len(romans), 2)} for c, n in uniq],
        "first_chords_absolute": names[:12],
        "note": "Template-matched triads only; 7ths, extensions and inversions are not detected.",
    }


def _time_signature(onset_env: np.ndarray, beat_frames: np.ndarray) -> dict:
    if len(beat_frames) < 16:
        return {"guess": "4/4", "confidence": "low"}
    strengths = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
    strengths = strengths - strengths.mean()

    def ac(lag: int) -> float:
        a, b = strengths[:-lag], strengths[lag:]
        d = np.linalg.norm(a) * np.linalg.norm(b)
        return float(a @ b / d) if d > 0 else 0.0

    s3, s4 = ac(3), max(ac(4), ac(8))
    guess = "3/4 (or 6/8)" if s3 > s4 + 0.1 else "4/4"
    return {"guess": guess, "confidence": "medium" if abs(s3 - s4) > 0.15 else "low", "score_3": round(s3, 2), "score_4": round(s4, 2)}


def _sections(mfcc, chroma, beats, duration: float, rms_db: np.ndarray, hop: int, sr: int) -> list[dict]:
    from . import dsp

    if len(beats) < 16 or duration < 40:
        return []
    feats = dsp.beat_sync(np.vstack([(mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-9), chroma]), beats)
    k = int(np.clip(round(duration / 22), 4, 10))
    bidx = dsp.segment_boundaries(feats, k)
    edges = np.unique(np.concatenate([[0], beats, [mfcc.shape[1]]]))
    starts = [0.0] + [float(edges[min(b + 1, len(edges) - 1)] * hop / sr) for b in bidx] + [duration]
    secs = []
    pending = None
    for a, b in zip(starts[:-1], starts[1:]):
        a = pending if pending is not None else a
        if b - a < 4 and b < duration:
            pending = a  # too short: merge into the next section
            continue
        pending = None
        fa, fb = int(a * sr / hop), int(b * sr / hop)
        seg = rms_db[fa:fb]
        secs.append({"start": round(float(a), 1), "end": round(float(b), 1), "mean_db": round(float(seg.mean()), 1) if len(seg) else None})
    if not secs:
        return []
    if len(secs) > 1 and secs[-1]["end"] - secs[-1]["start"] < 4:  # fold a tiny tail into the last real section
        secs[-2]["end"] = secs[-1]["end"]
        secs.pop()
    dbs = np.array([s["mean_db"] for s in secs])
    lo, hi = np.percentile(dbs, 33), np.percentile(dbs, 66)
    for i, s in enumerate(secs):
        s["relative_energy"] = "low" if s["mean_db"] <= lo else ("high" if s["mean_db"] >= hi else "mid")
        s["index"] = i + 1
    return secs


def load_audio(source: str) -> tuple[np.ndarray, int]:
    """Decode to 16 kHz mono float32. ffmpeg streams straight to raw PCM (a few MB)."""
    import shutil
    import subprocess

    path, is_temp = resolve_source(source)
    try:
        if shutil.which("ffmpeg"):
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", path, "-t", str(MAX_ANALYSIS_SECONDS), "-ac", "1", "-ar", str(ANALYSIS_SR), "-f", "s16le", "-"],
                capture_output=True, timeout=300,
            )
            if r.returncode == 0 and r.stdout:
                return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0, ANALYSIS_SR
            raise ValueError("ffmpeg could not decode this file: " + r.stderr.decode(errors="ignore")[:200])
        from scipy.io import wavfile

        sr0, data = wavfile.read(path)  # fallback: WAV only
        data = data.astype(np.float32)
        data = data.mean(axis=1) if data.ndim > 1 else data
        data /= max(1.0, float(np.abs(data).max()))
        from scipy.signal import resample_poly

        return resample_poly(data, ANALYSIS_SR, sr0).astype(np.float32)[: ANALYSIS_SR * MAX_ANALYSIS_SECONDS], ANALYSIS_SR
    finally:
        if is_temp:
            os.unlink(path)


def analyze(source: str) -> dict:
    y, sr = load_audio(source)
    return analyze_signal(y, sr)


def analyze_signal(y: np.ndarray, sr: int) -> dict:
    """Numpy/scipy-only analysis; one STFT is reused for every feature (fits a 512 MB server)."""
    import gc

    from . import dsp

    if y.size < sr * 3:
        raise ValueError("Audio shorter than 3 seconds; need a real song excerpt")
    duration = float(len(y) / sr)
    hop = dsp.HOP

    S = dsp.stft_mag(y)
    P = S * S
    freqs = np.linspace(0, sr / 2, S.shape[0])
    mdb = dsp.mel_db(P, sr, 64)

    # --- rhythm
    onset_env = dsp.onset_envelope(mdb)
    tempo, beats = dsp.tempo_and_beats(onset_env, sr, hop)
    onsets, _ = __import__("scipy.signal", fromlist=["find_peaks"]).find_peaks(onset_env, height=onset_env.mean() + 0.8 * onset_env.std(), distance=3)
    beat_times = beats * hop / sr
    ibi = np.diff(beat_times)
    steadiness = float(1 - np.clip(np.std(ibi) / (np.mean(ibi) + 1e-9), 0, 1)) if len(ibi) > 4 else None
    pulse = float(np.clip(np.mean(onset_env[beats]) / (onset_env.mean() + 1e-9) / 4, 0, 1)) if len(beats) else 0.0

    # --- harmony
    chroma = dsp.chroma(S, sr)
    key = _estimate_key(chroma.mean(axis=1))
    chroma_sync = dsp.beat_sync(chroma, beats, "median") if len(beats) > 8 else chroma[:, ::20]
    chords = _chords(chroma_sync, key)

    perc_ratio = dsp.percussive_ratio(S, 20.0, sr, hop)

    # --- loudness / dynamics
    rms_db = 10 * np.log10(P.sum(axis=0) + 1e-9)
    rms_db = rms_db - rms_db.max()
    dyn_range = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))

    # --- timbre
    total = P.sum() + 1e-12
    bands = {
        "sub_bass_<80Hz": P[freqs < 80].sum() / total,
        "bass_80-250Hz": P[(freqs >= 80) & (freqs < 250)].sum() / total,
        "low_mid_250-1k": P[(freqs >= 250) & (freqs < 1000)].sum() / total,
        "mid_1k-4k": P[(freqs >= 1000) & (freqs < 4000)].sum() / total,
        "high_4k+": P[freqs >= 4000].sum() / total,
    }
    centroid = float(((freqs[:, None] * S).sum(axis=0) / (S.sum(axis=0) + 1e-9)).mean())
    flatness = float((np.exp(np.log(S + 1e-10).mean(axis=0)) / (S.mean(axis=0) + 1e-10)).mean())
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8)))))
    mfcc = dsp.mfcc_from_mel_db(mdb)
    sections = _sections(mfcc, chroma, beats, duration, rms_db, hop, sr)
    del S, P, mdb, chroma
    gc.collect()

    features = {
        "duration_sec": round(duration, 1),
        "analyzed_sec": round(duration, 1),
        "tempo_bpm": round(tempo, 1),
        "tempo_alternatives": {"half_time": round(tempo / 2, 1), "double_time": round(tempo * 2, 1)},
        "tempo_note": "Beat trackers often lock to half/double time; judge by feel using the alternatives.",
        "beat_steadiness": round(steadiness, 2) if steadiness is not None else None,
        "onsets_per_second": round(len(onsets) / duration, 2),
        "pulse_clarity": round(pulse, 2),
        "time_signature": _time_signature(onset_env, beats),
        "key": {k: v for k, v in key.items() if k != "tonic_index"},
        "harmony": chords,
        "loudness": {
            "dynamic_range_db": round(dyn_range, 1),
            "mean_rms_db_rel_peak": round(float(rms_db.mean()), 1),
        },
        "timbre": {
            "spectral_centroid_hz": round(centroid, 0),
            "spectral_flatness": round(flatness, 4),
            "percussive_energy_ratio": round(perc_ratio, 2),
            "zero_crossing_rate": round(zcr, 3),
            "band_energy_share": {k: round(float(v), 3) for k, v in bands.items()},
        },
        "sections": sections,
    }
    return to_builtin(features)


def to_builtin(o):
    """Recursively convert numpy scalars/arrays to plain Python so results are JSON-safe."""
    if isinstance(o, dict):
        return {k: to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o
