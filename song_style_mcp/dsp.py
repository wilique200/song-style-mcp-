"""Lightweight DSP in numpy/scipy only (no librosa/numba/sklearn), sized for a 512 MB server."""
from __future__ import annotations

import numpy as np
from scipy.fft import dct
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, get_window

SR = 16000
N_FFT = 2048
HOP = 512


def stft_mag(y: np.ndarray, n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    """Magnitude STFT (bins x frames), float32, computed in small chunks to bound memory."""
    y = np.pad(y.astype(np.float32), n_fft // 2, mode="reflect")
    win = get_window("hann", n_fft, fftbins=True).astype(np.float32)
    n = 1 + (len(y) - n_fft) // hop
    out = np.empty((n_fft // 2 + 1, n), dtype=np.float32)
    ar = np.arange(n_fft)[None, :]
    for s in range(0, n, 256):
        e = min(n, s + 256)
        idx = np.arange(s, e)[:, None] * hop + ar
        out[:, s:e] = np.abs(np.fft.rfft(y[idx] * win, axis=1)).T.astype(np.float32)
    return out


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_centers(n_mels: int, fmax: float) -> np.ndarray:
    return _mel_to_hz(np.linspace(_hz_to_mel(0), _hz_to_mel(fmax), n_mels + 2))[1:-1]


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    pts = _mel_to_hz(np.linspace(_hz_to_mel(0), _hz_to_mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(c - lo, 1e-9)
        dn = (hi - freqs) / max(hi - c, 1e-9)
        fb[i] = np.maximum(0, np.minimum(up, dn))
    fb /= np.maximum(fb.sum(axis=1, keepdims=True), 1e-9)
    return fb


def power_db(x: np.ndarray, top_db: float = 80.0) -> np.ndarray:
    db = 10.0 * np.log10(np.maximum(x, 1e-10))
    return np.maximum(db, db.max() - top_db).astype(np.float32)


def mel_db(P: np.ndarray, sr: int, n_mels: int = 64, fmax: float | None = None) -> np.ndarray:
    return power_db(mel_filterbank(sr, N_FFT, n_mels, fmax) @ P)


def chroma(S: np.ndarray, sr: int, fmin: float = 100.0, fmax: float = 5000.0) -> np.ndarray:
    """12 x frames pitch-class energy from the magnitude spectrogram."""
    freqs = np.linspace(0, sr / 2, S.shape[0])
    ok = (freqs >= fmin) & (freqs <= fmax)
    pc = np.round(12 * np.log2(np.maximum(freqs, 1e-9) / 440.0) + 69).astype(int) % 12
    C = np.zeros((12, S.shape[0]), dtype=np.float32)
    C[pc[ok], np.nonzero(ok)[0]] = 1.0
    ch = C @ S
    return ch / np.maximum(ch.max(axis=0, keepdims=True), 1e-9)


def onset_envelope(mdb: np.ndarray) -> np.ndarray:
    d = np.maximum(0.0, np.diff(mdb, axis=1)).mean(axis=0)
    return np.concatenate([[0.0], d]).astype(np.float32)


def tempo_and_beats(onset: np.ndarray, sr: int = SR, hop: int = HOP) -> tuple[float, np.ndarray]:
    fps = sr / hop
    o = onset - onset.mean()
    n = len(o)
    f = np.fft.rfft(o, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-9)
    lags = np.arange(1, n)
    bpm = 60.0 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 1.0) ** 2)
    score = ac[1:] * prior
    mask = (bpm >= 50) & (bpm <= 200)
    best = lags[mask][np.argmax(score[mask])]
    # refine to a fractional lag with parabolic interpolation
    b = int(best)
    if 1 < b < n - 1:
        a0, a1, a2 = ac[b - 1], ac[b], ac[b + 1]
        den = a0 - 2 * a1 + a2
        shift = 0.5 * (a0 - a2) / den if abs(den) > 1e-9 else 0.0
        period = b + float(np.clip(shift, -0.5, 0.5))
    else:
        period = float(b)
    tempo = 60.0 * fps / period

    # Ellis-style dynamic-programming beat tracker
    p = int(round(period))
    z = o / (o.std() + 1e-9)
    w = np.exp(-0.5 * (np.arange(-p, p + 1) / (p / 32.0)) ** 2)
    local = np.convolve(z, w, mode="same")
    win = np.arange(-2 * p, -p // 2)
    pen = -100.0 * (np.log(-win / period)) ** 2
    score_arr = np.zeros(n)
    back = -np.ones(n, dtype=int)
    for i in range(n):
        cand = i + win
        valid = cand >= 0
        if valid.any():
            s = score_arr[cand[valid]] + pen[valid]
            j = int(np.argmax(s))
            score_arr[i] = local[i] + s[j]
            back[i] = cand[valid][j]
        else:
            score_arr[i] = local[i]
    tail = max(0, n - 2 * p)
    i = tail + int(np.argmax(score_arr[tail:]))
    beats = [i]
    while back[i] >= 0:
        i = back[i]
        beats.append(i)
    return float(tempo), np.array(beats[::-1], dtype=int)


def beat_sync(feat: np.ndarray, beats: np.ndarray, how: str = "mean") -> np.ndarray:
    edges = np.unique(np.concatenate([[0], beats, [feat.shape[1]]]))
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = feat[:, a:b]
        out.append(np.median(seg, axis=1) if how == "median" else seg.mean(axis=1))
    return np.stack(out, axis=1)


def segment_boundaries(feats: np.ndarray, k: int, kernel: int = 8, min_gap: int = 8) -> list[int]:
    """Checkerboard-kernel novelty on a self-similarity matrix of beat-synchronous features -> boundary beat indices."""
    X = feats.T
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    ssm = X @ X.T
    L = min(kernel, max(2, ssm.shape[0] // 6))
    g = np.exp(-0.5 * (np.linspace(-1, 1, 2 * L) / 0.5) ** 2)
    K = np.outer(g, g) * np.sign(np.outer(np.arange(2 * L) - L + 0.5, np.arange(2 * L) - L + 0.5))
    pad = np.pad(ssm, L, mode="edge")
    nov = np.array([(K * pad[i : i + 2 * L, i : i + 2 * L]).sum() for i in range(ssm.shape[0])])
    nov = np.maximum(nov, 0)
    peaks, _ = find_peaks(nov, distance=min_gap)
    top = peaks[np.argsort(nov[peaks])[::-1][: max(0, k - 1)]]
    return sorted(int(t) for t in top)


def percussive_ratio(S: np.ndarray, seconds: float = 20.0, sr: int = SR, hop: int = HOP) -> float:
    """Median-filter HPSS (hard mask) on a short mid-song excerpt; energy share assigned to percussive."""
    w = int(seconds * sr / hop)
    a = max(0, (S.shape[1] - w) // 2)
    ex = S[:512, a : a + w]  # up to ~4 kHz
    H = median_filter(ex, size=(1, 17))
    Pc = median_filter(ex, size=(17, 1))
    perc_mask = Pc > H
    e = ex.astype(np.float64) ** 2
    return float(e[perc_mask].sum() / (e.sum() + 1e-12))


def mfcc_from_mel_db(mdb: np.ndarray, n: int = 13) -> np.ndarray:
    return dct(mdb, axis=0, type=2, norm="ortho")[:n]
