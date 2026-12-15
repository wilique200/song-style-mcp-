"""Render a one-page 'song sheet' image Claude can read: spectrogram, chroma, band energy, rhythm.

Panels (shared time axis, section boundaries overlaid):
  1 mel spectrogram (dB)      -> sections, drops, bass weight, vocal/lead range, brightness, density
  2 chromagram                -> harmony: which notes/chords hold, key centre
  3 band energy timeline      -> sub-bass / bass / mids / highs over time (builds, drops)
  4 onset strength + loudness -> rhythmic density, groove regularity, dynamics
"""
from __future__ import annotations

import os
import tempfile

import numpy as np


def make_sheet(source: str, features: dict | None = None, out_path: str | None = None, max_seconds: int = 300) -> str:
    import librosa
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from .analysis import ANALYSIS_SR, NOTE_NAMES, analyze, resolve_source

    if features is None:
        features = analyze(source)
    path, is_temp = resolve_source(source)
    try:
        y, sr = librosa.load(path, sr=ANALYSIS_SR, mono=True, duration=max_seconds)
    finally:
        if is_temp:
            os.unlink(path)

    hop = 512
    dur = len(y) / sr
    fmt = FuncFormatter(lambda s, _: f"{int(s // 60)}:{int(s % 60):02d}")
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=10000, hop_length=hop)
    Sdb = librosa.power_to_db(S, ref=np.max)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
    stft = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    bands = {"sub <80Hz": (0, 80), "bass 80-250": (80, 250), "low-mid 250-1k": (250, 1000), "mid 1-4k": (1000, 4000), "high 4k+": (4000, sr / 2)}
    t_frames = librosa.frames_to_time(np.arange(stft.shape[1]), sr=sr, hop_length=hop)
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    rms = librosa.amplitude_to_db(librosa.feature.rms(y=y, hop_length=hop)[0] + 1e-9, ref=np.max)

    fig, ax = plt.subplots(4, 1, figsize=(14, 11), sharex=True, gridspec_kw={"height_ratios": [4, 1.6, 2, 1.6]})
    k = features["key"]["label"]
    prog = " - ".join(features["harmony"]["most_common_progression"] or []) or "n/a"
    fig.suptitle(f"{features['tempo_bpm']:.0f} BPM (alt {features['tempo_alternatives']['half_time']:.0f}/{features['tempo_alternatives']['double_time']:.0f})  |  "
                 f"{k}  |  {features['time_signature']['guess']}  |  loop: {prog}  |  {int(dur // 60)}:{int(dur % 60):02d}", fontsize=12)

    im = ax[0].imshow(Sdb, aspect="auto", origin="lower", extent=[0, dur, 0, 128], cmap="magma", vmin=-70, vmax=0)
    mel_f = librosa.mel_frequencies(n_mels=128, fmax=10000)
    ticks = [f for f in (100, 250, 500, 1000, 2000, 4000, 8000) if f < mel_f[-1]]
    ax[0].set_yticks([int(np.searchsorted(mel_f, f)) for f in ticks])
    ax[0].set_yticklabels([f"{f/1000:g}k" if f >= 1000 else str(f) for f in ticks])
    ax[0].set_ylabel("Hz (mel scale)")
    ax[0].set_title("Mel spectrogram: bright = loud. Horizontal lines = sustained notes/bass; vertical = drums; fan shapes = risers/sweeps", fontsize=9, loc="left")

    ax[1].imshow(chroma, aspect="auto", origin="lower", extent=[0, dur, 0, 12], cmap="viridis")
    ax[1].set_yticks(np.arange(12) + 0.5)
    ax[1].set_yticklabels(NOTE_NAMES, fontsize=7)
    ax[1].set_ylabel("pitch class")

    band_pw = {n: stft[(freqs >= lo) & (freqs < hi)].sum(axis=0) + 1e-12 for n, (lo, hi) in bands.items()}
    common_ref = max(v.max() for v in band_pw.values())  # one shared reference so bands are comparable
    for name, pw in band_pw.items():
        e = librosa.power_to_db(pw, ref=common_ref)
        win = max(1, int(1.0 * sr / hop))
        ax[2].plot(t_frames, np.convolve(e, np.ones(win) / win, mode="same"), label=name, lw=1.2)
    ax[2].legend(ncol=5, fontsize=7, loc="lower center")
    ax[2].set_ylabel("band dB (shared ref)")
    ax[2].set_ylim(-70, 3)

    ax[3].plot(t_frames, onset / (onset.max() + 1e-9), lw=0.6, color="tab:orange", label="onset strength")
    ax2 = ax[3].twinx()
    ax2.plot(t_frames[: len(rms)], rms, lw=1.0, color="tab:blue", label="loudness dB")
    ax[3].set_ylabel("onsets")
    ax[3].xaxis.set_major_formatter(fmt)
    ax[3].set_xlabel("time")

    for s in features.get("sections", []):
        for a in ax:
            a.axvline(s["start"], color="white" if a is ax[0] else "k", lw=0.8, ls="--", alpha=0.7)
        ax[0].text(s["start"] + 0.5, 124, f"S{s['index']} {s['relative_energy']}", color="white", fontsize=8, va="top")
    ax[0].set_xlim(0, dur)
    fig.colorbar(im, ax=ax[0], pad=0.01, label="dB")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = out_path or os.path.join(tempfile.mkdtemp(), "song_sheet.png")
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out
