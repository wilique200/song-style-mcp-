"""Turn raw features (+ optional listening notes) into a compact, reusable style profile."""
from __future__ import annotations


def _tempo_word(bpm: float) -> str:
    if bpm < 66:
        return "very slow"
    if bpm < 90:
        return "slow"
    if bpm < 110:
        return "mid-tempo"
    if bpm < 130:
        return "upbeat"
    if bpm < 160:
        return "fast"
    return "very fast"


def _brightness_word(centroid: float) -> str:
    if centroid < 1400:
        return "dark, warm"
    if centroid < 2200:
        return "balanced, warm-leaning"
    if centroid < 3200:
        return "bright"
    return "very bright, airy"


def _dynamics_word(dr: float) -> str:
    if dr < 12:
        return "heavily compressed, loud and consistent"
    if dr < 20:
        return "moderate dynamics"
    return "wide dynamics, quiet-to-loud contrast"


def _groove_word(onsets_per_sec: float, perc: float) -> str:
    if perc < 0.15:
        return "sparse, ambient, non-percussive"
    if onsets_per_sec < 2.0:
        return "spacious, laid-back groove"
    if onsets_per_sec < 4.0:
        return "steady, driving groove"
    return "busy, dense rhythmic texture"


def _bass_word(shares: dict) -> str:
    low = shares.get("sub_bass_<80Hz", 0) + shares.get("bass_80-250Hz", 0)
    if low > 0.55:
        return "bass-heavy, deep low end"
    if low > 0.35:
        return "solid low end"
    return "light low end, guitar/keys/vocal-forward"


def build_profile(features: dict, listening: dict | None = None, name: str | None = None) -> dict:
    t = features["timbre"]
    bpm = features["tempo_bpm"]
    mode = features["key"]["mode"]
    shares = t["band_energy_share"]
    measured_descriptors = [
        _tempo_word(bpm),
        _groove_word(features["onsets_per_second"], t["percussive_energy_ratio"]),
        _brightness_word(t["spectral_centroid_hz"]),
        _bass_word(shares),
        _dynamics_word(features["loudness"]["dynamic_range_db"]),
        "major-key, uplifting tonality" if mode == "major" else "minor-key, moodier tonality",
    ]
    secs = features.get("sections") or []
    structure = [
        {"section": s["index"], "start": s["start"], "end": s["end"], "energy": s["relative_energy"]}
        for s in secs
    ]
    profile = {
        "name": name,
        "measured": {
            "tempo_bpm": bpm,
            "tempo_alternatives": features["tempo_alternatives"],
            "key": features["key"]["label"],
            "key_confidence": features["key"]["confidence"],
            "key_alternatives": {"relative_key": features["key"]["relative_key"], "ambiguous": features["key"]["relative_key_ambiguous"]},
            "time_signature": features["time_signature"]["guess"],
            "chord_progression": features["harmony"]["most_common_progression"],
            "duration_sec": features["duration_sec"],
            "structure": structure,
            "descriptors": measured_descriptors,
        },
        "heard": listening or {},
        "has_listening_notes": bool(listening),
        "caveats": [
            "Section energy is relative within this song; labels like chorus/verse in prompts are guesses from energy.",
            "Tempo may be half/double time; key may be the relative major/minor (see measured.key_alternatives).",
        ],
        "safety": "Profile contains style attributes only: no lyrics, no artist or song names.",
    }
    return profile
