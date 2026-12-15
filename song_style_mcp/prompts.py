"""Turn a style profile into generation prompts for text-to-music tools.

Output is a *template*: the style fields come from the analysed song, the
{{placeholders}} are what the user changes per new song (theme, title, twist).
Artist names and lyrics are never included.
"""
from __future__ import annotations

import re

TARGET_LIMITS = {"suno": 1000, "udio": 300, "generic": 2000}  # soft character budgets

VARIATIONS = {
    "close": "Stay as close to the reference style as possible.",
    "loose": "Keep the vibe and instrumentation, but change tempo/key slightly and vary the arrangement.",
    "twist": "Keep the core identity but swap one major element (set via `twist`) to get something fresh.",
}

_ARTIST_GUARD = re.compile(r"\b(sounds? like|in the style of|by)\s+[A-Z][\w'’.-]+(\s+[A-Z][\w'’.-]+)*")


def _clean(text: str, banned: tuple[str, ...] = ()) -> str:
    text = _ARTIST_GUARD.sub("", text)
    for name in banned:
        text = re.sub(re.escape(name), "", text, flags=re.I)
    return re.sub(r"\s{2,}", " ", text).strip(" ,;")


def _flat(v) -> list[str]:
    if v is None or v == "":
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return [f"{k}: {x}" for k, x in v.items() if x not in (None, "", [])]
    return [str(i) for i in v]


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for i in items:
        k = i.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(i.strip())
    return out


def _vocal_line(heard: dict, override: str | None) -> str:
    if override:
        return override
    v = heard.get("vocals") or {}
    if isinstance(v, dict) and v.get("present") is False:
        return "instrumental"
    if isinstance(v, dict):
        bits = [v.get("type"), v.get("timbre"), v.get("delivery"), v.get("language"), v.get("processing")]
        return ", ".join(b for b in bits if b)
    return str(v) if v else ""


def _bpm_phrase(m: dict, variation: str) -> str:
    bpm = m.get("tempo_bpm")
    if not bpm:
        return ""
    if variation == "close":
        return f"{round(bpm)} BPM"
    return f"around {round(bpm / 5) * 5} BPM"


def _lyrics_skeleton(structure: list[dict]) -> str:
    if not structure:
        return "[Intro]\n[Verse 1]\n{{lyrics or theme}}\n[Chorus]\n[Verse 2]\n[Chorus]\n[Bridge]\n[Final Chorus]\n[Outro]"
    tags = []
    n_verse = 0
    high_seen = False
    for i, s in enumerate(structure):
        e = s["energy"]
        if i == 0 and e != "high":
            tags.append("[Intro]")
        elif i == len(structure) - 1 and e == "low":
            tags.append("[Outro]")
        elif e == "high":
            tags.append("[Final Chorus]" if high_seen and i >= len(structure) - 2 else "[Chorus]")
            high_seen = True
        elif e == "low" and 0 < i < len(structure) - 1 and high_seen:
            tags.append("[Bridge]")
        else:
            n_verse += 1
            tags.append(f"[Verse {n_verse}]")
    return "\n".join(f"{t}\n{{{{section {i + 1} content}}}}" if not t.startswith(("[Intro", "[Outro")) else t for i, t in enumerate(tags))


def build(profile: dict, target: str = "suno", variation: str = "close", theme: str | None = None,
          twist: str | None = None, vocal_override: str | None = None, extra: str | None = None) -> dict:
    target = target if target in TARGET_LIMITS else "generic"
    variation = variation if variation in VARIATIONS else "close"
    m, h = profile.get("measured", {}), profile.get("heard", {})

    genre = _flat(h.get("genre")) + _flat(h.get("subgenres"))
    era = _flat(h.get("era_or_scene"))
    mood = _flat(h.get("mood"))
    instruments = _flat(h.get("instruments"))[:8]
    traits = _flat(h.get("distinctive_traits"))[:5]
    rhythm = _flat(h.get("rhythm_feel"))
    production = _flat(h.get("production"))
    measured = _flat(m.get("descriptors"))

    key_bit = m.get("key") if variation == "close" else None
    tags = _dedupe(
        genre + era + mood
        + [_bpm_phrase(m, variation)]
        + ([key_bit] if key_bit else [])
        + instruments + rhythm + production + traits + measured
    )
    voc = _vocal_line(h, vocal_override)
    if voc:
        tags.insert(min(len(tags), 6), voc)
    if twist and variation == "twist":
        tags.insert(2, twist)
    if extra:
        tags.append(extra)
    banned = tuple(n for n in (profile.get("inspired_by") or []) if n)
    tags = [c for c in (_clean(t, banned) for t in tags) if c]

    limit = TARGET_LIMITS[target]
    style_prompt, used = "", []
    for t in tags:
        trial = ", ".join(used + [t])
        if len(trial) > limit:
            break
        used.append(t)
    style_prompt = ", ".join(used)

    prog = m.get("chord_progression")
    arrangement = _flat(h.get("arrangement"))
    skeleton = _lyrics_skeleton(m.get("structure") or [])

    exclude = []
    if voc == "instrumental":
        exclude.append("vocals")
    if variation != "twist" and h.get("vocals", {}).get("present") is False:
        exclude.append("lead vocals")

    template = {
        "style_prompt": style_prompt,
        "negative_or_exclude": ", ".join(exclude) or None,
        "lyrics_or_structure_template": skeleton if target in ("suno", "generic") else None,
        "placeholders": {
            "theme": theme or "{{theme: what the new song is about}}",
            "title": "{{title}}",
            "twist": twist or "{{optional twist: e.g. swap the lead instrument, change the mood}}",
        },
        "target": target,
        "variation": variation,
        "variation_rule": VARIATIONS[variation],
        "length_note": f"style_prompt is {len(style_prompt)} chars (budget {limit} for {target}).",
    }

    brief = [
        f"Write a new original song about: {theme or '{{theme}}'}.",
        f"Production brief: {style_prompt}.",
    ]
    if prog:
        brief.append(f"Harmonic backbone to imitate (relative to the key): {' - '.join(prog)}.")
    if arrangement:
        brief.append("Arrangement: " + "; ".join(arrangement[:2]))
    brief.append(VARIATIONS[variation])
    brief.append("Do not name or imitate any specific artist, melody or lyric; capture the style only.")
    template["generic_brief"] = " ".join(brief)
    return template
