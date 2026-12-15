"""MCP server: analyse a song, extract its style, and generate reusable prompts for similar songs."""
from __future__ import annotations

import json
import sys
from typing import Any

try:  # mcp >= 2
    from mcp.server.mcpserver import Image as _Image, MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server, Image as _Image

import os

from . import analysis, listen as listen_mod, prompts, store, style, uploads

mcp = _Server(
    "song-style",
    instructions=(
        "Tools to analyse a song's measurable features, optionally 'listen' to it with an audio model, "
        "save a style profile, and build prompts for text-to-music tools (Suno, Udio, generic). "
        "Typical flow: create_style_profile -> build_generation_prompt. "
        "Never put artist names or lyrics into prompts; capture style only."
    ),
)


async def _health(request):
    from starlette.responses import PlainTextResponse

    return PlainTextResponse("ok")


mcp.custom_route("/healthz", ["GET"])(_health)
mcp.custom_route("/upload", ["GET"])(uploads.upload_page)
mcp.custom_route("/upload", ["POST"])(uploads.upload_post)


def _resolve_profile(profile: str | dict) -> dict:
    if isinstance(profile, dict):
        return profile
    p = store.get(profile)
    if p:
        return p
    try:
        obj = json.loads(profile)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    raise ValueError(f"No saved style named '{profile}'. Use list_styles to see saved ones.")


@mcp.tool()
def analyze_audio(source: str) -> dict[str, Any]:
    """Measure a song with signal processing: tempo, key, chord progression, time signature,
    structure (sections with relative energy), loudness/dynamics and timbre (brightness, bass weight,
    percussiveness). `source` is a local file path or a direct http(s) link to an audio file
    (mp3/wav/flac/m4a/ogg). Does NOT identify instruments or genre; use listen_to_audio for that."""
    return analysis.analyze(source)


@mcp.tool()
def view_spectrogram(source: str):
    """Render a one-page 'song sheet' IMAGE you can look at: mel spectrogram with section boundaries, chromagram
    (harmony), band-energy timeline (builds/drops) and onset/loudness curves, titled with tempo/key/loop.
    Read it for: structure and where the drop is, bass weight, how dense the rhythm is, sustained pads vs plucks,
    risers, vocal/lead register, brightness. It cannot show genre names, exact instruments or lyrics."""
    from . import viz

    return _Image(path=viz.make_sheet(source), format="png")


@mcp.tool()
def listen_to_audio(source: str, focus: str = "") -> dict[str, Any]:
    """'Listen' to a song through an audio-capable model (Gemini; needs GEMINI_API_KEY) and get a structured
    description: genre, era, instruments, vocal character, production, arrangement, mood, lyric themes.
    `focus` can steer it (e.g. 'drum programming' or 'vocal processing'). If unavailable, the result says
    so and you should ask the user to describe the song instead."""
    return listen_mod.listen(source, focus)


@mcp.tool()
def create_style_profile(
    source: str,
    name: str | None = None,
    use_listening: bool = True,
    manual_notes: dict[str, Any] | None = None,
    save: bool = True,
    inspired_by: list[str] | None = None,
) -> dict[str, Any]:
    """One-shot: analyse the audio, add listening notes, and return a reusable style profile.
    `manual_notes` lets you supply/override the 'heard' fields (genre, subgenres, era_or_scene, mood,
    instruments, rhythm_feel, bass, harmony_melody, vocals, production, arrangement, lyric_themes,
    distinctive_traits) when listening is unavailable or the user describes the song. If `name` is given
    and save=True the profile is stored in the style library for later use. `inspired_by` optionally records
    who/what the song resembles (kept private, never emitted into prompts)."""
    features = analysis.analyze(source)
    heard: dict[str, Any] = {}
    listen_status = "skipped"
    if use_listening:
        res = listen_mod.listen(source)
        if res.get("available") and "notes" in res:
            heard = res["notes"]
            listen_status = f"ok ({res['model']})"
        else:
            listen_status = res.get("reason", "unavailable or unparseable")
    if manual_notes:
        heard = {**heard, **manual_notes}
        listen_status += " + manual notes"
    profile = style.build_profile(features, heard, name)
    if inspired_by:
        profile["inspired_by"] = inspired_by  # private label; stripped from every generated prompt
    saved_as = store.save(name, profile) if (name and save) else None
    return {"profile": profile, "listening_status": listen_status, "saved_as": saved_as, "raw_features": features}


@mcp.tool()
def build_generation_prompt(
    profile: str | dict[str, Any],
    target: str = "suno",
    variation: str = "close",
    theme: str | None = None,
    twist: str | None = None,
    vocal_override: str | None = None,
    extra: str | None = None,
) -> dict[str, Any]:
    """Build a ready-to-paste prompt template from a style profile (saved name or the profile object).
    target: 'suno' | 'udio' | 'generic'. variation: 'close' (faithful), 'loose' (same vibe, shifted tempo/key),
    'twist' (swap one element, set via `twist`). `theme` fills the new song's subject; `vocal_override`
    replaces the vocal description (e.g. 'warm female alto'). Returns style_prompt, exclude list,
    section-tagged lyrics skeleton, placeholders and a generic prose brief. You should then refine the
    wording and write original lyrics for the theme if asked."""
    return prompts.build(_resolve_profile(profile), target, variation, theme, twist, vocal_override, extra)


@mcp.tool()
def list_styles() -> list[dict[str, Any]]:
    """List saved style profiles (id, name, tempo, key, genre)."""
    return store.list_all()


@mcp.tool()
def get_style(name: str) -> dict[str, Any]:
    """Return one saved style profile by name."""
    p = store.get(name)
    if not p:
        raise ValueError(f"No saved style named '{name}'")
    return p


@mcp.tool()
def delete_style(name: str) -> bool:
    """Delete a saved style profile. Only call when the user asks."""
    return store.delete(name)


@mcp.tool()
def blend_styles(names: list[str], new_name: str, weights: list[float] | None = None) -> dict[str, Any]:
    """Blend 2+ saved styles into a new hybrid profile (weighted-average tempo, union of tags, dominant
    style's key/structure). Saved under `new_name`. Useful for 'a mix of song A's groove and song B's mood'."""
    profs = [_resolve_profile(n) for n in names]
    if len(profs) < 2:
        raise ValueError("Need at least two styles to blend")
    w = weights or [1.0] * len(profs)
    if len(w) != len(profs):
        raise ValueError("weights must match names")
    tot = sum(w)
    lead = profs[max(range(len(w)), key=lambda i: w[i])]
    bpm = sum(p["measured"]["tempo_bpm"] * wi for p, wi in zip(profs, w)) / tot
    heard: dict[str, Any] = {}
    for key in ("subgenres", "mood", "instruments", "distinctive_traits", "lyric_themes"):
        merged: list[str] = []
        for p in profs:
            v = p.get("heard", {}).get(key) or []
            merged += v if isinstance(v, list) else [v]
        heard[key] = list(dict.fromkeys(merged))
    for key in ("genre", "era_or_scene", "rhythm_feel", "production", "vocals", "arrangement"):
        heard[key] = lead.get("heard", {}).get(key)
    heard["genre"] = " / ".join(dict.fromkeys(str(p.get("heard", {}).get("genre")) for p in profs if p.get("heard", {}).get("genre")))
    measured = dict(lead["measured"], tempo_bpm=round(bpm, 1))
    measured["descriptors"] = list(dict.fromkeys(d for p in profs for d in p["measured"].get("descriptors", [])))
    profile = {"name": new_name, "measured": measured, "heard": heard, "has_listening_notes": True,
               "blended_from": names, "safety": lead.get("safety")}
    store.save(new_name, profile)
    return profile


@mcp.tool()
def create_style_profile_from_features(
    features: dict[str, Any],
    name: str,
    manual_notes: dict[str, Any] | None = None,
    inspired_by: list[str] | None = None,
) -> dict[str, Any]:
    """Save a style profile from features that were ALREADY measured elsewhere (e.g. by running
    `python -m song_style_mcp.analyze_cli <file>` in a sandbox next to the uploaded song). Use this when the
    audio file cannot reach this server: only the small features JSON travels. `features` is the exact JSON
    printed by that command. Add `manual_notes` for what DSP can't hear (genre, instruments, vocals, mood)."""
    for k in ("tempo_bpm", "key", "harmony", "timbre", "loudness", "onsets_per_second", "time_signature", "tempo_alternatives", "duration_sec"):
        if k not in features:
            raise ValueError(f"features is missing '{k}'; paste the full JSON from analyze_cli")
    profile = style.build_profile(features, manual_notes or {}, name)
    if inspired_by:
        profile["inspired_by"] = inspired_by
    return {"profile": profile, "saved_as": store.save(name, profile)}


@mcp.tool()
def get_upload_link() -> dict[str, Any]:
    """Give the user a link where they can upload a song file from their phone/computer. After uploading they
    get an id like 'upload:ab12cd34'; pass that as `source` to the other tools. Use this when the user wants
    a song analysed and you have no file path or direct audio URL."""
    base = (os.environ.get("PUBLIC_BASE_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "http://127.0.0.1:8000").rstrip("/")
    return {"upload_url": f"{base}/upload", "next": "Ask the user to open the link, upload the song, and send you the id it shows (or call list_uploads)."}


@mcp.tool()
def list_uploads() -> list[dict[str, Any]]:
    """List recently uploaded songs (newest first) with the `source` value to pass to other tools."""
    return uploads.list_uploads()


@mcp.tool()
def build_taste_profile(names: list[str], new_name: str = "My taste") -> dict[str, Any]:
    """Merge many saved styles (the songs the user loves) into one TASTE profile: traits that recur across
    songs are ranked first, tempo/key ranges are recorded. Use it so prompts reflect the user's overall taste
    rather than one song. Then pass new_name to build_generation_prompt."""
    from collections import Counter

    profs = [_resolve_profile(n) for n in names]
    if len(profs) < 2:
        raise ValueError("Need at least two styles")
    bpms = [p["measured"]["tempo_bpm"] for p in profs]
    counts: dict[str, Counter] = {k: Counter() for k in ("subgenres", "mood", "instruments", "distinctive_traits", "lyric_themes", "descriptors")}
    for p in profs:
        h, m = p.get("heard", {}), p["measured"]
        for k in counts:
            vals = m.get("descriptors", []) if k == "descriptors" else h.get(k) or []
            for v in (vals if isinstance(vals, list) else [vals]):
                counts[k][str(v).strip().lower()] += 1
    ranked = {k: [t for t, _ in c.most_common()] for k, c in counts.items()}
    common = {k: [t for t, n in c.most_common() if n >= 2] for k, c in counts.items()}
    genres = [str(p["heard"]["genre"]) for p in profs if p.get("heard", {}).get("genre")]
    median_bpm = sorted(bpms)[len(bpms) // 2]
    heard = {k: ranked[k] for k in ("subgenres", "mood", "instruments", "distinctive_traits", "lyric_themes")}
    heard["genre"] = " / ".join(dict.fromkeys(genres))
    for key in ("vocals", "production", "rhythm_feel", "era_or_scene", "arrangement"):
        heard[key] = next((p["heard"][key] for p in profs if p.get("heard", {}).get(key)), None)
    measured = dict(profs[0]["measured"], tempo_bpm=median_bpm, descriptors=ranked["descriptors"],
                    tempo_range=[min(bpms), max(bpms)], keys=[p["measured"]["key"] for p in profs])
    profile = {"name": new_name, "measured": measured, "heard": heard, "has_listening_notes": any(p.get("has_listening_notes") for p in profs),
               "taste_from": names, "recurring_across_songs": common,
               "inspired_by": [x for p in profs for x in p.get("inspired_by", [])], "safety": profs[0].get("safety")}
    store.save(new_name, profile)
    return profile


@mcp.prompt()
def recreate_song_style(source: str, theme: str = "", target: str = "suno") -> str:
    """Workflow prompt: analyse a song and produce a generation prompt in its style."""
    return (
        f"Analyse the song at {source} with create_style_profile (name it sensibly). "
        "If listening notes are missing, ask me for a short description to pass as manual_notes. "
        f"Then call build_generation_prompt for target '{target}' with variation 'close'"
        + (f" and theme '{theme}'" if theme else "")
        + ". Show me: (1) a 5-line summary of the style, (2) the style prompt, (3) the section skeleton, "
        "(4) two alternative variations ('loose' and 'twist'). Never include artist names or lyrics."
    )


def main() -> None:
    if "--http" in sys.argv:
        from mcp.server.transport_security import TransportSecuritySettings

        host_env = os.environ.get("RENDER_EXTERNAL_HOSTNAME") or os.environ.get("PUBLIC_HOST")
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=bool(host_env),
            allowed_hosts=[host_env, f"{host_env}:443", "127.0.0.1:*", "localhost:*"] if host_env else [],
            allowed_origins=[f"https://{host_env}"] if host_env else [],
        )
        mcp.run(
            "streamable-http",
            host=os.environ.get("HOST", "0.0.0.0"),
            port=int(os.environ.get("PORT", "8000")),
            streamable_http_path=os.environ.get("MCP_PATH", "/mcp"),  # make this a long random path: it is the connector's secret
            transport_security=security,
        )
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
