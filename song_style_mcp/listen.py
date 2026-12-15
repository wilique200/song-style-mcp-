"""Optional 'ears': ask an audio-capable model to describe what the DSP cannot
(instruments, genre, vocal character, production, mood, lyric themes).

Claude itself cannot receive audio over MCP, so this tool calls Gemini's audio
understanding and returns a structured description. Set GEMINI_API_KEY to enable.
If it is not set, the server still works from signal analysis and Claude can ask
the user for a short description of the song to fill the `heard` fields.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re

from .analysis import resolve_source

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
INLINE_LIMIT_MB = 18

PROMPT = """You are a music analyst helping a producer recreate a *style* (not a song).
Listen to the audio and answer as strict JSON with exactly these keys:
{
 "genre": "primary genre",
 "subgenres": ["..."],
 "era_or_scene": "e.g. 'early 2000s UK garage', 'modern bedroom pop'",
 "mood": ["3-5 mood words"],
 "instruments": ["every distinct instrument/sound you hear, most prominent first"],
 "rhythm_feel": "drum pattern, groove, swing, notable rhythmic devices",
 "bass": "bass sound and role",
 "harmony_melody": "melodic character, hook style, harmonic color",
 "vocals": {"present": true/false, "type": "lead/backing/group/choir", "timbre": "describe timbre and range without naming any real singer", "delivery": "sung/rapped/whispered/belted, ornamentation", "language": "language", "processing": "autotune, reverb, doubling, etc."},
 "production": "mix and sound-design traits: space, saturation, tape, sidechain, lo-fi, polish, stereo width",
 "arrangement": "how the song builds and releases; what enters/exits and when",
 "lyric_themes": ["abstract themes only"],
 "distinctive_traits": ["the 3-5 things that make this recognisable as a style"]
}
Rules: never name any real artist, band, producer or song. Never quote lyrics. Return JSON only."""


def listen(source: str, focus: str = "") -> dict:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return {
            "available": False,
            "reason": "GEMINI_API_KEY not set. Signal analysis still works. Ask the user for a short description (genre, instruments, vocals, mood) and pass it as `manual_notes`.",
        }
    import httpx

    path, is_temp = resolve_source(source)
    try:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        if size_mb > INLINE_LIMIT_MB:
            return {"available": False, "reason": f"File is {size_mb:.0f} MB; inline limit is {INLINE_LIMIT_MB} MB. Trim to a 1-3 minute excerpt (e.g. ffmpeg -ss 30 -t 120 -i in.mp3 out.mp3)."}
        mime = mimetypes.guess_type(path)[0] or "audio/mpeg"
        data = base64.b64encode(open(path, "rb").read()).decode()
    finally:
        if is_temp:
            os.unlink(path)

    prompt = PROMPT + (f"\nExtra focus from the user: {focus}" if focus else "")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": mime, "data": data}}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    r = httpx.post(url, params={"key": key}, json=body, timeout=180)
    r.raise_for_status()
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return {"available": True, "model": GEMINI_MODEL, "notes": json.loads(text)}
    except json.JSONDecodeError:
        return {"available": True, "model": GEMINI_MODEL, "notes_raw": text}
