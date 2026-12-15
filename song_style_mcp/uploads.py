"""Browser upload so a song on your phone/computer can reach a remote server.

Flow: Claude calls get_upload_link -> you open the link, pick the song -> page shows an id
-> tell Claude (or it calls list_uploads) -> tools accept source="upload:<id>".
Set SONG_STYLE_TOKEN to require a shared secret on uploads.
"""
from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse

UPLOAD_DIR = Path(os.environ.get("SONG_STYLE_UPLOADS", Path.home() / ".song_style_mcp" / "uploads"))
MAX_MB = int(os.environ.get("SONG_STYLE_MAX_UPLOAD_MB", "60"))  # per song
MAX_ZIP_MB = int(os.environ.get("SONG_STYLE_MAX_ZIP_MB", "250"))
MAX_SONGS = int(os.environ.get("SONG_STYLE_MAX_SONGS", "40"))
TOKEN = os.environ.get("SONG_STYLE_TOKEN", "")
ALLOWED = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".mp4"}

PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Upload a song</title>
<body style="font-family:system-ui;max-width:30rem;margin:2rem auto;padding:0 1rem">
<h2>Upload a song for analysis</h2>
<input id=f type=file accept="audio/*,.zip,.mp3,.wav,.flac,.m4a,.ogg"><br><small>One song, or a .zip of songs</small><br><br>
__TOKEN__<button id=b style="padding:.6rem 1rem">Upload</button>
<p id=o style="font-size:1.2rem;word-break:break-all"></p>
<script>
b.onclick=async()=>{const x=f.files[0];if(!x){o.textContent='Pick a file first';return}
o.textContent='Uploading...';const d=new FormData();d.append('file',x);
const t=document.getElementById('t');if(t)d.append('token',t.value);
const r=await fetch('/upload',{method:'POST',body:d});const j=await r.json();
o.textContent=r.ok?(j.songs?('Done. '+j.songs.length+' songs. Tell Claude: "analyse all my uploads" (or ids: '+j.songs.map(s=>'upload:'+s.id).join(', ')+')'):('Done. Tell Claude: upload:'+j.id)):('Error: '+j.error)};
</script>"""


def _clean_old(days: int = 14) -> None:
    cutoff = time.time() - days * 86400
    for p in UPLOAD_DIR.glob("*"):
        if p.is_file() and p.stat().st_mtime < cutoff:
            p.unlink(missing_ok=True)


def path_for(upload_id: str) -> str:
    if not upload_id.isalnum():
        raise ValueError("Bad upload id")
    matches = [p for p in UPLOAD_DIR.glob(f"{upload_id}.*") if p.suffix.lower() in ALLOWED]
    if not matches:
        raise FileNotFoundError(f"No upload with id {upload_id}. Ask the user to upload again.")
    return str(matches[0])


def list_uploads() -> list[dict]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return [
        {"source": f"upload:{p.stem}", "original_name": p.with_suffix(".name").read_text() if p.with_suffix(".name").exists() else None,
         "size_mb": round(p.stat().st_size / 1048576, 1)}
        for p in sorted(UPLOAD_DIR.glob("*"), key=lambda x: x.stat().st_mtime, reverse=True)
        if p.suffix.lower() in ALLOWED
    ][:60]


async def upload_page(request: Request):
    return HTMLResponse(PAGE.replace("__TOKEN__", '<input id=t type=password placeholder="access token"><br><br>' if TOKEN else ""))


async def upload_post(request: Request):
    form = await request.form()
    if TOKEN and not secrets.compare_digest(str(form.get("token", "")), TOKEN):
        return JSONResponse({"error": "bad token"}, status_code=403)
    f = form.get("file")
    if f is None or not hasattr(f, "read"):
        return JSONResponse({"error": "no file"}, status_code=400)
    ext = Path(f.filename or "").suffix.lower()
    if ext not in ALLOWED | {".zip"}:
        return JSONResponse({"error": f"unsupported type {ext or '?'}"}, status_code=400)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _clean_old()
    if ext == ".zip":
        return await _handle_zip(f)
    uid = secrets.token_hex(4)
    dest = UPLOAD_DIR / f"{uid}{ext}"
    size = await _save_stream(f, dest, MAX_MB)
    if size is None:
        return JSONResponse({"error": f"over {MAX_MB} MB"}, status_code=413)
    (UPLOAD_DIR / f"{uid}.name").write_text(Path(f.filename).name)
    return JSONResponse({"id": uid, "size_mb": round(size / 1048576, 1)})


async def _save_stream(f, dest: Path, limit_mb: int):
    size = 0
    with open(dest, "wb") as out:
        while chunk := await f.read(1 << 20):
            size += len(chunk)
            if size > limit_mb * 1048576:
                out.close()
                dest.unlink(missing_ok=True)
                return None
            out.write(chunk)
    return size


async def _handle_zip(f):
    import tempfile
    import zipfile

    tmp = Path(tempfile.mkdtemp()) / "up.zip"
    if await _save_stream(f, tmp, MAX_ZIP_MB) is None:
        return JSONResponse({"error": f"zip over {MAX_ZIP_MB} MB"}, status_code=413)
    songs, skipped = [], 0
    try:
        with zipfile.ZipFile(tmp) as z:
            for info in z.infolist():
                base = Path(info.filename).name  # never use the member path on disk (zip-slip safe)
                if info.is_dir() or not base or base.startswith(".") or "__MACOSX" in info.filename:
                    continue
                e = Path(base).suffix.lower()
                if e not in ALLOWED or info.file_size > MAX_MB * 1048576 or len(songs) >= MAX_SONGS:
                    skipped += 1
                    continue
                uid = secrets.token_hex(4)
                dest = UPLOAD_DIR / f"{uid}{e}"
                written = 0
                with z.open(info) as src, open(dest, "wb") as out:
                    while chunk := src.read(1 << 20):
                        written += len(chunk)
                        if written > MAX_MB * 1048576:  # header lied about size
                            break
                        out.write(chunk)
                if written > MAX_MB * 1048576:
                    dest.unlink(missing_ok=True)
                    skipped += 1
                    continue
                (UPLOAD_DIR / f"{uid}.name").write_text(base)
                songs.append({"id": uid, "name": base})
    except zipfile.BadZipFile:
        return JSONResponse({"error": "not a valid zip"}, status_code=400)
    finally:
        tmp.unlink(missing_ok=True)
    if not songs:
        return JSONResponse({"error": "no audio files found in the zip (mp3/wav/flac/m4a/ogg)"}, status_code=400)
    return JSONResponse({"songs": songs, "skipped": skipped})
