# song-style-mcp

An MCP server that lets Claude **analyse a song, extract its style, and use it as a template** for prompts that
generate similar (original) songs in Suno, Udio or any text-to-music tool.

## How "listening" works
Claude can't receive audio over MCP, so the server gives it two kinds of ears:

1. **Signal analysis (always on, local, no API key):** tempo (+ half/double alternatives), key (+ relative-key warning),
   chord progression as Roman numerals, time signature, section structure with relative energy, loudness/dynamics,
   brightness, bass weight, percussiveness.
2. **Model listening (optional):** set `GEMINI_API_KEY` and `listen_to_audio` returns genre, era, instruments,
   vocal character, production, arrangement, mood and abstract lyric themes. Without a key, Claude asks you for a
   short description and passes it as `manual_notes`.

## Tools
| Tool | What it does |
|---|---|
| `analyze_audio(source)` | Raw DSP features |
| `view_spectrogram(source)` | One-page song sheet IMAGE (spectrogram, chroma, band energy, rhythm) that Claude can read |
| `create_style_profile_from_features(features, name)` | Save a profile from features measured elsewhere (`python -m song_style_mcp.analyze_cli file.mp3`) |
| `get_upload_link`, `list_uploads` | Browser upload for remote deployments |
| `build_taste_profile(names)` | Merge many saved songs into one taste profile |
| `listen_to_audio(source, focus?)` | Gemini description of what DSP can't hear |
| `create_style_profile(source, name?, manual_notes?)` | Both of the above merged into a reusable, saved style profile |
| `build_generation_prompt(profile, target, variation, theme, twist, vocal_override)` | Suno/Udio/generic prompt template. Variations: `close`, `loose`, `twist` |
| `blend_styles(names, new_name, weights?)` | Hybrid of two or more saved styles |
| `list_styles`, `get_style`, `delete_style` | Style library (`~/.song_style_mcp/styles.json`, override with `SONG_STYLE_LIBRARY`) |

Prompt `recreate_song_style(source, theme, target)` runs the whole workflow.

Prompts never contain artist names or lyrics: profiles hold style attributes only.

## Install
```bash
pip install -e .          # needs Python 3.10+ and ffmpeg (for mp3/m4a decoding)
```

**Claude Code**
```bash
claude mcp add song-style -e GEMINI_API_KEY=your_key -- python -m song_style_mcp
```

**Claude Desktop** (`claude_desktop_config.json`)
```json
{ "mcpServers": { "song-style": {
    "command": "python", "args": ["-m", "song_style_mcp"],
    "env": { "GEMINI_API_KEY": "your_key" } } } }
```

**claude.ai / mobile app:** these need a *remote* connector. Run `python -m song_style_mcp --http` behind HTTPS
(Render, Fly, etc.) and add the URL as a custom connector. A remote server can't see files on your phone, so pass
direct audio URLs (or add an upload step) as `source`.

## Test
```bash
python tests/test_e2e.py     # launches the server over stdio and calls every tool
```

## Limits (honest ones)
- Chords are triads only; key can be the relative major/minor; tempo can be half/double time.
- Section labels in the skeleton (verse/chorus) are guesses from energy, so Claude should adjust them.
- Style prompts help a generator land *near* a style; they don't clone a song, and shouldn't try to.


## Spectrogram route (no upload needed)
`python -m song_style_mcp.sheet_cli song.mp3 sheet.png` makes the song sheet locally; attach the PNG to Claude chat. Images upload fine where audio does not.
