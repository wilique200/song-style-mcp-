"""Run next to the audio file: prints features JSON to paste into create_style_profile_from_features."""
import json
import sys

from .analysis import analyze

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m song_style_mcp.analyze_cli <audio file>")
    print(json.dumps(analyze(sys.argv[1])))

# Spectrogram sheet: python -m song_style_mcp.sheet_cli <audio> <out.png>
