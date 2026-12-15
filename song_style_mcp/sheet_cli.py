"""Make the song-sheet PNG next to the audio file (upload the PNG to Claude)."""
import sys

from .viz import make_sheet

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m song_style_mcp.sheet_cli <audio file> <out.png>")
    print(make_sheet(sys.argv[1], out_path=sys.argv[2]))
