FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY song_style_mcp ./song_style_mcp
ENV MPLBACKEND=Agg MALLOC_ARENA_MAX=2 SONG_STYLE_LIBRARY=/data/styles.json SONG_STYLE_UPLOADS=/data/uploads
RUN mkdir -p /data
CMD ["python", "-m", "song_style_mcp", "--http"]
