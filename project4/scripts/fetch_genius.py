import os
import re
import time

import lyricsgenius
import pandas as pd

genius = lyricsgenius.Genius(os.environ["GENIUS_ACCESS_TOKEN"], timeout=15, retries=3, remove_section_headers=False)

songs = pd.read_csv("songs.csv")

files_available = os.listdir("documents")


def slugify(title: str) -> str:
    return re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE).strip("-")


for _, row in songs.iterrows():
    title = row["title"]
    album = row["album"]
    artist = "Taco Hemingway"

    slug = slugify(f"{artist} {album} {title}")
    if f"{slug}.md" in files_available:
        print(f"Skipping {title} as it already exists.")
        continue
    try:
        song = genius.search_song(title, artist)

        if not song:
            print(f"Not found: {title}")
            continue

        results = {
            "title": title,
            "artist": artist,
            "matched_title": song.title,
            "matched_artist": song.artist,
            "lyrics": song.lyrics,
            "url": song.url,
        }

        with open(f"documents/{slug}.md", "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n")
            f.write(f"**Artist:** {artist}\n\n")
            f.write(f"**Album:** {album}\n\n")
            f.write(f"**URL:** {song.url}\n\n")
            f.write("## Lyrics\n\n")
            f.write(song.lyrics)

    except Exception as e:
        print(f"Error with {title}: {e}")

    time.sleep(1)
