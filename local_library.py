"""Create a playlist from an existing Navidrome library, entirely offline."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
import unicodedata


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold()
                    .replace("’", "'").split())


def recording(track):
    return key(track["artist"]), key(track["title"])


class Index:
    """Index once, then resolve each listen against only its possible recordings."""

    def __init__(self, tracks):
        self.entries = defaultdict(list)
        for track in tracks:
            artist, title = recording(track)
            if artist and title:
                self.entries[artist, title].append(track)

    def match(self, row):
        seconds = (row.get("duration_ms") or 0) / 1000
        album = key(row.get("album"))
        matches = []
        for track in self.entries.get(recording(row), ()):
            same_album = album and album == key(track.get("album"))
            difference = abs(seconds - track["duration"])
            if seconds > 0 and math.isfinite(seconds):
                if not difference <= 5:
                    continue
            elif not same_album:
                continue
            matches.append(((not same_album, difference, track["id"]), track))
        return min(matches, key=lambda item: item[0])[1] if matches else None

    def ranked(self, rows):
        counts = defaultdict(int)
        songs = {}
        for row in rows:
            track = self.match(row)
            if track is not None:
                identity = recording(track)
                songs.setdefault(identity, track)
                counts[identity] += int(row["plays"])
        return [(songs[k], counts[k]) for k in sorted(counts, key=counts.get, reverse=True)]


def catalog(database, root, library_id):
    root = root.resolve(strict=True)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        query = """SELECT id, path, artist, title, album, duration FROM media_file
                   WHERE library_id = ? AND NOT missing AND duration > 0 ORDER BY id"""
        for row in db.execute(query, (library_id,)):
            name = row["path"]
            if not name or re.search(r"[\r\n]|_(?:thread|tmp)\d+_\d+\.", name):
                continue
            path = (root / name).resolve()
            if path.is_relative_to(root) and not re.search(r"[\r\n]", str(path)) and path.is_file():
                yield dict(row, path=path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("music", type=Path)
    parser.add_argument("chart", type=Path)
    parser.add_argument("playlist", type=Path)
    parser.add_argument("--library-id", type=int, default=1)
    parser.add_argument("--range", choices=["7d", "30d"], default="7d")
    args = parser.parse_args()
    rows = json.loads(args.chart.read_text(encoding="utf-8"))[args.range]
    ranked = Index(catalog(args.database, args.music, args.library_id)).ranked(rows)
    if not ranked:
        parser.error("No playable matches for this chart and library")
    if args.playlist.suffix.lower() != ".m3u8":
        parser.error("Choose a new .m3u8 file")
    with args.playlist.open("x", encoding="utf-8") as output:
        output.write("#EXTM3U\n")
        for song, _ in ranked:
            output.write(str(song["path"]) + "\n")
    print(f"{len(ranked)} local songs covering {sum(n for _, n in ranked)} plays")


if __name__ == "__main__":
    main()
