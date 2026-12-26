import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from local_library import Index, catalog


class LocalLibraryTests(unittest.TestCase):
    def test_matching(self):
        song = dict(id="1", artist="Café", title="Day’s End", album="Blue", duration=200)
        other = dict(song, id="2", album="Red", duration=201)
        index = Index([other, song])
        row = dict(artist="Cafe\u0301", title="DAY'S   END", album="Blue", duration_ms=201000, plays=3)
        self.assertEqual(index.ranked([row, row]), [(song, 6)])
        self.assertEqual(index.match(dict(row, duration_ms=None)), song)
        self.assertIsNone(index.match(dict(row, album="", duration_ms=None)))
        self.assertIsNone(index.match(dict(row, duration_ms=230000)))
        self.assertIsNone(index.match(dict(row, artist="Different")))

    def test_paths(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "songs"
            root.mkdir()
            database = root.parent / "catalog.db"
            db = sqlite3.connect(database)
            db.execute("CREATE TABLE media_file(id,path,artist,title,album,duration,library_id,missing)")
            for i, name in enumerate(["song.mp3", "gone.mp3", "../outside", "bad\nfile", "song_tmp1_2.mp3"]):
                if i != 1:
                    (root / name).touch()
                db.execute("INSERT INTO media_file VALUES(?,?,'A','B','C',70,1,0)", (i, name))
            db.commit()
            db.close()
            self.assertEqual([t["id"] for t in catalog(database, root, 1)], [0])
            self.assertEqual(list(catalog(database, root, 2)), [])


if __name__ == "__main__":
    unittest.main()
