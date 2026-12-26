# Spotifier

To use this just run:

```bash
pip install -r requirements.txt
python main.py --auth
python main.py --download
```

## Build a recent playlist offline

Use Python 3.10+ and the local Navidrome database to match a listening chart
against existing files in one pass. No downloads, account credentials, or extra
packages are needed for this command.

```sh
python local_library.py navidrome.db songs chart.json week.m3u8 --range 7d
```

The input is a UTF-8 JSON object with a `7d` or `30d` array of chart entries.
For example, a weekly chart might contain this entry.

```json
{"7d":[{"artist":"Example Band","title":"Example Song","album":"Example Album","duration_ms":180000,"plays":6}]}
```

The default library ID is 1. Use `--library-id` to select another. The database
must have Navidrome's `media_file` table with `library_id` and `missing` columns.
Artist and title must match after normalising case, Unicode and whitespace.
Durations must agree within five seconds. Without duration, the album must match.
The playlist uses absolute paths, combines plays for repeated artist/title pairs
and skips missing files. Choose a new output filename for each run.
