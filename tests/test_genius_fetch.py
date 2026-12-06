"""Tests for fetch_genius_lyrics' handling of the lyrics page request."""
import os
import unittest
from unittest.mock import MagicMock, patch

import requests

from app import correction

HIT = {"result": {"title": "Song", "primary_artist": {"name": "Artist"}, "url": "https://genius.com/x"}}


def fake_genius(lyrics_side_effect=None, lyrics_value=None) -> MagicMock:
    genius = MagicMock()
    genius.search.return_value = {"hits": [HIT]}
    genius.lyrics.side_effect = lyrics_side_effect
    genius.lyrics.return_value = lyrics_value
    return genius


@patch.dict(os.environ, {"GENIUS_ACCESS_TOKEN": "token"})
class FetchGeniusLyricsTests(unittest.TestCase):
    def test_blocked_lyrics_page_returns_none(self):
        # lyricsgenius >= 3.16 raises HTTPError for e.g. a Cloudflare 403.
        genius = fake_genius(lyrics_side_effect=requests.HTTPError(403, "Forbidden"))
        with patch.object(correction.lyricsgenius, "Genius", return_value=genius), \
                self.assertLogs(correction.logger, level="WARNING") as logs:
            self.assertIsNone(correction.fetch_genius_lyrics("Artist", "Song"))
        self.assertTrue(any("could not be fetched" in line for line in logs.output))

    def test_lyrics_timeout_returns_none(self):
        genius = fake_genius(lyrics_side_effect=requests.Timeout("timed out"))
        with patch.object(correction.lyricsgenius, "Genius", return_value=genius):
            self.assertIsNone(correction.fetch_genius_lyrics("Artist", "Song"))

    def test_lyrics_are_returned(self):
        genius = fake_genius(lyrics_value="hello world")
        with patch.object(correction.lyricsgenius, "Genius", return_value=genius):
            self.assertIn("hello world", correction.fetch_genius_lyrics("Artist", "Song"))


if __name__ == "__main__":
    unittest.main()
