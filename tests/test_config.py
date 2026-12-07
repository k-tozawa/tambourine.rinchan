"""設定の読み込みと、曲・叩き方の決めごとのテスト（numpy などが無くても動く）。

リポジトリの一番上で：python3 -m unittest discover tests
"""

import importlib.util
import os
import tempfile
import unittest

import songs
from robot_config import HIT_SHAPES, LEVEL_STRENGTH, STRENGTH_LEVELS, level_of


class LoadEnvTest(unittest.TestCase):
    """.env の読み方（ai_coach.py と mimi_client.py の _load_env）。"""

    KEYS = ("RIN_TEST_PLAIN", "RIN_TEST_HASH", "RIN_TEST_COMMENT", "RIN_TEST_TAB", "RIN_TEST_QUOTED", "RIN_TEST_OFF")

    def setUp(self):
        for k in self.KEYS:
            os.environ.pop(k, None)
        fd, self.path = tempfile.mkstemp(suffix=".env")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(
                "RIN_TEST_PLAIN=abc\n"
                "RIN_TEST_HASH=abc#123\n"  # 値の中の # は残す
                "RIN_TEST_COMMENT=xyz     # Claude を使うなら ANTHROPIC_API_KEY\n"  # README の古い例の書き方
                "RIN_TEST_TAB=tab\t# メモ\n"
                'RIN_TEST_QUOTED="q"\n'
                "# RIN_TEST_OFF=no\n"
            )

    def tearDown(self):
        os.remove(self.path)
        for k in self.KEYS:
            os.environ.pop(k, None)

    def test_ai_coach(self):
        import ai_coach

        ai_coach._load_env(self.path)
        self.assertEqual(os.environ["RIN_TEST_PLAIN"], "abc")
        self.assertEqual(os.environ["RIN_TEST_HASH"], "abc#123")
        self.assertEqual(os.environ["RIN_TEST_COMMENT"], "xyz")
        self.assertEqual(os.environ["RIN_TEST_TAB"], "tab")
        self.assertEqual(os.environ["RIN_TEST_QUOTED"], "q")
        self.assertNotIn("RIN_TEST_OFF", os.environ)

    def test_already_set_is_kept(self):
        """環境変数で先に決めてあれば、.env より環境変数を使う。"""
        import ai_coach

        os.environ["RIN_TEST_PLAIN"] = "from-env"
        ai_coach._load_env(self.path)
        self.assertEqual(os.environ["RIN_TEST_PLAIN"], "from-env")

    def test_missing_file(self):
        import ai_coach

        ai_coach._load_env(self.path + ".none")  # 無くても何も起きない


class StrengthTest(unittest.TestCase):
    """強さ(0-100)と、強・普通・弱・超弱の段階の対応。"""

    def test_every_level_has_a_shape(self):
        names = [name for name, _, _ in STRENGTH_LEVELS]
        self.assertEqual(set(names), set(HIT_SHAPES))
        self.assertEqual(set(names), set(LEVEL_STRENGTH))

    def test_representative_strength_maps_back(self):
        """LEVEL_STRENGTH の代表の強さで叩くと、その段階になる。"""
        for name, strength in LEVEL_STRENGTH.items():
            self.assertEqual(level_of(strength)[1], name)

    def test_range_ends(self):
        self.assertEqual(level_of(100)[1], STRENGTH_LEVELS[0][0])
        self.assertEqual(level_of(0)[1], STRENGTH_LEVELS[-1][0])

    def test_stronger_is_never_weaker(self):
        """強さを上げて、段階が弱いほうに戻ることはない。"""
        order = [level_of(s)[0] for s in range(101)]
        self.assertEqual(order, sorted(order, reverse=True))


class SongTest(unittest.TestCase):
    def test_default_song_loads(self):
        song = songs.load()
        for name in songs.REQUIRED:
            self.assertTrue(hasattr(song, name), name)
        self.assertTrue(os.path.exists(song.MIDI_PATH), song.MIDI_PATH)

    @unittest.skipUnless(importlib.util.find_spec("mido"), "mido が要る")
    def test_bpm_range(self):
        song = songs.load()
        low, high = song.BPM_RANGE
        self.assertLess(low, high)
        self.assertTrue(low <= songs.target_bpm(song) <= high)

    def test_unknown_song(self):
        with self.assertRaises(ModuleNotFoundError):  # songs/ に無い曲
            songs.load("no_such_song")


if __name__ == "__main__":
    unittest.main()
