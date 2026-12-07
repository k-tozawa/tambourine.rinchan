"""耳と楽譜を追うところのテスト。合成したフルートの音（正弦波）を、本番と同じコード（simulate_follow.simulate）に流す。

numpy・scipy・mido が要る（requirements.txt）。無ければスキップする。
リポジトリの一番上で：python3 -m unittest discover tests
"""

import importlib.util
import os
import shutil
import tempfile
import unittest

HAS_DEPS = all(importlib.util.find_spec(m) for m in ("numpy", "scipy", "mido", "sounddevice"))

SR = 44100
LEAD_SEC = 1.0  # 吹き始める前の無音
AMP = 0.1  # 約 -23dBFS（練習の録音のフルートくらい）


def synth_flute(song, bpm, pause_before_beat=None, pause_sec=0.0):
    """きらきら星のメロディを正弦波で作る。[(拍, 鳴り始めの秒)] と波形を返す。
    pause_before_beat を渡すと、その拍の前に pause_sec 秒止まる（一時停止のテスト）。"""
    import numpy as np

    from midi_schedule import load_melody_notes

    beat_sec = 60.0 / bpm
    notes = load_melody_notes(song)
    end_beat = notes[-1][0] + 2
    total = LEAD_SEC + end_beat * beat_sec + pause_sec + 2.0
    x = np.zeros(int(total * SR))
    starts = {}
    for i, (beat, pc) in enumerate(notes):
        nxt = notes[i + 1][0] if i + 1 < len(notes) else end_beat
        length = min(nxt - beat, 2.0) * beat_sec - 0.06  # 音と音のあいだに少し息つぎ
        shift = pause_sec if pause_before_beat is not None and beat >= pause_before_beat else 0.0
        t0 = LEAD_SEC + beat * beat_sec + shift
        starts[beat] = t0
        n = int(length * SR)
        t = np.arange(n) / SR
        f = 440.0 * 2 ** ((72 + pc - 69) / 12)  # 1 オクターブ上のドから（フルートの音域）
        env = np.minimum(1.0, np.minimum(t, length - t) / 0.02)  # 立ち上がりと終わりをなめらかに
        a = int(t0 * SR)
        x[a : a + n] += AMP * env * np.sin(2 * np.pi * f * t)
    return x, beat_sec


@unittest.skipUnless(HAS_DEPS, "numpy・scipy・mido・sounddevice が要る")
class PitchTest(unittest.TestCase):
    def test_sine(self):
        import numpy as np

        from pitch import pitch_class, yin_f0

        sr = 16000
        t = np.arange(1024) / sr
        for f, pc in [(523.25, 0), (659.26, 4), (880.0, 9), (987.77, 11)]:  # ド ミ ラ シ
            f0 = yin_f0(np.sin(2 * np.pi * f * t), sr)
            self.assertAlmostEqual(f0, f, delta=f * 0.01)
            self.assertEqual(pitch_class(f0), pc)

    def test_silence_has_no_pitch(self):
        """完全な無音を、ド（約 2100Hz）と聞き違えない。"""
        import numpy as np

        from pitch import pitch_class, yin_f0

        f0 = yin_f0(np.zeros(1024), 16000)
        self.assertTrue(np.isnan(f0))
        self.assertEqual(pitch_class(f0), -1)

    def test_noise_has_no_pitch(self):
        """タンバリンの鈴のような雑音には、音程が無い。"""
        import numpy as np

        from pitch import yin_f0

        rng = np.random.default_rng(0)
        self.assertTrue(np.isnan(yin_f0(rng.standard_normal(1024), 16000)))


@unittest.skipUnless(HAS_DEPS, "numpy・scipy・mido・sounddevice が要る")
class FollowTest(unittest.TestCase):
    def setUp(self):
        import songs

        self.song = songs.load()
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_sim(self, x):
        import numpy as np
        from scipy.io import wavfile

        from simulate_follow import simulate

        path = os.path.join(self.dir, "flute.wav")
        wavfile.write(path, SR, (x * 32767).astype(np.int16))
        return simulate(path, song=self.song)

    def test_hit_count(self):
        """README の仕様どおり、きらきら星は 24 回叩く。"""
        from score_follower import ScoreFollower

        self.assertEqual(len(ScoreFollower.for_song(self.song).hit_beats), 24)

    def check(self, x, beat_sec, shift_from=None, shift=0.0):
        import numpy as np

        from score_follower import ScoreFollower

        hits, events = self.run_sim(x)
        expected = ScoreFollower.for_song(self.song).hit_beats
        first = {}
        for beat, t in hits:
            first.setdefault(beat, t)
        self.assertEqual(sorted(first), sorted(expected), "叩かなかった拍がある")

        def ideal(b):
            return LEAD_SEC + b * beat_sec + (shift if shift_from is not None and b >= shift_from else 0.0)

        err = np.array([first[b] - ideal(b) for b in expected])
        self.assertLess(np.mean(np.abs(err)), 0.15, f"ずれ {np.round(err, 2)}")
        self.assertLess(np.max(np.abs(err)), 0.5, f"ずれ {np.round(err, 2)}")
        return events

    def test_follows_score_tempo(self):
        import songs

        bpm = songs.target_bpm(self.song)
        x, beat_sec = synth_flute(self.song, bpm)
        self.check(x, beat_sec)

    def test_follows_faster_tempo(self):
        """楽譜より速く吹いても（テンポの範囲の上のほう）ついてくる。"""
        bpm = self.song.BPM_RANGE[1] - 3
        x, beat_sec = synth_flute(self.song, bpm)
        self.check(x, beat_sec)

    def test_waits_while_paused(self):
        """曲で止めると決めたフレーズ（WAIT_HEAD_PHRASES。きらきら星は 5 フレーズ目）の頭の前で 3 秒止まると、
        一時停止して待ち、吹き始めたら続きを叩く。
        決めたところ以外で止まると、止まったと分かる（1 秒）前に、次のフレーズの頭を先回りして叩いてしまう。"""
        import songs

        bpm = songs.target_bpm(self.song)
        phrase = self.song.WAIT_HEAD_PHRASES[0]
        head = self.song.MAIN_BEAT + (phrase - 1) * self.song.PHRASE_BEATS
        x, beat_sec = synth_flute(self.song, bpm, pause_before_beat=head, pause_sec=3.0)
        events = self.check(x, beat_sec, shift_from=head, shift=3.0)
        self.assertIn("paused", [ev for _, ev in events])


if __name__ == "__main__":
    unittest.main()
