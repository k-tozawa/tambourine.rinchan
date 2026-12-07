"""
dynamics.py
タンバリンを叩く強さを決める（2026-10-26）。

フルートの先生と決めた強弱の付け方（曲の決めごとの PHRASE_PLAN。songs/kirakiraboshi.py）を土台にして、フレーズの中の打はその予定の強さで叩く。
フルートの吹き方が予定とはっきり違うときだけ、聞いた音に合わせて 1 段階変える。

  - 1 打ずつ「直前 0.5 秒の音量」で決めると、音の変わり目や息つぎで 5〜8dB もばらつき、フレーズどうしの差
    （3 と 4 で約 7dB）より大きくなって、強弱がごちゃごちゃになったため（2026-10-26 の録音）
  - 「普通」の予定のフレーズで聞こえた音の大きさ（音程のある音の中央値）を、その日の「普通」の基準にする
  - そのフレーズの音の大きさが、予定から期待される大きさ（基準 ＋ LEVEL_OFFSET_DB）より DEVIATION_DB 以上
    大きければ 1 段階強く、小さければ 1 段階弱く叩く。基準がまだ無いとき（1 フレーズ目）は予定どおり
"""

import numpy as np

from robot_config import LEVEL_STRENGTH, STRENGTH_LEVELS

LEVELS = [
    name for name, _, _ in STRENGTH_LEVELS if name != "弱"
]  # 強い順（強・普通・超弱）。弱はこだまの 1 打目だけで、変えない
LEVEL_OFFSET_DB = {
    "強": 4.0,
    "普通": 0.0,
    "弱": -2.0,
    "超弱": -4.0,
}  # 「普通」の基準から見た、予定ごとの期待される大きさ
DEVIATION_DB = (
    6.0  # 2026-10-29：4dB だと、1〜2 小節目を大きめに吹いただけで 5〜6 小節目の強が普通に下がり、こだまがぼやけた
)
MIN_FRAMES = 10  # そのフレーズで、これだけ音程のある音を聞くまでは予定どおり（約 0.2 秒）


def phrase_of(song, beat):
    """拍 beat が何フレーズ目か（本編の前なら None）。"""
    if beat is None or beat < song.MAIN_BEAT:
        return None
    return int((beat - song.MAIN_BEAT) // song.PHRASE_BEATS) + 1


def planned_level(song, beat):
    """拍 beat を叩く、先生と決めた予定の段階。フレーズの中の打は等間隔として、何打目かを決める
    （きらきら星は 8 拍に 4 打なので 2 拍ごと）。"""
    phrase = phrase_of(song, beat)
    plan = song.PHRASE_PLAN.get(phrase)
    if not plan:
        return "普通"
    i = int(((beat - song.MAIN_BEAT) % song.PHRASE_BEATS) // (song.PHRASE_BEATS / len(plan)))
    return plan[min(i, len(plan) - 1)]


class Dynamics:
    def __init__(self, song):
        self.song = song
        self.reset()

    def reset(self):
        self._phrase_db = {}  # フレーズ番号 → そのフレーズで聞いた、音程のある音の大きさ(dB)のリスト

    def add_frame(self, beat, pc, db, gated):
        """フルートの 1 フレーム（FluteListener のフレーム）と、そのときの楽譜の位置 beat。"""
        phrase = phrase_of(self.song, beat)
        if phrase is None or gated or pc < 0:
            return
        self._phrase_db.setdefault(phrase, []).append(db)

    def reference_db(self):
        """その日の「普通」の基準（「普通」の予定のフレーズで聞いた音の中央値）。まだ無ければ None。"""
        dbs = [d for p, ds in self._phrase_db.items() if set(self.song.PHRASE_PLAN.get(p, [])) == {"普通"} for d in ds]
        return float(np.median(dbs)) if len(dbs) >= MIN_FRAMES else None

    def level_for(self, beat):
        """拍 beat を叩く段階と、その理由。"""
        level = planned_level(self.song, beat)
        phrase = phrase_of(self.song, beat)
        dbs = self._phrase_db.get(phrase, [])
        ref = self.reference_db()
        if ref is None or len(dbs) < MIN_FRAMES or level not in LEVELS:
            return level, "予定"
        dev = float(np.median(dbs)) - (ref + LEVEL_OFFSET_DB[level])
        i = LEVELS.index(level)
        if dev > DEVIATION_DB and i > 0:
            return LEVELS[i - 1], f"予定より大きく吹いている（{dev:+.0f}dB）"
        if dev < -DEVIATION_DB and i < len(LEVELS) - 1:
            return LEVELS[i + 1], f"予定より小さく吹いている（{dev:+.0f}dB）"
        return level, "予定"

    def strength_for(self, beat):
        """拍 beat を叩く強さ(0-100)。"""
        return LEVEL_STRENGTH[self.level_for(beat)[0]]
