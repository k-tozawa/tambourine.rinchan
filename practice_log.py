"""
practice_log.py
毎回の練習を記録する（2026-10-27）。演奏のたびに録音し、演奏する人の数字（練習レポート）と、りんちゃんの数字を
reports/history.json に残す。記録は、練習の軌跡のふり返り（practice_history.py）と、次の演奏（いつものテンポで
入る）に使う。

  りんちゃんの数字：
    rin_hits      叩いた拍の数
    rin_rehits    同じ拍を叩き直した回数（一時停止のあとなど）
    rin_adjusted  先生と決めた予定から、聞いて強さを変えた回数
    rin_offset    フルートとのずれの平均（秒、＋はりんちゃんが遅い）。そのフルートの音を聞いた拍だけで計算
    rin_offset_abs ずれの大きさの平均（秒）
"""

import threading

import numpy as np

from rin_chan import LiveRecorder


class PracticeLog:
    def __init__(self, listener, follower):
        self.follower = follower
        self.recorder = LiveRecorder(samplerate=listener.samplerate)
        listener.raw_handlers.append(self.recorder.feed)
        self.report = None
        self.making_report = False
        self.on_report = None  # レポートができたら呼ぶ関数(report)（りんちゃんが話す用）
        self._reset()
        # 練習レポートの部品は読み込みに約 3 秒かかるので、起動したらすぐ読み込んでおく（1 回目のレポートを待たせないように）
        threading.Thread(target=lambda: __import__("practice_report"), daemon=True).start()

    def _reset(self):
        self._hits = []  # (拍, 鳴るはずの時刻, 段階, 理由)
        self._onsets = {}  # 拍 → フルートのその音を聞いた時刻

    def on_event(self, event):
        if event == "started":
            self._reset()
            self.recorder.start()
        elif event == "ended":
            path = self.recorder.stop()
            if path:
                print(f"[記録] 録音を保存しました: {path}")
                threading.Thread(target=self._finish, args=(path, self.robot_stats()), daemon=True).start()
        elif event == "abandoned":
            self.cancel()  # 前奏の聞き違いだったので、記録しない

    def cancel(self):
        """「もう一回」などで、今の演奏を記録しない。"""
        self.recorder.cancel()
        self._reset()

    def add_hit(self, beat, sound_time, level, why):
        self._hits.append((beat, sound_time, level, why))

    def track(self):
        """main のループから呼ぶ。楽譜の位置を合わせ直した音（合わせどころ）の時刻を覚えておく。"""
        for onset, beat in self.follower._points:
            self._onsets[beat] = onset

    def robot_stats(self):
        beats = [h[0] for h in self._hits]
        last = {}
        for beat, t, _, _ in self._hits:
            last[beat] = t
        offsets = [last[b] - self._onsets[b] for b in last if b in self._onsets]
        stats = {
            "rin_hits": len(set(beats)),
            "rin_rehits": len(beats) - len(set(beats)),
            "rin_adjusted": sum(1 for h in self._hits if h[3] != "予定"),
        }
        if offsets:
            stats["rin_offset"] = float(np.mean(offsets))
            stats["rin_offset_abs"] = float(np.mean(np.abs(offsets)))
        return stats

    def _finish(self, path, robot):
        self.making_report = True
        try:
            from practice_report import build_report

            report = build_report(path, extra=robot, song=self.follower.song)
            # 話す文は AI に作ってもらう（使えないときは決まった文のまま。ai_coach.py）
            from ai_coach import session_speech

            ai = session_speech(report["stats"], report["good"], report["fix"])
            if ai:
                report["speech"] = ai
            self.report = report
            print(self.report["text"])
            print(f"[記録] りんちゃんのひとこと{'（AI）' if ai else ''}：{report['speech']}")
            from practice_history import write_page

            print(f"[記録] 練習の軌跡のページを作り直しました: {write_page()}")
            if self.on_report:
                self.on_report(self.report)
        except Exception as e:  # レポートが作れなくても、演奏は止めない  # noqa: BLE001
            print(f"[記録] 練習レポートを作れませんでした: {e}")
        finally:
            self.making_report = False


def usual_bpm(history, song, recent=5):
    """前回までのこの曲の練習の、演奏する人のいつものテンポ（直近 recent 回のテンポの平均の中央値）。
    記録が 2 回未満なら None。"""
    from practice_report import same_song, session_order

    names = sorted((n for n in history if "bpm_mean" in history[n] and same_song(history[n], song)), key=session_order)[
        -recent:
    ]
    if len(names) < 2:
        return None
    return float(np.median([history[n]["bpm_mean"] for n in names]))
