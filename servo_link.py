"""
servo_link.py
サーボ（DS3225、Radxa の 11 番ピン）でタンバリンを叩く部品。
main.py の DryRunLink と同じ send_hit()/close() を持つので、差し替えて使う。

強弱は振り上げる高さでつける（height_tambourine.py。段階ごとの叩き方は robot_config.py の HIT_SHAPES）。
PWM を出す部分は servo_pwm.py の Servo を使う（servo_pwm.py は書き換えない）。
叩く動きは 0.1〜0.5 秒かかるので、別のスレッドで動かし、演奏を聞くループを止めないようにする。
"""

import queue
import threading
import time

from height_tambourine import HeightTambourine, open_servo
from robot_config import FINAL_HIT_MIN_PAST, HIT_SHAPES, level_of

PREPARE_INTERVAL = 0.5  # 構え直しはこの秒数に 1 回まで（音量が段階の境目でゆれても、棒がぴくぴくしないように）


class ServoLink:
    def __init__(self, follower):
        self._follower = follower
        self._servo = open_servo()
        self._tambourine = HeightTambourine(self._servo)
        self._queue = queue.Queue()
        self._prepared = None  # 今構えている段階
        self._last_prepare = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.prepare(50)

    def send_hit(self, beat, strength):
        strength = max(0, min(100, int(round(strength))))
        _, level, latency = level_of(strength)
        busy = "（前の打がまだ動いている）" if not self._queue.empty() else ""
        print(
            f"  {beat:4.0f}拍目  {self._follower.tempo_bpm:5.1f}BPM  HIT:{strength}（{level}、{latency:.2f}秒後に鳴る）{busy}"
        )
        final = beat >= self._follower.hit_beats[-1] - 1e-6
        self._queue.put(("hit", level, final))
        self._prepared = level  # 叩いたあとは同じ高さで構える

    def prepare(self, strength):
        """次の打の段階の高さで構えておく（構えが違うまま叩くと、構え直す分だけ遅れるため）。"""
        _, level, _ = level_of(strength)
        now = time.monotonic()
        if level == self._prepared or not self._queue.empty() or now - self._last_prepare < PREPARE_INTERVAL:
            return
        self._prepared = level
        self._last_prepare = now
        self._queue.put(("prepare", level))

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            kind, level, *rest = item
            lift, past, hold = HIT_SHAPES[level]
            if rest and rest[0]:  # 曲の最後の打は、空振りしないように少し奥を狙う
                past = max(past, FINAL_HIT_MIN_PAST)
            try:
                if kind == "prepare":
                    self._tambourine.prepare_lift(lift)
                else:
                    self._tambourine.hit_lift(lift, past=past, hold=hold)
            except OSError as e:  # PWM への書き込みに 1 回失敗しても、このあとの打は続ける
                print(f"[サーボ] 動かせませんでした: {e}")

    def close(self):
        # まだ叩いていない打は捨てて、今の動きが終わるのを待ってから待つ角度に戻す
        # （捨てないと、戻したあとにワーカーが残りの打で打面を押すことがある）
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(None)
        self._thread.join(timeout=2)
        # 待つ角度（触れる角度の 20° 上）で止めておく（脱力すると棒が自分の重さで打面に落ちる）
        self._tambourine.prepare_lift(20)
        self._servo.close()
