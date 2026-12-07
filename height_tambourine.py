"""
height_tambourine.py
振り上げる高さで強弱をつけてタンバリンを叩く。servo_pwm.py の Tambourine（同じ高さから速さを変えるやり方）とは別のやり方。

  同じ高さのやり方：いつも同じ高さ（45°）から、強さに応じた速さで振り下ろす。弱いほど動きがゆっくりになる
  このやり方    ：強さに応じた高さまで振り上げておき、いつも全速で振り下ろす。人がタンバリンを叩くときと同じで、
                  弱いときは低い位置から小さく、強いときは高く振り上げて叩く。どの強さでも素早く当たる

サーボの角度は、数字が大きいほど棒の先が下がる。棒が打面に触れる角度は `CONTACT`（今は 67°。タンバリンを置き直したら測り直す）。
PWM を出す部分は servo_pwm.py の Servo をそのまま使う（servo_pwm.py は書き換えない）。
"""

import importlib.util
import os
import time

import numpy as np

# servo_pwm.py の場所（servo_pwm.py を置いたフォルダ）。
# 環境変数 TAMBOURINE_DIR があればそこ、無ければこのリポジトリに入っているもの
TAMBOURINE_DIR = os.environ.get("TAMBOURINE_DIR") or os.path.dirname(os.path.abspath(__file__))

CONTACT = 67.0  # 棒が打面に触れる角度 [deg]（2026-10-28、タンバリンを縦にして測り直し。66° は少し離れ、67° で触れる）
STRIKE_PAST = 3.0  # 確実に当てるため、触れる角度より少し奥を狙う [deg]
MIN_LIFT = 6.0  # 強さ 0 の振り上げ（触れる角度から何度上で構えるか）[deg]
MAX_LIFT = 35.0  # 強さ 1 の振り上げ [deg]
SERVO_SPEED_DPS = 65.0  # 棒を付けて全速で動かしたときの速さの目安。当たる前に戻ってしまうなら小さくする
HOLD_MARGIN = 0.03  # 当たるはずの時間に足す余裕 [s]
MEASURED_SPEED_DPS = 95.0  # 自主練習で測った、棒を付けて全速で振り下ろしたときの実際の速さ（2026-10-26）


def shape_for_lift(lift):
    """振り上げる高さ lift から、(何度奥を狙うか, 戻すまでの秒数) を決める。
    2026-10-19 に耳で決めた 3 つの叩き方（6° 上：3° 奥・0.15 秒、10° 上：3° 奥・0.18 秒、35° 上：15° 奥・0.25 秒）を
    つないで、そのあいだの高さも決める（自主練習でいろいろな高さを試すため）。"""
    anchors = [(6.0, 3.0, 0.15), (10.0, 3.0, 0.18), (35.0, 15.0, 0.25)]
    xs = [a[0] for a in anchors]
    past = float(np.interp(lift, xs, [a[1] for a in anchors]))
    hold = float(np.interp(lift, xs, [a[2] for a in anchors]))
    if lift < xs[0]:  # 6° より低いときは、届くまでの時間が短いぶん戻すのも早める（ただし 0.12 秒より短くしない）
        hold = max(0.12, hold - (xs[0] - lift) * 0.01)
    # 高く構えるほど届くまでに時間がかかるので、棒の実際の速さ（2026-10-26 の自主練習で約 95°/秒）から
    # 届くまでの時間を計算し、それより早くは戻さない（29°・35° 上から叩くと 0.23〜0.25 秒では届かず空振りした）
    # （奥を狙う分まで待つと、強いときに打面を長く押さえて響きを止めるので、触れる角度の 3° 先まで）
    hold = max(hold, (lift + 3.0) / MEASURED_SPEED_DPS + 0.05)
    # 低い位置（12° 上まで）からは、当たる手前で減速してそっと当たるので、届くか届かないかぎりぎりになる。
    # 曲の中では空振りがあったので、戻すのを 0.05 秒遅らせて確実に届かせる（2026-10-26）
    if lift <= 12:
        hold += 0.05
    return past, hold


def load_servo_pwm():
    """servo_pwm.py を、ファイルの場所を指定して読み込む（sys.path に足さない。別の場所の servo_pwm.py を使うとき、
    そのフォルダにある songs.py と、りんちゃんの songs/ が同じ名前なので、取り違えないように）。"""
    path = os.path.join(TAMBOURINE_DIR, "servo_pwm.py")
    spec = importlib.util.spec_from_file_location("servo_pwm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def open_servo():
    return load_servo_pwm().Servo().open()


def stop_on_hangup():
    """ssh が切れたとき（SIGHUP）や kill されたとき（SIGTERM）も、Ctrl+C と同じように後始末を通るようにする。
    servo_pwm.py の Servo は終わったあとも最後の角度を保つので、叩いている途中で止まると、棒が打面を
    押したままになる（サーボが熱を持ち、電池も減る）。後始末で待つ角度に戻すために、KeyboardInterrupt に変える。"""
    import signal
    import sys

    def handler(signum, frame):
        if signum == getattr(signal, "SIGHUP", None):
            # 画面はもう無いので、print で後始末が止まらないように出力を捨てる
            sys.stdout = sys.stderr = open(os.devnull, "w")  # 終わるまで開いたままにする  # noqa: SIM115
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        # nohup で起動したとき（SIGHUP を無視する設定）は、そのまま動き続けるように触らない
        if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
            signal.signal(sig, handler)


class HeightTambourine:
    def __init__(self, servo, contact=CONTACT, min_lift=MIN_LIFT, max_lift=MAX_LIFT, speed_dps=SERVO_SPEED_DPS):
        self.servo = servo
        self.contact = contact
        self.min_lift = min_lift
        self.max_lift = max_lift
        self.speed_dps = speed_dps
        self.angle = None  # 今構えている角度（分からなければ None）

    def lift_for(self, strength):
        s = max(0.0, min(1.0, strength))
        return self.min_lift + (self.max_lift - self.min_lift) * s

    def prepare_lift(self, lift):
        """触れる角度から lift 度上で構える。構え直しにかかる秒数の目安を返す。"""
        angle = self.contact - lift
        move = abs(angle - self.angle) if self.angle is not None else self.max_lift
        self.servo.set_angle(angle)
        self.angle = angle
        return move / self.speed_dps

    def prepare(self, strength):
        """次の打の強さに合わせた高さまで振り上げておく。"""
        return self.prepare_lift(self.lift_for(strength))

    def hit_lift(self, lift, next_lift=None, past=STRIKE_PAST, hold=None):
        """lift 度上から全速で振り下ろして 1 回叩き、next_lift（省略時は同じ高さ）で構え直す。
        past: 触れる角度より何度奥を狙うか。サーボは目標の手前で減速するので、奥を狙うほど速いまま当たる
        hold: 振り下ろしてから戻し始めるまでの秒数（省略時は速さの目安から計算）。長すぎると打面を押さえつけて
              響きを止めてしまう（深く狙うほど強く押さえる）
        構えが違っていたら先に構え直すので、その分遅れる。叩いてから戻し始めるまでの秒数を返す。"""
        if self.angle is None or abs(self.contact - lift - self.angle) > 0.5:
            time.sleep(self.prepare_lift(lift) + 0.05)
        self.servo.set_angle(self.contact + past)
        if hold is None:
            hold = lift / self.speed_dps + HOLD_MARGIN
        time.sleep(hold)
        self.prepare_lift(lift if next_lift is None else next_lift)
        return hold

    def hit(self, strength, next_strength=None):
        next_lift = None if next_strength is None else self.lift_for(next_strength)
        return self.hit_lift(self.lift_for(strength), next_lift)
