"""
try_hit_heights.py
振り上げる高さを何通りか変えて叩き、音の大きさと「命令から鳴るまでの時間」を Snowball で測る（Radxa で動かす）。
比べるために、同じ高さから速さを変えるやり方（servo_pwm.py の Tambourine）でも叩ける。

使い方:
  venv/bin/python try_hit_heights.py                        # 高さ 6, 12, 20, 28, 35° を 3 回ずつ
  venv/bin/python try_hit_heights.py --lifts 6,35 --repeat 5
  venv/bin/python try_hit_heights.py --speed                # 同じ高さから速さを変えるやり方（強さ 0, 0.5, 1.0）も叩いて比べる
  venv/bin/python try_hit_heights.py --no-mic               # マイク無しで叩くだけ
  venv/bin/python try_hit_heights.py --lifts 35 --past 15 --hold 0.2   # 当たる角度より 15° 奥を狙い、0.2 秒で戻す

録音は recordings/hit_heights_<月日_時分>.wav に保存する。
「鳴るまでの時間」には、マイクの入力の遅れ（数十ミリ秒、毎回ほぼ同じ）も含まれる。
"""

import argparse
import os
import threading
import time

import numpy as np

from height_tambourine import HeightTambourine, open_servo

SAMPLERATE = 48000


class Recorder:
    """マイクの音を貯め続け、今までに何サンプル録ったか（＝今の時刻）を返せるようにする。"""

    def __init__(self, device):
        import sounddevice as sd

        self._blocks = []
        self._frames = 0
        self._lock = threading.Lock()
        self._stream = sd.InputStream(
            samplerate=SAMPLERATE, channels=1, device=device, dtype="float32", blocksize=240, callback=self._callback
        )

    def _callback(self, indata, frames, time_info, status):
        with self._lock:
            self._blocks.append(indata[:, 0].copy())
            self._frames += frames

    def start(self):
        self._stream.start()

    def now(self):
        with self._lock:
            return self._frames

    def stop(self):
        self._stream.stop()
        self._stream.close()
        return np.concatenate(self._blocks)


def measure(audio, start, window_sec=0.6):
    """start（命令を出したサンプル）のあと window_sec 秒の中で、タンバリンが鳴った時刻と音の大きさを測る。
    一番大きい音を打音とし、その 10dB 下を最初に超えたところを鳴った時刻にする。「最初に大きくなったところ」に
    すると、振り下ろし始めのサーボのモーター音を打音と間違えたため（2026-10-26）。"""
    hop = SAMPLERATE // 1000  # 1ms ごとに見る
    before = audio[max(0, start - SAMPLERATE // 10) : start]
    noise = np.sqrt(np.mean(before**2)) if len(before) else 1e-5
    window = audio[start : start + int(SAMPLERATE * window_sec)]
    env = np.array([np.max(np.abs(window[i : i + hop])) for i in range(0, len(window) - hop, hop)])
    peak = float(env.max()) if len(env) else 0.0
    if peak < max(noise * 10, 10 ** (-45 / 20)):  # 静かなときより 20dB 大きく、かつ -45dBFS 以上でなければ鳴っていない
        return None, None
    onset = int(np.nonzero(env >= peak * 10 ** (-10 / 20))[0][0])
    return onset * hop / SAMPLERATE, float(20 * np.log10(peak + 1e-12))


def main():
    parser = argparse.ArgumentParser(description="振り上げる高さを変えて叩き、音の大きさと鳴るまでの時間を測る")
    parser.add_argument("--lifts", default="6,12,20,28,35", help="振り上げる高さ（触れる角度から何度上か）")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--interval", type=float, default=1.6, help="叩く間隔 [s]（75BPM で 1.6 秒）")
    parser.add_argument("--speed", action="store_true", help="同じ高さから速さを変えるやり方でも叩いて比べる")
    parser.add_argument(
        "--past", type=float, default=3.0, help="当たる角度より何度奥を狙うか（奥ほど減速せずに当たる）"
    )
    parser.add_argument("--hold", type=float, default=None, help="振り下ろしてから戻すまでの秒数（省略時は自動）")
    parser.add_argument("--no-mic", action="store_true")
    parser.add_argument("--device", default="Snowball", help="マイク名（部分一致）")
    args = parser.parse_args()
    from height_tambourine import stop_on_hangup

    stop_on_hangup()  # ssh が切れても、棒を待つ角度に戻してから終わる

    servo = open_servo()
    tamb = HeightTambourine(servo)
    trials = []  # (名前, 叩く関数)
    for lift in [float(x) for x in args.lifts.split(",")]:
        trials += [
            (f"高さ {lift:4.1f}°", lambda lift=lift: tamb.hit_lift(lift, past=args.past, hold=args.hold))
        ] * args.repeat
    if args.speed:
        from height_tambourine import load_servo_pwm

        Tambourine = load_servo_pwm().Tambourine
        by_speed = Tambourine(servo, servo_speed_dps=65)
        for s in (0.0, 0.5, 1.0):
            trials += [
                (
                    f"速さ {s:.1f}",
                    lambda s=s: (by_speed.rest(), time.sleep(0.5), by_speed.hit(s), setattr(tamb, "angle", None)),
                )
            ] * args.repeat

    recorder = None
    if not args.no_mic:
        recorder = Recorder(args.device)
        recorder.start()
        time.sleep(0.5)

    marks = []
    try:
        for name, hit in trials:
            # 次の打の構えを先に作っておく（速さを変えるやり方は hit の中で構える）
            if name.startswith("高さ"):
                tamb.prepare_lift(float(name.split()[1].rstrip("°")))
                time.sleep(0.4)
            start = recorder.now() if recorder else 0
            hit()
            marks.append((name, start))
            print(f"{name} を叩いた")
            time.sleep(args.interval)
    finally:
        tamb.prepare_lift(20.0)  # 待つ角度（触れる角度の 20° 上）に戻しておく
        servo.close()

    if not recorder:
        return
    audio = recorder.stop()
    os.makedirs("recordings", exist_ok=True)
    path = time.strftime("recordings/hit_heights_%m%d_%H%M.wav")
    from scipy.io import wavfile

    wavfile.write(path, SAMPLERATE, (audio * 32767).astype(np.int16))

    results = {}
    for name, start in marks:
        results.setdefault(name, []).append(measure(audio, start))
    print(f"\n録音: {path}")
    print(f"{'叩き方':12s} {'鳴るまで[秒]':>12s} {'音の大きさ[dBFS]':>16s}  鳴らなかった回数")
    for name, values in results.items():
        ok = [v for v in values if v[0] is not None]
        if ok:
            lat = np.mean([v[0] for v in ok])
            db = np.mean([v[1] for v in ok])
            print(f"{name:12s} {lat:12.3f} {db:16.1f}  {len(values) - len(ok)}")
        else:
            print(f"{name:12s} {'-':>12s} {'-':>16s}  {len(values)}")


if __name__ == "__main__":
    main()
