"""
self_practice.py
りんちゃんの自主練習：振り上げる高さをいろいろ変えて自分で叩き、
Snowball で「音の大きさ」と「命令から鳴るまでの時間」を聞いて、叩き方と音の関係を覚える（Radxa で動かす）。

  1. 試す ：高さ（触れる角度から何度上で構えるか）を何通りか、順番をばらばらにして何回かずつ叩く
  2. 聞く ：叩くたびに、音の大きさ（ピーク dBFS）と、命令から鳴るまでの秒数を測る
  3. 覚える：高さごとにまとめて「高さ → 音の大きさ」「高さ → 鳴るまでの時間」の線を作る
  4. 決める：一番大きく鳴る高さを「強」、それより低くて一番小さく鳴る高さを「超弱」、そのあいだの高さで
             真ん中の大きさになる高さを「普通」にして、learned_hits.json に保存する。robot_config.py は
             これがあれば読み込んで使う

鳴るまでの時間は、マイクで聞こえた時刻で測るので、マイクの入力の遅れ（数十ミリ秒）も含む。演奏中のフルートも
同じマイクで同じだけ遅れて聞こえるので、この時間で先回りすると、フルートとそろって鳴る。

使い方（Radxa。Snowball をつなぎ、演奏のときと同じ場所に置く。サーボの電池は新しくしておく）:
  venv/bin/python self_practice.py                      # 高さ 3〜35° を 9 通り、3 回ずつ（約 1 分）
  venv/bin/python self_practice.py --repeat 5           # 回数を増やす
  venv/bin/python self_practice.py --lifts 4,8,16,32    # 試す高さを決める
練習の記録（全部の打の測定値と録音）は reports/self_practice_<月日_時分>.json / .wav に残す。
"""

import argparse
import json
import os
import random
import time

import numpy as np

from height_tambourine import HeightTambourine, open_servo, shape_for_lift
from try_hit_heights import SAMPLERATE, Recorder, measure

LEARNED = "learned_hits.json"
# 「普通」の大きさは、「超弱」から「強」までの dB の、この割合のところ。真ん中（0.5）だと、鈴の響きのせいか
# 耳では「強」とあまり変わらなく聞こえたので、弱い寄りにする（2026-10-26）
NORMAL_POSITION = 0.4


def learn(trials):
    """trials: [{"lift", "latency", "db"}...]（鳴らなかった打は latency/db が None）から、3 段階の叩き方を決める。"""
    lifts = sorted({t["lift"] for t in trials})
    rows = []
    for lift in lifts:
        ts = [t for t in trials if t["lift"] == lift]
        ok = [t for t in ts if t["db"] is not None]
        rows.append(
            {
                "lift": lift,
                "heard": len(ok),
                "tries": len(ts),
                "db": float(np.median([t["db"] for t in ok])) if ok else None,
                "latency": float(np.median([t["latency"] for t in ok])) if ok else None,
            }
        )
    sure = [r for r in rows if r["heard"] == r["tries"]]  # 毎回ちゃんと鳴った高さだけ使う
    if len(sure) < 3:
        raise SystemExit(
            "毎回ちゃんと鳴った高さが 3 つ未満でした。棒がタンバリンに届いているか、"
            "マイクの位置・入力音量を確かめてください"
        )
    xs = np.array([r["lift"] for r in sure])
    db = np.array([r["db"] for r in sure])
    lat = np.array([r["latency"] for r in sure])

    # 3 段階がはっきり分かれるように選ぶ（2026-10-26）
    #   強  ：一番大きく鳴る高さ（その 0.5dB 以内なら低いほう。低いほうが早く鳴る）
    #   超弱：それより低い高さの中で、一番小さく鳴る高さ（高さと大きさは素直に比例しない。
    #         3° 上は 5〜10° 上より大きく鳴った）
    #   普通：その 2 つのあいだの高さの中で、NORMAL_POSITION の大きさに一番近い高さ（見た目も真ん中の高さから叩く）
    strong = float(xs[np.argmax(db >= db.max() - 0.5)])
    lower = xs < strong
    weak = float(xs[lower][np.argmin(db[lower])])
    target = db[xs == weak][0] + NORMAL_POSITION * (db[xs == strong][0] - db[xs == weak][0])
    between = (xs > weak) & (xs < strong)
    if not between.any():
        raise SystemExit("「超弱」と「強」のあいだの高さがありません。試す高さを増やしてください（--lifts）")
    normal = float(xs[between][np.argmin(np.abs(db[between] - target))])

    def level(lift):
        past, hold = shape_for_lift(lift)
        i = int(np.nonzero(xs == lift)[0][0])
        return {"lift": lift, "past": past, "hold": hold, "db": float(db[i]), "latency": float(lat[i])}

    return rows, {"強": level(strong), "普通": level(normal), "超弱": level(weak)}


def main():
    parser = argparse.ArgumentParser(description="りんちゃんの自主練習：叩き方と音の関係を覚える")
    parser.add_argument("--lifts", default="3,5,7,10,14,18,23,29,35", help="試す高さ（触れる角度から何度上か）")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--interval", type=float, default=1.6, help="叩く間隔 [s]")
    parser.add_argument("--device", default="Snowball", help="マイク名（部分一致）")
    args = parser.parse_args()
    from height_tambourine import stop_on_hangup

    stop_on_hangup()  # ssh が切れても、棒を待つ角度に戻してから終わる

    from main import set_snowball_volume

    if args.device == "Snowball":
        set_snowball_volume()

    lifts = [float(x) for x in args.lifts.split(",")]
    order = lifts * args.repeat
    random.shuffle(order)  # 電池が弱っていくなどの変化が、特定の高さにかたよらないように

    servo = open_servo()
    tamb = HeightTambourine(servo)
    recorder = Recorder(args.device)
    recorder.start()
    time.sleep(0.5)
    marks = []
    print(f"自主練習を始めます：{len(lifts)} 通りの高さを {args.repeat} 回ずつ、全部で {len(order)} 回叩きます")
    try:
        for i, lift in enumerate(order):
            tamb.prepare_lift(lift)
            time.sleep(0.6)
            past, hold = shape_for_lift(lift)
            start = recorder.now()
            tamb.hit_lift(lift, past=past, hold=hold)
            marks.append((lift, start))
            print(f"  {i + 1:2d}/{len(order)}  高さ {lift:4.1f}°")
            time.sleep(max(0.0, args.interval - 0.6))
    finally:
        tamb.prepare_lift(20.0)  # 待つ角度（触れる角度の 20° 上）に戻す
        servo.close()
    audio = recorder.stop()

    trials = []
    for lift, start in marks:
        latency, db = measure(audio, start)
        trials.append({"lift": lift, "latency": latency, "db": db})
    rows, levels = learn(trials)

    print("\n高さごとの結果（中央値）")
    print(f"{'高さ':>6s} {'鳴った回数':>8s} {'音の大きさ[dBFS]':>16s} {'鳴るまで[秒]':>12s}")
    for r in rows:
        db = f"{r['db']:.1f}" if r["db"] is not None else "-"
        lat = f"{r['latency']:.3f}" if r["latency"] is not None else "-"
        print(f"{r['lift']:5.1f}° {r['heard']:4d}/{r['tries']:<3d} {db:>16s} {lat:>12s}")
    print("\n覚えた叩き方")
    for name, lv in levels.items():
        print(
            f"  {name:3s}：{lv['lift']:4.1f}° 上から（{lv['past']:.0f}° 奥、{lv['hold']:.2f} 秒で戻す）"
            f"  音 {lv['db']:.1f} dBFS  鳴るまで {lv['latency']:.3f} 秒"
        )

    stamp = time.strftime("%m%d_%H%M")
    os.makedirs("reports", exist_ok=True)
    from scipy.io import wavfile

    wavfile.write(f"reports/self_practice_{stamp}.wav", SAMPLERATE, (audio * 32767).astype(np.int16))
    learned = {"date": time.strftime("%Y-%m-%d %H:%M"), "levels": levels, "rows": rows}
    with open(LEARNED, "w", encoding="utf-8") as f:
        json.dump(learned, f, ensure_ascii=False, indent=1)
    with open(f"reports/self_practice_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({**learned, "trials": trials}, f, ensure_ascii=False, indent=1)
    print(f"\n{LEARNED} に保存しました（次に main.py を動かすと、この叩き方を使います）")


if __name__ == "__main__":
    main()
