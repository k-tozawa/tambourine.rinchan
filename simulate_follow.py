"""
simulate_follow.py
練習の録音を、本番と同じ FluteListener → ScoreFollower にブロックごとに流し込み、
ロボットがいつ叩くかをシミュレーションする（テンポ追従の確認・調整用）。

librosa が入っていれば（Mac）、録音全体を解析した正解のタイミング（analyze_recordings.py）と比べて、
ロボットの打とフルートのずれも出す。

使い方:
  venv/bin/python simulate_follow.py recordings/*.wav
  venv/bin/python simulate_follow.py --no-gate recordings/*.wav   # 叩いた直後に音を聞かない仕組みを切る
  venv/bin/python simulate_follow.py --video recordings/*_cue.wav  # Web カメラの録画があれば、合図も見る
  venv/bin/python simulate_follow.py --latency 0.5 recordings/*.wav  # 命令から鳴るまで0.5秒かかる場合
     （--latency を付けないときは robot_config.py の強さのレベルごとの時間を使う。0 なら遅れなし）
  ずれは「実際にタンバリンが鳴る時刻（命令＋鳴るまでの時間）」とフルートとの差
"""

import argparse
import csv
import os

import numpy as np
from scipy.io import wavfile

import songs
from flute_listener import FluteListener
from midi_schedule import load_melody_notes, phrase_head_beats
from score_follower import ScoreFollower

BLOCK = 1024


def load_cues(path):
    """録音と同じ名前の Web カメラの録画があれば、CueDetector で合図を見つけて [(戻し終わりの時刻, 合図)] を返す。"""
    import cv2

    from cue_detector import CueDetector

    base = os.path.join("videos", os.path.splitext(os.path.basename(path))[0])
    if not os.path.exists(base + ".mp4"):
        return []
    with open(base + "_frames.csv", encoding="utf-8") as f:
        times = [float(r["sec_from_audio_start"]) for r in csv.DictReader(f)]
    cap, det, cues = cv2.VideoCapture(base + ".mp4"), CueDetector(), []
    for t in times:
        ok, frame = cap.read()
        if not ok:
            break
        cue = det.process(t, frame)
        if cue:
            cues.append((t, cue))  # 見つけたのはこのコマの時刻（戻し終わりの少しあと）
    return cues


def simulate(path, gate=True, ring_out_sec=0.3, cues=None, latency=None, song=None):
    """録音を流し、[(拍, 鳴った時刻), ...] と出来事のリストを返す。cues があれば、その時刻に合図を渡す。
    latency：命令から鳴るまでの秒数（None なら robot_config.py の強さのレベルごと）"""
    from dynamics import Dynamics
    from robot_config import EXTRA_LEAD, level_of

    sr, x = wavfile.read(path)
    x = x.astype(float) / 32768
    if x.ndim > 1:
        x = x[:, 0]
    follower = ScoreFollower.for_song(song or songs.load())
    listener = FluteListener(samplerate=sr, blocksize=BLOCK)  # マイクは開かず、process_block だけ使う
    dynamics = Dynamics(follower.song)

    hits, events = [], []
    pending = list(cues or [])
    for i in range(0, len(x) - BLOCK, BLOCK):
        now = (i + BLOCK) / sr
        while pending and pending[0][0] <= now:
            follower.cue(pending.pop(0)[1]["entry_time"])
        listener.process_block(x[i : i + BLOCK], now)
        for t, pc, db, gated in listener.get_frames():
            for ev in follower.process(t, pc, db, gated=gated):
                events.append((round(t, 2), ev))
                if ev == "started":
                    dynamics.reset()
            if follower.state == "playing":
                dynamics.add_frame(follower.position(t), pc, db, gated)
        lat = latency if latency is not None else level_of(dynamics.strength_for(follower.next_hit_beat()))[2]
        for beat in follower.due_hits(now, lead=lat + (EXTRA_LEAD if latency is None else 0)):
            delay = latency if latency is not None else level_of(dynamics.strength_for(beat))[2]
            hits.append((beat, now + delay))
            if gate:
                listener.notify_own_hit(ring_out_sec=ring_out_sec, now=now, delay=delay)
    return hits, events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--video", action="store_true", help="Web カメラの録画から合図も見る")
    parser.add_argument("--latency", type=float, default=None, help="命令から鳴るまでの秒数（全部の強さで同じ）")
    parser.add_argument("--song", default=None, help=f"曲（songs/ の中のファイル名。省くと {songs.DEFAULT}）")
    args = parser.parse_args()
    song = songs.select(args.song)

    # librosa があれば、録音全体を解析した正解のタイミングと比べる（analyze_recordings.py は、librosa を
    # 使うときに読み込むので、import できるかではなく librosa があるかで決める）
    import importlib.util

    if importlib.util.find_spec("librosa"):
        import analyze_recordings as ar
    else:
        ar = None
        print("librosa が無いので、正解のタイミングとは比べません（比べるなら venv/bin/pip install librosa）")
    score = load_melody_notes(song)

    for path in args.paths:
        cues = load_cues(path) if args.video else None
        hits, events = simulate(path, gate=not args.no_gate, cues=cues, latency=args.latency, song=song)
        last = {}
        for beat, t in hits:
            last[beat] = t
        n_hits = len(ScoreFollower.for_song(song).hit_beats)
        print(f"== {path}  叩いた数 {len(last)}/{n_hits}（叩き直し {len(hits) - len(last)}）  出来事 {events}")
        if ar is None:
            continue
        match = ar.align(score, ar.detect_notes(path))
        pts = sorted((score[i][0], t) for i, t in match.items())
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]  # 正解の（拍, 時刻）

        def gt(b, xs=xs, ys=ys):  # 拍 b の正解の時刻（xs, ys はこの録音のものを既定値で受け取る）
            return float(np.interp(b, xs, ys))

        err = np.array([last[b] - gt(b) for b in sorted(last)])
        if len(err) == 0:
            continue
        print(
            f"   ずれ 平均 {np.mean(np.abs(err)) * 1000:4.0f}ms  100ms以内 {np.mean(np.abs(err) <= 0.1) * 100:3.0f}%"
            f"  最大 {np.max(np.abs(err)) * 1000:4.0f}ms"
        )
        main_beat = float(song.MAIN_BEAT)
        print(f"   本編の1打目 {(last[main_beat] - gt(main_beat)) * 1000:+.0f}ms" if main_beat in last else "", end="")
        # 一時停止のあとの最初の打
        pauses = [t for t, ev in events if ev == "paused"]
        if pauses:
            after = sorted((t, b) for b, t in last.items() if t > pauses[0])
            if after:
                t1, b1 = after[0]
                print(f"   再開の1打目 {(t1 - gt(b1)) * 1000:+.0f}ms", end="")
        print()
        heads = [b for name, b in phrase_head_beats(song, score) if name != "前奏"]
        print(
            "   フレーズごと(ms):",
            " | ".join(
                " ".join(f"{(last[b] - gt(b)) * 1000:+4.0f}" for b in sorted(last) if h <= b < h + song.PHRASE_BEATS)
                for h in heads
            ),
        )


if __name__ == "__main__":
    main()
