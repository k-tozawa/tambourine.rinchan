"""
play_recording.py
練習の録音を、本当の時間の速さで FluteListener → ScoreFollower に流し込み、サーボで本当にタンバリンを叩く。
フルートを吹けないとき（夜など）に、ロボットの動きを確かめるためのもの。仕組みは simulate_follow.py と同じで、
違いは「録音の時間どおりに待ちながら流す」ことと「本当に叩く（--servo）」こと。

使い方（Radxa で）:
  venv/bin/python play_recording.py recordings/song_0928_0620.wav --servo
  venv/bin/python play_recording.py recordings/song_0928_0620.wav          # 叩かずに画面に表示するだけ
  venv/bin/python play_recording.py recordings/song_0928_0620.wav --servo --play   # 録音もスピーカーで鳴らす

止めるときは Ctrl+C。
"""

import argparse
import time

import numpy as np
from scipy.io import wavfile

import songs
from dynamics import Dynamics
from flute_listener import FluteListener
from main import DryRunLink
from robot_config import EXTRA_LEAD, RING_OUT_SEC, level_of
from score_follower import ScoreFollower

BLOCK = 1024


def main():
    parser = argparse.ArgumentParser(description="録音を流して、ロボットに本当に叩かせる")
    parser.add_argument("path")
    parser.add_argument("--servo", action="store_true", help="サーボで本当に叩く")
    parser.add_argument("--play", action="store_true", help="録音もスピーカーで鳴らす")
    parser.add_argument("--song", default=None, help=f"曲（songs/ の中のファイル名。省くと {songs.DEFAULT}）")
    args = parser.parse_args()

    sr, x = wavfile.read(args.path)
    x = x.astype(float) / 32768
    if x.ndim > 1:
        x = x[:, 0]
    follower = ScoreFollower.for_song(songs.select(args.song))
    listener = FluteListener(samplerate=sr, blocksize=BLOCK)  # マイクは開かず、process_block だけ使う
    dynamics = Dynamics(follower.song)

    if args.servo:
        from servo_link import ServoLink

        hitter = ServoLink(follower)
    else:
        hitter = DryRunLink(follower)
    prepare = getattr(hitter, "prepare", None)

    print(f"{args.path}（{len(x) / sr:.0f}秒）を流します")
    time.sleep(1.0)  # 構え終わるのを待つ
    if args.play:
        import sounddevice as sd

        sd.play(x.astype(np.float32), sr)
    start = time.monotonic()
    try:
        for i in range(0, len(x) - BLOCK, BLOCK):
            now = (i + BLOCK) / sr  # 録音の中の時刻
            wait = start + now - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            listener.process_block(x[i : i + BLOCK], now)
            for t, pc, db, gated in listener.get_frames():
                for event in follower.process(t, pc, db, gated=gated):
                    print(f"[state] {event}")
                    if event == "started":
                        dynamics.reset()
                if follower.state == "playing":
                    dynamics.add_frame(follower.position(t), pc, db, gated)
            _, _, latency = level_of(dynamics.strength_for(follower.next_hit_beat()))
            for beat in follower.due_hits(now, lead=latency + EXTRA_LEAD):
                level, why = dynamics.level_for(beat)
                if why != "予定":
                    print(f"  （{why}ので「{level}」で叩く）")
                strength = dynamics.strength_for(beat)
                hitter.send_hit(beat, strength)
                listener.notify_own_hit(ring_out_sec=RING_OUT_SEC, now=now, delay=level_of(strength)[2])
            if prepare:
                prepare(dynamics.strength_for(follower.next_hit_beat()))
    except KeyboardInterrupt:
        pass
    finally:
        if args.play:
            sd.stop()
        hitter.close()


if __name__ == "__main__":
    main()
