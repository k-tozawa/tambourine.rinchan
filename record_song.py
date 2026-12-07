"""
record_song.py
練習の演奏を録音して、recordings/ に WAV で保存するスクリプト（テンポ学習用のデータ集め）。
--camera を付けると、Web カメラの映像も同じ時計で videos/ に保存する（フルートの合図の検出用）。

使い方（Mac でも Radxa でも同じ。吹き終わったら Ctrl+C で止める）:
  venv/bin/python record_song.py            # recordings/song_0928_1530.wav
  venv/bin/python record_song.py fast       # recordings/song_0928_1530_fast.wav（わざと速く吹いた回など）
  venv/bin/python record_song.py cue --camera 0
      # recordings/song_0928_1530_cue.wav と、videos/song_0928_1530_cue.mp4（映像）、
      # videos/song_0928_1530_cue_frames.csv（各コマの、録音の頭からの秒数）
      # カメラの番号は Mac なら 0 など（内蔵カメラや仮想カメラもあるので、映っているか確かめること）

マイクの位置と向き、入力音量は毎回同じにすること。
映像は人に見せることがあるので、背景に個人的なものが映らないようにすること。
"""

import argparse
import os
import threading
import time

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

SAMPLERATE = 48000


def record_video(camera, path, frames_csv, audio_start, stop, ready, width=640, height=480, fps=30):
    """stop が立つまで Web カメラの映像を録る。各コマの時刻は録音の頭（audio_start[0]）からの秒数で記録する。"""
    import cv2  # 映像を録るときだけ必要

    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    ok, frame = cap.read()
    if not ok:
        print(f"カメラ {camera} から映像を取れませんでした")
        ready.set()
        return
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    times = []
    ready.set()  # カメラの準備ができたので、録音を始めてよい
    while not stop.is_set():
        ok, frame = cap.read()
        t = time.monotonic()
        if not ok:
            continue
        writer.write(frame)
        times.append(t)
    writer.release()
    cap.release()
    t0 = audio_start[0] if audio_start[0] is not None else times[0]
    with open(frames_csv, "w", encoding="utf-8") as f:
        f.write("frame,sec_from_audio_start\n")
        for i, t in enumerate(times):
            f.write(f"{i},{t - t0:.4f}\n")
    dur = times[-1] - times[0] if len(times) > 1 else 0
    print(f"映像を保存しました: {path}（{len(times)}コマ、{len(times) / dur if dur else 0:.1f}fps）")


def main():
    parser = argparse.ArgumentParser(description="練習の演奏を録音する（Ctrl+C で止める）")
    parser.add_argument("label", nargs="?", help="ファイル名に付けるメモ（例: fast, slow, dynamics, cue）")
    parser.add_argument("--device", default="Snowball", help="マイク名（部分一致）")
    parser.add_argument("--outdir", default="recordings")
    parser.add_argument("--camera", type=int, default=None, help="Web カメラの番号（付けると映像も録る）")
    parser.add_argument("--videodir", default="videos")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    name = time.strftime("song_%m%d_%H%M")
    if args.label:
        name += f"_{args.label}"
    path = os.path.join(args.outdir, name + ".wav")

    chunks = []
    audio_start = [None]  # 録音の最初のサンプルの時刻（time.monotonic）。映像のコマの時刻をこれに合わせる

    def callback(data, frames, t, status):
        if audio_start[0] is None:
            audio_start[0] = time.monotonic() - frames / SAMPLERATE
        chunks.append(data.copy())

    stop = threading.Event()
    video_thread = None
    if args.camera is not None:
        os.makedirs(args.videodir, exist_ok=True)
        video_path = os.path.join(args.videodir, name + ".mp4")
        frames_csv = os.path.join(args.videodir, name + "_frames.csv")
        ready = threading.Event()
        video_thread = threading.Thread(
            target=record_video, args=(args.camera, video_path, frames_csv, audio_start, stop, ready)
        )
        video_thread.start()
        print("カメラの準備中…")
        ready.wait(timeout=15)  # カメラは立ち上がりに数秒かかるので、映像が来てから録音を始める

    print(f"録音中… {path}{'（映像も）' if video_thread else ''}（吹き終わったら Ctrl+C）")
    try:
        with sd.InputStream(samplerate=SAMPLERATE, channels=1, device=args.device, dtype="int16", callback=callback):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if video_thread:
            video_thread.join()

    if not chunks:
        print("録音できませんでした（マイクの接続を確認してください）")
        return
    audio = np.concatenate(chunks)
    wavfile.write(path, SAMPLERATE, audio)

    x = audio[:, 0].astype(float) / 32768
    peak_db = 20 * np.log10(np.abs(x).max() + 1e-12)
    print(f"保存しました: {path}（{len(x) / SAMPLERATE:.1f}秒、最大ピーク {peak_db:.1f} dBFS）")
    if peak_db > -0.1:
        print("注意: 音割れしている可能性があります。入力音量を少し下げてください")


if __name__ == "__main__":
    main()
