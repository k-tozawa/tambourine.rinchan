"""
analyze_cues.py
Web カメラで録った練習（record_song.py --camera）から、フルートの合図（下げて戻す）を CueDetector で見つけ、
音から分かる実際の入り（曲の最初・前奏のあと・一時停止のあとの再開）と比べて、
  - 合図を見つけられたか、合図でないところで間違えて反応しなかったか
  - 入りの予想が何秒ずれたか、テンポの予想が何BPMずれたか
を出す。あわせて、CueDetector の SPAN_BEATS（下げ始め〜戻し終わりの拍数）と
ENTRY_BEATS（戻し終わり〜入りの拍数）を録画から学習する（1本ずつ抜いて学習し、抜いた1本で確かめる）。
学習は「新しい練習ほど重く見る」：録画を名前（＝日時）の順に並べ、1本新しくなるごとに重さを RECENCY 倍にする。
合図の形が練習でそろっていくので、古い頃の合図の影響を減らすため。
（2026-09-30 の録画で、最新の 1 本の入りの予想のずれ：全部同じ重さ 202ms → 新しいほど重く 173ms）

使い方（Mac。librosa と opencv が必要）:
  venv/bin/python analyze_cues.py recordings/song_0930_1520_cue.wav recordings/song_0930_1528_cue.wav ...
  （映像は videos/ の同じ名前の .mp4 と _frames.csv を使う）
"""

import csv
import itertools
import os
import sys

import cv2
import numpy as np

import analyze_recordings as ar
from cue_detector import CueDetector
from midi_schedule import load_melody_notes

RECENCY = 2.0  # 1本新しくなるごとに、学習での重さを何倍にするか


def true_entries(wav_path, score, song):
    """音から、入り [(名前, 入りの時刻, その時のテンポの1拍の秒数), ...] を出す。"""
    match = ar.align(score, ar.detect_notes(wav_path))
    beat_time = {score[i][0]: t for i, t in match.items()}

    def local_beat(b0, span):
        if b0 in beat_time and b0 + span in beat_time:
            return (beat_time[b0 + span] - beat_time[b0]) / span
        return None

    entries = []
    if 0 in beat_time:
        entries.append(("曲の最初", beat_time[0], local_beat(0, 4)))
    main, phrase = float(song.MAIN_BEAT), song.PHRASE_BEATS
    if main in beat_time:
        entries.append(("前奏のあと", beat_time[main], local_beat(main, phrase)))
    # 一時停止のあとの再開：本編で、楽譜の間隔より 2.5 秒以上長く空いたところの次の音
    beats = sorted(b for b in beat_time if b >= main)
    for a, b in itertools.pairwise(beats):
        lb = local_beat(main, phrase) or 0.8
        if beat_time[b] - beat_time[a] - (b - a) * lb > 2.5:
            entries.append(("再開", beat_time[b], local_beat(b, phrase) or lb))
            break
    return entries


def detect_cues(video_base, detector):
    with open(video_base + "_frames.csv", encoding="utf-8") as f:
        times = [float(r["sec_from_audio_start"]) for r in csv.DictReader(f)]
    cap = cv2.VideoCapture(video_base + ".mp4")
    cues = []
    for t in times:
        ok, frame = cap.read()
        if not ok:
            break
        cue = detector.process(t, frame)
        if cue:
            cues.append(cue)
    return cues


def main():
    import songs

    song = songs.load()
    score = load_melody_notes(song)
    data = {}  # 録画ごとに [(名前, 入り, 1拍, 合図)]
    for wav in sys.argv[1:]:
        base = os.path.join("videos", os.path.splitext(os.path.basename(wav))[0])
        if not os.path.exists(base + ".mp4"):
            continue
        entries = true_entries(wav, score, song)
        cues = detect_cues(base, CueDetector())
        used, rows = set(), []
        for name, entry, beat in entries:
            # 入りの 4 秒前〜直前に戻し終わった合図のうち、一番最後のもの
            cand = [i for i, c in enumerate(cues) if entry - 4.0 <= c["up_end"] <= entry - 0.1]
            cue = cues[cand[-1]] if cand else None
            if cand:
                used.add(cand[-1])
            rows.append((name, entry, beat, cue))
        data[wav] = (rows, len(cues) - len(used))

    # 学習：録画ごとに、SPAN_BEATS と ENTRY_BEATS を求めて平均する。1本ずつ抜いて確かめる
    order = {wav: i for i, wav in enumerate(sorted(data))}  # 名前（日時）の順＝古い順

    def params(wavs):
        spans, gaps, weights = [], [], []
        for wav in wavs:
            for _, e, b, c in data[wav][0]:
                if c and b:
                    spans.append((c["up_end"] - c["down_start"]) / b)
                    gaps.append((e - c["up_end"]) / b)
                    weights.append(RECENCY ** order[wav])
        if not spans:
            return None, None
        return float(np.average(spans, weights=weights)), float(np.average(gaps, weights=weights))

    all_span, all_entry = params(list(data))
    print(
        f"学習した値（全部の録画から、新しいほど重く）: SPAN_BEATS={all_span:.2f}（下げ始め〜戻し終わりの拍数）"
        f"  ENTRY_BEATS={all_entry:.2f}（戻し終わり〜入りの拍数）\n"
    )
    print("録画ごと（その録画を抜いて学習した値で予想）: 入りのずれ(ms) / テンポのずれ(BPM)")
    errs = []
    for wav, (rows, false_cues) in data.items():
        span, gap = params([w for w in data if w != wav])
        parts = []
        for name, entry, beat, cue in rows:
            if cue is None:
                parts.append(f"{name}:見つからず")
                continue
            b = (cue["up_end"] - cue["down_start"]) / span
            pred = cue["up_end"] + gap * b
            err = pred - entry
            errs.append(err)
            parts.append(f"{name}:{err * 1000:+5.0f}ms/{60 / b - 60 / beat:+5.1f}BPM")
        print(f"  {os.path.basename(wav)}  " + "  ".join(parts) + f"  （合図でないのに反応: {false_cues}回）")
    e = np.abs(np.array(errs))
    print(
        f"\n入りの予想のずれ: 平均 {e.mean() * 1000:.0f}ms  中央値 {np.median(e) * 1000:.0f}ms  最大 {e.max() * 1000:.0f}ms"
        f"（{len(errs)}回）"
    )


if __name__ == "__main__":
    main()
