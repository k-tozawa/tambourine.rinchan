"""
analyze_recordings.py
練習の録音（record_song.py で録ったもの）から、フレーズの頭の時刻とフレーズごとのテンポを出す。
（テンポ追従・テンポ予測の学習の準備）

方法:
  1. pYIN で音程を取り、同じ音名が続く区間を「音」とする（オクターブの取り違えは無視するため音名で見る）
  2. 検出した音の並びと、楽譜（前奏＋MIDIのメロディ）の音の並びを DTW で対応づける。
     同じ音が続くところ（ドド・ソソ…）は検出側で1つにまとまりやすいので、両側とも1つにまとめる
  3. 各フレーズの最初の音に対応づいた時刻を「フレーズの頭」とする

使い方（Mac。librosa が必要: venv/bin/pip install librosa）:
  venv/bin/python analyze_recordings.py recordings/*.wav
"""

import sys

import numpy as np

import songs
from midi_schedule import load_melody_notes, phrase_head_beats

NAMES = ["ド", "ド#", "レ", "レ#", "ミ", "ファ", "ファ#", "ソ", "ソ#", "ラ", "ラ#", "シ"]


def detect_notes(wav_path, fast=False):
    """録音から (開始秒, 終了秒, 音名) のリストを返す。
    fast=True なら、演奏中にロボットが使う FluteListener で音程を取る（Radxa で pyin を使うと 1 曲 1〜2 分
    かかり、りんちゃんが「どうだった？」に答えるまで待たせすぎたため。2026-10-26）。"""
    if fast:
        t, pc = _pitch_classes_fast(wav_path)
    else:
        import librosa  # 読み込みに数秒かかるので、使うときだけ（Radxa の練習レポートでは使わない）

        y, sr = librosa.load(wav_path, sr=16000)
        f0, voiced, _ = librosa.pyin(y, fmin=200, fmax=2000, sr=sr, frame_length=1024, hop_length=160)
        t = librosa.times_like(f0, sr=sr, hop_length=160)
        midi = librosa.hz_to_midi(f0)
        ok = voiced & ~np.isnan(midi) & (midi >= 60)  # ド4未満は雑音として捨てる
        pc = np.full(len(t), -1)
        pc[ok] = np.round(midi[ok]).astype(int) % 12

    notes, i = [], 0
    while i < len(t):
        if pc[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and pc[j + 1] == pc[i]:
            j += 1
        if t[j] - t[i] >= 0.12:  # これより短いのは音程の一瞬の取り違えとして捨てる
            # 同じ音名が短い途切れで続いたら1つにまとめる（休符をはさむ場合は別の音）
            if notes and notes[-1][2] == pc[i] and t[i] - notes[-1][1] < 0.5:
                notes[-1][1] = t[j]
            else:
                notes.append([t[i], t[j], pc[i]])
        i = j + 1
    return notes


def _pitch_classes_fast(wav_path, block=1024):
    """FluteListener に録音を流して、フレームごとの (時刻, 音名) を取る（音名が無いフレームは -1）。"""
    from scipy.io import wavfile

    from flute_listener import FluteListener

    sr, x = wavfile.read(wav_path)
    x = x.astype(float) / 32768
    if x.ndim > 1:
        x = x[:, 0]
    listener = FluteListener(samplerate=sr, blocksize=block)
    ts, pcs = [], []
    for i in range(0, len(x) - block, block):
        listener.process_block(x[i : i + block], (i + block) / sr)
        for t, pc, _, _ in listener.get_frames():
            ts.append(t)
            pcs.append(pc)
    return np.array(ts), np.array(pcs)


def align(score, notes):
    """DTW で楽譜の音と検出した音を対応づけ、{楽譜の音の番号: 検出した開始秒} を返す。"""
    n_score, n_det = len(score), len(notes)
    cost = np.full((n_score + 1, n_det + 1), np.inf)
    cost[0, :] = 0  # 録音の先頭の雑音は無料で飛ばす
    back = {}
    for i in range(n_score + 1):
        for j in range(n_det + 1):
            if i == 0:
                continue
            best = (np.inf, None)
            if j > 0:
                c = cost[i - 1, j - 1] + (0 if score[i - 1][1] == notes[j - 1][2] else 3)
                best = min(best, (c, (i - 1, j - 1, "match")), key=lambda x: x[0])
                best = min(best, (cost[i, j - 1] + 1, (i, j - 1, "skip_det")), key=lambda x: x[0])  # 雑音
            best = min(best, (cost[i - 1, j] + 1, (i - 1, j, "skip_score")), key=lambda x: x[0])  # 取りこぼし
            cost[i, j] = best[0]
            back[(i, j)] = best[1]
    i, j = n_score, int(np.argmin(cost[n_score, :]))
    match = {}
    while i > 0 and back.get((i, j)):
        pi, pj, kind = back[(i, j)]
        if kind == "match" and score[i - 1][1] == notes[j - 1][2]:
            match[i - 1] = notes[j - 1][0]
        i, j = pi, pj
    return match


def phrase_heads(song, score, match):
    """{フレーズ名: 頭の秒数 or None}"""
    heads = {}
    for name, beat in phrase_head_beats(song, score):
        idx = next((k for k, (b, _) in enumerate(score) if abs(b - beat) < 1e-6), None)
        heads[name] = match.get(idx) if idx is not None else None
    return heads


def main():
    song = songs.load()
    score = load_melody_notes(song)
    for path in sys.argv[1:]:
        match = align(score, detect_notes(path))
        heads = phrase_heads(song, score, match)
        print(f"== {path}  楽譜の音 {len(score)} 個中 {len(match)} 個を検出")
        names = list(heads)
        for a, b in zip(names, names[1:] + [None]):
            ta, tb = heads[a], heads.get(b) if b else None
            line = f"  フレーズ{a:>3} の頭: " + (f"{ta:5.1f}秒" if ta is not None else "  （取れず）")
            if ta is not None and tb is not None and a != "前奏":
                dur = tb - ta
                line += f"  長さ {dur:4.1f}秒 → {song.PHRASE_BEATS * 60 / dur:5.1f} BPM" + (
                    "（一時停止を含む）" if dur > 10 else ""
                )
            print(line)
        missed = [NAMES[score[k][1]] for k in range(len(score)) if k not in match]
        print("  取りこぼした音:", " ".join(missed) if missed else "なし")


if __name__ == "__main__":
    main()
