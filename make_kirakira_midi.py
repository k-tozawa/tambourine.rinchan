"""
make_kirakira_midi.py
きらきら星のMIDIファイルを自作するスクリプト

- Track 0: フルートのメロディ（参考用。ロボット制御には使わない）
- Track 1: タンバリンパート（General MIDIの打楽器チャンネルch10、ノート54=Tambourine）
           1・3拍（表拍、2拍に1回）で配置する

きらきら星フルコーラス（きらきら星→上の空高く→きらきら星、全12小節、4/4拍子）を、
楽譜から書き起こしている。

出力: kirakiraboshi.mid
"""

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

TICKS_PER_BEAT = 480  # mido のデフォルト
TEMPO_BPM = 75  # 四分音符=75BPM（2026-09-28 の通し録音3回の実測が70〜82BPMだったため）

# ノート番号（オクターブはC4=60を基準。演奏のしやすさに応じて後で移調してもよい）
NOTE = {
    "ド": 60,
    "レ": 62,
    "ミ": 64,
    "ファ": 65,
    "ソ": 67,
    "ラ": 69,
    "シ": 71,
}

Q = TICKS_PER_BEAT  # 四分音符 = 1拍
H = TICKS_PER_BEAT * 2  # 二分音符 = 2拍
DQ = int(TICKS_PER_BEAT * 1.5)  # 付点四分音符 = 1.5拍
E = TICKS_PER_BEAT // 2  # 八分音符 = 0.5拍（休符用）

# (音名 or None(休符), 長さ[tick]) のリスト。1フレーズ=2小節=7音+休符などで構成
MELODY = [
    # 1: きらきら星
    ("ド", Q),
    ("ド", Q),
    ("ソ", Q),
    ("ソ", Q),
    ("ラ", Q),
    ("ラ", Q),
    ("ソ", H),
    # 2: (どんなに不思議
    ("ファ", Q),
    ("ファ", Q),
    ("ミ", Q),
    ("ミ", Q),
    ("レ", Q),
    ("レ", Q),
    ("ド", H),
    # 3: 上の空高く
    ("ソ", Q),
    ("ソ", Q),
    ("ファ", Q),
    ("ファ", Q),
    ("ミ", Q),
    ("ミ", Q),
    ("レ", H),
    # 4: 光る星よ (末尾に8分休符、楽譜の表記通り)
    ("ソ", Q),
    ("ソ", Q),
    ("ファ", Q),
    ("ファ", Q),
    ("ミ", Q),
    ("ミ", Q),
    ("レ", DQ),
    (None, E),
    # 5: きらきら星
    ("ド", Q),
    ("ド", Q),
    ("ソ", Q),
    ("ソ", Q),
    ("ラ", Q),
    ("ラ", Q),
    ("ソ", H),
    # 6: どんなに不思議
    ("ファ", Q),
    ("ファ", Q),
    ("ミ", Q),
    ("ミ", Q),
    ("レ", Q),
    ("レ", Q),
    ("ド", H),
]


def build_flute_track():
    track = MidiTrack()
    track.name = "Flute (reference)"
    pending_rest = 0  # 休符分をため込み、次のnote_onのtimeに乗せる
    for name, dur in MELODY:
        if name is None:
            pending_rest += dur
            continue
        note = NOTE[name]
        track.append(Message("note_on", channel=0, note=note, velocity=80, time=pending_rest))
        pending_rest = 0
        track.append(Message("note_off", channel=0, note=note, velocity=0, time=dur))
    return track


def build_tambourine_track():
    """1・3拍（表拍、2拍に1回）でノート54(Tambourine)を打つトラック。

    メロディと同じ拍数分だけ、2拍ごとに1回配置する。
    """
    track = MidiTrack()
    track.name = "Tambourine"

    total_ticks = sum(dur for _name, dur in MELODY)
    hit_interval = TICKS_PER_BEAT * 2  # 2拍ごと
    n_hits = total_ticks // hit_interval

    prev_end = 0
    for i in range(n_hits):
        hit_time = i * hit_interval
        gap = hit_time - prev_end
        track.append(Message("note_on", channel=9, note=54, velocity=100, time=gap))
        track.append(Message("note_off", channel=9, note=54, velocity=0, time=10))
        prev_end = hit_time + 10
    return track


def main():
    mid = MidiFile(ticks_per_beat=TICKS_PER_BEAT)

    tempo_track = MidiTrack()
    tempo_track.append(MetaMessage("set_tempo", tempo=bpm2tempo(TEMPO_BPM), time=0))
    tempo_track.append(MetaMessage("track_name", name="Tempo", time=0))
    mid.tracks.append(tempo_track)

    mid.tracks.append(build_flute_track())
    mid.tracks.append(build_tambourine_track())

    mid.save("kirakiraboshi.mid")
    print(f"saved kirakiraboshi.mid (tempo={TEMPO_BPM}BPM, ticks_per_beat={TICKS_PER_BEAT})")


if __name__ == "__main__":
    main()
