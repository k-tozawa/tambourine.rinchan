"""
midi_schedule.py
曲のMIDIファイル（songs/ の曲の決めごとの MIDI）から、タンバリンを叩くタイミングを
「演奏開始検出からの絶対秒数」のリストとして取り出すモジュール。

設計方針:
- 「いつ叩くか」はMIDIから事前に読み込んだ決め打ちスケジュールとして扱う
  （音声処理の遅延を叩くタイミングに乗せないため）
- 本編の前に演奏者が前奏（ピックアップフレーズ。きらきら星なら「ド・シ・ド・休符」）を吹く。
  開始検出はこの前奏の最初の音で発火するため、MIDI上のタンバリンの
  タイミング（本編の頭を0とした値）に、前奏の長さ(song.PICKUP_BEATS拍分)を
  オフセットとして足したものが、実際に使うスケジュールになる
"""

import mido

TAMBOURINE_CHANNEL = 9  # General MIDI 打楽器チャンネル（0始まりなのでch10 = 9）
TAMBOURINE_NOTE = 54  # General MIDI: Tambourine


def load_tambourine_schedule(song):
    """曲のMIDIファイルを読み込み、タンバリンを叩くタイミングを
    「ピックアップフレーズを含めた、開始検出からの絶対秒数」のリストとして返す。
    """
    mid = mido.MidiFile(song.MIDI_PATH)
    ticks_per_beat = mid.ticks_per_beat
    tempo = 500000  # デフォルト(120BPM相当)。set_tempoがあれば上書きされる

    hit_ticks = []
    for track in mid.tracks:
        abs_ticks = 0
        for msg in track:
            abs_ticks += msg.time
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif (
                msg.type == "note_on"
                and msg.channel == TAMBOURINE_CHANNEL
                and msg.note == TAMBOURINE_NOTE
                and msg.velocity > 0
            ):
                hit_ticks.append(abs_ticks)

    hit_ticks.sort()

    pickup_offset_ticks = song.PICKUP_BEATS * ticks_per_beat
    return [mido.tick2second(t + pickup_offset_ticks, ticks_per_beat, tempo) for t in hit_ticks]


def load_beat_sec(song):
    """曲のMIDIファイルのテンポ(最初のset_tempo)から、1拍の秒数を返す。"""
    mid = mido.MidiFile(song.MIDI_PATH)
    for track in mid.tracks:
        for msg in track:
            if msg.type == "set_tempo":
                return msg.tempo / 1_000_000
    return 0.5  # set_tempoが無ければMIDIのデフォルト(120BPM)


def snap_to_phrase(elapsed_sec, beat_sec, song):
    """一時停止した位置(開始からの秒数)を、再開するフレーズの頭(秒数)に合わせる。

    フレーズの最後の音まで来ていたら吹き終わったとみなして次のフレーズの頭、
    それより前ならつっかえたとみなしてそのフレーズの頭を返す。
    - 本編のフレーズ：最後の音（伸ばす音）は song.PHRASE_LAST_NOTE_BEAT 拍目から（きらきら星は6拍目）
    - ピックアップ：最後の音は song.PICKUP_LAST_NOTE_BEAT 拍目から（きらきら星は最後のドが4拍目から。ドは6拍目
      ちょうどで終わるので、本編と同じ6拍目を境目にすると、少し短く切っただけでピックアップの頭に戻ってしまう）
    前奏とフレーズの長さが違う曲でも、本編はフレーズの長さで区切る。
    """
    pickup_sec = song.PICKUP_BEATS * beat_sec
    phrase_sec = song.PHRASE_BEATS * beat_sec
    if elapsed_sec < pickup_sec:
        if elapsed_sec >= song.PICKUP_LAST_NOTE_BEAT * beat_sec:
            return pickup_sec
        return 0.0
    k = int((elapsed_sec - pickup_sec) // phrase_sec)
    head = pickup_sec + k * phrase_sec
    if elapsed_sec - head >= song.PHRASE_LAST_NOTE_BEAT * beat_sec:
        head += phrase_sec
    return head


def load_melody_notes(song):
    """フルートが吹く音を (拍, 音名) のリストで返す（前奏の song.PICKUP_NOTES＋MIDI のメロディ）。
    拍は前奏の最初のドを0とする。同じ音が続くところ（ドド・ソソ…）は、音程では区切れないので
    1つにまとめる（テンポ追従と録音の解析で、音程が変わるところを合わせどころに使うため）。
    """
    mid = mido.MidiFile(song.MIDI_PATH)
    notes = list(song.PICKUP_NOTES)
    for track in mid.tracks:
        tick, melody = 0, []
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and msg.channel != TAMBOURINE_CHANNEL:
                melody.append((song.PICKUP_BEATS + tick / mid.ticks_per_beat, msg.note % 12))
        if melody:
            notes += melody
            break
    merged = []
    for beat, pc in notes:
        if merged and merged[-1][1] == pc and beat - merged[-1][0] <= 1.0:
            continue
        merged.append((beat, pc))
    return merged


def phrase_head_beats(song, melody_notes):
    """[(フレーズ名, 頭の拍)]。前奏（"前奏", 0）と、本編のフレーズ（"1", "2", …）。最後の音までのフレーズを数える。"""
    last = max(b for b, _ in melody_notes)
    n = int((last - song.MAIN_BEAT) // song.PHRASE_BEATS) + 1
    return [("前奏", 0.0)] + [(str(k), float(song.MAIN_BEAT + (k - 1) * song.PHRASE_BEATS)) for k in range(1, n + 1)]


if __name__ == "__main__":
    import songs

    song = songs.load()
    schedule = load_tambourine_schedule(song)
    print(f"{song.NAME}：{len(schedule)} 回叩く")
    print("最初の10回:", [round(t, 2) for t in schedule[:10]])
    print(f"ピックアップ終了(本編スタート)予定: {song.PICKUP_BEATS} 拍後")
    print(f"最後の1回: {schedule[-1]:.2f} 秒後")
