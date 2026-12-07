"""
songs/
りんちゃんが合奏する曲。曲ごとの決めごと（MIDI ファイル、前奏、フレーズ、強弱の予定、テンポの範囲）は、
曲ごとに 1 つのファイル（songs/kirakiraboshi.py）にまとめてある。ほかのファイルは曲によらない。

ほかの曲にするとき：
  1. songs/kirakiraboshi.py をコピーして、その曲に合わせて書き換える（例：songs/furusato.py）
  2. その曲の MIDI ファイルを用意する（書き方は songs/kirakiraboshi.py の MIDI のところ）
  3. 下の DEFAULT を "furusato" にする。または venv/bin/python main.py --song furusato
     （--song で選んだ曲は select() で覚えておき、練習の記録やりんちゃんのふり返りも、その曲のものを使う）
"""

import importlib
import os

DEFAULT = "kirakiraboshi"
_selected = None  # select() で選んだ曲

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED = [
    "NAME",
    "MIDI",
    "PICKUP_NOTES",
    "PICKUP_BEATS",
    "PICKUP_LAST_NOTE_BEAT",
    "BEATS_PER_BAR",
    "PHRASE_BEATS",
    "PHRASE_LAST_NOTE_BEAT",
    "PHRASE_PLAN",
    "WAIT_HEAD_PHRASES",
    "BPM_RANGE",
]


def load(key=None):
    """曲の決めごとを読み込む（key は songs/ の中のファイル名。省くと select() で選んだ曲、無ければ DEFAULT）。"""
    key = key or _selected or DEFAULT
    song = importlib.import_module(f"songs.{key}")
    missing = [name for name in REQUIRED if not hasattr(song, name)]
    if missing:
        raise ValueError(f"songs/{key}.py に {', '.join(missing)} がありません")
    song.KEY = key
    song.MAIN_BEAT = song.PICKUP_BEATS  # 本編の最初の拍
    song.MIDI_PATH = os.path.join(ROOT, song.MIDI)  # どこから動かしても見つかるように
    return song


def select(key=None):
    """この先 load() で使う曲を選んで、その曲を返す（main.py などの --song）。"""
    global _selected
    song = load(key)
    _selected = song.KEY
    return song


def target_bpm(song):
    """曲の目標のテンポ（MIDI ファイルのテンポ）。"""
    from midi_schedule import load_beat_sec

    return round(60 / load_beat_sec(song))
