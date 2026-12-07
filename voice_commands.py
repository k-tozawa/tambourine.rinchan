"""
voice_commands.py
演奏していないときだけ声を聞き、「りんちゃん、○○」を mimi で認識して、指示に変えるモジュール。

  - 音量で「話している区間」を切り出し（話し始め〜0.3秒の無音まで、最大5秒）、話し始めたらすぐ mimi につないで
    話している間に少しずつ送る（話し終わりから返事までを短くするため）
  - mimi は「りんちゃん」を「臨ちゃん」、「テンポ」を「店舗」などと書くことがあるので、読み方（カタカナ）で見分ける
  - 指示の言葉（「はじめよう」など）だけで受け取る。「リンチャン」に近い言葉なら「はーい！」と返事をする。
  - 「りんちゃん、＋指示ではない言葉」（または呼ばれてすぐの、指示ではない言葉）は、質問（"question"）として
    受け取る。答えは AI が考える（rin_chan.py、ai_coach.answer_question。2026-11-06）
    require_wake=True にすると、「リンチャン」と一緒のときだけ受け取る（まわりの話し声に反応しにくくする）
"""

import queue
import threading
import time
from collections import deque

import numpy as np
from scipy.signal import resample_poly

WAKE = "リンチャン"
COMMANDS = [  # (指示, 読み方に入っていれば、その指示とみなす言葉)
    ("again", ["モーイッカイ", "モウイッカイ"]),
    ("start", ["ハジメ"]),
    (
        "history",
        ["フリカエ", "コレマデ", "イママデ"],
    ),  # これまでの練習のふり返り（「これまでどうだった」は how より先に見る）
    ("how", ["ドーダッタ", "ドウダッタ"]),
    ("tempo", ["テンポ"]),
    ("dynamics", ["キョージャク", "キョウジャク"]),
    ("cue", ["アイズ"]),
    # 2026-10-29：「おしまい」が何度か言わないと通じなかったので、一部（オシマ・シマイ）だけ聞き取れても終わる
    ("end", ["オシマイ", "オシマ", "シマイ"]),
]


def _find_wake(reading):
    """読み方の中で「リンチャン」に 1 文字違いまで近いところを探し、その終わりの位置を返す（無ければ None）。
    Snowball から遠かったりすると、mimi が「明ちゃん」「リンカーン」「ベンチャー」などと聞き間違えるため（2026-10-26）。"""
    if WAKE in reading:
        return reading.index(WAKE) + len(WAKE)
    n = len(WAKE)
    for length in (n - 1, n, n + 1):
        for i in range(len(reading) - length + 1):
            part = reading[i : i + length]
            # 1 文字違いまで。「リン」で始まるか「ンチャ」が入っていれば 2 文字違いまで（「リンカーン」「ベンチャー」など）
            if _distance(part, WAKE) <= (2 if part.startswith("リン") or "ンチャ" in part else 1):
                return i + length
    return None


def _distance(a, b):
    """文字の入れかえ・足りない・余分を 1 回と数えた、a と b の違いの回数（編集距離）。"""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def find_command(reading):
    """読み方に指示の言葉があれば、その指示（無ければ None）。"""
    for name, keys in COMMANDS:
        if any(k in reading for k in keys):
            return name
    return None


QUESTION_MIN_CHARS = (
    4  # 「りんちゃん」のあとに、これだけ（読み方の文字数）話していたら質問とみなす。短いのは「ねえ」などの呼びかけ
)


def parse_command(reading):
    """読み方から指示を取り出す。「リンチャン」（に近い言葉）が無ければ None。指示の言葉が無ければ、
    続けて話していれば "question"（質問）、そうでなければ "call"（呼ばれただけ）。"""
    end = _find_wake(reading)
    if end is None:
        return None
    after = reading[end:]
    for name, keys in COMMANDS:
        if any(k in after for k in keys):
            return name
    return "question" if len(after) >= QUESTION_MIN_CHARS else "call"


class VoiceCommander:
    VOICE_DB = -45.0  # これより大きい音を「話している」とみなす（マイクの生の音）
    START_SEC = 0.25  # これ以上続いたら話し始めとみなす
    END_SILENCE_SEC = 0.3  # これだけ無音が続いたら話し終わりとみなす（2026-10-29：0.45 から短くして、返事を早くした。
    # 「りんちゃん、…どうだった？」と途中で切れても、呼ばれたあと AWAKE_SEC は指示だけで聞く）
    MAX_SEC = 5.0
    PRE_ROLL_SEC = (
        0.3  # 話し始め（音が VOICE_DB を超えた）より前の、これだけの音も一緒に送る（2026-10-29：静かに言い始めた
    )
    # 「おしまい」の頭が切れて「はい」と聞き取られ、何度も言わないと終わらなかったため）
    AWAKE_SEC = 6.0  # 「りんちゃん」と呼ばれてから、この秒数は「りんちゃん」なしでも指示を聞く

    def __init__(self, mimi, samplerate=48000, require_wake=False):
        """require_wake=True：指示の前に「りんちゃん」が必要（まわりの話し声が多いとき）。"""
        self.mimi = mimi
        self.require_wake = require_wake
        self.samplerate = samplerate
        self.listening = False  # 演奏していない、かつ、りんちゃんが話していないときだけ True にする
        self._buf, self._voice_sec, self._silence_sec = [], 0.0, 0.0
        self._results = queue.SimpleQueue()
        self.on_speech_end = None  # 話し終わったとき（聞き取りの結果を待たずに）呼ぶ関数
        self._chunks = None  # 今話している区間の声を、mimi に送るスレッドへ渡す列
        self._pending = []  # mimi につなぐ前（話し始めて START_SEC まで）の声
        self._awake_until = 0.0
        self._pre = deque()  # 話していないときの、直近 PRE_ROLL_SEC の音

    def feed(self, mono, now):
        """マイクの生の音（FluteListener.raw_handlers から呼ばれる）。"""
        if not self.listening:
            if self._buf:
                self._end(cancel=True)
            self._pre.clear()
            return
        dur = len(mono) / self.samplerate
        db = 20 * np.log10(np.sqrt(np.mean(np.square(mono, dtype=float))) + 1e-12)
        if db > self.VOICE_DB:
            if not self._buf:
                self._pending = list(self._pre)  # 話し始める前の音から送る
            self._pre.clear()
            self._voice_sec += dur
            self._silence_sec = 0.0
            self._add(mono)
            # 声が START_SEC 続いたら mimi につなぎ始め、それまでの声もまとめて送る（物音のたびにつながないように。
            # つなぐ回数が多すぎて、mimi の音声認識に断られた（HTTP 401）ことがあるため。2026-10-26）
            if self._chunks is None and self._voice_sec >= self.START_SEC:
                self._chunks = queue.SimpleQueue()
                for m in self._pending:
                    self._chunks.put(m)
                threading.Thread(target=self._stream, args=(self._chunks,), daemon=True).start()
        elif self._buf:
            self._silence_sec += dur
            self._add(mono)
            if self._silence_sec >= self.END_SILENCE_SEC:
                self._end(cancel=self._voice_sec < self.START_SEC)
        else:
            self._pre.append(mono.copy())
            while len(self._pre) * dur > self.PRE_ROLL_SEC:
                self._pre.popleft()
        if self._buf and len(self._buf) * dur >= self.MAX_SEC:
            self._end(cancel=self._voice_sec < self.START_SEC)

    def _add(self, mono):
        self._buf.append(True)
        if self._chunks is None:
            self._pending.append(mono.copy())
        else:
            self._chunks.put(mono.copy())

    def _end(self, cancel):
        """区間の終わり。短すぎる音（物音など）なら認識をやめる（まだつないでいなければ、つながない）。"""
        if self._chunks is not None:
            self._chunks.put("cancel" if cancel else "end")
            if not cancel and self.on_speech_end:
                self.on_speech_end()
        self._buf, self._voice_sec, self._silence_sec, self._chunks, self._pending = [], 0.0, 0.0, None, []

    def _stream(self, chunks):
        """別スレッド：mimi につなぎ、届いた声から順に 16kHz にして送る。"end" で結果を受け取る。"""
        try:
            stream = self.mimi.open_stream()
        except Exception as e:  # ネットが切れているときなど  # noqa: BLE001
            print(f"[voice] 音声認識できませんでした: {e}")
            return
        step = self.samplerate // np.gcd(self.samplerate, 16000)
        rest = np.zeros(0)
        try:
            while True:
                item = chunks.get()
                if isinstance(item, str):
                    break
                x = item.astype(float)
                if np.abs(x).max() <= 1.0:
                    x = x * 32767  # sounddevice の float を 16bit に
                # 48kHz → 16kHz は 3 サンプルを 1 つにするので、3 の倍数ずつ変換し、余りは次に回す
                x = np.concatenate([rest, x])
                n = len(x) - len(x) % step
                stream.send(resample_poly(x[:n], 16000, self.samplerate))
                rest = x[n:]
            if item == "cancel":
                stream.cancel()
                return
            text, reading = stream.finish()
        except Exception as e:  # 聞き取れなくても、次の呼びかけを待つ  # noqa: BLE001
            print(f"[voice] 音声認識できませんでした: {e}")
            return
        command = parse_command(reading)
        if command is None and (not self.require_wake or time.monotonic() < self._awake_until):
            # 「りんちゃん」なしでも指示の言葉だけで聞く（mimi が「りんちゃん」を毎回ちがう言葉に聞き間違えるため。
            # 聞くのは演奏していないときだけなので、演奏の邪魔にはならない）。require_wake=True なら、
            # 呼ばれたすぐあとだけ
            command = find_command(reading)
        if command is None and text and time.monotonic() < self._awake_until:
            command = "question"  # 「りんちゃん」と呼ばれてすぐの、指示ではない言葉は質問
        if command == "call":
            self._awake_until = time.monotonic() + self.AWAKE_SEC
        elif command:
            self._awake_until = 0.0
        if command:
            self._results.put((command, text))
        elif text:
            print(f"[voice] （りんちゃんへの呼びかけではない）{text}（読み：{reading}）")

    def get_commands(self):
        out = []
        while not self._results.empty():
            out.append(self._results.get())
        return out
