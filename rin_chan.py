"""
rin_chan.py
アンサンブルロボ「丹波 鈴（たんば りん）ちゃん」の、演奏以外の部分：
  - 話す（mimi の音声合成）。話している間は耳をふさぐ（自分の声を、フルートや声の指示と間違えないように）
  - 演奏を録音する（演奏の始まりから終わりまで。練習レポートの材料）
  - 声の指示に返事をする（voice_commands.py。演奏していないときだけ）
  - 曲が終わったら、練習レポートを作って、ひとこと話す（practice_report.py）

  あなた                     りんちゃん
  「りんちゃん、始めよう」   「はーい！いつでもどうぞ」
  「りんちゃん、もう一回」   「はーい、もう一回いこう！」（最初から待ち直す）
  「りんちゃん、どうだった？」 練習レポートのひとこと
  「りんちゃん、テンポは？」「強弱は？」「合図は？」  レポートのその部分
  「りんちゃん、ふりかえって」「これまでどうだった？」  これまでの練習の軌跡のまとめ（practice_history.py）
  「りんちゃん、どうしたらうまくなる？」など、ほかの質問  今回の演奏と練習の記録をもとに、AI が答える（ai_coach.py）
  「りんちゃん、おしまい」   「おつかれさまー！またやろうね」（終わる）
"""

import io
import os
import re
import threading
import time
from collections import deque

import numpy as np
from scipy.io import wavfile

REPLIES = {
    "call": "はーい！",
    "start": "はーい！いつでもどうぞ",
    "again": "はーい、もう一回いこう！",
    "end": "おつかれさまー！またやろうね",
    "no_report": "まだ一緒に演奏していないよ。",
    "thinking": "ちょっと待ってね、いま考えているよ。",
    "history": "これまでの練習を、ふりかえってみるね。",
    "question": "えーっとね。",
    "no_answer": "ごめんね、いまはうまく答えられないよ。",
}


class Speaker:
    """mimi で話す。話している間は listener の耳をふさぐ。"""

    def __init__(self, mimi, listener):
        self.mimi, self.listener = mimi, listener
        self.speaking_until = 0.0
        self._lock = threading.Lock()
        self._cache = {}  # 一度作った声は取っておく（決まったセリフは、作る時間 約 0.4 秒をなくす）

    def prepare(self, texts):
        """決まったセリフの声を、先に作っておく（別スレッドで）。"""

        def run():
            for text in texts:
                for part in _sentences(text):
                    try:
                        self._synthesize(part)
                    except Exception:  # 先に作っておくだけ。失敗したら話すときに作り直す  # noqa: BLE001, S110
                        pass

        threading.Thread(target=run, daemon=True).start()

    def _synthesize(self, text):
        if text not in self._cache:
            self._cache[text] = self.mimi.synthesize(text)
        return self._cache[text]

    @property
    def speaking(self):
        return time.monotonic() < self.speaking_until

    def say(self, text, wait=False):
        print(f"[りんちゃん] {text}")
        th = threading.Thread(target=self._say, args=(text,), daemon=True)
        th.start()
        if wait:
            th.join()

    def _say(self, text):
        import sounddevice as sd

        # 1 文ずつ声にして、話している間に次の文を作る（練習レポートのような長い文をまるごと声にすると、
        # 話し始めるまで 2.5 秒待たせたため。2026-10-29）
        parts = _sentences(text)
        made = {}

        def make(i):
            try:
                made[i] = self._synthesize(parts[i])
            except Exception as e:  # 失敗は、話す順番が来たところで扱う  # noqa: BLE001
                made[i] = e

        with self._lock:
            th = threading.Thread(target=make, args=(0,), daemon=True)
            th.start()
            for i in range(len(parts)):
                th.join()
                data = made.pop(i)
                if i + 1 < len(parts):
                    th = threading.Thread(target=make, args=(i + 1,), daemon=True)
                    th.start()
                if isinstance(data, Exception):
                    print(f"[りんちゃん] 話せませんでした（{data}）")
                    return
                sr, audio = wavfile.read(io.BytesIO(data))
                dur = len(audio) / sr
                self.speaking_until = time.monotonic() + dur + 0.3
                self.listener.notify_own_hit(ring_out_sec=dur + 0.3)  # 自分の声を聞かないように耳をふさぐ
                sd.play(audio, sr)
                sd.wait()


def _sentences(text):
    """話す文を「。！？」で区切る（区切りの記号は前の文に付けたまま）。"""
    parts = [p for p in re.split(r"(?<=[。！？])", text) if p.strip()]
    return parts or [text]


class LiveRecorder:
    """マイクの生の音を、演奏の始まり（少し前から）から終わりまで録音する。"""

    PRE_ROLL_SEC = 3.0

    def __init__(self, samplerate=48000, outdir="recordings"):
        self.samplerate, self.outdir = samplerate, outdir
        self._pre = deque()
        self._buf = None
        self._lock = threading.Lock()

    def feed(self, mono, now):
        block = (np.clip(mono, -1, 1) * 32767).astype(np.int16) if mono.dtype.kind == "f" else mono.astype(np.int16)
        with self._lock:
            if self._buf is not None:
                self._buf.append(block)
            else:
                self._pre.append(block)
                while sum(len(b) for b in self._pre) > self.PRE_ROLL_SEC * self.samplerate:
                    self._pre.popleft()

    def start(self):
        with self._lock:
            self._buf = list(self._pre)

    def cancel(self):
        with self._lock:
            self._buf = None

    def stop(self, prefix="live"):
        """録音を止めて保存し、ファイルのパスを返す。"""
        with self._lock:
            buf, self._buf = self._buf, None
        if not buf:
            return None
        os.makedirs(self.outdir, exist_ok=True)
        path = os.path.join(self.outdir, time.strftime(f"{prefix}_%m%d_%H%M%S.wav"))
        wavfile.write(path, self.samplerate, np.concatenate(buf))
        return path


class RinChan:
    def __init__(self, listener, follower, log, use_voice=True):
        """log：練習の記録（practice_log.PracticeLog）。録音とレポート作りはそちらがして、りんちゃんは話すだけ。"""
        from mimi_client import Mimi
        from voice_commands import VoiceCommander

        self.listener, self.follower, self.log = listener, follower, log
        self.mimi = Mimi()
        self.speaker = Speaker(self.mimi, listener)
        self.speaker.prepare(REPLIES.values())
        log.on_report = self._on_report
        self.voice = VoiceCommander(self.mimi, samplerate=listener.samplerate) if use_voice else None
        if self.voice:
            listener.raw_handlers.append(self.voice.feed)
            self.voice.on_speech_end = self._quick_ack
        self.finished = False  # 「おしまい」と言われたら True
        self._acked = False  # レポートを作っている間に「ちょっと待ってね」をもう言ったか

    def _quick_ack(self):
        """レポートを作っている間に話しかけられたら、聞き取りの結果（0.5〜1 秒かかる）を待たずに「ちょっと待ってね」と
        言う（黙っていると、見ている人に何が起きているかわからないため。2026-10-29）。"""
        if self.log.making_report and not self._acked:
            self._acked = True
            self.speaker.say(REPLIES["thinking"])

    def _on_report(self, report):
        self._acked = False
        self.speaker.say(report["speech"])

    def on_event(self, event):
        """ScoreFollower の出来事（started / ended など）を受け取る。録音と記録は PracticeLog がする。"""

    def _history(self):
        from ai_coach import history_speech
        from practice_history import load_history, summary_speech, write_page

        write_page()
        print("[りんちゃん] 練習の軌跡：http://rock-pi-4b.local:8081/")
        self.speaker.say(history_speech(load_history()) or summary_speech())

    def update(self):
        """main のループから呼ぶ。演奏していないときだけ声を聞き、指示に答える。"""
        if not self.voice:
            return
        self.voice.listening = self.follower.state == "idle" and not self.speaker.speaking
        for command, text in self.voice.get_commands():
            print(f"[voice] 「{text}」→ {command}")
            self.respond(command, text)

    def _answer(self, question):
        """質問に、今回の演奏と練習の記録をもとに AI が答える（数秒かかるので別スレッド）。"""
        from ai_coach import answer_question
        from practice_history import load_history

        report = None if self.log.making_report else self.log.report
        answer = answer_question(question, report, load_history(), self.follower.song)
        print(f"[りんちゃん] 質問「{question}」への答え{'（AI）' if answer else ''}：{answer or REPLIES['no_answer']}")
        self.speaker.say(answer or REPLIES["no_answer"])

    def respond(self, command, text=""):
        if command in ("call", "start", "end"):
            self.speaker.say(REPLIES[command], wait=(command == "end"))
            if command == "end":
                self.finished = True
        elif command == "again":
            self.log.cancel()
            self.follower.reset()
            self.speaker.say(REPLIES["again"])
        elif command == "history":
            # 声でまとめを話し、ページも作り直す（ブラウザで開いているページは 15 秒ごとに読み込み直す）。
            # まとめの文は AI に作ってもらう（数秒かかるので先にひとこと。使えないときは決まった文。ai_coach.py）
            self.speaker.say(REPLIES["history"])
            threading.Thread(target=self._history, daemon=True).start()
        elif command in ("how", "tempo", "dynamics", "cue"):
            report = self.log.report
            if self.log.making_report:
                if not self._acked:  # 話し終わったときに、もう言っていなければ
                    self._acked = True
                    self.speaker.say(REPLIES["thinking"])
            elif report is None:
                self.speaker.say(REPLIES["no_report"])
            elif command == "how":
                self.speaker.say(report["speech"])
            else:
                self.speaker.say(report["topics"][command])
        elif command == "question":
            # 決まった指示ではない質問は、AI に答えてもらう。数秒かかるので、先にひとこと
            self.speaker.say(REPLIES["question"])
            threading.Thread(target=self._answer, args=(text,), daemon=True).start()
