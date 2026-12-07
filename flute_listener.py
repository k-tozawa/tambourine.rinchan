"""
flute_listener.py
フルートの音だけを聞いて音量を測るモジュール

タンバリンの打撃音を「周波数」と「タイミング」の両方で除外する。
  1. バンドパスフィルタ：フルートの音域だけを残す（タンバリンの金属音・広帯域ノイズを減衰）
  2. ゲーティング：ロボット自身が叩く前後は、その区間の測定値を更新しない（自分の音を拾わないため）

「いつ叩くか」はMIDIスケジュールで事前に分かっている、という設計方針を利用し、
叩く命令を出すタイミングで notify_own_hit() を呼ぶだけで、ちょうどその瞬間から
「余韻が消えるまでの時間」を自動で無視できるようにしている。

音量に加えて、ブロックごと（約21ms）に音程（音名）も測り、フレーム (時刻, 音名, 音量dB, ゲート中か) を
get_frames() で取り出せるようにしている（テンポ追従 score_follower.py 用）。
"""

import queue
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, sosfilt_zi

from pitch import pitch_class, yin_f0

PITCH_SR_TARGET = 16000  # 音程はこのくらいに間引いてから測る（フィルタ後なので2500Hz以上は残っていない）
PITCH_WINDOW = 1024  # 間引き後のサンプル数（16kHzで64ms）


class FluteListener:
    def __init__(
        self,
        samplerate=44100,
        blocksize=1024,
        device=None,
        low_hz=250.0,  # フルートの実用音域下限あたり
        high_hz=2500.0,  # 倍音まで含めた上限あたり（タンバリンの高域ノイズは除外される）
        gate_margin_sec=0.05,  # 叩く号令を出してから実際に音が鳴るまでの余裕分
    ):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.device = device
        self.gate_margin_sec = gate_margin_sec

        # --- バンドパスフィルタの設計 ---
        sos = butter(N=4, Wn=[low_hz, high_hz], btype="bandpass", fs=samplerate, output="sos")
        self._sos = sos
        self._zi = sosfilt_zi(sos)  # ストリーミング用の内部状態（ブロックをまたいで保持する）

        self._lock = threading.Lock()
        self._current_rms = 0.0  # 直近ブロックのRMS（フィルタ後）
        self._gates = []  # 耳をふさぐ区間 [(始め, 終わり)]（自分の打撃音・話し声を無視する）
        self._history = deque(maxlen=200)  # (時刻, RMS) の履歴。get_average_volume()用（約4秒分）
        self._stream = None

        # --- 音程用 ---
        self._decim = max(1, int(round(samplerate / PITCH_SR_TARGET)))
        self.pitch_sr = samplerate / self._decim
        self._pitch_buf = np.zeros(PITCH_WINDOW)
        self._frames = queue.SimpleQueue()
        # マイクの生の音（フィルタ前）を受け取りたいもの（声の指示・演奏の録音）。handler(mono, now) の形
        self.raw_handlers = []

    def _callback(self, indata, frames, time_info, status):
        if status:
            print("audio status:", status)
        self.process_block(indata[:, 0], time.monotonic())

    def process_block(self, mono, now):
        """1ブロック分の音を処理する（マイクのコールバックから呼ばれる。録音のシミュレーションでも使う）。"""
        for handler in self.raw_handlers:
            handler(mono, now)
        filtered, self._zi = sosfilt(self._sos, mono, zi=self._zi)
        rms = float(np.sqrt(np.mean(filtered**2)))

        # 音程：間引いて直近 PITCH_WINDOW サンプルで測る（過去の音だけを使う）
        dec = filtered[:: self._decim]
        self._pitch_buf = np.concatenate((self._pitch_buf, dec))[-PITCH_WINDOW:]
        win_db = 20 * np.log10(np.sqrt(np.mean(self._pitch_buf**2)) + 1e-12)
        pc = pitch_class(yin_f0(self._pitch_buf, self.pitch_sr))

        with self._lock:
            self._gates = [(a, b) for a, b in self._gates if b > now]
            gated = any(a <= now < b for a, b in self._gates)
            if not gated:
                # ロボット自身の打撃音の余韻中は更新しない（直前の値を維持）
                self._current_rms = rms
                self._history.append((now, rms))
        self._frames.put((now, pc, win_db, gated))

    def get_frames(self):
        """たまっているフレーム (時刻, 音名, 音量dB, ゲート中か) を全部取り出す。"""
        out = []
        while True:
            try:
                out.append(self._frames.get_nowait())
            except queue.Empty:
                return out

    def start(self):
        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            channels=1,
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    def get_volume(self):
        """直近のフルート音量（RMS、フィルタ後）を返す。ゲート中は直前の値のまま。"""
        with self._lock:
            return self._current_rms

    def get_average_volume(self, window_sec=0.5):
        """直近 window_sec 秒のフルート音量の平均（RMS、フィルタ後）を返す。
        叩く強さを決める用。一瞬の値だと息つぎや音の切り替わりで極端に小さくなるため平均する。
        ゲート中は履歴が追加されないので、最後に測れた区間（自打音の直前）の平均になる。
        """
        with self._lock:
            if not self._history:
                return 0.0
            last_t = self._history[-1][0]
            recent = [rms for t, rms in self._history if t >= last_t - window_sec]
        return float(np.sqrt(np.mean(np.square(recent))))

    def notify_own_hit(self, ring_out_sec=0.3, now=None, delay=0.0):
        """
        叩く命令を出すのと同じタイミングで呼ぶこと。
        命令から delay 秒後（実際にタンバリンが鳴る時刻）から ring_out_sec 秒間、耳をふさぐ（測定を更新しない）。
        ring_out_sec は実際にタンバリンを叩いて、音が収まるまでの時間を計測して決める。
        """
        now = time.monotonic() if now is None else now
        start = now + delay - (self.gate_margin_sec if delay > 0 else 0.0)
        with self._lock:
            self._gates.append((start, now + delay + self.gate_margin_sec + ring_out_sec))


if __name__ == "__main__":
    # 簡易動作確認：フルート音量を1秒おきに表示するだけ
    listener = FluteListener()
    listener.start()
    try:
        while True:
            print(f"flute rms: {listener.get_volume():.4f}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        listener.stop()
