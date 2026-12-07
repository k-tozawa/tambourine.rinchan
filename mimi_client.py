"""
mimi_client.py
Fairy Devices の音声 AI「mimi」で、音声認識（ロボットへの声の指示）と音声合成（ロボットが話す）を行うモジュール。
（演奏していないときだけ使う。演奏中の合図とは別）

認証情報はコードに書かない：
  - アプリID：.env の MIMI_APP_ID（環境変数でもよい）
  - シークレット：MIMI_SECRET_FILE で指定したファイル（既定は secret）。どちらも git に入れない（.gitignore 済み）

参考：公式サンプル https://github.com/FairyDevicesRD/mimi.example.python
  - 認証：https://auth.mimi.fd.ai/v2/token（アプリの認証情報でアクセストークンを取る）
  - 音声認識：wss://asr.mimi.fd.ai/v1/recognize/nict（16bit・モノラルの PCM を送り、最後に recog-break）。
    nict-asr を使う。「りんちゃん」を人の名前として正しく聞き取る
  - 音声合成：https://tts.mimi.fd.ai/v1/synthesis/nict（文章を送ると WAV が返る）

使い方（試し）:
  venv/bin/python mimi_client.py say "こんにちは、タンバリンロボットです"
  venv/bin/python mimi_client.py listen 3     # 3秒聞いて、認識した文字を出す（Snowball）
"""

import asyncio
import io
import json
import os
import threading
import time

import numpy as np
import requests

AUTH_URL = "https://auth.mimi.fd.ai/v2/token"
ASR_URL = "wss://asr.mimi.fd.ai:443/v1/recognize/nict"
TTS_URL = "https://tts.mimi.fd.ai/v1/synthesis/nict"
SCOPES = [
    "https://apis.mimi.fd.ai/auth/nict-asr/websocket-api-service",
    "https://apis.mimi.fd.ai/auth/nict-tts/http-api-service",
]
ASR_RATE = 16000
# 取ったトークンと期限を保存しておくファイル。期限までは、起動し直しても同じトークンを使う
# （起動のたびに取り直すと、取る回数が多くなるため。2026-10-26）。git には入れない
TOKEN_CACHE = ".mimi_token.json"


def _load_env(path=".env"):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        for line in lines:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                for sep in (" #", "\t#"):  # 行の途中のコメント（「KEY=値  # メモ」）を外す
                    v = v.split(sep, 1)[0]
                os.environ.setdefault(k.strip(), v.strip())


class Mimi:
    def __init__(self):
        _load_env()
        self.app_id = os.environ["MIMI_APP_ID"]
        with open(os.environ.get("MIMI_SECRET_FILE", "secret"), encoding="utf-8") as f:
            self._secret = f.read().strip()
        self._token, self._expires = None, 0.0
        self._token_lock = threading.Lock()
        try:
            with open(TOKEN_CACHE, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("app_id") == self.app_id and cached.get("scopes") == SCOPES:
                self._token, self._expires = cached["token"], cached["expires"]
        except (OSError, ValueError, KeyError):
            pass

    def token(self, refresh=False):
        """アクセストークン（期限の1分前まで使い回す）。refresh=True なら取り直す。
        声を作る・聞くなど、いくつもの処理から同時に呼ばれるので、取りに行くのは一度に 1 つだけにする
        （ほぼ同時に取り直すと、古いほうが使えなくなって HTTP 401 になったことがあるため。2026-10-26）。"""
        with self._token_lock:
            return self._get_token(refresh)

    def _get_token(self, refresh):
        if refresh or self._token is None or time.time() > self._expires - 60:
            resp = requests.post(
                AUTH_URL,
                data={
                    "client_id": self.app_id,
                    "client_secret": self._secret,
                    "grant_type": "https://auth.mimi.fd.ai/grant_type/application_credentials",
                    "scope": ";".join(SCOPES),
                },
                timeout=10,
            )
            resp.raise_for_status()
            info = resp.json()
            self._token, self._expires = info["accessToken"], time.time() + info["expires_in"]
            try:
                fd = os.open(TOKEN_CACHE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(
                        {"app_id": self.app_id, "scopes": SCOPES, "token": self._token, "expires": self._expires}, f
                    )
            except OSError:
                pass
        return self._token

    # ---------------------------------------------------------------- 音声合成（ロボットが話す）
    def synthesize(self, text, lang="ja"):
        """文章を読み上げた WAV のバイト列を返す。"""
        resp = requests.post(
            TTS_URL, headers={"Authorization": f"Bearer {self.token()}"}, data={"text": text, "lang": lang}, timeout=20
        )
        if resp.status_code == 401:  # 断られたら、トークンを取り直して 1 回だけやり直す
            resp = requests.post(
                TTS_URL,
                headers={"Authorization": f"Bearer {self.token(refresh=True)}"},
                data={"text": text, "lang": lang},
                timeout=20,
            )
        resp.raise_for_status()
        return resp.content

    def say(self, text, lang="ja"):
        """文章を読み上げて、スピーカーから流す（終わるまで待つ）。"""
        import sounddevice as sd
        from scipy.io import wavfile

        sr, audio = wavfile.read(io.BytesIO(self.synthesize(text, lang)))
        sd.play(audio, sr)
        sd.wait()

    # ---------------------------------------------------------------- 音声認識（声の指示）
    def recognize(self, pcm16, rate=ASR_RATE, with_reading=False):
        """16bit・モノラルの音（numpy int16 か bytes）を認識して、文字列を返す。
        with_reading=True なら (文字列, 読み方のカタカナ) を返す（「りんちゃん」が「臨ちゃん」になるなど、
        漢字は揺れるので、言葉を見分けるときは読み方を使う）。"""
        import websockets

        data = pcm16.astype(np.int16).tobytes() if isinstance(pcm16, np.ndarray) else pcm16
        headers = {
            "Authorization": f"Bearer {self.token()}",
            "Content-Type": f"audio/x-pcm;bit=16;rate={rate};channels=1",
            "x-mimi-input-language": "ja",
        }

        async def run():
            async with websockets.connect(ASR_URL, additional_headers=headers, ping_interval=None) as ws:
                chunk = 1024 * 2
                for i in range(0, len(data), chunk):
                    await ws.send(data[i : i + chunk])
                await ws.send(json.dumps({"command": "recog-break"}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("status") == "recog-finished":
                        text, reading = parse_result(msg)
                        return (text, reading) if with_reading else text

        return asyncio.run(run())

    def open_stream(self, rate=ASR_RATE):
        """話しながら少しずつ送る音声認識（RecognitionStream）を始める。つなぐのに 0.2〜0.4 秒かかる。"""
        return RecognitionStream(self, rate)

    def listen(self, seconds, device="Snowball"):
        """マイクで seconds 秒聞いて、認識した文字列を返す。"""
        import sounddevice as sd

        audio = sd.rec(int(seconds * ASR_RATE), samplerate=ASR_RATE, channels=1, dtype="int16", device=device)
        sd.wait()
        return self.recognize(audio[:, 0])


def parse_result(msg):
    """音声認識の結果から (文字列, 読み方のカタカナ) を取り出す。
    nict は 1 語ずつ「表記|読み|原形|品詞|…」の形、fairy は {"result": 表記, "pronunciation": 読み} の形で返す。"""
    text, reading = "", ""
    for r in msg.get("response", []):
        result = r.get("result", "")
        if "pronunciation" in r:
            text, reading = text + result, reading + r["pronunciation"]
        else:
            fields = result.split("|")
            text += fields[0]
            reading += fields[1] if len(fields) > 1 else ""
    return text, reading


class RecognitionStream:
    """話し始めたらすぐ WebSocket でつなぎ、話している間に声を少しずつ送る音声認識。
    話し終わってからまとめて送ると、話し終わりから結果まで約 1 秒かかったため（2026-10-26、Radxa で測定）。"""

    def __init__(self, mimi, rate=ASR_RATE):
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect

        def open_ws(token):
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": f"audio/x-pcm;bit=16;rate={rate};channels=1",
                "x-mimi-input-language": "ja",
            }
            return connect(ASR_URL, additional_headers=headers)

        try:
            self.ws = open_ws(mimi.token())
        except InvalidStatus as e:  # 断られたら、トークンを取り直して 1 回だけやり直す
            if e.response.status_code != 401:
                raise
            self.ws = open_ws(mimi.token(refresh=True))

    def send(self, pcm16):
        self.ws.send(pcm16.astype(np.int16).tobytes())

    def finish(self):
        """話し終わり。(文字列, 読み方のカタカナ) を返す。"""
        try:
            self.ws.send(json.dumps({"command": "recog-break"}))
            while True:
                msg = json.loads(self.ws.recv(timeout=10))
                if msg.get("status") == "recog-finished":
                    return parse_result(msg)
        finally:
            self.ws.close()

    def cancel(self):
        self.ws.close()


if __name__ == "__main__":
    import sys

    m = Mimi()
    if sys.argv[1] == "say":
        m.say(sys.argv[2])
    elif sys.argv[1] == "listen":
        print("聞いています…")
        print("認識:", m.listen(float(sys.argv[2]) if len(sys.argv) > 2 else 3))
