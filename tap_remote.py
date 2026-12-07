"""
tap_remote.py
スマホのブラウザから、りんちゃんにタンバリンを叩いてもらう（2026-10-27）。
フルートと合奏できない場で、強・普通・超弱の叩き分けだけをその場で見せるためのもの。

  - Radxa でページを出し、同じ Wi-Fi（スマホのテザリングなど）につないだスマホのブラウザで開く。アプリのインストールは要らない
  - ボタン：強・普通・超弱を 1 回ずつ。「こだま」は 強を 4 回 → 超弱を 4 回（5〜8 小節目の強弱）
  - 叩き方は演奏のときと同じ（robot_config.py の HIT_SHAPES。自主練習で覚えた learned_hits.json があればそれ）
  - 鍵は付けていないので、知らない人がつながる Wi-Fi では使わない

使い方（Radxa で。main.py とは同時に動かさない。サーボを取り合うため）:
  venv/bin/python tap_remote.py              # スマホで http://rock-pi-4b.local:8082/ を開く
  venv/bin/python tap_remote.py --dry-run    # サーボを動かさずに試す（Mac でも動く）
"""

import argparse
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from robot_config import HIT_SHAPES

ECHO = ["強"] * 4 + ["超弱"] * 4
ECHO_INTERVAL_SEC = 0.8  # 75 BPM の 1 拍（りんちゃんが演奏で叩く間隔）

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>りんちゃん</title>
<style>
:root{--bg:#f4f6fb;--fg:#1b2340;--muted:#5d6585;--gold:#e8b23a;--brown:#7a5230;--navy:#3b4c8f}
@media (prefers-color-scheme:dark){:root{--bg:#0f1324;--fg:#e8eaf6;--muted:#a3a9c8}}
body{background:var(--bg);color:var(--fg);font-family:"Hiragino Sans","Noto Sans JP",sans-serif;margin:0;padding:24px 16px;
  display:flex;flex-direction:column;gap:16px;max-width:480px;margin-inline:auto}
h1{margin:0;font-size:24px} p{margin:0;color:var(--muted)}
button{border:0;border-radius:20px;padding:28px 0;font-size:32px;font-weight:900;color:#fff;touch-action:manipulation}
button:active{transform:scale(.97)} button:disabled{opacity:.5}
#strong{background:var(--gold);color:#1b2340} #normal{background:var(--brown)} #weak{background:var(--navy)}
#echo{background:none;border:3px solid var(--gold);color:var(--fg);font-size:26px;padding:20px 0}
</style>
<h1>りんちゃんに叩いてもらう</h1>
<p id="msg">ボタンを押すと、タンバリンを叩きます</p>
<button id="strong" onclick="hit('強')">強</button>
<button id="normal" onclick="hit('普通')">普通</button>
<button id="weak" onclick="hit('超弱')">超弱</button>
<button id="echo" onclick="hit('こだま')">こだま（強×4 → 超弱×4）</button>
<script>
async function hit(level){
  const msg=document.getElementById("msg");
  try{
    const r=await fetch("/hit?level="+encodeURIComponent(level),{method:"POST"});
    msg.textContent=r.ok?level+"：叩きました":"叩けませんでした（"+r.status+"）";
  }catch(e){msg.textContent="りんちゃんにつながりません（Wi-Fi を確かめてください）";}
}
</script>"""


class DryRunTambourine:
    def prepare_lift(self, lift):
        print(f"  構える：{lift}° 上")
        return 0.0

    def hit_lift(self, lift, past, hold):
        print(f"  叩く：{lift}° 上から、{past}° 奥を狙い、{hold:.2f} 秒で戻す")
        time.sleep(hold)


class Hitter:
    """叩く命令を順番に、別のスレッドで動かす（押した順に叩く。叩いている間に押されたら、そのあとに叩く）。"""

    def __init__(self, dry_run):
        if dry_run:
            self._servo = None
            self._tambourine = DryRunTambourine()
        else:
            from height_tambourine import HeightTambourine, open_servo

            self._servo = open_servo()
            self._tambourine = HeightTambourine(self._servo)
        self._queue = queue.Queue()
        self._closing = False
        self._tambourine.prepare_lift(HIT_SHAPES["普通"][0])
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def request(self, level):
        if level == "こだま":
            for i, lv in enumerate(ECHO):
                self._queue.put((lv, time.monotonic() + i * ECHO_INTERVAL_SEC))
        else:
            self._queue.put((level, 0.0))

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            level, at = item
            time.sleep(max(0.0, at - time.monotonic()))
            if self._closing:  # 待っているあいだに終わることになったら、叩かない
                return
            lift, past, hold = HIT_SHAPES[level]
            print(f"[叩く] {level}")
            try:
                self._tambourine.hit_lift(lift, past=past, hold=hold)
            except OSError as e:  # PWM への書き込みに 1 回失敗しても、このあとの打は続ける
                print(f"[サーボ] 動かせませんでした: {e}")

    def close(self):
        # まだ叩いていない打（こだまの残りなど）は捨てて、今の動きが終わるのを待つ
        self._closing = True
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(None)
        self._thread.join(timeout=2)
        if self._servo is not None:
            # 待つ角度（触れる角度の 20° 上）で止めておく（脱力すると棒が自分の重さで打面に落ちる）
            self._tambourine.prepare_lift(20)
            self._servo.close()


def main():
    parser = argparse.ArgumentParser(description="スマホのブラウザから、りんちゃんにタンバリンを叩いてもらう")
    parser.add_argument("--dry-run", action="store_true", help="サーボを動かさずに試す")
    parser.add_argument("--port", type=int, default=8082)
    args = parser.parse_args()
    from height_tambourine import stop_on_hangup

    stop_on_hangup()  # ssh が切れても、棒を待つ角度に戻してから終わる

    hitter = Hitter(args.dry_run)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            ok = urlparse(self.path).path == "/"
            self.send_response(200 if ok else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            if ok:
                self.wfile.write(PAGE.encode())

        def do_POST(self):
            url = urlparse(self.path)
            level = parse_qs(url.query).get("level", [""])[0]
            ok = url.path == "/hit" and (level in HIT_SHAPES or level == "こだま")
            if ok:
                hitter.request(level)
            self.send_response(204 if ok else 400)
            self.end_headers()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    print(f"スマホのブラウザで http://rock-pi-4b.local:{args.port}/ を開いてください（Ctrl+C で止める）")
    # Android は「.local」の名前で見つけられないことがあるので、IP アドレスでも開けるように出しておく
    try:
        import subprocess

        for ip in subprocess.run(["hostname", "-I"], capture_output=True, text=True, check=False).stdout.split():
            if "." in ip:
                print(f"  開けないときは http://{ip}:{args.port}/")
    except (OSError, ValueError):
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hitter.close()


if __name__ == "__main__":
    main()
