"""
cue_detector.py
Web カメラの映像から、フルートの合図（構えたまま下げて、戻す動き）を見つけ、
「いつ入るか」と「テンポ（1拍の長さ）」を予想するモジュール

合図の形（2026-09-30 に決定、4拍のカウント）:
  1拍目：下げる → 2拍目：下で止める → 3拍目：戻す → 4拍目：息を吸う → 次の拍で吹き始める

仕組み:
  - 1コマごとに、前のコマとの間のオプティカルフロー（どこがどちらへ動いたか）を小さな画像で計算し、
    大きく動いた画素の上下方向の平均（下向きが+）を出す。フルートに目印は要らない
  - 「下向きの大きな動き」のあと、MAX_GAP_SEC 以内に「上向きの大きな動き」が来たら合図とみなす
    （過去のコマだけを使うので、本番でもリアルタイムに使える）
  - 下げ始めから戻し終わりまでの長さ ÷ SPAN_BEATS ＝ 1拍の長さ
  - 戻し終わり ＋ ENTRY_BEATS 拍 ＝ 入りの予想
  SPAN_BEATS と ENTRY_BEATS は、練習の録画から学習する（analyze_cues.py）
"""

from collections import deque

import numpy as np

try:
    import cv2
except ImportError:  # 映像を使わないとき（Radxa で opencv を入れていない場合など）は import だけ通す
    cv2 = None


class CueDetector:
    SIZE = (160, 120)  # オプティカルフローはこの大きさに縮めて計算する（軽くするため）
    MOVE_PX = 1.0  # 1コマでこれ以上動いた画素を「動いた」とみなす
    MIN_MOVING = 20  # 動いた画素がこれより少なければ、動きなしとみなす
    VY_TH = 0.5  # 上下の動きの強さのしきい値
    MIN_PHASE_SEC = 0.2  # 下げる／戻す動きは、これ以上続いたものだけ数える
    MAX_GAP_SEC = 2.0  # 下げ終わりから戻し始めまで、これ以上空いたら合図ではない
    STILL_SEC = 0.4  # 下げ始める前に、これだけ大きな動きが無かったときだけ合図とみなす（2026-10-29：一時停止中に
    # マラカスを振り続けた動きを合図と見間違えて叩いたため。本物の合図は構えて止まってから下げる）

    # 学習した値（analyze_cues.py、2026-09-30 の練習の録画 5 本から、新しいほど重く）
    SPAN_BEATS = 2.51  # 下げ始めから戻し終わりまでの拍数
    ENTRY_BEATS = 1.90  # 戻し終わりから入りまでの拍数

    def __init__(self, span_beats=None, entry_beats=None, roi=None):
        """roi: (x0, y0, x1, y1)（0〜1の割合）。見る範囲をしぼるとき（後ろの人の動きを拾わないようにする）。"""
        if span_beats is not None:
            self.SPAN_BEATS = span_beats
        if entry_beats is not None:
            self.ENTRY_BEATS = entry_beats
        self.roi = roi
        self._prev = None
        self._state = "idle"  # idle / down / wait_up / up
        self._down_start = self._down_end = self._up_start = None
        self._last_t = None
        self._last_big = None  # 最後に大きな上下の動き（合図の途中以外）があった時刻
        self._recent = deque(maxlen=3)  # 直近3コマの (時刻, 上下の動き)。中央値で1コマだけの乱れを無視する
        self.last_vy = 0.0  # 直近のコマの上下の動き（映像に重ねて見せる用）

    def vertical_motion(self, frame):
        """前のコマとの間の、動いた画素の上下方向の平均（下向きが+）。最初のコマは0。"""
        g = cv2.cvtColor(cv2.resize(frame, self.SIZE), cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.roi:
            h, w = g.shape
            x0, y0, x1, y1 = self.roi
            g = g[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]
        prev, self._prev = self._prev, g
        if prev is None or prev.shape != g.shape:
            return 0.0
        flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 2, 9, 2, 5, 1.1, 0)
        mag = np.linalg.norm(flow, axis=2)
        moving = mag > self.MOVE_PX
        if moving.sum() < self.MIN_MOVING:
            return 0.0
        return float(flow[..., 1][moving].mean())

    def process(self, t, frame):
        """1コマ分の入力。合図を見つけたら、そのコマで dict を返す（それ以外は None）。
        {"down_start", "up_end", "beat_sec", "entry_time"}"""
        vy = self.vertical_motion(frame)
        self.last_vy = vy
        return self.process_motion(t, vy)

    def process_motion(self, t, vy):
        """上下の動きの値から合図を見つける（テスト用に、映像を使わず値だけでも動かせる）。
        1コマだけの乱れ（動きの切り替わりの一瞬の逆向き、途中の一瞬の0）で勘違いしないよう、
        直近3コマの中央値で判断する（そのぶん1コマ遅れる）。"""
        self._recent.append((t, vy))
        if len(self._recent) < 3:
            return None
        t = self._recent[1][0]
        vy = float(np.median([v for _, v in self._recent]))
        cue = None
        th = self.VY_TH
        if self._state == "idle":
            if vy > th and (self._last_big is None or t - self._last_big >= self.STILL_SEC):
                self._state, self._down_start = "down", t
            elif abs(vy) > th:
                self._last_big = t
        elif self._state == "down":
            if vy <= th * 0.3:
                self._down_end = self._last_t
                ok = self._down_end - self._down_start >= self.MIN_PHASE_SEC
                self._state = "wait_up" if ok else "idle"
                if not ok:
                    self._last_big = t
        elif self._state == "wait_up":
            if vy < -th:
                self._state, self._up_start = "up", t
            elif t - self._down_end > self.MAX_GAP_SEC:
                self._state = "idle"
                self._last_big = t
        elif self._state == "up" and vy >= -th * 0.3:
            up_end = self._last_t
            if up_end - self._up_start >= self.MIN_PHASE_SEC:
                beat_sec = (up_end - self._down_start) / self.SPAN_BEATS
                cue = {
                    "down_start": self._down_start,
                    "up_end": up_end,
                    "beat_sec": beat_sec,
                    "entry_time": up_end + self.ENTRY_BEATS * beat_sec,
                }
            self._last_big = t  # 続けて上下に動いても（マラカスなど）、すぐ次の合図とはみなさない
            self._state = "idle"
        self._last_t = t
        return cue


class CueCamera:
    """Web カメラを別スレッドで読み続け、CueDetector で合図を見つけるたびにためておく（main.py 用）。
    コマの時刻は、record_song.py の録画と同じく、読めた瞬間の time.monotonic()（学習した値と合わせるため）。"""

    def __init__(self, camera, detector=None, width=640, height=480, fps=30):
        import queue
        import threading

        self.detector = detector or CueDetector()
        self._cap = cv2.VideoCapture(camera)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cues = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.latest = None  # いちばん新しいコマ（start_view() で Mac のブラウザに見せる用）
        self._frame_times = deque(maxlen=30)
        self.fps = 0.0
        self._last_cue_time = 0.0

    def start(self):
        ok, _ = self._cap.read()
        if not ok:
            raise RuntimeError("Web カメラから映像を取れませんでした（番号と、カメラの使用許可を確認してください）")
        self._thread.start()

    def _run(self):
        import time

        while not self._stop.is_set():
            ok, frame = self._cap.read()
            t = time.monotonic()
            if not ok:
                continue
            self.latest = frame
            self._frame_times.append(t)
            if len(self._frame_times) > 1:
                self.fps = (len(self._frame_times) - 1) / (self._frame_times[-1] - self._frame_times[0] + 1e-9)
            cue = self.detector.process(t, frame)
            if cue:
                self._cues.put(cue)
                self._last_cue_time = t

    def start_view(self, port=8080, fps=5):
        """カメラの映像を、ほかのパソコンのブラウザで見られるようにする（http://<Radxa>:port/）。
        main.py を動かしたまま、カメラの向きを合わせたり、合図が取れているか見たりするため（2026-10-26）。
        合図を見つけてから 1.5 秒は、映像に「CUE!」と出す。"""
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        camera = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != "/stream":
                    page = (
                        b"<html><body style='margin:0;background:#000'>"
                        b"<img src='/stream' style='width:100%'></body></html>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(page)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not camera._stop.is_set():
                        frame = camera.latest
                        if frame is not None:
                            frame = frame.copy()
                            if time.monotonic() - camera._last_cue_time < 1.5:
                                cv2.putText(frame, "CUE!", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 255), 5)
                            # 上下の動き（下向きが+。合図とみなす目安は ±VY_TH）と、合図を見つける途中の段階
                            d = camera.detector
                            text = f"vy {d.last_vy:+.2f} (th {d.VY_TH})  {d._state}  {camera.fps:.0f}fps"
                            cv2.putText(
                                frame,
                                text,
                                (10, frame.shape[0] - 15),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (255, 255, 255),
                                2,
                            )
                            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                            if ok:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                                )
                        time.sleep(1.0 / fps)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def get_cues(self):
        out = []
        while not self._cues.empty():
            out.append(self._cues.get())
        return out

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._cap.release()
