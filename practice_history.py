"""
practice_history.py
練習の軌跡をふり返る（2026-10-27）。reports/history.json の記録から、練習ごとの数字をグラフにしたページ
（reports/history.html）を作る。あなたのフルートと、りんちゃんの演奏が、どう変わっていったかを見る。

使い方（Radxa でも Mac でも）:
  venv/bin/python practice_history.py            # reports/history.html を作り、表も画面に出す
  venv/bin/python practice_history.py --serve    # 作ったページを、Mac のブラウザで見られるようにする
                                                 # （http://rock-pi-4b.local:8081/history.html。Ctrl+C で止める）
"""

import argparse
import html
import json
import os

import songs
from practice_report import HISTORY, same_song, session_order

# (記録の名前, グラフの題, 単位, 目標や目安の線（無ければ None。"target" は曲の目標のテンポ）, 何倍して見せるか)
CHARTS = [
    (
        "あなたのフルート",
        [
            ("bpm_mean", "テンポの平均", "BPM", "target", 1),
            ("rush", "最初のフレーズのあと、速くなった量", "BPM", 0, 1),
            ("bpm_spread", "テンポのばらつき", "BPM", None, 1),
            ("contrast_3_4", "こだまの差（強く吹くフレーズ − こだまのフレーズ）", "dB", None, 1),
        ],
    ),
    (
        "りんちゃん",
        [
            ("rin_offset_abs", "フルートとのずれの大きさ", "ms", None, 1000),
            ("rin_rehits", "叩き直した回数", "回", None, 1),
        ],
    ),
]


def label(name):
    """ファイル名から「10/26 08:08」のような見出しを作る。"""
    day, hms = session_order(name)
    return f"{int(day[:2])}/{int(day[2:])} {hms[:2]}:{hms[2:4]}" if day else name


def chart_svg(points, unit, ref):
    """points：[(見出し, 値)]。値の折れ線グラフ（SVG）。ref があれば点線を引く。"""
    w, h, left, right, top, bottom = 560, 220, 52, 16, 14, 34
    values = [v for _, v in points] + ([ref] if ref is not None else [])
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.12
    lo, hi = lo - pad, hi + pad
    x = lambda i: left + (w - left - right) * (i / max(1, len(points) - 1))
    y = lambda v: top + (h - top - bottom) * (1 - (v - lo) / (hi - lo))
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for v in (lo + pad, (lo + hi) / 2, hi - pad):
        parts.append(
            f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" class="axis" text-anchor="end">{v:.0f}</text>'
        )
    if ref is not None:
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(ref):.1f}" y2="{y(ref):.1f}" class="ref"/>')
    path = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, (_, v) in enumerate(points))
    parts.append(f'<polyline points="{path}" class="line"/>')
    for i, (name, v) in enumerate(points):
        last = i == len(points) - 1
        parts.append(
            f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="{6 if last else 4}" class="{"last" if last else "dot"}">'
            f"<title>{html.escape(name)}：{v:.1f} {unit}</title></circle>"
        )
    parts.append(
        f'<text x="{left}" y="{h - 8}" class="axis">{html.escape(points[0][0])}</text>'
        f'<text x="{w - right}" y="{h - 8}" class="axis" text-anchor="end">{html.escape(points[-1][0])}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def build(history, refresh=None):
    """refresh：ブラウザで開いたままにしたとき、この秒数ごとに読み込み直す（main から見せるとき）。"""
    names = sorted(history, key=session_order)
    sections = []
    for title, charts in CHARTS:
        cards = []
        for key, name, unit, ref, scale in charts:
            pts = [(label(n), history[n][key] * scale) for n in names if key in history[n]]
            if len(pts) < 2:
                continue
            first, last = pts[0][1], pts[-1][1]
            cards.append(
                f'<div class="card"><h3>{html.escape(name)}</h3>'
                f'<p class="delta">{first:.1f} → <b>{last:.1f}</b> {unit}</p>'
                f"{chart_svg(pts, unit, songs.target_bpm(songs.load()) if ref == 'target' else ref)}</div>"
            )
        if cards:
            sections.append(f'<h2>{html.escape(title)}</h2><div class="grid">{"".join(cards)}</div>')
    body = "".join(sections) or "<p>まだ記録が 2 回分たまっていません。</p>"
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">{meta}
<title>練習の軌跡</title>
<style>
:root{{--bg:#f4f6fb;--card:#fff;--fg:#1b2340;--muted:#5d6585;--line:#3b4c8f;--accent:#b7811a;--grid:#e3e6f0}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0f1324;--card:#171c33;--fg:#e8eaf6;--muted:#a3a9c8;--line:#9fb0ff;--accent:#f0c75e;--grid:#2b3254}}}}
body{{background:var(--bg);color:var(--fg);font-family:"Hiragino Sans","Noto Sans JP",sans-serif;margin:0;padding:24px max(16px,4vw)}}
h1{{margin:0 0 4px}} .sub{{color:var(--muted);margin:0 0 20px}}
h2{{font-size:20px;margin:28px 0 12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}}
.card{{background:var(--card);border-radius:14px;padding:16px}} .card h3{{margin:0;font-size:16px}}
.delta{{margin:4px 0 8px;color:var(--muted)}} .delta b{{color:var(--fg);font-size:22px}}
.grid line.grid{{stroke:var(--grid)}} line.grid{{stroke:var(--grid)}} line.ref{{stroke:var(--accent);stroke-dasharray:6 5;stroke-width:2}}
polyline.line{{fill:none;stroke:var(--line);stroke-width:3}} circle.dot{{fill:var(--line)}} circle.last{{fill:var(--accent)}}
text.axis{{fill:var(--muted);font-size:12px}}
</style>
<h1>練習の軌跡</h1><p class="sub">{len(names)} 回分の練習の記録（reports/history.json）。点線は目標や目安</p>
{body}"""


def load_history(song=None):
    """記録のうち、この曲（省くと選んでいる曲）の練習のもの。"""
    song = song or songs.load()
    history = {}
    if os.path.exists(HISTORY):
        with open(HISTORY, encoding="utf-8") as f:
            history = json.load(f)
    return {n: s for n, s in history.items() if same_song(s, song)}


def write_page():
    """記録から reports/history.html を作り直して、そのパスを返す（演奏が終わるたびに practice_log が呼ぶ）。"""
    out = os.path.join(os.path.dirname(HISTORY), "history.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(build(load_history()))
    return out


def summary_speech():
    """これまでの練習のまとめ（りんちゃんが話す文）。最初の記録と最新の記録を比べる。"""
    history = load_history()
    names = [n for n in sorted(history, key=session_order) if "bpm_mean" in history[n]]
    if len(names) < 2:
        return "まだ記録が少ないよ。もう少し一緒に練習しようね。"
    first, last = history[names[0]], history[names[-1]]
    target = songs.target_bpm(songs.load())
    parts = [f"これまで{len(names)}回練習したね。"]
    if abs(first["bpm_mean"] - target) - abs(last["bpm_mean"] - target) > 2:
        parts.append(f"最初はテンポが{first['bpm_mean']:.0f}だったけど、今は{last['bpm_mean']:.0f}で落ち着いているね。")
    if first.get("rush", 0) > 3 and last.get("rush", 99) < first["rush"] - 3:
        parts.append("出だしで走らなくなったよ。")
    if "bpm_spread" in first and "bpm_spread" in last and last["bpm_spread"] < first["bpm_spread"] - 1:
        parts.append("テンポもずっと安定したね。")
    if "contrast_3_4" in first and "contrast_3_4" in last and last["contrast_3_4"] > first["contrast_3_4"] + 2:
        parts.append("こだまの対比も、はっきりしてきたね。")
    if "rin_offset_abs" in history[names[-1]]:
        rin = [history[n]["rin_offset_abs"] for n in names if "rin_offset_abs" in history[n]]
        if len(rin) >= 2 and rin[-1] < rin[0] - 0.03:
            parts.append("りんちゃんも、前より合わせられるようになったよ。")
    if len(parts) == 1:
        parts.append("この調子で、一緒に練習していこうね。")
    return "".join(parts)


def start_server(port=8081):
    """記録のページを、ほかのパソコンのブラウザで見られるようにする（別スレッド。開くたびに最新の記録から作る）。
    このページだけを返す（reports の録音などは見せない）。"""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            ok = self.path in ("/", "/history.html")
            self.send_response(200 if ok else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            if ok:
                self.wfile.write(build(load_history(), refresh=15).encode())

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(description="練習の軌跡をふり返るページを作る")
    parser.add_argument(
        "--serve", action="store_true", help="作ったページを、ほかのパソコンのブラウザで見られるようにする"
    )
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    history = load_history()
    print(f"{write_page()} を作りました（{len(history)} 回分）")
    for n in sorted(history, key=session_order):
        s = history[n]
        cols = [f"{label(n):12s}"]
        for key, name, unit, _, scale in [c for _, cs in CHARTS for c in cs]:
            if key in s:
                cols.append(f"{name[:6]} {s[key] * scale:6.1f}")
        print("  ".join(cols))

    if args.serve:
        import time

        start_server(args.port)
        print(f"ブラウザで http://rock-pi-4b.local:{args.port}/ を開いてください（Ctrl+C で止める）")
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    main()
