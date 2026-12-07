"""
main.py
ロボットアンサンブルの頭脳側、全体を繋ぐエントリーポイント。

構成:
  FluteListener（マイク入力・バンドパス・自打音ゲーティング・音程）
  + ScoreFollower（楽譜のどこを吹いているかとテンポを追いかけ、叩くタイミングを決める。
    開始/一時停止/再開/終了の判定もここで行う）
  + songs（曲の決めごと。songs/kirakiraboshi.py）と midi_schedule（曲のメロディとタンバリンを叩く拍）
  + DryRunLink（HITコマンドを画面に表示するだけ）か ServoLink（--servo を付けたとき。サーボで叩く。servo_link.py）
  + CueCamera（--camera を付けたとき。Web カメラでフルートの合図を見る。cue_detector.py）
  + RinChan（--rin を付けたとき。話す・演奏の録音・声の指示・終わったあとの練習レポート。rin_chan.py。mimi を使う）

使い方:
  venv/bin/python main.py              # 耳だけ
  venv/bin/python main.py --camera 0   # 耳＋目（Web カメラの番号。Mac なら 0 など）
  venv/bin/python main.py --camera 0 --rin   # ＋りんちゃんとの声のやりとり
  venv/bin/python main.py --servo      # 本当にタンバリンを叩く（Radxa で）
  venv/bin/python main.py --rin --mic MacBook   # Mac の内蔵マイクで、りんちゃんとのやりとりを試す
  venv/bin/python main.py --servo --camera 0 --rin --record-all   # 起動から終わりまでを丸ごと録音する
  venv/bin/python main.py --song furusato   # ほかの曲（songs/furusato.py）で。省くと songs/__init__.py の DEFAULT

run_follower_loop() はハードウェア非依存の関数として切り出してあり、録音を流し込むシミュレーション
（simulate_follow.py）と同じ ScoreFollower を使う。
"""

import time

import songs
from dynamics import Dynamics
from robot_config import EXTRA_LEAD, RING_OUT_SEC, level_of
from score_follower import ScoreFollower


def run_follower_loop(
    listener,
    follower,
    send_hit_fn,
    on_own_hit_fn,
    poll_interval=0.005,
    stop_condition=None,
    cue_source=None,
    rin=None,
    prepare_fn=None,
    log=None,
):
    """
    listener: get_frames() で (時刻, 音名, 音量dB, ゲート中か) のフレームを返すもの
    follower: ScoreFollower
    send_hit_fn: 実際にタンバリンを叩く関数(拍, 強さ)
    on_own_hit_fn: 自分の打撃をリスナーに通知する関数(鳴るまでの秒数)（耳をふさぐ用）
    命令から鳴るまでの時間は強さのレベルごとに robot_config.py で決める。その分だけ早く命令を出す
    stop_condition: これがTrueを返したらループを抜ける（テスト用。Noneなら無限ループ）
    cue_source: get_cues() で合図のリストを返すもの（CueCamera）。None なら目は使わない
    rin: RinChan（話す・録音・声の指示）。None なら使わない
    prepare_fn: 次の打の強さで構えておく関数(強さ)（ServoLink.prepare）。None なら構えない
    log: 練習の記録（practice_log.PracticeLog）。None なら記録しない
    """
    dynamics = Dynamics(follower.song)
    while stop_condition is None or not stop_condition():
        if rin:
            rin.update()
            if rin.finished:
                break
        for cue in cue_source.get_cues() if cue_source else []:
            wait = cue["entry_time"] - time.monotonic()
            bpm = 60 / cue["beat_sec"]
            ok, why = plausible_cue(bpm, follower)
            if not ok:
                print(f"[cue] 合図ではない動き（{bpm:.0f}BPM。{why}）")
                continue
            print(f"[cue] 合図を見た（{wait:+.2f}秒後に入る予想、{bpm:.0f}BPM）")
            follower.cue(cue["entry_time"])
        for t, pc, db, gated in listener.get_frames():
            for event in follower.process(t, pc, db, gated=gated):
                print(f"[state] {event}")
                if event == "started":
                    dynamics.reset()
                if log:
                    log.on_event(event)
                if rin:
                    rin.on_event(event)
            if follower.state == "playing":
                dynamics.add_frame(follower.position(t), pc, db, gated)
        if log:
            log.track()
        _, _, latency = level_of(dynamics.strength_for(follower.next_hit_beat()))
        for beat in follower.due_hits(time.monotonic(), lead=latency + EXTRA_LEAD):
            level, why = dynamics.level_for(beat)
            if why != "予定":
                print(f"  （{why}ので「{level}」で叩く）")
            strength = dynamics.strength_for(beat)
            send_hit_fn(beat, strength)
            on_own_hit_fn(level_of(strength)[2])
            if log:
                log.add_hit(beat, time.monotonic() + level_of(strength)[2], level, why)
        if prepare_fn:
            prepare_fn(dynamics.strength_for(follower.next_hit_beat()))
        time.sleep(poll_interval)


CUE_BPM_MARGIN = 10  # 合図の動きから読んだテンポが、曲のテンポの範囲（BPM_RANGE）の前後この BPM 以内なら、合図とみなす
# （きらきら星は演奏 65〜90BPM なので、合図は 55〜100BPM）
CUE_BPM_TOLERANCE = (
    0.3  # 一時停止中は、それまでの演奏のテンポからこの割合以内なら合図とみなす（2026-10-29：0.15 にしたが、
)
# マラカスの動きは 67BPM で区別できず、本物の合図（94BPM）をはじいたので戻した。cue_detector の STILL_SEC で防ぐ）


def plausible_cue(bpm, follower):
    """合図の動きから読んだテンポで、本物の合図らしいかを見分ける。準備で体やフルートを動かしたのを、
    26〜179BPM の合図と勘違いし、一時停止中に勘違いの合図で叩いてしまったため（2026-10-26）。"""
    lo, hi = follower.BPM_MIN - CUE_BPM_MARGIN, follower.BPM_MAX + CUE_BPM_MARGIN
    if not lo <= bpm <= hi:
        return False, f"{lo}〜{hi}BPM の外"
    if follower.state == "paused" and abs(bpm - follower.tempo_bpm) > follower.tempo_bpm * CUE_BPM_TOLERANCE:
        return False, f"演奏のテンポ {follower.tempo_bpm:.0f}BPM から離れすぎ"
    return True, ""


def set_snowball_volume():
    """Radxa（Linux）で、Snowball の入力音量を 100% にする。強弱の数字は 100% で合わせてあるが、
    Snowball を挿し直したり再起動したりすると 0% に戻ることがあるため（2026-10-21）。"""
    import shutil
    import subprocess

    if shutil.which("amixer"):
        subprocess.run(["amixer", "-c", "Snowball", "sset", "Mic", "100%"], capture_output=True, check=False)


def enable_radxa_speaker():
    """Radxa（ROCK Pi 4B）の 3.5mm の音の出口（中では「ヘッドホン」と呼ばれる）をオンにする。
    再起動するとオフ（音量 0%）に戻ることがあり、りんちゃんの声が出なくなるため（2026-10-26）。"""
    import shutil
    import subprocess

    if not shutil.which("amixer"):
        return
    for name, value in [
        ("Left DAC Switch", "on"),
        ("Right DAC Switch", "on"),
        ("hp switch", "on"),
        ("Headphone Switch", "on"),
        ("Headphone Playback Volume", "100%"),
        ("Headphone Mixer Volume", "100%"),
    ]:
        subprocess.run(
            ["amixer", "-q", "-c", "rockchipes8316", "cset", f"name={name}", value], capture_output=True, check=False
        )


class DryRunLink:
    """叩く装置の代わりに、HITコマンドを画面に表示するだけのダミー。
    サーボで叩くときは、同じ send_hit()/close() を持つ ServoLink（servo_link.py）に差し替える。"""

    def __init__(self, follower):
        self._follower = follower

    def send_hit(self, beat, strength):
        strength = max(0, min(100, int(round(strength))))
        _, level, latency = level_of(strength)
        print(
            f"  {beat:4.0f}拍目  {self._follower.tempo_bpm:5.1f}BPM  HIT:{strength}（{level}、{latency:.2f}秒後に鳴る）"
        )

    def close(self):
        pass


def main():
    import argparse

    from flute_listener import FluteListener

    parser = argparse.ArgumentParser(description="ロボットアンサンブル（頭脳側）")
    parser.add_argument("--camera", type=int, default=None, help="Web カメラの番号（付けると合図も見る）")
    parser.add_argument("--rin", action="store_true", help="りんちゃんとの声のやりとり（mimi を使う）")
    parser.add_argument("--servo", action="store_true", help="サーボで本当に叩く（付けないと画面に表示するだけ）")
    parser.add_argument("--mic", default="Snowball", help="マイク名（部分一致。Mac の内蔵マイクなら MacBook）")
    parser.add_argument("--song", default=None, help=f"曲（songs/ の中のファイル名。省くと {songs.DEFAULT}）")
    parser.add_argument(
        "--record-all",
        action="store_true",
        help="起動してから終わるまでを丸ごと録音する（りんちゃんとの会話も入る。recordings/session_*.wav）",
    )
    args = parser.parse_args()
    from height_tambourine import stop_on_hangup

    stop_on_hangup()  # ssh が切れても、棒を待つ角度に戻してから終わる

    song = songs.select(args.song)
    follower = ScoreFollower.for_song(song)
    print(
        f"曲：{song.NAME}（songs/{song.KEY}.py）  {len(follower.hit_beats)} 回叩く、"
        f"{60 / follower.beat_sec:.0f}BPM（演奏に合わせて変わる）"
    )
    # 記録を次に活かす：前回までの練習の、いつものテンポで入る（入りのテンポは、前奏で測ったテンポとこの
    # テンポの真ん中にする。score_follower.py）。記録が 2 回未満なら楽譜のテンポ
    import json
    import os

    from practice_log import usual_bpm
    from practice_report import HISTORY

    history = {}
    if os.path.exists(HISTORY):
        with open(HISTORY, encoding="utf-8") as f:
            history = json.load(f)
    bpm = usual_bpm(history, song)
    if bpm:
        follower.default_beat_sec = follower.beat_sec = 60.0 / bpm
        print(f"前回までの練習から、いつものテンポ {bpm:.0f}BPM で待ちます")

    # マイクは既定でBlue Snowball（背面スイッチ「1」=単一指向性）。名前の部分一致でMac/Radxa両対応
    if args.mic == "Snowball":
        import sounddevice as sd

        if any("Snowball" in d["name"] and d["max_input_channels"] > 0 for d in sd.query_devices()):
            set_snowball_volume()
        else:  # Snowball をつないでいない Mac などでも、そのまま試せるように
            print("Snowball が見つからないので、いつものマイクで聞きます（選ぶなら --mic マイク名）")
            args.mic = None
    listener = FluteListener(samplerate=48000, device=args.mic)

    if args.servo:
        from servo_link import ServoLink

        hitter = ServoLink(follower)
        print("サーボで叩きます")
    else:
        print("dry run: HITコマンドは画面に表示するだけ（叩くときは --servo）")
        hitter = DryRunLink(follower)

    camera = None
    if args.camera is not None:
        from cue_detector import CueCamera

        camera = CueCamera(args.camera)
        camera.start()
        camera.start_view(8080)
        print("カメラの映像は、Mac のブラウザで http://rock-pi-4b.local:8080/ を開くと見られます")
        print(f"Web カメラ {args.camera} で合図を見ています")

    # 毎回の練習を記録する（録音、あなたとりんちゃんの数字。reports/history.json）。--rin が無くても記録する
    from practice_log import PracticeLog

    log = PracticeLog(listener, follower)
    from practice_history import start_server

    start_server(8081)
    print("練習の軌跡は、Mac のブラウザで http://rock-pi-4b.local:8081/ を開くと見られます")

    rin = None
    if args.rin:
        from rin_chan import RinChan

        enable_radxa_speaker()
        rin = RinChan(listener, follower, log)
        # 「丹波鈴」と漢字で書くと、音声合成が「たんばすず」と読むので、ひらがなで書く（2026-10-26）
        rin.speaker.say("はーい、たんばりんです。りんちゃんって呼んでね")

    session = None
    if args.record_all:
        # 演奏中だけでなく、りんちゃんとの会話も含めて丸ごと録る（2026-10-26）。マイクで録るので、
        # あなたの声・スピーカーから出たりんちゃんの声・フルート・タンバリンが全部入る
        from rin_chan import LiveRecorder

        session = LiveRecorder(samplerate=listener.samplerate)
        listener.raw_handlers.append(session.feed)
        session.start()
        print("起動から終わりまでを録音しています")
    listener.start()
    try:
        run_follower_loop(
            listener,
            follower,
            send_hit_fn=hitter.send_hit,
            on_own_hit_fn=lambda delay: listener.notify_own_hit(ring_out_sec=RING_OUT_SEC, delay=delay),
            cue_source=camera,
            rin=rin,
            prepare_fn=getattr(hitter, "prepare", None),
            log=log,
        )
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        hitter.close()
        if session:
            print(f"録音を保存しました: {session.stop(prefix='session')}")
        if camera:
            camera.stop()


if __name__ == "__main__":
    main()
