"""
practice_report.py
練習の録音（と Web カメラの録画）から、テンポ・強弱・合図をまとめ、アドバイスを出す「練習レポート」

  - テンポ：フレーズごとのテンポ、ばらつき、「1フレーズ目がゆっくり」「だんだん速くなる」などの傾向
  - 強弱：曲の決めごとの強弱の予定（songs/kirakiraboshi.py の PHRASE_PLAN）に合っているか。予定から自動で見るので、
    曲ごとにここを書き換えなくていい
      こだま：「強」のフレーズのすぐあとに「超弱」のフレーズがあれば、その 2 つの差を見る（きらきら星は 3 と 4）
      静かに終わる：最後のフレーズが「超弱」で終わる予定なら、その前のフレーズより小さいかを見る（きらきら星は 5 と 6）
    （Mac と Radxa で入力音量が違うので、フレーズどうしの差だけを見る）
  - 合図：録画があれば、下げ始めから入りまでの拍数（4拍のカウントなら約4拍）と、入りどうしのそろい具合
  - 前回との比較：reports/history.json に練習ごとの数字を残し、前回と比べる
  - 話す内容：「良かったところ1つ＋直すところ1つ」。--say で mimi が読み上げる

使い方（Radxa でも使える。録画から合図を見るときは opencv が必要）:
  venv/bin/python practice_report.py recordings/song_0930_1528_cue.wav
  venv/bin/python practice_report.py recordings/song_0930_1528_cue.wav --say
"""

import argparse
import itertools
import json
import os
import re

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

import analyze_recordings as ar

FAST = (
    True  # 音程の取り方。True：演奏中と同じ FluteListener（速い）／False：librosa の pyin（正確だが Radxa で 1〜2 分）
)
import songs
from midi_schedule import load_melody_notes

HISTORY = os.path.join("reports", "history.json")


def phrase_heads(song, wav_path, score):
    """[(フレーズ番号, 頭の時刻)]（取れたものだけ）と、前奏の頭の時刻。"""
    match = ar.align(score, ar.detect_notes(wav_path, fast=FAST))
    heads = ar.phrase_heads(song, score, match)
    pickup = heads.pop("前奏", None)
    return [(int(k), t) for k, t in heads.items() if t is not None], pickup


def tempo_section(song, heads):
    """フレーズごとの (番号, BPM)。一時停止をはさんだフレーズは除く。"""
    durs = [(k, b - a) for (k, a), (_, b) in itertools.pairwise(heads)]
    if not durs:
        return []
    med = np.median([d for _, d in durs])
    return [(k, song.PHRASE_BEATS * 60 / d) for k, d in durs if d < med * 1.6]


def dynamics_section(wav_path, heads):
    """フレーズごとの音量（バンドパス後、0.5秒ごとの中央値 dBFS）。"""
    sr, x = wavfile.read(wav_path)
    x = x.astype(float) / 32768
    if x.ndim > 1:
        x = x[:, 0]
    y = sosfilt(butter(4, [250, 2500], btype="bandpass", fs=sr, output="sos"), x)
    times = dict(heads)
    durs = [b - a for (_, a), (_, b) in itertools.pairwise(heads)]
    phrase_len = float(np.median(durs)) if durs else 6.4
    out, win = {}, int(0.5 * sr)
    for k, start in heads:
        end = times.get(k + 1, start + phrase_len)
        end = min(end, start + phrase_len * 1.1)  # 一時停止をふくめない
        seg = y[int(start * sr) : int(end * sr)]
        r = [np.sqrt(np.mean(seg[i : i + win] ** 2)) for i in range(0, len(seg) - win, win // 2)]
        db = 20 * np.log10(np.array(r) + 1e-12) if r else np.array([])
        db = db[db > -50]
        if len(db):
            out[k] = float(np.median(db))
    return out


def cue_section(song, wav_path, score):
    """録画があれば、入り（曲の最初・前奏のあと・再開）ごとの、下げ始めから入りまでの拍数。"""
    base = os.path.join("videos", os.path.splitext(os.path.basename(wav_path))[0])
    if not os.path.exists(base + ".mp4"):
        return None
    import analyze_cues as ac
    from cue_detector import CueDetector

    entries = ac.true_entries(wav_path, score, song)
    cues = ac.detect_cues(base, CueDetector())
    out = []
    for name, entry, beat in entries:
        cand = [c for c in cues if entry - 4.0 <= c["up_end"] <= entry - 0.1]
        if cand and beat:
            out.append((name, (entry - cand[-1]["down_start"]) / beat))
        else:
            out.append((name, None))
    return out


def echo_pair(song):
    """強弱の予定で、「強」のフレーズのすぐあとに「超弱」のフレーズが来るところ（こだま）。無ければ None。"""
    plan = song.PHRASE_PLAN
    return next(((k, k + 1) for k in sorted(plan) if "強" in plan[k] and "超弱" in plan.get(k + 1, [])), None)


def fade_pair(song):
    """強弱の予定で、最後のフレーズが「超弱」で静かに終わるなら (その前のフレーズ, 最後のフレーズ)。無ければ None。"""
    plan = song.PHRASE_PLAN
    last = max(plan, default=None)
    if last is None or last - 1 not in plan or plan[last][-1] != "超弱" or plan[last][0] == "超弱":
        return None
    return last - 1, last


def advise(song, tempo, dyn, cues, prev, earliest=None):
    """(良かったところ, 直すところ, 数字のまとめ) を返す。"""
    good, fix, stats = [], [], {}

    def bars(k):
        return bars_of(song, k)

    # --- テンポ
    if tempo:
        bpms = [b for _, b in tempo]
        stats["bpm_mean"], stats["bpm_spread"] = float(np.mean(bpms)), float(np.std(bpms))
        first = dict(tempo).get(1)
        rest = [b for k, b in tempo if k != 1]
        if first and rest:
            stats["rush"] = float(np.mean(rest) - first)
        if first and rest and np.mean(rest) - first > 3:
            fix.append(
                f"{bars(1)}が {first:.0f} BPM で、そのあと {np.mean(rest):.0f} BPM くらいに速くなっています。"
                "最初から同じテンポを意識してみよう"
            )
        if stats["bpm_spread"] < 2:
            good.append(f"テンポがとても安定しています（ばらつき {stats['bpm_spread']:.1f} BPM）")
        elif stats["bpm_spread"] > 4:
            fix.append(f"2小節ごとのテンポのばらつきが {stats['bpm_spread']:.1f} BPM あります")

    # --- 強弱（差だけを見る。どのフレーズを比べるかは、曲の強弱の予定から決める）
    echo, fade = echo_pair(song), fade_pair(song)
    if echo and all(k in dyn for k in echo):
        loud, soft = echo
        # 記録の名前は、きらきら星のフレーズ 3・4 から付けた contrast_3_4 のまま（これまでの記録と比べられるように）。
        # 中身は、どの曲でも「こだまの差」
        stats["contrast_3_4"] = dyn[loud] - dyn[soft]
        if dyn[loud] > dyn[soft] + 2:
            good.append(f"{bars(loud)}を大きく、{bars(soft)}を小さく、こだまのような対比ができています")
        else:
            fix.append(f"{bars(loud)}は思いきり大きく、{bars(soft)}はそっと、こだまのように吹いてみよう")
        if dyn[loud] < max(dyn.values()):
            fix.append(f"{bars(loud)}を、曲の中で一番大きく吹いてみよう")
    if fade and all(k in dyn for k in fade):
        before, last = fade
        if dyn[last] < dyn[before]:
            good.append("最後は静かに終われています")
        else:
            fix.append(f"{bars(last)}は、だんだん小さくして静かに終わろう")

    # --- 合図
    if cues:
        beats = [b for _, b in cues if b is not None]
        missing = [n for n, b in cues if b is None]
        if beats:
            stats["cue_beats"], stats["cue_spread"] = float(np.mean(beats)), float(np.std(beats))
            if stats["cue_spread"] < 0.3:
                good.append(f"合図が{len(beats)}か所でそろっています（下げ始めから入りまで {np.mean(beats):.1f} 拍）")
            else:
                fix.append(
                    f"合図のタイミングが場所によって {stats['cue_spread']:.1f} 拍ずれています。"
                    "「1で下げる、2で止める、3で戻す、4で息」を意識しよう"
                )
        if missing:
            fix.append(f"{'・'.join(missing)}の合図が見つかりませんでした。フルートを大きく下げて戻そう")

    # --- 前回との比較
    if prev:
        if "bpm_spread" in stats and "bpm_spread" in prev and stats["bpm_spread"] < prev["bpm_spread"] - 0.5:
            good.append("前回よりテンポが安定しました")
        if "cue_spread" in stats and "cue_spread" in prev and stats["cue_spread"] < prev["cue_spread"] - 0.1:
            good.append("前回より合図がそろいました")
        if "contrast_3_4" in stats and "contrast_3_4" in prev and stats["contrast_3_4"] > prev["contrast_3_4"] + 1:
            good.append("前回より強弱の差がはっきりしました")

    # --- 最初の頃との比較（練習の軌跡。記録が 3 回以上たまってから）
    if earliest:
        lasting = []
        if "bpm_spread" in stats and "bpm_spread" in earliest and stats["bpm_spread"] < earliest["bpm_spread"] - 1:
            lasting.append(
                f"最初の頃より、テンポがずっと安定しました（ばらつき {earliest['bpm_spread']:.1f} → "
                f"{stats['bpm_spread']:.1f} BPM）"
            )
        if "rush" in stats and "rush" in earliest and earliest["rush"] > 3 and stats["rush"] < earliest["rush"] - 3:
            lasting.append(
                f"最初の頃は出だしから速くなっていたけど、今は落ち着いています（{earliest['rush']:+.0f} → "
                f"{stats['rush']:+.0f} BPM）"
            )
        if (
            "contrast_3_4" in stats
            and "contrast_3_4" in earliest
            and stats["contrast_3_4"] > earliest["contrast_3_4"] + 2
        ):
            lasting.append("最初の頃より、こだまの対比がはっきりしました")
        good[:0] = lasting  # 長い目で見た上達を、いちばん先に伝える
    return good, fix, stats


def session_order(name):
    """記録の並び順（ファイル名の 月日_時分秒 の順）。live_ と song_ が混ざっても時刻の順になるように。"""
    m = re.search(r"(\d{4})_(\d{4,6})", name)
    return (m.group(1), m.group(2).ljust(6, "0")) if m else ("", name)


def bar_range(song, k):
    """フレーズ番号 k の、最初と最後の小節（前奏は数えず、本編の最初が 1 小節目）。"""
    n = max(1, round(song.PHRASE_BEATS / song.BEATS_PER_BAR))
    return (k - 1) * n + 1, k * n


def bars_short(song, k):
    """画面に出す、短い小節の書き方（「1-2」）。"""
    first, last = bar_range(song, k)
    return f"{first}" if first == last else f"{first}-{last}"


LEVEL_WORDS = {"強": "とても強く", "普通": "普通", "弱": "弱く", "超弱": "とても弱く"}


def plan_words(song):
    """強弱の予定を言葉にする（りんちゃんが話す文を AI に作ってもらうときに渡す）。きらきら星なら
    「1〜4小節目は普通、5、6小節目はとても強く、7、8小節目はとても弱く（こだま）、…」"""
    echo, fade = echo_pair(song), fade_pair(song)
    words = []
    for k in sorted(song.PHRASE_PLAN):
        plan = song.PHRASE_PLAN[k]
        if fade and k == fade[1]:
            w = "だんだん小さく静かに終わる"
        elif "強" in plan:
            w = "とても強く"
        elif echo and k == echo[1]:
            w = "とても弱く（こだま）"
        else:
            w = LEVEL_WORDS.get(max(set(plan), key=plan.count), "普通")
        if words and words[-1][2] == w and words[-1][1] == k - 1:
            words[-1][1] = k  # 同じ言い方が続くフレーズは、まとめて言う
        else:
            words.append([k, k, w])
    out = []
    for k1, k2, w in words:
        where = bars_of(song, k1) if k1 == k2 else f"{bar_range(song, k1)[0]}〜{bar_range(song, k2)[1]}小節目"
        out.append(f"{where}は{w}")
    return "、".join(out)


def stat_words(song):
    """記録の数字の名前の説明（AI に渡す）。"""
    echo = echo_pair(song)
    contrast = f"{bars_of(song, echo[0])}と{bars_of(song, echo[1])}の大きさの差dB" if echo else "こだまの大きさの差dB"
    return (
        f"bpm_mean=テンポの平均、bpm_spread=フレーズごとのテンポのばらつき、"
        f"rush={bars_of(song, 1)}のあと速くなった量、contrast_3_4={contrast}、"
        "rin_offset_abs=りんちゃんとフルートのずれの大きさ秒、rin_rehits=りんちゃんが叩き直した回数"
    )


def bars_of(song, k):
    """フレーズ番号 k を、先生や楽譜と同じ小節の言い方にする（きらきら星は 1 フレーズ＝2 小節）。
    「3」「4」というフレーズの番号では分かりにくかったため（2026-10-26）。"""
    first, last = bar_range(song, k)
    if first == last:
        return f"{first}小節目"
    if last == first + 1:
        return f"{first}、{last}小節目"
    return f"{first}〜{last}小節目"


def same_song(entry, song):
    """記録 entry が、この曲の練習か（曲の名前が無い記録は、曲を選べるようになる前のきらきら星）。"""
    return entry.get("song", "kirakiraboshi") == song.KEY


def to_speech(text):
    """話す用に、括弧の中の数字を省いて、話し言葉にする。"""
    text = re.sub(r"（[^）]*）", "", text).replace("ています", "ているね").replace("しました", "したね")
    # 音声合成が「小節目」を「しょうふしめ」と読んだので、話すときだけひらがなにする（2026-10-26）
    return text.replace("小節", "しょうせつ")


def build_report(wav_path, save=True, extra=None, song=None):
    """練習レポートを作る。{"text": 画面に出す文, "speech": ひとこと, "topics": {"tempo"/"dynamics"/"cue": 話す文}}
    extra：記録に一緒に残す数字（りんちゃんの数字。practice_log.PracticeLog.robot_stats）
    song：曲の決めごと（songs.load()）。省くと songs.DEFAULT の曲"""
    song = song or songs.load()
    score = load_melody_notes(song)
    heads, _ = phrase_heads(song, wav_path, score)
    tempo = tempo_section(song, heads)
    dyn = dynamics_section(wav_path, heads)
    cues = cue_section(song, wav_path, score)

    history = {}
    if os.path.exists(HISTORY):
        with open(HISTORY, encoding="utf-8") as f:
            history = json.load(f)
    name = os.path.basename(wav_path)
    prev_names = sorted(
        (k for k in history if k != name and session_order(k) < session_order(name) and same_song(history[k], song)),
        key=session_order,
    )
    prev = history[prev_names[-1]] if prev_names else None
    earliest = history[prev_names[0]] if len(prev_names) >= 2 else None
    good, fix, stats = advise(song, tempo, dyn, cues, prev, earliest)
    stats["song"] = song.KEY
    if extra:
        stats.update(extra)

    lines = [f"== 練習レポート：{name}（{song.NAME}） =="]
    if tempo:
        lines.append(
            "テンポ（小節：BPM）："
            + "  ".join(f"{bars_short(song, k)}:{b:.0f}" for k, b in tempo)
            + f"  （平均 {stats['bpm_mean']:.0f} BPM、ばらつき {stats['bpm_spread']:.1f}）"
        )
    if dyn:
        top = max(dyn.values())
        lines.append(
            "強弱（小節：一番大きいところを0とした差 dB）："
            + "  ".join(f"{bars_short(song, k)}:{v - top:+.0f}" for k, v in sorted(dyn.items()))
        )
    if cues:
        lines.append(
            "合図（下げ始めから入りまでの拍数）："
            + "  ".join(f"{n}:{b:.1f}" if b is not None else f"{n}:なし" for n, b in cues)
        )
    if "rin_hits" in stats:
        rin = f"りんちゃん：叩いた拍 {stats['rin_hits']}、叩き直し {stats['rin_rehits']}、聞いて強さを変えた {stats['rin_adjusted']}"
        if "rin_offset" in stats:
            rin += f"、フルートとのずれ 平均 {stats['rin_offset'] * 1000:+.0f}ms（大きさ {stats['rin_offset_abs'] * 1000:.0f}ms）"
        lines.append(rin)
    if prev_names:
        lines.append(f"（前回 {prev_names[-1]} と比べています" + (f"。最初は {prev_names[0]}）" if earliest else "）"))
    lines.append("\n良かったところ：")
    lines += ["  ・" + g for g in (good or ["最後まで吹けました"])]
    lines.append("直すところ：")
    lines += ["  ・" + f for f in (fix or ["今回は特にありません。この調子で！"])]
    # 「どうだった？」で話すのは今回の演奏のことだけ。最初の頃との比べは「ふりかえって」で話す（2026-10-27）
    now_good = [g for g in good if not g.startswith("最初の頃")]
    speech = to_speech(
        f"{(now_good or ['最後まで吹けたね'])[0]}。" + (f"次は、{fix[0]}。" if fix else "この調子でいこう。")
    )
    lines.append(f"\nロボットのひとこと：{speech}")

    # 「テンポは？」「強弱は？」「合図は？」と聞かれたときに話す文
    def topic(keys, none_text):
        picked = [x for x in good + fix if any(k in x for k in keys)]
        return to_speech("。".join(picked[:2]) + "。") if picked else none_text

    topics = {
        "tempo": topic(["テンポ"], "テンポは、特に気になるところはなかったよ。"),
        "dynamics": topic(["こだま", "大きく", "小さく", "強弱"], "強弱は、特に気になるところはなかったよ。"),
        "cue": topic(["合図"], "今回は合図を見ていなかったよ。" if cues is None else "合図は、いい感じだったよ。"),
    }

    if save:
        os.makedirs(os.path.dirname(HISTORY), exist_ok=True)
        history[name] = stats
        # 一時ファイルに書いてから入れ替える（書いている途中で止まっても、前の記録が壊れずに残る）
        tmp = HISTORY + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=1)
        os.replace(tmp, HISTORY)
    return {"text": "\n".join(lines), "speech": speech, "topics": topics, "stats": stats, "good": good, "fix": fix}


def main():
    parser = argparse.ArgumentParser(description="練習レポート")
    parser.add_argument("wav")
    parser.add_argument("--say", action="store_true", help="mimi で読み上げる")
    parser.add_argument("--no-save", action="store_true", help="記録（reports/history.json）に残さない")
    parser.add_argument("--song", default=None, help=f"曲（songs/ の中のファイル名。省くと {songs.DEFAULT}）")
    args = parser.parse_args()

    report = build_report(args.wav, save=not args.no_save, song=songs.select(args.song))
    print(report["text"])
    if args.say:
        from mimi_client import Mimi

        Mimi().say(report["speech"])


if __name__ == "__main__":
    main()
