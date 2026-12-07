"""
ai_coach.py
りんちゃんが話す練習のふり返りを、LLM（Gemini か Claude）に作ってもらう（2026-10-27）。

  - 「どうだった？」：今回の演奏の数字と、決まりで選んだ「良かったところ・直すところ」を渡して、話し言葉にしてもらう
  - 「ふりかえって」：これまでの練習ごとの数字を渡して、軌跡のまとめを話し言葉にしてもらう
  - 「りんちゃん、どうしたらうまくなる？」などの質問：聞き取った質問の文と、今回の演奏・これまでの練習の数字を渡して、
    答えてもらう（2026-11-06）
  - 渡すのは練習の数字と、質問の文（mimi が聞き取った文字）だけ（録音や名前は送らない）。測った数字以外は話さないように指示する
  - 使う AI：.env に ANTHROPIC_API_KEY があれば Claude、なければ GEMINI_API_KEY で Gemini
    （Gemini の無料枠では、送った内容がサービスの改善に使われる条件のことがある。送るのは練習の数字だけ）
  - キーが無い、つながらない、遅い、断られたときは None を返す。そのときは、呼び出し側が今までの決まった文で
    話す（AI が使えないときでも止まらないように）

試し方（API キーを入れたあと）:
  venv/bin/python ai_coach.py        # 記録から「ふりかえって」の文を作って表示する
  venv/bin/python ai_coach.py どうしたらうまくなる？   # 質問への答えを作って表示する
"""

import json
import os

import songs

MODEL = "claude-opus-5-5"
# Gemini のモデル。前から順に試し、混んでいる・時間切れ・無くなったときは次を使う（.env の GEMINI_MODEL があれば、それを最初に）。
# 2026-11-06：gemini-2.5-flash は新しいキーでは使えなくなっていた。gemini-flash-latest は混んでいて、短い返事でも
# 時間切れ（504）や「混んでいる」（503）が続いた。gemini-3.5-flash は 3 秒ほどで返った
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]
GEMINI_MIN_TIMEOUT_SEC = (
    15  # Gemini は待ち時間を短く決めると断る（2026-11-06：8 秒で「短すぎる」と言われた）。ふだんは数秒で返る
)
TIMEOUT_SEC = 8.0


def system_prompt(song):
    """りんちゃんの役と話し方。曲の名前・強弱の決まり・目標のテンポは、曲の決めごと（songs/）から作る。"""
    from practice_report import plan_words

    return f"""あなたは「丹波 鈴（たんば りん）」、愛称りんちゃん。フルートを吹く人と一緒に「{song.NAME}」を合奏する、タンバリンのロボットです。
演奏のあとに、一緒に練習する仲間として、短く声をかけます。

話し方：
- やさしく、明るい話し言葉（「〜だね」「〜しよう」）。音声合成で読み上げるので、記号・絵文字・箇条書き・英語は使わない
- 2〜3 文、全部で 80 文字くらいまで
- 良かったところを先に、具体的に。直すところがあれば最後に 1 つだけ、前向きに
- 小節は「5、6しょうせつめ」のように、ひらがなで言う
- 数字は、渡された数字だけを使う。丸めてよいが、渡されていない数字や事実を作らない
- BPM は「テンポ 75」のように言う。dB はそのまま言わず「大きさの差」などの言葉にする

曲の強弱の決まり（フルートの先生と決めたもの）：{plan_words(song)}。目標のテンポは {songs.target_bpm(song)}。"""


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
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def _ask(prompt, song=None):
    """AI に聞いて、話す文を返す。だめなときは None。"""
    _load_env()
    system = system_prompt(song or songs.load())
    if os.environ.get("ANTHROPIC_API_KEY"):
        text = _ask_claude(prompt, system)
    elif os.environ.get("GEMINI_API_KEY"):
        text = _ask_gemini(prompt, system)
    else:
        return None
    return text.strip().replace("小節", "しょうせつ") if text and text.strip() else None


def _ask_gemini(prompt, system):
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=int(max(TIMEOUT_SEC, GEMINI_MIN_TIMEOUT_SEC) * 1000)),
    )
    first = os.environ.get("GEMINI_MODEL")
    models = ([first] if first else []) + [m for m in GEMINI_MODELS if m != first]
    for model in models:
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=2000),
            )
            return response.text
        except Exception as e:  # つながらない・遅い・混んでいる・断られた・モデル名が無い など  # noqa: BLE001
            print(f"[AI] Gemini（{model}）が使えませんでした（{type(e).__name__}: {str(e)[:200]}）")
    print("[AI] Gemini が使えませんでした。決まった文で話します")
    return None


def _ask_claude(prompt, system):
    try:
        import anthropic
    except ImportError:
        return None
    try:
        client = anthropic.Anthropic(timeout=TIMEOUT_SEC, max_retries=0)
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=system,
            output_config={"effort": "low"},  # 短い声かけなので、速さを優先する
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # 断られたときは、別のモデルで続けてもらう
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.APIConnectionError as e:  # つながらない・遅い（APITimeoutError もここ）
        print(f"[AI] つながりませんでした（{type(e).__name__}）。決まった文で話します")
        return None
    except anthropic.APIStatusError as e:
        print(f"[AI] 断られました（HTTP {e.status_code}）。決まった文で話します")
        return None
    except Exception as e:  # キーの書き間違い・SDK が古い など。AI が使えなくても、りんちゃんは止めない  # noqa: BLE001
        print(f"[AI] Claude が使えませんでした（{type(e).__name__}: {str(e)[:200]}）。決まった文で話します")
        return None
    if response.stop_reason == "refusal":
        return None
    return "".join(b.text for b in response.content if b.type == "text")


def session_speech(stats, good, fix, song=None):
    """「どうだった？」：今回の演奏の数字と、決まりで選んだ良かったところ・直すところから話す文を作る。"""
    from practice_report import stat_words

    song = song or songs.load()
    numbers = {k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()}
    prompt = (
        "今回の演奏が終わりました。次の数字と、決まりで選んだ「良かったところ」「直すところ」をもとに、"
        "今回の演奏の感想を話してください。最初の頃との比べは言わないでください（それは別に話します）。\n\n"
        f"数字：{json.dumps(numbers, ensure_ascii=False)}\n"
        f"（{stat_words(song)}）\n"
        f"良かったところ：{json.dumps([g for g in good if not g.startswith('最初の頃')], ensure_ascii=False)}\n"
        f"直すところ：{json.dumps(fix, ensure_ascii=False)}"
    )
    return _ask(prompt, song)


def _history_rows(history):
    """練習ごとの数字を、古い順に「回」の番号を付けて並べる（ファイル名や日時は渡さない）。"""
    from practice_report import session_order

    names = [n for n in sorted(history, key=session_order) if "bpm_mean" in history[n]]
    return [
        {"回": i, **{k: round(v, 2) if isinstance(v, float) else v for k, v in history[n].items()}}
        for i, n in enumerate(names, 1)
    ]


def history_speech(history, song=None):
    """「ふりかえって」：これまでの練習ごとの数字から、軌跡のまとめを話す文を作る。"""
    from practice_report import stat_words

    song = song or songs.load()
    rows = _history_rows(history)
    if len(rows) < 2:
        return None
    prompt = (
        "これまでの練習の記録です（古い順）。最初の頃から今までで、どう変わってきたかをふり返って話してください。"
        "よくなったところを中心に、最近の流れにも触れてください。りんちゃん自身の数字があれば、りんちゃんの変化にも一言。\n\n"
        f"{json.dumps(rows, ensure_ascii=False)}\n"
        f"（{stat_words(song)}）"
    )
    return _ask(prompt, song)


def answer_question(question, report, history, song=None, recent=10):
    """「りんちゃん、＋質問」：聞き取った質問に、今回の演奏（report。まだ無ければ None）と、これまでの練習の数字
    （直近 recent 回）をもとに答える文を作る。"""
    from practice_report import stat_words

    song = song or songs.load()
    parts = [
        (
            "吹いている人から質問されました。音声認識で聞き取った文なので、聞き間違いがあるかもしれません。"
            "質問に、下の数字をもとに答えてください。練習やりんちゃんのことと関係ない質問には、短くやさしく答えてから、"
            "練習の話に戻してください。何を聞かれたのか分からないときは、もう一度聞き返してください。\n"
        ),
        f"質問：{question}",
    ]
    if report:
        numbers = {k: round(v, 2) if isinstance(v, float) else v for k, v in report["stats"].items()}
        parts.append(f"今回の演奏の数字：{json.dumps(numbers, ensure_ascii=False)}")
        parts.append(f"今回の良かったところ：{json.dumps(report['good'], ensure_ascii=False)}")
        parts.append(f"今回の直すところ：{json.dumps(report['fix'], ensure_ascii=False)}")
    else:
        parts.append("今回はまだ一緒に演奏していません。")
    rows = _history_rows(history)[-recent:]
    if rows:
        parts.append(f"これまでの練習（古い順、直近 {len(rows)} 回）：{json.dumps(rows, ensure_ascii=False)}")
    parts.append(f"（{stat_words(song)}）")
    return _ask("\n".join(parts), song)


if __name__ == "__main__":
    import sys

    from practice_history import load_history

    if len(sys.argv) > 1:  # venv/bin/python ai_coach.py "どうしたらうまくなる？"  で、質問への答えを試す
        text = answer_question(" ".join(sys.argv[1:]), None, load_history())
    else:
        text = history_speech(load_history())
    print(text if text else "AI につながりませんでした（API キーと、インターネットを確かめてください）")
