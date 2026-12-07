"""
score_follower.py
フルートの音程を聞きながら「楽譜のどこを吹いているか」と「今のテンポ」を追いかけ、
タンバリンを叩くタイミングを決めるモジュール（テンポ追従）

入力は FluteListener が約21msごとに出すフレーム（時刻、音名、音量dB、自打音で聞いていないか）。
楽譜の位置は「拍」で表す（前奏の最初の音が0拍。きらきら星なら本編の最初のドが8拍）。
曲ごとの決めごと（前奏・フレーズの長さ、テンポの範囲など）は songs/ の曲のファイルから読む。

仕組み:
  - 開始：前奏の最初の音（きらきら星はド）の音程が聞こえたら（物音では始まらない）
  - 合わせどころ：楽譜の音程が変わるところ全部（1フレーズに4か所）。次に来るはずの音が、予想した位置の
    近く（±WINDOW_BEATS拍）に聞こえたら、その音の出だしに位置を合わせ直し、直近の合わせどころから
    テンポを計算し直す（曲の BPM_RANGE に制限。きらきら星は65〜90BPM）
  - 前奏（きらきら星は「ド・シ・ド」）でその日のテンポを測る。前奏の最後の休み（長さが毎回ばらつく）では一時停止しない
  - 本編の入りとフレーズの頭の打は、フルートのその音を聞いてから叩く（息つぎや間の取り方がばらついても
    先走らないように）。ただし予想より HEAD_MAX_WAIT 拍遅れたら待たずに叩く
  - 一時停止：1秒の無音。止まった位置をフレーズの頭に合わせ（midi_schedule.snap_to_phrase）、
    再開したらそこから続ける。無音判定までの間に叩いた打は、再開後にもう一度叩く
  - 曲を最後まで叩き終わって音が止まったら終了し、次の演奏を待つ
  - 目で合図を見る（cue()、cue_detector.py から）：本編の入りと一時停止のあとの再開で、フルートの合図
    （下げて戻す）から予想した入りの時刻に、フルートを待たずに1打目を叩く。入りの時刻から CUE_CONFIRM_SEC
    たってもフルートの音がしなければ、何気ない動きだったとして取り消して、また待つ
  - 前奏のあと、本編の入りを MAIN_WAIT_GIVE_UP_SEC 待ってもフルートも合図もなければ、前奏の聞き違いとして
    最初から待ち直す（出来事 "abandoned"）

2026-09-28 の通しの録音3回でのシミュレーション（simulate_follow.py）では、ロボットの打とフルートのずれは
平均 80〜100ms（75BPM固定だと 220〜4400ms）。
"""

import numpy as np

from midi_schedule import load_beat_sec, load_melody_notes, load_tambourine_schedule, snap_to_phrase


class ScoreFollower:
    DETECT_LAG = 0.04  # 音程の検出の決まった遅れ（分析窓の長さによる）を差し引く
    ONSET_DB = -40.0  # これより大きければ「音がある」
    PITCHED_MARGIN_DB = 10.0  # 音程が聞こえていれば、ONSET_DB よりこれだけ小さくても「音がある」
    CONFIRM_SEC = 0.1  # 同じ音名がこれだけ続いたら1つの音とみなす
    START_CONFIRM_SEC = 0.3  # 前奏の最初のドがこれだけ続いたら演奏を始める（0.1 秒だと「りんちゃん、はじめよう」の
    # 声の一瞬をドと聞き違えて始まり、その間は声を聞かないので返事ができなかった。2026-10-29）
    CONFIRM_EXPECTED_SEC = 0.06  # 次に来るはずの音なら、確かめる時間を短くする
    WINDOW_BEATS = 1.5  # 予想した位置から±この拍数以内に来た音だけ合わせ直しに使う
    FIT_POINTS = 4  # テンポは直近この数の合わせどころから推定する
    FIT_MIN_POINTS = 3  # 合わせどころがこの数たまるまでは、テンポを変えない
    # （2 か所だけだと、聞き取りの一瞬の遅れで 72→86BPM と跳び、強に入るところで先走ったため。2026-10-28）
    TEMPO_SMOOTH = 0.5  # 計算し直したテンポへ、この割合だけ近づける（音の高さで聞き取りの遅れが少しずつ違い、
    # 音が変わるたびに 75↔81BPM と行き来して、打が早い・遅いを繰り返したため。2026-10-28）
    PAUSE_SILENCE_SEC = 1.0  # この時間無音が続いたら一時停止
    RESUME_HOLD_SEC = 0.15  # 一時停止中、音がこの時間続いたら再開
    HEAD_MAX_WAIT = 1.0  # フレーズの頭の打を、予想より最大この拍数まで待つ
    HEAD_SILENCE_SEC = 0.6  # 先回りするときも、フレーズの頭の打の時点でこの秒数フルートが鳴っていなければ待つ
    MAX_TEMPO_STEP = 0.08  # 1 回の合わせ直しで変えるテンポは、この割合まで（1 フレーズ目は制限なし）
    CUE_CONFIRM_SEC = 0.5  # 合図で入ったあと、これだけたってもフルートの音がしなければ取り消す
    MAIN_WAIT_GIVE_UP_SEC = (
        10.0  # 前奏のあと本編の入りを待っている間、これだけフルートも合図もなければ、最初から待ち直す
    )
    # （演奏のあとの物音を前奏と聞き違えて待ち続け、その間「おしまい」も聞けなかったため。2026-10-28）

    def __init__(self, song, melody_notes, hit_beats, beat_sec):
        """
        song: 曲の決めごと（songs.load()）
        melody_notes: [(拍, 音名), ...]（midi_schedule.load_melody_notes）
        hit_beats: タンバリンを叩く拍のリスト（昇順）
        beat_sec: 楽譜のテンポの1拍の秒数（テンポの初期値）
        """
        self.song = song
        self.MAIN_BEAT = float(song.MAIN_BEAT)  # 本編の最初の拍
        self.PHRASE_BEATS = song.PHRASE_BEATS
        self.WAIT_HEAD_PHRASES = tuple(
            song.WAIT_HEAD_PHRASES
        )  # このフレーズの頭は、先回りせずにフルートの音か合図を待つ
        self.BPM_MIN, self.BPM_MAX = song.BPM_RANGE
        # 合わせどころ：(拍, 音名, 直前の音名)
        self.sync = [(b, pc, melody_notes[i - 1][1] if i > 0 else None) for i, (b, pc) in enumerate(melody_notes)]
        self.hit_beats = list(hit_beats)
        self.default_beat_sec = beat_sec
        self._reset()

    @classmethod
    def for_song(cls, song):
        """曲の MIDI ファイルから、メロディ・叩く拍・テンポを読み込んで作る。"""
        beat_sec = load_beat_sec(song)
        hit_beats = [round(t / beat_sec, 3) for t in load_tambourine_schedule(song)]
        return cls(song, load_melody_notes(song), hit_beats, beat_sec)

    # ------------------------------------------------------------------ 状態
    def reset(self):
        """最初から待ち直す（「りんちゃん、もう一回」）。"""
        self._reset()

    def _reset(self):
        self.state = "idle"  # idle / playing / paused
        self.beat_sec = self.default_beat_sec
        self._t0 = None  # 位置 = b0 + (t - t0) / beat_sec
        self._b0 = 0.0
        self._pause_beat = None
        self._above = None  # 音が続いている開始時刻
        self._below = None  # 無音が続いている開始時刻
        self._cand = -1  # 今聞こえている音名の候補とその開始時刻
        self._cand_since = None
        self._stable = -1  # 確定した今の音名
        self._last_note = -1  # 1つ前に確定した音名（一時停止中の物音では更新しない）
        self._just_resumed = False
        self._main_started = False
        self._next_sync = 1  # 次に探す合わせどころ（0番=前奏の最初のドは開始に使う）
        self._points = []  # 合わせどころの (時刻, 拍)
        self._next_hit = 0
        self._cue = None  # 合図で予想した入り {"time", "beat", "kind", "backup"}
        self._cue_confirm = None  # 合図で入ったあと、音で確かめる {"deadline", "backup"}
        self._events = []  # due_hits() の中で起きた出来事（次の process() で返す）
        self._gate_start = None  # 耳をふさぎ始めた時刻

    def position(self, t):
        """時刻 t の楽譜上の位置（拍）。演奏していなければ None。"""
        self._apply_cue(t)
        if self.state == "idle":
            return None
        if self.state == "paused":
            return self._pause_beat
        pos = self._b0 + (t - self._t0) / self.beat_sec
        if not self._main_started and pos >= self.MAIN_BEAT:
            pos = self.MAIN_BEAT - 1e-6  # 本編の入りはフルートを待つ
        return pos

    # ------------------------------------------------------------------ 目で合図を見る
    def cue(self, entry_time, beat_sec=None):
        """合図を見た（cue_detector.CueDetector）。entry_time に入る予定として準備する。
        本編の入りを待っている間か、一時停止中のときだけ使う（それ以外の動きは無視する）。"""
        if self.state == "playing" and not self._main_started:
            # 前奏の最後の「ド」を聞くまでは、本編の合図を受け付けない。前奏を吹いている間のフルートの動きを
            # 本編の合図と勘違いして、前奏の途中から本編の打を叩き始めたため（2026-10-26）
            pickup_last = max(i for i, s in enumerate(self.sync) if s[0] < self.MAIN_BEAT)
            if self._next_sync <= pickup_last:
                return
            kind, beat = "main", self.MAIN_BEAT
        elif self.state == "paused":
            kind, beat = "resume", self._pause_beat
        else:
            return
        self._cue = {"time": entry_time, "beat": beat, "kind": kind}

    def _apply_cue(self, t):
        """合図で予想した入りの時刻になったら、そこから演奏を進める。"""
        if self._cue is None or t < self._cue["time"]:
            return
        c, self._cue = self._cue, None
        backup = {
            "state": self.state,
            "t0": self._t0,
            "b0": self._b0,
            "points": list(self._points),
            "next_hit": self._next_hit,
            "main_started": self._main_started,
        }
        if c["kind"] == "main" and not self._main_started and self.state == "playing":
            self._main_started = True
            # 音で入るときと同じく、前奏の休みをまたいでテンポを計算せず、前奏と楽譜のテンポの真ん中で入る
            self._points = []
            self.beat_sec = (self.beat_sec + self.default_beat_sec) / 2
        elif c["kind"] == "resume" and self.state == "paused":
            self.state = "playing"
            self._just_resumed = True
            self._events.append("resumed (合図)")
        else:
            return
        self._t0, self._b0 = c["time"], float(c["beat"])
        self._points = (self._points + [(c["time"], float(c["beat"]))])[-self.FIT_POINTS :]
        self._cue_confirm = {"deadline": c["time"] + self.CUE_CONFIRM_SEC, "backup": backup}
        if self._below is not None:
            self._below = c["time"]  # それまでの休みを「無音が続いている」と数えて、すぐ一時停止しないように

    def _check_cue_confirm(self, t):
        """合図で入ったあと、フルートの音がしたか確かめる。しなければ取り消して元に戻す。"""
        if self._cue_confirm is None:
            return
        if self._above is not None:
            self._cue_confirm = None  # 音がした＝本物の合図
            return
        if t > self._cue_confirm["deadline"]:
            b = self._cue_confirm["backup"]
            self._cue_confirm = None
            self.state, self._t0, self._b0 = b["state"], b["t0"], b["b0"]
            self._points, self._next_hit, self._main_started = b["points"], b["next_hit"], b["main_started"]
            self._events.append("合図を取り消し（音がしなかった）")

    @property
    def tempo_bpm(self):
        return 60.0 / self.beat_sec

    # ------------------------------------------------------------------ 入力
    def process(self, t, pc, db, gated=False):
        """フレーム1つ分の入力。起きた出来事（"started"/"paused"/"resumed"/"ended"）のリストを返す。
        gated=True（自分が叩いた直後で、フルートを聞いていない）のフレームは、音の判定に使わない。"""
        events, self._events = self._events, []
        if gated:
            # 耳をふさいでいる間（自分が叩いた直後）は、無音の時間を数えない（ふさいでいる間に吹いた音が
            # 聞こえないため、息つぎの無音とつながって一時停止と勘違いしないように）
            if self._gate_start is None:
                self._gate_start = t
            return events
        if self._gate_start is not None:
            if self._below is not None:
                self._below += t - self._gate_start
            self._gate_start = None
        # 音がある：フルートの音程が聞こえている（音程があれば少し小さくても音とみなす）。
        # 音量だけでは見ない：自分のタンバリンの鈴の響きが耳をふさぐ時間（0.3 秒）より長く残り、それをフルートと
        # 思い込んで、吹き終わっても止まれなくなったため（2026-10-26）。タンバリンやシェイカーには音程がほとんど無い
        sound = pc >= 0 and db > self.ONSET_DB - self.PITCHED_MARGIN_DB
        if sound:
            self._below = None
            if self._above is None:
                self._above = t
        else:
            self._above = None
            if self._below is None:
                self._below = t

        if pc != self._cand:
            self._cand, self._cand_since = pc, t
        self._apply_cue(t)
        self._check_cue_confirm(t)
        events += self._events
        self._events = []

        if self.state == "idle":
            # 開始：物音ではなく、前奏の最初の音（ド）の音程が続いたら
            if self._cand == self.sync[0][1] and t - self._cand_since >= self.START_CONFIRM_SEC:
                self.state = "playing"
                self._t0 = self._cand_since - self.DETECT_LAG
                self._b0 = 0.0
                self._points = [(self._t0, 0.0)]
                self._stable = self._cand
                events.append("started")
            return events

        pos = self.position(t)

        # 一時停止（前奏の中と、本編の入りを待っている間は、前奏の休符なので止めない）
        waiting_main = not self._main_started
        if (
            self.state == "playing"
            and waiting_main
            and self._cue is None
            and self._cue_confirm is None
            and self._below is not None
            and t - self._below >= self.MAIN_WAIT_GIVE_UP_SEC
        ):
            self._reset()
            events.append("abandoned")
            return events
        if (
            self.state == "playing"
            and not waiting_main
            and self._below is not None
            and t - self._below >= self.PAUSE_SILENCE_SEC
        ):
            stopped_at = self._b0 + (self._below - self._t0) / self.beat_sec
            self._pause_beat = snap_to_phrase(stopped_at, 1.0, self.song)
            self.state = "paused"
            self._next_hit = next(
                (i for i, b in enumerate(self.hit_beats) if b >= self._pause_beat - 1e-6), len(self.hit_beats)
            )
            self._next_sync = next((i for i, s in enumerate(self.sync) if s[0] >= self._pause_beat), len(self.sync))
            self._points = []  # 一時停止をまたいでテンポを測らない
            if self._next_hit >= len(self.hit_beats):
                self._reset()
                events.append("ended")
                return events
            events.append("paused")
            return events

        if self.state == "paused":
            if self._above is not None and t - self._above >= self.RESUME_HOLD_SEC:
                self.state = "playing"
                self._t0 = self._above - self.DETECT_LAG
                self._b0 = self._pause_beat
                self._points = [(self._t0, self._pause_beat)]  # 再開した音＝フレーズの頭を聞いた、とみなす
                self._just_resumed = True
                events.append("resumed")
            else:
                return events

        # 音名の確定と、合わせどころの検出
        expected = self.sync[self._next_sync][1] if self._next_sync < len(self.sync) else None
        need = self.CONFIRM_EXPECTED_SEC if self._cand == expected else self.CONFIRM_SEC
        if self._cand >= 0 and self._cand != self._stable and t - self._cand_since >= need:
            if self._stable >= 0:
                self._last_note = self._stable
            self._stable = self._cand
            self._try_sync(self._cand_since - self.DETECT_LAG)
            self._just_resumed = False
        elif self._cand < 0 and self._stable >= 0 and t - self._cand_since >= self.CONFIRM_SEC:
            self._last_note = self._stable
            self._stable = -1

        # 取り逃がした合わせどころは飛ばす（本編の入りを待っている間は飛ばさない）
        pos = self.position(t)
        while (
            self._next_sync < len(self.sync)
            and pos > self.sync[self._next_sync][0] + self.WINDOW_BEATS
            and not (self.sync[self._next_sync][0] == self.MAIN_BEAT and not self._main_started)
        ):
            self._next_sync += 1
        return events

    def _try_sync(self, onset):
        if self._next_sync >= len(self.sync):
            return
        beat, pc, prev = self.sync[self._next_sync]
        pos_at = self._b0 + (onset - self._t0) / self.beat_sec
        waiting_this = beat == self.MAIN_BEAT and not self._main_started
        if (
            self._stable == pc
            and (self._last_note == prev or self._just_resumed)
            and (abs(pos_at - beat) <= self.WINDOW_BEATS or waiting_this)
        ):
            if waiting_this:
                # 本編の入り：前奏の最後の休み（合図を待つ間など、毎回長さが違う）をまたいでテンポを計算しない。
                # 休みを含めて遅く見積もり、1 フレーズ目をゆっくり叩いてから 2 フレーズ目で急に速くなったため
                # （2026-10-26）。前奏はゆっくり吹きがちなので、前奏で測ったテンポと楽譜のテンポの真ん中で入る
                self._points = []
                self.beat_sec = (self.beat_sec + self.default_beat_sec) / 2
            # 同じ拍を 2 回覚えない。合図で入ると、合図から予想した時刻を本編の最初の拍として覚えるので、そのあと
            # 本当の音が聞こえたら置き換える（2 回覚えて 8〜10 拍目が長く見え、65BPM まで遅く見積もったため。2026-10-26）
            self._points = [p for p in self._points if abs(p[1] - beat) > 1e-6]
            self._points = (self._points + [(onset, float(beat))])[-self.FIT_POINTS :]
            if len(self._points) >= self.FIT_MIN_POINTS:
                tt = np.array([p[0] for p in self._points])
                bb = np.array([p[1] for p in self._points])
                var = np.sum((tt - tt.mean()) ** 2)
                if var > 1e-6:
                    slope = np.sum((tt - tt.mean()) * (bb - bb.mean())) / var  # 最小二乗の傾き（拍/秒）
                    if slope > 0:
                        # 1 回で大きく変えない（音の聞き取りの一瞬の遅れで速く見積もり、だんだん速くなっていったため。
                        # 2026-10-26）。ただし 1 フレーズ目は、前奏とのテンポの差に早く追いつくように制限しない
                        step = self.MAX_TEMPO_STEP if beat >= self.MAIN_BEAT + self.PHRASE_BEATS else 1.0
                        new = float(np.clip(1.0 / slope, self.beat_sec * (1 - step), self.beat_sec * (1 + step)))
                        new = self.beat_sec + (new - self.beat_sec) * self.TEMPO_SMOOTH
                        self.beat_sec = float(np.clip(new, 60.0 / self.BPM_MAX, 60.0 / self.BPM_MIN))
            self._t0, self._b0 = onset, float(beat)
            self._next_sync += 1
            if beat >= self.MAIN_BEAT:
                self._main_started = True

    # ------------------------------------------------------------------ 出力
    def next_hit_beat(self):
        """次に叩く打の拍（もう無ければ None）。"""
        return self.hit_beats[self._next_hit] if self._next_hit < len(self.hit_beats) else None

    def due_hits(self, t, lead=0.0):
        """時刻 t に命令を出すべき打の拍のリスト（呼ぶたびに、まだ叩いていない分だけ返す）。
        lead：命令から実際に鳴るまでの秒数。その分だけ先の位置を見て、早めに命令を出す（先回り）。
        先回りするときは、フレーズの頭の打もフルートを聞くまで待たない（聞いてからでは間に合わないため。
        入りと再開は、目の合図で先回りする）。"""
        self._apply_cue(t + lead)
        if self.state != "playing":
            return []
        pos = self.position(t + lead)
        out = []
        while self._next_hit < len(self.hit_beats) and pos >= self.hit_beats[self._next_hit]:
            beat = self.hit_beats[self._next_hit]
            # フレーズの頭の打（本編の2フレーズ目以降）は、フルートのその音を聞くまで待つ
            is_head = (
                beat >= self.MAIN_BEAT + self.PHRASE_BEATS and abs((beat - self.MAIN_BEAT) % self.PHRASE_BEATS) < 1e-6
            )
            heard = any(abs(b - beat) < 1e-6 for _, b in self._points)
            if lead == 0 and is_head and not heard and pos < beat + self.HEAD_MAX_WAIT:
                break
            # 先回りするときでも、フルートがしばらく鳴っていなければ、フレーズの頭は叩かずに待つ（止まったのに、
            # 一時停止と判断する前に次のフレーズの頭を先回りして叩いてしまったため。2026-10-26）
            silent = self._below is not None and t - self._below >= self.HEAD_SILENCE_SEC
            if lead > 0 and is_head and not heard and silent:
                break
            # 演奏の途中で一度止めるところ（曲の WAIT_HEAD_PHRASES。きらきら星は 4 フレーズ目のあと）の次の頭は、先回りしない。最後の音を伸ばしてそのまま止めると、
            # 止まったと分かる前にこの打の時刻が来て、余分に叩いてしまったため（2026-10-26）。合図があれば同時に入れる
            # 待つのに時間の上限は付けない（りんちゃんのテンポが速めだと、止まったと分かる前に上限が来て叩いた）。
            # この頭の音を聞き逃しても、そのあとの音を聞いて位置を合わせ直したら叩く
            phrase = int((beat - self.MAIN_BEAT) // self.PHRASE_BEATS) + 1
            heard_after = any(b >= beat - 1e-6 for _, b in self._points)
            if lead > 0 and is_head and phrase in self.WAIT_HEAD_PHRASES and not heard_after and not self._just_resumed:
                break
            out.append(beat)
            self._next_hit += 1
        return out
